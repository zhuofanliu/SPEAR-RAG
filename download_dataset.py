"""Download the original BEIR datasets.

Usage:
    python download_dataset.py --dry-run
    python download_dataset.py
    python download_dataset.py --datasets nq hotpotqa
"""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import sys
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parent
DATASETS = ("nq", "hotpotqa", "msmarco")
# Same official source as PoisonedRAG/prepare_dataset.py; no runtime dependency on it.
BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
SOURCE_MARKER = ".asset_source.json"


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def checked_path(root: Path, *parts: str) -> Path:
    root = root.resolve()
    target = root.joinpath(*parts).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Destination escapes output directory: {target}")
    return target


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, *, retries: int = 3) -> None:
    """Retry interrupted transfers; publish a complete file atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "SPEAR-RAG-assets/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
                expected = response.headers.get("Content-Length")
                transferred = 0
                next_report = 256 * 1024 * 1024
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    transferred += len(chunk)
                    if transferred >= next_report:
                        print(f"  {destination.name}: {transferred / (1024 ** 2):.0f} MiB", flush=True)
                        next_report += 256 * 1024 * 1024
                if expected is not None and transferred != int(expected):
                    raise OSError(f"Incomplete download: {transferred}/{expected} bytes")
            partial.replace(destination)
            return
        except (OSError, ValueError) as error:
            if attempt == retries:
                raise RuntimeError(f"Failed to download {url}: {error}") from error
            print(f"  Attempt {attempt}/{retries} failed; retrying: {error}", file=sys.stderr)
            time.sleep(min(attempt * 2, 6))


def validate_dataset(path: Path) -> None:
    required = [path / "corpus.jsonl", path / "queries.jsonl"]
    if not all(item.is_file() for item in required) or not any((path / "qrels").glob("*.tsv")):
        raise ValueError(f"Incomplete BEIR dataset at {path}: corpus.jsonl, queries.jsonl, and qrels/*.tsv required")


def extract_dataset(archive: Path, destination: Path, name: str, source: dict) -> None:
    """Validate members and extract to staging before publishing the dataset."""
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=destination.parent) as staging_name:
        staging = Path(staging_name).resolve()
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                relative = PurePosixPath(member.filename)
                mode = member.external_attr >> 16
                if (relative.is_absolute() or ".." in relative.parts or "\\" in member.filename
                        or ":" in member.filename or stat.S_ISLNK(mode)):
                    raise ValueError(f"Unsafe archive member: {member.filename}")
                checked_path(staging, *relative.parts)
            for member in bundle.infolist():
                bundle.extract(member, staging)
        candidate = staging / name if (staging / name).is_dir() else staging
        candidate = checked_path(staging, str(candidate.relative_to(staging)))
        validate_dataset(candidate)
        save_json(candidate / SOURCE_MARKER, source)
        # Both resolved endpoints remain inside the explicitly chosen output tree.
        checked_path(destination.parent, destination.name)
        if destination.exists():
            raise FileExistsError(f"Destination appeared during extraction: {destination}")
        if candidate == staging:
            # Move an inner directory so TemporaryDirectory always owns its staging root.
            published = staging / ".publish"
            published.mkdir()
            for child in list(staging.iterdir()):
                if child != published:
                    checked_path(staging, child.name)
                    checked_path(published, child.name)
                    child.rename(published / child.name)
            published.rename(destination)
        else:
            candidate.rename(destination)


def download_dataset_dir(root: Path, name: str, *, retries: int) -> None:
    destination = checked_path(root, "rag", "data", "dataset", name)
    if destination.exists():
        validate_dataset(destination)
        print(f"Dataset already present: {destination}")
        return
    archive = checked_path(root, "rag", "data", ".downloads", f"{name}.zip")
    url = f"{BEIR_BASE_URL}/{name}.zip"
    if archive.exists():
        if not zipfile.is_zipfile(archive):
            raise ValueError(f"Cached file is not a ZIP archive: {archive}")
        print(f"Using cached archive: {archive}")
    else:
        print(f"Downloading dataset {name}: {url}", flush=True)
        download_file(url, archive, retries=retries)
    source = {"kind": "beir_dataset", "dataset": name, "url": url,
              "archive_sha256": sha256_file(archive), "downloaded_at_utc": timestamp()}
    extract_dataset(archive, destination, name, source)
    print(f"Dataset ready: {destination}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT,
                        help="Download destination root; defaults to this directory.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS),
                        help="Datasets to download; defaults to all three.")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help="Show sources and destinations without network or writes.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.retries < 1:
        parser.error("--retries must be at least 1")
    root = args.output_dir.expanduser().resolve()
    dataset_tasks = list(dict.fromkeys(args.datasets))
    plan = {"output_root": str(root), "datasets": [
        {"name": name, "url": f"{BEIR_BASE_URL}/{name}.zip",
         "destination": str(checked_path(root, "rag", "data", "dataset", name))}
        for name in dataset_tasks]}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return 0
    try:
        for name in dataset_tasks:
            download_dataset_dir(root, name, retries=args.retries)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
