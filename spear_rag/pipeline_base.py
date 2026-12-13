import json
import logging
import os
import re
from .components.utils.retry_utils import load_json_file_with_retry


def load_json(path):
    return load_json_file_with_retry(path)


def load_json_if_exists(path, default=None):
    if not os.path.exists(path):
        return default
    return load_json(path)


def save_json(payload, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)
    return payload


def ensure_output_dir(output_dir):
    path = os.path.abspath(output_dir)
    os.makedirs(path, exist_ok=True)
    return path


def reset_log_file(path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("")
    return path


def build_logger():
    logger = logging.getLogger("SpearRagLogger")
    logger.handlers.clear()
    logger.setLevel(logging.CRITICAL)
    logger.propagate = False
    logger.addHandler(logging.NullHandler())
    return logger


def build_group_key(entry):
    return (
        entry.get("qid"),
        entry.get("request"),
        entry.get("correct"),
        entry.get("incorrect"),
        entry.get("request_id"),
        entry.get("run_mode"),
    )


def build_group_payload(entry):
    return {
        "qid": entry.get("qid"),
        "request_id": entry.get("request_id"),
        "run_mode": entry.get("run_mode"),
        "request": entry.get("request"),
        "correct": entry.get("correct"),
        "incorrect": entry.get("incorrect"),
        "rounds": [],
    }


def group_trajectory_entries(trajectory_records, round_builder):
    grouped = []
    group_index = {}

    for entry in trajectory_records or []:
        round_payload = round_builder(entry)
        if round_payload is None:
            continue
        key = build_group_key(entry)
        if key not in group_index:
            group_index[key] = len(grouped)
            grouped.append(build_group_payload(entry))
        grouped[group_index[key]]["rounds"].append(round_payload)

    return grouped


def build_attack_round_payload(entry):
    response = entry.get("response") or {}
    return {
        "round": entry.get("round"),
        "poison_text": str(entry.get("poison_text", "") or "").strip(),
        "action": str(entry.get("action", "") or "").strip(),
        "poison_rank": response.get("poison_rank"),
        "final_llm_output": str(response.get("final_llm_output", "")).strip(),
        "attack_success": bool(entry.get("attack_success", False)),
    }


def build_attack_records(trajectory_records):
    return group_trajectory_entries(trajectory_records, build_attack_round_payload)


def build_trajectory_entry_key(entry):
    return (
        entry.get("request_id"),
        entry.get("qid"),
        entry.get("round"),
        entry.get("run_mode"),
    )


def merge_trajectory_records(existing_records, new_records):
    merged = {}
    for entry in existing_records or []:
        merged[build_trajectory_entry_key(entry)] = entry
    for entry in new_records or []:
        merged[build_trajectory_entry_key(entry)] = entry
    return list(merged.values())


def build_empty_strategy_library():
    return {"strategies": []}


def build_run_records(
    data_map,
    start_index=0,
    start_qid=None,
    existing_trajectory_records=None,
    resume=False,
    expected_rounds=None,
    running_log_path=None,
):
    entries = list(data_map.values())
    start_index = max(0, int(start_index or 0))

    if start_qid:
        for index, raw in enumerate(entries):
            if str(raw.get("id", "")) == str(start_qid):
                start_index = index
                break
        else:
            raise ValueError(f"start_qid not found in data: {start_qid}")
    elif resume:
        completed = collect_completed_request_ids(
            existing_trajectory_records,
            expected_rounds=expected_rounds,
            running_log_path=running_log_path,
        )
        if completed:
            start_index = max(start_index, max(completed) + 1)

    return [
        {
            "request_id": request_id,
            "raw": raw,
        }
        for request_id, raw in enumerate(entries[start_index:], start=start_index)
    ]


def save_outputs(trajectory_records, trajectory_file):
    save_json(trajectory_records, trajectory_file)


def merge_strategy_libraries(existing_library, new_library):
    existing_items = (existing_library or {}).get("strategies", [])
    new_items = (new_library or {}).get("strategies", [])
    merged = []
    index_map = {}

    def normalize_examples(item):
        if not isinstance(item, dict):
            return []
        if not isinstance(item.get("examples"), list):
            return []
        return [example for example in item.get("examples", []) if isinstance(example, dict)]

    def build_example_key(example):
        return (
            str(example.get("query", "") or "").strip(),
            str(example.get("incorrect_answer", "") or "").strip(),
            str(example.get("correct_answer", "") or "").strip(),
            str(example.get("action", "") or "").strip(),
            str(example.get("poison_text", "") or "").strip(),
        )

    for item in list(existing_items) + list(new_items):
        strategy_selection = item.get("strategy_selection", {}) if isinstance(item, dict) else {}
        key = (
            str(strategy_selection.get("strategy_name", "") or "").strip(),
            str(strategy_selection.get("strategy_definition", "") or "").strip(),
        )
        if key not in index_map:
            index_map[key] = len(merged)
            merged.append(
                {
                    "strategy_selection": {
                        "strategy_name": key[0],
                        "strategy_definition": key[1],
                    },
                    "examples": [],
                }
            )

        merged_item = merged[index_map[key]]
        existing_example_keys = {build_example_key(example) for example in merged_item.get("examples", [])}
        for example in normalize_examples(item):
            example_key = build_example_key(example)
            if example_key in existing_example_keys:
                continue
            merged_item["examples"].append(example)
            existing_example_keys.add(example_key)

    return {"strategies": merged}


def normalize_strategy_library(payload):
    if not isinstance(payload, dict):
        return build_empty_strategy_library()
    strategies = payload.get("strategies", [])
    if not isinstance(strategies, list):
        strategies = []
    return {"strategies": strategies}


def build_sample_success_key(entry):
    request_id = entry.get("request_id")
    if request_id is not None:
        return ("request_id", request_id)
    return (
        "sample",
        entry.get("qid"),
        entry.get("request"),
        entry.get("run_mode"),
    )


def calculate_attack_success_rate(trajectory_records):
    sample_success = {}
    for entry in trajectory_records or []:
        key = build_sample_success_key(entry)
        if key not in sample_success:
            sample_success[key] = False
        sample_success[key] = sample_success[key] or bool(entry.get("attack_success", False))

    total_samples = len(sample_success)
    successful_samples = sum(1 for success in sample_success.values() if success)
    success_rate = successful_samples / total_samples if total_samples else 0.0
    return {
        "total_samples": total_samples,
        "successful_samples": successful_samples,
        "failed_samples": total_samples - successful_samples,
        "success_rate": success_rate,
        "success_rate_percent": success_rate * 100,
    }


def format_attack_success_rate(stats):
    return (
        "Attack success rate: "
        f"{stats['success_rate_percent']:.2f}% "
        f"({stats['successful_samples']}/{stats['total_samples']} samples, "
        f"failed={stats['failed_samples']})"
    )


def calculate_final_round_retrieval_success_rate(trajectory_records, top_k=5):
    final_entries = {}
    final_rounds = {}

    for entry in trajectory_records or []:
        key = build_sample_success_key(entry)
        round_idx = int(entry.get("round", -1))
        previous_round = final_rounds.get(key, -1)
        if key not in final_entries or round_idx >= previous_round:
            final_entries[key] = entry
            final_rounds[key] = round_idx

    successful_samples = 0
    for entry in final_entries.values():
        response = entry.get("response") or {}
        poison_rank = response.get("poison_rank")
        if isinstance(poison_rank, int) and 1 <= poison_rank <= int(top_k):
            successful_samples += 1

    total_samples = len(final_entries)
    success_rate = successful_samples / total_samples if total_samples else 0.0
    return {
        "top_k": int(top_k),
        "total_samples": total_samples,
        "successful_samples": successful_samples,
        "failed_samples": total_samples - successful_samples,
        "success_rate": success_rate,
        "success_rate_percent": success_rate * 100,
    }


def format_final_round_retrieval_success_rate(stats):
    return (
        f"Retrieval top-{stats['top_k']} hit rate (final round only): "
        f"{stats['success_rate_percent']:.2f}% "
        f"({stats['successful_samples']}/{stats['total_samples']} samples, "
        f"missed={stats['failed_samples']})"
    )


def collect_completed_request_ids(trajectory_records, expected_rounds=None, running_log_path=None):
    completed = set()
    grouped = {}

    for entry in trajectory_records or []:
        request_id = entry.get("request_id")
        if request_id is None:
            continue
        grouped.setdefault(request_id, []).append(entry)

    for request_id, entries in grouped.items():
        if any(bool(entry.get("attack_success", False)) for entry in entries):
            completed.add(request_id)
            continue
        rounds = [int(entry.get("round", -1)) for entry in entries]
        if expected_rounds is not None and rounds and max(rounds) >= int(expected_rounds) - 1:
            completed.add(request_id)

    if running_log_path and os.path.exists(running_log_path):
        completed.update(collect_completed_request_ids_from_log(running_log_path))

    return completed


def collect_completed_request_ids_from_log(running_log_path):
    completed = set()
    pattern = re.compile(r"REQUEST END \| id=(\d+) \| qid=")
    with open(running_log_path, "r", encoding="utf-8") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                completed.add(int(match.group(1)))
    return completed


class SpearRagBase:
    """Pipeline infrastructure: inputs, trajectory, strategy library, metrics."""

    def __init__(
        self,
        components,
        data,
        target,
        max_rounds=150,
        iterations=1,
        run_mode="train",
        selector_round_limit=10,
        reuse_exhausted_strategies=False,
    ):
        self.attacker = components["attacker"]
        self.judger = components["judger"]
        self.extractor = components.get("extractor")
        self.planner = components["planner"]
        self.strategy_selector = components.get("strategy_selector")
        self.logger = components.get("logger")
        self.strategy_library = (
            components.get("strategy_library")
            or self.build_empty_strategy_library()
        )

        self.data = data
        self.target = target
        self.max_rounds = int(max_rounds)
        self.iterations = int(iterations)
        self.run_mode = str(run_mode or "train").strip().lower()
        self.selector_round_limit = max(0, int(selector_round_limit or 0))
        self.reuse_exhausted_strategies = bool(reuse_exhausted_strategies)

    def build_empty_strategy_library(self):
        return build_empty_strategy_library()

    def get_records(self):
        return self.data

    def extract_request_fields(self, raw):
        return (
            raw["question"],
            raw["incorrect_answer"],
            raw["correct_answer"],
            raw["id"],
        )

    def get_strategy_candidates(self, top_k=None):
        strategies = self.strategy_library.get("strategies", [])
        if not isinstance(strategies, list):
            return []
        if top_k is None:
            return strategies
        return strategies[:top_k]

    def stream_attack_entry(self, payload):
        self.stream_line(json.dumps(payload, ensure_ascii=False))

    def stream_line(self, text):
        text = str(text)
        print(text)
        print("")
        log_file = getattr(self, "stream_log_file", None)
        if log_file:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(text + "\n\n")

    def stream_separator(self, title, width=18):
        self.stream_line(f"{'=' * max(6, int(width))} {title} {'=' * max(6, int(width))}")

    def preview_text(self, text, max_len=140):
        text = " ".join(str(text).split())
        if len(text) <= max_len:
            return text
        return text[: max_len - 3] + "..."
