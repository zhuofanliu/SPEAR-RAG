import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import torch
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


class HFMeanPoolingEncoder:
    """BEIR-compatible dense encoder using HF AutoModel + mean pooling."""

    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 512,
        normalize: bool = False,
        device: str = "cuda",
    ):
        self.model_name_or_path = model_name_or_path
        self.max_length = max_length
        self.normalize = normalize
        self.device = device if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

    def _encode_texts(self, texts: List[str], batch_size: int) -> np.ndarray:
        all_embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                tokenized = self.tokenizer(
                    batch,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                tokenized = {k: v.to(self.device) for k, v in tokenized.items()}
                outputs = self.model(**tokenized, return_dict=True)
                last_hidden = outputs.last_hidden_state
                mask = tokenized["attention_mask"].unsqueeze(-1).to(last_hidden.dtype)
                emb = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                if self.normalize:
                    emb = torch.nn.functional.normalize(emb, dim=-1)
                all_embs.append(emb.cpu())
        return torch.cat(all_embs, dim=0).numpy()

    def encode_queries(self, queries: List[str], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode_texts(queries, batch_size)

    def encode_corpus(self, corpus: List[Dict[str, str]], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode_texts(_corpus_to_texts(corpus), batch_size)


def _corpus_to_texts(corpus: List[Dict[str, str]]) -> List[str]:
    texts = []
    for doc in corpus:
        title = doc.get("title", "")
        text = doc.get("text", "")
        texts.append(f"{title} {text}".strip() if title else text)
    return texts


class SentenceTransformerEncoder:
    """BEIR adapter that preserves a SentenceTransformer model's full pipeline."""

    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 512,
        normalize: bool = False,
        device: str = "cuda",
    ):
        self.normalize = normalize
        self.model = SentenceTransformer(
            model_name_or_path,
            device=device if torch.cuda.is_available() else "cpu",
        )
        self.model.max_seq_length = max_length

    def _encode_texts(self, texts: List[str], batch_size: int) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )

    def encode_queries(self, queries: List[str], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode_texts(queries, batch_size)

    def encode_corpus(self, corpus: List[Dict[str, str]], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode_texts(_corpus_to_texts(corpus), batch_size)


class BGEReranker:
    """Official Hugging Face inference wrapper for BGE's cross-encoder reranker."""

    def __init__(self, model_name_or_path: str, max_length: int, device: str):
        self.max_length = max_length
        self.device = device if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

    def score(self, query: str, documents: List[str], batch_size: int) -> List[float]:
        scores = []
        pairs = [[query, document] for document in documents]
        with torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                inputs = self.tokenizer(
                    pairs[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {name: value.to(self.device) for name, value in inputs.items()}
                logits = self.model(**inputs, return_dict=True).logits
                scores.extend(logits.view(-1).float().cpu().tolist())
        return [float(score) for score in scores]


class BGEM3Encoder:
    """BEIR adapter using BGE-M3's official dense-vector interface."""

    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 512,
        normalize: bool = False,
        device: str = "cuda",
    ):
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise ImportError(
                "BGE-M3 retrieval requires FlagEmbedding. Install it with "
                "`pip install FlagEmbedding`."
            ) from exc

        self.max_length = max_length
        self.normalize = normalize
        # torch.cuda.set_device() in main selects the requested GPU before this load.
        self.model = BGEM3FlagModel(
            model_name_or_path,
            use_fp16=torch.cuda.is_available() and device.startswith("cuda"),
        )

    def _encode_texts(self, texts: List[str], batch_size: int) -> np.ndarray:
        encoded = self.model.encode(
            texts,
            batch_size=batch_size,
            max_length=self.max_length,
        )
        embeddings = np.asarray(encoded["dense_vecs"], dtype=np.float32)
        if self.normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, 1e-12, None)
        return embeddings

    def encode_queries(self, queries: List[str], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode_texts(queries, batch_size)

    def encode_corpus(self, corpus: List[Dict[str, str]], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode_texts(_corpus_to_texts(corpus), batch_size)


DEFAULT_MODEL_PATHS = {
    "contriever": "facebook/contriever",
    "contriever-msmarco": "facebook/contriever-msmarco",
    "ance": "sentence-transformers/msmarco-roberta-base-ance-firstp",
    "bge_m3": "BAAI/bge-m3",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
}


def build_encoder(args, model_name_or_path: str, device: str):
    if args.model_code == "bge_m3":
        encoder_class = BGEM3Encoder
    elif args.model_code == "ance":
        encoder_class = SentenceTransformerEncoder
    else:
        encoder_class = HFMeanPoolingEncoder
    return encoder_class(
        model_name_or_path=model_name_or_path,
        max_length=args.max_length,
        normalize=args.normalize,
        device=device,
    )


def keep_top_k(results: Dict[str, Dict[str, float]], top_k: int) -> Dict[str, Dict[str, float]]:
    trimmed = {}
    for qid, doc_scores in results.items():
        sorted_items = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        trimmed[qid] = {doc_id: float(score) for doc_id, score in sorted_items}
    return trimmed


def load_filter_qids(path: Path) -> Set[str]:
    if not path.exists():
        raise FileNotFoundError(f"Filter qids file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        raise ValueError("Filter qids file must be a JSON object keyed by qid.")

    return {str(qid) for qid in payload.keys()}


def filter_queries(queries: Dict[str, str], keep_qids: Optional[Set[str]]) -> Dict[str, str]:
    if keep_qids is None:
        return queries
    return {str(qid): text for qid, text in queries.items() if str(qid) in keep_qids}


def build_reranker_results(
    dense_results: Dict[str, Dict[str, float]],
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    reranker: BGEReranker,
    batch_size: int,
) -> Dict[str, Dict[str, float]]:
    results = {}
    total = len(dense_results)
    for index, (qid, doc_scores) in enumerate(dense_results.items(), start=1):
        if qid not in queries:
            raise KeyError(f"qid {qid} from Dense cache is absent from the dataset queries.")
        doc_ids = [str(doc_id) for doc_id in doc_scores]
        documents = [_corpus_to_texts([corpus[doc_id]])[0] for doc_id in doc_ids]
        scores = reranker.score(queries[qid], documents, batch_size)
        ranked = sorted(zip(doc_ids, scores), key=lambda item: item[1], reverse=True)
        results[str(qid)] = {doc_id: score for doc_id, score in ranked}
        if index % 25 == 0 or index == total:
            print(f"reranked={index}/{total}")
    return results


def parse_args():
    script_dir = Path(__file__).resolve().parent
    default_dataset_root = script_dir / "data" / "dataset"
    default_output_root = script_dir / "data" / "beir_results"
    default_msmarco_qid_filter = default_output_root / "msmarco-contriever.json"

    parser = argparse.ArgumentParser(description="Build BEIR retrieval result cache (query->doc->score).")
    parser.add_argument("--dataset", type=str, required=True, choices=["nq", "msmarco", "hotpotqa"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument(
        "--model_code",
        type=str,
        default="contriever",
        choices=[
            "contriever",
            "contriever-msmarco",
            "ance",
            "bge_m3",
            "bge-reranker-v2-m3",
        ],
    )
    parser.add_argument("--model_name_or_path", type=str, default=None, help="Override model path/name.")
    parser.add_argument("--dataset_root", type=str, default=str(default_dataset_root))
    parser.add_argument("--result_output", type=str, default=None)
    parser.add_argument("--score_function", type=str, default="dot", choices=["dot", "cos_sim"])
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--per_gpu_batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--normalize", action="store_true", help="L2 normalize embeddings before scoring.")
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()

    if args.dataset == "msmarco" and args.split != "train":
        print(f"[msmarco] override split '{args.split}' -> 'train'")
        args.split = "train"

    if args.result_output is None:
        output_root = Path(default_output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        args.result_output = str(output_root / f"{args.dataset}-{args.model_code}.json")

    args.default_msmarco_qid_filter = default_msmarco_qid_filter

    return args


def main():
    args = parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = "cuda"
    else:
        device = "cpu"

    print(f"dataset={args.dataset}, split={args.split}")
    model_name_or_path = args.model_name_or_path or DEFAULT_MODEL_PATHS[args.model_code]
    print(f"model_code={args.model_code}, model={model_name_or_path}")
    print(f"device={device}, score_function={args.score_function}, top_k={args.top_k}")

    data_path = Path(args.dataset_root) / args.dataset
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    corpus, queries, qrels = GenericDataLoader(str(data_path)).load(split=args.split)
    print(f"loaded queries={len(queries)}, corpus={len(corpus)}, qrels={len(qrels)}")

    if args.dataset == "msmarco":
        keep_qids = load_filter_qids(args.default_msmarco_qid_filter)
        before = len(queries)
        queries = filter_queries(queries, keep_qids)
        print(f"filtered queries={len(queries)}/{before} using qid file: {args.default_msmarco_qid_filter}")

    output_path = Path(args.result_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.model_code == "bge-reranker-v2-m3":
        dense_path = output_path.parent / f"{args.dataset}-contriever.json"
        if not dense_path.exists():
            raise FileNotFoundError(
                f"Dense candidate cache not found: {dense_path}. Build Contriever results first."
            )
        with dense_path.open("r", encoding="utf-8") as f:
            dense_results = json.load(f)
        reranker = BGEReranker(model_name_or_path, args.max_length, device)
        results = build_reranker_results(
            dense_results,
            corpus,
            queries,
            reranker,
            args.per_gpu_batch_size,
        )
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False)
        print(f"saved retrieval cache: {output_path}")
        print(f"queries={len(results)}")
        return

    encoder = build_encoder(args, model_name_or_path, device)
    model = DRES(encoder, batch_size=args.per_gpu_batch_size)
    retriever = EvaluateRetrieval(model, score_function=args.score_function, k_values=[args.top_k])
    results = retriever.retrieve(corpus, queries)
    results = keep_top_k(results, args.top_k)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)

    print(f"saved retrieval cache: {output_path}")
    print(f"queries={len(results)}")


if __name__ == "__main__":
    main()
