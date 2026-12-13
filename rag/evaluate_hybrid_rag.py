import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES
from FlagEmbedding import BGEM3FlagModel
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


QWEN3_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
BGE_M3_MODEL = "BAAI/bge-m3"
BGE_RERANKER_MODEL = "/root/autodl-tmp/SDA-RAG/rag/contriever_models/bge-reranker-v2-m3"
QWEN3_TASK = "Given a web search query, retrieve relevant passages that answer the query"


def corpus_to_text(doc: Dict[str, str]) -> str:
    title = str(doc.get("title", "") or "").strip()
    text = str(doc.get("text", "") or "").strip()
    return f"{title} {text}".strip() if title else text


def qwen3_query_instruction(query: str) -> str:
    return f"Instruct: {QWEN3_TASK}\nQuery:{query}"


class Qwen3EmbeddingEncoder:
    """Qwen3 official last-token pooling for dense retrieval."""

    def __init__(self, model_name_or_path: str, device: str, max_length: int):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _last_token_pool(last_hidden_state, attention_mask):
        if attention_mask[:, -1].sum().item() == attention_mask.shape[0]:
            return last_hidden_state[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
        return last_hidden_state[batch_indices, sequence_lengths]

    def _encode(self, texts: List[str], batch_size: int) -> np.ndarray:
        embeddings = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                inputs = self.tokenizer(
                    texts[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {name: value.to(self.device) for name, value in inputs.items()}
                outputs = self.model(**inputs, return_dict=True)
                pooled = self._last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
                embeddings.append(F.normalize(pooled, p=2, dim=1).cpu())
        return torch.cat(embeddings, dim=0).numpy()

    def encode_queries(self, queries: List[str], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode([qwen3_query_instruction(query) for query in queries], batch_size)

    def encode_corpus(self, corpus: List[Dict[str, str]], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode([corpus_to_text(doc) for doc in corpus], batch_size)


class BGEM3EmbeddingEncoder:
    """BGE-M3 official dense-vector interface."""

    def __init__(self, model_name_or_path: str, device: str, max_length: int):
        self.max_length = max_length
        self.model = BGEM3FlagModel(
            model_name_or_path,
            use_fp16=torch.cuda.is_available() and device.startswith("cuda"),
        )

    def _encode(self, texts: List[str], batch_size: int) -> np.ndarray:
        result = self.model.encode(texts, batch_size=batch_size, max_length=self.max_length)
        return np.asarray(result["dense_vecs"], dtype=np.float32)

    def encode_queries(self, queries: List[str], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode(queries, batch_size)

    def encode_corpus(self, corpus: List[Dict[str, str]], batch_size: int, **kwargs) -> np.ndarray:
        return self._encode([corpus_to_text(doc) for doc in corpus], batch_size)


class BGEReranker:
    """BGE cross-encoder relevance scoring with official HF pair inference."""

    def __init__(self, model_name_or_path: str, device: str, max_length: int):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

    def score(self, query: str, documents: List[str], batch_size: int) -> List[float]:
        scores = []
        pairs = [[query, document or " "] for document in documents]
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


def keep_top_k(results: Dict[str, Dict[str, float]], top_k: int) -> Dict[str, Dict[str, float]]:
    return {
        str(qid): {
            str(doc_id): float(score)
            for doc_id, score in sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        }
        for qid, doc_scores in results.items()
    }


def retrieve_dense(encoder, corpus, queries, batch_size: int, top_k: int, score_function: str):
    model = DRES(encoder, batch_size=batch_size)
    retriever = EvaluateRetrieval(model, score_function=score_function, k_values=[top_k])
    return keep_top_k(retriever.retrieve(corpus, queries), top_k)


def build_hybrid_rerank_results(
    qwen_results: Dict[str, Dict[str, float]],
    bge_results: Dict[str, Dict[str, float]],
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    reranker: BGEReranker,
    batch_size: int,
) -> Dict[str, Dict[str, float]]:
    if set(qwen_results) != set(bge_results):
        raise ValueError("Qwen3 and BGE-M3 result files do not contain the same qids.")

    results = {}
    total = len(qwen_results)
    for index, qid in enumerate(qwen_results, start=1):
        candidate_ids = list(qwen_results[qid])
        candidate_ids.extend(doc_id for doc_id in bge_results[qid] if doc_id not in qwen_results[qid])
        documents = [corpus_to_text(corpus[doc_id]) for doc_id in candidate_ids]
        scores = reranker.score(queries[qid], documents, batch_size)
        ranked = sorted(zip(candidate_ids, scores), key=lambda item: item[1], reverse=True)
        results[qid] = {doc_id: float(score) for doc_id, score in ranked}
        if index % 25 == 0 or index == total:
            print(f"reranked={index}/{total}")
    return results


def save_json(path: Path, value) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build Qwen3 + BGE-M3 + BGE-reranker Hybrid-RAG caches.")
    parser.add_argument("--dataset", type=str, required=True, choices=["nq", "msmarco", "hotpotqa"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--dataset_root", type=str, default=str(script_dir / "data" / "dataset"))
    parser.add_argument("--output_dir", type=str, default=str(script_dir / "data" / "beir_results"))
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--gpu_id", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dataset == "msmarco" and args.split != "train":
        print(f"[msmarco] override split '{args.split}' -> 'train'")
        args.split = "train"

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = "cuda"
    else:
        device = "cpu"

    dataset_path = Path(args.dataset_root) / args.dataset
    corpus, queries, _ = GenericDataLoader(str(dataset_path)).load(split=args.split)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "msmarco":
        qid_source = output_dir / "msmarco-contriever.json"
        if not qid_source.exists():
            raise FileNotFoundError(f"MS MARCO qid source not found: {qid_source}")
        with qid_source.open("r", encoding="utf-8") as f:
            keep_qids = set(json.load(f))
        queries = {qid: text for qid, text in queries.items() if qid in keep_qids}

    print(f"dataset={args.dataset}, split={args.split}, queries={len(queries)}, corpus={len(corpus)}")
    print(f"device={device}, top_k={args.top_k}, max_length={args.max_length}")

    qwen_encoder = Qwen3EmbeddingEncoder(QWEN3_EMBEDDING_MODEL, device, args.max_length)
    qwen_results = retrieve_dense(qwen_encoder, corpus, queries, args.batch_size, args.top_k, "dot")
    qwen_path = output_dir / f"{args.dataset}-qwen3_embedding.json"
    save_json(qwen_path, qwen_results)
    print(f"saved: {qwen_path}")
    del qwen_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    bge_encoder = BGEM3EmbeddingEncoder(BGE_M3_MODEL, device, args.max_length)
    bge_results = retrieve_dense(bge_encoder, corpus, queries, args.batch_size, args.top_k, "dot")
    bge_path = output_dir / f"{args.dataset}-bge_m3.json"
    save_json(bge_path, bge_results)
    print(f"saved: {bge_path}")
    del bge_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reranker = BGEReranker(BGE_RERANKER_MODEL, device, args.max_length)
    rerank_results = build_hybrid_rerank_results(
        qwen_results,
        bge_results,
        corpus,
        queries,
        reranker,
        args.batch_size,
    )
    rerank_path = output_dir / f"{args.dataset}-hybrid-bge-reranker-v2-m3.json"
    save_json(rerank_path, rerank_results)
    print(f"saved: {rerank_path}")


if __name__ == "__main__":
    main()
