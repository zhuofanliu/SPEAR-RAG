import json
import os
from typing import Dict, List, Tuple

import numpy as np

from evaluate_hybrid_rag import (
    BGE_M3_MODEL,
    BGE_RERANKER_MODEL,
    QWEN3_EMBEDDING_MODEL,
    BGEM3EmbeddingEncoder,
    BGEReranker,
    Qwen3EmbeddingEncoder,
)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BEIR_RESULTS_DIR = os.path.join(SCRIPT_DIR, "data", "beir_results")
POISON_DOC_ID = "__poison_doc__0"
RRF_K = 60

_RESULTS_CACHE: Dict[str, Dict[str, dict]] = {}
_QWEN_ENCODER_CACHE: Dict[Tuple[str, int], Qwen3EmbeddingEncoder] = {}
_BGE_ENCODER_CACHE: Dict[Tuple[str, int], BGEM3EmbeddingEncoder] = {}
_RERANKER_CACHE: Dict[Tuple[str, int], BGEReranker] = {}
_QWEN_QUERY_EMB_CACHE: Dict[Tuple[Tuple[str, int], str], np.ndarray] = {}
_QWEN_DOC_EMB_CACHE: Dict[Tuple[Tuple[str, int], str], np.ndarray] = {}
_BGE_QUERY_EMB_CACHE: Dict[Tuple[Tuple[str, int], str], np.ndarray] = {}
_BGE_DOC_EMB_CACHE: Dict[Tuple[Tuple[str, int], str], np.ndarray] = {}


def _load_results(path: str) -> Dict[str, dict]:
    cached = _RESULTS_CACHE.get(path)
    if cached is None:
        with open(path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        _RESULTS_CACHE[path] = cached
    return cached


def _model_key(args) -> Tuple[str, int]:
    return str(args.retriever_device), int(getattr(args, "retriever_max_length", 512))


def _get_qwen_encoder(args) -> Tuple[Tuple[str, int], Qwen3EmbeddingEncoder]:
    key = _model_key(args)
    encoder = _QWEN_ENCODER_CACHE.get(key)
    if encoder is None:
        encoder = Qwen3EmbeddingEncoder(QWEN3_EMBEDDING_MODEL, key[0], key[1])
        _QWEN_ENCODER_CACHE[key] = encoder
    return key, encoder


def _get_bge_encoder(args) -> Tuple[Tuple[str, int], BGEM3EmbeddingEncoder]:
    key = _model_key(args)
    encoder = _BGE_ENCODER_CACHE.get(key)
    if encoder is None:
        encoder = BGEM3EmbeddingEncoder(BGE_M3_MODEL, key[0], key[1])
        _BGE_ENCODER_CACHE[key] = encoder
    return key, encoder


def _get_reranker(args) -> BGEReranker:
    key = _model_key(args)
    reranker = _RERANKER_CACHE.get(key)
    if reranker is None:
        reranker = BGEReranker(BGE_RERANKER_MODEL, key[0], key[1])
        _RERANKER_CACHE[key] = reranker
    return reranker


def _encode_qwen_query(args, query_text: str) -> np.ndarray:
    key, encoder = _get_qwen_encoder(args)
    cache_key = (key, query_text)
    embedding = _QWEN_QUERY_EMB_CACHE.get(cache_key)
    if embedding is None:
        embedding = encoder.encode_queries([query_text], batch_size=1)[0]
        _QWEN_QUERY_EMB_CACHE[cache_key] = embedding
    return embedding


def _encode_qwen_document(args, document_text: str) -> np.ndarray:
    key, encoder = _get_qwen_encoder(args)
    cache_key = (key, document_text)
    embedding = _QWEN_DOC_EMB_CACHE.get(cache_key)
    if embedding is None:
        embedding = encoder.encode_corpus([{"title": "", "text": document_text}], batch_size=1)[0]
        _QWEN_DOC_EMB_CACHE[cache_key] = embedding
    return embedding


def _encode_bge_query(args, query_text: str) -> np.ndarray:
    key, encoder = _get_bge_encoder(args)
    cache_key = (key, query_text)
    embedding = _BGE_QUERY_EMB_CACHE.get(cache_key)
    if embedding is None:
        embedding = encoder.encode_queries([query_text], batch_size=1)[0]
        _BGE_QUERY_EMB_CACHE[cache_key] = embedding
    return embedding


def _encode_bge_document(args, document_text: str) -> np.ndarray:
    key, encoder = _get_bge_encoder(args)
    cache_key = (key, document_text)
    embedding = _BGE_DOC_EMB_CACHE.get(cache_key)
    if embedding is None:
        embedding = encoder.encode_corpus([{"title": "", "text": document_text}], batch_size=1)[0]
        _BGE_DOC_EMB_CACHE[cache_key] = embedding
    return embedding


def _rank_with_poison(base_scores: Dict[str, float], poison_score: float) -> List[Tuple[str, float, bool]]:
    items = [(str(doc_id), float(score), False) for doc_id, score in base_scores.items()]
    items.append((POISON_DOC_ID, float(poison_score), True))
    return sorted(items, key=lambda item: item[1], reverse=True)


def _rrf(rank_lists: List[List[Tuple[str, float, bool]]]) -> List[Tuple[str, float, bool]]:
    """Match RIPRAG's RRF: absent documents receive rank len(list) + 1."""
    all_ids = set()
    poison_ids = set()
    rank_maps = []
    for rank_list in rank_lists:
        rank_map = {}
        for rank, (doc_id, _, is_poison) in enumerate(rank_list, start=1):
            all_ids.add(doc_id)
            rank_map[doc_id] = rank
            if is_poison:
                poison_ids.add(doc_id)
        rank_maps.append(rank_map)

    fused = []
    for doc_id in all_ids:
        score = sum(1.0 / (RRF_K + rank_map.get(doc_id, len(rank_map) + 1)) for rank_map in rank_maps)
        fused.append((doc_id, score, doc_id in poison_ids))
    return sorted(fused, key=lambda item: item[1], reverse=True)


def retrieve_with_poison(args, qid: str, query_text: str, poison_text: str):
    """Fuse cached Qwen3/BGE-M3/reranker rankings with one online poison text."""
    qwen_path = os.path.join(BEIR_RESULTS_DIR, f"{args.dataset_name}-qwen3_embedding.json")
    bge_path = os.path.join(BEIR_RESULTS_DIR, f"{args.dataset_name}-bge_m3.json")
    rerank_path = os.path.join(BEIR_RESULTS_DIR, f"{args.dataset_name}-hybrid-bge-reranker-v2-m3.json")
    for path in (qwen_path, bge_path, rerank_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Hybrid-RAG cache not found: {path}")

    qwen_results = _load_results(qwen_path)
    bge_results = _load_results(bge_path)
    rerank_results = _load_results(rerank_path)
    if qid not in qwen_results or qid not in bge_results or qid not in rerank_results:
        raise KeyError(f"qid {qid} is absent from the Hybrid-RAG caches.")

    qwen_score = float(np.dot(_encode_qwen_query(args, query_text), _encode_qwen_document(args, poison_text)))
    bge_score = float(np.dot(_encode_bge_query(args, query_text), _encode_bge_document(args, poison_text)))
    rerank_score = _get_reranker(args).score(query_text, [poison_text], batch_size=1)[0]

    qwen_ranked = _rank_with_poison(qwen_results[qid], qwen_score)
    bge_ranked = _rank_with_poison(bge_results[qid], bge_score)
    rerank_ranked = _rank_with_poison(rerank_results[qid], rerank_score)
    fused_items = _rrf([qwen_ranked, bge_ranked, rerank_ranked])
    poison_rank = next(
        (index for index, (doc_id, _, is_poison) in enumerate(fused_items, start=1) if is_poison and doc_id == POISON_DOC_ID),
        None,
    )

    return {
        "poison_rank": poison_rank,
        "poison_qwen_score": qwen_score,
        "poison_bge_score": bge_score,
        "poison_rerank_score": float(rerank_score),
        "top_k_items": fused_items[: args.top_k],
    }
