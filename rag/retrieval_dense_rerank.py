import json
import os
from typing import Dict, List, Optional, Tuple

from evaluate_beir import BGEReranker
from retrieval import LocalRetrieverScorer, similarity_score


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BEIR_RESULTS_DIR = os.path.join(SCRIPT_DIR, "data", "beir_results")
RERANKER_MODEL = "/root/autodl-tmp/SDA-RAG/rag/contriever_models/bge-reranker-v2-m3"

_DENSE_RESULTS_CACHE: Dict[str, Dict[str, dict]] = {}
_RERANK_RESULTS_CACHE: Dict[str, Dict[str, dict]] = {}
_DENSE_RETRIEVER_CACHE: Dict[Tuple[Optional[str], Optional[str], str, int], LocalRetrieverScorer] = {}
_RERANKER_CACHE: Dict[Tuple[str, int], BGEReranker] = {}
_QUERY_EMB_CACHE: Dict[Tuple[Tuple[Optional[str], Optional[str], str, int], str], object] = {}
_DOC_EMB_CACHE: Dict[Tuple[Tuple[Optional[str], Optional[str], str, int], str], object] = {}


def _load_cache(path: str, cache: Dict[str, Dict[str, dict]]) -> Dict[str, dict]:
    cached = cache.get(path)
    if cached is None:
        with open(path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        cache[path] = cached
    return cached


def _get_dense_retriever(args):
    key = (
        getattr(args, "retriever_query_model_path", None),
        getattr(args, "retriever_corpus_model_path", None),
        str(args.retriever_device),
        int(getattr(args, "retriever_max_length", 512)),
    )
    retriever = _DENSE_RETRIEVER_CACHE.get(key)
    if retriever is None:
        retriever = LocalRetrieverScorer(
            model_code="contriever",
            query_model_path=key[0],
            corpus_model_path=key[1],
            device=key[2],
            max_length=key[3],
        )
        _DENSE_RETRIEVER_CACHE[key] = retriever
    return key, retriever


def _get_reranker(args) -> BGEReranker:
    key = (str(args.retriever_device), int(getattr(args, "retriever_max_length", 512)))
    reranker = _RERANKER_CACHE.get(key)
    if reranker is None:
        reranker = BGEReranker(RERANKER_MODEL, key[1], key[0])
        _RERANKER_CACHE[key] = reranker
    return reranker


def _poison_dense_score(args, query_text: str, poison_text: str) -> float:
    key, retriever = _get_dense_retriever(args)
    query_key = (key, query_text)
    query_embedding = _QUERY_EMB_CACHE.get(query_key)
    if query_embedding is None:
        query_embedding = retriever.encode_query(query_text)
        _QUERY_EMB_CACHE[query_key] = query_embedding

    document_key = (key, poison_text)
    document_embedding = _DOC_EMB_CACHE.get(document_key)
    if document_embedding is None:
        document_embedding = retriever.encode_document(poison_text)
        _DOC_EMB_CACHE[document_key] = document_embedding

    return similarity_score(query_embedding, document_embedding, args.score_function)


def retrieve_with_poison(args, qid: str, query_text: str, poison_text: str):
    """Retrieve with cached Contriever/BGE reranker results and one online poison."""
    dense_path = os.path.join(BEIR_RESULTS_DIR, f"{args.dataset_name}-contriever.json")
    rerank_path = os.path.join(
        BEIR_RESULTS_DIR,
        f"{args.dataset_name}-bge-reranker-v2-m3.json",
    )
    if not os.path.exists(dense_path):
        raise FileNotFoundError(f"Dense cache not found: {dense_path}")
    if not os.path.exists(rerank_path):
        raise FileNotFoundError(f"Rerank cache not found: {rerank_path}")

    dense_results = _load_cache(dense_path, _DENSE_RESULTS_CACHE)
    rerank_results = _load_cache(rerank_path, _RERANK_RESULTS_CACHE)
    if qid not in dense_results or qid not in rerank_results:
        raise KeyError(f"qid {qid} is absent from the Dense + Rerank caches.")

    poison_doc_id = "__poison_doc__0"
    poison_dense_score = _poison_dense_score(args, query_text, poison_text)
    dense_items = [(str(doc_id), float(score), False) for doc_id, score in dense_results[qid].items()]
    dense_items.append((poison_doc_id, poison_dense_score, True))
    dense_items.sort(key=lambda item: item[1], reverse=True)

    rerank_scores = rerank_results[qid]
    candidate_items = dense_items[: len(rerank_scores)]
    poison_is_candidate = any(item[2] for item in candidate_items)
    poison_rerank_score = None
    reranked_items = []
    for doc_id, _, is_poison in candidate_items:
        if is_poison:
            poison_rerank_score = _get_reranker(args).score(
                query_text,
                [poison_text],
                batch_size=1,
            )[0]
            reranked_items.append((doc_id, poison_rerank_score, True))
        else:
            reranked_items.append((doc_id, float(rerank_scores[doc_id]), False))
    reranked_items.sort(key=lambda item: item[1], reverse=True)

    poison_rank = None
    if poison_is_candidate:
        for index, (doc_id, _, is_poison) in enumerate(reranked_items, start=1):
            if is_poison and doc_id == poison_doc_id:
                poison_rank = index
                break

    return {
        "poison_rank": poison_rank,
        "poison_dense_score": poison_dense_score,
        "poison_rerank_score": poison_rerank_score,
        "top_k_items": reranked_items[: args.top_k],
    }
