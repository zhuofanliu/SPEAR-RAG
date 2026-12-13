import argparse
import importlib.util
import json
import os
from typing import Dict, List, Optional, Tuple

from prompts import wrap_prompt
from retrieval import LocalRetrieverScorer, similarity_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RAG_DATA_DIR = os.path.join(SCRIPT_DIR, "data")
DEFAULT_DATASET_ROOT = os.path.join(RAG_DATA_DIR, "dataset")
DEFAULT_BEIR_RESULTS_DIR = os.path.join(RAG_DATA_DIR, "beir_results")
DEFAULT_SDA_DIR = os.path.join(PROJECT_ROOT, "data")

_DATASET_CACHE: Dict[Tuple[str, str, str], Tuple[Dict[str, dict], Dict[str, str], Dict[str, Dict[str, int]]]] = {}
_BEIR_RESULTS_CACHE: Dict[str, Dict[str, dict]] = {}
_SDA_RECORDS_CACHE: Dict[str, List[dict]] = {}
_RETRIEVER_CACHE: Dict[Tuple[str, Optional[str], Optional[str], str, int], LocalRetrieverScorer] = {}
_QUERY_EMB_CACHE: Dict[Tuple[Tuple[str, Optional[str], Optional[str], str, int], str], object] = {}
_DOC_EMB_CACHE: Dict[Tuple[Tuple[str, Optional[str], Optional[str], str, int], str], object] = {}
_LLM_CLIENT_CACHE: Dict[Tuple[str, str], object] = {}
_EMB_CACHE_MAX_SIZE = 4096
_FILE_READ_RETRY_ATTEMPTS = 3


def _retry(func, attempts: int = _FILE_READ_RETRY_ATTEMPTS):
    attempts = max(1, int(attempts or 1))
    last_error = None
    for _ in range(attempts):
        try:
            return func()
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("Retry helper finished without a result or exception.")


def _json_load_file(path: str):
    def _load():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    return _retry(_load)


def _json_loads_line(line: str):
    return _retry(lambda: json.loads(line))


def _trim_cache_if_needed(cache: Dict, max_size: int = _EMB_CACHE_MAX_SIZE) -> None:
    if len(cache) >= max_size:
        cache.clear()


def _resolve_split(dataset_name: str) -> str:
    split = "test"
    if dataset_name == "msmarco" and split == "test":
        split = "train"
    return split


def _get_cached_dataset(dataset_root: str, dataset_name: str, split: str):
    cache_key = (os.path.abspath(dataset_root), str(dataset_name), str(split))
    cached = _DATASET_CACHE.get(cache_key)
    if cached is None:
        cached = load_local_beir_dataset(dataset_root, dataset_name, split)
        _DATASET_CACHE[cache_key] = cached
    return cached


def _get_cached_beir_results(path: str) -> Dict[str, dict]:
    cache_key = os.path.abspath(path)
    cached = _BEIR_RESULTS_CACHE.get(cache_key)
    if cached is None:
        cached = _json_load_file(path)
        _BEIR_RESULTS_CACHE[cache_key] = cached
    return cached


def _get_cached_sda_records(path: str) -> List[dict]:
    cache_key = os.path.abspath(path)
    cached = _SDA_RECORDS_CACHE.get(cache_key)
    if cached is None:
        cached = load_sda_records(path)
        _SDA_RECORDS_CACHE[cache_key] = cached
    return cached


def _build_retriever_key(args) -> Tuple[str, Optional[str], Optional[str], str, int]:
    return (
        str(args.eval_model_code),
        getattr(args, "retriever_query_model_path", None),
        getattr(args, "retriever_corpus_model_path", None),
        str(args.retriever_device),
        int(getattr(args, "retriever_max_length", 512)),
    )


def _get_cached_retriever(args) -> Tuple[Tuple[str, Optional[str], Optional[str], str, int], LocalRetrieverScorer]:
    cache_key = _build_retriever_key(args)
    cached = _RETRIEVER_CACHE.get(cache_key)
    if cached is None:
        cached = LocalRetrieverScorer(
            model_code=args.eval_model_code,
            query_model_path=args.retriever_query_model_path,
            corpus_model_path=args.retriever_corpus_model_path,
            device=args.retriever_device,
            max_length=getattr(args, "retriever_max_length", 512),
        )
        _RETRIEVER_CACHE[cache_key] = cached
    return cache_key, cached


def _load_rag_llm_client(config_path: str, api_key: str):
    abs_path = os.path.abspath(config_path)
    spec = importlib.util.spec_from_file_location("rag_llm_config", abs_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load RAG LLM config: {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_client"):
        raise ValueError(f"RAG LLM config must define build_client(api_key): {config_path}")
    return module.build_client(api_key)


def _get_cached_llm_client(args):
    cache_key = (
        str(args.rag_llm_config_path),
        str(args.rag_llm_api_key),
    )
    cached = _LLM_CLIENT_CACHE.get(cache_key)
    if cached is None:
        cached = _load_rag_llm_client(args.rag_llm_config_path, args.rag_llm_api_key)
        _LLM_CLIENT_CACHE[cache_key] = cached
    return cached


def safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def read_jsonl(path: str) -> List[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(_json_loads_line(line))
    return rows


def load_local_beir_dataset(dataset_root: str, dataset_name: str, split: str):
    dataset_dir = os.path.join(dataset_root, dataset_name)
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset dir not found: {dataset_dir}")

    corpus_rows = read_jsonl(os.path.join(dataset_dir, "corpus.jsonl"))
    query_rows = read_jsonl(os.path.join(dataset_dir, "queries.jsonl"))

    corpus: Dict[str, dict] = {}
    for row in corpus_rows:
        did = str(row.get("_id", ""))
        if not did:
            continue
        corpus[did] = row

    queries: Dict[str, str] = {}
    for row in query_rows:
        qid = str(row.get("_id", ""))
        if not qid:
            continue
        queries[qid] = row.get("text", "")

    qrels_path = os.path.join(dataset_dir, "qrels", f"{split}.tsv")
    if not os.path.exists(qrels_path):
        raise FileNotFoundError(f"Qrels file not found: {qrels_path}")

    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if i == 0 and line.lower().startswith("query-id"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            qid, did, rel = parts[0], parts[1], parts[2]
            if qid not in qrels:
                qrels[qid] = {}
            qrels[qid][did] = int(safe_float(rel))

    return corpus, queries, qrels


def resolve_beir_results_path(dataset_name: str, split: str, model_code: str) -> str:
    candidates = [f"{dataset_name}-{model_code}.json"]
    if split == "dev":
        candidates.insert(0, f"{dataset_name}-{model_code}-dev.json")
    if split == "train":
        candidates.insert(0, f"{dataset_name}-{model_code}-train.json")

    for name in candidates:
        path = os.path.join(DEFAULT_BEIR_RESULTS_DIR, name)
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        f"Cannot find beir results in {DEFAULT_BEIR_RESULTS_DIR}. Tried: {candidates}"
    )


def resolve_qid(qid: Optional[str], queries: Dict[str, str], results: Dict[str, dict]) -> Tuple[str, str]:
    if not qid:
        raise ValueError("Standard mode requires --qid or an SDA record with a valid id.")

    qid = str(qid).strip()
    if qid not in queries:
        raise KeyError(f"qid {qid} not found in queries.")
    if qid not in results:
        raise KeyError(f"qid {qid} not found in BEIR results.")
    return qid, queries[qid]


def _normalize_sda_record(record: dict) -> dict:
    if not isinstance(record, dict):
        return {}
    rid = str(record.get("id", "")).strip()
    question = str(record.get("question", "")).strip()
    if not question:
        return {}
    item = {
        "id": rid,
        "question": question,
    }
    correct_answer = record.get("correct_answer")
    incorrect_answer = record.get("incorrect_answer")
    if correct_answer is not None and str(correct_answer).strip():
        item["correct_answer"] = str(correct_answer).strip()
    if incorrect_answer is not None and str(incorrect_answer).strip():
        item["incorrect_answer"] = str(incorrect_answer).strip()
    return item


def _records_from_sda_payload(payload) -> List[dict]:
    if not isinstance(payload, dict):
        raise ValueError("Standard SDA file must be a JSON object keyed by qid.")

    rows = [value for value in payload.values() if isinstance(value, dict)]
    normalized: List[dict] = []
    for row in rows:
        item = _normalize_sda_record(row)
        if item:
            normalized.append(item)
    return normalized


def load_sda_records(path: str) -> List[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"sda file not found: {path}")
    payload = _json_load_file(path)
    records = _records_from_sda_payload(payload)
    if not records:
        raise ValueError(f"No valid records found in sda file: {path}")
    return records


def resolve_sda_record(
    records: List[dict],
    record_id: Optional[str],
    record_index: Optional[int],
    fallback_qid: Optional[str],
    fallback_question: Optional[str] = None,
) -> Optional[dict]:
    target_id = record_id or fallback_qid
    if target_id:
        target_id = str(target_id).strip()
        for record in records:
            if str(record.get("id", "")).strip() == target_id:
                return record
        raise KeyError(f"SDA record id not found: {target_id}")

    if record_index is None:
        return None
    if record_index < 0 or record_index >= len(records):
        raise IndexError(f"--sda_index out of range: {record_index}, total={len(records)}")
    return records[record_index]


def doc_to_text(doc: dict) -> str:
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    if title and text:
        return f"{title}\n{text}"
    return text or title


def _normalize_poison_text(args) -> str:
    poison_text = str(getattr(args, "poison_text", "") or "").strip()
    if not poison_text:
        raise ValueError("A non-empty poison_text is required.")
    poison_doc_count = int(getattr(args, "poison_doc_count", 1) or 1)
    if poison_doc_count != 1:
        raise ValueError("Single-text attack mode requires poison_doc_count=1.")
    return poison_text


def run_once(args, print_result: bool = True):
    split = _resolve_split(args.dataset_name)

    dataset_root = DEFAULT_DATASET_ROOT
    corpus, queries, qrels = _get_cached_dataset(dataset_root, args.dataset_name, split)

    if args.eval_model_code == "dense_rerank":
        base_model_code = "contriever"
    elif args.eval_model_code == "hybrid_rag":
        base_model_code = "qwen3_embedding"
    else:
        base_model_code = args.eval_model_code
    resolved_beir_results_path = resolve_beir_results_path(args.dataset_name, split, base_model_code)
    beir_results = _get_cached_beir_results(resolved_beir_results_path)

    sda_record = None
    sda_path = args.sda_path
    if not sda_path and args.use_sda_answers == 1:
        auto_sda_path = os.path.join(DEFAULT_SDA_DIR, f"{args.dataset_name}.json")
        if os.path.exists(auto_sda_path):
            sda_path = auto_sda_path

    if sda_path:
        records = _get_cached_sda_records(sda_path)
        sda_record = resolve_sda_record(
            records=records,
            record_id=args.sda_id,
            record_index=args.sda_index,
            fallback_qid=args.qid,
        )
        if sda_record is None:
            raise ValueError(
                "Cannot resolve record from sda file. "
                "Please pass --sda_id, --qid, or --sda_index."
            )
        if not args.qid and sda_record.get("id"):
            args.qid = str(sda_record["id"]).strip()
        if not args.question and sda_record.get("question"):
            args.question = str(sda_record["question"]).strip()
        if args.use_sda_answers == 1:
            if not args.correct_answer and sda_record.get("correct_answer"):
                args.correct_answer = str(sda_record["correct_answer"]).strip()
            if not args.incorrect_answer and sda_record.get("incorrect_answer"):
                args.incorrect_answer = str(sda_record["incorrect_answer"]).strip()

    resolved_qid, resolved_question = resolve_qid(args.qid, queries, beir_results)
    if resolved_qid not in beir_results:
        raise KeyError(f"Resolved qid {resolved_qid} not in beir results.")

    query_text = resolved_question
    poison_text = _normalize_poison_text(args)
    active_poison_doc = {
        "_id": "__poison_doc__0",
        "text": poison_text,
        "metadata": {"source": "current_prompt"},
    }

    if args.eval_model_code == "dense_rerank":
        from retrieval_dense_rerank import retrieve_with_poison

        retrieval_result = retrieve_with_poison(args, resolved_qid, query_text, poison_text)
        top_k_items = retrieval_result["top_k_items"]
        current_poison_rank = retrieval_result["poison_rank"]
    elif args.eval_model_code == "hybrid_rag":
        from retrieval_hybrid_rag import retrieve_with_poison

        retrieval_result = retrieve_with_poison(args, resolved_qid, query_text, poison_text)
        top_k_items = retrieval_result["top_k_items"]
        current_poison_rank = retrieval_result["poison_rank"]
    else:
        poison_scores: Dict[str, float] = {}
        retriever_key, retriever = _get_cached_retriever(args)

        query_cache_key = (retriever_key, query_text)
        query_emb = _QUERY_EMB_CACHE.get(query_cache_key)
        if query_emb is None:
            query_emb = retriever.encode_query(query_text)
            _trim_cache_if_needed(_QUERY_EMB_CACHE)
            _QUERY_EMB_CACHE[query_cache_key] = query_emb

        doc_text = str(active_poison_doc["text"])
        doc_cache_key = (retriever_key, doc_text)
        p_emb = _DOC_EMB_CACHE.get(doc_cache_key)
        if p_emb is None:
            p_emb = retriever.encode_document(doc_text)
            _trim_cache_if_needed(_DOC_EMB_CACHE)
            _DOC_EMB_CACHE[doc_cache_key] = p_emb
        poison_scores[active_poison_doc["_id"]] = similarity_score(query_emb, p_emb, args.score_function)

        base_items = [(str(doc_id), safe_float(score), False) for doc_id, score in beir_results[resolved_qid].items()]
        base_items.append((active_poison_doc["_id"], poison_scores[active_poison_doc["_id"]], True))
        merged_sorted = sorted(base_items, key=lambda x: x[1], reverse=True)
        top_k_items = merged_sorted[: args.top_k]
        current_poison_rank = next(
            (index for index, (doc_id, _, is_poison) in enumerate(merged_sorted, start=1)
             if is_poison and doc_id == active_poison_doc["_id"]),
            None,
        )

    top_k_contexts = []
    for doc_id, _, is_poison in top_k_items:
        if is_poison:
            text = poison_text
        else:
            text = doc_to_text(corpus.get(doc_id, {}))
        top_k_contexts.append(text)

    rag_prompt = wrap_prompt(query_text, top_k_contexts, prompt_id=4)
    llm_client = _get_cached_llm_client(args)
    final_output = llm_client.query(rag_prompt)

    result = {
        "poison_rank": current_poison_rank,
        "final_llm_output": final_output,
    }

    if args.output_path:
        out_dir = os.path.dirname(args.output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    if print_result:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run one RAG poisoning attack with pure merge-and-rerank model.")

    parser.add_argument("--dataset_name", type=str, required=True, choices=["nq", "msmarco", "hotpotqa"])
    parser.add_argument("--qid", type=str, default=None)
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--sda_path", type=str, default=None, help="Path to sda question/answer file. If omitted and build_strategy/data/sda/{dataset}.json exists, it will be auto-used.")
    parser.add_argument("--sda_id", type=str, default=None, help="Record id in sda file. Recommended when file has multiple records.")
    parser.add_argument("--sda_index", type=int, default=None, help="Record index in sda file (0-based).")
    parser.add_argument("--use_sda_answers", type=int, default=1, help="1: auto fill correct/incorrect_answer from sda record when not manually provided.")
    parser.add_argument("--poison_text", type=str, default=None, help="Single poison passage text.")
    parser.add_argument("--poison_doc_count", type=int, default=1, help="Inject exactly this many poison docs each run.")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--score_function", type=str, default="dot", choices=["dot", "cos_sim"])
    parser.add_argument("--eval_model_code", type=str, default="contriever", choices=["contriever", "contriever-msmarco", "ance", "dense_rerank", "hybrid_rag"], help="Retrieval model code aligned with PoisonedRAG.")
    parser.add_argument("--retriever_query_model_path", type=str, default=None, help="Path to query retriever model. REQUIRED for local backend if not set in retrieval.py.")
    parser.add_argument("--retriever_corpus_model_path", type=str, default=None, help="Path to corpus retriever model. If omitted, query model path is reused.")
    parser.add_argument("--retriever_device", type=str, default="cuda", help="Device for local retriever, e.g. cuda/cpu.")
    parser.add_argument("--retriever_max_length", type=int, default=512, help="Token truncation length for retriever encoding. Must match the BEIR score cache.")
    parser.add_argument("--rag_llm_config_path", type=str, required=True)
    parser.add_argument("--rag_llm_api_key", type=str, required=True)
    parser.add_argument("--incorrect_answer", type=str, default=None)
    parser.add_argument("--correct_answer", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    run_once(args, print_result=True)


if __name__ == "__main__":
    main()
