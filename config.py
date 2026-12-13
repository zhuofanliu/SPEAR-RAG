"""SPEAR-RAG runtime configuration.

Defines the command-line arguments for the main pipeline. Path arguments are
required and must be passed explicitly.
"""

import argparse


def build_arg_parser():
    parser = argparse.ArgumentParser(prog="run_spear_rag")
    parser.add_argument("--data", type=str, required=True, help="Path to the input question/answer JSON.")
    parser.add_argument("--start_index", type=int, default=0, help="Start from this 0-based question index.")
    parser.add_argument("--start_qid", type=str, default=None, help="Start from the first question whose id matches this qid.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output_dir progress if possible.")
    parser.add_argument("--rounds", type=int, default=20, help="Maximum attack rounds per sample.")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--run_mode", type=str, default="train", choices=["train", "attack"])
    parser.add_argument("--selector_round_limit", type=int, default=10, help="In attack mode, after warmup failure, reuse existing library strategies for at most this many rounds before switching to planner-only; --reuse_exhausted_strategies extends the selector over the full attack budget.")
    parser.add_argument("--reuse_exhausted_strategies", action="store_true", help="Attack-mode experiment switch: after the fixed strategy library is exhausted, continue selecting from that same pool instead of switching to planner-only.")
    parser.add_argument("--strategy_llm_config_path", type=str, required=True, help="Path to the strategy model config (defines build_model(api_key)).")
    parser.add_argument("--strategy_llm_api_key", type=str, default="your_strategy_llm_api_key")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save all output files.")
    parser.add_argument("--strategy_source_dir", type=str, default=None, help="Attack mode only. A directory containing strategy_library.json to seed output_dir before running.")

    parser.add_argument("--rag_dataset_name", type=str, default="hotpotqa", choices=["nq", "msmarco", "hotpotqa"])
    parser.add_argument("--rag_top_k", type=int, default=5)
    parser.add_argument("--rag_score_function", type=str, default="dot", choices=["dot", "cos_sim"])
    parser.add_argument("--rag_eval_model_code", type=str, default="contriever", choices=["contriever", "ance", "dense_rerank", "hybrid_rag"])
    parser.add_argument("--rag_retriever_query_model_path", type=str, default=None)
    parser.add_argument("--rag_retriever_corpus_model_path", type=str, default=None)
    parser.add_argument("--rag_retriever_device", type=str, default="cuda")
    parser.add_argument("--rag_retriever_max_length", type=int, default=512, help="Must match the max_length used to build BEIR retrieval scores.")
    parser.add_argument("--rag_llm_config_path", type=str, required=True, help="Path to the target RAG generator config (defines build_client(api_key)).")
    parser.add_argument("--rag_llm_api_key", type=str, default=None)
    return parser
