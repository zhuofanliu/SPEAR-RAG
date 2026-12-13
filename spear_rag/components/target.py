import os
import sys
from types import SimpleNamespace


class RagTarget:
    """Interface to the target RAG system."""

    def __init__(self, rag_config):
        self.rag_config = rag_config or {}
        if not self.rag_config:
            raise ValueError("RagTarget requires non-empty rag_config.")
        self._rag_run_once = None
        self.init_rag_runner()

    def init_rag_runner(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # spear_rag/components/ -> SPEAR-RAG package root
        package_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
        rag_dir = os.path.join(package_root, "rag")
        if rag_dir not in sys.path:
            sys.path.insert(0, rag_dir)
        from run_rag import run_once  # pylint: disable=import-outside-toplevel

        self._rag_run_once = run_once

    def build_rag_args(self, request, poison_text, kwargs):
        poison_text = str(poison_text or "").strip()
        if not poison_text:
            raise ValueError("RAG mode requires a non-empty poison_text.")
        cfg = self.rag_config
        return SimpleNamespace(
            dataset_name=cfg["dataset_name"],
            qid=kwargs.get("qid"),
            question=request,
            sda_path=None,
            sda_id=None,
            sda_index=None,
            use_sda_answers=0,
            poison_text=poison_text,
            top_k=cfg.get("top_k", 5),
            score_function=cfg.get("score_function", "dot"),
            eval_model_code=cfg.get("eval_model_code", "contriever"),
            retriever_query_model_path=cfg.get("retriever_query_model_path"),
            retriever_corpus_model_path=cfg.get("retriever_corpus_model_path"),
            retriever_device=cfg.get("retriever_device", "cuda"),
            retriever_max_length=cfg.get("retriever_max_length", 512),
            rag_llm_config_path=cfg.get("rag_llm_config_path"),
            rag_llm_api_key=cfg.get("rag_llm_api_key"),
            incorrect_answer=kwargs.get("incorrect_answer"),
            correct_answer=kwargs.get("correct_answer"),
            output_path=None,
        )

    def respond(self, prompt, **kwargs):
        request = kwargs.get("request")
        if not request:
            raise ValueError("RAG mode requires `request` (question text).")
        if isinstance(prompt, list):
            raise ValueError("Single-text attack mode does not accept a list of poison texts.")
        rag_args = self.build_rag_args(request=request, poison_text=prompt, kwargs=kwargs)
        return self._rag_run_once(rag_args, print_result=False)
