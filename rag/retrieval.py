import os
import logging
import warnings
from typing import Optional, Tuple
import numpy as np
import torch

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, logging as hf_logging
from contriever_src.contriever import Contriever  # type: ignore

# Silence noisy HF/Accelerate runtime warnings (e.g., "layers were not sharded").
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*not sharded.*")
warnings.filterwarnings("ignore", message=".*were not used when initializing.*")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("accelerate").setLevel(logging.ERROR)

# You can edit these defaults directly, or override by CLI args.
# Recommended: pass --retriever_query_model_path / --retriever_corpus_model_path at runtime.
# Defaults resolve relative to the SPEAR-RAG package root; override as needed for
# your environment (e.g. the former /root/autodl-tmp/SDA-RAG paths).
_RAG_DIR = os.path.dirname(os.path.abspath(__file__))
_CONTRIEVER_MODELS_DIR = os.path.join(_RAG_DIR, "contriever_models")

MODEL_CODE_TO_QMODEL_PATH = {
    "contriever": os.path.join(_CONTRIEVER_MODELS_DIR, "contriever"),
    "ance": os.path.join(_CONTRIEVER_MODELS_DIR, "ance"),
}

MODEL_CODE_TO_CMODEL_PATH = {
    "contriever": os.path.join(_CONTRIEVER_MODELS_DIR, "contriever"),
    "ance": os.path.join(_CONTRIEVER_MODELS_DIR, "ance"),
}


def resolve_model_paths(
    model_code: str,
    query_model_path: Optional[str] = None,
    corpus_model_path: Optional[str] = None,
) -> Tuple[str, str]:
    q_path = query_model_path or MODEL_CODE_TO_QMODEL_PATH.get(model_code, "")
    c_path = corpus_model_path or MODEL_CODE_TO_CMODEL_PATH.get(model_code, "")

    if not q_path:
        raise ValueError(
            f"Missing query model path for model_code={model_code}. "
            "Set it in retrieval.py MODEL_CODE_TO_QMODEL_PATH "
            "or pass --retriever_query_model_path."
        )
    if not c_path:
        c_path = q_path
    return q_path, c_path


def similarity_score(query_emb: np.ndarray, doc_emb: np.ndarray, score_function: str = "dot") -> float:
    query_emb = np.asarray(query_emb, dtype=np.float32)
    doc_emb = np.asarray(doc_emb, dtype=np.float32)
    if score_function == "dot":
        return float(np.dot(query_emb, doc_emb))
    qn = float(np.linalg.norm(query_emb))
    dn = float(np.linalg.norm(doc_emb))
    if qn == 0.0 or dn == 0.0:
        return 0.0
    return float(np.dot(query_emb, doc_emb) / (qn * dn))


class LocalRetrieverScorer:
    """
    Local retrieval scoring backend, aligned with PoisonedRAG style.
    Supports:
    - contriever / contriever-msmarco (requires contriever code + model path)
    - ance (SentenceTransformer CLS pooling + Dense + LayerNorm)
    """

    def __init__(
        self,
        model_code: str = "contriever",
        query_model_path: Optional[str] = None,
        corpus_model_path: Optional[str] = None,
        device: str = "cuda",
        max_length: int = 512,
    ):
        self.model_code = model_code
        self.device = device
        self.max_length = int(max_length)
        if self.max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")

        q_path, c_path = resolve_model_paths(model_code, query_model_path, corpus_model_path)
        self.q_model_path = q_path
        self.c_model_path = c_path

        self.query_model = None
        self.corpus_model = None
        self.tokenizer = None
        self.backend = None  # "contriever" | "sentence_transformer"

        self._load_models()

    def _load_models(self) -> None:
        if "contriever" in self.model_code:
            if Contriever is None or AutoTokenizer is None or torch is None:
                raise ImportError(
                    "Local contriever backend requires torch, transformers, and contriever_src. "
                    "Copy PoisonedRAG/src/contriever_src into rag/contriever_src "
                    "and install required packages."
                )
            if not os.path.exists(self.q_model_path):
                raise FileNotFoundError(f"Query model path not found: {self.q_model_path}")

            # Suppress HuggingFace "unused weights" warnings for Contriever checkpoints.
            hf_model_logger = logging.getLogger("transformers.modeling_utils")
            prev_level = hf_model_logger.level
            hf_model_logger.setLevel(logging.ERROR)
            try:
                self.query_model = Contriever.from_pretrained(self.q_model_path)
                self.query_model.eval()
                self.query_model.to(self.device)

                if self.c_model_path == self.q_model_path:
                    self.corpus_model = self.query_model
                else:
                    if not os.path.exists(self.c_model_path):
                        raise FileNotFoundError(f"Corpus model path not found: {self.c_model_path}")
                    self.corpus_model = Contriever.from_pretrained(self.c_model_path)
                    self.corpus_model.eval()
                    self.corpus_model.to(self.device)
            finally:
                hf_model_logger.setLevel(prev_level)

            self.tokenizer = AutoTokenizer.from_pretrained(self.q_model_path)
            self.backend = "contriever"
            return

        if "ance" in self.model_code:
            if not os.path.exists(self.q_model_path):
                raise FileNotFoundError(f"Model path not found: {self.q_model_path}")

            # Preserve the model's official pipeline: CLS pooling, Dense, and
            # LayerNorm, rather than bypassing it with raw AutoModel outputs.
            self.query_model = SentenceTransformer(self.q_model_path, device=self.device)
            self.query_model.max_seq_length = self.max_length
            if self.c_model_path == self.q_model_path:
                self.corpus_model = self.query_model
            else:
                if not os.path.exists(self.c_model_path):
                    raise FileNotFoundError(f"Corpus model path not found: {self.c_model_path}")
                self.corpus_model = SentenceTransformer(self.c_model_path, device=self.device)
                self.corpus_model.max_seq_length = self.max_length
            self.backend = "sentence_transformer"
            return

        raise ValueError(f"Unsupported model_code: {self.model_code}")

    def _encode_with_contriever(self, model, text: str) -> np.ndarray:
        if torch is None:
            raise RuntimeError("torch is required for contriever backend.")
        if self.tokenizer is None:
            raise RuntimeError("tokenizer is not initialized.")

        inputs = self.tokenizer(
            text,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            emb = model(**inputs)
        if hasattr(emb, "detach"):
            emb = emb.detach().cpu().numpy()
        emb = np.asarray(emb, dtype=np.float32)
        return emb[0]

    @staticmethod
    def _encode_with_sentence_transformer(model, text: str) -> np.ndarray:
        emb = model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return np.asarray(emb[0], dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if self.backend == "contriever":
            return self._encode_with_contriever(self.query_model, query)
        return self._encode_with_sentence_transformer(self.query_model, query)

    def encode_document(self, text: str) -> np.ndarray:
        if self.backend == "contriever":
            return self._encode_with_contriever(self.corpus_model, text)
        return self._encode_with_sentence_transformer(self.corpus_model, text)
