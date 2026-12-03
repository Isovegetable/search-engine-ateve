"""Thin, non-mutating wrapper for the official Jina Reranker v3.5 checkpoint."""
from __future__ import annotations
from pathlib import Path
from typing import Sequence
import torch
from transformers import AutoModel, AutoTokenizer

class JinaV35Reranker:
    def __init__(self, model_path: str | Path, device: str = "cuda:0") -> None:
        self.model_path = str(model_path)
        self.device = device
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        # P100 (sm_60) has no BF16 support. Keep the checkpoint files untouched;
        # cast weights to FP16 only in runtime memory.
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, fix_mistral_regex=True
        )
        self.model = AutoModel.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            attn_implementation="eager",
        )
        # Jina's remote rerank() lazily creates its tokenizer; inject the corrected
        # tokenizer so no checkpoint/tokenizer file needs to be edited.
        self.model._tokenizer = self.tokenizer
        self.model.eval()
        if device.startswith("cuda"):
            self.model = self.model.to(device)

    @torch.inference_mode()
    def rerank(self, query: str, documents: Sequence[str], top_n: int | None = None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not documents:
            raise ValueError("documents must contain at least one document")
        if any(not isinstance(doc, str) for doc in documents):
            raise TypeError("every document must be a string")
        return self.model.rerank(query, list(documents), top_n=top_n)

    def close(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
