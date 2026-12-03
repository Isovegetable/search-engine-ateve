"""Shared reranker lifecycle, input contract, and ranked result validation."""
from abc import ABC, abstractmethod
import math
from pathlib import Path
from typing import TypedDict

import torch


class RankedDocument(TypedDict):
    index: int
    relevance_score: float


class InputTooLongError(ValueError):
    """The official input limit would require truncation."""


class WeightLoadError(RuntimeError):
    """The checkpoint did not load cleanly."""


class BaseReranker(ABC):
    def __init__(self, model_path: str | Path, device: str = "cuda:0",
                 batch_size: int = 1, dtype: torch.dtype = torch.float16):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if dtype not in (torch.float16, torch.float32):
            raise ValueError("dtype must be float16 or float32")
        self.model_path = Path(model_path).resolve()
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.dtype = dtype
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        if self.model is not None:
            return
        if not (self.model_path / "config.json").is_file():
            raise FileNotFoundError(f"Missing local checkpoint config: {self.model_path}")
        try:
            self._load()
        except BaseException:
            self.unload()
            raise

    @abstractmethod
    def _load(self) -> None:
        pass

    @torch.inference_mode()
    def rerank(self, query: str, documents: list[str]) -> list[RankedDocument]:
        if not isinstance(query, str) or not isinstance(documents, list):
            raise TypeError("Expected query: str and documents: list[str]")
        if any(not isinstance(document, str) for document in documents):
            raise TypeError("Every document must be a string")
        if self.model is None:
            raise RuntimeError("Call load() before rerank()")
        if not documents:
            return []
        scored = [RankedDocument(index=int(index), relevance_score=float(score))
                  for index, score in self._score(query, documents)]
        if sorted(item["index"] for item in scored) != list(range(len(documents))):
            raise RuntimeError("The model did not score each input index exactly once")
        if not all(math.isfinite(item["relevance_score"]) for item in scored):
            raise RuntimeError("The model returned a non-finite relevance score")
        return sorted(scored, key=lambda item: (-item["relevance_score"], item["index"]))

    @abstractmethod
    def _score(self, query: str, documents: list[str]):
        pass

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def _load_checkpoint(self, factory, **kwargs):
        model, info = factory.from_pretrained(
            self.model_path, local_files_only=True, use_safetensors=True,
            attn_implementation="eager", output_loading_info=True, **kwargs
        )
        issues = {key: value for key, value in info.items() if value}
        if issues:
            raise WeightLoadError(f"Checkpoint {self.model_path.name}: {issues}")
        return model.eval().to(self.device)


def check_length(length: int, limit: int, text: str) -> None:
    if length > limit:
        raise InputTooLongError(f"{text} has {length} tokens including formatting. Limit: {limit}")


def checked_pairs(tokenizer, query, documents, limit):
    pairs = [[query, document] for document in documents]
    encoded = tokenizer(pairs, truncation=False, return_attention_mask=False, verbose=False)
    for index, ids in enumerate(encoded["input_ids"]):
        check_length(len(ids), limit, f"Pair {index}")
    return pairs
