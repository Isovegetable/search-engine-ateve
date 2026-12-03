"""Qwen3 Reranker 4B shares the official 0.6B prompt and scoring algorithm."""
from .qwen3_06b import Qwen3Reranker


class Qwen34BReranker(Qwen3Reranker):
    """Qwen3 Reranker 4B checkpoint."""
