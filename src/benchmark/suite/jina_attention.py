"""Candidate memory-saving backend for official Jina v3 listwise evaluation.

Each query row still attends to all keys with the native eager implementation.
This backend requires P100 parity checks before it may score a formal run.
"""
from contextlib import contextmanager

import torch


def _attention_in_query_blocks(eager, block_rows, module, query, key, value,
                               attention_mask, scaling, dropout=0.0, **kwargs):
    if module.training or dropout or kwargs.get("output_attentions"):
        raise ValueError("Query-block attention supports inference without attention-weight output")
    if block_rows < 1:
        raise ValueError("Query-block size must be positive")
    if attention_mask is not None and attention_mask.shape[-2] not in (1, query.shape[-2]):
        raise ValueError("Expected a broadcastable or full query-by-key attention mask")

    chunks = []
    for start in range(0, query.shape[-2], block_rows):
        end = start + block_rows
        mask = attention_mask
        if mask is not None and mask.shape[-2] != 1:
            mask = mask[..., start:end, :]
        output, weights = eager(
            module, query[..., start:end, :], key, value, mask, scaling,
            dropout=dropout, **kwargs,
        )
        chunks.append(output)
        del weights
    return torch.cat(chunks, dim=1), None


@contextmanager
def query_block_attention(adapter, block_rows: int = 384):
    """Temporarily wrap Jina's Qwen3 eager attention inside an isolated process."""
    from transformers.models.qwen3 import modeling_qwen3

    if adapter.model is None or adapter.model.training:
        raise ValueError("Loaded inference model required")
    if not isinstance(adapter.model, modeling_qwen3.Qwen3ForCausalLM):
        raise ValueError("This backend only applies to Jina v3's Qwen3 model")
    if adapter.model.config._attn_implementation != "eager":
        raise ValueError("Existing Jina v3 adapter must use native eager attention")
    eager = modeling_qwen3.eager_attention_forward

    def tiled(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        return _attention_in_query_blocks(
            eager, block_rows, module, query, key, value, attention_mask, scaling, dropout,
            **kwargs,
        )

    modeling_qwen3.eager_attention_forward = tiled
    try:
        yield
    finally:
        modeling_qwen3.eager_attention_forward = eager
