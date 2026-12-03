"""Trim masked key/value columns for Jina v3.5's uncached Qwen3 prefill."""

from contextlib import contextmanager

import torch

from .jina_attention import _attention_in_query_blocks


def sliding_query_blocks(eager, block_rows, window, module, query, key, value,
                         attention_mask, scaling, dropout=0.0, **kwargs):
    length = query.shape[-2]
    if (module.training or dropout or kwargs.get("output_attentions")
            or attention_mask is None or attention_mask.shape[-2:] != (length, length)
            or attention_mask.dtype != query.dtype
            or key.shape[-2] != length or value.shape[-2] != length
            or block_rows < 1 or window < 1):
        raise ValueError("Expected Qwen3 causal sliding-window prefill with an additive mask")

    chunks = []
    for start in range(0, length, block_rows):
        end = min(length, start + block_rows)
        first_key = max(0, start - window + 1)
        # The native window admits k > q - window and the causal mask admits k <= q.
        output, weights = eager(
            module, query[..., start:end, :], key[..., first_key:end, :],
            value[..., first_key:end, :], attention_mask[..., start:end, first_key:end],
            scaling, dropout=dropout, **kwargs,
        )
        chunks.append(output)
        del weights
    return torch.cat(chunks, dim=1), None


@contextmanager
def measured_query_blocks(adapter, block_rows, *, trim_sliding, pairs):
    """Select the attention implementation and count matrix positions sent to eager."""
    import transformers
    from transformers.models.qwen3 import modeling_qwen3

    model = adapter.model
    if (transformers.__version__ != "4.57.3"
            or not isinstance(model, modeling_qwen3.Qwen3ForCausalLM)
            or model.training or model.config._attn_implementation != "eager"
            or "sliding_attention" not in model.config.layer_types):
        raise ValueError("Expected the pinned Jina v3.5 Qwen3 eager model")
    native = modeling_qwen3.eager_attention_forward

    def tiled(module, query, key, value, mask, scaling, dropout=0.0, **kwargs):
        window = module.sliding_window
        kind = "sliding" if window is not None else "global"

        def count_and_compute(layer, q, k, v, local_mask, scale, dropout=0.0, **options):
            pairs[kind] += q.shape[0] * q.shape[1] * q.shape[-2] * k.shape[-2]
            return native(layer, q, k, v, local_mask, scale, dropout=dropout, **options)

        if trim_sliding and window is not None:
            return sliding_query_blocks(
                count_and_compute, block_rows, window, module, query, key, value,
                mask, scaling, dropout=dropout, **kwargs,
            )
        return _attention_in_query_blocks(
            count_and_compute, block_rows, module, query, key, value, mask, scaling,
            dropout=dropout, **kwargs,
        )

    modeling_qwen3.eager_attention_forward = tiled
    try:
        yield
    finally:
        modeling_qwen3.eager_attention_forward = native
