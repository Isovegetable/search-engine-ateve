from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from src.benchmark.suite.jina_sliding_attention import sliding_query_blocks


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("length, window, block_rows", [(19, 5, 4), (17, 9, 6), (6, 12, 4)])
def test_sliding_slices_match_native_attention_and_reduce_work(dtype, length, window, block_rows):
    generator = torch.Generator().manual_seed(7)
    q = torch.randn(2, 4, length, 8, dtype=dtype, generator=generator)
    k = torch.randn(2, 2, length, 8, dtype=dtype, generator=generator)
    v = torch.randn(2, 2, length, 8, dtype=dtype, generator=generator)
    module = SimpleNamespace(num_key_value_groups=2, training=False)
    positions = torch.arange(length)
    q_pos, k_pos = positions[:, None], positions[None, :]
    allowed = (k_pos <= q_pos) & (k_pos > q_pos - window)
    mask = torch.zeros((2, 1, length, length), dtype=dtype)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    scale = 8**-0.5
    reference, _ = eager_attention_forward(module, q, k, v, mask, scale)
    shapes = []

    def count_pairs(layer, query, key, value, local_mask, scaling, **kwargs):
        shapes.append((query.shape[-2], key.shape[-2]))
        return eager_attention_forward(layer, query, key, value, local_mask, scaling, **kwargs)

    actual, weights = sliding_query_blocks(
        count_pairs, block_rows, window, module, q, k, v, mask, scale,
    )
    torch.testing.assert_close(actual, reference)
    assert weights is None
    assert sum(rows * columns for rows, columns in shapes) < length**2
    assert all(columns <= window + block_rows - 1 for _, columns in shapes)


def test_sliding_slices_reject_past_keys():
    q = torch.zeros(1, 1, 4, 8)
    k = torch.zeros(1, 1, 5, 8)
    mask = torch.zeros(1, 1, 4, 5)
    module = SimpleNamespace(training=False)
    with pytest.raises(ValueError, match="prefill"):
        sliding_query_blocks(eager_attention_forward, 2, 3, module, q, k, k, mask, 1.0)
