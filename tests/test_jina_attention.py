from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from src.benchmark.suite.jina_attention import _attention_in_query_blocks


@pytest.mark.parametrize("mask_type", ["causal", "broadcast", "absent"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_query_blocks_match_native_eager_grouped_query_attention(mask_type, dtype):
    generator = torch.Generator().manual_seed(7)
    q = torch.randn((2, 4, 13, 8), generator=generator, dtype=dtype)
    k = torch.randn((2, 2, 13, 8), generator=generator, dtype=dtype)
    v = torch.randn((2, 2, 13, 8), generator=generator, dtype=dtype)
    module = SimpleNamespace(num_key_value_groups=2, training=False)
    mask = None
    if mask_type == "causal":
        mask = torch.full((2, 1, 13, 13), torch.finfo(dtype).min, dtype=dtype).triu(1)
    elif mask_type == "broadcast":
        mask = torch.zeros((2, 1, 1, 13), dtype=dtype)
        mask[..., 0] = torch.finfo(dtype).min
    scale = 8**-0.5
    native, _ = eager_attention_forward(module, q, k, v, mask, scale)
    actual, weights = _attention_in_query_blocks(
        eager_attention_forward, 4, module, q, k, v, mask, scale,
    )
    torch.testing.assert_close(actual, native)
    assert weights is None
