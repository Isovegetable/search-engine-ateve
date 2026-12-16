"""Shared GPU placement and Jina attention checks."""
from contextlib import contextmanager
import os
import subprocess

import torch

DEVICE = torch.device("cuda:0")


def verify_model(adapter, model_name: str, expected_uuid: str) -> None:
    model = adapter.model.model if model_name.startswith("mxbai_") else adapter.model
    parameters = model.parameters()
    actual = next(parameters)
    if actual.device != DEVICE:
        raise RuntimeError(f"Model parameters are on {actual.device}, expected {DEVICE}")
    for parameter in model.parameters():
        if parameter.device != DEVICE or (parameter.is_floating_point() and parameter.dtype != adapter.dtype):
            raise RuntimeError(f"Model uses unexpected parameter device or precision: {parameter.device}, {parameter.dtype}")
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    devices = {uuid.strip() for line in processes.splitlines()
               if len(cells := line.split(",")) == 2
               for pid, uuid in [cells] if pid.strip() == str(os.getpid())}
    if devices != {expected_uuid}:
        raise RuntimeError(f"Cannot verify model process on physical GPU {expected_uuid}: {devices}")


class ListwiseMemoryError(RuntimeError):
    """A Jina v3 eager attention block cannot fit on the selected device."""


@contextmanager
def jina_v3_memory_guard(adapter):
    """Check actual official prompts at the Qwen3 backbone entry point."""
    blocks_checked = 0

    def check_block(module, args, kwargs):
        nonlocal blocks_checked
        tokens = kwargs["input_ids"]
        batch, length = tokens.shape
        blocks_checked += 1
        item_bytes = torch.finfo(adapter.dtype).bits // 8
        # Eager softmax holds its FP32 output alongside the original attention scores.
        required = batch * module.config.num_attention_heads * length**2 * (item_bytes + 4)
        free, _ = torch.cuda.mem_get_info(adapter.device)
        reclaimable = torch.cuda.memory_reserved(adapter.device) - torch.cuda.memory_allocated(adapter.device)
        available = free + reclaimable
        if required > available:
            raise ListwiseMemoryError(
                f"Jina v3 eager listwise block {blocks_checked}, {length} tokens: "
                f"attention requires at least {required} bytes, at most {available} bytes available"
            )

    backbone = adapter.model.model
    handle = backbone.register_forward_pre_hook(check_block, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
