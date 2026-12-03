"""Create one of the seven official adapters from the project model registry."""
from pathlib import Path

import torch
import yaml

from .base import BaseReranker
from .bge_v2_m3 import BgeV2M3Reranker
from .jina_v2 import JinaV2Reranker
from .jina_v3 import JinaV3Reranker
from .mxbai_base_v2 import MixedbreadBaseV2Reranker
from .mxbai_large_v2 import MixedbreadLargeV2Reranker
from .qwen3_06b import Qwen306BReranker
from .qwen3_4b import Qwen34BReranker

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS: dict[str, type[BaseReranker]] = {
    "jina_v3": JinaV3Reranker,
    "jina_v2": JinaV2Reranker,
    "bge_v2_m3": BgeV2M3Reranker,
    "mxbai_base_v2": MixedbreadBaseV2Reranker,
    "mxbai_large_v2": MixedbreadLargeV2Reranker,
    "qwen3_06b": Qwen306BReranker,
    "qwen3_4b": Qwen34BReranker,
}


def model_specs():
    config = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    return {item["key"]: item for item in config["models"]}


def create_reranker(key: str, *, device: str = "cuda:0", batch_size: int = 1,
                    dtype: torch.dtype | None = None,
                    models_dir: str | Path = ROOT / "models") -> BaseReranker:
    spec = model_specs()[key]
    if dtype is None:
        dtype = getattr(torch, spec.get("runtime_dtype", "float16"))
    return ADAPTERS[key](Path(models_dir) / spec["directory"], device=device,
                         batch_size=batch_size, dtype=dtype)
