"""Run only the three-document green tea smoke test, one GPU model per process."""
import argparse
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback

import torch

from .base import WeightLoadError
from .registry import ADAPTERS, ROOT, create_reranker, model_specs

QUERY = "What are the benefits of green tea?"
DOCUMENTS = [
    "Green tea contains antioxidants that may benefit health.",
    "Basketball is a popular sport.",
    "Green tea may support brain function.",
]
MIB = 1024**2
LOGS = ROOT / "outputs/logs/models"


def attempt(key, device, dtype):
    adapter = create_reranker(key, device=str(device), dtype=dtype)
    record = {"requested_dtype": str(adapter.dtype), "batch_size": 1, "cuda_oom": False}
    stage = "load"
    start = perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats(device)
        adapter.load()
        torch.cuda.synchronize(device)
        model = adapter.model
        params = list(model.parameters())
        record.update(
            loaded=True, load_seconds=round(perf_counter() - start, 4),
            parameter_dtypes=sorted({str(p.dtype) for p in params if p.is_floating_point()}),
            parameter_devices=sorted({str(p.device) for p in params}),
            loaded_allocated_mib=round(torch.cuda.memory_allocated(device) / MIB, 2),
            loaded_reserved_mib=round(torch.cuda.memory_reserved(device) / MIB, 2),
            load_peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / MIB, 2),
        )
        del params, model
        if record["parameter_devices"] != [str(device)]:
            raise RuntimeError(f"Wrong model devices: {record['parameter_devices']}")
        stage = "inference"
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        scores = adapter.rerank(QUERY, DOCUMENTS)
        torch.cuda.synchronize(device)
        record.update(
            gpu_inference=True, inference_seconds=round(perf_counter() - start, 4),
            inference_peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / MIB, 2),
            inference_peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / MIB, 2),
            scores=scores, basketball_rank=1 + next(i for i, item in enumerate(scores) if item["index"] == 1),
        )
        record["passed"] = True
    except Exception as exc:
        message = str(exc)
        out_of_memory = isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in message
        fp16_issue = any(s in message.lower() for s in
                         ("not implemented for 'half'", "expected scalar type", "non-finite",
                          "cublas_status_arch_mismatch", "cublas_status_not_supported"))
        record.update(
            passed=False, stage=stage, elapsed_seconds=round(perf_counter() - start, 4),
            error=f"{type(exc).__name__}: {exc}", cuda_oom=out_of_memory,
            retry_fp32=fp16_issue and not out_of_memory and not isinstance(exc, WeightLoadError),
        )
        if stage == "inference":
            record.update(
                inference_peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / MIB, 2),
                inference_peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / MIB, 2),
            )
        traceback.print_exc()
    finally:
        adapter.unload()
    return record


def run_one(key, device, dtype):
    spec = model_specs()[key]
    with torch.cuda.device(device):
        record = {
            "model": key, "repo_id": spec["repo_id"], "revision": spec["revision"],
            "device": str(device), "gpu": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": version("transformers"),
            "query": QUERY, "documents": DOCUMENTS,
        }
        first = attempt(key, device, dtype)
        record["attempts"] = [first]
        if first["requested_dtype"] == "torch.float16" and first.get("retry_fp32"):
            gc.collect()
            torch.cuda.empty_cache()
            record["attempts"].append(attempt(key, device, torch.float32))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *ADAPTERS], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "float32"], default="auto",
                        help="auto selects the verified registry precision for each model")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        parser.error("Specify an available numbered CUDA device, for example cuda:0")
    if device.index >= torch.cuda.device_count():
        parser.error(f"CUDA device {device} is unavailable")
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        if args.model == "all":
            parser.error("A worker requires one model")
        dtype = None if args.dtype == "auto" else getattr(torch, args.dtype)
        result = run_one(args.model, device, dtype)
        serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
        output = LOGS / f"{args.model}.smoke.json"
        temporary = output.with_suffix(".tmp")
        temporary.write_text(serialized)
        temporary.replace(output)
        print(serialized, end="")
        return 0 if result["attempts"][-1]["passed"] else 1

    models = list(ADAPTERS) if args.model == "all" else [args.model]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    failures = []
    for key in models:
        output = LOGS / f"{key}.smoke.log"
        print(f"{key}: running on {device}", flush=True)
        with output.open("w") as log:
            status = subprocess.run(
                [sys.executable, "-m", "src.rerankers.smoke", "--worker", "--model", key,
                 "--device", str(device), "--dtype", args.dtype],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        if status.returncode:
            failures.append(key)
        print(f"{key}: {'failed' if status.returncode else 'passed'} ({output})", flush=True)
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
