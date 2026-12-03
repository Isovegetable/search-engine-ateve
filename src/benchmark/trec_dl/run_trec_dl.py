"""Run the official TREC DL 2019/2020 passage reranking benchmark."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re

from .data_loader import load_dataset
from .protocol import METRICS, YEARS

ROOT = Path(__file__).resolve().parents[3]
JINA_LIMITS = {"max_length": 131072, "max_query_length": 512, "max_passage_length": 2048}


def read_config(path: Path) -> dict:
    import yaml

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    years = config["years"]
    if not years or set(years) - set(YEARS) or len(set(years)) != len(years):
        raise ValueError(f"Expected distinct TREC DL years from {YEARS}")
    if config["metrics"] != list(METRICS):
        raise ValueError(f"Expected official metrics {METRICS}")
    if not isinstance(config["resume"], bool):
        raise ValueError("resume must be a boolean")
    return config


def model_options(key, options, cls, spec):
    expected_limits = JINA_LIMITS if key == "jina_v3" else {"max_length": cls.max_length}
    if set(options) != {"batch_size", "dtype", *expected_limits}:
        raise ValueError(f"{key}: unexpected or missing inference options")
    for limit, expected in expected_limits.items():
        if options[limit] != expected:
            raise ValueError(f"{key}: {limit} must match the verified adapter limit {expected}")
    if options["dtype"] != spec.get("runtime_dtype", "float16"):
        raise ValueError(f"{key}: dtype must match the verified registry precision")
    batch_size = options["batch_size"]
    if type(batch_size) is not int or batch_size < 1 or (key == "jina_v3" and batch_size != 1):
        raise ValueError(f"{key}: invalid batch_size {batch_size}")
    return options


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/trec_dl.yaml")
    parser.add_argument("--validate-data", action="store_true", help="Load and audit both splits on CPU")
    parser.add_argument("--run-id", help="Output namespace, defaults to the configured run_id")
    parser.add_argument("--device", help="Override the configured numbered CUDA device")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    datasets = [load_dataset(ROOT / config["data_dir"], year) for year in config["years"]]
    if args.validate_data:
        for dataset in datasets:
            print(json.dumps({
                "year": dataset.year,
                **asdict(dataset.counts),
                "candidate_count_by_qid": {qid: len(rows) for qid, rows in dataset.candidates.items()},
                "query_text_mismatches": dataset.query_text_mismatches,
                "input_sha256": dataset.input_hashes,
            }, sort_keys=True))
        return 0

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from importlib.metadata import version

    import torch

    from ...rerankers.registry import ADAPTERS, create_reranker, model_specs
    from ..common.logger import run_logger
    from ..common.result_writer import run_lock
    from .runner import ModelYear, run_model

    if set(config["models"]) != set(ADAPTERS):
        parser.error("The config must contain each of the seven registered models")
    specs = model_specs()
    for key, options in config["models"].items():
        model_options(key, options, ADAPTERS[key], specs[key])

    run_id = config["run_id"] if args.run_id is None else args.run_id
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        parser.error("Invalid run ID")
    device = torch.device(config["device"] if args.device is None else args.device)
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("Specify an available numbered CUDA device")
    runtime = {
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": version("transformers"),
    }

    predictions = ROOT / config["predictions_dir"]
    metrics = ROOT / config["metrics_dir"] / run_id
    logs = ROOT / config["logs_dir"] / run_id
    failed = False
    with run_lock(predictions / ".runs" / run_id), run_logger(logs) as logger:
        for key, options in config["models"].items():
            spec = specs[key]
            metadata = {
                "repo_id": spec["repo_id"], "revision": spec["revision"], "device": str(device),
                "checkpoint": spec["directory"], "runtime": dict(runtime), **options,
            }
            if key.startswith("mxbai_"):
                metadata["runtime"]["sentence_transformers"] = version("sentence-transformers")
            logger.info("model=%s revision=%s dtype=%s device=%s batch_size=%s",
                        key, spec["revision"], options["dtype"], device, options["batch_size"])
            try:
                jobs = []
                for dataset in datasets:
                    result = ModelYear(
                        dataset, key, predictions / str(dataset.year) / run_id / key,
                        metrics / str(dataset.year) / f"{key}.json", metadata, config["resume"],
                    )
                    jobs.append((result, result.pending()))
                adapter = create_reranker(
                    key, device=str(device), dtype=getattr(torch, options["dtype"]),
                    batch_size=options["batch_size"], models_dir=ROOT / config["models_dir"],
                )
                if not run_model(adapter, key, jobs, logger):
                    failed = True
            except Exception:
                logger.exception("status=failed model=%s", key)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
