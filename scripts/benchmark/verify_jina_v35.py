"""Verify completed on-disk outputs after the detached CUDA round exits."""
import json
from pathlib import Path
import sys
from time import sleep

from src.benchmark.common.metrics import evaluate
from src.benchmark.trec_dl.data_loader import load_dataset
from src.benchmark.trec_dl.runner import Prediction, _validate_rows

RUN = "official-v1-jina-v35-judged"
MODELS = ("jina_v35",)
LOG = Path("outputs/logs/trec_dl")
EXIT = LOG / RUN / "exit_code"
REPORT = Path("outputs/reports/trec_dl") / f"{RUN}-results.md"


EXPECTED = {2019: (43, 41042), 2020: (54, 50024)}


def verify():
    pid = int((LOG / f"{RUN}.pid").read_text())
    while not EXIT.is_file() or not EXIT.read_text().strip():
        stat = Path(f"/proc/{pid}/stat")
        if not stat.is_file() or stat.read_text().split(") ", 1)[1].startswith("Z "):
            raise RuntimeError("Supervisor exited without publishing the CUDA round exit code")
        sleep(30)
    status = int(EXIT.read_text())
    if not REPORT.is_file():
        raise FileNotFoundError(f"CUDA round exited with status {status} and no report: {REPORT}")

    completed = 0
    input_dir = Path("data/raw/trec_dl/2019-2020")
    for year in (2019, 2020):
        data = load_dataset(input_dir, year)
        for key in MODELS:
            predictions = Path("outputs/predictions/trec_dl") / str(year) / RUN / key
            metrics = Path("outputs/metrics/trec_dl") / RUN / str(year) / f"{key}.json"
            if not metrics.is_file():
                print(f"model={key} year={year} status=incomplete", flush=True)
                continue
            rankings = {}
            count = 0
            with (predictions / "predictions.jsonl").open() as stream:
                for qid in (qid for qid in data.queries if qid in data.qrels):
                    rows = [
                        Prediction(**json.loads(next(stream)))
                        for _ in data.candidates[qid]
                    ]
                    _validate_rows(rows, data.candidates[qid], year, qid, key)
                    saved = json.loads((predictions / "queries" / f"{qid}.json").read_text())
                    assert rows == [Prediction(**row) for row in saved], (key, year, qid)
                    rankings[qid] = [row.pid for row in rows]
                    count += len(rows)
                assert not stream.readline(), (key, year, "extra prediction rows")
            actual = json.loads(metrics.read_text())
            expected = evaluate(rankings, data.qrels)
            assert all(actual[metric] == expected[metric] for metric in expected), (key, year)
            assert set(rankings) == set(data.qrels)
            assert (len(rankings), count) == EXPECTED[year]
            assert actual["counts"]["candidates"] == count
            print(f"model={key} year={year} status=verified queries={len(rankings)} candidates={count}", flush=True)
            completed += 1
    assert f"正式指标完成 {completed}/2 组" in REPORT.read_text(), "Report disagrees with verified result count"
    print(f"verified_groups={completed}/2 benchmark_exit_code={status} report={REPORT}", flush=True)
    return status if status else int(completed != 2)


if __name__ == "__main__":
    sys.exit(verify())
