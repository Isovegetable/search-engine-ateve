"""Advance the admitted P100 benchmark phases from the Mac staging host."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess
from time import sleep

from ..common.result_writer import atomic_output, run_lock
from .admission import FOLDERS, ORDER, build_catalog
from .cache import manifest, transfer
from .comparison import write_comparison

REMOTE_ROOT = "/srv/reranker-benchmark"
REMOTE_CATALOG = "outputs/manifests/suite-v1.json"


class P100:
    def __init__(self, host):
        self.host = host

    def invoke(self, command, *, wait_for_network=True):
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.host,
                f"cd {shlex.quote(REMOTE_ROOT)} && {command}"]
        while True:
            try:
                result = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=45)
            except subprocess.TimeoutExpired:
                if not wait_for_network:
                    raise
                print("P100 status request timed out; retrying", flush=True)
                sleep(45)
                continue
            if result.returncode != 255 or not wait_for_network:
                if result.returncode:
                    raise subprocess.CalledProcessError(result.returncode, argv, result.stdout, result.stderr)
                return result.stdout
            print("P100 SSH connection lost; reconnecting without restarting GPU processes", flush=True)
            sleep(45)

    def publish_manifest(self, catalog):
        payload = json.dumps(catalog, ensure_ascii=False, sort_keys=True).encode()
        digest = sha256(payload).hexdigest()
        target = f"outputs/manifests/suite-{digest}.json"
        script = """
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

target, expected = Path(sys.argv[1]), sys.argv[2]
data = sys.stdin.buffer.read()
if sha256(data).hexdigest() != expected:
    raise ValueError("Remote catalog SHA-256 mismatch")
if target.exists():
    if sha256(target.read_bytes()).hexdigest() != expected:
        raise FileExistsError(target)
else:
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, target)
        finally:
            temporary.unlink()
"""
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.host,
                f"cd {shlex.quote(REMOTE_ROOT)} && "
                + shlex.join([".venv/bin/python", "-c", script, target, digest])]
        for index in range(3):
            result = subprocess.run(argv, input=payload, check=False, timeout=45)
            if result.returncode == 0:
                return target
            if result.returncode != 255 or index == 2:
                raise subprocess.CalledProcessError(result.returncode, argv)
            sleep(10)


def wait_on_trec(remote):
    log = "outputs/logs/trec_dl/official-v1"
    while True:
        state = remote.invoke(f"""
            if grep -q '^verified_groups=12/12 benchmark_exit_code=0 ' {log}/verification.log; then
                echo verified
            elif test -s {log}/exit_code; then
                printf 'exit='; cat {log}/exit_code
            else
                echo running
            fi
        """).strip()
        if state == "verified":
            return
        if state not in {"running", "exit=0"}:
            print(f"TREC prerequisite paused at {state}. Waiting for recovery of official-v1.", flush=True)
        sleep(45)


def _launch(remote: P100, benchmark: str, round_id: str, stage: str, remote_catalog=REMOTE_CATALOG):
    remote_job = f"outputs/logs/suite/pipeline/{round_id}/{stage}"
    flags = """PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD:$HOME/.cache/reranker-benchmark/sentence-transformers-5.4.0" """
    if benchmark == "trec-jina":
        args = [".venv/bin/python", "-m", "src.benchmark.suite.jina_trec", "--physical", "0"]
        flags += " CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0"
    else:
        args = [".venv/bin/python", "-m", "src.benchmark.suite.scheduler", remote_catalog,
                "--benchmark", benchmark, "--round-id", round_id]
    invocation = shlex.join(args)
    quoted_job = shlex.quote(remote_job)
    script = (
        f'{invocation}; code=$?; printf "%s\\n" "$code" > {quoted_job}/exit_code; exit "$code"'
    )
    return remote.invoke(f"""
        mkdir -p {quoted_job}
        (
            flock -x 9
            if test -s {quoted_job}/pid; then
                cat {quoted_job}/pid
                exit 0
            fi
            set -C
            nohup env {flags} bash -c {shlex.quote(script)} > {quoted_job}/run.log 2>&1 < /dev/null 9>&- &
            printf '%s\n' "$!" > {quoted_job}/pid
            cat {quoted_job}/pid
        ) 9>>{quoted_job}/launch.lock
    """).strip()


def _status(remote: P100, round_id: str, stage: str):
    phase = shlex.quote(f"outputs/logs/suite/pipeline/{round_id}/{stage}")
    return remote.invoke(f"""
        if test -s {phase}/exit_code; then printf 'exit='; cat {phase}/exit_code
        elif test -s {phase}/pid; then
            pid=$(cat {phase}/pid)
            state=$(ps -p "$pid" -o stat=)
            case "$state" in ''|Z*) echo lost ;; *) echo running ;; esac
        else echo absent
        fi
    """).strip()


def _phase_results(remote: P100, benchmark: str, round_id: str, stage: str):
    phase = shlex.quote(f"outputs/logs/suite/pipeline/{round_id}/{stage}/run.log")
    reportdir = shlex.quote(f"outputs/reports/{FOLDERS[benchmark]}")
    filename = remote.invoke(rf"""
        p=$(sed -n 's/.*report=\(.*\.md\)$/\1/p' {phase} | tail -1)
        if test -n "$p"; then basename "$p" .md; fi
    """).strip()
    if not re.fullmatch(re.escape(round_id) + r"-round-[A-Za-z0-9_.-]+", filename):
        return []
    result = json.loads(remote.invoke(f"cat {reportdir}/{shlex.quote(filename)}.json"))
    if result["benchmark"] != benchmark:
        raise ValueError("Remote report has a mismatched benchmark")
    return result["results"]


def _run_phase(remote, settings, catalog, benchmark):
    tasks, files = manifest(catalog, benchmark)
    if not tasks:
        print(f"Benchmark {benchmark}: no admitted tasks", flush=True)
        return []
    stage = FOLDERS[benchmark]
    status = _status(remote, settings.round_id, stage)
    remote_catalog = remote.publish_manifest(catalog)
    if status == "absent":
        signatures = json.dumps({str(path): info["sha256"] for path, (_, info) in files.items()},
                                sort_keys=True)
        signature = sha256(signatures.encode()).hexdigest()
        marker = f"outputs/manifests/{settings.round_id}-{stage}-{signature}.verified"
        if remote.invoke(f"if test -s {shlex.quote(marker)}; then cat {shlex.quote(marker)}; fi").strip() != signature:
            for attempt in range(3):
                try:
                    transfer(settings.staging, remote.host, REMOTE_ROOT, remote_catalog, benchmark,
                             files, settings.processed)
                except (BrokenPipeError, subprocess.CalledProcessError):
                    if attempt == 2:
                        raise
                    sleep(30)
                else:
                    break
            remote.invoke(f"set -C; printf '%s\\n' {signature} > {shlex.quote(marker)}")
        pid = _launch(remote, benchmark, settings.round_id, stage, remote_catalog)
        print(f"Benchmark {benchmark}: launched PID {pid}", flush=True)
    for attempt in (1, 2):
        while (status := _status(remote, settings.round_id, stage)) == "running":
            sleep(45)
        if status == "lost" and attempt == 1:
            stage += "-recovered"
            pid = _launch(remote, benchmark, settings.round_id, stage, remote_catalog)
            print(f"Benchmark {benchmark}: recovered from checkpoints, PID {pid}", flush=True)
        else:
            break
    results = _phase_results(remote, benchmark, settings.round_id, stage)
    print(f"Benchmark {benchmark}: terminal status {status}, result rows {len(results)}", flush=True)
    return results


def collect_trec(remote):
    script = '''
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json
base = Path("outputs")
events = defaultdict(list)
rounds = ("official-v1", "official-v1-jina-v3-query-blocks")
for file in (file for run in rounds for file in (base / "logs/trec_dl" / run).glob("telemetry-*.jsonl")):
    for line in file.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "query" and row["ok"]:
            events[row["model"], row["year"]].append(row)
for path in (path for run in rounds for path in sorted((base / "metrics/trec_dl" / run).glob("*/*.json"))):
    metric = json.loads(path.read_text())
    key, year = metric["model_name"], metric["year"]
    timings = events[key,year]
    seconds = sum(item["seconds"] for item in timings)
    result = {
        "dataset": str(year), "year": year, "split": "test", "model": key,
        "model_revision": metric["model"]["revision"], "dtype": metric["model"]["dtype"],
        "primary_metric": metric["primary_metric"], "aggregate": metric["aggregate"],
        "counts": metric["counts"], "inference_seconds": seconds,
        "mean_query_seconds": seconds / len(timings) if timings else None,
        "candidate_throughput": metric["counts"]["candidates"] / seconds if seconds else None,
        "peak_allocated_mib": max((item["peak"] for item in timings), default=0) / 1024**2,
        "gpu_indexes": sorted({item.get("gpu_physical", 0) for item in timings}),
        "metrics_sha256": sha256(path.read_bytes()).hexdigest(),
        "failed_queries": 0, "status": "complete",
    }
    print(json.dumps(result))
'''
    output = remote.invoke(".venv/bin/python -c " + shlex.quote(script))
    results = list(map(json.loads, output.splitlines()))
    original = [row for row in results if row["model"] != "jina_v3"]
    if len(original) != 12:
        raise ValueError("The TREC proof and metric inventory disagree")
    jina_years = {row["dataset"] for row in results if row["model"] == "jina_v3"}
    for year in ("2019", "2020"):
        if year not in jina_years:
            results.append({"dataset": year, "year": int(year), "split": "test", "model": "jina_v3",
                            "status": "not_run", "reason": "单卡原生 eager 显存受限，独立运行未产出完整结果"})
    return results


def sync_trec_report(remote, destination: Path):
    path = "outputs/reports/trec_dl/official-v1-results.md"
    header, report = remote.invoke(f"sha256sum {path} && cat {path}").split("\n", 1)
    if sha256(report.encode()).hexdigest() != header.split()[0] or "共完成 12/12 组" not in report:
        raise ValueError("TREC report failed its SHA-256 or completion check")
    if destination.is_symlink() or (destination.exists() and destination.read_text() != report):
        destination = destination.with_stem(destination.stem + "-verified")
    with atomic_output(destination, accept_identical=True) as stream:
        stream.write(report)
    print(f"Synced the verified TREC report to {destination}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--processed", type=Path)
    parser.add_argument("--oci-manifest", type=Path, help="Recheck the latest verified archive inventory at each phase")
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--trec-report", type=Path)
    parser.add_argument("--jina-trec", action="store_true")
    parser.add_argument("--host", default="benchmark-host")
    parser.add_argument("--round-id", default="suite-v1")
    settings = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", settings.round_id):
        parser.error("Invalid round ID")
    settings.reports.mkdir(parents=True, exist_ok=True)
    remote = P100(settings.host)
    catalog = json.loads(settings.catalog.read_text())
    with run_lock(settings.reports / ".suite-pipeline" / settings.round_id):
        print("Waiting for verified completion of TREC official-v1 before starting other benchmarks",
              flush=True)
        wait_on_trec(remote)
        if settings.trec_report:
            sync_trec_report(remote, settings.trec_report)
        if settings.jina_trec:
            stage = "trec-jina"
            if _status(remote, settings.round_id, stage) == "absent":
                pid = _launch(remote, stage, settings.round_id, stage)
                print(f"Separate TREC Jina v3 parity and evaluation PID {pid}", flush=True)
            while (status := _status(remote, settings.round_id, stage)) == "running":
                sleep(45)
            print(f"Separate TREC Jina v3 terminal status {status}", flush=True)
        phases = {ORDER[0]: collect_trec(remote)}
        for benchmark in ORDER[1:]:
            if settings.oci_manifest:
                updated = build_catalog(settings.oci_manifest, settings.staging,
                                        settings.processed, {benchmark})
                catalog["tasks"] = ([item for item in catalog["tasks"] if item["benchmark"] != benchmark]
                                    + updated["tasks"])
            selected = {"tasks": [item for item in catalog["tasks"] if item["benchmark"] == benchmark]}
            phases[benchmark] = _run_phase(remote, settings, selected, benchmark)
        write_comparison(settings.reports, phases, catalog)


if __name__ == "__main__":
    main()
