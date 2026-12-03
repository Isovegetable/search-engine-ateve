"""Transfer the approved fixed-candidate artifacts to a phase's P100 cache."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
from tempfile import NamedTemporaryFile

from .admission import ORDER
from .data import load_dataset, sha256_file

ADMITTED = {"READY", "PARTIAL_READY"}


def manifest(catalog: dict, benchmark: str):
    selected = [task for task in catalog["tasks"]
                if task["benchmark"] == benchmark and task["status"] in ADMITTED and task.get("format")]
    files = {}
    for task in selected:
        roots = [("raw", task["cache_path"], task["staging_path"], task["files"])]
        if task.get("processed_path"):
            roots.append(("processed", task["processed_path"], task["processed_path"], task["processed_files"]))
        for kind, remote_root, local_root, collection in roots:
            for name, record in collection.items():
                path = Path(kind) / remote_root / name
                local_name = task.get("source_aliases", {}).get(name, name) if kind == "raw" else name
                local = Path(local_root) / local_name
                if any(item.is_absolute() or ".." in item.parts for item in (path, local)):
                    raise ValueError(f"Unsafe data manifest entry: {path}")
                value = (local, record)
                if path in files and files[path] != value:
                    raise ValueError(f"Conflicting data manifest entries for {path}")
                files[path] = value
    return selected, files


def receive(stream, root: Path, selected, files) -> None:
    seen = set()
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            path = Path(member.name)
            if path not in files or path in seen or not member.isfile():
                raise ValueError(f"Unexpected archive entry: {member.name}")
            seen.add(path)
            _, expected = files[path]
            destination = root / path
            if not destination.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Destination escapes data cache: {destination}")
            if member.size != expected["size"]:
                raise ValueError(f"Unexpected file size for {path}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = sha256()
            source = archive.extractfile(member)
            with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                temporary = Path(output.name)
                try:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                        output.write(chunk)
                    if digest.hexdigest() != expected["sha256"]:
                        raise ValueError(f"Source SHA-256 mismatch for {path}")
                    if destination.exists():
                        if destination.is_symlink() or sha256_file(destination) != expected["sha256"]:
                            raise FileExistsError(f"Existing cache conflicts: {path}")
                    else:
                        output.flush()
                        os.fsync(output.fileno())
                        os.fchmod(output.fileno(), 0o644)
                        os.link(temporary, destination)
                finally:
                    temporary.unlink()
    if seen != files.keys():
        raise ValueError(f"Missing archive entries: {sorted(files.keys() - seen)}")
    for task in selected:
        prepared = root / "processed" / task["processed_path"] if task.get("processed_path") else None
        dataset = load_dataset(task, root / "raw" / task["cache_path"], prepared)
        if dataset.counts() != task["counts"]:
            raise ValueError(f"Cache counts differ from admitted data: {task['dataset']}/{task['split']}")
        print(f"cache=verified dataset={task['dataset']} split={task['split']} counts={dataset.counts()}",
              flush=True)


def transfer(staging: Path, endpoint: str, remote_root: str, remote_catalog: str,
             benchmark: str, files, processed: Path | None = None) -> None:
    sources = {}
    for path, (relative, expected) in files.items():
        root = processed if path.parts[0] == "processed" else staging
        if root is None:
            raise ValueError(f"Processed source directory is required for {path}")
        source = root / relative
        if (not source.resolve().is_relative_to(root.resolve())
                or source.stat().st_size != expected["size"]
                or sha256_file(source) != expected["sha256"]):
            raise ValueError(f"Local source is not the admitted artifact: {source}")
        sources[path] = source
    runner = [
        ".venv/bin/python", "-m", "src.benchmark.suite.cache", remote_catalog,
        "--benchmark", benchmark, "--receive",
    ]
    command = "cd " + shlex.quote(remote_root) + " && PYTHONDONTWRITEBYTECODE=1 " + shlex.join(runner)
    with subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", endpoint, command],
                          stdin=subprocess.PIPE) as process:
        with tarfile.open(fileobj=process.stdin, mode="w|") as archive:
            for path, source in sources.items():
                info = archive.gettarinfo(str(source), arcname=str(path))
                with source.open("rb") as stream:
                    archive.addfile(info, stream)
        process.stdin.close()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, process.args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--benchmark", choices=ORDER[1:], required=True)
    parser.add_argument("--receive", action="store_true")
    parser.add_argument("--staging", type=Path)
    parser.add_argument("--processed", type=Path)
    parser.add_argument("--host", default="benchmark-host")
    parser.add_argument("--remote-root", default="/srv/reranker-benchmark")
    parser.add_argument("--remote-catalog", default="outputs/manifests/suite-v1.json")
    options = parser.parse_args(argv)
    selected, files = manifest(json.loads(options.catalog.read_text()), options.benchmark)
    if not files:
        parser.error("No admitted artifacts for this phase")
    if options.receive:
        import sys
        receive(sys.stdin.buffer, Path("data"), selected, files)
    else:
        if options.staging is None:
            parser.error("--staging is required for transfer")
        transfer(options.staging, options.host, options.remote_root, options.remote_catalog,
                 options.benchmark, files, options.processed)


if __name__ == "__main__":
    main()
