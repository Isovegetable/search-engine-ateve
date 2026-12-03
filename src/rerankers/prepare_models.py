"""Inventory and fetch verified, pinned Hugging Face snapshots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "outputs/logs/models"


def digests(path, upstream):
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(chunk)
            if "lfs" not in upstream:
                blob.update(chunk)
    if "lfs" in upstream:
        valid = sha.hexdigest() == upstream["lfs"]["sha256"]
    else:
        valid = blob.hexdigest() == upstream["blobId"]
    return valid, sha.hexdigest()


def inspect_file(path, upstream):
    result = {"path": upstream["rfilename"], "expected_bytes": upstream["size"]}
    if "lfs" in upstream:
        result["expected_sha256"] = upstream["lfs"]["sha256"]
    if not path.is_file():
        return dict(result, status="missing")
    size = path.stat().st_size
    if size != upstream["size"]:
        return dict(result, status="size_mismatch", bytes=size)
    valid, sha = digests(path, upstream)
    return dict(result, status="verified" if valid else "hash_mismatch", bytes=size, sha256=sha)


def inventory(directory, files):
    actual = sorted(p for p in directory.rglob("*") if p.is_file())
    return {
        "exists": directory.is_dir(),
        "disk_bytes": sum(p.stat().st_blocks * 512 for p in actual),
        "partial_files": [str(p.relative_to(directory)) for p in actual
                          if p.name.endswith((".part", ".incomplete", ".partial"))],
        "files": [inspect_file(directory / f["rfilename"], f) for f in files],
    }


def save(name, data):
    path = LOGS / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def upstream_metadata(key, repo, revision):
    name = f"{key}.upstream.json"
    path = LOGS / name
    if path.is_file():
        metadata = json.loads(path.read_text())
    else:
        url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
        response = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "60", url]
        )
        response = json.loads(response)
        metadata = {field: response[field] for field in ("id", "sha", "siblings")}
    if (metadata["id"], metadata["sha"]) != (repo, revision):
        raise ValueError(f"Metadata does not match pinned checkpoint: {repo}@{revision}")
    if not path.is_file():
        save(name, metadata)
    return metadata


def fetch(directory, repo, revision, upstream):
    target = directory / upstream["rfilename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{revision}.part")
    if partial.is_file() and partial.stat().st_size >= upstream["size"]:
        existing = inspect_file(partial, upstream)
        if existing["status"] == "verified":
            partial.replace(target)
            return existing
        partial.unlink()
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{quote(upstream['rfilename'])}"
    for attempt in range(4):
        command = ["curl", "--fail", "--silent", "--show-error", "--location",
                   "--connect-timeout", "20", "--speed-time", "45", "--speed-limit", "1024",
                   "--continue-at", "-", "--output", str(partial),
                   f"{url}?download=true&request={uuid4().hex}"]
        result = subprocess.run(command, check=False)
        if partial.is_file() and partial.stat().st_size == upstream["size"]:
            checked = inspect_file(partial, upstream)
            if checked["status"] == "verified":
                partial.replace(target)
                return checked
            partial.unlink()
        if result.returncode in (33, 36) and partial.is_file():
            # A server that rejects Range cannot resume this particular partial.
            partial.unlink()
        print(f"{repo}: retry {attempt + 1} for {upstream['rfilename']}", flush=True)
    raise RuntimeError(f"Unable to verify download: {repo}/{upstream['rfilename']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    with (LOGS / ".prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = {}
        plans = []
        for model in config["models"]:
            key, repo, revision = (model[k] for k in ("key", "repo_id", "revision"))
            metadata = upstream_metadata(key, repo, revision)
            # Use the complete official Transformers snapshot, skipping alternate ONNX exports.
            files = [f for f in metadata["siblings"] if not f["rfilename"].startswith("onnx/")]
            directory = ROOT / "models" / model["directory"]
            initial[key] = inventory(directory, files)
            plans.append((key, repo, revision, files, directory))
            checked = initial[key]
            verified = sum(f["status"] == "verified" for f in checked["files"])
            print(f"{key}: {verified}/{len(files)} files, {checked['disk_bytes']} disk bytes, "
                  f"{len(checked['partial_files'])} partials", flush=True)
        if args.inventory_only:
            save("inventory.json", initial)
            return
        if not (LOGS / "inventory-before.json").exists():
            save("inventory-before.json", initial)
        failures = []
        for key, repo, revision, files, directory in plans:
            try:
                pending = [f for f, current in zip(files, initial[key]["files"])
                           if current["status"] != "verified"]
                with ThreadPoolExecutor(max_workers=5) as pool:
                    list(pool.map(lambda f: fetch(directory, repo, revision, f), pending))
                final = inventory(directory, files)
                if any(f["status"] != "verified" for f in final["files"]):
                    raise RuntimeError(f"Final inventory failed: {repo}")
                save(f"{key}.manifest.json", dict(final, repo_id=repo, revision=revision,
                                                downloaded=[f["rfilename"] for f in pending]))
                print(f"{key}: verified {len(files)} files at {revision}", flush=True)
            except Exception as exc:
                failures.append(key)
                print(f"{key}: {exc}", flush=True)
        if failures:
            raise SystemExit(f"Failed snapshots: {', '.join(failures)}")


if __name__ == "__main__":
    main()
