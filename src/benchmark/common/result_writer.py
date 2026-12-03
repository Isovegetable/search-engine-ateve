"""Publish complete files atomically, preserving existing results."""

from contextlib import contextmanager
import fcntl
import filecmp
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def run_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another invocation is using {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def atomic_output(path: Path, *, accept_identical: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if not accept_identical or not filecmp.cmp(temporary, path, shallow=False):
                    raise FileExistsError(f"Existing output conflicts with this run: {path}")
            else:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            temporary.unlink()


def write_json(path: Path, value, *, accept_identical: bool = False) -> None:
    with atomic_output(path, accept_identical=accept_identical) as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")
