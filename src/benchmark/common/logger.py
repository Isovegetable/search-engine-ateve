"""Write a unique log per invocation so retries retain earlier failures."""

from contextlib import contextmanager
import logging
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import gmtime


@contextmanager
def run_logger(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    formatter.converter = gmtime
    logger = logging.Logger("trec_dl", level=logging.INFO)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                            prefix="attempt-", suffix=".log", delete=False) as stream:
        for output in (sys.stderr, stream):
            handler = logging.StreamHandler(output)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        try:
            logger.info("log=%s", stream.name)
            yield logger
        finally:
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                handler.close()
