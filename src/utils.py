"""
utils.py
========
Small, reusable helper functions shared across the pipeline: logging setup,
object serialization (joblib), and a timing context manager.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import joblib


def get_logger(name: str) -> logging.Logger:
    """Return a configured module-level logger.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A ``logging.Logger`` instance with a consistent format.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def save_object(obj: Any, path: Path) -> None:
    """Serialize any Python object to disk with joblib.

    Args:
        obj: The object to persist (model, scaler, encoder, ...).
        path: Destination file path. Parent directories are created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_object(path: Path) -> Any:
    """Load a joblib-serialized object from disk.

    Args:
        path: Path to the serialized object.

    Returns:
        The deserialized Python object.
    """
    return joblib.load(Path(path))


def save_json(data: dict, path: Path) -> None:
    """Write a dictionary to disk as pretty-printed JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def load_json(path: Path) -> dict:
    """Read a JSON file from disk into a dictionary."""
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


@contextmanager
def timer(task_name: str, logger: logging.Logger | None = None) -> Iterator[None]:
    """Context manager that logs how long a block of code took to run.

    Example:
        >>> with timer("Training"):
        ...     model.fit(X, y)
    """
    log = logger or get_logger(__name__)
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    log.info("%s completed in %.3f seconds", task_name, elapsed)
