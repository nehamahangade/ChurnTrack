"""Shared I/O, logging and reproducibility helpers."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger (idempotent across repeated imports)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    """Pin every RNG the pipeline touches so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    try:  # optional, only if torch happens to be installed
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
    except ImportError:
        pass


def save_table(df: pd.DataFrame, path: Path, *, index: bool = False) -> Path:
    """Write a dataframe as parquet, falling back to CSV if parquet is unavailable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=index)
        return path
    except Exception:  # pragma: no cover - environment dependent
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=index)
        return csv_path


def load_table(path: Path) -> pd.DataFrame:
    """Read a table written by :func:`save_table` (parquet or CSV)."""
    if path.exists():
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(
        f"No table at {path} (or {csv_path}). Run `python scripts/run_pipeline.py` to build it."
    )


def save_json(obj: Any, path: Path) -> Path:
    """Serialise a dict/list to pretty JSON, coercing numpy scalars."""

    def _default(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default))
    return path


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def banner(logger: logging.Logger, title: str) -> None:
    """Print a visually distinct stage header in pipeline logs."""
    bar = "═" * 66
    logger.info(bar)
    logger.info(f"  {title}")
    logger.info(bar)
