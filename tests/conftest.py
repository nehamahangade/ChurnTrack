"""Shared fixtures. Artefact-dependent tests skip cleanly if the pipeline hasn't run."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from churntrack.config import get_config  # noqa: E402
from churntrack.utils.io import load_table  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return get_config()


def _maybe(path: Path):
    try:
        return load_table(path)
    except FileNotFoundError:
        pytest.skip(f"{path.name} not built — run `python scripts/run_pipeline.py`")


@pytest.fixture(scope="session")
def features(cfg):
    return _maybe(cfg.data_processed / "features_segmented.parquet")


@pytest.fixture(scope="session")
def scored(cfg):
    return _maybe(cfg.data_processed / "scored_customers.parquet")


@pytest.fixture(scope="session")
def drivers(cfg):
    return _maybe(cfg.data_processed / "customer_drivers.parquet")


@pytest.fixture(scope="session")
def raw_customers(cfg):
    return _maybe(cfg.data_raw / "customers.parquet")


@pytest.fixture(scope="session")
def raw_usage(cfg):
    return _maybe(cfg.data_raw / "monthly_usage.parquet")
