"""
Configuration loading for ChurnTrack.

A single ``Config`` object is built from ``config/config.yaml`` plus any
environment overrides from ``.env``.  Every module in the pipeline resolves
paths through this object, so the project can be relocated or containerised
without touching code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# --------------------------------------------------------------------------
# Project root resolution: src/churntrack/config.py -> src/churntrack -> src -> root
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no hard dependency on python-dotenv at import time)."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Config:
    """Typed accessor over the YAML config tree."""

    raw: dict[str, Any] = field(repr=False)
    root: Path = PROJECT_ROOT

    # ---------------- section accessors ----------------
    @property
    def project(self) -> dict[str, Any]:
        return self.raw["project"]

    @property
    def simulation(self) -> dict[str, Any]:
        return self.raw["simulation"]

    @property
    def features(self) -> dict[str, Any]:
        return self.raw["features"]

    @property
    def segmentation(self) -> dict[str, Any]:
        return self.raw["segmentation"]

    @property
    def modeling(self) -> dict[str, Any]:
        return self.raw["modeling"]

    @property
    def explainability(self) -> dict[str, Any]:
        return self.raw["explainability"]

    @property
    def retention(self) -> dict[str, Any]:
        return self.raw["retention"]

    @property
    def seed(self) -> int:
        return int(os.getenv("RANDOM_SEED", self.project.get("random_seed", 42)))

    # ---------------- path helpers ----------------
    def path(self, key: str) -> Path:
        """Resolve a configured path key to an absolute path, creating it if needed."""
        rel = self.raw["paths"][key]
        p = self.root / rel
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def data_raw(self) -> Path:
        return self.path("data_raw")

    @property
    def data_processed(self) -> Path:
        return self.path("data_processed")

    @property
    def models_dir(self) -> Path:
        return self.path("models")

    @property
    def explainers_dir(self) -> Path:
        return self.path("explainers")

    @property
    def reports_dir(self) -> Path:
        return self.path("reports")

    @property
    def figures_dir(self) -> Path:
        return self.path("figures")

    # ---------------- database ----------------
    @property
    def database_url(self) -> str | None:
        """
        SQLAlchemy URL for PostgreSQL, or ``None`` when Postgres is not configured.

        The pipeline is deliberately tolerant here: if no database is available
        it falls back to parquet files on disk, so the project runs anywhere.
        """
        if url := os.getenv("DATABASE_URL"):
            return url
        user = os.getenv("POSTGRES_USER")
        password = os.getenv("POSTGRES_PASSWORD")
        db = os.getenv("POSTGRES_DB")
        if not (user and password and db):
            return None
        host = os.getenv("POSTGRES_HOST", "localhost")
        port = os.getenv("POSTGRES_PORT", "5432")
        return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


@lru_cache(maxsize=1)
def get_config(path: str | Path | None = None) -> Config:
    """Load (and memoise) the project configuration."""
    _load_dotenv(PROJECT_ROOT / ".env")
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open() as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw)
