"""
PostgreSQL loader.

Postgres is **optional** by design. The whole pipeline runs on local parquet
files, and the database is an alternative store for the raw tables plus the
SQL feature views in ``sql/``. That keeps the project runnable on a laptop
with no services, while still demonstrating the SQL half of the stack.

If ``DATABASE_URL`` (or the POSTGRES_* vars) is unset, every function here
reports that cleanly rather than raising.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from churntrack.config import Config, get_config
from churntrack.utils.io import banner, get_logger, load_table

log = get_logger(__name__)

TABLES = ("customers", "monthly_usage", "support_tickets", "invoices")


def get_engine(cfg: Config | None = None):
    """Return a SQLAlchemy engine, or None when Postgres is not configured."""
    cfg = cfg or get_config()
    url = cfg.database_url
    if not url:
        log.info("no DATABASE_URL / POSTGRES_* configured — skipping database step")
        return None
    try:
        from sqlalchemy import create_engine
    except ImportError:
        log.warning("SQLAlchemy not installed — skipping database step")
        return None
    try:
        engine = create_engine(url, pool_pre_ping=True)
        with engine.connect():
            pass
        log.info(f"connected to {url.split('@')[-1]}")
        return engine
    except Exception as exc:
        log.warning(f"could not connect to Postgres ({exc}) — continuing with parquet only")
        return None


def apply_schema(engine, cfg: Config | None = None) -> bool:
    cfg = cfg or get_config()
    path: Path = cfg.root / "sql" / "01_schema.sql"
    if engine is None or not path.exists():
        return False
    from sqlalchemy import text

    ddl = path.read_text()
    with engine.begin() as conn:
        for stmt in [s.strip() for s in ddl.split(";") if s.strip() and not s.strip().startswith("--")]:
            conn.execute(text(stmt))
    log.info("schema applied")
    return True


def load_raw_to_postgres(cfg: Config | None = None, chunksize: int = 20_000) -> bool:
    """Push the four raw parquet tables into Postgres."""
    cfg = cfg or get_config()
    banner(log, "OPTIONAL — Loading raw tables into PostgreSQL")
    engine = get_engine(cfg)
    if engine is None:
        return False
    apply_schema(engine, cfg)

    for name in TABLES:
        try:
            df = load_table(cfg.data_raw / f"{name}.parquet")
        except FileNotFoundError:
            log.warning(f"{name}: parquet missing, skipped")
            continue
        df.to_sql(name, engine, if_exists="append", index=False,
                  chunksize=chunksize, method="multi")
        log.info(f"  {name:18s} {len(df):>10,} rows loaded")
    return True


def read_sql(query: str, cfg: Config | None = None) -> pd.DataFrame | None:
    engine = get_engine(cfg or get_config())
    if engine is None:
        return None
    return pd.read_sql(query, engine)


if __name__ == "__main__":
    load_raw_to_postgres()
