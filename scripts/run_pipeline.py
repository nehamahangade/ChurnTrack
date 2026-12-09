#!/usr/bin/env python
"""
ChurnTrack end-to-end pipeline.

    python scripts/run_pipeline.py              # everything
    python scripts/run_pipeline.py --from train # resume from a stage
    python scripts/run_pipeline.py --only explain
    python scripts/run_pipeline.py --with-postgres

Stages run in dependency order; each writes its artefacts to disk so the next
can be run independently.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churntrack.config import get_config  # noqa: E402
from churntrack.utils.io import banner, get_logger  # noqa: E402

log = get_logger("churntrack.pipeline")

STAGES = ["generate", "features", "segment", "train", "explain", "score", "recommend"]


def run_stage(name: str) -> None:
    t0 = time.time()
    if name == "generate":
        from churntrack.data.generate import generate_and_save
        generate_and_save()
    elif name == "features":
        from churntrack.features.build import build_and_save
        build_and_save()
    elif name == "segment":
        from churntrack.features.segmentation import segment_and_save
        segment_and_save()
    elif name == "train":
        from churntrack.models.train import train_and_save
        train_and_save()
    elif name == "explain":
        from churntrack.models.explain import explain_and_save
        explain_and_save()
    elif name == "score":
        from churntrack.models.predict import score_book
        score_book()
    elif name == "recommend":
        from churntrack.retention.recommend import recommend_and_save
        recommend_and_save()
    else:
        raise ValueError(f"Unknown stage: {name}")
    log.info(f"✓ stage '{name}' finished in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the ChurnTrack pipeline")
    ap.add_argument("--from", dest="start", choices=STAGES, help="resume from this stage")
    ap.add_argument("--only", choices=STAGES, help="run a single stage")
    ap.add_argument("--with-postgres", action="store_true",
                    help="also load raw tables into PostgreSQL (needs DATABASE_URL)")
    a = ap.parse_args()

    stages = [a.only] if a.only else STAGES[STAGES.index(a.start):] if a.start else STAGES

    cfg = get_config()
    banner(log, f"ChurnTrack pipeline — {len(stages)} stage(s)")
    log.info(f"project root: {cfg.root}")
    log.info(f"stages: {' → '.join(stages)}")

    t0 = time.time()
    for s in stages:
        run_stage(s)

    if a.with_postgres:
        from churntrack.data.db import load_raw_to_postgres
        load_raw_to_postgres(cfg)

    banner(log, f"PIPELINE COMPLETE in {time.time() - t0:.1f}s")
    log.info("Next:")
    log.info("   uvicorn api.main:app --reload    →  http://localhost:8000/docs")
    log.info("   streamlit run app/streamlit_app.py    →  http://localhost:8501")


if __name__ == "__main__":
    main()
