# ===========================================================================
#  ChurnTrack
# ===========================================================================
PY        ?= python3
VENV      := .venv
BIN       := $(VENV)/bin
PYTHONPATH := src

export PYTHONPATH

.DEFAULT_GOAL := help
.PHONY: help setup pipeline generate features segment train explain score recommend \
        api app test lint clean docker-up docker-down postgres validate-palette ceiling all

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	 | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup:  ## Create the virtualenv and install dependencies
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	@echo "✓ environment ready — now run: make pipeline"

all: pipeline test  ## Full build: pipeline + tests

pipeline:  ## Run the whole pipeline (generate → recommend)
	$(BIN)/python scripts/run_pipeline.py

generate:  ## 1. Simulate the subscription business
	$(BIN)/python scripts/run_pipeline.py --only generate
features:  ## 2. Build point-in-time features
	$(BIN)/python scripts/run_pipeline.py --only features
segment:   ## 3. RFM + behavioural segmentation
	$(BIN)/python scripts/run_pipeline.py --only segment
train:     ## 4. Train LR / Random Forest / XGBoost
	$(BIN)/python scripts/run_pipeline.py --only train
explain:   ## 5. SHAP attributions
	$(BIN)/python scripts/run_pipeline.py --only explain
score:     ## 6. Score the live book
	$(BIN)/python scripts/run_pipeline.py --only score
recommend: ## 7. Retention plays + budget allocation
	$(BIN)/python scripts/run_pipeline.py --only recommend

postgres:  ## Load raw tables into PostgreSQL (needs DATABASE_URL)
	$(BIN)/python -m churntrack.data.db

api:  ## Serve the FastAPI app on :8000
	$(BIN)/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

app:  ## Serve the Streamlit dashboard on :8501
	$(BIN)/streamlit run app/streamlit_app.py

test:  ## Run the test suite
	$(BIN)/pytest tests -q

lint:  ## Lint with ruff
	$(BIN)/ruff check src api app scripts tests

ceiling:  ## Benchmark the model against the data's signal ceiling
	$(BIN)/python scripts/benchmark_ceiling.py

validate-palette:  ## Re-validate the dashboard colour palette
	@echo "— categorical (retention plays) —"
	@$(BIN)/python scripts/validate_palette.py "#257de0,#f47230,#00b894,#f2a600,#ee7fac,#008a17" --mode light
	@echo "— ordinal ramp (risk bands) —"
	@$(BIN)/python scripts/validate_palette.py "#84b9f3,#338ced,#1b64be,#0e3d7e" --mode light --ordinal

docker-up:    ## Start Postgres + API + dashboard
	docker compose up --build
docker-down:  ## Stop and remove containers
	docker compose down -v

clean:  ## Remove generated data and artefacts
	rm -rf data/raw/*.parquet data/raw/*.csv \
	       data/processed/*.parquet data/processed/*.csv \
	       artifacts/models/* artifacts/explainers/* \
	       artifacts/reports/* artifacts/figures/*
	find . -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true
	@echo "✓ cleaned (run 'make pipeline' to rebuild)"
