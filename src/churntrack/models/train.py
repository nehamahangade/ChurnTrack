"""
Churn model training.

Three models, deliberately chosen to span the interpretability/accuracy axis:

* **Logistic Regression** — the honest baseline.  If the fancy models cannot
  beat a well-regularised LR by a meaningful margin, they are not worth the
  operational cost.
* **Random Forest** — captures interactions, resistant to noisy features.
* **XGBoost** — usually the winner on tabular churn; handles imbalance well
  via ``scale_pos_weight``.

Two things that matter more than the model choice
-------------------------------------------------
1. **Probability calibration.**  Revenue-at-risk is ``P(churn) x value``.  An
   uncalibrated score ruins that arithmetic even if the ranking is perfect, so
   every model is wrapped in isotonic calibration fitted on a held-out split.
2. **PR-AUC over ROC-AUC.**  At a ~5% base rate, ROC-AUC flatters everything.
   Average precision is the metric that reflects what a retention team feels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churntrack.config import Config, get_config
from churntrack.utils.io import banner, get_logger, load_table, save_json, set_seed

log = get_logger(__name__)

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False
    log.warning("xgboost not installed — that model will be skipped")

# Columns that are identifiers or economics, never predictors.
EXCLUDE_FROM_X = {
    "customer_id",
    "churned",
    "behaviour_cluster",
    "arr",
    "monthly_recurring_revenue",  # duplicated by `mrr`
}


@dataclass
class TrainedModel:
    name: str
    pipeline: Pipeline
    metrics: dict[str, float]
    threshold: float = 0.5
    extras: dict[str, Any] = field(default_factory=dict)


# ==========================================================================
#  Metrics
# ==========================================================================
def lift_at_k(y_true: np.ndarray, y_score: np.ndarray, k: float = 0.10) -> float:
    """How many times better than random is the top-k% of the ranked list?"""
    n = max(1, int(len(y_score) * k))
    order = np.argsort(-y_score)[:n]
    base = y_true.mean()
    return float(y_true[order].mean() / base) if base > 0 else float("nan")


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: float = 0.10) -> float:
    """Share of all churners captured in the top-k% of the ranked list."""
    n = max(1, int(len(y_score) * k))
    order = np.argsort(-y_score)[:n]
    total = y_true.sum()
    return float(y_true[order].sum() / total) if total > 0 else float("nan")


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "lift@10%": lift_at_k(y_true, y_prob, 0.10),
        "recall@10%": recall_at_k(y_true, y_prob, 0.10),
        "lift@20%": lift_at_k(y_true, y_prob, 0.20),
        "recall@20%": recall_at_k(y_true, y_prob, 0.20),
        "threshold": float(threshold),
    }


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick the operating point that maximises F1 on the validation split."""
    grid = np.linspace(0.02, 0.9, 120)
    scores = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


# ==========================================================================
#  Trainer
# ==========================================================================
class ChurnTrainer:
    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or get_config()
        self.mcfg = self.cfg.modeling
        self.target = self.cfg.features["target_column"]
        set_seed(self.cfg.seed)

    # ------------------------------------------------------------------
    def load(self) -> pd.DataFrame:
        path = self.cfg.data_processed / "features_segmented.parquet"
        if not path.exists() and not path.with_suffix(".csv").exists():
            path = self.cfg.data_processed / "features.parquet"
        return load_table(path)

    # ------------------------------------------------------------------
    def split(self, df: pd.DataFrame):
        feature_cols = [c for c in df.columns if c not in EXCLUDE_FROM_X]
        X = df[feature_cols]
        y = df[self.target].to_numpy()

        strat = y if self.mcfg.get("stratify", True) else None
        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X, y,
            test_size=self.mcfg["test_size"],
            random_state=self.cfg.seed,
            stratify=strat,
        )
        strat2 = y_tmp if self.mcfg.get("stratify", True) else None
        val_frac = self.mcfg["validation_size"] / (1 - self.mcfg["test_size"])
        X_train, X_val, y_train, y_val = train_test_split(
            X_tmp, y_tmp,
            test_size=val_frac,
            random_state=self.cfg.seed,
            stratify=strat2,
        )
        log.info(
            f"split -> train {len(X_train):,} | val {len(X_val):,} | test {len(X_test):,}  "
            f"(churn: {y_train.mean():.2%} / {y_val.mean():.2%} / {y_test.mean():.2%})"
        )
        return X_train, X_val, X_test, y_train, y_val, y_test, feature_cols

    # ------------------------------------------------------------------
    def preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        log.info(f"preprocessing: {len(num_cols)} numeric, {len(cat_cols)} categorical")
        return ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]),
                    num_cols,
                ),
                (
                    "cat",
                    Pipeline([
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]),
                    cat_cols,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

    # ------------------------------------------------------------------
    def estimators(self, y_train: np.ndarray) -> dict[str, Any]:
        cfgm = self.mcfg["models"]
        pos = max(1, int(y_train.sum()))
        neg = int(len(y_train) - pos)
        scale_pos_weight = neg / pos
        out: dict[str, Any] = {}

        if cfgm["logistic_regression"]["enabled"]:
            out["logistic_regression"] = LogisticRegression(
                **cfgm["logistic_regression"]["params"],
                class_weight=self.mcfg.get("class_weight", "balanced"),
                random_state=self.cfg.seed,
            )
        if cfgm["random_forest"]["enabled"]:
            out["random_forest"] = RandomForestClassifier(
                **cfgm["random_forest"]["params"],
                class_weight=self.mcfg.get("class_weight", "balanced"),
                random_state=self.cfg.seed,
            )
        if cfgm["xgboost"]["enabled"] and HAS_XGB:
            xgb_kwargs = dict(cfgm["xgboost"]["params"])
            if cfgm["xgboost"].get("use_scale_pos_weight", False):
                xgb_kwargs["scale_pos_weight"] = scale_pos_weight
            out["xgboost"] = XGBClassifier(
                **xgb_kwargs,
                random_state=self.cfg.seed,
                tree_method="hist",
                n_jobs=-1,
            )
        log.info(f"models to train: {list(out)}  (scale_pos_weight={scale_pos_weight:.1f})")
        return out

    # ------------------------------------------------------------------
    def run(self) -> dict[str, TrainedModel]:
        banner(log, "STAGE 4 — Training churn models")
        df = self.load()
        X_train, X_val, X_test, y_train, y_val, y_test, feature_cols = self.split(df)
        pre = self.preprocessor(X_train)
        calibrate = bool(self.mcfg.get("calibrate", True))

        results: dict[str, TrainedModel] = {}
        test_probs: dict[str, np.ndarray] = {}
        for name, est in self.estimators(y_train).items():
            log.info(f"── training {name} ──")
            pipe = Pipeline([("pre", pre), ("clf", est)])
            pipe.fit(X_train, y_train)

            if calibrate:
                # Calibrate the *fitted* pipeline on the validation split.
                calibrated = CalibratedClassifierCV(pipe, method="isotonic", cv="prefit")
                calibrated.fit(X_val, y_val)
                scorer = calibrated
            else:
                scorer = pipe

            p_val = scorer.predict_proba(X_val)[:, 1]
            thr = best_f1_threshold(y_val, p_val)

            p_test = scorer.predict_proba(X_test)[:, 1]
            test_probs[name] = p_test
            metrics = evaluate(y_test, p_test, thr)
            log.info(
                f"   ROC-AUC {metrics['roc_auc']:.4f} | PR-AUC {metrics['pr_auc']:.4f} | "
                f"Brier {metrics['brier']:.4f} | lift@10% {metrics['lift@10%']:.2f}x | "
                f"recall@10% {metrics['recall@10%']:.2%} | thr {thr:.3f}"
            )
            results[name] = TrainedModel(
                name=name,
                pipeline=scorer,
                metrics=metrics,
                threshold=thr,
                extras={"base_pipeline": pipe, "feature_cols": feature_cols},
            )

        self._persist(results, feature_cols, X_test, y_test, df, test_probs)
        return results

    # ------------------------------------------------------------------
    def _persist(
        self,
        results: dict[str, TrainedModel],
        feature_cols: list[str],
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        df: pd.DataFrame,
        test_probs: dict[str, np.ndarray] | None = None,
    ) -> None:
        mdir: Path = self.cfg.models_dir
        best_name = max(results, key=lambda k: results[k].metrics["pr_auc"])
        log.info(f"best model by PR-AUC: {best_name}")

        for name, tm in results.items():
            joblib.dump(
                {
                    "model": tm.pipeline,
                    "base_pipeline": tm.extras["base_pipeline"],
                    "threshold": tm.threshold,
                    "metrics": tm.metrics,
                    "feature_cols": feature_cols,
                    "name": name,
                },
                mdir / f"{name}.joblib",
            )

        joblib.dump(
            {
                "model": results[best_name].pipeline,
                "base_pipeline": results[best_name].extras["base_pipeline"],
                "threshold": results[best_name].threshold,
                "metrics": results[best_name].metrics,
                "feature_cols": feature_cols,
                "name": best_name,
            },
            mdir / "best_model.joblib",
        )

        # Keep a test set on disk for SHAP + dashboard reproducibility.
        X_test.assign(churned=y_test).to_parquet(self.cfg.data_processed / "test_set.parquet")

        # Held-out predictions. Any performance curve MUST be drawn from these:
        # the scored book contains training rows, and a Random Forest ranks its
        # own training data almost perfectly, which would make the gain curve a lie.
        if test_probs:
            preds = pd.DataFrame({"churned": y_test})
            for n, p in test_probs.items():
                preds[f"prob_{n}"] = p
            preds["best_model"] = best_name
            preds.to_parquet(self.cfg.data_processed / "test_predictions.parquet")
            log.info(f"held-out test predictions saved ({len(preds):,} rows)")

        comparison = pd.DataFrame({n: t.metrics for n, t in results.items()}).T
        comparison.index.name = "model"
        log.info("\n" + comparison.round(4).to_string())
        comparison.reset_index().to_parquet(self.cfg.reports_dir / "model_comparison.parquet")
        save_json(
            {
                "best_model": best_name,
                "metrics": {n: t.metrics for n, t in results.items()},
                "n_features": len(feature_cols),
                "n_rows": int(len(df)),
                "churn_rate": float(df[self.target].mean()),
            },
            self.cfg.reports_dir / "model_metrics.json",
        )
        log.info(f"models + metrics written to {mdir}")


def train_and_save(cfg: Config | None = None) -> dict[str, TrainedModel]:
    return ChurnTrainer(cfg).run()


if __name__ == "__main__":
    train_and_save()
