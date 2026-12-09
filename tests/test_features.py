"""Leakage is the failure mode that matters most — test it hardest."""

from __future__ import annotations

import pandas as pd
from churntrack.features.build import LEAKY_COLUMNS, FeatureBuilder


def test_no_leaky_columns_survive(features):
    assert not LEAKY_COLUMNS.intersection(features.columns)


def test_ground_truth_hazard_is_absent(features):
    assert "churn_hazard_true" not in features.columns
    assert "shock_age" not in features.columns


def test_leakage_guard_actually_raises():
    """The guard must fail loudly, not silently pass."""
    bad = pd.DataFrame({"customer_id": ["A"], "churn_hazard_true": [0.5]})
    try:
        FeatureBuilder._assert_no_leakage(bad)
    except RuntimeError as exc:
        assert "churn_hazard_true" in str(exc)
    else:
        raise AssertionError("leakage guard did not fire on a leaky frame")


def test_target_present_and_binary(features, cfg):
    t = cfg.features["target_column"]
    assert t in features.columns
    assert set(features[t].unique()) <= {0, 1}


def test_no_nulls_in_numeric_features(features):
    num = features.select_dtypes("number")
    assert not num.isna().any().any()


def test_derived_ratios_are_bounded(features):
    for col in ("seat_utilisation", "feature_adoption_rate", "login_decline_3m"):
        if col in features:
            assert features[col].between(0, 1).all(), f"{col} outside [0,1]"


def test_ids_are_unique(features):
    assert features.customer_id.is_unique
