from __future__ import annotations

import numpy as np
import pandas as pd

from leakguard.runtime.splits import check_split_integrity, check_target_correlation
from leakguard.runtime.guard import LeakageGuard


def test_split_integrity_catches_overlapping_indices():
    train = pd.Index([1, 2, 3, 4, 5])
    test = pd.Index([4, 5, 6, 7, 8])
    violations = check_split_integrity(train, test)
    rule_ids = {v.rule_id for v in violations}
    assert "RUNTIME_SPLIT_OVERLAP" in rule_ids
    assert all(v.severity == "HIGH" for v in violations)


def test_split_integrity_catches_train_dates_after_test_dates():
    train = pd.date_range("2021-01-01", periods=5, freq="D")
    test = pd.date_range("2020-01-01", periods=5, freq="D")
    violations = check_split_integrity(
        pd.DatetimeIndex(train), pd.DatetimeIndex(test)
    )
    rule_ids = {v.rule_id for v in violations}
    assert "RUNTIME_TEMPORAL_LEAK" in rule_ids


def test_split_integrity_catches_overlapping_datetime_indices():
    train = pd.date_range("2020-01-01", periods=10, freq="D")
    test = pd.date_range("2020-01-08", periods=5, freq="D")
    violations = check_split_integrity(
        pd.DatetimeIndex(train), pd.DatetimeIndex(test)
    )
    rule_ids = {v.rule_id for v in violations}
    assert "RUNTIME_TEMPORAL_LEAK" in rule_ids or "RUNTIME_SPLIT_OVERLAP" in rule_ids


def test_split_integrity_passes_on_clean_temporal_split():
    train = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=100, freq="D"))
    test = pd.DatetimeIndex(pd.date_range("2020-04-10", periods=50, freq="D"))
    violations = check_split_integrity(train, test)
    assert violations == []


def test_target_correlation_catches_high_correlation():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.standard_normal(200))
    X = pd.DataFrame({"leaky": y + rng.normal(0, 0.001, 200), "noise": rng.standard_normal(200)})
    violations = check_target_correlation(X, y, threshold=0.99)
    flagged = {v.location for v in violations}
    assert "feature:leaky" in flagged
    assert not any("noise" in v.location for v in violations)


def test_target_correlation_passes_on_uncorrelated_features():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.standard_normal(200))
    X = pd.DataFrame({
        "a": rng.standard_normal(200),
        "b": rng.standard_normal(200),
    })
    violations = check_target_correlation(X, y, threshold=0.99)
    assert violations == []


def test_leakage_guard_catches_future_timestamps():
    train_idx = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=100, freq="D"))
    future_idx = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=120, freq="D"))
    rng = np.random.default_rng(0)
    feature_df = pd.DataFrame({"feat": rng.standard_normal(120)}, index=future_idx)

    with LeakageGuard(train_index=train_idx) as guard:
        guard.check_index(feature_df)

    assert len(guard.violations) == 1
    assert guard.violations[0].rule_id == "RUNTIME_FUTURE_INDEX"
    assert guard.violations[0].severity == "HIGH"


def test_leakage_guard_passes_on_valid_index():
    train_idx = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=100, freq="D"))
    rng = np.random.default_rng(0)
    feature_df = pd.DataFrame({"feat": rng.standard_normal(100)}, index=train_idx)

    with LeakageGuard(train_index=train_idx) as guard:
        guard.check_index(feature_df)

    assert guard.violations == []
