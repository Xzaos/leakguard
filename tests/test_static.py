from __future__ import annotations

import os

from leakguard.static.rules import (
    check_negative_shift,
    check_fit_before_split,
    check_shuffle_time_series,
    scan_file,
)


def test_negative_shift_detects_shift_minus_one():
    source = "df['feat'] = df['close'].shift(-1)"
    violations = check_negative_shift(source, "test.py")
    assert len(violations) == 1
    assert violations[0].severity == "HIGH"
    assert violations[0].rule_id == "STATIC_NEGATIVE_SHIFT"


def test_negative_shift_does_not_flag_positive_shift():
    source = "df['feat'] = df['close'].shift(1)"
    violations = check_negative_shift(source, "test.py")
    assert violations == []


def test_negative_shift_does_not_flag_zero_shift():
    source = "df['feat'] = df['close'].shift(0)"
    violations = check_negative_shift(source, "test.py")
    assert violations == []


def test_fit_before_split_detects_fit_before_split():
    source = "\n".join([
        "scaler = StandardScaler()",
        "X_scaled = scaler.fit_transform(X)",
        "X_train, X_test = train_test_split(X_scaled)",
    ])
    violations = check_fit_before_split(source, "test.py")
    assert len(violations) >= 1
    assert all(v.severity == "HIGH" for v in violations)
    assert all(v.rule_id == "STATIC_FIT_BEFORE_SPLIT" for v in violations)


def test_fit_before_split_no_violation_when_fit_after_split():
    source = "\n".join([
        "X_train, X_test = train_test_split(X)",
        "scaler = StandardScaler()",
        "X_train = scaler.fit_transform(X_train)",
    ])
    violations = check_fit_before_split(source, "test.py")
    assert violations == []


def test_shuffle_time_series_detects_shuffle_true_on_time_data():
    source = "X_train, X_test, y_train, y_test = train_test_split(ts_data, y, shuffle=True)"
    violations = check_shuffle_time_series(source, "test.py")
    assert len(violations) == 1
    assert violations[0].severity == "MEDIUM"
    assert violations[0].rule_id == "STATIC_SHUFFLE_TIME_SERIES"


def test_shuffle_time_series_no_flag_when_shuffle_false():
    source = "X_train, X_test = train_test_split(ts_data, y, shuffle=False)"
    violations = check_shuffle_time_series(source, "test.py")
    assert violations == []


def test_shuffle_time_series_no_flag_on_non_time_data():
    source = "X_train, X_test = train_test_split(features, y, shuffle=True)"
    violations = check_shuffle_time_series(source, "test.py")
    assert violations == []


def test_scan_file_returns_violations_on_leaky_example():
    examples_dir = os.path.join(os.path.dirname(__file__), "..", "examples")
    leaky_path = os.path.join(examples_dir, "leaky_backtest.py")
    violations = scan_file(leaky_path)
    assert len(violations) > 0
    severities = {v.severity for v in violations}
    assert "HIGH" in severities


def test_scan_file_clean_example_has_no_high_violations():
    examples_dir = os.path.join(os.path.dirname(__file__), "..", "examples")
    clean_path = os.path.join(examples_dir, "clean_backtest.py")
    violations = scan_file(clean_path)
    high = [v for v in violations if v.severity == "HIGH"]
    assert high == []
