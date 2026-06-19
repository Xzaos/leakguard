from __future__ import annotations

import pandas as pd

from leakguard.report import Violation


def check_split_integrity(
    train_idx: pd.Index,
    test_idx: pd.Index,
    name: str = "split",
) -> list[Violation]:
    violations: list[Violation] = []

    overlap = train_idx.intersection(test_idx)
    if len(overlap) > 0:
        violations.append(
            Violation(
                rule_id="RUNTIME_SPLIT_OVERLAP",
                severity="HIGH",
                location=name,
                message=f"{len(overlap)} index value(s) appear in both train and test sets.",
                fix_hint="Ensure train and test indices are disjoint.",
            )
        )

    if isinstance(train_idx, pd.DatetimeIndex) and isinstance(test_idx, pd.DatetimeIndex):
        if len(train_idx) > 0 and len(test_idx) > 0:
            train_max = train_idx.max()
            test_min = test_idx.min()
            if train_max >= test_min:
                violations.append(
                    Violation(
                        rule_id="RUNTIME_TEMPORAL_LEAK",
                        severity="HIGH",
                        location=name,
                        message=(
                            f"Train set extends to {train_max} but test set starts at {test_min}. "
                            "Train dates must all precede test dates."
                        ),
                        fix_hint="Sort by date and split temporally without overlap.",
                    )
                )

    return violations


def check_target_correlation(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.99,
) -> list[Violation]:
    violations: list[Violation] = []

    for col in X.columns:
        corr = X[col].corr(y)
        if pd.isna(corr):
            continue
        if abs(corr) >= threshold:
            violations.append(
                Violation(
                    rule_id="RUNTIME_TARGET_CORR",
                    severity="HIGH",
                    location=f"feature:{col}",
                    message=f"Feature '{col}' has |corr| = {abs(corr):.4f} with target (threshold={threshold}).",
                    fix_hint="Feature may be derived from or leak the target.",
                )
            )

    return violations
