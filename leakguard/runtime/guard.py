from __future__ import annotations

import pandas as pd

from leakguard.report import Violation


class LeakageGuard:
    def __init__(self, train_index: pd.Index) -> None:
        self._train_index = train_index
        self.violations: list[Violation] = []

    def __enter__(self) -> "LeakageGuard":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        pass

    def check_index(self, df: pd.DataFrame) -> None:
        if not isinstance(self._train_index, pd.DatetimeIndex):
            return
        if not isinstance(df.index, pd.DatetimeIndex):
            return
        if len(self._train_index) == 0 or len(df.index) == 0:
            return

        train_max = self._train_index.max()
        future = df.index[df.index > train_max]
        if len(future) > 0:
            self.violations.append(
                Violation(
                    rule_id="RUNTIME_FUTURE_INDEX",
                    severity="HIGH",
                    location=f"LeakageGuard.check_index:{df.index.name or 'index'}",
                    message=(
                        f"{len(future)} timestamp(s) in feature DataFrame exceed "
                        f"train_index max ({train_max})."
                    ),
                    fix_hint="Ensure feature computation uses only data up to the train cutoff.",
                )
            )


def assert_fit_on_train_only(
    estimator: object,
    train_idx: pd.Index,
    full_idx: pd.Index,
) -> None:
    if len(full_idx) > len(train_idx):
        raise ValueError(
            f"Estimator {type(estimator).__name__!r} appears to have been fit on "
            f"{len(full_idx)} samples but train set has only {len(train_idx)} samples. "
            "Fit the estimator exclusively on training data to avoid leakage."
        )
