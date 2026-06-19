from __future__ import annotations

import ast
from pathlib import Path

from leakguard.report import Violation

_SPLIT_MARKERS = {"train_test_split", "split"}
_TIME_SERIES_NAMES = {"date", "time", "ts", "price"}


def _loc(filename: str, node: ast.AST) -> str:
    return f"{filename}:{getattr(node, 'lineno', '?')}"


def check_negative_shift(source: str, filename: str) -> list[Violation]:
    tree = ast.parse(source)
    violations: list[Violation] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "shift"):
            continue
        if not node.args:
            continue
        arg = node.args[0]
        if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
            if isinstance(arg.operand, ast.Constant) and arg.operand.value > 0:
                violations.append(
                    Violation(
                        rule_id="STATIC_NEGATIVE_SHIFT",
                        severity="HIGH",
                        location=_loc(filename, node),
                        message=f"shift({-arg.operand.value}) looks {arg.operand.value} bars into the future.",
                        fix_hint="Use positive shift values for lagging features.",
                    )
                )
        elif isinstance(arg, ast.Constant) and isinstance(arg.value, int) and arg.value < 0:
            violations.append(
                Violation(
                    rule_id="STATIC_NEGATIVE_SHIFT",
                    severity="HIGH",
                    location=_loc(filename, node),
                    message=f"shift({arg.value}) looks {-arg.value} bars into the future.",
                    fix_hint="Use positive shift values for lagging features.",
                )
            )

    return violations


def check_fit_before_split(source: str, filename: str) -> list[Violation]:
    lines = source.splitlines()
    violations: list[Violation] = []

    split_line: int | None = None
    for i, line in enumerate(lines, start=1):
        stripped = line.strip()
        if any(marker in stripped for marker in _SPLIT_MARKERS):
            split_line = i
            break

    fit_attrs = {"fit", "fit_transform"}

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return violations

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr in fit_attrs):
            continue
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            continue
        if split_line is None or lineno < split_line:
            violations.append(
                Violation(
                    rule_id="STATIC_FIT_BEFORE_SPLIT",
                    severity="HIGH",
                    location=_loc(filename, node),
                    message=f".{func.attr}() called before any train/test split.",
                    fix_hint="Fit scalers/models only on training data.",
                )
            )

    return violations


def check_shuffle_time_series(source: str, filename: str) -> list[Violation]:
    violations: list[Violation] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return violations

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_tts = (
            isinstance(func, ast.Attribute) and func.attr == "train_test_split"
        ) or (isinstance(func, ast.Name) and func.id == "train_test_split")
        if not is_tts:
            continue

        shuffle_true = False
        for kw in node.keywords:
            if kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                shuffle_true = True
                break
        if not shuffle_true:
            continue

        looks_timeseries = False
        for arg in node.args:
            name = ""
            if isinstance(arg, ast.Name):
                name = arg.id.lower()
            elif isinstance(arg, ast.Attribute):
                name = arg.attr.lower()
            if any(ts in name for ts in _TIME_SERIES_NAMES):
                looks_timeseries = True
                break

        if looks_timeseries:
            violations.append(
                Violation(
                    rule_id="STATIC_SHUFFLE_TIME_SERIES",
                    severity="MEDIUM",
                    location=_loc(filename, node),
                    message="train_test_split with shuffle=True on apparent time-series data.",
                    fix_hint="Use shuffle=False for time-series splits.",
                )
            )

    return violations


def check_high_target_correlation(source: str, filename: str) -> list[Violation]:
    violations: list[Violation] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return violations

    _TARGET_NAMES = {"target", "y", "label", "ret", "return", "returns"}

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "corr"):
            continue

        parent_name = ""
        if isinstance(func.value, ast.Name):
            parent_name = func.value.id.lower()
        elif isinstance(func.value, ast.Attribute):
            parent_name = func.value.attr.lower()

        flagged = any(t in parent_name for t in _TARGET_NAMES)

        if not flagged:
            for ancestor in ast.walk(tree):
                if not isinstance(ancestor, ast.Compare):
                    continue
                for comparator in ancestor.comparators:
                    if isinstance(comparator, ast.Constant) and isinstance(comparator.value, (int, float)):
                        if abs(comparator.value) >= 0.95:
                            flagged = True
                            break

        if flagged:
            violations.append(
                Violation(
                    rule_id="STATIC_HIGH_TARGET_CORR",
                    severity="MEDIUM",
                    location=_loc(filename, node),
                    message=".corr() call may be checking for near-perfect target correlation.",
                    fix_hint="Review features with correlation >= 0.95 to target.",
                )
            )

    return violations


def scan_file(filepath: str) -> list[Violation]:
    source = Path(filepath).read_text(encoding="utf-8")
    violations: list[Violation] = []
    violations.extend(check_negative_shift(source, filepath))
    violations.extend(check_fit_before_split(source, filepath))
    violations.extend(check_shuffle_time_series(source, filepath))
    violations.extend(check_high_target_correlation(source, filepath))
    return violations
