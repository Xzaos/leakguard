from __future__ import annotations

import json

import pytest

from leakguard.report import Violation, Report, print_report, to_json


def _make_violation(severity: str = "HIGH") -> Violation:
    return Violation(
        rule_id="TEST_RULE",
        severity=severity,
        location="test.py:1",
        message="Test message.",
        fix_hint="Test fix hint.",
    )


def test_print_report_runs_without_error(capsys: pytest.CaptureFixture[str]):
    report = Report(violations=[_make_violation("HIGH"), _make_violation("LOW")])
    print_report(report)
    out = capsys.readouterr().out
    assert "TEST_RULE" in out
    assert "HIGH" in out


def test_print_report_empty_report(capsys: pytest.CaptureFixture[str]):
    report = Report(violations=[])
    print_report(report)
    out = capsys.readouterr().out
    assert "no violations" in out.lower()


def test_to_json_returns_valid_json():
    report = Report(violations=[_make_violation("MEDIUM")])
    result = to_json(report)
    parsed = json.loads(result)
    assert "violations" in parsed
    assert isinstance(parsed["violations"], list)
    assert len(parsed["violations"]) == 1
    assert parsed["violations"][0]["rule_id"] == "TEST_RULE"


def test_to_json_includes_has_high_field():
    report = Report(violations=[_make_violation("HIGH")])
    parsed = json.loads(to_json(report))
    assert parsed["has_high"] is True


def test_has_high_true_when_high_violation_present():
    report = Report(violations=[_make_violation("HIGH")])
    assert report.has_high is True


def test_has_high_false_when_no_high_violations():
    report = Report(violations=[_make_violation("MEDIUM"), _make_violation("LOW")])
    assert report.has_high is False


def test_has_high_false_when_empty():
    report = Report(violations=[])
    assert report.has_high is False


def test_violation_fields_preserved_in_json():
    v = Violation(
        rule_id="R1",
        severity="LOW",
        location="foo.py:99",
        message="msg",
        fix_hint="hint",
    )
    report = Report(violations=[v])
    parsed = json.loads(to_json(report))
    entry = parsed["violations"][0]
    assert entry["rule_id"] == "R1"
    assert entry["severity"] == "LOW"
    assert entry["location"] == "foo.py:99"
    assert entry["message"] == "msg"
    assert entry["fix_hint"] == "hint"
