from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class Violation:
    rule_id: str
    severity: str
    location: str
    message: str
    fix_hint: str


@dataclass
class Report:
    violations: list[Violation] = field(default_factory=list)

    @property
    def has_high(self) -> bool:
        return any(v.severity == "HIGH" for v in self.violations)


def print_report(report: Report) -> None:
    if not report.violations:
        print("leakguard: no violations found.")
        return

    print(f"leakguard: {len(report.violations)} violation(s) found.\n")
    for v in report.violations:
        print(f"[{v.severity}] {v.rule_id} @ {v.location}")
        print(f"  {v.message}")
        print(f"  Fix: {v.fix_hint}")
        print()


def to_json(report: Report) -> str:
    return json.dumps(
        {
            "violations": [
                {
                    "rule_id": v.rule_id,
                    "severity": v.severity,
                    "location": v.location,
                    "message": v.message,
                    "fix_hint": v.fix_hint,
                }
                for v in report.violations
            ],
            "has_high": report.has_high,
        },
        indent=2,
    )
