from __future__ import annotations

import argparse
import sys
from pathlib import Path

from leakguard.report import Report, print_report
from leakguard.static.rules import scan_file


def _scan(path: str) -> int:
    root = Path(path)
    files = list(root.rglob("*.py")) if root.is_dir() else [root]

    all_violations = []
    for f in sorted(files):
        all_violations.extend(scan_file(str(f)))

    report = Report(violations=all_violations)
    print_report(report)
    return 1 if report.has_high else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="leakguard",
        description="Detect data leakage in quantitative backtests.",
    )
    subparsers = parser.add_subparsers(dest="command")

    scan_parser = subparsers.add_parser("scan", help="Scan .py files for leakage.")
    scan_parser.add_argument("path", help="File or directory to scan.")

    args = parser.parse_args()

    if args.command == "scan":
        sys.exit(_scan(args.path))
    else:
        parser.print_help()
        sys.exit(1)
