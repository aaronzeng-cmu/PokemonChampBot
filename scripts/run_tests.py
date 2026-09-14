#!/usr/bin/env python3
"""Run the complete offline test suite in one consistent pytest invocation."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def main() -> int:
    tests = ROOT / "tests"
    basetemp = ROOT / "logs" / "pytest_tmp"
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tests),
            "-q",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(basetemp),
        ],
        cwd=str(ROOT),
    )


if __name__ == "__main__":
    raise SystemExit(main())
