#!/usr/bin/env python3
"""Reproduce every figure and result table of the project in one go.

Runs the scripts in ``scripts/`` in order with the current Python
interpreter, writing figures to ``figures/`` and the tables behind them to
``results/``.  Scripts whose input data are not present (exit status 3)
are reported as skipped; any other failure makes this script exit with a
non-zero status.

Usage
-----
    python run_all.py            # all scripts
    python run_all.py 01 05      # only scripts whose names start with 01 or 05
"""

import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SCRIPTS = sorted((REPO_ROOT / "scripts").glob("[0-9][0-9]_*.py"))
EXIT_MISSING_DATA = 3


def main(selection):
    scripts = [s for s in SCRIPTS if not selection or s.name[:2] in selection]
    status = {}
    start = time.time()
    for script in scripts:
        print(f"\n=== {script.name} " + "=" * max(0, 60 - len(script.name)))
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(script)], cwd=REPO_ROOT)
        dt = time.time() - t0
        if proc.returncode == 0:
            status[script.name] = f"ok ({dt:.1f} s)"
        elif proc.returncode == EXIT_MISSING_DATA:
            status[script.name] = "skipped (input data missing)"
        else:
            status[script.name] = f"FAILED (exit {proc.returncode})"

    print("\n=== Summary " + "=" * 54)
    for name, result in status.items():
        print(f"  {name:40s} {result}")
    print(f"  total time {time.time() - start:.1f} s")
    return 1 if any(v.startswith("FAILED") for v in status.values()) else 0


if __name__ == "__main__":
    sys.exit(main(set(arg[:2] for arg in sys.argv[1:])))
