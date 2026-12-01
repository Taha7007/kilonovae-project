"""Shared fixtures for the test suite.

``load_original`` executes one of the dissertation scripts in
``original_scripts/`` up to (but not including) a marker line -- i.e. its
constants, parameters and model functions, without the plotting section --
and returns the resulting namespace.  The regression tests then call the
original, loop-based functions directly and compare them with the
vectorised :mod:`kilonova` package.
"""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIGINALS = REPO_ROOT / "original_scripts"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_original(filename: str, stop_marker: str) -> dict:
    path = ORIGINALS / filename
    source = path.read_text(encoding="utf-8")
    cut = source.index(stop_marker)
    namespace = {"__file__": str(path), "__name__": f"original_{path.stem}"}
    exec(compile(source[:cut], str(path), "exec"), namespace)
    return namespace


@pytest.fixture(scope="session")
def load_original():
    """Return a cached loader ``load_original(filename, stop_marker) -> namespace``."""
    cache = {}

    def loader(filename, stop_marker):
        key = (filename, stop_marker)
        if key not in cache:
            cache[key] = _load_original(filename, stop_marker)
        return cache[key]

    return loader
