"""Shared set-up for the figure scripts.

Importing this module makes the ``kilonova`` package importable without
installation (by adding the repository root to ``sys.path``) and provides a
common command-line interface:

``--show``    display the figures interactively (default: save only, using the
              non-interactive Agg backend so the scripts run headless);
``--outdir``  directory for figures (default ``figures/``);
``--results`` directory for the tables behind the figures (default ``results/``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data"
DEFAULT_FIG_DIR = REPO_ROOT / "figures"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"

#: Exit status used when a script cannot run because input data are missing
#: (``run_all.py`` reports such scripts as "skipped").
EXIT_MISSING_DATA = 3


def parse_args(description: str, argv=None, add_arguments=None) -> argparse.Namespace:
    """Parse the common command-line options and select the Matplotlib backend.

    Parameters
    ----------
    description : str
        Help text (normally the script's module docstring).
    argv : list of str, optional
        Arguments to parse (default ``sys.argv[1:]``).
    add_arguments : callable, optional
        ``add_arguments(parser)`` adds script-specific options.

    Returns
    -------
    argparse.Namespace
        Parsed options, with ``outdir`` and ``results`` as :class:`Path`.
    """
    parser = argparse.ArgumentParser(
        description=description.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", action="store_true",
                        help="display figures interactively instead of only saving them")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_FIG_DIR,
                        help="directory for figures (default: figures/)")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR,
                        help="directory for result tables (default: results/)")
    if add_arguments is not None:
        add_arguments(parser)
    args = parser.parse_args(argv)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    return args


def save_table(df, name: str, results_dir) -> Path:
    """Write a pandas DataFrame to ``<results_dir>/<name>.csv`` (7 significant figures)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}.csv"
    df.to_csv(path, index=False, float_format="%.7g")
    return path


def finish(fig_paths, table_paths, show: bool) -> None:
    """Report written files and, with ``--show``, display the figures."""
    for p in list(fig_paths) + list(table_paths):
        try:
            print(f"  wrote {Path(p).relative_to(REPO_ROOT)}")
        except ValueError:
            print(f"  wrote {p}")
    if show:
        import matplotlib.pyplot as plt
        plt.show()
