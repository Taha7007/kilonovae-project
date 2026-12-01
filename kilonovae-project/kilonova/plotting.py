"""Shared Matplotlib styling and figure helpers for the figure scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

__all__ = [
    "BAND_COLOURS_CLASSIC",
    "BAND_LINESTYLES",
    "BAND_PALETTE",
    "PUBLICATION_RC",
    "day_formatter",
    "save_figure",
    "use_publication_style",
]

#: Band colours of the original light-curve script (``kilonova_model.py``).
BAND_COLOURS_CLASSIC = {"U": "pink", "V": "green", "R": "red",
                        "I": "brown", "J": "maroon", "K": "black"}

#: Muted band palette of the "publication" figures.
BAND_PALETTE = {"U": "#7B9ED9", "V": "#4CAF7D", "R": "#E05C5C",
                "I": "#C07A3A", "J": "#9B5EA2", "K": "#2C2C2C"}

#: Optical bands solid, near-infrared bands dashed.
BAND_LINESTYLES = {"U": "-", "V": "-", "R": "-", "I": "--", "J": "--", "K": "--"}

#: rcParams of the report-ready figures: serif fonts, inward ticks on all
#: four sides, visible minor ticks.  DejaVu Serif ships with Matplotlib, so
#: figures render identically on any machine.
PUBLICATION_RC = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "figure.dpi": 150,
}


def use_publication_style() -> None:
    """Apply :data:`PUBLICATION_RC` to the global Matplotlib configuration."""
    plt.rcParams.update(PUBLICATION_RC)


def day_formatter() -> ticker.FuncFormatter:
    """Tick formatter printing 0.01, 0.1, 1, 10 instead of 10^-2 ... on log axes."""
    return ticker.FuncFormatter(lambda x, _: f"{x:g}")


def save_figure(fig, name: str, outdir, formats: Iterable[str] = ("png", "pdf"),
                dpi: int = 200) -> List[Path]:
    """Save a figure in several formats.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str
        File stem, e.g. ``"fig05_magnetar_B_kappa20"``.
    outdir : str or Path
        Output directory (created if necessary).
    formats : iterable of str, optional
        File extensions (default PNG and PDF).
    dpi : int, optional
        Resolution of raster formats.

    Returns
    -------
    list of Path
        Paths written.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        path = outdir / f"{name}.{ext}"
        # Dropping time stamps keeps the files byte-for-byte reproducible.
        metadata = {"pdf": {"CreationDate": None}, "png": {"Software": None}}.get(ext)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", metadata=metadata)
        paths.append(path)
    return paths
