#!/usr/bin/env python3
"""Model validation: this work vs. the digitised light curves of Metzger (2019) Fig. 9.

Fig. 9 of Metzger (2019) shows toy-model light curves for M = 1e-2 M_sun,
v0 = 0.1c, beta = 3 at 100 Mpc for a lanthanide-rich "red" kilonova
(kappa = 20 cm^2 g^-1, left panel) and a lanthanide-free "blue" kilonova
(kappa = 1 cm^2 g^-1, right panel).  This script runs the model for the same
parameters (r-process heating only) and overlays Metzger's digitised curves
(dashed) on the U, V, R, I, J, K light curves of this work (solid), one
panel per opacity.

The digitised curves are read from ``data/metzger2019_fig9/`` (files
``Blue_<band>band.csv`` and ``Red_<band>band.csv``; see ``data/README.md``).
They are not redistributed with the repository: if they are absent the
script still runs and plots this work only, with a warning.

Outputs
-------
figures/fig02_metzger_fig9_comparison.png (+ PDF).

Usage
-----
    python scripts/02_metzger_fig9_comparison.py [--data-dir DIR] [--show]
"""

from pathlib import Path

import _common


def add_arguments(parser):
    parser.add_argument("--data-dir", type=Path,
                        default=_common.DATA_DIR / "metzger2019_fig9",
                        help="folder with the digitised Metzger (2019) Fig. 9 CSVs")


def main(argv=None):
    args = _common.parse_args(__doc__, argv, add_arguments)

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from kilonova import (BAND_ORDER, MPC, M_SUN, band_magnitudes,
                          run_kilonova_model)
    from kilonova.observations import load_metzger_fig9
    from kilonova.plotting import BAND_COLOURS_CLASSIC, save_figure

    D_L = 100 * MPC
    metzger = load_metzger_fig9(args.data_dir)
    n_curves = sum(len(v) for v in metzger.values())
    if n_curves == 0:
        print(f"WARNING: no digitised Metzger (2019) curves found in {args.data_dir};"
              " plotting this work only (see data/README.md).")
    else:
        print(f"Loaded {n_curves} digitised Metzger (2019) curves.")

    panels = []
    for kappa, key in ((1, "blue"), (20, "red")):
        res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=kappa)
        panels.append((kappa, res, band_magnitudes(res.L_tot, res.R_ph, D_L), metzger[key]))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, (kappa, res, mags, metz) in zip(axes, panels):
        for band in BAND_ORDER:
            col = BAND_COLOURS_CLASSIC[band]
            ax.semilogx(res.t_days, mags[band], color=col, lw=2.0, ls="-", zorder=3)
            if band in metz:
                df = metz[band]
                ax.semilogx(df["x"], df["y"], color=col, lw=1.5, ls="--",
                            alpha=0.75, zorder=2)
        ax.set_xlim(0.05, 30)
        ax.set_ylim(26, 19)
        ax.set_xlabel("Time since merger (days)", fontsize=13)
        ax.set_title(rf"$\kappa = {kappa}\ \mathrm{{cm^2\,g^{{-1}}}}$", fontsize=13)
        ax.grid(True, which="major", ls="-", alpha=0.3)
        ax.grid(True, which="minor", ls="--", alpha=0.4)
        ax.tick_params(axis="both", which="major", labelsize=11, length=5,
                       width=1.2, direction="in")
        ax.tick_params(axis="both", which="minor", length=3, width=0.8,
                       direction="in")
        ax.minorticks_on()
    axes[0].set_ylabel("AB Magnitude", fontsize=13)

    band_handles = [Line2D([], [], color=BAND_COLOURS_CLASSIC[b], lw=2, label=b)
                    for b in BAND_ORDER]
    model_handles = [Line2D([], [], color="dimgrey", lw=2.0, ls="-", label="This work")]
    if n_curves:
        model_handles.append(Line2D([], [], color="dimgrey", lw=1.5, ls="--",
                                    alpha=0.75, label="Metzger (2019)"))
    axes[0].legend(handles=band_handles, loc="lower left", fontsize=10,
                   title="Band", title_fontsize=10, frameon=True, framealpha=0.85)
    axes[1].legend(handles=model_handles, loc="lower right", fontsize=10,
                   title="Model", title_fontsize=10, frameon=True, framealpha=0.85)
    fig.suptitle("Kilonova Light Curves: This Work vs. Metzger (2019)\n"
                 r"($M_\mathrm{ej} = 10^{-2}\ M_\odot,\ v_0 = 0.1c,\ "
                 r"D_L = 100\ \mathrm{Mpc}$)", fontsize=13, y=1.01)
    fig.tight_layout()
    figs = save_figure(fig, "fig02_metzger_fig9_comparison", args.outdir)

    _common.finish(figs, [], args.show)


if __name__ == "__main__":
    main()
