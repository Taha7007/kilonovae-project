#!/usr/bin/env python3
"""Multi-shell model vs. its single-zone limit (r-process heating, kappa = 1 and 20).

Compares the 100-layer toy model with a single-zone version in which all of
the ejecta (M = 1e-2 M_sun) move at v0 = 0.1c with X_r = 1, evolved with
the same energy equation, heating rate and implicit time step
(:func:`kilonova.run_single_zone_model`).  The comparison isolates the effect
of the layered velocity structure: the fast outer layers have short
diffusion times and dominate the early emission, so the multi-shell model
is up to ~10 times brighter, and bluer, during the first day.  After a few
days, when the emission comes from the slow inner ejecta, the two
bolometric light curves agree to within a factor of ~1.5.

This reproduces ``original_scripts/kilonova_model_comparison.py``, where the
single-zone curves were labelled "Metzger (2019) toy model"; they are a
one-zone simplification of the same scheme, not Metzger's published light
curves (for those, see ``02_metzger_fig9_comparison.py``).

Outputs
-------
figures/fig03_single_zone_comparison.png (+ PDF).

Usage
-----
    python scripts/03_single_zone_comparison.py [--show]
"""

import _common


def main(argv=None):
    args = _common.parse_args(__doc__, argv)

    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    from kilonova import (BAND_ORDER, MPC, M_SUN, band_magnitudes,
                          run_kilonova_model, run_single_zone_model)
    from kilonova.plotting import save_figure

    D_L = 100 * MPC
    colours = {"U": "C0", "V": "green", "R": "red", "I": "saddlebrown",
               "J": "maroon", "K": "black"}

    panels = []
    for kappa in (1, 20):
        multi = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=kappa)
        single = run_single_zone_model(M_ej=1e-2 * M_SUN, kappa=kappa)
        panels.append((kappa, multi.t_days,
                       band_magnitudes(multi.L_tot, multi.R_ph, D_L),
                       band_magnitudes(single.L_tot, single.R_ph, D_L,
                                       T_eff=single.T_eff)))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, (kappa, t_days, mags_multi, mags_single) in zip(axes, panels):
        for band in BAND_ORDER:
            ax.semilogx(t_days, mags_multi[band], color=colours[band], lw=2.0,
                        ls="-", zorder=3)
            ax.semilogx(t_days, mags_single[band], color=colours[band], lw=1.5,
                        ls="--", alpha=0.75, zorder=2)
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

    band_handles = [mlines.Line2D([], [], color=colours[b], lw=2, label=b)
                    for b in BAND_ORDER]
    model_handles = [
        mlines.Line2D([], [], color="dimgrey", lw=2.0, ls="-",
                      label="Multi-shell (100 layers)"),
        mlines.Line2D([], [], color="dimgrey", lw=1.5, ls="--", alpha=0.75,
                      label="Single-zone limit"),
    ]
    axes[0].legend(handles=band_handles, loc="lower left", fontsize=10,
                   title="Band", title_fontsize=10, frameon=True, framealpha=0.85)
    axes[1].legend(handles=model_handles, loc="lower right", fontsize=10,
                   title="Model", title_fontsize=10, frameon=True, framealpha=0.85)
    fig.suptitle("Kilonova Light Curves: Multi-shell vs. Single-zone Toy Model\n"
                 r"($M_\mathrm{ej} = 10^{-2}\ M_\odot,\ v_0 = 0.1c,\ "
                 r"D_L = 100\ \mathrm{Mpc}$)", fontsize=13, y=1.01)
    fig.tight_layout()
    figs = save_figure(fig, "fig03_single_zone_comparison", args.outdir)

    _common.finish(figs, [], args.show)


if __name__ == "__main__":
    main()
