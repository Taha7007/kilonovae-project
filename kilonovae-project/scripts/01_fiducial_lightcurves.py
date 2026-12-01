#!/usr/bin/env python3
"""Fiducial kilonova light curves: six-band AB magnitudes and bolometric luminosity.

Runs the multi-shell Metzger (2019) toy model with r-process heating only
for the fiducial ejecta of Metzger's Fig. 9 -- M = 1e-2 M_sun, velocities
0.1c-0.3c, beta = 3, observed at 100 Mpc -- for a lanthanide-free "blue"
(kappa = 1 cm^2 g^-1) and a lanthanide-rich "red" (kappa = 20 cm^2 g^-1)
grey opacity, and plots

* the U, V, R, I, J, K AB-magnitude light curves, one figure per opacity
  (the figure produced by ``original_scripts/kilonova_model.py``), and
* the two bolometric light curves on one axis.

The higher opacity lengthens the photon diffusion time, so the red
kilonova's bolometric light curve peaks later (0.81 d vs 0.21 d, roughly
as t_peak ∝ kappa^(1/2)) and fainter (5.0e40 vs 3.9e41 erg s^-1), and its
photosphere is cooler, i.e. redder, than the blue one's.

Outputs
-------
figures/fig01_lightcurves_kappa1.png, figures/fig01_lightcurves_kappa20.png,
figures/fig01_bolometric.png (+ PDFs) and results/fig01_lightcurves_kappa*.csv.

Usage
-----
    python scripts/01_fiducial_lightcurves.py [--kappa 1 20] [--show]
"""

import _common


def add_arguments(parser):
    parser.add_argument("--kappa", type=float, nargs="+", default=[1.0, 20.0],
                        help="grey opacities in cm^2/g (default: 1 20)")


def main(argv=None):
    args = _common.parse_args(__doc__, argv, add_arguments)

    import matplotlib.pyplot as plt
    import pandas as pd

    from kilonova import (BAND_ORDER, MPC, M_SUN, band_magnitudes,
                          run_kilonova_model)
    from kilonova.plotting import BAND_COLOURS_CLASSIC, save_figure

    D_L = 100 * MPC
    figs, tables, runs = [], [], {}

    for kappa in args.kappa:
        res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=kappa)
        mags = band_magnitudes(res.L_tot, res.R_ph, D_L)
        runs[kappa] = res
        t_peak, L_peak = res.peak()
        print(f"kappa = {kappa:g} cm^2/g: bolometric peak {L_peak:.3e} erg/s "
              f"at {t_peak:.2f} d")

        label = f"{kappa:g}"
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(8, 5))
        for band in BAND_ORDER:
            ax.semilogx(res.t_days, mags[band], label=band,
                        color=BAND_COLOURS_CLASSIC[band], lw=2)
        ax.set_xlim(1e-2, 100)
        ax.set_ylim(26, 19)                               # inverted magnitude axis
        ax.set_xlabel("Time since merger (days)", fontsize=15)
        ax.set_ylabel("AB Magnitude", fontsize=15)
        ax.set_title("Kilonova Light Curves Across Photometric Bands for "
                     f"opacity {label} $cm^2 g^{{-1}}$", fontsize=15)
        ax.grid(True, which="major", linestyle="-", alpha=0.3)
        ax.grid(True, which="minor", linestyle="--", alpha=0.5)
        ax.tick_params(axis="both", which="major", labelsize=18, length=6,
                       width=1.5, direction="in")
        ax.tick_params(axis="both", which="minor", labelsize=18, direction="in")
        ax.minorticks_on()
        ax.legend(frameon=True, fontsize=10, loc="best")
        fig.tight_layout()
        figs += save_figure(fig, f"fig01_lightcurves_kappa{label}", args.outdir)

        table = pd.DataFrame({"t_days": res.t_days, "L_bol_erg_s": res.L_tot,
                              "R_ph_cm": res.R_ph, "T_eff_K": res.T_eff,
                              **{f"m_AB_{b}": mags[b] for b in BAND_ORDER}})
        tables.append(_common.save_table(table, f"fig01_lightcurves_kappa{label}",
                                         args.results))

    # Bolometric light curves of all opacities on one axis.
    fig, ax = plt.subplots(figsize=(8, 5))
    for kappa, res in runs.items():
        ax.semilogx(res.t_days[1:], res.L_tot[1:], lw=2,
                    label=rf"$\kappa = {kappa:g}\ \mathrm{{cm^2\,g^{{-1}}}}$")
    ax.set_yscale("log")
    ax.set_xlim(10**(-1.5), 20)
    ax.set_ylim(1e39, 1e43)
    ax.set_xlabel("Time since merger (days)", fontsize=13)
    ax.set_ylabel(r"Bolometric luminosity (erg s$^{-1}$)", fontsize=13)
    ax.set_title("Bolometric light curves (r-process heating)", fontsize=13)
    ax.legend(frameon=True)
    fig.tight_layout()
    figs += save_figure(fig, "fig01_bolometric", args.outdir)

    _common.finish(figs, tables, args.show)


if __name__ == "__main__":
    main()
