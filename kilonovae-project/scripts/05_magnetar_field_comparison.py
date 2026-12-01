#!/usr/bin/env python3
"""Magnetar-boosted kilonovae: dipole field B = 1e15 G vs 1e16 G, for kappa = 20 and 1.

Reproduces ``original_scripts/magnetar_field_comparison.py`` for both
opacities used in the dissertation.  The fiducial ejecta (M = 1e-2 M_sun,
v = 0.1-0.3c, D_L = 100 Mpc) are heated by r-process decay plus an
indefinitely stable magnetar (P0 = 0.7 ms, M_ns = 2.3 M_sun, R = 10 km,
I = 0.4 M_ns R^2).

Because t_sd ∝ B^-2, the B = 1e16 G engine releases its rotational energy
within ~20 s, while the ejecta are still extremely optically thick, so most
of it is lost to adiabatic expansion; the B = 1e15 G engine (t_sd ≈ 30 min)
is still injecting substantial power as the ejecta approach transparency,
giving a brighter (by ~40x bolometrically for kappa = 1) and later peak.

In the U-K bands the kappa = 20 models peak later *and brighter* than the
kappa = 1 models (by 0.6-1.4 mag for B = 1e15 G), even though their
bolometric peak is lower (4.1e45 vs 5.2e46 erg s^-1).  The magnetar-heated
photosphere is so hot (T_eff ~ 10^4.5-10^5 K) that all six bands lie on the
Rayleigh-Jeans side of the spectrum, where F_nu ∝ R_ph^2 T_eff: the larger,
cooler photosphere of the more opaque ejecta therefore emits more in-band
flux despite its lower bolometric luminosity.

Outputs
-------
figures/fig05_magnetar_B_kappa20.png, figures/fig05_magnetar_B_kappa1.png (+ PDFs)
and results/fig05_magnetar_B_kappa*.csv.

Usage
-----
    python scripts/05_magnetar_field_comparison.py [--kappa 20 1] [--show]
"""

import _common


def add_arguments(parser):
    parser.add_argument("--kappa", type=float, nargs="+", default=[20.0, 1.0],
                        help="grey opacities in cm^2/g (default: 20 1)")


def main(argv=None):
    args = _common.parse_args(__doc__, argv, add_arguments)

    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.gridspec import GridSpec

    from kilonova import (BAND_ORDER, MPC, M_SUN, Magnetar, band_magnitudes,
                          run_kilonova_model)
    from kilonova.plotting import (BAND_LINESTYLES, BAND_PALETTE, day_formatter,
                                   save_figure, use_publication_style)

    D_L = 100 * MPC
    fields = (1e15, 1e16)
    use_publication_style()
    figs, tables = [], []

    for kappa in args.kappa:
        label = f"{kappa:g}"
        runs = {}
        for B in fields:
            mag = Magnetar(B=B)
            res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=kappa, magnetar=mag)
            runs[B] = (res, band_magnitudes(res.L_tot, res.R_ph, D_L))
            t_peak, L_peak = res.peak()
            print(f"kappa = {label}, B = {B:.0e} G: t_sd = {mag.spin_down_time:.3g} s, "
                  f"L_peak = {L_peak:.3e} erg/s at {t_peak:.3g} d")

        fig = plt.figure(figsize=(13, 5.5))
        gs = GridSpec(1, 2, figure=fig, wspace=0.08)
        axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
        for ax, B, title in zip(axes, fields, (r"$B = 10^{15}$ G", r"$B = 10^{16}$ G")):
            res, mags = runs[B]
            for band in BAND_ORDER:
                ax.semilogx(res.t_days, mags[band], label=band,
                            color=BAND_PALETTE[band], ls=BAND_LINESTYLES[band],
                            lw=2.0, zorder=3)
            ax.set_facecolor("#FAFAF8")
            ax.grid(True, which="major", linestyle="-", linewidth=0.6,
                    color="#CCCCCC", alpha=0.8, zorder=0)
            ax.grid(True, which="minor", linestyle=":", linewidth=0.4,
                    color="#DDDDDD", alpha=0.6, zorder=0)
            ax.set_xlim(1e-2, 20)
            ax.set_ylim(27, 12)       # the original's (27, 16) clipped the B = 1e15 G peaks
            ax.set_xlabel("Time since merger (days)", labelpad=6)
            ax.set_title(title, pad=8, fontweight="normal", fontsize=13,
                         fontstyle="italic")
            ax.xaxis.set_major_formatter(day_formatter())
        axes[0].set_ylabel("AB magnitude", labelpad=6)
        axes[1].set_yticklabels([])
        handles, labels = axes[0].get_legend_handles_labels()
        axes[1].legend(handles, labels, title="Band", title_fontsize=10.5,
                       frameon=True, framealpha=0.92, edgecolor="#AAAAAA",
                       loc="upper left", handlelength=2.2, ncol=2)
        fig.suptitle("Kilonova Light Curves with Magnetar Heating "
                     rf"($\kappa = {label}\ \mathrm{{cm^2\,g^{{-1}}}}$)",
                     fontsize=14.5, fontweight="bold", y=1.01)
        figs += save_figure(fig, f"fig05_magnetar_B_kappa{label}", args.outdir)

        res15, mags15 = runs[1e15]
        res16, mags16 = runs[1e16]
        table = pd.DataFrame({"t_days": res15.t_days,
                              "L_bol_B1e15_erg_s": res15.L_tot,
                              "L_bol_B1e16_erg_s": res16.L_tot,
                              **{f"m_AB_{b}_B1e15": mags15[b] for b in BAND_ORDER},
                              **{f"m_AB_{b}_B1e16": mags16[b] for b in BAND_ORDER}})
        tables.append(_common.save_table(table, f"fig05_magnetar_B_kappa{label}",
                                         args.results))

    _common.finish(figs, tables, args.show)


if __name__ == "__main__":
    main()
