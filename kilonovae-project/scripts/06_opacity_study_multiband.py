#!/usr/bin/env python3
"""Grey-opacity parameter study in six bands: red, blue, purple and mixed kilonovae.

Reproduces ``original_scripts/opacity_study_multiband.py``.  The fiducial
ejecta (M = 1e-2 M_sun, v = 0.1-0.3c, D_L = 100 Mpc), heated by r-process
decay plus a magnetar with B = 1e15 G and P0 = 0.7 ms, are evolved for three
grey opacities spanning the range of Tanaka et al. (2019; Metzger 2019
Eq. 20):

* blue,   kappa = 1  cm^2 g^-1 (lanthanide-free, Y_e ≳ 0.4),
* purple, kappa = 5  cm^2 g^-1 (Y_e ≈ 0.25-0.35),
* red,    kappa = 20 cm^2 g^-1 (lanthanide-rich, Y_e ≲ 0.2),

and a "mixed" two-component kilonova whose specific flux in each band is
the sum of the red and blue fluxes.  Each component is shown in its own
panel, with optical bands solid and near-infrared bands dashed.  (The
original single-panel figure, with all 24 curves on one axis, is produced
by ``original_scripts/opacity_study_multiband.py``.)

In the bands, the more opaque ejecta peak later and brighter: the
magnetar-heated photosphere is hot enough (T_eff ~ 10^4.5-10^5 K) that U-K
lie on the Rayleigh-Jeans side of the spectrum, where F_nu ∝ R_ph^2 T_eff,
and opaque ejecta have a larger photosphere at late times (see
``05_magnetar_field_comparison.py``).

Outputs
-------
figures/fig06_opacity_study_multiband.png (+ PDF) and
results/fig06_opacity_study_multiband.csv.

Usage
-----
    python scripts/06_opacity_study_multiband.py [--show]
"""

import _common


def main(argv=None):
    args = _common.parse_args(__doc__, argv)

    import matplotlib.pyplot as plt
    import pandas as pd

    from kilonova import (BAND_ORDER, MPC, M_SUN, Magnetar, band_magnitudes,
                          run_kilonova_model, summed_band_magnitudes)
    from kilonova.plotting import (BAND_LINESTYLES, BAND_PALETTE, day_formatter,
                                   save_figure, use_publication_style)

    D_L = 100 * MPC
    magnetar = Magnetar(B=1e15)
    kappas = {"Red": 20, "Blue": 1, "Purple": 5}

    runs = {}
    for name, kappa in kappas.items():
        print(f"Running {name:6s} kilonova (kappa = {kappa:2d}) ...")
        runs[name] = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=kappa,
                                        magnetar=magnetar)
    mags = {name: band_magnitudes(r.L_tot, r.R_ph, D_L) for name, r in runs.items()}
    mags["Mixed"] = summed_band_magnitudes(
        [(runs["Red"].L_tot, runs["Red"].R_ph), (runs["Blue"].L_tot, runs["Blue"].R_ph)],
        D_L)
    t_days = runs["Red"].t_days

    titles = {"Red": r"Red ($\kappa = 20\ \mathrm{cm^2\,g^{-1}}$)",
              "Blue": r"Blue ($\kappa = 1\ \mathrm{cm^2\,g^{-1}}$)",
              "Purple": r"Purple ($\kappa = 5\ \mathrm{cm^2\,g^{-1}}$)",
              "Mixed": r"Mixed (red $+$ blue fluxes)"}

    use_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, ("Blue", "Purple", "Red", "Mixed")):
        for band in BAND_ORDER:
            ax.semilogx(t_days, mags[name][band], color=BAND_PALETTE[band],
                        ls=BAND_LINESTYLES[band], lw=2.0, label=band)
        ax.set_facecolor("#FAFAF8")
        ax.grid(True, which="major", ls="-", lw=0.6, color="#CCCCCC", alpha=0.8, zorder=0)
        ax.grid(True, which="minor", ls=":", lw=0.4, color="#DDDDDD", alpha=0.6, zorder=0)
        ax.set_title(titles[name], fontsize=12.5)
        ax.set_xlim(1e-2, 20)
        ax.set_ylim(28, 12)
        ax.xaxis.set_major_formatter(day_formatter())
    for ax in axes[1]:
        ax.set_xlabel("Time since merger (days)")
    for ax in axes[:, 0]:
        ax.set_ylabel("AB magnitude")
    axes[0, 0].legend(title="Band", ncol=2, loc="lower right", frameon=True,
                      framealpha=0.92, edgecolor="#AAAAAA", fontsize=10)
    fig.suptitle(r"Opacity parameter study with magnetar heating ($B = 10^{15}$ G, "
                 r"$P_0 = 0.7$ ms, $D_L = 100$ Mpc)", fontsize=14, y=1.0)
    fig.tight_layout()
    figs = save_figure(fig, "fig06_opacity_study_multiband", args.outdir)

    table = pd.DataFrame({"t_days": t_days,
                          **{f"m_AB_{b}_{n.lower()}": mags[n][b]
                             for n in ("Red", "Blue", "Purple", "Mixed")
                             for b in BAND_ORDER}})
    tables = [_common.save_table(table, "fig06_opacity_study_multiband", args.results)]
    _common.finish(figs, tables, args.show)


if __name__ == "__main__":
    main()
