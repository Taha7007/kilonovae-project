#!/usr/bin/env python3
"""Bolometric opacity study (r-process heating) compared with AT2017gfo.

Reproduces ``original_scripts/opacity_study_at2017gfo.py``.  The fiducial
ejecta (M = 1e-2 M_sun, v = 0.1-0.3c) are heated by r-process decay only and
evolved for kappa = 20, 1 and 5 cm^2 g^-1 (red, blue and purple
kilonovae); the "mixed" kilonova is the sum of the red and blue bolometric
luminosities.  With radioactive heating alone, a higher opacity gives a
later and *fainter* peak (Arnett's law with a declining heating rate).

The model curves are compared with the quasi-bolometric light curve of
AT2017gfo, obtained by integrating its DECam u, g, r, i, z, Y and Gemini H,
Ks photometry over frequency at each epoch (D_L = 40 Mpc; see
:func:`kilonova.observations.at2017gfo_quasi_bolometric`).  The photometry
is read from ``data/at2017gfo/`` and is not redistributed with the
repository; without it the model curves are plotted alone (with a
warning).  Note that AT2017gfo's ejecta mass (~0.04-0.05 M_sun) exceeds the
fiducial 0.01 M_sun used here.

Outputs
-------
figures/fig07_opacity_study_bolometric.png (+ PDF) and
results/fig07_opacity_study_bolometric.csv (+ results/at2017gfo_quasi_bolometric.csv
when the photometry is present).

Usage
-----
    python scripts/07_opacity_study_bolometric.py [--data-dir DIR] [--show]
"""

from pathlib import Path

import _common


def add_arguments(parser):
    parser.add_argument("--data-dir", type=Path, default=_common.DATA_DIR / "at2017gfo",
                        help="folder containing decam_photometry.csv and "
                             "gemini_photometry.csv")


def main(argv=None):
    args = _common.parse_args(__doc__, argv, add_arguments)

    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    import pandas as pd

    from kilonova import M_SUN, run_kilonova_model
    from kilonova.observations import at2017gfo_quasi_bolometric
    from kilonova.plotting import day_formatter, save_figure, use_publication_style

    kappas = {"Red": 20, "Blue": 1, "Purple": 5}
    runs = {}
    for name, kappa in kappas.items():
        print(f"Running {name:6s} kilonova (kappa = {kappa:2d}) ...")
        runs[name] = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=kappa)
    t_days = runs["Red"].t_days
    L = {name: r.L_tot for name, r in runs.items()}
    L["Mixed"] = L["Blue"] + L["Red"]

    decam = args.data_dir / "decam_photometry.csv"
    gemini = args.data_dir / "gemini_photometry.csv"
    tables = []
    have_obs = decam.is_file() and gemini.is_file()
    if have_obs:
        t_obs, L_obs, L_err = at2017gfo_quasi_bolometric(decam, gemini)
        print(f"AT2017gfo: {len(t_obs)} epochs, t = {t_obs.min():.2f}-{t_obs.max():.2f} d, "
              f"L = {L_obs.min():.2e}-{L_obs.max():.2e} erg/s")
        tables.append(_common.save_table(
            pd.DataFrame({"t_days": t_obs, "L_qbol_erg_s": L_obs, "L_err_erg_s": L_err}),
            "at2017gfo_quasi_bolometric", args.results))
    else:
        print(f"WARNING: AT2017gfo photometry not found in {args.data_dir}; "
              "plotting the models only (see data/README.md).")

    styles = {"Blue": ("blue", 2.0, 0.92), "Red": ("red", 2.0, 0.92),
              "Purple": ("purple", 2.0, 0.85), "Mixed": ("deeppink", 2.5, 1.0)}
    legend_colour = {name: style[0] for name, style in styles.items()}
    labels = {"Red": r"Red ($\kappa = 20\ \mathrm{cm^2\,g^{-1}}$)",
              "Blue": r"Blue ($\kappa = 1\ \mathrm{cm^2\,g^{-1}}$)",
              "Purple": r"Purple ($\kappa = 5\ \mathrm{cm^2\,g^{-1}}$)",
              "Mixed": r"Mixed (Red $+$ Blue)"}

    use_publication_style()
    plt.rcParams["legend.fontsize"] = 9.5
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.set_facecolor("#FAFAF8")
    for name in ("Blue", "Red", "Purple", "Mixed"):
        colour, lw, alpha = styles[name]
        ax.semilogx(t_days, L[name], color=colour, lw=lw, ls="-", alpha=alpha,
                    label=labels[name])
    handles = [mlines.Line2D([], [], color=legend_colour[n], lw=styles[n][1], ls="-",
                             label=labels[n]) for n in ("Red", "Blue", "Purple", "Mixed")]
    if have_obs:
        ax.errorbar(t_obs, L_obs, yerr=L_err, fmt="o", ms=5.5, capsize=3,
                    capthick=1.2, elinewidth=1.2, color="black",
                    markerfacecolor="white", markeredgewidth=1.4, zorder=5)
        handles.append(mlines.Line2D([], [], color="black", marker="o", ms=5.5, ls="none",
                                     markerfacecolor="white", markeredgewidth=1.4,
                                     label=r"AT2017gfo (quasi-bol., DECam $+$ Gemini)"))
    leg = ax.legend(handles=handles, title="Component", title_fontsize=10,
                    loc="upper right", frameon=True, framealpha=0.93,
                    edgecolor="#BBBBBB", fontsize=9.5)
    ax.add_artist(leg)

    ax.set_xlim(1e-2, 20)
    ax.set_xlabel("Time since merger (days)", labelpad=7)
    ax.set_ylabel(r"Luminosity (erg s$^{-1}$)", labelpad=7)
    ax.set_title("Kilonova Light Curves — Opacity Parameter Study", pad=10, fontsize=13)
    ax.xaxis.set_major_formatter(day_formatter())
    ax.grid(True, which="major", ls="-", lw=0.6, color="#CCCCCC", alpha=0.8, zorder=0)
    ax.grid(True, which="minor", ls="-", lw=0.4, color="pink", alpha=0.6, zorder=0)
    fig.tight_layout()
    figs = save_figure(fig, "fig07_opacity_study_bolometric", args.outdir)

    tables.insert(0, _common.save_table(
        pd.DataFrame({"t_days": t_days, **{f"L_bol_{n.lower()}_erg_s": L[n]
                                           for n in ("Red", "Blue", "Purple", "Mixed")}}),
        "fig07_opacity_study_bolometric", args.results))
    _common.finish(figs, tables, args.show)


if __name__ == "__main__":
    main()
