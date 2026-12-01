#!/usr/bin/env python3
"""r-process-only vs magnetar-boosted kilonova (kappa = 20, B = 1e15 G), to 100 days.

Reproduces ``original_scripts/kilonova_model_fixed.py``.  A lanthanide-rich
ejecta (M = 1e-2 M_sun, kappa = 20 cm^2 g^-1, v = 0.1-0.3c) is evolved twice:
with r-process heating only, and with an additional indefinitely stable
millisecond magnetar (B = 1e15 G, P0 = 0.7 ms, M_ns = 2.3 M_sun, R = 10 km)
whose moment of inertia follows Lattimer & Schutz (2005),
I = 1.3e45 (M_ns / 1.4 M_sun)^(3/2) g cm^2.  In this run the free-neutron
mass scale is M_n = 1e-2 M_sun (equal to the ejecta mass), as in the
original script.

The spin-down energy (E_rot ~ 1e53 erg) exceeds the total r-process energy
release by orders of magnitude, so the magnetar raises the luminosity by
several orders of magnitude and shifts the emission to the blue.

Outputs
-------
figures/fig04_rprocess_vs_magnetar_bands.png, figures/fig04_rprocess_vs_magnetar_bolometric.png
(+ PDFs) and results/fig04_rprocess_vs_magnetar.csv.

Usage
-----
    python scripts/04_rprocess_vs_magnetar.py [--show]
"""

import _common


def main(argv=None):
    args = _common.parse_args(__doc__, argv)

    import matplotlib.pyplot as plt
    import pandas as pd

    from kilonova import (BAND_ORDER, DAY, MPC, M_SUN, Magnetar, band_magnitudes,
                          lattimer_schutz_moment_of_inertia, run_kilonova_model)
    from kilonova.plotting import save_figure

    D_L = 100 * MPC
    magnetar = Magnetar(B=1e15, P0=0.7e-3, M_ns=2.3 * M_SUN, R_ns=1e6,
                        I=lattimer_schutz_moment_of_inertia(2.3 * M_SUN))
    print(f"Spin-down timescale t_sd = {magnetar.spin_down_time:.2e} s  = "
          f"{magnetar.spin_down_time / DAY:.2f} days")
    print(f"Peak spin-down luminosity = {magnetar.initial_spin_down_luminosity:.2e} erg/s")

    common = dict(M_ej=1e-2 * M_SUN, kappa=20.0, t_max=100 * DAY, M_n=1e-2 * M_SUN)
    rp = run_kilonova_model(**common)
    mag = run_kilonova_model(magnetar=magnetar, **common)
    mags_rp = band_magnitudes(rp.L_tot, rp.R_ph, D_L)
    mags_mag = band_magnitudes(mag.L_tot, mag.R_ph, D_L)

    colours = {"R": "red", "K": "black", "U": "pink", "I": "brown",
               "V": "green", "J": "maroon"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, mags, title in ((axes[0], mags_rp, "r-process only"),
                            (axes[1], mags_mag, "Magnetar-boosted")):
        for band in BAND_ORDER:
            ax.semilogx(rp.t_days, mags[band], color=colours[band], label=band)
        ax.set_xlim(10**-1.5, 20)
        ax.set_ylim(10, 26)
        ax.invert_yaxis()
        ax.set_xlabel("Time (days)")
        ax.set_title(f"Kilonova AB magnitudes — {title}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("AB Magnitude")
    fig.tight_layout()
    figs = save_figure(fig, "fig04_rprocess_vs_magnetar_bands", args.outdir)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.loglog(rp.t_days, rp.L_tot, "b-", label="r-process only")
    ax2.loglog(mag.t_days, mag.L_tot, "r--", label="Magnetar-boosted")
    ax2.set_xlim(0.01, 100)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Luminosity (erg/s)")
    ax2.set_title("Bolometric light curves")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)
    fig2.tight_layout()
    figs += save_figure(fig2, "fig04_rprocess_vs_magnetar_bolometric", args.outdir)

    table = pd.DataFrame({"t_days": rp.t_days,
                          "L_bol_rprocess_erg_s": rp.L_tot,
                          "L_bol_magnetar_erg_s": mag.L_tot,
                          **{f"m_AB_{b}_rprocess": mags_rp[b] for b in BAND_ORDER},
                          **{f"m_AB_{b}_magnetar": mags_mag[b] for b in BAND_ORDER}})
    tables = [_common.save_table(table, "fig04_rprocess_vs_magnetar", args.results)]
    _common.finish(figs, tables, args.show)


if __name__ == "__main__":
    main()
