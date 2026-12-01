#!/usr/bin/env python3
"""Galactic r-process mass budget from BNS mergers over 13.6 Gyr.

For every galaxy whose star-formation epochs are tabulated in
``data/galaxies/<name>.csv`` (columns ``t_start_gyr, t_end_gyr,
luminosity_lsun``; see ``data/README.md``), integrates the BNS merger
history implied by the local volumetric merger rate (190 Gpc^-3 yr^-1),
a K-band Schechter luminosity function (Kochanek et al. 2001), a
t^-1 delay-time distribution and, by default, the Madau & Dickinson (2014)
cosmic star-formation history, and multiplies by the r-process yield per
merger (0.038 M_sun) -- see :mod:`kilonova.galactic`.

Dissertation results (Monte Carlo 1-sigma): Milky Way 1158 ± 677 M_sun,
M31 11228 ± 6550 M_sun, LMC 179 ± 99 M_sun, Sculptor 5.3 ± 2.8 M_sun,
Fornax 35 ± 18.5 M_sun.  The epoch tables (dissertation Tables 2-6) and the
Monte Carlo error loop were not recovered with the code; until the tables
are added this script exits with status 3 ("skipped: data missing").

The first run computes the redshift of each 1 Myr step with
``astropy.cosmology.z_at_value`` (~40 s); the table is then reused for all
galaxies.

Outputs
-------
figures/fig08_galactic_r_process.png (+ PDF) and results/fig08_galactic_r_process.csv.

Usage
-----
    python scripts/08_galactic_r_process.py [--no-sfr-correction] [--show]
"""

import sys
from pathlib import Path

import _common


def add_arguments(parser):
    parser.add_argument("--galaxy-dir", type=Path, default=_common.DATA_DIR / "galaxies",
                        help="folder of <galaxy>.csv epoch tables")
    parser.add_argument("--no-sfr-correction", action="store_true",
                        help="hold the volumetric merger rate at its local value")
    parser.add_argument("--rate", type=float, default=190.0,
                        help="local BNS merger rate in Gpc^-3 yr^-1 (default 190)")
    parser.add_argument("--r-yield", type=float, default=0.038,
                        help="r-process mass per merger in M_sun (default 0.038)")


def main(argv=None):
    args = _common.parse_args(__doc__, argv, add_arguments)

    files = sorted(p for p in args.galaxy_dir.glob("*.csv")
                   if not p.name.upper().startswith("TEMPLATE"))
    if not files:
        print(f"SKIPPED: no galaxy epoch tables found in {args.galaxy_dir}.\n"
              "Add one CSV per galaxy (columns t_start_gyr, t_end_gyr, luminosity_lsun)\n"
              "using data/galaxies/TEMPLATE.csv and Tables 2-6 of the dissertation.")
        return _common.EXIT_MISSING_DATA

    import matplotlib.pyplot as plt
    import pandas as pd

    from kilonova.galactic import load_galaxy_epochs, simulate_galactic_r_process
    from kilonova.plotting import save_figure, use_publication_style

    sfr = not args.no_sfr_correction
    rows, curves = [], {}
    for path in files:
        name = path.stem.replace("_", " ")
        epochs = load_galaxy_epochs(path)
        res = simulate_galactic_r_process(epochs, volumetric_rate=args.rate,
                                          r_yield=args.r_yield,
                                          apply_sfr_correction=sfr)
        curves[name] = res
        rows.append({"galaxy": name, "n_epochs": len(epochs),
                     "total_mergers": res.total_mergers,
                     "total_r_mass_msun": res.total_r_mass,
                     "sfr_correction": sfr})
        print(f"{name:20s} mergers = {res.total_mergers:10.4g}   "
              f"r-process mass = {res.total_r_mass:10.4g} M_sun")

    use_publication_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for name, res in curves.items():
        ax.plot(res.t_gyr, res.cumulative_r_mass, lw=2, label=name)
    ax.set_yscale("log")
    ax.set_xlim(0, 13.6)
    ax.set_xlabel("Cosmic time (Gyr)")
    ax.set_ylabel(r"Cumulative r-process mass ($M_\odot$)")
    ax.set_title("r-process mass from BNS mergers"
                 + (" (Madau & Dickinson SFR scaling)" if sfr else " (constant local rate)"))
    ax.legend(frameon=True)
    fig.tight_layout()
    figs = save_figure(fig, "fig08_galactic_r_process", args.outdir)

    tables = [_common.save_table(pd.DataFrame(rows), "fig08_galactic_r_process",
                                 args.results)]
    _common.finish(figs, tables, args.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
