# Provenance of the code

This repository was assembled after the dissertation was submitted, from
the scripts used during the project. This file records where each piece of
code came from and what was changed, so the published figures can be traced
back to the code that produced them.

## Original scripts (`original_scripts/`)

These files are kept as they were used, apart from the edits listed in each
file's header:

* docstrings added;
* hard-coded input and output paths (the working directory or a temporary
  `/mnt/user-data/...` folder) pointed at `data/` and `figures/original/`;
* `np.trapz` renamed `np.trapezoid` (same function, NumPy ≥ 2.0 name).

The numerical code is unchanged. `tests/test_regression.py` executes these
files and checks that the maintained package reproduces their output.

| File | Origin | Produces | Maintained equivalent |
|---|---|---|---|
| `kilonova_model.py` | Author's main model script (created 22 Mar 2026; final version with the April fixes, uploaded 2 May 2026) | Six-band light curves for one opacity; bolometric curve | `scripts/01_fiducial_lightcurves.py` |
| `kilonova_model_fixed.py` | Corrected model from the debugging session of 20 Apr 2026 (photosphere, optical-depth and η fixes, later merged into `kilonova_model.py`) | r-process vs magnetar, κ = 20, to 100 d | `scripts/04_rprocess_vs_magnetar.py` |
| `kilonova_model_comparison.py` | Comparison with a single-zone version of the model (2 May 2026), later replaced in the dissertation by the digitised Metzger curves | Multi-shell vs single-zone, κ = 1 and 20 | `scripts/03_single_zone_comparison.py` |
| `metzger_fig9_comparison.py` | Model code of `kilonova_model.py` plus the plotting section written on 2 May 2026 to overlay the author's digitised Metzger (2019) Fig. 9 curves | Validation figure | `scripts/02_metzger_fig9_comparison.py` |
| `magnetar_field_comparison.py` | Restructuring of the author's model to compare B = 10¹⁵ and 10¹⁶ G side by side (May 2026) | Magnetar light curves (run for κ = 20 and κ = 1) | `scripts/05_magnetar_field_comparison.py` |
| `opacity_study_multiband.py` | Opacity study in AB magnitudes with magnetar heating (May 2026) | Red / blue / purple / mixed light curves | `scripts/06_opacity_study_multiband.py` |
| `opacity_study_at2017gfo.py` | Author's bolometric opacity study, extended on 30 Apr 2026 with the AT2017gfo quasi-bolometric reconstruction | Opacity study vs AT2017gfo | `scripts/07_opacity_study_bolometric.py` |
| `galaxy_bns_merger_estimate.py` | `simulate_galactic_r_process_optimized`, the author's galactic r-process function, and `simulate_galactic_r_process_corrected`, its Madau–Dickinson-corrected version (2 May 2026) | Galactic r-process budget (partial: see below) | `kilonova/galactic.py`, `scripts/08_galactic_r_process.py` |

Several of these scripts were drafted or restructured with the help of an AI
assistant (Claude, by Anthropic) in sessions where the author supplied the
model code and specified the analysis. The repository itself (package,
documentation, tests) was assembled with the same assistance.

## Maintained code (`kilonova/`, `scripts/`)

The `kilonova` package re-implements the physics shared by all the scripts
once, with explicit function arguments in place of module-level globals.
The loop over layers is replaced by NumPy array operations, performed in the
same order, so results agree with the originals to floating-point round-off
while running about 15 times faster. Behaviour that differs from the
originals:

* **Galactic budget.** The redshift look-up uses `z_max = 1000` instead of
  20, which raised a `CosmologyError` for cosmic times below 0.18 Gyr. It is
  also cached, so it is computed only once per session.
* **Figures.** Content is unchanged; some presentation details are changed
  where the original obscured the data:
  * Figure 5: the y-axis is extended so the B = 10¹⁵ G peaks are not cut off.
  * Figure 6: one panel per ejecta component.
  * Figure 7: the legend colour of the "mixed" curve now matches the line.
  * Figures 1 and 3: axis labels added to the bolometric plot, and the
    single-zone curves labelled as such.

## Not yet recovered

The following were part of the dissertation but are not in the project
material used to build this repository:

1. **Population study.** 1000 kilonovae with log-uniformly sampled ejecta
   masses, median *M*_ej = 10^−1.19 *M*☉, the r-process yield of
   0.038 *M*☉ per merger, and the JWST limiting-magnitude overlay.
2. **Galaxy epoch tables.** The star-formation epochs and K-band
   luminosities of the Milky Way, M31, the LMC, Sculptor and Fornax
   (dissertation Tables 2–6), and the script's execution block.
3. **Monte Carlo errors.** The error analysis of the galactic budget: 1000
   log-normal draws of the merger rate and r-process yield.
4. **Comparison data.** The digitised Metzger (2019) Fig. 9 curves and the
   AT2017gfo DECam/Gemini photometry (see `data/README.md`).
