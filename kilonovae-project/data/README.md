# Input data

The light-curve models need no input data. Three optional datasets are used
for comparisons and the galactic budget. They are not yet included in the
repository; add them in the folders below. The scripts detect them
automatically: without them, the comparison figures show the models only and
the galactic script is skipped. Once added, commit them with their sources
cited so that every figure can be reproduced from a fresh clone.

## `metzger2019_fig9/`: digitised light curves of Metzger (2019), Fig. 9

Used by `scripts/02_metzger_fig9_comparison.py`.

* **Files:** one CSV per panel and band:
  * `Blue_Uband.csv`, `Blue_Vband.csv`, `Blue_Rband.csv`, `Blue_Iband.csv`,
    `Blue_Kband.csv`. Right-hand panel: lanthanide-free kilonova,
    κ = 1 cm² g⁻¹. No J-band curve was digitised.
  * `Red_Uband.csv`, `Red_Vband.csv`, `Red_Rband.csv`, `Red_Iband.csv`,
    `Red_Jband.csv`, `Red_Kband.csv`. Left-hand panel: lanthanide-rich
    kilonova, κ = 20 cm² g⁻¹.
* **Columns:** `x`, time since merger [days], and `y`, AB magnitude. This is
  the WebPlotDigitizer export format; a space after the comma in the header,
  or no header at all, is also accepted.
* **Model in the figure:** *M* = 10⁻² *M*☉, *v*₀ = 0.1*c*, β = 3, *D* = 100 Mpc.
  Digitise the solid toy-model curves; the dashed curves in the left panel
  are the radiative-transfer comparison of Barnes et al. (2016).
* **Source:** Metzger B. D. 2019, *Living Rev. Relativ.* 23, 1,
  doi:10.1007/s41114-019-0024-0.

## `at2017gfo/`: photometry of AT2017gfo, the kilonova of GW170817

Used by `scripts/07_opacity_study_bolometric.py`, through
`kilonova.observations.at2017gfo_quasi_bolometric`.

* **Files:** `decam_photometry.csv` (bands `u g r i z Y`) and
  `gemini_photometry.csv` (bands `H Ks`).
* **Required columns:** `mjd`, `band`, `mag` (AB) and `dmag` (1σ). Other
  columns, such as DECam's `zpt`, are ignored, as are bands other than those
  listed.
* **Conventions:**
  * Merger time: MJD 57982.529 (GW170817).
  * Distance: 40 Mpc (NGC 4993).
  * Observations within 0.05 d of each other are combined into one epoch.
* **Source:** published DECam and Gemini follow-up photometry of AT2017gfo
  (e.g. Cowperthwaite et al. 2017, ApJL 848, L17). Cite the release you use.

## `galaxies/`: star-formation epochs for the galactic r-process budget

Used by `scripts/08_galactic_r_process.py` and
`kilonova.galactic.load_galaxy_epochs`.

* **Files:** one CSV per galaxy, e.g. `milky_way.csv`, `andromeda.csv`,
  `lmc.csv`, `sculptor.csv`, `fornax.csv`. The file name, with `_` replaced
  by a space, becomes the label in the figure. Files whose names start with
  `TEMPLATE` are ignored.
* **Columns:**
  * `t_start_gyr`, `t_end_gyr`: epoch boundaries in cosmic time [Gyr].
    Epochs are listed in chronological order and should cover 0.02–13.6 Gyr.
  * `luminosity_lsun`: K-band luminosity of the galaxy during the epoch
    [*L*☉], used as the stellar-mass proxy.
* **Comments:** lines starting with `#` are ignored. Use them to record the
  literature source of each table.
* **Values:** Tables 2–6 of the dissertation. Copy `TEMPLATE.csv` to start.
