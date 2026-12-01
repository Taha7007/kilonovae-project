# Kilonova light-curve modelling and galactic r-process enrichment

Python code for the final-year dissertation **"Kilonovae Modelling and
Applications"** (PH32048, Department of Physics, University of Bath,
2025–26) by Taha Sham.

A kilonova is the thermal transient powered by the radioactive decay of
freshly synthesised r-process nuclei in the neutron-rich ejecta of a
binary-neutron-star merger. This project:

* implements the one-dimensional, multi-shell kilonova "toy model" of
  [Metzger (2019), *Living Reviews in Relativity* 23, 1](https://doi.org/10.1007/s41114-019-0024-0);
* validates it against Metzger's published light curves;
* extends it with a millisecond-magnetar central engine;
* studies how the grey opacity of lanthanide-free ("blue"), intermediate
  ("purple"), lanthanide-rich ("red") and two-component ejecta shapes the
  light curves, compared with AT2017gfo, the kilonova of GW170817;
* estimates the r-process mass that binary-neutron-star mergers have
  contributed to the Milky Way, M31, the LMC and the Sculptor and Fornax
  dwarf galaxies over 13.6 Gyr.

<p align="center">
  <img src="figures/fig01_lightcurves_kappa20.png" width="49%" alt="Six-band light curves of a red kilonova">
  <img src="figures/fig07_opacity_study_bolometric.png" width="49%" alt="Bolometric opacity study">
</p>
<p align="center">
  <img src="figures/fig05_magnetar_B_kappa20.png" width="98%" alt="Magnetar-boosted kilonova light curves for two field strengths">
</p>

## What is in this repository

| Analysis | Script | Extra input | Status |
|---|---|---|---|
| Fiducial six-band and bolometric light curves (κ = 1, 20 cm² g⁻¹) | `scripts/01_fiducial_lightcurves.py` | – | runs |
| Validation against Metzger (2019) Fig. 9 | `scripts/02_metzger_fig9_comparison.py` | digitised Fig. 9 curves | runs; overlay needs data |
| Multi-shell model vs its single-zone limit | `scripts/03_single_zone_comparison.py` | – | runs |
| r-process only vs magnetar-boosted (to 100 d) | `scripts/04_rprocess_vs_magnetar.py` | – | runs |
| Magnetar field strength, B = 10¹⁵ vs 10¹⁶ G | `scripts/05_magnetar_field_comparison.py` | – | runs |
| Opacity study in six bands (with magnetar) | `scripts/06_opacity_study_multiband.py` | – | runs |
| Bolometric opacity study vs AT2017gfo | `scripts/07_opacity_study_bolometric.py` | AT2017gfo photometry | runs; overlay needs data |
| Galactic r-process budget | `scripts/08_galactic_r_process.py` | galaxy epoch tables | needs `data/galaxies/*.csv` |
| Population study of 1000 kilonovae; Monte Carlo errors on the galactic budget | – | – | not yet added |

The required input formats are in [`data/README.md`](data/README.md). The
items not yet added are listed in [`docs/PROVENANCE.md`](docs/PROVENANCE.md).

## Quick start

Requires Python ≥ 3.11 (tested with 3.11, 3.12 and 3.13).

```bash
git clone https://github.com/Taha7007/kilonovae-project.git
cd kilonovae-project

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # exact versions used to make the figures
pip install -e .                     # makes `import kilonova` available

python run_all.py                    # regenerate figures/ and results/ (~20 s)
pytest                               # run the test suite (~40 s)
```

Each script can also be run on its own. Add `--show` to open the figures
interactively, and `--help` to list the options:

```bash
python scripts/05_magnetar_field_comparison.py --kappa 20 --show
```

Using the model directly:

```python
from kilonova import Magnetar, M_SUN, MPC, band_magnitudes, run_kilonova_model

res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20,           # red kilonova
                         magnetar=Magnetar(B=1e15, P0=0.7e-3))  # optional engine
t_peak_days, L_peak = res.peak()                                # bolometric maximum
mags = band_magnitudes(res.L_tot, res.R_ph, D_L=100 * MPC)      # {"U": ..., "K": ...}
```

## The model in brief

The ejecta expand homologously, with the mass moving faster than *v* given
by *M*_v = *M*(*v*/*v*₀)^−β, where *v*₀ = 0.1*c* ≤ *v* ≤ 0.3*c* and β = 3.
They are divided into 100 layers. The thermal energy of each layer evolves
under adiabatic expansion, radiative diffusion and heating (Metzger 2019,
Eq. 14):

$$\frac{d(\delta E_v)}{dt} = -\frac{\delta E_v}{R_v}\frac{dR_v}{dt} - \frac{\delta E_v}{t_{d,v} + R_v/c} + \dot Q_v .$$

* **Integration.** A backward (implicit) Euler step on a logarithmic grid of
  2000 times from 0.086 s to 20 days.
* **Heating.** r-process heating
  $\dot Q_v = \delta M_v X_{r,v}\,\dot e_r(t)$ uses the fits of Korobkin et
  al. (2012) and Barnes et al. (2016). The optional magnetar adds spin-down
  power $L_{\rm sd} = (E_{\rm rot}/t_{\rm sd})(1+t/t_{\rm sd})^{-2}$.
* **Emission.** The photosphere is the layer with optical depth closest to
  one. Its blackbody emission gives *T*_eff, specific fluxes and AB
  magnitudes in U, V, R, I, J and K.

[`docs/MODEL.md`](docs/MODEL.md) gives every equation with its code
location, how the numerics were verified, and the implementation choices
that differ from Metzger (2019).

## Repository layout

```
kilonova/                 importable package (the physics, documented)
  constants.py            cgs constants and photometric bands
  heating.py              r-process heating, free-neutron fraction, magnetar engine
  model.py                multi-shell and single-zone integrators
  photometry.py           effective temperature, blackbody fluxes, AB magnitudes
  observations.py         AT2017gfo quasi-bolometric light curve, digitised Metzger curves
  galactic.py             galactic r-process budget (Schechter LF, DTD, Madau & Dickinson SFR)
  plotting.py             shared figure style
scripts/                  one script per figure (01-08), run by run_all.py
original_scripts/         the dissertation scripts, numerics unchanged, with docstrings
tests/                    pytest suite, including regression tests against original_scripts/
figures/                  generated figures (PNG tracked; PDF regenerated)
results/                  generated tables of the plotted model data (CSV)
data/                     optional comparison data and galaxy tables (see data/README.md)
docs/MODEL.md             physics, numerics, verification, implementation notes
docs/PROVENANCE.md        origin of every script and what has changed
run_all.py                reproduce every figure and table
requirements.txt          fully pinned dependencies (generated from requirements.in)
```

## Reproducibility

* **Pinned environment.** `requirements.txt` fixes every package version
  (NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, pandas 3.1.2,
  Astropy 8.0.3).
* **Deterministic output.** The light-curve models use no random numbers,
  and figure metadata time stamps are removed. Running `run_all.py` twice
  gives byte-identical figures and tables.
* **Faithful to the dissertation.** `tests/test_regression.py` runs each
  original script in `original_scripts/` and checks that the package
  reproduces its luminosities to floating-point round-off (≲ 10⁻¹⁵ relative)
  and its photospheric radii exactly.
* **Physically checked.** The tests also verify:
  * discrete energy conservation of the integrator (to 10⁻¹⁰);
  * convergence in the number of layers and time steps (< 1%);
  * the blackbody normalisation;
  * expected trends, such as higher opacity giving a later, fainter
    r-process peak.
* **Continuous integration.** `.github/workflows/tests.yml` runs the tests
  and `run_all.py` on Python 3.11–3.13 for every push.

## References

* Metzger B. D. 2019, *Kilonovae*, Living Rev. Relativ., 23, 1 (the model)
* Korobkin O. et al. 2012, MNRAS, 426, 1940 (r-process heating rate)
* Barnes J. et al. 2016, ApJ, 829, 110 (thermalisation efficiency)
* Tanaka M. et al. 2019, ApJ, 880, 159 (lanthanide opacities)
* Kochanek C. S. et al. 2001, ApJ, 560, 566 (K-band luminosity function)
* Madau P. & Dickinson M. 2014, ARA&A, 52, 415 (cosmic star-formation history)
* Zhang B. 2018, *The Physics of Gamma-Ray Bursts*, CUP (BNS merger rate)

A complete list is in [`docs/MODEL.md`](docs/MODEL.md).

## Citation and licence

If you use this code, please cite it using [`CITATION.cff`](CITATION.cff)
(GitHub shows a "Cite this repository" button), together with Metzger (2019).
The code is released under the [MIT licence](LICENSE).
