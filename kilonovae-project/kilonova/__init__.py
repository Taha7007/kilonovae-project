"""Kilonova light-curve toy model with magnetar heating and a galactic r-process budget.

Python implementation of the one-dimensional, multi-shell kilonova model of
Metzger (2019, *Living Reviews in Relativity* 23, 1), developed for the
final-year dissertation *Kilonovae Modelling and Applications* (PH32048,
University of Bath).

Modules
-------
constants
    Physical constants (cgs) and photometric band frequencies.
heating
    r-process radioactive heating, free-neutron fraction, magnetar engine.
model
    Multi-shell and single-zone light-curve integrators.
photometry
    Effective temperature, blackbody flux density and AB magnitudes.
observations
    Loaders for AT2017gfo photometry and digitised Metzger (2019) curves.
galactic
    Galactic r-process mass budget from binary-neutron-star mergers.
plotting
    Shared Matplotlib styling used by the figure scripts.

Quick start
-----------
>>> from kilonova import run_kilonova_model, band_magnitudes, M_SUN, MPC
>>> res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20)
>>> mags = band_magnitudes(res.L_tot, res.R_ph, D_L=100 * MPC)
>>> sorted(mags)
['I', 'J', 'K', 'R', 'U', 'V']
"""

from .constants import (BAND_FREQUENCIES, BAND_ORDER, C, DAY, H_PLANCK, K_B,
                        M_SUN, MPC, SIGMA_SB)
from .heating import (Magnetar, lattimer_schutz_moment_of_inertia,
                      r_process_mass_fraction, r_process_specific_heating,
                      thermalisation_efficiency)
from .model import (KilonovaResult, SingleZoneResult, run_kilonova_model,
                    run_single_zone_model, time_grid)
from .photometry import (ab_magnitude, band_fluxes, band_magnitudes,
                         blackbody_flux_density, effective_temperature,
                         summed_band_magnitudes)

__version__ = "1.0.0"

__all__ = [
    "BAND_FREQUENCIES", "BAND_ORDER", "C", "DAY", "H_PLANCK", "K_B", "M_SUN",
    "MPC", "SIGMA_SB", "Magnetar", "lattimer_schutz_moment_of_inertia",
    "r_process_mass_fraction", "r_process_specific_heating",
    "thermalisation_efficiency", "KilonovaResult", "SingleZoneResult",
    "run_kilonova_model", "run_single_zone_model", "time_grid",
    "ab_magnitude", "band_fluxes", "band_magnitudes",
    "blackbody_flux_density", "effective_temperature",
    "summed_band_magnitudes", "__version__",
]
