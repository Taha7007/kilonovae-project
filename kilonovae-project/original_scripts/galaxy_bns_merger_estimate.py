#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galactic r-process mass budget from binary-neutron-star mergers (partial).

Functions recovered from ``galaxy BNS merger estimate.py``, the dissertation
script that estimates the cumulative r-process mass synthesised by BNS
mergers in the Milky Way, M31 (Andromeda), the Large Magellanic Cloud and
the Sculptor and Fornax dwarf spheroidals over 13.6 Gyr.

Method
------
* The local volumetric BNS merger rate (190 Gpc^-3 yr^-1, Zhang 2018) is
  divided by the K-band luminosity density of the Universe,
  j = phi* L* Gamma(alpha + 2), from a Schechter function with the
  Kochanek et al. (2001) parameters, to give a merger rate per solar
  luminosity.
* Mergers follow a delay-time distribution dN/dt ∝ 1/t normalised over
  [t_min, t_max] = [0.02, 13.6] Gyr, N_DTD = ln(t_max / t_min).  In each
  1 Myr step the rate is k/t with k = L(t) (rate per L_sun) t_max / N_DTD,
  where L(t) is the galaxy's K-band luminosity in the current
  star-formation epoch.
* Each merger yields r_yield = 0.038 M_sun of r-process material (from the
  population study).
* ``simulate_galactic_r_process_corrected`` optionally scales the local rate
  by the Madau & Dickinson (2014) cosmic star-formation history,
  psi(z(t)) / psi(0), converting cosmic time to redshift with astropy.

Dissertation results (with Monte Carlo 1-sigma errors): Milky Way
1158 ± 677 M_sun, M31 11228 ± 6550 M_sun, LMC 179 ± 99 M_sun,
Sculptor 5.3 ± 2.8 M_sun, Fornax 35 ± 18.5 M_sun.

What is missing
---------------
Only the two functions below survive in the project chats.  The galaxy
epoch tables (``milky_way``, ``andromeda``, ``lmc``, ``sculptor_dSph``,
``fornax_dSph``: lists of (t_start, t_end, L_K) tuples, Tables 2-6 of the
dissertation), the execution block and the Monte Carlo error loop
(1000 log-normal draws of the merger rate and r-process yield) still need
to be added from the original file.  The maintained implementation in
``kilonova/galactic.py`` reads the epoch tables from
``data/galaxies/*.csv``.

Known issue
-----------
With ``zmax=20.0`` (as recovered), ``z_at_value`` raises a
``CosmologyError`` for the earliest timesteps (cosmic time < 0.18 Gyr,
i.e. z > 20), which the integration from t = 0.02 Gyr reaches.  The final
dissertation version presumably used a larger ``zmax``; the maintained
package uses ``z_max = 1000``.

Changes from the dissertation version: docstrings and comments only.

References: Kochanek et al. 2001, ApJ 560, 566; Madau & Dickinson 2014,
ARA&A 52, 415; Schechter 1976, ApJ 203, 297; Zhang 2018, The Physics of
Gamma-Ray Bursts (CUP).
"""

from astropy.cosmology import FlatLambdaCDM, z_at_value
from astropy import units as u
import numpy as np
from scipy.special import gamma

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)


def madau_dickinson_sfr(z):
    """
    Cosmic star formation rate density from Madau & Dickinson (2014).
    Returns SFR in M_sun yr^-1 Mpc^-3.
    """
    return 0.015 * (1 + z)**2.7 / (1 + ((1 + z) / 2.9)**5.6)

SFR_Z0 = madau_dickinson_sfr(0.0)


def simulate_galactic_r_process_optimized(
    galaxy,
    volumetric_rate=190.0,
    r_yield=0.038,
    phi_star=1.16e-2,
    alpha=-1.09,
    M_star=-23.39
):
    """Cumulative r-process mass from BNS mergers at a constant local rate.

    Original version, without the cosmic star-formation correction.

    Parameters
    ----------
    galaxy : list of tuple
        Star-formation epochs ``(t_start_gyr, t_end_gyr, L_K_lsun)`` in
        chronological order.
    volumetric_rate : float
        Local BNS merger rate [Gpc^-3 yr^-1].
    r_yield : float
        r-process mass per merger [M_sun].
    phi_star, alpha, M_star : float
        K-band Schechter parameters (Kochanek et al. 2001).

    Returns
    -------
    total_mergers : float
        Number of mergers between 0.02 and 13.6 Gyr.
    total_r_mass : float
        Total r-process mass [M_sun].
    r_mass : list of float
        Cumulative r-process mass after each 1 Myr step [M_sun].
    t : list of float
        Time at the end of each step [Gyr].
    """
    # UNIVERSAL CALIBRATION
    L_sun_abs = 3.39
    L_star = 10**(0.4 * (L_sun_abs - M_star))
    j_gpc = (phi_star * L_star * gamma(alpha + 2)) * 1e9
    rate_per_lsun_year = volumetric_rate / j_gpc

    # DTD NORMALIZATION
    t_min_gyr = 0.02
    t_max_gyr = 13.6
    dtd_norm = np.log(t_max_gyr / t_min_gyr)
    # THE ITERATIVE LOOP (Myr Steps)
    total_r_mass = 0.0
    total_mergers = 0.0

    # Step size: 1 Myr = 0.001 Gyr
    dt_myr = 1.0
    dt_gyr = dt_myr / 1000.0

    # Range of simulation in Gyr
    current_t = t_min_gyr
    r_mass = []
    t = []

    #Galactic calibration
    epoch_idx = 0
    while current_t < t_max_gyr:
        # Determine Luminosity (L) for the current epoch
        current_L = galaxy[epoch_idx][2]

        if current_t>galaxy[epoch_idx][1]:
            epoch_idx+=1
            current_L = galaxy[epoch_idx][2]


        # Calculate amplitude k for this time step
        k = (current_L * rate_per_lsun_year * t_max_gyr) / dtd_norm

        # Rate at this instant (mergers per year)
        rate_per_year = k / current_t

        # Mergers in this block = Rate * number of years in step
        mergers_this_step = rate_per_year * (dt_myr * 1e6)

        # Accumulate
        total_mergers += mergers_this_step
        total_r_mass += (mergers_this_step * r_yield)
        r_mass.append(total_r_mass)

        # Advance time
        current_t += dt_gyr
        t.append(current_t)
    return total_mergers, total_r_mass, r_mass,t


def simulate_galactic_r_process_corrected(
    galaxy,
    volumetric_rate=190.0,
    r_yield=0.038,
    phi_star=1.16e-2,
    alpha=-1.09,
    M_star=-23.39,
    apply_sfr_correction=True
):
    """Galactic r-process mass with optional Madau-Dickinson SFR correction.

    As :func:`simulate_galactic_r_process_optimized`, but the merger rate at
    cosmic time t is scaled by psi(z(t)) / psi(0).  The redshift of every
    timestep is precomputed once (a lookup table) rather than inside the
    loop.

    Parameters
    ----------
    galaxy, volumetric_rate, r_yield, phi_star, alpha, M_star
        As for :func:`simulate_galactic_r_process_optimized`.
    apply_sfr_correction : bool
        If True, scale the merger rate at each timestep by the
        Madau & Dickinson (2014) SFR(z) / SFR(z=0).
        If False, use the constant local rate (original method).

    Returns
    -------
    total_mergers, total_r_mass, r_mass, t_out
        As for :func:`simulate_galactic_r_process_optimized` (``t_out`` holds
        the time at the start of each step).
    """
    # UNIVERSAL CALIBRATION
    L_sun_abs = 3.39
    L_star = 10**(0.4 * (L_sun_abs - M_star))
    j_gpc = (phi_star * L_star * gamma(alpha + 2)) * 1e9
    base_rate_per_lsun_year = volumetric_rate / j_gpc

    # DTD NORMALIZATION
    t_min_gyr = 0.02
    t_max_gyr = 13.6
    dtd_norm = np.log(t_max_gyr / t_min_gyr)

    # PRECOMPUTE TIMESTEPS
    dt_myr = 1.0
    dt_gyr = dt_myr / 1000.0
    timesteps = np.arange(t_min_gyr, t_max_gyr, dt_gyr)

    # PRECOMPUTE SFR SCALING FACTORS BEFORE THE LOOP
    if apply_sfr_correction:
        age_universe_gyr = cosmo.age(0).value  # ~13.8 Gyr

        # Compute lookback time for each timestep
        # clamp between a small minimum and a safe maximum
        # to avoid z_at_value failing near z=0 or z>>10
        lookback_times = age_universe_gyr - timesteps
        lookback_times = np.clip(
            lookback_times,
            0.01,                    # minimum ~0.01 Gyr lookback avoids z=0 singularity
            age_universe_gyr - 0.01  # maximum avoids z -> infinity
        )

        # Precompute redshift for each lookback time
        # NOTE: zmax=20 is too small for cosmic times < 0.18 Gyr (z > 20) and
        # raises CosmologyError there; see the module docstring.
        print("Precomputing redshift lookup table...")
        redshifts = np.array([
            z_at_value(
                cosmo.lookback_time,
                lb * u.Gyr,
                zmin=1e-4,   # safe lower bound well above z=0
                zmax=20.0    # safe upper bound
            ).value
            for lb in lookback_times
        ])

        # Compute SFR scaling ratio at each timestep
        sfr_ratios = np.array([
            madau_dickinson_sfr(z) / SFR_Z0
            for z in redshifts
        ])
        print("Lookup table complete.")

    else:
        sfr_ratios = np.ones(len(timesteps))

    # ITERATIVE LOOP
    total_r_mass = 0.0
    total_mergers = 0.0
    r_mass = []
    t_out = []
    epoch_idx = 0
    current_t = t_min_gyr

    for step_idx, current_t in enumerate(timesteps):

        # Epoch luminosity
        current_L = galaxy[epoch_idx][2]
        if current_t > galaxy[epoch_idx][1] and epoch_idx < len(galaxy) - 1:
            epoch_idx += 1
            current_L = galaxy[epoch_idx][2]

        # Apply SFR-scaled or constant merger rate
        rate_per_lsun_year = base_rate_per_lsun_year * sfr_ratios[step_idx]

        # Merger rate calculation
        k = (current_L * rate_per_lsun_year * t_max_gyr) / dtd_norm
        rate_per_year = k / current_t
        mergers_this_step = rate_per_year * (dt_myr * 1e6)

        total_mergers += mergers_this_step
        total_r_mass += mergers_this_step * r_yield
        r_mass.append(total_r_mass)
        t_out.append(current_t)

    return total_mergers, total_r_mass, r_mass, t_out


# ---------------------------------------------------------------------------
# MISSING: galaxy epoch tables, execution and Monte Carlo error analysis.
# In the dissertation version this section defined e.g.
#     fornax_dSph = [(t_start, t_end, L_K), ...]
#     chosen_galaxy = fornax_dSph
#     mergers, r_mass, r_mass_list, t = simulate_galactic_r_process_corrected(chosen_galaxy)
#     n_samples = 1000   # Monte Carlo approach to errors
#     ...
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(__doc__)
