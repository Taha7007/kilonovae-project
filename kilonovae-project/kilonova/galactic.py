r"""Galactic r-process mass budget from binary-neutron-star (BNS) mergers.

The calculation converts the local volumetric BNS merger rate into a merger
history for an individual galaxy and multiplies by the r-process mass
synthesised per merger.

1. **Rate per unit luminosity.**  The local K-band luminosity density of the
   Universe follows from a Schechter (1976) luminosity function with the
   Kochanek et al. (2001) parameters,

   .. math:: j = \phi^* L^*\,\Gamma(\alpha + 2), \qquad
             L^* = 10^{0.4(M_{\odot,K} - M^*)}\,L_\odot,

   and the merger rate per solar luminosity is
   :math:`\dot n_{\rm BNS} / j` (volumetric rate from Zhang 2018).

2. **Delay-time distribution.**  Mergers follow a power-law delay-time
   distribution dN/dt ∝ t^{-1}, normalised over [t_min, t_max] by
   :math:`N_{\rm DTD} = \ln(t_{\max}/t_{\min})`.  In each 1 Myr step the
   merger rate is

   .. math:: \dot N(t) = \frac{\dot k}{t}, \qquad
             \dot k = \frac{L(t)\,(\dot n_{\rm BNS}/j)\,t_{\max}}{N_{\rm DTD}},

   where L(t) is the K-band luminosity of the galaxy in the star-formation
   epoch containing t.  For a constant L this normalisation makes the mean
   rate over 0-t_max equal to the local rate.

3. **Cosmic star-formation history (optional).**  The local rate is scaled
   by :math:`\psi(z)/\psi(0)`, with the Madau & Dickinson (2014) cosmic
   star-formation-rate density :math:`\psi(z)` evaluated at the redshift
   corresponding to cosmic time t in a flat ΛCDM cosmology
   (H0 = 70 km s^-1 Mpc^-1, Ωm = 0.3).

4. The r-process mass is the cumulative number of mergers times the
   r-process yield per merger (0.038 M_sun, from the population study of the
   dissertation).

References
----------
Kochanek C. S. et al. 2001, ApJ, 560, 566.
Madau P. & Dickinson M. 2014, ARA&A, 52, 415.
Schechter P. 1976, ApJ, 203, 297.
Zhang B. 2018, *The Physics of Gamma-Ray Bursts*, Cambridge University Press.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import gamma

__all__ = [
    "GalacticBudget",
    "load_galaxy_epochs",
    "madau_dickinson_sfr",
    "schechter_luminosity_density",
    "sfr_ratio_table",
    "simulate_galactic_r_process",
    "SFR_Z0",
]

#: One star-formation epoch: (t_start [Gyr], t_end [Gyr], K-band luminosity [L_sun]).
GalaxyEpoch = Tuple[float, float, float]


def madau_dickinson_sfr(z):
    r"""Cosmic star-formation-rate density (Madau & Dickinson 2014, Eq. 15).

    .. math:: \psi(z) = 0.015\,\frac{(1+z)^{2.7}}{1 + [(1+z)/2.9]^{5.6}}
              \ M_\odot\,{\rm yr^{-1}\,Mpc^{-3}}.

    Parameters
    ----------
    z : float or array_like
        Redshift.

    Returns
    -------
    float or ndarray
        psi(z) [M_sun yr^-1 Mpc^-3]; it peaks at z ≈ 1.9 at ~9 times the
        present-day value.
    """
    return 0.015 * (1 + z)**2.7 / (1 + ((1 + z) / 2.9)**5.6)


#: Present-day star-formation-rate density psi(0) [M_sun yr^-1 Mpc^-3].
SFR_Z0 = madau_dickinson_sfr(0.0)


def schechter_luminosity_density(phi_star=1.16e-2, alpha=-1.09, M_star=-23.39,
                                 M_sun_abs=3.39):
    r"""Luminosity density of a Schechter luminosity function.

    .. math:: j = \int_0^\infty L\,\phi(L)\,dL = \phi^* L^*\,\Gamma(\alpha+2).

    Parameters
    ----------
    phi_star : float, optional
        Normalisation [Mpc^-3] (K band, Kochanek et al. 2001).
    alpha : float, optional
        Faint-end slope.
    M_star : float, optional
        Characteristic absolute magnitude.
    M_sun_abs : float, optional
        Absolute magnitude of the Sun in the same band.

    Returns
    -------
    float
        j [L_sun Mpc^-3].
    """
    L_star = 10**(0.4 * (M_sun_abs - M_star))
    return phi_star * L_star * gamma(alpha + 2)


@lru_cache(maxsize=8)
def sfr_ratio_table(t_min_gyr=0.02, t_max_gyr=13.6, dt_gyr=1e-3, H0=70.0,
                    Om0=0.3, z_min=1e-4, z_max=1000.0) -> np.ndarray:
    r"""psi(z(t)) / psi(0) on the integration grid ``arange(t_min, t_max, dt)``.

    Each cosmic time t is converted to a look-back time t_L = t_0 - t (t_0 =
    present age of the Universe), clipped to [0.01 Gyr, t_0 - 0.01 Gyr], and
    inverted for redshift with :func:`astropy.cosmology.z_at_value`.  The
    table depends only on the grid and cosmology, so it is cached and
    shared between galaxies and Monte Carlo realisations.

    Parameters
    ----------
    t_min_gyr, t_max_gyr, dt_gyr : float, optional
        Integration grid [Gyr].
    H0, Om0 : float, optional
        Flat ΛCDM parameters.
    z_min, z_max : float, optional
        Search bracket passed to ``z_at_value``.  ``z_max`` must exceed the
        redshift of the earliest grid time (z ≈ 89 at t = 0.02 Gyr); the
        value of 20 recovered from the project chats raises a
        ``CosmologyError`` for t < 0.18 Gyr, hence the default of 1000.

    Returns
    -------
    ndarray (read-only)
        Star-formation-rate ratio at each grid time.
    """
    from astropy import units as u
    from astropy.cosmology import FlatLambdaCDM, z_at_value

    cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)
    timesteps = np.arange(t_min_gyr, t_max_gyr, dt_gyr)
    age_universe_gyr = cosmo.age(0).value
    lookback_times = np.clip(age_universe_gyr - timesteps, 0.01,
                             age_universe_gyr - 0.01)
    redshifts = np.array([
        z_at_value(cosmo.lookback_time, lb * u.Gyr, zmin=z_min, zmax=z_max).value
        for lb in lookback_times
    ])
    ratios = np.array([madau_dickinson_sfr(z) / SFR_Z0 for z in redshifts])
    ratios.setflags(write=False)
    return ratios


@dataclass
class GalacticBudget:
    """Result of :func:`simulate_galactic_r_process`.

    Attributes
    ----------
    total_mergers : float
        Number of BNS mergers over the galaxy's history.
    total_r_mass : float
        Total r-process mass produced [M_sun].
    t_gyr : ndarray
        Cosmic time of each step [Gyr].
    cumulative_r_mass : ndarray
        Cumulative r-process mass at each step [M_sun].
    """

    total_mergers: float
    total_r_mass: float
    t_gyr: np.ndarray
    cumulative_r_mass: np.ndarray

    def as_tuple(self):
        """Return ``(total_mergers, total_r_mass, r_mass_list, t_list)``, as in
        the dissertation script."""
        return (self.total_mergers, self.total_r_mass,
                list(self.cumulative_r_mass), list(self.t_gyr))


def simulate_galactic_r_process(
    galaxy: Sequence[GalaxyEpoch],
    volumetric_rate: float = 190.0,
    r_yield: float = 0.038,
    phi_star: float = 1.16e-2,
    alpha: float = -1.09,
    M_star: float = -23.39,
    apply_sfr_correction: bool = True,
    *,
    t_min_gyr: float = 0.02,
    t_max_gyr: float = 13.6,
    dt_myr: float = 1.0,
    M_sun_abs: float = 3.39,
    z_max: float = 1000.0,
) -> GalacticBudget:
    """Cumulative r-process mass produced by BNS mergers in one galaxy.

    Parameters
    ----------
    galaxy : sequence of (t_start_gyr, t_end_gyr, luminosity_lsun)
        Star-formation epochs in chronological order; the K-band luminosity
        of the epoch containing t is used as the stellar-mass proxy L(t).
        See :func:`load_galaxy_epochs`.
    volumetric_rate : float, optional
        Local BNS merger rate [Gpc^-3 yr^-1] (190, Zhang 2018).
    r_yield : float, optional
        r-process mass per merger [M_sun] (0.038, population study).
    phi_star, alpha, M_star : float, optional
        K-band Schechter parameters (Kochanek et al. 2001).
    apply_sfr_correction : bool, optional
        Scale the merger rate by the Madau & Dickinson (2014)
        psi(z) / psi(0) at each step (default True).
    t_min_gyr, t_max_gyr : float, optional
        Integration window and DTD normalisation limits [Gyr].
    dt_myr : float, optional
        Time step [Myr] (default 1 Myr).
    M_sun_abs : float, optional
        K-band absolute magnitude of the Sun (3.39).
    z_max : float, optional
        Upper redshift bracket for the time-redshift inversion; see
        :func:`sfr_ratio_table`.

    Returns
    -------
    GalacticBudget
        Total mergers, total r-process mass and the cumulative mass history.
    """
    # Universal calibration: merger rate per solar luminosity per year.
    j_gpc = schechter_luminosity_density(phi_star, alpha, M_star, M_sun_abs) * 1e9
    base_rate_per_lsun_year = volumetric_rate / j_gpc

    # Delay-time-distribution normalisation for dN/dt ∝ 1/t.
    dtd_norm = np.log(t_max_gyr / t_min_gyr)

    dt_gyr = dt_myr / 1000.0
    timesteps = np.arange(t_min_gyr, t_max_gyr, dt_gyr)

    if apply_sfr_correction:
        sfr_ratios = sfr_ratio_table(t_min_gyr, t_max_gyr, dt_gyr, z_max=z_max)
    else:
        sfr_ratios = np.ones(len(timesteps))

    total_r_mass = 0.0
    total_mergers = 0.0
    r_mass = np.empty(len(timesteps))
    epoch_idx = 0

    for step_idx, current_t in enumerate(timesteps):
        # Luminosity of the current star-formation epoch.
        current_L = galaxy[epoch_idx][2]
        if current_t > galaxy[epoch_idx][1] and epoch_idx < len(galaxy) - 1:
            epoch_idx += 1
            current_L = galaxy[epoch_idx][2]

        rate_per_lsun_year = base_rate_per_lsun_year * sfr_ratios[step_idx]

        k = (current_L * rate_per_lsun_year * t_max_gyr) / dtd_norm
        rate_per_year = k / current_t
        mergers_this_step = rate_per_year * (dt_myr * 1e6)

        total_mergers += mergers_this_step
        total_r_mass += mergers_this_step * r_yield
        r_mass[step_idx] = total_r_mass

    return GalacticBudget(total_mergers=total_mergers, total_r_mass=total_r_mass,
                          t_gyr=timesteps, cumulative_r_mass=r_mass)


def load_galaxy_epochs(path) -> List[GalaxyEpoch]:
    """Read a galaxy's star-formation epochs from CSV.

    The file must have the columns ``t_start_gyr``, ``t_end_gyr`` and
    ``luminosity_lsun`` (K-band luminosity of the epoch in solar units), one
    row per epoch in chronological order.  Lines starting with ``#`` are
    treated as comments (use them for the literature source).

    Parameters
    ----------
    path : str or Path
        CSV file, e.g. ``data/galaxies/milky_way.csv``.

    Returns
    -------
    list of tuple
        ``[(t_start_gyr, t_end_gyr, luminosity_lsun), ...]``.
    """
    df = pd.read_csv(Path(path), comment="#", skipinitialspace=True)
    required = ["t_start_gyr", "t_end_gyr", "luminosity_lsun"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; expected {required}")
    df = df[required].astype(float)
    if len(df) == 0:
        raise ValueError(f"{path}: no epochs found")
    if (df["t_end_gyr"] <= df["t_start_gyr"]).any():
        raise ValueError(f"{path}: every epoch needs t_end_gyr > t_start_gyr")
    return [tuple(row) for row in df.itertuples(index=False, name=None)]
