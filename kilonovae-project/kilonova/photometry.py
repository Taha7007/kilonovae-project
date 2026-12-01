r"""Blackbody photosphere, specific flux density and AB magnitudes.

Under the idealisation of blackbody emission from the photosphere
(Metzger 2019, Eqs. 18-19), the effective temperature is

.. math:: T_{\rm eff} = \left(\frac{L_{\rm tot}}{4\pi\sigma R_{\rm ph}^2}\right)^{1/4},

and the specific flux density received at luminosity distance D is

.. math::

    F_\nu = \frac{2\pi h\nu^3}{c^2}\,
    \frac{1}{\exp(h\nu / k T_{\rm eff}) - 1}\,\frac{R_{\rm ph}^2}{D^2}
    = \pi B_\nu(T_{\rm eff})\,\frac{R_{\rm ph}^2}{D^2}.

Cosmological effects (K-corrections, time dilation) are neglected, which is
appropriate at D ~ 40-100 Mpc.  AB magnitudes follow from
m_AB = -2.5 log10(F_nu / 3631 Jy).
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

from .constants import (AB_ZERO_POINT_JY, BAND_FREQUENCIES, BAND_ORDER, C,
                        H_PLANCK, K_B, SIGMA_SB)

__all__ = [
    "ab_magnitude",
    "band_fluxes",
    "band_magnitudes",
    "blackbody_flux_density",
    "effective_temperature",
    "summed_band_magnitudes",
]


def effective_temperature(L_tot, R_ph):
    """Effective temperature of a blackbody photosphere [K].

    Parameters
    ----------
    L_tot : float or ndarray
        Bolometric luminosity [erg s^-1].
    R_ph : float or ndarray
        Photospheric radius [cm].
    """
    return (L_tot / (4 * np.pi * SIGMA_SB * R_ph**2))**(1 / 4)


def blackbody_flux_density(nu, T_eff, R_ph, D_L):
    """Specific flux density F_nu of a blackbody photosphere at distance D_L.

    Parameters
    ----------
    nu : float
        Observing frequency [Hz].
    T_eff : float or ndarray
        Effective temperature [K].
    R_ph : float or ndarray
        Photospheric radius [cm].
    D_L : float
        Luminosity distance [cm].

    Returns
    -------
    float or ndarray
        F_nu [erg s^-1 cm^-2 Hz^-1].  Where h nu / k T is so large that the
        exponential overflows, the flux is returned as exactly zero.
    """
    with np.errstate(over="ignore"):
        return 2 * np.pi * H_PLANCK * nu**3 * C**(-2) * R_ph**2 / (
            (np.exp(H_PLANCK * nu / (K_B * T_eff)) - 1) * D_L**2)


def ab_magnitude(F_nu):
    """AB magnitude of a specific flux density.

    Parameters
    ----------
    F_nu : float or array_like
        Specific flux density [erg s^-1 cm^-2 Hz^-1].

    Returns
    -------
    ndarray
        m_AB = -2.5 log10(F_nu / 3631 Jy); NaN where F_nu <= 0, so that
        undetectably faint points are simply not drawn.
    """
    F_nu = np.asarray(F_nu, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = -2.5 * np.log10(F_nu * 1e23 / AB_ZERO_POINT_JY)
    return np.where(F_nu > 0, mag, np.nan)


def band_fluxes(L_tot, R_ph, D_L, bands: Mapping[str, float] = BAND_FREQUENCIES,
                order: Iterable[str] = BAND_ORDER, T_eff=None):
    """Specific flux densities in several photometric bands.

    Parameters
    ----------
    L_tot, R_ph : ndarray
        Bolometric luminosity [erg s^-1] and photospheric radius [cm].
    D_L : float
        Luminosity distance [cm].
    bands : mapping, optional
        Band name -> central frequency [Hz].
    order : iterable of str, optional
        Order of the returned dictionary.
    T_eff : ndarray, optional
        Effective temperature [K]; computed from ``L_tot`` and ``R_ph`` if
        omitted (pass e.g. ``SingleZoneResult.T_eff`` to use its t = 0 guard).

    Returns
    -------
    dict
        Band name -> F_nu array [erg s^-1 cm^-2 Hz^-1].
    """
    if T_eff is None:
        T_eff = effective_temperature(L_tot, R_ph)
    return {b: blackbody_flux_density(bands[b], T_eff, R_ph, D_L) for b in order}


def band_magnitudes(L_tot, R_ph, D_L, bands: Mapping[str, float] = BAND_FREQUENCIES,
                    order: Iterable[str] = BAND_ORDER, T_eff=None):
    """AB magnitudes in several photometric bands.

    Parameters are as for :func:`band_fluxes`.

    Returns
    -------
    dict
        Band name -> AB magnitude array.
    """
    fluxes = band_fluxes(L_tot, R_ph, D_L, bands, order, T_eff=T_eff)
    return {b: ab_magnitude(F) for b, F in fluxes.items()}


def summed_band_magnitudes(components, D_L, bands: Mapping[str, float] = BAND_FREQUENCIES,
                           order: Iterable[str] = BAND_ORDER):
    """AB magnitudes of several ejecta components observed together.

    The specific fluxes of independent components (e.g. a red and a blue
    kilonova) are added band by band before conversion to magnitudes; this
    is the "mixed" kilonova of the opacity study.

    Parameters
    ----------
    components : iterable of (L_tot, R_ph) pairs
        Bolometric luminosity and photospheric radius of each component.
    D_L : float
        Luminosity distance [cm].

    Returns
    -------
    dict
        Band name -> AB magnitude array of the summed flux.
    """
    components = list(components)
    out = {}
    for b in order:
        F_sum = sum(blackbody_flux_density(bands[b], effective_temperature(L, R), R, D_L)
                    for L, R in components)
        out[b] = ab_magnitude(F_sum)
    return out
