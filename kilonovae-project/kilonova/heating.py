"""Heating sources for the kilonova ejecta.

Two energy sources are implemented:

* **r-process radioactivity** -- the specific heating rate of Korobkin et al.
  (2012) as quoted by Metzger (2019, Eqs. 22-23), multiplied by the
  time-dependent thermalisation efficiency of Barnes et al. (2016, Metzger
  Eq. 25).  The r-process mass fraction of each layer is reduced in the
  outermost, neutron-rich layers following Metzger Eq. (27).
* **A millisecond-magnetar central engine** -- magnetic-dipole spin-down of
  a rapidly rotating, indefinitely stable neutron-star remnant, with a
  thermalisation efficiency eta(t) = min[1, (t_sd / t)^(1/2)].

The formulae and parameter values are exactly those of the dissertation
code; departures from the equations of Metzger (2019) are documented in
``docs/MODEL.md`` ("Implementation notes").

References
----------
Barnes J. et al. 2016, ApJ, 829, 110.
Korobkin O. et al. 2012, MNRAS, 426, 1940.
Lattimer J. M. & Schutz B. F. 2005, ApJ, 629, 979.
Metzger B. D. 2019, Living Rev. Relativ., 23, 1 (doi:10.1007/s41114-019-0024-0).
Zhang B. & Meszaros P. 2001, ApJL, 552, L35.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .constants import C, DAY, M_SUN

#: Coefficients (a, b, d) of the Barnes et al. (2016) thermalisation fit,
#: appropriate to a layer with M = 1e-2 M_sun and v0 = 0.1c (Metzger 2019).
BARNES_COEFFICIENTS = (0.56, 0.17, 0.74)


def thermalisation_efficiency(t, a=0.56, b=0.17, d=0.74):
    r"""Thermalisation efficiency of r-process decay products.

    Analytic fit of Barnes et al. (2016, Table 1), Metzger (2019) Eq. (25):

    .. math::

        \epsilon_{\rm th}(t) = 0.36\left[e^{-a t_{\rm d}}
        + \frac{\ln(1 + 2 b\, t_{\rm d}^{d})}{2 b\, t_{\rm d}^{d}}\right],
        \qquad t_{\rm d} = t / 1\,{\rm day}.

    The efficiency tends to 0.72 as t -> 0 and falls to ~0.1 after a week,
    as gamma-rays escape and charged decay products thermalise less
    efficiently in the expanding, diluting ejecta.

    Parameters
    ----------
    t : float or array_like
        Time since merger [s].  Must be > 0.
    a, b, d : float, optional
        Fit coefficients (defaults: 0.56, 0.17, 0.74).

    Returns
    -------
    float or ndarray
        Dimensionless thermalisation efficiency.
    """
    t_day = t / DAY
    return 0.36 * (np.exp(-a * t_day)
                   + (np.log(1 + (2 * b * t_day**d))) / (2 * b * t_day**d))


def r_process_specific_heating(t, eps_th_v=0.5, t0=1.3, sigma=0.11,
                               t_switch=1.0):
    r"""Specific r-process heating rate deposited in the ejecta.

    Two branches are used, as in the dissertation code:

    * ``t < t_switch`` (Korobkin et al. 2012; Metzger Eq. 22):

      .. math::

          \dot e_r = 4\times10^{18}\,\epsilon_{\rm th}(t)\,\epsilon_{{\rm th},v}
          \left[\tfrac12 - \pi^{-1}\arctan\!\left(\frac{t-t_0}{\sigma}\right)
          \right]^{1.3}\ {\rm erg\,s^{-1}\,g^{-1}},

    * ``t >= t_switch`` (late-time power law; Metzger Eq. 23):

      .. math::

          \dot e_r = 2\times10^{10}\,\epsilon_{\rm th}(t)
          \left(\frac{t}{1\,{\rm day}}\right)^{-1.3}\ {\rm erg\,s^{-1}\,g^{-1}}.

    The early branch describes the roughly constant heating while free
    neutrons are captured (first ~1 s); the late branch the t^-1.3 decay of
    a large statistical ensemble of nuclei returning to stability.

    Parameters
    ----------
    t : float or array_like
        Time since merger [s].
    eps_th_v : float, optional
        Additional constant efficiency applied to the early branch only
        (dissertation value 0.5).
    t0, sigma : float, optional
        Korobkin et al. (2012) constants [s] (1.3 s and 0.11 s).
    t_switch : float, optional
        Time at which the late-time branch takes over [s] (1 s).

    Returns
    -------
    float or ndarray
        Specific heating rate [erg s^-1 g^-1].
    """
    if np.ndim(t) == 0:
        e_th = thermalisation_efficiency(t)
        if t < t_switch:
            return 4e18 * e_th * eps_th_v * (
                0.5 - np.pi**-1 * np.arctan((t - t0) / sigma))**1.3
        return 2e10 * e_th * (t / DAY)**(-1.3)

    t = np.asarray(t, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        e_th = thermalisation_efficiency(t)
        early = 4e18 * e_th * eps_th_v * (
            0.5 - np.pi**-1 * np.arctan((t - t0) / sigma))**1.3
        late = 2e10 * e_th * (t / DAY)**(-1.3)
    return np.where(t < t_switch, early, late)


def r_process_mass_fraction(M_v, M_n, Y_e=0.2):
    r"""Mass fraction of r-process nuclei in the layer of depth M_v.

    The outermost layers of the dynamical ejecta can expand so quickly that
    neutrons freeze out before being captured.  Following Metzger (2019,
    Eq. 27), the free-neutron mass fraction is interpolated as

    .. math::

        X_{n,v} = \frac{2}{\pi}(1 - Y_e)\arctan\!\left(\frac{M_n}{M_v}\right),
        \qquad X_{r,v} = 1 - X_{n,v},

    so that X_r -> 1 deep inside the ejecta (M_v >> M_n) and
    X_r -> Y_e in the outermost layers (M_v << M_n).

    Parameters
    ----------
    M_v : float or array_like
        Ejecta mass exterior to the layer (mass "depth") [g].
    M_n : float
        Characteristic mass of the neutron-rich outer layer [g].
    Y_e : float, optional
        Electron fraction of the outer layers (default 0.2).

    Returns
    -------
    float or ndarray
        r-process mass fraction X_r,v.

    Notes
    -----
    Only the *reduction* of the r-process fraction is modelled; the heating
    from free-neutron beta-decay itself (Metzger Eqs. 26, 28) is not
    included.
    """
    X_n = (2 / np.pi) * (1 - Y_e) * np.arctan(M_n / M_v)
    return 1 - X_n


def lattimer_schutz_moment_of_inertia(M_ns):
    r"""Neutron-star moment of inertia, I = 1.3e45 (M_ns / 1.4 M_sun)^(3/2) g cm^2.

    Approximation used by Metzger (2019) after Lattimer & Schutz (2005).

    Parameters
    ----------
    M_ns : float
        Neutron-star mass [g].

    Returns
    -------
    float
        Moment of inertia [g cm^2].
    """
    return 1.3e45 * (M_ns / (1.4 * M_SUN))**(3. / 2.)


@dataclass(frozen=True)
class Magnetar:
    r"""Millisecond-magnetar central engine (magnetic-dipole spin-down).

    The remnant is a uniformly rotating neutron star of mass ``M_ns`` and
    radius ``R_ns`` with initial spin period ``P0`` and surface dipole field
    ``B``.  Its rotational energy is

    .. math:: E_{\rm rot} = \tfrac12 I \Omega_0^2,\qquad \Omega_0 = 2\pi/P_0,

    and it spins down on the characteristic time (vacuum magnetic dipole;
    e.g. Zhang & Meszaros 2001)

    .. math:: t_{\rm sd} = \frac{3 I c^3}{B^2 R_{\rm ns}^6 \Omega_0^2},

    giving the spin-down luminosity

    .. math::

        L_{\rm sd}(t) = \frac{E_{\rm rot}}{t_{\rm sd}}
        \left(1 + \frac{t}{t_{\rm sd}}\right)^{-2}.

    The remnant is assumed indefinitely stable (t_collapse -> infinity).

    Parameters
    ----------
    B : float
        Surface dipole magnetic field [G].
    P0 : float
        Initial spin period [s].
    M_ns : float
        Remnant mass [g] (default 2.3 M_sun, as in Metzger 2019).
    R_ns : float
        Remnant radius [cm] (default 10 km).
    I : float, optional
        Moment of inertia [g cm^2].  If omitted, the uniform-sphere value
        ``0.4 M_ns R_ns^2`` is used (dissertation default).  Pass
        :func:`lattimer_schutz_moment_of_inertia` for the Lattimer & Schutz
        (2005) value.

    Examples
    --------
    >>> mag = Magnetar(B=1e15)
    >>> round(mag.spin_down_time)          # seconds
    1836
    """

    B: float = 1e15
    P0: float = 0.7e-3
    M_ns: float = 2.3 * M_SUN
    R_ns: float = 1e6
    I: Optional[float] = None

    @property
    def moment_of_inertia(self) -> float:
        """Moment of inertia I [g cm^2]."""
        if self.I is not None:
            return self.I
        return 0.4 * self.M_ns * self.R_ns**2

    @property
    def omega0(self) -> float:
        """Initial angular frequency Omega_0 = 2 pi / P0 [rad s^-1]."""
        return 2 * np.pi / self.P0

    @property
    def rotational_energy(self) -> float:
        """Initial rotational energy E_rot = I Omega_0^2 / 2 [erg]."""
        return 0.5 * self.moment_of_inertia * self.omega0**2

    @property
    def spin_down_time(self) -> float:
        """Spin-down time t_sd = 3 I c^3 P0^2 / (B^2 R^6 (2 pi)^2) [s]."""
        return ((3. * self.moment_of_inertia * C**3 * self.P0**2)
                / (self.B**2 * self.R_ns**6 * (2. * np.pi)**2))

    @property
    def initial_spin_down_luminosity(self) -> float:
        """Initial spin-down luminosity L_sd(0) = E_rot / t_sd [erg s^-1]."""
        return self.rotational_energy / self.spin_down_time

    def spin_down_luminosity(self, t):
        """Spin-down luminosity L_sd(t) [erg s^-1].

        Parameters
        ----------
        t : float or array_like
            Time since merger [s].
        """
        return self.initial_spin_down_luminosity / (1 + t / self.spin_down_time)**2

    def thermalisation_efficiency(self, t):
        r"""Fraction of the spin-down power thermalised in the ejecta.

        .. math:: \eta(t) = \min\left[1, (t_{\rm sd}/t)^{1/2}\right],

        i.e. complete thermalisation while the engine is active
        (t < t_sd) and a t^-1/2 decline thereafter (the prescription
        adopted in the dissertation, after Wang et al. 2015).  This is
        simpler than the pair-cascade suppression factor of Metzger (2019,
        Eqs. 39-40).

        Parameters
        ----------
        t : float or array_like
            Time since merger [s].

        Returns
        -------
        float or ndarray
            Thermalisation efficiency in [0, 1].
        """
        if np.ndim(t) == 0:
            if t <= 0:
                return 1.0
            ratio = self.spin_down_time / t
            return min(1.0, ratio**0.5)
        t = np.asarray(t, dtype=float)
        with np.errstate(divide="ignore"):
            ratio = self.spin_down_time / t
        return np.where(t <= 0, 1.0, np.minimum(1.0, ratio**0.5))

    def heating_rate(self, t):
        """Thermalised magnetar heating rate eta(t) L_sd(t) [erg s^-1].

        Parameters
        ----------
        t : float or array_like
            Time since merger [s].
        """
        return self.thermalisation_efficiency(t) * self.spin_down_luminosity(t)
