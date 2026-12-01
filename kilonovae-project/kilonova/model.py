r"""Multi-shell kilonova light-curve model (Metzger 2019, Sect. 4).

The ejecta are represented by ``n_shells`` concentric mass layers in
homologous expansion.  Each layer *v* has velocity v, "mass depth"
M_v (the ejecta mass moving faster than v) and shell mass dM_v:

.. math::

    M_v = M\,(v/v_0)^{-\beta}, \qquad
    \delta M_v = \beta M\,\frac{\Delta v}{v_0}\,(v/v_0)^{-\beta-1}
    \qquad (v_0 \le v \le v_{\max}).

The thermal energy dE_v of each layer obeys (Metzger Eq. 14)

.. math::

    \frac{d(\delta E_v)}{dt} = -\frac{\delta E_v}{R_v}\frac{dR_v}{dt}
    - L_v + \dot Q_v, \qquad
    L_v = \frac{\delta E_v}{t_{d,v} + t_{lc,v}},

with dR_v/dt = v (Eq. 13), the light-crossing time t_lc,v = R_v / c and the
photon diffusion time t_d,v.  The adiabatic (PdV) and radiative loss terms
are treated implicitly (backward Euler), the heating explicitly:

.. math::

    \delta E_v^{\,n+1} = \frac{\delta E_v^{\,n} + \dot Q_v^{\,n+1}\Delta t}
    {1 + v\Delta t / R_v^{\,n+1} + \Delta t/(t_{d,v} + t_{lc,v})^{n+1}}.

The bolometric luminosity is the sum of L_v over layers; the photosphere is
the layer whose optical depth tau_v = kappa M_v / (4 pi R_v^2) is closest
to unity.

This module is a vectorised (over shells) re-implementation of the
dissertation code: every arithmetic operation is performed in the same
order, so the results agree with the original loop-based script to machine
precision (see ``tests/test_regression.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .constants import C, DAY, M_SUN, SIGMA_SB
from .heating import Magnetar, r_process_mass_fraction, r_process_specific_heating

__all__ = [
    "KilonovaResult",
    "SingleZoneResult",
    "diffusion_time",
    "light_crossing_time",
    "run_kilonova_model",
    "run_single_zone_model",
    "time_grid",
]


def time_grid(t_max=20.0 * DAY, n_steps=2000, t_min=1e-6 * DAY):
    """Simulation time grid: t = 0 followed by geometric spacing.

    Logarithmic sampling resolves the rapidly evolving early phase (the
    first second of r-process heating and the first hours of expansion)
    while keeping the number of steps modest at late times.

    Parameters
    ----------
    t_max : float, optional
        Final time [s] (default 20 days).
    n_steps : int, optional
        Total number of grid points including t = 0 (default 2000).
    t_min : float, optional
        First non-zero time [s] (default 1e-6 day = 0.0864 s).

    Returns
    -------
    ndarray, shape (n_steps,)
        Times since merger [s].
    """
    return np.concatenate([[0], np.geomspace(t_min, t_max, n_steps - 1)])


def diffusion_time(M_v, R_v, kappa, M_ej):
    r"""Photon diffusion time out of the layer of mass depth M_v.

    .. math:: t_{d,v} = \frac{M_v^{4/3}\,\kappa}{4\pi M^{1/3} R_v c}.

    Parameters
    ----------
    M_v : float or ndarray
        Ejecta mass exterior to the layer [g].
    R_v : float or ndarray
        Radius of the layer [cm].
    kappa : float
        Grey opacity [cm^2 g^-1].
    M_ej : float
        Total ejecta mass M [g].

    Returns
    -------
    float or ndarray
        Diffusion time [s].

    Notes
    -----
    Metzger (2019) Eq. (11) gives t_d,v = 3 M_v kappa / (4 pi beta R_v c),
    which for beta = 3 and R_v = v t equals
    M_v^{4/3} kappa / (4 pi M^{1/3} v_0 t c).  The dissertation code uses
    the layer's own radius R_v in place of v_0 t; the two agree for the
    innermost layer (v = v_0) and the expression above is shorter by a factor
    v_0 / v for the faster outer layers.  It is retained here so that the
    published results are reproduced exactly.
    """
    return (M_v**(4 / 3) * kappa) / (4 * np.pi * M_ej**(1 / 3) * R_v * C)


def light_crossing_time(R_v):
    """Light-crossing time t_lc,v = R_v / c of a layer [s].

    This bounds the radiative loss time from below once the layer becomes
    optically thin (Metzger Eq. 15).
    """
    return R_v / C


@dataclass
class KilonovaResult:
    """Output of :func:`run_kilonova_model`.

    Attributes
    ----------
    t : ndarray, shape (n_t,)
        Time since merger [s].
    L_tot : ndarray, shape (n_t,)
        Bolometric luminosity summed over layers [erg s^-1].
    R_ph : ndarray, shape (n_t,)
        Photospheric radius (radius of the layer with tau_v closest to 1) [cm].
    v, M_v, dM_v : ndarray, shape (n_shells,)
        Layer velocities [cm s^-1], mass depths [g] and shell masses [g].
    R, tau, L_shells, E_shells : ndarray, shape (n_shells, n_t)
        Layer radii [cm], optical depths, luminosities [erg s^-1] and thermal
        energies [erg].
    Q_tot : ndarray, shape (n_t,)
        Total heating rate deposited in the ejecta [erg s^-1] (diagnostic).
    params : dict
        Input parameters of the run.
    """

    t: np.ndarray
    L_tot: np.ndarray
    R_ph: np.ndarray
    v: np.ndarray
    M_v: np.ndarray
    dM_v: np.ndarray
    R: np.ndarray
    tau: np.ndarray
    L_shells: np.ndarray
    E_shells: np.ndarray
    Q_tot: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def t_days(self) -> np.ndarray:
        """Time since merger [days]."""
        return self.t / DAY

    @property
    def T_eff(self) -> np.ndarray:
        """Effective temperature of the photosphere [K] (Metzger Eq. 18)."""
        return (self.L_tot / (4 * np.pi * SIGMA_SB * self.R_ph**2))**(1 / 4)

    def peak(self):
        """Time [days] and value [erg s^-1] of the bolometric maximum (t > 0)."""
        j = 1 + int(np.argmax(self.L_tot[1:]))
        return self.t_days[j], self.L_tot[j]


@dataclass
class SingleZoneResult:
    """Output of :func:`run_single_zone_model`.

    Attributes
    ----------
    t : ndarray
        Time since merger [s].
    L_tot : ndarray
        Bolometric luminosity [erg s^-1] (zero at t = 0 by construction).
    R_ph : ndarray
        Radius of the single layer, used as the photosphere [cm].
    params : dict
        Input parameters of the run.
    """

    t: np.ndarray
    L_tot: np.ndarray
    R_ph: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def t_days(self) -> np.ndarray:
        """Time since merger [days]."""
        return self.t / DAY

    @property
    def T_eff(self) -> np.ndarray:
        """Effective temperature [K], with T(t=0) set equal to T(t_1).

        L(t=0) = 0 in the single-zone integration, so the first point is
        copied from the second to avoid a zero temperature (as in the
        original script).
        """
        T = (self.L_tot / (4. * np.pi * SIGMA_SB * self.R_ph**2))**0.25
        T[0] = T[1]
        return T


def run_kilonova_model(
    M_ej: float = 1e-2 * M_SUN,
    kappa: float = 1.0,
    *,
    v0: float = 0.1 * C,
    v_max: float = 0.3 * C,
    beta: float = 3,
    n_shells: int = 100,
    n_steps: int = 2000,
    t_max: float = 20.0 * DAY,
    t_min: float = 1e-6 * DAY,
    R0: float = 1e6,
    magnetar: Optional[Magnetar] = None,
    M_n: Optional[float] = None,
    Y_e: float = 0.2,
    eps_th_v: float = 0.5,
    t0_rp: float = 1.3,
    sigma_rp: float = 0.11,
    t_switch: float = 1.0,
) -> KilonovaResult:
    r"""Integrate the multi-shell kilonova model.

    Parameters
    ----------
    M_ej : float, optional
        Total ejecta mass M [g] (default 1e-2 M_sun).
    kappa : float, optional
        Grey opacity [cm^2 g^-1].  Typical values (Tanaka et al. 2019;
        Metzger Eq. 20): ~1 for lanthanide-free "blue" ejecta, 3-5 for
        "purple" and 20-30 for lanthanide-rich "red" ejecta.
    v0, v_max : float, optional
        Minimum and maximum layer velocities [cm s^-1] (0.1c and 0.3c).
    beta : float, optional
        Power-law index of the velocity distribution (default 3).
    n_shells : int, optional
        Number of layers, linearly spaced in velocity (default 100).
    n_steps : int, optional
        Number of time-grid points (default 2000); see :func:`time_grid`.
    t_max, t_min : float, optional
        Last and first non-zero grid times [s] (20 d and 1e-6 d).
    R0 : float, optional
        Initial radius of all layers [cm] (10 km, the merger scale).
    magnetar : Magnetar, optional
        If given, add the thermalised spin-down power of this engine,
        shared between layers in proportion to their mass, dM_v / M.
    M_n : float, optional
        Mass scale of the neutron-rich outer layers [g]; defaults to
        1e-2 M_ej as in the dissertation.
    Y_e : float, optional
        Electron fraction used in the free-neutron fraction (0.2).
    eps_th_v, t0_rp, sigma_rp, t_switch : float, optional
        Parameters of :func:`kilonova.heating.r_process_specific_heating`.

    Returns
    -------
    KilonovaResult
        Time series of the bolometric luminosity, photospheric radius and
        the per-layer state.

    Notes
    -----
    Initial conditions (Metzger 2019, Sect. 4): every layer starts at
    R = R0 with thermal energy equal to its kinetic energy,
    dE_v(0) = dM_v v^2 / 2.  The ejecta are not accelerated by the
    injected energy (Metzger Eq. 17 is not integrated).

    Examples
    --------
    >>> from kilonova import run_kilonova_model, M_SUN
    >>> res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20)
    >>> t_peak_days, L_peak = res.peak()
    """
    if M_n is None:
        M_n = 1e-2 * M_ej

    t = time_grid(t_max, n_steps, t_min)
    n_t = t.size

    v = np.linspace(v0, v_max, n_shells)
    dv = v[1] - v[0]
    M_v = M_ej * (v / v0)**(-beta)                          # mass depth
    dM_v = dv * M_ej * beta / v0 * (v / v0)**(-beta - 1)    # shell mass
    X_r = r_process_mass_fraction(M_v, M_n, Y_e)

    R = np.empty((n_shells, n_t))
    E = np.empty((n_shells, n_t))
    L = np.empty((n_shells, n_t))
    tau = np.empty((n_shells, n_t))
    Q_tot = np.zeros(n_t)

    # Initial state: thermal energy equal to the kinetic energy of each layer.
    R[:, 0] = R0
    E[:, 0] = 0.5 * dM_v * v**2
    L[:, 0] = E[:, 0] / (diffusion_time(M_v, R0, kappa, M_ej) + light_crossing_time(R0))
    tau[:, 0] = M_v * kappa / (4. * np.pi * R0**2)

    for j in range(1, n_t):
        dt = t[j] - t[j - 1]
        R_new = R[:, j - 1] + dt * v                          # homologous expansion

        t_d = diffusion_time(M_v, R_new, kappa, M_ej)
        t_lc = light_crossing_time(R_new)
        L_part = 1. / (t_lc + t_d)                            # radiative loss rate

        e_r = r_process_specific_heating(t[j], eps_th_v=eps_th_v, t0=t0_rp,
                                         sigma=sigma_rp, t_switch=t_switch)
        Q = dM_v * X_r * e_r                                  # Metzger Eq. 21
        if magnetar is not None:
            Q = Q + (magnetar.thermalisation_efficiency(t[j])
                     * magnetar.spin_down_luminosity(t[j]) * (dM_v / M_ej))

        # Backward-Euler update of the thermal energy (Metzger Eq. 14).
        E_new = (E[:, j - 1] + Q * dt) / (1. + v * dt / R_new + dt * L_part)

        R[:, j] = R_new
        E[:, j] = E_new
        L[:, j] = E_new * L_part
        tau[:, j] = M_v * kappa / (4. * np.pi * R_new**2)
        Q_tot[j] = Q.sum()

    # Bolometric luminosity: sum over layers in the original shell order.
    L_tot = np.zeros(n_t)
    for i in range(n_shells):
        L_tot += L[i]

    # Photosphere: layer whose optical depth is closest to unity.
    i_ph = np.argmin((tau - 1.)**2, axis=0)
    R_ph = R[i_ph, np.arange(n_t)]

    params = dict(M_ej=M_ej, kappa=kappa, v0=v0, v_max=v_max, beta=beta,
                  n_shells=n_shells, n_steps=n_steps, t_max=t_max, t_min=t_min,
                  R0=R0, magnetar=magnetar, M_n=M_n, Y_e=Y_e, eps_th_v=eps_th_v,
                  t0_rp=t0_rp, sigma_rp=sigma_rp, t_switch=t_switch)
    return KilonovaResult(t=t, L_tot=L_tot, R_ph=R_ph, v=v, M_v=M_v, dM_v=dM_v,
                          R=R, tau=tau, L_shells=L, E_shells=E, Q_tot=Q_tot,
                          params=params)


def run_single_zone_model(
    M_ej: float = 1e-2 * M_SUN,
    kappa: float = 1.0,
    *,
    v0: float = 0.1 * C,
    n_steps: int = 2000,
    t_max: float = 20.0 * DAY,
    t_min: float = 1e-6 * DAY,
    R0: float = 1e6,
    eps_th_v: float = 0.5,
    t0_rp: float = 1.3,
    sigma_rp: float = 0.11,
    t_switch: float = 1.0,
) -> SingleZoneResult:
    r"""Single-zone (one-layer) limit of the toy model.

    All of the ejecta mass M is placed in one layer moving at v_0, with
    X_r = 1 (no free-neutron skin).  The energy equation and its implicit
    discretisation are identical to :func:`run_kilonova_model`; with
    M_v = M the diffusion time reduces to t_d = M kappa / (4 pi R c).

    This is the reference curve of ``kilonova_model_comparison.py``.  It is a
    one-zone simplification of the same scheme, not Metzger's published
    light curves; for those see ``scripts/02_metzger_fig9_comparison.py``.

    Parameters
    ----------
    M_ej, kappa, v0, n_steps, t_max, t_min, R0 : float, optional
        As in :func:`run_kilonova_model`.
    eps_th_v, t0_rp, sigma_rp, t_switch : float, optional
        Parameters of :func:`kilonova.heating.r_process_specific_heating`.

    Returns
    -------
    SingleZoneResult
        Luminosity and radius of the single layer.
    """
    t = time_grid(t_max, n_steps, t_min)
    n_t = t.size

    L = np.zeros(n_t)
    R_out = np.zeros(n_t)
    R_out[0] = R0

    M_v = M_ej
    dM_v = M_ej
    X_r = 1.0

    E = 0.5 * M_v * v0**2
    R = R0
    for j in range(1, n_t):
        dt = t[j] - t[j - 1]
        R += dt * v0
        R_out[j] = R

        t_d = diffusion_time(M_v, R, kappa, M_ej)
        t_lc = light_crossing_time(R)
        L_part = 1. / (t_lc + t_d)

        e_r = r_process_specific_heating(t[j], eps_th_v=eps_th_v, t0=t0_rp,
                                         sigma=sigma_rp, t_switch=t_switch)
        Q = dM_v * X_r * e_r

        E = (E + Q * dt) / (1. + v0 * dt / R + dt * L_part)
        L[j] = E * L_part

    params = dict(M_ej=M_ej, kappa=kappa, v0=v0, n_steps=n_steps, t_max=t_max,
                  t_min=t_min, R0=R0, eps_th_v=eps_th_v, t0_rp=t0_rp,
                  sigma_rp=sigma_rp, t_switch=t_switch)
    return SingleZoneResult(t=t, L_tot=L, R_ph=R_out, params=params)
