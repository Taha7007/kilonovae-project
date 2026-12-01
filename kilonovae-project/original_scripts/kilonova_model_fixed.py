#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kilonova model — corrected version (r-process only vs magnetar-boosted).

Version of the multi-shell Metzger (2019) toy model produced in April 2026
while debugging the absence of a light-curve decline at late times.  It
runs the model twice for a lanthanide-rich ejecta (kappa = 20 cm^2/g,
M = 1e-2 M_sun, v = 0.1-0.3c) -- once with r-process heating only and once
with an additional millisecond-magnetar engine (B = 1e15 G, P0 = 0.7 ms) --
and plots (i) six-band AB-magnitude light curves at 100 Mpc side by side and
(ii) the two bolometric light curves, out to 100 days.

Key fixes vs original:
  1. tau formula: was missing parentheses → M_v*kappa/(4*pi*R^2) not (M_v*kappa/4)*pi*R^2
  2. Photosphere: now computed globally after all shells are summed, not per-shell
  3. L_tot: returned as a fresh array, not mutated global state
  4. eta (pair-suppression): was inverted; should be 1 at t << t_sd, dropping at t >> t_sd

These fixes were subsequently merged into ``kilonova_model.py``.  This
version differs from that script in its parameters only:

* moment of inertia I_LS = 1.3e45 (M_ns / 1.4 M_sun)^(3/2) g cm^2
  (Lattimer & Schutz 2005) instead of 0.4 M_ns R^2;
* free-neutron mass scale M_n = 1e-2 M_sun (equal to the ejecta mass)
  instead of 1e-2 M, so the r-process fraction X_r is lower;
* time grid extended to 100 days.

(The ``+ 1e-30`` and ``+ 1e-40`` guards below change no result at double
precision for t > 0.)

Changes from the dissertation version: docstrings added; figures saved to
``figures/original/`` instead of ``/mnt/user-data/outputs/``.  The numerical
code is unchanged.  Maintained equivalent: ``scripts/04_rprocess_vs_magnetar.py``.

All quantities are in cgs units.
"""

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Figures are written to <repo>/figures/original/ (was /mnt/user-data/outputs/).
FIG_DIR = Path(__file__).resolve().parents[1] / "figures" / "original"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants (cgs) ──────────────────────────────────────────────────────────
M_sun      = 1.98892e33
c          = 2.99792458e10
k_B        = 1.380658e-16
h_planck   = 6.6260755e-27
sigma_sb   = 2.*np.pi**5 * k_B**4 / (15.*c**2 * h_planck**3)
km         = 1e5
day        = 24*60*60
Mpc        = 3.0857e24          # cm

# Photometric band frequencies
nu_R = 4.56e14
nu_K = 1.37e14
nu_U = 8.2e14
nu_V = 5.44e14
nu_J = 2.4e14
nu_I = 3.72e14

# ── Simulation parameters ────────────────────────────────────────────────────
N          = 100
t_steps    = 2000
M          = 1e-2 * M_sun
beta_pow   = 3
v_0        = 0.1 * c
v_max      = 0.3 * c
kappa      = 20.0          # cm^2 g^-1  (red kilonova)
DL         = 100 * Mpc
total_time = 100 * day

t        = np.concatenate([[0], np.geomspace(1e-6*day, total_time, t_steps-1)])
v_values = np.linspace(v_0, v_max, N)
dv       = v_values[1] - v_values[0]
R_0      = 1e6             # cm  (initial merger radius ~10 km)

# ── r-process heating parameters ─────────────────────────────────────────────
t_0rp        = 1.3         # s
sigma_rp     = 0.11        # s
epsilon_thv  = 0.5
M_n          = 1e-2 * M_sun

# ── Magnetar parameters ───────────────────────────────────────────────────────
B      = 1e15              # G
P_0    = 0.7e-3            # s
R_ns   = 1e6               # cm  (NS radius)
M_ns   = 2.3 * M_sun
I_LS   = 1.3e45 * (M_ns / (1.4*M_sun))**(3./2.)   # g cm^2

omega  = 2.*np.pi / P_0
E_rot  = 0.5 * I_LS * omega**2
mu     = B * R_ns**3
t_sd   = (3.*I_LS*c**3*P_0**2) / (B**2 * R_ns**6 * (2.*np.pi)**2)
L_sd_0 = E_rot / t_sd

print(f"Spin-down timescale t_sd = {t_sd:.2e} s  = {t_sd/day:.2f} days")
print(f"Peak spin-down luminosity = {L_sd_0:.2e} erg/s")

# ── Helper functions ──────────────────────────────────────────────────────────
def t_dv(M_v, R_v, kap):
    """Diffusion timescale through shell of cumulative mass M_v."""
    return (M_v**(4./3.) * kap) / (4.*np.pi * M**(1./3.) * R_v * c)

def t_lc(R_v):
    """Light-crossing time R_v / c [s]."""
    return R_v / c

def e_th_f(t):
    """Barnes+2016 thermalization efficiency."""
    a, b, d = 0.56, 0.17, 0.74
    t_day = t / day
    return 0.36 * (np.exp(-a*t_day) +
                   np.log(1. + 2.*b*t_day**d) / (2.*b*t_day**d + 1e-30))

def e_r_early(t):
    """Early-time (t < 1 s) specific r-process heating rate [erg/s/g]
    (Korobkin et al. 2012; Metzger 2019 Eq. 22)."""
    e_th = e_th_f(t)
    return 4e18 * e_th * epsilon_thv * (
        0.5 - np.pi**-1 * np.arctan((t - t_0rp) / sigma_rp))**1.3

def e_r_late(t):
    """Late-time (t >= 1 s) specific r-process heating rate
    2e10 eps_th (t / 1 day)^-1.3 erg/s/g (Metzger 2019 Eq. 23)."""
    e_th = e_th_f(t)
    return 2e10 * e_th * (t / day)**(-1.3)

def L_sd(t):
    """Magnetar spin-down luminosity (Eq. 36)."""
    return L_sd_0 / (1. + t/t_sd)**2

def eta_pair(t):
    """
    Pair-suppression factor (approximation to Eq. 39/40).
    = 1 at early times (t << t_sd), drops < 1 at late times.
    FIX: original code had condition t<0 (never true) → always returned ratio,
    which is > 1 at early times and < 1 at late — i.e. inverted.
    """
    if t <= 0.:
        return 1.
    ratio = t_sd / t          # large when t << t_sd
    return min(1.0, ratio**0.5)

def X_r(M_v):
    """r-process mass fraction 1 - X_n of the layer of mass depth M_v, with
    X_n = (2/pi)(1 - Y_e) arctan(M_n / M_v) (Metzger 2019 Eq. 27)."""
    Y_e   = 0.2
    X_n   = (2./np.pi) * (1. - Y_e) * np.arctan(M_n / (M_v + 1e-40))
    return 1. - X_n

# ── Main model ────────────────────────────────────────────────────────────────
def Kilonova_model(N, t_steps, M, v_0, v_max, kappa, total_time, magnetar=False):
    """Integrate the multi-shell kilonova model (implicit Euler in time).

    Parameters
    ----------
    N, t_steps : int
        Number of layers and of time steps (global grid ``t``).
    M : float
        Total ejecta mass [g].
    v_0, v_max : float
        Minimum and maximum layer velocities [cm/s].
    kappa : float
        Grey opacity [cm^2/g].
    total_time : float
        Final time [s].
    magnetar : bool, optional
        Include the magnetar heating eta_pair(t) L_sd(t) dM_v / M.

    Returns
    -------
    L_tot : ndarray
        Total bolometric luminosity [erg/s] at each time step.
    R_ph : ndarray
        Photospheric radius [cm] (layer with optical depth closest to 1).
    """
    L_tot = np.zeros(t_steps)
    # Store shell radii and optical depths for photosphere calculation
    all_tau = np.zeros((N, t_steps))   # [shell, time]
    all_Rv  = np.zeros((N, t_steps))

    for i in range(N):
        v    = v_values[i]
        M_v  = M * (v / v_0)**(-beta_pow)                 # cumulative mass
        dMv  = dv * M * beta_pow / v_0 * (v / v_0)**(-beta_pow - 1)  # shell mass
        X_rv = X_r(M_v)

        dE   = [0.5 * dMv * v**2]                         # initial KE
        R_v  = [R_0]

        tdv  = t_dv(M_v, R_0, kappa)
        tlc  = t_lc(R_0)
        L_v  = [dE[0] / (tdv + tlc)]

        # FIX 1: correct tau formula (operator precedence)
        tau  = [M_v * kappa / (4.*np.pi * R_0**2)]

        L_tot[0]     += L_v[0]
        all_tau[i, 0] = tau[0]
        all_Rv [i, 0] = R_0

        for j in range(1, t_steps):
            dt = t[j] - t[j-1]
            R_new = R_v[j-1] + dt * v
            R_v.append(R_new)

            tdv = t_dv(M_v, R_new, kappa)
            tlc = t_lc(R_new)
            L_part = 1. / (tlc + tdv)

            # r-process heating rate
            e_r_dot = e_r_early(t[j]) if t[j] < 1. else e_r_late(t[j])
            Q_rv    = dMv * X_rv * e_r_dot

            # Magnetar heating
            if magnetar:
                Q_rv += eta_pair(t[j]) * L_sd(t[j]) * (dMv / M)

            # Implicit energy update
            dE_new = (dE[j-1] + Q_rv*dt) / (1. + v*dt/R_new + dt*L_part)
            dE.append(dE_new)
            L_v.append(dE_new * L_part)
            L_tot[j] += L_v[j]

            # FIX 1 (again): correct tau
            tau_new = M_v * kappa / (4.*np.pi * R_new**2)
            tau.append(tau_new)
            all_tau[i, j] = tau_new
            all_Rv [i, j] = R_new

    # ── FIX 2: compute photosphere radius globally after all shells ──────────
    # R_ph is the radius of the shell whose cumulative tau is closest to 1
    R_ph = np.zeros(t_steps)
    for j in range(t_steps):
        best_i   = 0
        best_err = np.inf
        for i in range(N):
            err = (all_tau[i, j] - 1.)**2
            if err < best_err:
                best_err = err
                best_i   = i
        R_ph[j] = all_Rv[best_i, j]

    return L_tot, R_ph


# ── Run both cases ────────────────────────────────────────────────────────────
print("\nRunning r-process only model...")
L_rp,  R_ph_rp  = Kilonova_model(N, t_steps, M, v_0, v_max, kappa,
                                  total_time, magnetar=False)

print("Running magnetar-boosted model...")
L_mag, R_ph_mag = Kilonova_model(N, t_steps, M, v_0, v_max, kappa,
                                  total_time, magnetar=True)

# ── Effective temperature and flux ────────────────────────────────────────────
def fluxes(L_tot, R_ph):
    """AB magnitudes in the U, V, R, I, J, K bands of a blackbody photosphere
    (Metzger 2019 Eqs. 18-19) at distance DL; returns {band: magnitudes}."""
    T_eff = (np.array(L_tot) / (4.*np.pi*sigma_sb * R_ph**2))**0.25

    def F_nu(nu):
        return (2.*np.pi * h_planck * nu**3 * c**-2 * R_ph**2 /
                ((np.exp(h_planck*nu / (k_B*T_eff)) - 1.) * DL**2))

    def M_AB(nu):
        return -2.5 * np.log10(F_nu(nu) * 1e23 / 3631.)

    return {band: M_AB(nu) for band, nu in
            [('R', nu_R), ('K', nu_K), ('U', nu_U),
             ('I', nu_I), ('V', nu_V), ('J', nu_J)]}

mags_rp  = fluxes(L_rp,  R_ph_rp)
mags_mag = fluxes(L_mag, R_ph_mag)

# ── Plot ──────────────────────────────────────────────────────────────────────
colors = {'R': 'red', 'K': 'black', 'U': 'pink',
          'I': 'brown', 'V': 'green', 'J': 'maroon'}

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
t_days = t / day

for ax, mags, title in [(axes[0], mags_rp,  'r-process only'),
                         (axes[1], mags_mag, 'Magnetar-boosted')]:
    for band, mag in mags.items():
        ax.semilogx(t_days, mag, color=colors[band], label=band)
    ax.set_xlim(10**-1.5, 20)
    ax.set_ylim(10, 26)
    ax.invert_yaxis()
    ax.set_xlabel('Time (days)')
    ax.set_title(f'Kilonova AB magnitudes — {title}')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

axes[0].set_ylabel('AB Magnitude')
plt.tight_layout()
plt.savefig(FIG_DIR / 'kilonova_fixed.png', dpi=150)
plt.show()
print("Saved: kilonova_fixed.png")

# ── Bolometric luminosity comparison ─────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.loglog(t_days, L_rp,  'b-',  label='r-process only')
ax2.loglog(t_days, L_mag, 'r--', label='Magnetar-boosted')
ax2.set_xlim(0.01, 100)
ax2.set_xlabel('Time (days)')
ax2.set_ylabel('Luminosity (erg/s)')
ax2.set_title('Bolometric light curves')
ax2.legend()
ax2.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / 'kilonova_bolometric.png', dpi=150)
plt.show()
print("Saved: kilonova_bolometric.png")
