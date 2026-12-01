#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model validation: this work vs. the digitised light curves of Metzger (2019) Fig. 9.

Runs the multi-shell toy model of ``kilonova_model.py`` (identical model code,
reproduced below) for the two cases shown in Fig. 9 of Metzger (2019) --
a lanthanide-free "blue" kilonova (kappa = 1 cm^2/g, right panel of Fig. 9)
and a lanthanide-rich "red" kilonova (kappa = 20 cm^2/g, left panel), both
with M = 1e-2 M_sun, v0 = 0.1c, beta = 3 at 100 Mpc and r-process heating
only -- and plots the U, V, R, I, J, K AB-magnitude light curves side by
side, with this work as solid lines and Metzger's curves as dashed lines.

Data
----
Metzger's curves are read from digitised CSV files (one per band and panel:
``Blue_Uband.csv`` ... ``Red_Kband.csv``) with columns ``x`` (days since
merger) and `` y`` (AB magnitude; note the leading space in the header of
the WebPlotDigitizer export).  No J-band curve was digitised for the blue
panel.  The files are not redistributed; place them in
``data/metzger2019_fig9/`` (see ``data/README.md``).

Changes from the dissertation version: docstrings added; the CSV files are
read from ``data/metzger2019_fig9/`` instead of the working directory, and
the figure is also saved to ``figures/original/``.  The numerical code is
unchanged.  Maintained equivalent: ``scripts/02_metzger_fig9_comparison.py``.

All quantities are in cgs units.
"""

from pathlib import Path

METZ_DIR = Path(__file__).resolve().parents[1] / "data" / "metzger2019_fig9"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures" / "original"
FIG_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
#Constants in cgs units

M_sun = 1.98892e33 # Mass sun in g
c = 2.99792458e10   # speed of light in cm / s
k_B = 1.380658e-16 # Boltzmann's constant erg / K
h_planck = 6.6260755e-27 # Planck's constant erg s
sigma_sb = 2. * np.pi**5 * k_B**4 / (15. * c**2 * h_planck**3) # Stefan-Bolztmann constant
km = 1e5 # one kilometre
day = 24 * 60 * 60

nu_R = 4.56e14 # frequency associated with "R" (Hz)
nu_K = 1.37e14 # frequency associated with "K" (Hz)
nu_U = 8.2e14 # frequency associated with "U" (Hz)
nu_V = 5.44e14 # frequency associated with "V" (Hz)
nu_J = 2.4e14 #frequency associated with "J" (Hz)
nu_I = 3.72e14 #frequency associated with "I (Hz)
Mpc = 3.0857e18 * 1e6 # one megaparsec

#Setting up the simulation

N = 100 #number of shells
t_steps = 2000#number of time steps
M = 1e-2*M_sun #Ejecta mass
beta = 3 #power scaling for mass distribution
v_0 = 0.1*c # minumum velocity
v_max = 0.3*c #maximum velocity
kappa = 1#opacity term (20-red)(1-blue)
DL = 100*Mpc
total_time = 20*day

t = np.concatenate([[0], np.geomspace(1e-6*day,total_time,t_steps-1)])#log space for time
#t = np.geomspace(1e-6 * day, 20*day,t_steps)
v_values = np.linspace(v_0, v_max,N) #velocity values for each shell
dv = v_values[1]-v_values[0]
R_0 = 1e6




#r-process terms
t_0rp = 1.3
sigma_rp = 0.11
epsilon_thv = 0.5
M_n = 1e-2* M

#Magetar heating
B = 10**16
P_0 = 0.7e-3
mu = B*R_0**3
omega = 2*np.pi / P_0
M_ns = 2.3 * M_sun

I = (0.4 * M_ns * R_0**2)

I_ls = 1.3e45 *(M_ns/(1.4*M_sun))**(3/2)

E_rot  = 0.5* I * omega**2
t_sd = (3. * I * c**3 * P_0**2) / (B**2 * R_0**6 * (2.*np.pi)**2)

L_sd_0 = E_rot/t_sd


#Relevant equations (Functions)
def t_dv(M_v,R_v,kappa):
    """Photon diffusion time out of the layer of mass depth M_v [s].

    t_d,v = M_v^(4/3) kappa / (4 pi M^(1/3) R_v c), cf. Metzger (2019)
    Eq. (11), with M the total ejecta mass (module global).

    Parameters
    ----------
    M_v : float
        Ejecta mass exterior to (moving faster than) the layer [g].
    R_v : float
        Current radius of the layer [cm].
    kappa : float
        Grey opacity [cm^2 g^-1].
    """
    return (M_v**(4/3) * kappa)/(4*np.pi*M**(1/3)* R_v * c)
def t_lc(R_v):
    """Light-crossing time R_v / c of a layer of radius R_v [s]."""
    return R_v/c
def L(dE,t_dv,t_lc):
    """Radiative luminosity of a layer, L_v = dE / (t_d,v + t_lc,v) [erg/s]
    (Metzger Eq. 15).  Helper kept for reference; the main loop inlines it."""
    return dE / (t_dv + t_lc)
def ddE(dE,R_v,v,L_v,Q):
    """Right-hand side of the layer energy equation (Metzger Eq. 14) [erg/s]:
    adiabatic loss -dE v / R_v, radiative loss -L_v and heating +Q.
    Helper kept for reference; the main loop uses an implicit update."""
    return -(dE/R_v)*v - L_v +Q
def Q_dot(dMv,X_rv,e_rv):
    """r-process heating rate of a layer, dM_v X_r,v edot_r [erg/s]
    (Metzger Eq. 21).  Helper kept for reference."""
    return dMv*X_rv*e_rv
def e_th_f(t):
    """Thermalisation efficiency of r-process decay products.

    Barnes et al. (2016) fit, Metzger (2019) Eq. (25):
    eps_th = 0.36 [exp(-a t_d) + ln(1 + 2 b t_d^c) / (2 b t_d^c)],
    with t_d = t / 1 day and (a, b, c) = (0.56, 0.17, 0.74).

    Parameters
    ----------
    t : float
        Time since merger [s].
    """
    a = 0.56
    b = 0.17
    c = 0.74
    t_day = t/day
    return 0.36* (np.exp(-a*t_day) + (np.log(1 + (2*b*t_day**(c))))/(2*b*t_day**c))
def e_r_early(t):
    """Early-time specific r-process heating rate [erg/s/g].

    Korobkin et al. (2012) fit, Metzger (2019) Eq. (22):
    edot_r = 4e18 eps_th eps_th,v [1/2 - arctan((t - t0)/sigma) / pi]^1.3,
    with t0 = 1.3 s and sigma = 0.11 s; roughly constant while neutrons are
    captured during the first second.  Used for t < 1 s.

    Parameters
    ----------
    t : float
        Time since merger [s].
    """
    e_th = e_th_f(t)
    return 4e18 * e_th*epsilon_thv *(0.5 - np.pi**-1 *np.arctan( (t-t_0rp) / sigma_rp ))**1.3
def e_r_late(t):
    """Late-time specific r-process heating rate [erg/s/g].

    Power-law decay of a large ensemble of nuclei, Metzger (2019) Eq. (23):
    edot_r = 2e10 eps_th (t / 1 day)^-1.3.  Used for t >= 1 s.

    Parameters
    ----------
    t : float
        Time since merger [s].
    """
    e_th = e_th_f(t)
    return 2e10 * e_th *(t/day)**(-1.3)
def eta(t):
    """Thermalisation efficiency of the magnetar spin-down power.

    eta(t) = min[1, (t_sd / t)^(1/2)]: complete thermalisation while the
    engine is active, declining as t^(-1/2) after the spin-down time.
    (The ``t < 0`` branch is never reached since the model is only
    evaluated at t > 0.)

    Parameters
    ----------
    t : float
        Time since merger [s].
    """
    if t<0:
        return 1
    ratio = t_sd / t
    return min(1.0, ratio**0.5)


def L_sd(t):
    """Magnetar spin-down luminosity [erg/s].

    L_sd(t) = (E_rot / t_sd) / (1 + t / t_sd)^2, with
    E_rot = I Omega_0^2 / 2 and the vacuum-dipole spin-down time
    t_sd = 3 I c^3 P_0^2 / (B^2 R^6 (2 pi)^2) (module globals).

    Parameters
    ----------
    t : float
        Time since merger [s].
    """
    t_life_t = t/t_sd
    return L_sd_0 / (1+t_life_t)**2

def X_r(M_v):
    """r-process mass fraction of the layer of mass depth M_v.

    X_r = 1 - X_n with the free-neutron fraction
    X_n = (2/pi)(1 - Y_e) arctan(M_n / M_v) (Metzger Eq. 27), Y_e = 0.2:
    X_r -> 1 deep in the ejecta and -> Y_e in the outermost layers.

    Parameters
    ----------
    M_v : float
        Ejecta mass exterior to the layer [g].
    """
    Y_e = 0.2
    X_n = (2/np.pi) * (1-Y_e) *np.arctan(M_n/M_v)
    return 1-X_n


def Kilonova_model(N, t_steps, M, v_0, v_max, kappa, total_time, magnetar=False):
    """Integrate the multi-shell kilonova model.

    Each of the ``N`` layers is evolved over the module-level time grid
    ``t`` with the implicit update

        dE^{n+1} = (dE^n + Q dt) / (1 + v dt / R^{n+1} + dt / (t_lc + t_d)),

    after which the layer luminosities are summed and the photosphere is
    located.

    Parameters
    ----------
    N : int
        Number of layers.
    t_steps : int
        Number of time steps (length of the global grid ``t``).
    M : float
        Total ejecta mass [g].
    v_0, v_max : float
        Minimum and maximum layer velocities [cm/s].
    kappa : float
        Grey opacity [cm^2/g].
    total_time : float
        Final time [s] (the grid itself is the global ``t``).
    magnetar : bool, optional
        If True, add the magnetar heating eta(t) L_sd(t) dM_v / M.

    Returns
    -------
    L_tot : ndarray
        Total bolometric luminosity [erg/s] at each time step.
    R_ph : ndarray
        Photospheric radius [cm]: radius of the layer whose optical depth is
        closest to unity at each time step.
    """


    L_tot = np.zeros(t_steps)
    # Store shell radii and optical depths for photosphere calculation
    all_tau = np.zeros((N, t_steps))   # [shell, time]
    all_Rv  = np.zeros((N, t_steps))

    for i in range(N):
        v    = v_values[i]
        M_v  = M * (v / v_0)**(-beta)                 # cumulative mass
        dMv  = dv * M * beta/ v_0 * (v / v_0)**(-beta - 1)  # shell mass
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
                Q_rv += eta(t[j]) * L_sd(t[j]) * (dMv / M)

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


import pandas as pd
from matplotlib.lines import Line2D

# ── Load Metzger CSV data ─────────────────────────────────────────────────────
# Blue (κ = 1): U V R I K  (no J available)
metz_blue = {
    'U': pd.read_csv(METZ_DIR / 'Blue_Uband.csv').sort_values('x'),
    'V': pd.read_csv(METZ_DIR / 'Blue_Vband.csv').sort_values('x'),
    'R': pd.read_csv(METZ_DIR / 'Blue_Rband.csv').sort_values('x'),
    'I': pd.read_csv(METZ_DIR / 'Blue_Iband.csv').sort_values('x'),
    'K': pd.read_csv(METZ_DIR / 'Blue_Kband.csv').sort_values('x'),
}

# Red (κ = 20): U V R I J K
metz_red = {
    'U': pd.read_csv(METZ_DIR / 'Red_Uband.csv').sort_values('x'),
    'V': pd.read_csv(METZ_DIR / 'Red_Vband.csv').sort_values('x'),
    'R': pd.read_csv(METZ_DIR / 'Red_Rband.csv').sort_values('x'),
    'I': pd.read_csv(METZ_DIR / 'Red_Iband.csv').sort_values('x'),
    'J': pd.read_csv(METZ_DIR / 'Red_Jband.csv').sort_values('x'),
    'K': pd.read_csv(METZ_DIR / 'Red_Kband.csv').sort_values('x'),
}

# ── Band colour map ───────────────────────────────────────────────────────────
band_colours = {
    'U': 'pink',
    'V': 'green',
    'R': 'red',
    'I': 'brown',
    'J': 'maroon',
    'K': 'black',
}

# ── Run your model for both opacities ────────────────────────────────────────
# κ = 1 (blue kilonova)
kappa = 1
L_tot, R_ph = Kilonova_model(N, t_steps, M, v_0, v_max, kappa, total_time)
T_eff = (L_tot / (4*np.pi*sigma_sb * R_ph**2))**0.25

def band_mag(nu):
    """AB magnitude at frequency ``nu`` of the blackbody photosphere of the
    most recent run (uses the globals R_ph and T_eff)."""
    F = 2*np.pi*h_planck*nu**3*c**-2*R_ph**2 / (
        (np.exp(h_planck*nu / (k_B*T_eff)) - 1) * DL**2)
    return -2.5 * np.log10(F * 1e23 / 3631)

my_blue = {
    'U': band_mag(nu_U), 'V': band_mag(nu_V), 'R': band_mag(nu_R),
    'I': band_mag(nu_I), 'J': band_mag(nu_J), 'K': band_mag(nu_K),
}

# κ = 20 (red kilonova)
kappa = 20
L_tot, R_ph = Kilonova_model(N, t_steps, M, v_0, v_max, kappa, total_time)
T_eff = (L_tot / (4*np.pi*sigma_sb * R_ph**2))**0.25

my_red = {
    'U': band_mag(nu_U), 'V': band_mag(nu_V), 'R': band_mag(nu_R),
    'I': band_mag(nu_I), 'J': band_mag(nu_J), 'K': band_mag(nu_K),
}

time_days = t / day

# ── Figure ────────────────────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

def plot_panel(ax, my_mags, metz_data, kappa_val):
    """Draw one opacity panel: this work (solid) and Metzger (dashed)."""
    for band, col in band_colours.items():
        # This work — solid lines
        ax.semilogx(time_days, my_mags[band],
                    color=col, lw=2.0, ls='-', zorder=3)
        # Metzger (2019) — dashed scatter points from CSV
        if band in metz_data:
            df = metz_data[band]
            ax.semilogx(df['x'], df[' y'],
                        color=col, lw=1.5, ls='--', alpha=0.75, zorder=2)

    ax.set_xlim(0.05, 30)
    ax.set_ylim(26, 19)
    ax.set_xlabel('Time since merger (days)', fontsize=13)
    ax.set_title(rf'$\kappa = {kappa_val}\ \mathrm{{cm^2\,g^{{-1}}}}$', fontsize=13)
    ax.grid(True, which='major', ls='-',  alpha=0.3)
    ax.grid(True, which='minor', ls='--', alpha=0.4)
    ax.tick_params(axis='both', which='major', labelsize=11,
                   length=5, width=1.2, direction='in')
    ax.tick_params(axis='both', which='minor', length=3,
                   width=0.8, direction='in')
    ax.minorticks_on()

plot_panel(ax1, my_blue, metz_blue, kappa_val=1)
plot_panel(ax2, my_red,  metz_red,  kappa_val=20)

ax1.set_ylabel('AB Magnitude', fontsize=13)

# ── Legend ────────────────────────────────────────────────────────────────────
band_handles = [
    Line2D([], [], color=col, lw=2, label=band)
    for band, col in band_colours.items()
]
model_handles = [
    Line2D([], [], color='dimgrey', lw=2.0, ls='-',           label='This work'),
    Line2D([], [], color='dimgrey', lw=1.5, ls='--', alpha=0.75, label='Metzger (2019)'),
]

ax1.legend(handles=band_handles,  loc='lower left',  fontsize=10,
           title='Band',  title_fontsize=10, frameon=True, framealpha=0.85)
ax2.legend(handles=model_handles, loc='lower right', fontsize=10,
           title='Model', title_fontsize=10, frameon=True, framealpha=0.85)

fig.suptitle(
    'Kilonova Light Curves: This Work vs. Metzger (2019)\n'
    r'($M_\mathrm{ej} = 10^{-2}\ M_\odot,\ v_0 = 0.1c,\ D_L = 100\ \mathrm{Mpc}$)',
    fontsize=13, y=1.01
)

plt.tight_layout()
plt.savefig(FIG_DIR / 'metzger_fig9_comparison.png', dpi=200, bbox_inches='tight')
plt.show()
