#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kilonova toy model: multi-band light curves for a single grey opacity.

Dissertation script implementing the one-dimensional, multi-shell
"unified toy model" of kilonova emission of Metzger (2019), Section 4
(Living Reviews in Relativity 23, 1; doi:10.1007/s41114-019-0024-0).

Physical picture
----------------
The merger ejecta (total mass ``M``) expand homologously.  They are divided
into ``N`` mass layers with velocities v0 <= v <= v_max, the mass moving
faster than v being M_v = M (v/v0)^-beta (Metzger Eq. 10).  Each layer
starts at R_0 = 10 km with thermal energy equal to its kinetic energy and
evolves according to the first law of thermodynamics (Metzger Eq. 14),

    d(dE_v)/dt = -(dE_v / R_v) dR_v/dt  -  L_v  +  Qdot_v,

i.e. adiabatic (PdV) cooling, radiative losses
L_v = dE_v / (t_d,v + t_lc,v) (Eq. 15) and heating Qdot_v.  The heating is
r-process radioactivity, Qdot_r,v = dM_v X_r,v edot_r(t) (Eqs. 21-23), with
the Barnes et al. (2016) thermalisation efficiency (Eq. 25), plus, when
``magnetar=True``, the thermalised spin-down power of a millisecond
magnetar.  The equation is integrated with a backward (implicit) Euler
step, which is unconditionally stable for the stiff loss terms.

The bolometric luminosity is the sum over layers.  The photosphere is the
layer whose optical depth tau_v = kappa M_v / (4 pi R_v^2) is closest to
one; with T_eff = (L / 4 pi sigma R_ph^2)^(1/4) the specific flux of a
blackbody photosphere at distance D_L gives AB magnitudes in the U, V, R,
I, J and K bands (Eqs. 18-19).

Running the script
------------------
``python original_scripts/kilonova_model.py`` integrates the model for the
opacity ``kappa`` set below (1 cm^2/g: lanthanide-free "blue" kilonova;
20 cm^2/g: lanthanide-rich "red" kilonova) and plots the six-band AB-magnitude
light curves at 100 Mpc followed by the bolometric light curve.

Original header: Created on Sun Mar 22 19:44:14 2026, @author: tahasham

Changes from the dissertation version: docstrings added; the docstring of
``Kilonova_model`` corrected to describe its actual return values.  The
numerical code is unchanged.  The maintained, parameterised equivalent is
``scripts/01_fiducial_lightcurves.py`` (using the ``kilonova`` package).

All quantities are in cgs units.
"""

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


L_tot,R_ph = Kilonova_model(N, t_steps, M, v_0, v_max, kappa, total_time)



T_eff = (L_tot / (4*np.pi*sigma_sb * R_ph**2)) **(1/4)


F_R =2*np.pi *h_planck * nu_R**3 * c**(-2) * R_ph**2 / (
    (np.exp(h_planck * nu_R / (k_B*T_eff)) -1)*DL**2)
F_K = 2*np.pi *h_planck * nu_K**3 * c**(-2) * R_ph**2 / (
    (np.exp(h_planck * nu_K / (k_B*T_eff)) -1)*DL**2)
F_U = 2*np.pi *h_planck * nu_U**3 * c**(-2) * R_ph**2 / (
    (np.exp(h_planck * nu_U / (k_B*T_eff)) -1)*DL**2)
F_I = 2*np.pi*h_planck * nu_I**3 * c**(-2) * R_ph**2 / (
    (np.exp(h_planck * nu_I / (k_B*T_eff)) -1)*DL**2)
F_V = 2*np.pi *h_planck * nu_V**3 * c**(-2) * R_ph**2 / (
    (np.exp(h_planck * nu_V / (k_B*T_eff)) -1)*DL**2)
F_J = 2*np.pi *h_planck * nu_J**3 * c**(-2) * R_ph**2 / (
    (np.exp(h_planck * nu_J / (k_B*T_eff)) -1)*DL**2)


M_AB_R = -2.5 * np.log10(F_R * 1e23/3631)
M_AB_K = -2.5 * np.log10(F_K * 1e23/3631)
M_AB_U = -2.5 * np.log10(F_U * 1e23/3631)
M_AB_I = -2.5 * np.log10(F_I * 1e23/3631)
M_AB_V = -2.5 * np.log10(F_V * 1e23/3631)
M_AB_J = -2.5 * np.log10(F_J * 1e23/3631)



# --- Figure setup ---
plt.style.use('seaborn-v0_8-whitegrid')  # clean professional base
fig, ax = plt.subplots(figsize=(8, 5))

# --- Time axis (convert to days for readability) ---
time_days = t / day

# --- Plot data (consistent log-x scaling) ---
ax.semilogx(time_days, M_AB_U, label='U', color='pink', lw=2)
ax.semilogx(time_days, M_AB_V, label='V', color='green', lw=2)
ax.semilogx(time_days, M_AB_R, label='R', color='red', lw=2)
ax.semilogx(time_days, M_AB_I, label='I', color='brown', lw=2)
ax.semilogx(time_days, M_AB_J, label='J', color='maroon', lw=2)
ax.semilogx(time_days, M_AB_K, label='K', color='black', lw=2)

# --- Axes limits ---
ax.set_xlim(1e-2, 100)
ax.set_ylim(26, 19)  # inverted magnitude axis

# --- Labels and title ---
ax.set_xlabel('Time since merger (days)', fontsize=15)
ax.set_ylabel('AB Magnitude', fontsize=15)
ax.set_title(f'Kilonova Light Curves Across Photometric Bands for opacity {kappa} $cm^2 g^{-1}$', fontsize=15)

# --- Grid styling (major + minor) ---
ax.grid(True, which='major', linestyle='-', alpha=0.3)
ax.grid(True, which='minor', linestyle='--', alpha=0.5)
ax.tick_params(axis='both', which='major', labelsize=18, length=6, width=1.5, direction='in')
ax.tick_params(axis='both',which='minor',labelsize=18,direction='in')
ax.minorticks_on()

# --- Legend ---
ax.legend(frameon=True, fontsize=10, loc='best')

# --- Layout ---
plt.tight_layout()

plt.show()


fig2, ax2 = plt.subplots(1,1)
ax2.semilogx(t/day,L_tot)
ax2.set_xlim(10**(-1.5),20)
