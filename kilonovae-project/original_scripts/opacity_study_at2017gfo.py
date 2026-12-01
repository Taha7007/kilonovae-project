#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kilonova opacity parameter study:
  Red (κ=20), Blue (κ=1), Purple (κ=5), Mixed (Red + Blue)
  + AT2017gfo quasi-bolometric luminosity from DECam + Gemini photometry

Bolometric version of the grey-opacity study.  The multi-shell Metzger (2019)
toy model (M = 1e-2 M_sun, v = 0.1-0.3c, beta = 3) is run with r-process
heating only for kappa = 20, 1 and 5 cm^2/g (red, blue and purple
kilonovae); the "mixed" kilonova is the sum of the red and blue bolometric
luminosities.  The model light curves are compared with the
quasi-bolometric luminosity of AT2017gfo, the kilonova accompanying
GW170817, reconstructed from DECam (u, g, r, i, z, Y) and Gemini (H, Ks)
photometry:

1. epochs are measured from the GW170817 merger time, MJD 57982.529;
2. AB magnitudes are converted to F_nu = 3631 Jy x 10^(-m/2.5);
3. at each epoch the SED is integrated over frequency with the trapezium
   rule, L_qbol = 4 pi D_L^2 ∫ F_nu dnu, with D_L = 40 Mpc (NGC 4993);
4. photometric errors are propagated through the trapezium weights.

L_qbol covers only the observed u-Ks window and is therefore a lower limit
on the bolometric luminosity, increasingly so at late times.

(The magnetar parameters below are defined but not used: the model in this
script is r-process heated only.)

Data
----
``decam_photometry.csv`` and ``gemini_photometry.csv`` (columns ``mjd``,
``band``, ``mag``, ``dmag``) are not redistributed; place them in
``data/at2017gfo/`` (see ``data/README.md``).

Changes from the dissertation version: docstrings added; the photometry is
read from ``data/at2017gfo/`` and figures saved to ``figures/original/``
(the original paths pointed to a sandbox ``/mnt/user-data`` folder);
``np.trapz`` is called as ``np.trapezoid`` (NumPy >= 2.0 name, identical
result).  The numerical code is otherwise unchanged.  Maintained equivalent:
``scripts/07_opacity_study_bolometric.py``.

All quantities are in cgs units.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "at2017gfo"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures" / "original"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants (cgs) ──────────────────────────────────────────────────────────
M_sun    = 1.98892e33
c        = 2.99792458e10
k_B      = 1.380658e-16
h_planck = 6.6260755e-27
sigma_sb = 2.*np.pi**5 * k_B**4 / (15.*c**2 * h_planck**3)
day      = 86400.

nu_R = 4.56e14
nu_K = 1.37e14
nu_U = 8.20e14
nu_V = 5.44e14
nu_J = 2.40e14
nu_I = 3.72e14
Mpc  = 3.0857e24

# ── Simulation parameters ─────────────────────────────────────────────────────
N          = 100
t_steps    = 2000
M          = 1e-2 * M_sun
beta       = 3
v_0        = 0.1 * c
v_max      = 0.3 * c
DL         = 100. * Mpc
total_time = 20. * day

t        = np.concatenate([[0.], np.geomspace(1e-6*day, total_time, t_steps-1)])
v_values = np.linspace(v_0, v_max, N)
dv       = v_values[1] - v_values[0]
R_0      = 1e6

t_0rp       = 1.3
sigma_rp    = 0.11
epsilon_thv = 0.5
M_n         = 1e-2 * M

B    = 1e15
P_0  = 0.7e-3
M_ns = 2.3 * M_sun
I    = 0.4 * M_ns * R_0**2

omega  = 2.*np.pi / P_0
E_rot  = 0.5 * I * omega**2
t_sd   = (3.*I * c**3 * P_0**2) / (B**2 * R_0**6 * (2.*np.pi)**2)
L_sd_0 = E_rot / t_sd


# ── Physics helpers ───────────────────────────────────────────────────────────
def t_dv(M_v, R_v, kappa):
    """Photon diffusion time M_v^(4/3) kappa / (4 pi M^(1/3) R_v c) [s]
    (cf. Metzger 2019 Eq. 11)."""
    return (M_v**(4/3) * kappa) / (4.*np.pi * M**(1/3) * R_v * c)

def t_lc(R_v):
    """Light-crossing time R_v / c [s]."""
    return R_v / c

def e_th_f(tv):
    """Barnes et al. (2016) thermalisation efficiency (Metzger 2019 Eq. 25)."""
    a, b, cc = 0.56, 0.17, 0.74
    td = tv / day
    return 0.36 * (np.exp(-a*td) + np.log(1. + 2.*b*td**cc) / (2.*b*td**cc))

def e_r_early(tv):
    """Early-time (t < 1 s) specific r-process heating rate [erg/s/g]
    (Korobkin et al. 2012; Metzger 2019 Eq. 22)."""
    return 4e18 * e_th_f(tv) * epsilon_thv * (
        0.5 - np.pi**-1 * np.arctan((tv - t_0rp)/sigma_rp))**1.3

def e_r_late(tv):
    """Late-time specific r-process heating rate 2e10 eps_th (t/day)^-1.3
    erg/s/g (Metzger 2019 Eq. 23)."""
    return 2e10 * e_th_f(tv) * (tv/day)**(-1.3)

def X_r(M_v):
    """r-process mass fraction of a layer of mass depth M_v (Metzger 2019
    Eq. 27 with Y_e = 0.2)."""
    Y_e = 0.2
    X_n = (2./np.pi) * (1. - Y_e) * np.arctan(M_n / M_v)
    return 1. - X_n

def L_sd(tv):
    """Magnetar spin-down luminosity (unused in this script)."""
    return L_sd_0 / (1. + tv/t_sd)**2

def eta(tv):
    """Magnetar thermalisation efficiency (unused in this script)."""
    if tv <= 0.:
        return 1.
    return min(1., (t_sd/tv)**0.5)


# ── Core model ────────────────────────────────────────────────────────────────
def Kilonova_model(kappa):
    """Multi-shell model with r-process heating only.

    Parameters
    ----------
    kappa : float
        Grey opacity [cm^2/g].

    Returns
    -------
    L_tot : ndarray
        Bolometric luminosity [erg/s] on the global time grid ``t``.
    R_ph : ndarray
        Photospheric radius [cm].
    """
    L_tot   = np.zeros(t_steps)
    all_tau = np.zeros((N, t_steps))
    all_Rv  = np.zeros((N, t_steps))

    for i in range(N):
        v    = v_values[i]
        M_v  = M * (v/v_0)**(-beta)
        dMv  = dv * M * beta / v_0 * (v/v_0)**(-beta - 1)
        X_rv = X_r(M_v)

        dE  = [0.5 * dMv * v**2]
        R_v = [R_0]
        tdv = t_dv(M_v, R_0, kappa)
        tlc = t_lc(R_0)
        L_v = [dE[0] / (tdv + tlc)]
        tau = [M_v * kappa / (4.*np.pi * R_0**2)]

        L_tot[0]     += L_v[0]
        all_tau[i, 0] = tau[0]
        all_Rv [i, 0] = R_0

        for j in range(1, t_steps):
            dt    = t[j] - t[j-1]
            R_new = R_v[j-1] + dt * v
            R_v.append(R_new)

            tdv   = t_dv(M_v, R_new, kappa)
            tlc   = t_lc(R_new)
            L_prt = 1./(tlc + tdv)

            e_r_dot = e_r_early(t[j]) if t[j] < 1. else e_r_late(t[j])
            Q_rv    = dMv * X_rv * e_r_dot

            dE_new = (dE[j-1] + Q_rv*dt) / (1. + v*dt/R_new + dt*L_prt)
            dE.append(dE_new)
            L_v.append(dE_new * L_prt)
            L_tot[j] += L_v[j]

            tau_new = M_v * kappa / (4.*np.pi * R_new**2)
            tau.append(tau_new)
            all_tau[i, j] = tau_new
            all_Rv [i, j] = R_new

    R_ph = np.zeros(t_steps)
    for j in range(t_steps):
        errs    = (all_tau[:, j] - 1.)**2
        R_ph[j] = all_Rv[errs.argmin(), j]

    return L_tot, R_ph


def compute_magnitudes(L_tot, R_ph):
    """AB magnitudes {band: array} of a blackbody photosphere at DL."""
    T_eff = (L_tot / (4.*np.pi * sigma_sb * R_ph**2))**0.25

    def flux(nu):
        return (2.*np.pi * h_planck * nu**3 / c**2 * R_ph**2
                / ((np.exp(h_planck*nu / (k_B*T_eff)) - 1.) * DL**2))

    def mag(nu):
        F = flux(nu)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(F > 0, -2.5*np.log10(F * 1e23 / 3631.), np.nan)

    return {
        'U': mag(nu_U), 'V': mag(nu_V), 'R': mag(nu_R),
        'I': mag(nu_I), 'J': mag(nu_J), 'K': mag(nu_K),
    }


def flux_array(L_tot, R_ph, nu):
    """Specific flux F_nu [erg/s/cm^2/Hz] of a blackbody photosphere at DL."""
    T_eff = (L_tot / (4.*np.pi * sigma_sb * R_ph**2))**0.25
    return (2.*np.pi * h_planck * nu**3 / c**2 * R_ph**2
            / ((np.exp(h_planck*nu / (k_B*T_eff)) - 1.) * DL**2))


# ── AT2017gfo quasi-bolometric luminosity ─────────────────────────────────────
# Filter central wavelengths [nm] and frequencies [Hz]
# Sources: Bessell & Murphy 2012, Tonry et al. 2012 (DECam), 2MASS
BAND_NU = {
    'u':  c / (354e-7),   # 354 nm
    'g':  c / (476e-7),   # 476 nm
    'r':  c / (628e-7),   # 628 nm
    'i':  c / (762e-7),   # 762 nm
    'z':  c / (905e-7),   # 905 nm
    'Y':  c / (1020e-7),  # 1020 nm
    'H':  c / (1635e-7),  # 1635 nm
    'Ks': c / (2160e-7),  # 2160 nm
}

# GW170817 / AT2017gfo parameters
MJD_MERGER = 57982.529          # GW170817 trigger (MJD)
DL_AT2017  = 40.0 * Mpc        # Luminosity distance to NGC 4993

def load_at2017gfo(decam_path, gemini_path):
    """
    Load DECam + Gemini photometry, convert to F_ν [Jy], compute
    quasi-bolometric luminosity per epoch via trapezoidal integration
    over the available band SEDs.

    Returns
    -------
    t_days : array  –  days since merger
    L_qbol : array  –  quasi-bolometric luminosity (erg/s)
    L_err  : array  –  propagated 1-sigma uncertainty (erg/s)
    """
    decam  = pd.read_csv(decam_path)
    gemini = pd.read_csv(gemini_path)

    # Unify columns (Gemini has no zpt; mags already on AB scale via 2MASS→AB)
    decam['t_day']  = decam['mjd']  - MJD_MERGER
    gemini['t_day'] = gemini['mjd'] - MJD_MERGER

    # Convert AB mag → F_ν [Jy]  (F_ν = 3631 × 10^{-m/2.5} Jy)
    JY_ZERO = 3631.0
    for df in (decam, gemini):
        df['fnu_jy']  = JY_ZERO * 10.**(-df['mag'] / 2.5)
        df['fnu_err'] = df['fnu_jy'] * (np.log(10.) / 2.5) * df['dmag']

    # Combine into one table, map to BAND_NU
    all_data = pd.concat([decam[['t_day','band','fnu_jy','fnu_err']],
                          gemini[['t_day','band','fnu_jy','fnu_err']]],
                         ignore_index=True)

    all_data = all_data[all_data['band'].isin(BAND_NU)].copy()
    all_data['nu'] = all_data['band'].map(BAND_NU)

    # Round epochs to nearest 0.05 day to group same-night obs
    all_data['epoch'] = (all_data['t_day'] / 0.05).round() * 0.05

    results = []
    for epoch, grp in all_data.groupby('epoch'):
        grp = grp.sort_values('nu')          # sort by frequency ascending
        if len(grp) < 2:
            continue                          # need at least 2 bands to integrate

        nu_arr  = grp['nu'].values
        fnu_arr = grp['fnu_jy'].values * 1e-23   # Jy → erg/s/Hz/cm²
        err_arr = grp['fnu_err'].values * 1e-23

        # Quasi-bolometric: L_qbol = 4π D_L² × ∫ F_ν dν  (trapz in ν)
        L = 4. * np.pi * DL_AT2017**2 * np.trapezoid(fnu_arr, nu_arr)

        # Error: propagate via trapz weights
        dnu = np.diff(nu_arr)
        w   = np.zeros_like(nu_arr)
        w[0]    += 0.5 * dnu[0]
        w[-1]   += 0.5 * dnu[-1]
        for k in range(1, len(dnu)):
            w[k] += 0.5 * (dnu[k-1] + dnu[k])
        L_err = 4. * np.pi * DL_AT2017**2 * np.sqrt(np.sum((w * err_arr)**2))

        results.append((epoch, L, L_err))

    results = np.array(results)
    return results[:,0], results[:,1], results[:,2]


# ── Run simulations ───────────────────────────────────────────────────────────
print("Running Red    kilonova (κ = 20) …")
L_red,  R_red  = Kilonova_model(kappa=20)

print("Running Blue   kilonova (κ =  1) …")
L_blue, R_blue = Kilonova_model(kappa=1)

print("Running Purple kilonova (κ =  5) …")
L_pur,  R_pur  = Kilonova_model(kappa=5)

print("Computing magnitudes …")
mags_red  = compute_magnitudes(L_red,  R_red)
mags_blue = compute_magnitudes(L_blue, R_blue)
mags_pur  = compute_magnitudes(L_pur,  R_pur)

nus = {'U': nu_U, 'V': nu_V, 'R': nu_R, 'I': nu_I, 'J': nu_J, 'K': nu_K}
mags_mix = {}
for band, nu in nus.items():
    F_sum = flux_array(L_red, R_red, nu) + flux_array(L_blue, R_blue, nu)
    with np.errstate(divide='ignore', invalid='ignore'):
        mags_mix[band] = np.where(F_sum > 0,
                                  -2.5*np.log10(F_sum * 1e23 / 3631.), np.nan)

time_days = t / day

print("Loading AT2017gfo photometry …")
t_obs, L_obs, L_obs_err = load_at2017gfo(
    DATA_DIR / 'decam_photometry.csv',
    DATA_DIR / 'gemini_photometry.csv'
)
print(f"  → {len(t_obs)} epochs, t = {t_obs.min():.2f}–{t_obs.max():.2f} days")
print(f"  → L range: {L_obs.min():.2e} – {L_obs.max():.2e} erg/s")


# ── Styling ───────────────────────────────────────────────────────────────────
bands = ['U', 'V', 'R', 'I', 'J', 'K']

band_colors = {
    'U': '#7B9ED9', 'V': '#4CAF7D', 'R': '#E05C5C',
    'I': '#C07A3A', 'J': '#9B5EA2', 'K': '#1A1A1A',
}
band_ls = {'U': '-', 'V': '-', 'R': '-', 'I': '--', 'J': '--', 'K': '--'}

component_color = {
    'Red': 'red', 'Blue': 'blue',
    'Purple': 'purple', 'Mixed': 'pink',
}
component_style = {
    'Red':    {'lw': 2.0, 'ls': '-',  'alpha': 0.92},
    'Blue':   {'lw': 2.0, 'ls': '-',  'alpha': 0.92},
    'Purple': {'lw': 2.0, 'ls': '-',  'alpha': 0.85},
    'Mixed':  {'lw': 2.5, 'ls': '-',  'alpha': 1.00},
}
kappa_label = {
    'Red':    r'Red ($\kappa = 20\ \mathrm{cm^2\,g^{-1}}$)',
    'Blue':   r'Blue ($\kappa = 1\ \mathrm{cm^2\,g^{-1}}$)',
    'Purple': r'Purple ($\kappa = 5\ \mathrm{cm^2\,g^{-1}}$)',
    'Mixed':  r'Mixed (Red $+$ Blue)',
}

# ── Publication figure ────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':         'serif',
    'font.serif':          ['DejaVu Serif', 'Times New Roman', 'Times'],
    'mathtext.fontset':    'dejavuserif',
    'axes.labelsize':      13,
    'axes.titlesize':      13,
    'xtick.labelsize':     11,
    'ytick.labelsize':     11,
    'legend.fontsize':     9.5,
    'axes.linewidth':      1.2,
    'xtick.direction':     'in',
    'ytick.direction':     'in',
    'xtick.top':           True,
    'ytick.right':         True,
    'xtick.major.size':    5,
    'ytick.major.size':    5,
    'xtick.minor.size':    3,
    'ytick.minor.size':    3,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'figure.dpi':          150,
})

fig, ax = plt.subplots(figsize=(9.5, 6.2))
ax.set_facecolor('#FAFAF8')

# ── Model light curves ────────────────────────────────────────────────────────
ax.semilogx(t/day, L_blue,
            label=r'Blue ($\kappa = 1\ \mathrm{cm^2\,g^{-1}}$)',
            color='blue',   **{k: component_style['Blue'][k]   for k in ('lw','ls','alpha')})
ax.semilogx(t/day, L_red,
            label=r'Red ($\kappa = 20\ \mathrm{cm^2\,g^{-1}}$)',
            color='red',    **{k: component_style['Red'][k]    for k in ('lw','ls','alpha')})
ax.semilogx(t/day, L_pur,
            label=r'Purple ($\kappa = 5\ \mathrm{cm^2\,g^{-1}}$)',
            color='purple', **{k: component_style['Purple'][k] for k in ('lw','ls','alpha')})
ax.semilogx(t/day, L_blue + L_red,
            label=r'Mixed (Red $+$ Blue)',
            color='deeppink', **{k: component_style['Mixed'][k] for k in ('lw','ls','alpha')})

# ── AT2017gfo observed quasi-bolometric luminosity ────────────────────────────
ax.errorbar(
    t_obs, L_obs, yerr=L_obs_err,
    fmt='o', ms=5.5, capsize=3, capthick=1.2, elinewidth=1.2,
    color='black', markerfacecolor='white', markeredgewidth=1.4,
    zorder=5, label=r'AT2017gfo (quasi-bol., DECam $+$ Gemini)',
)

# ── Legends ───────────────────────────────────────────────────────────────────
comp_leg = [
    mlines.Line2D([], [], color=component_color[n],
                  lw=component_style[n]['lw'],
                  ls=component_style[n]['ls'],
                  label=kappa_label[n])
    for n in ['Red', 'Blue', 'Purple', 'Mixed']
]
obs_handle = mlines.Line2D(
    [], [], color='black', marker='o', ms=5.5, ls='none',
    markerfacecolor='white', markeredgewidth=1.4,
    label=r'AT2017gfo (quasi-bol., DECam $+$ Gemini)',
)

leg1 = ax.legend(
    handles=comp_leg + [obs_handle],
    title='Component', title_fontsize=10,
    loc='upper right', frameon=True, framealpha=0.93,
    edgecolor='#BBBBBB', fontsize=9.5,
)
ax.add_artist(leg1)

# ── Axes formatting ───────────────────────────────────────────────────────────
ax.set_xlim(1e-2, 20)
ax.set_xlabel('Time since merger (days)', labelpad=7)
ax.set_ylabel(r'Luminosity (erg s$^{-1}$)', labelpad=7)
ax.set_title(r'Kilonova Light Curves — Opacity Parameter Study',
             pad=10, fontsize=13)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:g}'))
ax.grid(True, which='major', ls='-',  lw=0.6, color='#CCCCCC', alpha=0.8, zorder=0)
ax.grid(True, which='minor', ls='-',  lw=0.4, color='pink',    alpha=0.6, zorder=0)

plt.tight_layout()
plt.savefig(FIG_DIR / 'opacity_study_with_AT2017gfo.pdf', dpi=200, bbox_inches='tight')
plt.savefig(FIG_DIR / 'opacity_study_with_AT2017gfo.png', dpi=200, bbox_inches='tight')
print("Saved figure.")
plt.show()
