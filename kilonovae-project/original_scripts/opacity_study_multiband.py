#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kilonova opacity parameter study:
  Red (κ=20), Blue (κ=1), Purple (κ=5), Mixed (Red + Blue)

Grey-opacity parameter study of the dissertation, in AB magnitudes.  The
multi-shell Metzger (2019) toy model (M = 1e-2 M_sun, v = 0.1-0.3c,
beta = 3, D_L = 100 Mpc) is run with r-process plus magnetar heating
(B = 1e15 G, P0 = 0.7 ms) for three opacities spanning lanthanide-free to
lanthanide-rich ejecta (Tanaka et al. 2019; Metzger 2019 Eq. 20):

* blue,   kappa = 1  cm^2/g  (Y_e ≳ 0.4, lanthanide-free),
* purple, kappa = 5  cm^2/g  (intermediate Y_e ≈ 0.25-0.35),
* red,    kappa = 20 cm^2/g  (Y_e ≲ 0.2, lanthanide-rich),

plus a "mixed" two-component kilonova whose specific flux is the sum of the
red and blue fluxes in each band.  Higher opacity lengthens the diffusion
time (t_peak ∝ kappa^(1/2)), delaying the peak and shifting it redward.
All 24 light curves (4 components x 6 bands) are drawn on one panel, with
colour encoding the component and line style optical (solid) vs
near-infrared (dashed) bands.

Changes from the dissertation version: docstrings added; figures saved to
``figures/original/`` instead of the working directory.  The numerical code
is unchanged.  Maintained equivalent: ``scripts/06_opacity_study_multiband.py``.

All quantities are in cgs units.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
from pathlib import Path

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
    """Magnetar spin-down luminosity (E_rot/t_sd)(1 + t/t_sd)^-2 [erg/s]."""
    return L_sd_0 / (1. + tv/t_sd)**2

def eta(tv):
    """Magnetar thermalisation efficiency min[1, (t_sd/t)^(1/2)]."""
    if tv <= 0.:
        return 1.
    return min(1., (t_sd/tv)**0.5)


# ── Core model ────────────────────────────────────────────────────────────────
def Kilonova_model(kappa):
    """Multi-shell model with r-process plus magnetar (B = 1e15 G) heating.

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
            Q_rv   += eta(t[j]) * L_sd(t[j]) * (dMv / M)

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
    """Specific flux F_nu [erg/s/cm^2/Hz] at frequency nu of a blackbody
    photosphere at distance DL (used to sum the red and blue components)."""
    T_eff = (L_tot / (4.*np.pi * sigma_sb * R_ph**2))**0.25
    return (2.*np.pi * h_planck * nu**3 / c**2 * R_ph**2
            / ((np.exp(h_planck*nu / (k_B*T_eff)) - 1.) * DL**2))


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

# Mixed: sum fluxes in each band, then convert to magnitude
nus = {'U': nu_U, 'V': nu_V, 'R': nu_R, 'I': nu_I, 'J': nu_J, 'K': nu_K}
mags_mix = {}
for band, nu in nus.items():
    F_sum = flux_array(L_red, R_red, nu) + flux_array(L_blue, R_blue, nu)
    with np.errstate(divide='ignore', invalid='ignore'):
        mags_mix[band] = np.where(F_sum > 0,
                                  -2.5*np.log10(F_sum * 1e23 / 3631.), np.nan)

time_days = t / day


# ── Styling ───────────────────────────────────────────────────────────────────
bands = ['U', 'V', 'R', 'I', 'J', 'K']

band_colors = {
    'U': '#7B9ED9', 'V': '#4CAF7D', 'R': '#E05C5C',
    'I': '#C07A3A', 'J': '#9B5EA2', 'K': '#1A1A1A',
}
band_ls = {'U': '-', 'V': '-', 'R': '-', 'I': '--', 'J': '--', 'K': '--'}

component_color = {
    'Red': '#C0392B', 'Blue': '#2980B9',
    'Purple': '#8E44AD', 'Mixed': '#1C1C1C',
}
component_style = {
    'Red':    {'lw': 2.0, 'ls': '-',  'alpha': 0.92},
    'Blue':   {'lw': 2.0, 'ls': '-',  'alpha': 0.92},
    'Purple': {'lw': 2.0, 'ls': '--', 'alpha': 0.85},
    'Mixed':  {'lw': 2.5, 'ls': ':',  'alpha': 1.00},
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

all_components = [
    ('Red',    mags_red),
    ('Blue',   mags_blue),
    ('Purple', mags_pur),
    ('Mixed',  mags_mix),
]

for comp_name, mags in all_components:
    cs  = component_style[comp_name]
    col = component_color[comp_name]
    for band in bands:
        ax.semilogx(
            time_days, mags[band],
            color=col, lw=cs['lw'], ls=band_ls[band],
            alpha=cs['alpha'], zorder=3,
        )

# ── Legends ───────────────────────────────────────────────────────────────────
comp_leg = [
    mlines.Line2D([], [], color=component_color[n],
                  lw=component_style[n]['lw'],
                  ls=component_style[n]['ls'],
                  label=kappa_label[n])
    for n in ['Red', 'Blue', 'Purple', 'Mixed']
]
band_leg = [
    mlines.Line2D([], [], color=band_colors[b], lw=2.0, ls=band_ls[b], label=b)
    for b in bands
]

leg1 = ax.legend(handles=comp_leg, title='Component', title_fontsize=10,
                 loc='lower left', frameon=True, framealpha=0.93,
                 edgecolor='#BBBBBB', fontsize=9.5)
ax.add_artist(leg1)
ax.legend(handles=band_leg, title='Band', title_fontsize=10,
          loc='upper right', frameon=True, framealpha=0.93,
          edgecolor='#BBBBBB', fontsize=9.5, ncol=2)

# ── Axes formatting ───────────────────────────────────────────────────────────
ax.set_xlim(1e-2, 20)
ax.set_ylim(28, 15)
ax.set_xlabel('Time since merger (days)', labelpad=7)
ax.set_ylabel('AB magnitude', labelpad=7)
ax.set_title(r'Kilonova Light Curves — Opacity Parameter Study ($B = 10^{15}$ G)',
             pad=10, fontsize=13)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:g}'))
ax.grid(True, which='major', ls='-',  lw=0.6, color='#CCCCCC', alpha=0.8, zorder=0)
ax.grid(True, which='minor', ls=':', lw=0.4, color='#DDDDDD', alpha=0.6, zorder=0)

# Band labels along the right margin (anchored to Red component)
for band in bands:
    y_vals  = mags_red[band]
    finite  = y_vals[np.isfinite(y_vals)]
    if len(finite) == 0:
        continue
    y_pos = finite[-1]
    if 15 < y_pos < 28:
        ax.annotate(band, xy=(20, y_pos), xycoords='data',
                    xytext=(4, 0), textcoords='offset points',
                    va='center', ha='left', fontsize=8.5,
                    color=band_colors[band], clip_on=False)

plt.tight_layout()
plt.savefig(FIG_DIR / 'kilonova_opacity_study.pdf', bbox_inches='tight', dpi=200)
plt.savefig(FIG_DIR / 'kilonova_opacity_study.png', bbox_inches='tight', dpi=200)
plt.show()
