#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kilonova simulation – side-by-side magnetar heating for B = 10^15 and 10^16 G

Magnetar-engine study of the dissertation.  The multi-shell Metzger (2019)
toy model is run with r-process heating plus the thermalised spin-down
power of an indefinitely stable millisecond magnetar (P0 = 0.7 ms,
M_ns = 2.3 M_sun, R = 10 km) for two dipole field strengths, and the six-band
AB-magnitude light curves at 100 Mpc are plotted side by side.

Physics
-------
The magnetar's rotational energy E_rot = I Omega_0^2 / 2 (~7e52 erg) is
released on the spin-down time t_sd = 3 I c^3 P0^2 / (B^2 R^6 (2 pi)^2)
(t_sd ~ 1.8e3 s for B = 1e15 G and ~18 s for B = 1e16 G, since t_sd ∝ B^-2),
with luminosity L_sd(t) = (E_rot / t_sd)(1 + t/t_sd)^-2.  A fraction
eta(t) = min[1, (t_sd / t)^(1/2)] is thermalised and shared between layers in
proportion to their mass.  A stronger field therefore deposits the energy
earlier, while the ejecta are still very optically thick, so more of it is
lost to adiabatic expansion before it can be radiated.

The opacity is set by ``kappa`` below (20 cm^2/g, lanthanide-rich; the
dissertation also ran kappa = 1 cm^2/g).

Changes from the dissertation version: docstrings added; figures saved to
``figures/original/`` instead of the working directory.  The numerical code
is unchanged.  Maintained equivalent: ``scripts/05_magnetar_field_comparison.py``
(which produces both opacities).

All quantities are in cgs units.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parents[1] / "figures" / "original"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants (cgs) ──────────────────────────────────────────────────────────
M_sun    = 1.98892e33
c        = 2.99792458e10
k_B      = 1.380658e-16
h_planck = 6.6260755e-27
sigma_sb = 2.*np.pi**5 * k_B**4 / (15.*c**2 * h_planck**3)
km       = 1e5
day      = 86400.

nu_R = 4.56e14
nu_K = 1.37e14
nu_U = 8.20e14
nu_V = 5.44e14
nu_J = 2.40e14
nu_I = 3.72e14
Mpc  = 3.0857e24          # cm

# ── Simulation parameters ─────────────────────────────────────────────────────
N          = 100
t_steps    = 2000
M          = 1e-2 * M_sun
beta       = 3
v_0        = 0.1 * c
v_max      = 0.3 * c
kappa      = 20.
DL         = 100. * Mpc
total_time = 20. * day

t        = np.concatenate([[0.], np.geomspace(1e-6*day, total_time, t_steps-1)])
v_values = np.linspace(v_0, v_max, N)
dv       = v_values[1] - v_values[0]
R_0      = 1e6

# ── r-process parameters ──────────────────────────────────────────────────────
t_0rp       = 1.3
sigma_rp    = 0.11
epsilon_thv = 0.5
M_n         = 1e-2 * M

# ── Magnetar parameters (B is varied) ────────────────────────────────────────
P_0  = 0.7e-3
M_ns = 2.3 * M_sun
I    = 0.4 * M_ns * R_0**2


# ── Helper functions ──────────────────────────────────────────────────────────
def t_dv(M_v, R_v, kappa):
    """Photon diffusion time M_v^(4/3) kappa / (4 pi M^(1/3) R_v c) [s]
    (cf. Metzger 2019 Eq. 11)."""
    return (M_v**(4/3) * kappa) / (4.*np.pi * M**(1/3) * R_v * c)

def t_lc(R_v):
    """Light-crossing time R_v / c [s]."""
    return R_v / c

def e_th_f(t):
    """Barnes et al. (2016) thermalisation efficiency (Metzger 2019 Eq. 25)."""
    a, b, cc = 0.56, 0.17, 0.74
    td = t / day
    return 0.36 * (np.exp(-a*td) + np.log(1. + 2.*b*td**cc) / (2.*b*td**cc))

def e_r_early(t):
    """Early-time (t < 1 s) specific r-process heating rate [erg/s/g]
    (Korobkin et al. 2012; Metzger 2019 Eq. 22)."""
    e_th = e_th_f(t)
    return 4e18 * e_th * epsilon_thv * (0.5 - np.pi**-1 * np.arctan((t - t_0rp)/sigma_rp))**1.3

def e_r_late(t):
    """Late-time specific r-process heating rate 2e10 eps_th (t/day)^-1.3
    erg/s/g (Metzger 2019 Eq. 23)."""
    return 2e10 * e_th_f(t) * (t/day)**(-1.3)

def X_r(M_v):
    """r-process mass fraction of a layer of mass depth M_v (Metzger 2019
    Eq. 27 with Y_e = 0.2)."""
    Y_e = 0.2
    X_n = (2./np.pi) * (1. - Y_e) * np.arctan(M_n / M_v)
    return 1. - X_n


def make_magnetar(B):
    """Return (L_sd, eta) closures for a given magnetic field strength B.

    Parameters
    ----------
    B : float
        Surface dipole field [G].

    Returns
    -------
    L_sd : callable
        Spin-down luminosity L_sd(t) = (E_rot/t_sd)(1 + t/t_sd)^-2 [erg/s].
    eta : callable
        Thermalisation efficiency eta(t) = min[1, (t_sd/t)^(1/2)].
    """
    omega  = 2.*np.pi / P_0
    E_rot  = 0.5 * I * omega**2
    t_sd   = (3.*I * c**3 * P_0**2) / (B**2 * R_0**6 * (2.*np.pi)**2)
    L_sd_0 = E_rot / t_sd

    def L_sd(t):
        return L_sd_0 / (1. + t/t_sd)**2

    def eta(t):
        if t <= 0.:
            return 1.
        return min(1., (t_sd/t)**0.5)

    return L_sd, eta


# ── Core model ────────────────────────────────────────────────────────────────
def Kilonova_model(B):
    """Multi-shell model with r-process plus magnetar heating for field ``B``.

    Returns
    -------
    L_tot : ndarray
        Bolometric luminosity [erg/s] on the global time grid ``t``.
    R_ph : ndarray
        Photospheric radius [cm] (layer with optical depth closest to 1).
    """
    L_sd, eta = make_magnetar(B)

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
            Q_rv   += eta(t[j]) * L_sd(t[j]) * (dMv / M)   # magnetar

            dE_new = (dE[j-1] + Q_rv*dt) / (1. + v*dt/R_new + dt*L_prt)
            dE.append(dE_new)
            L_v.append(dE_new * L_prt)
            L_tot[j] += L_v[j]

            tau_new = M_v * kappa / (4.*np.pi * R_new**2)
            tau.append(tau_new)
            all_tau[i, j] = tau_new
            all_Rv [i, j] = R_new

    # photosphere: shell whose tau is closest to 1
    R_ph = np.zeros(t_steps)
    for j in range(t_steps):
        errs    = (all_tau[:, j] - 1.)**2
        R_ph[j] = all_Rv[errs.argmin(), j]

    return L_tot, R_ph


def compute_magnitudes(L_tot, R_ph):
    """AB magnitudes {band: array} of a blackbody photosphere at distance DL
    (Metzger 2019 Eqs. 18-19); NaN where the flux underflows to zero."""
    T_eff = (L_tot / (4.*np.pi * sigma_sb * R_ph**2))**0.25

    def flux(nu):
        return (2.*np.pi * h_planck * nu**3 / c**2 * R_ph**2
                / ((np.exp(h_planck*nu / (k_B*T_eff)) - 1.) * DL**2))

    def mag(nu):
        F = flux(nu)
        with np.errstate(divide='ignore', invalid='ignore'):
            m = np.where(F > 0, -2.5*np.log10(F * 1e23 / 3631.), np.nan)
        return m

    return {
        'U': mag(nu_U),
        'V': mag(nu_V),
        'R': mag(nu_R),
        'I': mag(nu_I),
        'J': mag(nu_J),
        'K': mag(nu_K),
    }


# ── Run both cases ────────────────────────────────────────────────────────────
print("Running B = 10^15 …")
L15, R15 = Kilonova_model(B=1e15)
mags15   = compute_magnitudes(L15, R15)

print("Running B = 10^16 …")
L16, R16 = Kilonova_model(B=1e16)
mags16   = compute_magnitudes(L16, R16)

time_days = t / day


# ── Band styling ──────────────────────────────────────────────────────────────
bands = ['U', 'V', 'R', 'I', 'J', 'K']
palette = {
    'U': '#7B9ED9',   # steel blue
    'V': '#4CAF7D',   # sage green
    'R': '#E05C5C',   # warm red
    'I': '#C07A3A',   # sienna
    'J': '#9B5EA2',   # plum
    'K': '#2C2C2C',   # near-black
}
linestyles = {
    'U': '-', 'V': '-', 'R': '-',
    'I': '--', 'J': '--', 'K': '--',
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
    'legend.fontsize':     10.5,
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

fig = plt.figure(figsize=(13, 5.5))
gs  = GridSpec(1, 2, figure=fig, wspace=0.08)

axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]

cases = [
    (mags15, r'$B = 10^{15}$ G', axes[0]),
    (mags16, r'$B = 10^{16}$ G', axes[1]),
]

for mags, title, ax in cases:
    for band in bands:
        ax.semilogx(
            time_days, mags[band],
            label=band,
            color=palette[band],
            ls=linestyles[band],
            lw=2.0,
            zorder=3,
        )

    ax.set_facecolor('#FAFAF8')
    ax.grid(True, which='major', linestyle='-',  linewidth=0.6,
            color='#CCCCCC', alpha=0.8, zorder=0)
    ax.grid(True, which='minor', linestyle=':',  linewidth=0.4,
            color='#DDDDDD', alpha=0.6, zorder=0)

    ax.set_xlim(1e-2, 20)
    ax.set_ylim(27, 16)          # brighter at top (inverted magnitude axis)

    ax.set_xlabel('Time since merger (days)', labelpad=6)
    ax.set_title(title, pad=8, fontweight='normal',
                 fontsize=13, fontstyle='italic')

    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f'{x:g}'))

# y-label only on left panel; right panel shares scale
axes[0].set_ylabel('AB magnitude', labelpad=6)
axes[1].set_yticklabels([])

# Single shared legend on right panel
handles, labels = axes[0].get_legend_handles_labels()
axes[1].legend(
    handles, labels,
    title='Band',
    title_fontsize=10.5,
    frameon=True,
    framealpha=0.92,
    edgecolor='#AAAAAA',
    loc='upper right',
    handlelength=2.2,
)

fig.suptitle(
    'Kilonova Light Curves with Magnetar Heating',
    fontsize=14.5,
    fontweight='semibold',
    y=1.01,
)

plt.tight_layout()
plt.savefig(FIG_DIR / 'kilonova_magnetar_sidebyside.pdf', bbox_inches='tight', dpi=200)
plt.savefig(FIG_DIR / 'kilonova_magnetar_sidebyside.png', bbox_inches='tight', dpi=200)
plt.show()
