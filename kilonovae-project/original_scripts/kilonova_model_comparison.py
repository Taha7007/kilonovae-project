#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kilonova light curve comparison: this work vs. Metzger (2019) toy model.
Produces a side-by-side two-panel figure for κ = 1 and κ = 20 cm² g⁻¹,
with solid lines for this work and dashed lines for Metzger's analytic result.

What the dashed "Metzger (2019)" curves are
-------------------------------------------
``metzger_toy_model`` is the *single-zone* limit of the same scheme: all of
the ejecta mass sits in one layer moving at v0 (X_r = 1), evolved with the
same energy equation, heating rate and implicit update as the 100-layer
model in ``run_model``.  It is therefore a one-zone simplification of the
toy model, not Metzger's published light curves.  The comparison with the
digitised curves of Metzger (2019) Fig. 9 used in the dissertation is
``metzger_fig9_comparison.py``.  Comparing the two curves here isolates the
effect of the layered velocity structure: the outer, fast layers radiate
earlier and give the multi-shell model its brighter early-time emission.

Parameters (as Metzger 2019 Fig. 9): M = 1e-2 M_sun, v0 = 0.1c (v_max =
0.3c), beta = 3, D_L = 100 Mpc, r-process heating only.

Changes from the dissertation version: this docstring and the function
docstrings added; the figure is saved to ``figures/original/`` instead of
``/mnt/user-data/outputs/``.  The numerical code is unchanged.  Maintained
equivalent: ``scripts/03_single_zone_comparison.py``.

All quantities are in cgs units.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from pathlib import Path

# Figures are written to <repo>/figures/original/ (was /mnt/user-data/outputs/).
FIG_DIR = Path(__file__).resolve().parents[1] / "figures" / "original"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Physical constants (cgs) ─────────────────────────────────────────────────
M_sun     = 1.98892e33          # g
c         = 2.99792458e10       # cm/s
k_B       = 1.380658e-16        # erg/K
h_planck  = 6.6260755e-27       # erg s
sigma_sb  = 2.*np.pi**5*k_B**4 / (15.*c**2*h_planck**3)
day       = 86400.              # s
Mpc       = 3.0857e24           # cm

# ── Photometric band frequencies (Hz) ────────────────────────────────────────
nu_U = 8.20e14
nu_V = 5.44e14
nu_R = 4.56e14
nu_I = 3.72e14
nu_J = 2.40e14
nu_K = 1.37e14
BANDS = {
    'U': (nu_U, 'C0'),       # blue
    'V': (nu_V, 'green'),
    'R': (nu_R, 'red'),
    'I': (nu_I, 'saddlebrown'),
    'J': (nu_J, 'maroon'),
    'K': (nu_K, 'black'),
}

# ── Simulation parameters (identical to Metzger 2019 Fig. 9) ─────────────────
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

# r-process heating parameters
t_0rp       = 1.3
sigma_rp    = 0.11
epsilon_thv = 0.5
M_n         = 1e-2 * M

# ── Helper functions ──────────────────────────────────────────────────────────
def t_diff(M_v, R_v, kappa):
    """Photon diffusion time M_v^(4/3) kappa / (4 pi M^(1/3) R_v c) of the
    layer of mass depth M_v at radius R_v [s] (cf. Metzger 2019 Eq. 11)."""
    return (M_v**(4./3.) * kappa) / (4.*np.pi * M**(1./3.) * R_v * c)

def t_lc(R_v):
    """Light-crossing time R_v / c [s]."""
    return R_v / c

def e_th_f(t_s):
    """Barnes et al. (2016) thermalisation efficiency (Metzger 2019 Eq. 25)."""
    a, b, cc = 0.56, 0.17, 0.74
    td = t_s / day
    return 0.36 * (np.exp(-a*td) + np.log(1. + 2.*b*td**cc) / (2.*b*td**cc))

def e_r_early(t_s):
    """Early-time (t < 1 s) specific r-process heating rate [erg/s/g]
    (Korobkin et al. 2012; Metzger 2019 Eq. 22)."""
    return 4e18 * e_th_f(t_s) * epsilon_thv * (
        0.5 - np.pi**-1 * np.arctan((t_s - t_0rp) / sigma_rp))**1.3

def e_r_late(t_s):
    """Late-time specific r-process heating rate, 2e10 eps_th (t/day)^-1.3
    erg/s/g (Metzger 2019 Eq. 23)."""
    return 2e10 * e_th_f(t_s) * (t_s / day)**(-1.3)

def X_r(M_v):
    """r-process mass fraction of a layer of mass depth M_v (Metzger 2019
    Eq. 27 with Y_e = 0.2)."""
    Y_e = 0.2
    X_n = (2./np.pi) * (1. - Y_e) * np.arctan(M_n / M_v)
    return 1. - X_n

def flux_to_mag(F_nu):
    """Convert specific flux (erg/s/cm²/Hz) to AB magnitude."""
    return -2.5 * np.log10(F_nu * 1e23 / 3631.)

def planck_flux(nu, T_eff, R_ph):
    """Specific flux at Earth from a blackbody photosphere."""
    return (2.*np.pi * h_planck * nu**3 * c**-2 * R_ph**2 /
            ((np.exp(h_planck * nu / (k_B * T_eff)) - 1.) * DL**2))

# ── Full multi-shell model (this work) ───────────────────────────────────────
def run_model(kappa):
    """Run the 100-layer model (r-process heating only) for opacity ``kappa``.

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
        v   = v_values[i]
        M_v = M * (v / v_0)**(-beta)
        dMv = dv * M * beta / v_0 * (v / v_0)**(-beta - 1.)
        X_rv = X_r(M_v)

        dE  = [0.5 * dMv * v**2]
        R_v = [R_0]
        tdv = t_diff(M_v, R_0, kappa)
        tlc = t_lc(R_0)
        L_v = [dE[0] / (tdv + tlc)]
        tau = [M_v * kappa / (4.*np.pi * R_0**2)]

        L_tot[0]      += L_v[0]
        all_tau[i, 0]  = tau[0]
        all_Rv [i, 0]  = R_0

        for j in range(1, t_steps):
            dt    = t[j] - t[j-1]
            R_new = R_v[j-1] + dt * v
            R_v.append(R_new)

            tdv    = t_diff(M_v, R_new, kappa)
            tlc    = t_lc(R_new)
            L_part = 1. / (tlc + tdv)

            e_r  = e_r_early(t[j]) if t[j] < 1. else e_r_late(t[j])
            Q_rv = dMv * X_rv * e_r

            dE_new = (dE[j-1] + Q_rv*dt) / (1. + v*dt/R_new + dt*L_part)
            dE.append(dE_new)
            L_v.append(dE_new * L_part)
            L_tot[j] += L_v[j]

            tau_new = M_v * kappa / (4.*np.pi * R_new**2)
            tau.append(tau_new)
            all_tau[i, j] = tau_new
            all_Rv [i, j] = R_new

    # Photosphere: shell where cumulative optical depth ≈ 1
    R_ph = np.zeros(t_steps)
    for j in range(t_steps):
        best_i, best_err = 0, np.inf
        for i in range(N):
            err = (all_tau[i, j] - 1.)**2
            if err < best_err:
                best_err = err
                best_i   = i
        R_ph[j] = all_Rv[best_i, j]

    return L_tot, R_ph


def compute_magnitudes(L_tot, R_ph):
    """AB magnitudes {band: array} of a blackbody photosphere at DL."""
    T_eff = (L_tot / (4.*np.pi * sigma_sb * R_ph**2))**0.25
    mags  = {}
    for band, (nu, _) in BANDS.items():
        F = planck_flux(nu, T_eff, R_ph)
        mags[band] = flux_to_mag(F)
    return mags

# ── Metzger (2019) single-shell analytic toy model ───────────────────────────
# Reproduced from Sect. 4 of Metzger (2019), eqs. (6)–(10).
# Single homologous ejecta shell: M_ej, v_0, grey opacity κ.
def metzger_toy_model(kappa):
    """
    Single-zone Metzger (2019) toy model for a pure r-process heated kilonova.
    Follows the analytic prescription of Sect. 4 (eqs. 6–13) with the same
    parameters M = 10⁻² M☉, v₀ = 0.1 c, β = 3 used in his Fig. 9.

    All of the mass is placed in a single layer at v0 with X_r = 1; the
    energy equation and implicit update are those of ``run_model``.  The
    luminosity at t = 0 is left at zero, so T(t=0) is copied from T(t_1).

    Returns
    -------
    dict
        {band: AB magnitude array} at distance DL.
    """
    L_metz  = np.zeros(t_steps)
    R_metz  = np.zeros(t_steps)
    R_metz[0] = R_0

    # Single representative shell at v_0 for the single-zone approximation
    M_v  = M                  # total ejecta mass
    dMv  = M
    X_rv = 1.0                # all r-process (no free neutrons in outer shell)

    dE   = 0.5 * M_v * v_0**2
    R    = R_0

    for j in range(1, t_steps):
        dt    = t[j] - t[j-1]
        R    += dt * v_0
        R_metz[j] = R

        tdv    = t_diff(M_v, R, kappa)
        tlc    = t_lc(R)
        L_part = 1. / (tlc + tdv)

        e_r  = e_r_early(t[j]) if t[j] < 1. else e_r_late(t[j])
        Q_rv = dMv * X_rv * e_r

        dE      = (dE + Q_rv*dt) / (1. + v_0*dt/R + dt*L_part)
        L_metz[j] = dE * L_part

    T_metz = (L_metz / (4.*np.pi * sigma_sb * R_metz**2))**0.25
    # Guard against t=0 divide-by-zero
    T_metz[0] = T_metz[1]

    mags = {}
    for band, (nu, _) in BANDS.items():
        F = planck_flux(nu, T_metz, R_metz)
        mags[band] = flux_to_mag(F)
    return mags


# ── Run both opacity cases ────────────────────────────────────────────────────
print("Running κ = 1 cm² g⁻¹ (blue kilonova) ...")
L1, Rph1 = run_model(kappa=1)
my_mags_1  = compute_magnitudes(L1, Rph1)
metz_mags_1 = metzger_toy_model(kappa=1)

print("Running κ = 20 cm² g⁻¹ (red kilonova) ...")
L20, Rph20 = run_model(kappa=20)
my_mags_20  = compute_magnitudes(L20, Rph20)
metz_mags_20 = metzger_toy_model(kappa=20)

time_days = t / day

# ── Plotting ──────────────────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(14, 6),
    sharey=True,
)

def plot_panel(ax, my_mags, metz_mags, kappa_val):
    for band, (nu, col) in BANDS.items():
        # This work — solid
        ax.semilogx(time_days, my_mags[band],
                    color=col, lw=2.0, ls='-', zorder=3)
        # Metzger (2019) toy model — dashed, slightly thinner and transparent
        ax.semilogx(time_days, metz_mags[band],
                    color=col, lw=1.5, ls='--', alpha=0.75, zorder=2)

    ax.set_xlim(0.05, 30)
    ax.set_ylim(26, 19)   # inverted AB magnitude axis
    ax.set_xlabel('Time since merger (days)', fontsize=13)
    ax.set_title(
        rf'$\kappa = {kappa_val}\ \mathrm{{cm^2\,g^{{-1}}}}$',
        fontsize=13
    )
    ax.grid(True, which='major', ls='-',  alpha=0.3)
    ax.grid(True, which='minor', ls='--', alpha=0.4)
    ax.tick_params(axis='both', which='major', labelsize=11,
                   length=5, width=1.2, direction='in')
    ax.tick_params(axis='both', which='minor', length=3,
                   width=0.8, direction='in')
    ax.minorticks_on()

plot_panel(ax1, my_mags_1,  metz_mags_1,  kappa_val=1)
plot_panel(ax2, my_mags_20, metz_mags_20, kappa_val=20)

ax1.set_ylabel('AB Magnitude', fontsize=13)

# ── Legend: band colours + model linestyles ───────────────────────────────────
band_handles = [
    mlines.Line2D([], [], color=col, lw=2, label=band)
    for band, (_, col) in BANDS.items()
]
model_handles = [
    mlines.Line2D([], [], color='dimgrey', lw=2.0, ls='-',
                  label='This work'),
    mlines.Line2D([], [], color='dimgrey', lw=1.5, ls='--', alpha=0.75,
                  label='Metzger (2019)'),
]

# Place band legend on left panel, model legend on right panel
leg1 = ax1.legend(handles=band_handles,  loc='lower left',
                  fontsize=10, title='Band', title_fontsize=10,
                  frameon=True, framealpha=0.85)
leg2 = ax2.legend(handles=model_handles, loc='lower right',
                  fontsize=10, title='Model', title_fontsize=10,
                  frameon=True, framealpha=0.85)

fig.suptitle(
    'Kilonova Light Curves: This Work vs. Metzger (2019) Toy Model\n'
    r'($M_\mathrm{ej} = 10^{-2}\ M_\odot,\ v_0 = 0.1c,\ D_L = 100\ \mathrm{Mpc}$)',
    fontsize=13, y=1.01
)

plt.tight_layout()
plt.savefig(FIG_DIR / 'kilonova_comparison.png',
            dpi=150, bbox_inches='tight')
plt.show()
print("Saved to kilonova_comparison.png")
