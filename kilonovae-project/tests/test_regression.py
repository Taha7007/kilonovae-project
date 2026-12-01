"""Regression tests: the package must reproduce the dissertation scripts.

Each test executes one of the original, loop-based scripts in
``original_scripts/`` (constants, parameters and model functions only) and
compares its output with the vectorised :mod:`kilonova` implementation for
the same configuration.  Agreement is required to ~1e-12 relative, i.e. at
the level of floating-point round-off; the photospheric radius must agree
exactly.
"""

import numpy as np
import pytest

from kilonova import (DAY, M_SUN, MPC, Magnetar, band_magnitudes,
                      lattimer_schutz_moment_of_inertia, run_kilonova_model,
                      run_single_zone_model, summed_band_magnitudes)

RTOL = 1e-12

BASE = ("kilonova_model.py",
        "L_tot,R_ph = Kilonova_model(N, t_steps, M, v_0, v_max, kappa, total_time)")
FIXED = ("kilonova_model_fixed.py", "# ── Run both cases")
COMPARISON = ("kilonova_model_comparison.py", "# ── Run both opacity cases")
METZGER = ("metzger_fig9_comparison.py", "# ── Load Metzger CSV data")
MAGNETAR = ("magnetar_field_comparison.py", "# ── Run both cases")
OPACITY_MB = ("opacity_study_multiband.py", "# ── Run simulations")
OPACITY_BOL = ("opacity_study_at2017gfo.py", "# ── Run simulations")


def assert_same(L_new, R_new, L_ref, R_ref):
    np.testing.assert_allclose(L_new, L_ref, rtol=RTOL, atol=0)
    np.testing.assert_array_equal(R_new, R_ref)


def assert_same_mags(new, ref):
    for band, m_ref in ref.items():
        m_ref = np.asarray(m_ref, dtype=float)
        finite = np.isfinite(m_ref)
        np.testing.assert_allclose(new[band][finite], m_ref[finite], rtol=0, atol=1e-9)
        assert np.all(~np.isfinite(new[band][~finite]))


@pytest.mark.parametrize("kappa", [1, 20])
def test_base_model_rprocess(load_original, kappa):
    ns = load_original(*BASE)
    L_ref, R_ref = ns["Kilonova_model"](ns["N"], ns["t_steps"], ns["M"], ns["v_0"],
                                        ns["v_max"], kappa, ns["total_time"])
    res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=kappa)
    assert_same(res.L_tot, res.R_ph, L_ref, R_ref)


def test_base_model_magnetar_and_photometry(load_original):
    """Base script with its global magnetar (B = 1e16 G) and its band formula."""
    ns = load_original(*BASE)
    L_ref, R_ref = ns["Kilonova_model"](ns["N"], ns["t_steps"], ns["M"], ns["v_0"],
                                        ns["v_max"], 20, ns["total_time"], magnetar=True)
    res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20, magnetar=Magnetar(B=1e16))
    assert_same(res.L_tot, res.R_ph, L_ref, R_ref)

    # Band magnitudes exactly as written in the original script.
    T_eff = (L_ref / (4 * np.pi * ns["sigma_sb"] * R_ref**2))**(1 / 4)
    ref_mags = {}
    with np.errstate(all="ignore"):
        for band in "UVRIJK":
            nu = ns[f"nu_{band}"]
            F = 2 * np.pi * ns["h_planck"] * nu**3 * ns["c"]**(-2) * R_ref**2 / (
                (np.exp(ns["h_planck"] * nu / (ns["k_B"] * T_eff)) - 1) * ns["DL"]**2)
            ref_mags[band] = -2.5 * np.log10(F * 1e23 / 3631)
    assert_same_mags(band_magnitudes(res.L_tot, res.R_ph, 100 * MPC), ref_mags)


@pytest.mark.parametrize("magnetar_on", [False, True])
def test_fixed_model(load_original, magnetar_on):
    """April 'fixed' version: I_LS, M_n = 1e-2 M_sun, 100-day grid, B = 1e15 G."""
    ns = load_original(*FIXED)
    L_ref, R_ref = ns["Kilonova_model"](ns["N"], ns["t_steps"], ns["M"], ns["v_0"],
                                        ns["v_max"], ns["kappa"], ns["total_time"],
                                        magnetar=magnetar_on)
    magnetar = Magnetar(B=1e15, I=lattimer_schutz_moment_of_inertia(2.3 * M_SUN))
    res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20.0, t_max=100 * DAY,
                             M_n=1e-2 * M_SUN, magnetar=magnetar if magnetar_on else None)
    assert_same(res.L_tot, res.R_ph, L_ref, R_ref)
    assert magnetar.spin_down_time == ns["t_sd"]


@pytest.mark.parametrize("kappa", [1, 20])
def test_comparison_script(load_original, kappa):
    """Multi-shell and single-zone models of kilonova_model_comparison.py."""
    ns = load_original(*COMPARISON)
    L_ref, R_ref = ns["run_model"](kappa)
    res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=kappa)
    assert_same(res.L_tot, res.R_ph, L_ref, R_ref)

    single = run_single_zone_model(M_ej=1e-2 * M_SUN, kappa=kappa)
    with np.errstate(all="ignore"):
        ref_mags = ns["metzger_toy_model"](kappa)
    new_mags = band_magnitudes(single.L_tot, single.R_ph, 100 * MPC, T_eff=single.T_eff)
    assert_same_mags(new_mags, ref_mags)


def test_metzger_comparison_script_model(load_original):
    ns = load_original(*METZGER)
    L_ref, R_ref = ns["Kilonova_model"](ns["N"], ns["t_steps"], ns["M"], ns["v_0"],
                                        ns["v_max"], 20, ns["total_time"])
    res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20)
    assert_same(res.L_tot, res.R_ph, L_ref, R_ref)


@pytest.mark.parametrize("B", [1e15, 1e16])
def test_magnetar_field_script(load_original, B):
    ns = load_original(*MAGNETAR)
    L_ref, R_ref = ns["Kilonova_model"](B)
    res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20.0, magnetar=Magnetar(B=B))
    assert_same(res.L_tot, res.R_ph, L_ref, R_ref)
    with np.errstate(all="ignore"):
        ref_mags = ns["compute_magnitudes"](L_ref, R_ref)
    assert_same_mags(band_magnitudes(res.L_tot, res.R_ph, 100 * MPC), ref_mags)


def test_opacity_multiband_script(load_original):
    """kappa = 5 with magnetar heating, and the summed-flux 'mixed' component."""
    ns = load_original(*OPACITY_MB)
    L5, R5 = ns["Kilonova_model"](5)
    res5 = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=5, magnetar=Magnetar(B=1e15))
    assert_same(res5.L_tot, res5.R_ph, L5, R5)

    L20, R20 = ns["Kilonova_model"](20)
    L1, R1 = ns["Kilonova_model"](1)
    res20 = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20, magnetar=Magnetar(B=1e15))
    res1 = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=1, magnetar=Magnetar(B=1e15))
    ref_mix = {}
    with np.errstate(all="ignore"):
        for band in "UVRIJK":
            nu = ns[f"nu_{band}"]
            F = ns["flux_array"](L20, R20, nu) + ns["flux_array"](L1, R1, nu)
            ref_mix[band] = np.where(F > 0, -2.5 * np.log10(F * 1e23 / 3631.), np.nan)
    new_mix = summed_band_magnitudes([(res20.L_tot, res20.R_ph), (res1.L_tot, res1.R_ph)],
                                     100 * MPC)
    assert_same_mags(new_mix, ref_mix)


def test_opacity_bolometric_script(load_original):
    """kappa = 5, r-process heating only (no magnetar term in this script)."""
    ns = load_original(*OPACITY_BOL)
    L_ref, R_ref = ns["Kilonova_model"](5)
    res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=5)
    assert_same(res.L_tot, res.R_ph, L_ref, R_ref)
