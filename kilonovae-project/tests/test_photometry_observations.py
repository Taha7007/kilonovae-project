"""Tests of the blackbody photometry and the observational-data loaders."""

import numpy as np
import pandas as pd
import pytest

from kilonova import (BAND_FREQUENCIES, MPC, SIGMA_SB, ab_magnitude,
                      blackbody_flux_density, effective_temperature,
                      summed_band_magnitudes)
from kilonova.observations import at2017gfo_quasi_bolometric, load_metzger_fig9


def test_blackbody_flux_integrates_to_bolometric_flux():
    """integral F_nu dnu = sigma T^4 R^2 / D^2 = L / (4 pi D^2)."""
    L, R, D = 1e41, 1e15, 100 * MPC
    T = effective_temperature(L, R)
    nu = np.geomspace(1e10, 1e18, 200001)
    F_bol = np.trapezoid(blackbody_flux_density(nu, T, R, D), nu)
    assert F_bol == pytest.approx(L / (4 * np.pi * D**2), rel=1e-6)
    assert SIGMA_SB == pytest.approx(5.6704e-5, rel=1e-4)


def test_ab_magnitude_zero_point_and_nonpositive_flux():
    assert ab_magnitude(3631e-23) == pytest.approx(0.0, abs=1e-12)
    assert ab_magnitude(3631e-23 * 1e-4) == pytest.approx(10.0, abs=1e-12)
    assert np.isnan(ab_magnitude(0.0))


def test_summed_magnitudes_of_identical_components():
    L = np.array([1e40, 2e40])
    R = np.array([1e14, 2e14])
    D = 40 * MPC
    single = summed_band_magnitudes([(L, R)], D)
    double = summed_band_magnitudes([(L, R), (L, R)], D)
    for band in BAND_FREQUENCIES:
        np.testing.assert_allclose(double[band], single[band] - 2.5 * np.log10(2))


@pytest.fixture
def synthetic_photometry(tmp_path):
    """Two epochs of fake DECam + Gemini photometry (AB mags) and a lone point."""
    mjd0 = 57982.529
    decam = pd.DataFrame({
        "mjd": [mjd0 + 1.01, mjd0 + 1.02, mjd0 + 1.0, mjd0 + 3.0, mjd0 + 3.01, mjd0 + 7.0],
        "band": ["u", "g", "r", "i", "z", "Y"],
        "mag": [18.0, 17.6, 17.5, 18.9, 18.8, 21.0],
        "dmag": [0.05, 0.03, 0.03, 0.04, 0.05, 0.1],
        "zpt": [30.0] * 6,
    })
    gemini = pd.DataFrame({
        "mjd": [mjd0 + 1.0, mjd0 + 3.02],
        "band": ["Ks", "H"],
        "mag": [18.2, 18.1],
        "dmag": [0.08, 0.06],
    })
    decam_path, gemini_path = tmp_path / "decam.csv", tmp_path / "gemini.csv"
    decam.to_csv(decam_path, index=False)
    gemini.to_csv(gemini_path, index=False)
    return decam_path, gemini_path


def test_quasi_bolometric_matches_original(load_original, synthetic_photometry):
    ns = load_original("opacity_study_at2017gfo.py", "# ── Run simulations")
    ref = ns["load_at2017gfo"](*synthetic_photometry)
    new = at2017gfo_quasi_bolometric(*synthetic_photometry)
    for a, b in zip(new, ref):
        np.testing.assert_allclose(a, b, rtol=1e-14)
    t_days, L, L_err = new
    np.testing.assert_allclose(t_days, [1.0, 3.0])      # day-7 epoch has one band only
    assert np.all(L > 0) and np.all(L_err > 0)


def test_load_metzger_fig9_handles_header_variants(tmp_path):
    (tmp_path / "Blue_Uband.csv").write_text("x, y\n2.0,21.5\n0.5,20.0\n")
    (tmp_path / "Red_Kband.csv").write_text("1.0,24.0\n5.0,21.0\n")      # no header
    data = load_metzger_fig9(tmp_path)
    assert set(data["blue"]) == {"U"} and set(data["red"]) == {"K"}
    np.testing.assert_allclose(data["blue"]["U"]["x"], [0.5, 2.0])     # sorted by time
    np.testing.assert_allclose(data["red"]["K"]["y"], [24.0, 21.0])
    assert load_metzger_fig9(tmp_path / "missing") == {"blue": {}, "red": {}}
