"""Physical consistency tests of the heating prescriptions and the integrator."""

import numpy as np
import pytest
from scipy.integrate import quad

from kilonova import (C, DAY, M_SUN, Magnetar, r_process_mass_fraction,
                      r_process_specific_heating, run_kilonova_model,
                      thermalisation_efficiency)


# --------------------------------------------------------------- heating
def test_thermalisation_limits_and_monotonicity():
    assert thermalisation_efficiency(1e-3) == pytest.approx(0.72, abs=1e-3)
    t = np.geomspace(1e-2, 100, 500) * DAY
    eps = thermalisation_efficiency(t)
    assert np.all(np.diff(eps) < 0)
    assert 0.45 < thermalisation_efficiency(1 * DAY) < 0.6       # ~0.5 at 1 d
    assert thermalisation_efficiency(7 * DAY) < 0.3              # 0.23 after a week


def test_late_time_heating_power_law():
    t = 3 * DAY
    ratio = r_process_specific_heating(2 * t) / r_process_specific_heating(t)
    eps_ratio = thermalisation_efficiency(2 * t) / thermalisation_efficiency(t)
    assert ratio == pytest.approx(2**-1.3 * eps_ratio, rel=1e-12)


def test_heating_scalar_and_array_agree():
    t = np.array([0.01, 0.5, 0.99, 1.0, 10.0, DAY, 10 * DAY])
    arr = r_process_specific_heating(t)
    for ti, ai in zip(t, arr):
        assert r_process_specific_heating(ti) == pytest.approx(ai, rel=1e-14)
    assert np.all(arr > 0)


def test_r_process_mass_fraction_limits():
    M_n, Y_e = 1e-4 * M_SUN, 0.2
    assert r_process_mass_fraction(1e6 * M_n, M_n, Y_e) == pytest.approx(1.0, abs=1e-6)
    assert r_process_mass_fraction(1e-6 * M_n, M_n, Y_e) == pytest.approx(Y_e, abs=1e-6)


# --------------------------------------------------------------- magnetar
def test_magnetar_spin_down_scalings():
    m15, m16 = Magnetar(B=1e15), Magnetar(B=1e16)
    assert m15.spin_down_time == pytest.approx(1835.8, rel=1e-4)
    assert m15.spin_down_time / m16.spin_down_time == pytest.approx(100.0, rel=1e-12)
    slow = Magnetar(B=1e15, P0=1.4e-3)
    assert slow.spin_down_time / m15.spin_down_time == pytest.approx(4.0, rel=1e-12)
    # E_rot = I Omega^2 / 2 with I = 0.4 M R^2 = 1.83e45 g cm^2.
    assert m15.rotational_energy == pytest.approx(7.37e52, rel=1e-3)


def test_spin_down_energy_integrates_to_rotational_energy():
    mag = Magnetar(B=1e15)
    E, _ = quad(mag.spin_down_luminosity, 0, np.inf, limit=200)
    assert E == pytest.approx(mag.rotational_energy, rel=1e-6)


def test_magnetar_thermalisation_efficiency():
    mag = Magnetar(B=1e15)
    t_sd = mag.spin_down_time
    assert mag.thermalisation_efficiency(0.5 * t_sd) == 1.0
    assert mag.thermalisation_efficiency(4 * t_sd) == pytest.approx(0.5, rel=1e-12)
    arr = mag.thermalisation_efficiency(np.array([0.0, 0.5, 4.0]) * t_sd)
    np.testing.assert_allclose(arr, [1.0, 1.0, 0.5])


# --------------------------------------------------------------- integrator
@pytest.fixture(scope="module")
def red():
    return run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20)


@pytest.fixture(scope="module")
def blue():
    return run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=1)


def test_shell_masses(red):
    # Riemann sum of dM_v approximates M [1 - (v_max/v0)^-beta] = M (1 - 1/27).
    total = red.dM_v.sum()
    assert total == pytest.approx(1e-2 * M_SUN * (1 - 3.0**-3), rel=0.05)
    np.testing.assert_allclose(red.M_v[0], 1e-2 * M_SUN)


@pytest.mark.parametrize("magnetar", [None, Magnetar(B=1e15)])
def test_discrete_energy_conservation(magnetar):
    """The implicit update conserves energy exactly at the discrete level:

    E(0) + sum Q dt = E(end) + sum (adiabatic losses) dt + sum L dt.
    """
    res = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20, magnetar=magnetar)
    dt = np.diff(res.t)
    E = res.E_shells
    adiabatic = np.sum(E[:, 1:] * res.v[:, None] / res.R[:, 1:] * dt, axis=0)
    radiated = np.sum(res.L_shells[:, 1:] * dt, axis=0)
    heating = res.Q_tot[1:] * dt
    budget_in = E[:, 0].sum() + heating.sum()
    budget_out = E[:, -1].sum() + adiabatic.sum() + radiated.sum()
    assert budget_out == pytest.approx(budget_in, rel=1e-10)
    assert radiated.sum() < budget_in


def test_luminosity_positive_and_photosphere_inside_ejecta(red):
    assert np.all(red.L_tot > 0)
    assert np.all(np.isfinite(red.L_tot))
    R_min, R_max = red.R.min(axis=0), red.R.max(axis=0)
    assert np.all((red.R_ph >= R_min) & (red.R_ph <= R_max))


def test_opacity_delays_and_dims_rprocess_peak(red, blue):
    """r-process only: higher kappa -> later, fainter peak (Arnett's law)."""
    t_red, L_red = red.peak()
    t_blue, L_blue = blue.peak()
    assert t_red > t_blue
    assert L_red < L_blue
    assert red.T_eff[np.searchsorted(red.t_days, 2.0)] < blue.T_eff[np.searchsorted(blue.t_days, 2.0)]


def test_magnetar_only_adds_luminosity(red):
    """The energy equation is linear in dE_v with identical loss terms, so extra
    heating can only increase the luminosity at every time."""
    boosted = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20, magnetar=Magnetar(B=1e15))
    assert np.all(boosted.L_tot >= red.L_tot)
    assert boosted.peak()[1] > 100 * red.peak()[1]


def test_more_mass_later_peak():
    light = run_kilonova_model(M_ej=1e-3 * M_SUN, kappa=5)
    heavy = run_kilonova_model(M_ej=1e-1 * M_SUN, kappa=5)
    assert heavy.peak()[0] > light.peak()[0]


def test_time_step_convergence(red):
    """Halving the time step changes the bolometric peak by < 1%."""
    fine = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20, n_steps=4000)
    assert fine.peak()[1] == pytest.approx(red.peak()[1], rel=1e-2)


def test_default_velocity_range():
    res = run_kilonova_model(n_shells=10, n_steps=50)
    assert res.v[0] == pytest.approx(0.1 * C)
    assert res.v[-1] == pytest.approx(0.3 * C)


def test_shell_number_convergence(red):
    """Doubling the number of layers changes the bolometric peak by < 1%."""
    fine = run_kilonova_model(M_ej=1e-2 * M_SUN, kappa=20, n_shells=200)
    assert fine.peak()[1] == pytest.approx(red.peak()[1], rel=1e-2)
