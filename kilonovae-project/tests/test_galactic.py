"""Tests of the galactic r-process budget."""

import numpy as np
import pytest
from scipy.special import gamma

from kilonova.galactic import (SFR_Z0, load_galaxy_epochs, madau_dickinson_sfr,
                               schechter_luminosity_density, sfr_ratio_table,
                               simulate_galactic_r_process)

GALAXY = [(0.0, 2.0, 2e10), (2.0, 8.0, 5e10), (8.0, 13.6, 6e10)]


@pytest.fixture(scope="module")
def original(load_original):
    return load_original("galaxy_bns_merger_estimate.py", 'if __name__ == "__main__":')


def test_madau_dickinson_shape():
    assert SFR_Z0 == pytest.approx(0.015 / (1 + (1 / 2.9)**5.6))
    z = np.linspace(0, 6, 6001)
    psi = madau_dickinson_sfr(z)
    assert z[np.argmax(psi)] == pytest.approx(1.86, abs=0.02)
    assert psi.max() / SFR_Z0 == pytest.approx(8.9, abs=0.2)


def test_schechter_luminosity_density():
    L_star = 10**(0.4 * (3.39 + 23.39))
    assert schechter_luminosity_density() == pytest.approx(1.16e-2 * L_star * gamma(0.91))


def test_constant_luminosity_reproduces_local_rate():
    """With constant L and no SFR scaling, the DTD normalisation makes the mean
    merger rate over 0-13.6 Gyr equal to the local rate per unit luminosity."""
    L = 5e10
    res = simulate_galactic_r_process([(0.0, 13.6, L)], apply_sfr_correction=False)
    rate_per_L = 190.0 / (schechter_luminosity_density() * 1e9)
    expected = L * rate_per_L * 13.6e9
    assert res.total_mergers == pytest.approx(expected, rel=1e-2)
    assert res.total_r_mass == pytest.approx(0.038 * res.total_mergers, rel=1e-12)
    assert np.all(np.diff(res.cumulative_r_mass) > 0)


def test_matches_original_corrected_function_without_sfr(original):
    ref = original["simulate_galactic_r_process_corrected"](GALAXY, apply_sfr_correction=False)
    new = simulate_galactic_r_process(GALAXY, apply_sfr_correction=False).as_tuple()
    assert new[0] == ref[0]
    assert new[1] == ref[1]
    np.testing.assert_array_equal(new[2], ref[2])
    np.testing.assert_array_equal(new[3], ref[3])


def test_close_to_original_constant_rate_function(original):
    """The first version accumulated time by repeated addition; the results
    differ only at the level of that round-off (and possibly one step)."""
    ref_mergers, ref_mass, _, _ = original["simulate_galactic_r_process_optimized"](GALAXY)
    res = simulate_galactic_r_process(GALAXY, apply_sfr_correction=False)
    assert res.total_mergers == pytest.approx(ref_mergers, rel=1e-4)
    assert res.total_r_mass == pytest.approx(ref_mass, rel=1e-4)


def test_sfr_ratio_table_coarse_grid():
    ratios = sfr_ratio_table(t_min_gyr=0.02, t_max_gyr=13.6, dt_gyr=0.25)
    t = np.arange(0.02, 13.6, 0.25)
    assert ratios.shape == t.shape
    assert np.all(ratios > 0)
    assert ratios[-1] == pytest.approx(1.0, abs=0.01)           # present day
    assert 2.5 < t[np.argmax(ratios)] < 4.5                       # cosmic noon, z ~ 2
    assert ratios.max() == pytest.approx(8.9, abs=0.3)
    assert not ratios.flags.writeable


def test_sfr_correction_increases_early_mergers():
    no_sfr = simulate_galactic_r_process(GALAXY, apply_sfr_correction=False, dt_myr=250)
    with_sfr = simulate_galactic_r_process(GALAXY, apply_sfr_correction=True, dt_myr=250)
    assert with_sfr.total_mergers > no_sfr.total_mergers


def test_load_galaxy_epochs(tmp_path):
    path = tmp_path / "toy.csv"
    path.write_text("# source: test\nt_start_gyr,t_end_gyr,luminosity_lsun\n"
                    "0,2,1e9\n2,13.6,3e9\n")
    assert load_galaxy_epochs(path) == [(0.0, 2.0, 1e9), (2.0, 13.6, 3e9)]
    bad = tmp_path / "bad.csv"
    bad.write_text("t_start_gyr,t_end_gyr\n0,1\n")
    with pytest.raises(ValueError):
        load_galaxy_epochs(bad)
