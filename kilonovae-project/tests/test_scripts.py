"""Smoke tests: every figure script runs end to end and writes its outputs."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"

EXPECTED = {
    "01_fiducial_lightcurves.py": ["fig01_lightcurves_kappa1.png",
                                   "fig01_lightcurves_kappa20.png", "fig01_bolometric.png"],
    "02_metzger_fig9_comparison.py": ["fig02_metzger_fig9_comparison.png"],
    "03_single_zone_comparison.py": ["fig03_single_zone_comparison.png"],
    "04_rprocess_vs_magnetar.py": ["fig04_rprocess_vs_magnetar_bands.png",
                                   "fig04_rprocess_vs_magnetar_bolometric.png"],
    "05_magnetar_field_comparison.py": ["fig05_magnetar_B_kappa20.png",
                                        "fig05_magnetar_B_kappa1.png"],
    "06_opacity_study_multiband.py": ["fig06_opacity_study_multiband.png"],
    "07_opacity_study_bolometric.py": ["fig07_opacity_study_bolometric.png"],
}


def run(script, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)],
                          capture_output=True, text=True, cwd=REPO_ROOT, timeout=600)


@pytest.mark.parametrize("script", sorted(EXPECTED))
def test_figure_script_runs(script, tmp_path):
    proc = run(script, "--outdir", tmp_path / "fig", "--results", tmp_path / "res")
    assert proc.returncode == 0, proc.stderr
    for name in EXPECTED[script]:
        assert (tmp_path / "fig" / name).is_file()
        assert (tmp_path / "fig" / name.replace(".png", ".pdf")).is_file()


def test_galactic_script_skips_without_tables(tmp_path):
    proc = run("08_galactic_r_process.py", "--galaxy-dir", tmp_path,
               "--outdir", tmp_path / "fig", "--results", tmp_path / "res")
    assert proc.returncode == 3
    assert "SKIPPED" in proc.stdout


def test_galactic_script_runs_with_a_table(tmp_path):
    gal = tmp_path / "galaxies"
    gal.mkdir()
    (gal / "toy_galaxy.csv").write_text(
        "t_start_gyr,t_end_gyr,luminosity_lsun\n0,3,1e10\n3,13.6,4e10\n")
    proc = run("08_galactic_r_process.py", "--galaxy-dir", gal, "--no-sfr-correction",
               "--outdir", tmp_path / "fig", "--results", tmp_path / "res")
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "fig" / "fig08_galactic_r_process.png").is_file()
    assert (tmp_path / "res" / "fig08_galactic_r_process.csv").is_file()
