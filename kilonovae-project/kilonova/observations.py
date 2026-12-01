"""Observational comparison data: AT2017gfo photometry and Metzger (2019) Fig. 9.

Neither dataset is redistributed with this repository; ``data/README.md``
describes where each file goes and its expected format.  Both loaders
return empty results (rather than raising) when files are missing, so the
figure scripts still run and simply omit the overlay.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .constants import BAND_ORDER, C, MPC

__all__ = [
    "AT2017GFO_BAND_FREQUENCIES",
    "AT2017GFO_DISTANCE",
    "GW170817_MJD",
    "at2017gfo_quasi_bolometric",
    "load_metzger_fig9",
]

#: Effective frequencies [Hz] of the DECam (u, g, r, i, z, Y) and Gemini
#: (H, Ks) filters, from central wavelengths of 354, 476, 628, 762, 905,
#: 1020, 1635 and 2160 nm (Bessell & Murphy 2012; Tonry et al. 2012; 2MASS).
AT2017GFO_BAND_FREQUENCIES = {
    "u": C / (354e-7),
    "g": C / (476e-7),
    "r": C / (628e-7),
    "i": C / (762e-7),
    "z": C / (905e-7),
    "Y": C / (1020e-7),
    "H": C / (1635e-7),
    "Ks": C / (2160e-7),
}

#: GW170817 merger (trigger) time [MJD].
GW170817_MJD = 57982.529

#: Luminosity distance to NGC 4993, the host of AT2017gfo, adopted in the
#: dissertation [cm].
AT2017GFO_DISTANCE = 40.0 * MPC


def at2017gfo_quasi_bolometric(decam_path, gemini_path, mjd_merger=GW170817_MJD,
                               D_L=AT2017GFO_DISTANCE, epoch_width=0.05
                               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Quasi-bolometric light curve of AT2017gfo from multi-band photometry.

    For each epoch the observed spectral energy distribution is integrated
    over frequency with the trapezium rule,

    .. math:: L_{\rm qbol} = 4\pi D_L^2 \int F_\nu\, d\nu,
              \qquad F_\nu = 3631\,{\rm Jy}\times10^{-m_{\rm AB}/2.5},

    using every band observed within the epoch.  Photometric errors are
    propagated linearly through the trapezium weights.  Because only the
    observed u-Ks window is integrated, L_qbol is a lower limit on the true
    bolometric luminosity, increasingly so at late times as the SED moves
    redward of Ks.

    Parameters
    ----------
    decam_path, gemini_path : str or Path
        CSV files with at least the columns ``mjd``, ``band``, ``mag`` (AB)
        and ``dmag``.  Bands not in :data:`AT2017GFO_BAND_FREQUENCIES` are
        ignored.
    mjd_merger : float, optional
        Merger time [MJD]; default GW170817.
    D_L : float, optional
        Luminosity distance [cm]; default 40 Mpc.
    epoch_width : float, optional
        Observations are grouped into epochs by rounding the time since
        merger to multiples of this width [days] (default 0.05 d).

    Returns
    -------
    t_days, L_qbol, L_err : ndarray
        Epoch [days since merger], quasi-bolometric luminosity and its
        1-sigma uncertainty [erg s^-1].  Epochs with fewer than two bands
        are skipped.
    """
    decam = pd.read_csv(decam_path)
    gemini = pd.read_csv(gemini_path)

    decam["t_day"] = decam["mjd"] - mjd_merger
    gemini["t_day"] = gemini["mjd"] - mjd_merger

    # AB magnitude -> F_nu [Jy], with first-order error propagation.
    JY_ZERO = 3631.0
    for df in (decam, gemini):
        df["fnu_jy"] = JY_ZERO * 10.**(-df["mag"] / 2.5)
        df["fnu_err"] = df["fnu_jy"] * (np.log(10.) / 2.5) * df["dmag"]

    cols = ["t_day", "band", "fnu_jy", "fnu_err"]
    all_data = pd.concat([decam[cols], gemini[cols]], ignore_index=True)
    all_data = all_data[all_data["band"].isin(AT2017GFO_BAND_FREQUENCIES)].copy()
    all_data["nu"] = all_data["band"].map(AT2017GFO_BAND_FREQUENCIES)

    # Group same-night observations into epochs.
    all_data["epoch"] = (all_data["t_day"] / epoch_width).round() * epoch_width

    results = []
    for epoch, grp in all_data.groupby("epoch"):
        grp = grp.sort_values("nu")
        if len(grp) < 2:
            continue                       # need at least two bands to integrate

        nu_arr = grp["nu"].values
        fnu_arr = grp["fnu_jy"].values * 1e-23    # Jy -> erg s^-1 cm^-2 Hz^-1
        err_arr = grp["fnu_err"].values * 1e-23

        L = 4. * np.pi * D_L**2 * np.trapezoid(fnu_arr, nu_arr)

        # Trapezium weights for linear error propagation.
        dnu = np.diff(nu_arr)
        w = np.zeros_like(nu_arr)
        w[0] += 0.5 * dnu[0]
        w[-1] += 0.5 * dnu[-1]
        for k in range(1, len(dnu)):
            w[k] += 0.5 * (dnu[k - 1] + dnu[k])
        L_err = 4. * np.pi * D_L**2 * np.sqrt(np.sum((w * err_arr)**2))

        results.append((epoch, L, L_err))

    if not results:
        empty = np.array([])
        return empty, empty, empty
    results = np.array(results)
    return results[:, 0], results[:, 1], results[:, 2]


def _read_digitised_curve(path: Path) -> pd.DataFrame:
    """Read a two-column digitised curve (time [days], AB magnitude).

    Accepts WebPlotDigitizer-style CSVs with a header such as ``x, y``
    (a leading space in the header is tolerated) or no header at all.
    """
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [str(col).strip().lower() for col in df.columns]
    if not {"x", "y"} <= set(df.columns):
        df = pd.read_csv(path, header=None, skipinitialspace=True).iloc[:, :2]
        df.columns = ["x", "y"]
    return df[["x", "y"]].astype(float).sort_values("x").reset_index(drop=True)


def load_metzger_fig9(directory) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Load the digitised light curves of Metzger (2019), Fig. 9.

    Fig. 9 of Metzger (2019) shows the toy-model light curves for
    M = 1e-2 M_sun, v0 = 0.1c, beta = 3 at 100 Mpc: a lanthanide-rich "red"
    kilonova (kappa = 20 cm^2 g^-1, left panel) and a lanthanide-free "blue"
    kilonova (kappa = 1 cm^2 g^-1, right panel).

    Parameters
    ----------
    directory : str or Path
        Folder containing ``Blue_<band>band.csv`` and ``Red_<band>band.csv``
        for bands U, V, R, I, J, K (any subset), each with columns
        ``x`` (days since merger) and ``y`` (AB magnitude).

    Returns
    -------
    dict
        ``{"blue": {band: DataFrame}, "red": {band: DataFrame}}``; bands
        whose file is missing are absent.
    """
    directory = Path(directory)
    out: Dict[str, Dict[str, pd.DataFrame]] = {"blue": {}, "red": {}}
    for panel, prefix in (("blue", "Blue"), ("red", "Red")):
        for band in BAND_ORDER:
            path = directory / f"{prefix}_{band}band.csv"
            if path.is_file():
                out[panel][band] = _read_digitised_curve(path)
    return out
