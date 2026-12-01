"""Physical constants (cgs) and photometric band definitions.

The numerical values are exactly those used in the dissertation code, so
the published results are reproduced to machine precision.  The Boltzmann
and Planck constants are the CODATA-1986 values used in the original
scripts; they differ from the exact SI-2019 values in the sixth significant
figure, which is far below any other uncertainty in the model.

All quantities are in cgs units.
"""

import numpy as np

#: Solar mass [g].
M_SUN = 1.98892e33

#: Speed of light in vacuum [cm s^-1].
C = 2.99792458e10

#: Boltzmann constant [erg K^-1].
K_B = 1.380658e-16

#: Planck constant [erg s].
H_PLANCK = 6.6260755e-27

#: Stefan-Boltzmann constant derived from k_B, h and c [erg cm^-2 s^-1 K^-4].
SIGMA_SB = 2.0 * np.pi**5 * K_B**4 / (15.0 * C**2 * H_PLANCK**3)

#: One kilometre [cm].
KM = 1e5

#: One day [s].
DAY = 86400.0

#: One megaparsec [cm].
MPC = 3.0857e24

#: One gigayear [yr].
GYR_IN_YR = 1e9

#: One jansky [erg s^-1 cm^-2 Hz^-1].
JANSKY = 1e-23

#: AB-magnitude zero point [Jy]: m_AB = -2.5 log10(F_nu / 3631 Jy).
AB_ZERO_POINT_JY = 3631.0

#: Representative (central) frequencies of the Johnson-Cousins U, V, R, I and
#: near-infrared J, K photometric bands [Hz], as used in the dissertation.
#: Equivalent wavelengths: U 366 nm, V 551 nm, R 657 nm, I 806 nm,
#: J 1.25 um, K 2.19 um.
BAND_FREQUENCIES = {
    "U": 8.2e14,
    "V": 5.44e14,
    "R": 4.56e14,
    "I": 3.72e14,
    "J": 2.4e14,
    "K": 1.37e14,
}

#: Band order used for plotting (increasing wavelength).
BAND_ORDER = ("U", "V", "R", "I", "J", "K")
