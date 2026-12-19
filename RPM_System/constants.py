"""Physical constants for the radical pair simulations.

Unit convention (hbar = 1)
    Magnetic fields, hyperfine couplings, J and D are quoted in mT ("field
    equivalent units", paper Sec. II A). Multiplying by a gyromagnetic ratio in
    rad us^-1 mT^-1 gives an angular frequency. Hamiltonians are therefore in
    rad us^-1 and reaction rates are in us^-1.
"""
import numpy as np

# Electron gyromagnetic ratio, gamma = 2*pi*28 rad us^-1 mT^-1 (paper Sec. II A).
GYRO_E = 28 * 2 * np.pi

# Proton (0.04258 MHz/mT) and 14N (0.003077 MHz/mT) gyromagnetic ratios in
# rad us^-1 mT^-1. Neither is used in RPM_System, since nuclear Zeeman terms are
# neglected in the paper (Sec. II A).
GYRO_H1 = 0.04258 * 2 * np.pi
GYRO_N14 = 0.003077 * 2 * np.pi