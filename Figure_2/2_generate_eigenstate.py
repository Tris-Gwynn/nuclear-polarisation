"""Paper Fig. 2: singlet yield for B || z with the nucleus prepared along +z, 0, -z.

Singlet yield Phi_S(B0) for one spin-1/2 nucleus on the donor with the rhombic
hyperfine tensor of Eq. (4), A1 = diag(1.0, -0.25, -0.5) mT, and the field
along the z principal axis. The nucleus is fully polarised along +z (Pz = +1),
unpolarised (Pz = 0) or fully polarised along -z (Pz = -1).

Yields come from propagating Eq. (19) to t_max = 5/k, Eq. (22), through
RPMBuilder.yield_. J = D = 0 and k_S = k_T = 1 us^-1. The sweep uses the same
5000-point grid from 0 to 1 mT as Fig. 1.

The last lines print the largest deviation from the midpoint relation,
Eq. (13), Phi_S(0) = [Phi_S(+P) + Phi_S(-P)] / 2, quoted in Sec. III A.

Input:  none
Output: Figure_2/figure2_data.npz, with keys B0_values, curve_plus,
        curve_zero and curve_minus
"""
import sys
sys.path.insert(0, "/home/tristengwynn/nuclear-polarisation/RPM_System")

import numpy as np
from tqdm import tqdm
from RPM_Experiment_Builder import RPMBuilder

# ----------------------------------------------------------------------
# Fixed physical parameters (must match Fig. 1)
# ----------------------------------------------------------------------
D_SPINS = [0.5]
A_SPINS = []

A_TENSOR_D = [np.diag([1.0, -0.25, -0.5])]
A_TENSOR_A = []

D_TENSOR = None
J_EX = 0.0

K_S = 1.0                 # must match Fig. 1
K_T = 1.0                 # must match Fig. 1
K_R = 0.0

USE_CISS = False
CHI_PERCENT = 0.0

# B parallel z
THETA, PHI = 0.0, 0.0

# ----------------------------------------------------------------------
# B0 sweep (same grid as Fig. 1)
# ----------------------------------------------------------------------
B0_MIN = 0.0
B0_MAX = 1.0
N_B0 = 5000

OUTPUT_FILE = "Figure_2/figure2_data.npz"

# ----------------------------------------------------------------------
builder = RPMBuilder(
    d_spins=D_SPINS, a_spins=A_SPINS,
    a_tensor_d=A_TENSOR_D, a_tensor_a=A_TENSOR_A,
    d_tensor=D_TENSOR, j_ex=J_EX,
    k_s=K_S, k_t=K_T, k_r=K_R,
    use_ciss=USE_CISS, chi_percent=CHI_PERCENT
)


def phi_s(B0, p_val):
    """Singlet yield Phi_S, Eq. (21), for polarisation p_val along z."""
    S_sh, Tp_sh, T0_sh, Tm_sh = builder.yield_(
        B0, p_val=p_val, pol_axis='z', theta=THETA, phi=PHI
    )
    return S_sh


B0_values = np.linspace(B0_MIN, B0_MAX, N_B0)
curve_plus = np.zeros(N_B0)
curve_zero = np.zeros(N_B0)
curve_minus = np.zeros(N_B0)

for i, B0 in enumerate(tqdm(B0_values, desc="Figure 2 sweep")):
    curve_plus[i] = phi_s(B0, +1.0)
    curve_zero[i] = phi_s(B0, 0.0)
    curve_minus[i] = phi_s(B0, -1.0)

np.savez(
    OUTPUT_FILE,
    B0_values=B0_values,
    curve_plus=curve_plus,
    curve_zero=curve_zero,
    curve_minus=curve_minus,
)
print(f"Saved to {OUTPUT_FILE}")

# Midpoint relation, Eq. (13)
midpoint_check = np.abs(curve_zero - 0.5 * (curve_plus + curve_minus))
print(f"Max deviation from exact midpoint: {midpoint_check.max():.3e}")