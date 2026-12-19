"""Paper Fig. 3: change in singlet yield for an off-axis field.

Singlet yield Phi_S(B0) for one spin-1/2 nucleus on the donor with the rhombic
hyperfine tensor of Eq. (4), A1 = diag(1.0, -0.25, -0.5) mT, and the field
directed off the principal axes at theta = phi = pi/4 (Eq. 5). The nucleus is
unpolarised (P0) or completely polarised along x, y or z (Px, Py, Pz). The plot
script forms Delta Phi_alpha = Phi_S(P_alpha = 1) - Phi_S(0), Eq. (12).

With the field off-axis, the pi-rotation symmetry of Eqs. (23), (24) is lost,
so polarisation along all three axes can change the yield (Sec. III C).

Yields come from propagating Eq. (19) to t_max = 5/k, Eq. (22), through
RPMBuilder.yield_. J = D = 0 and k_S = k_T = 1 us^-1. The sweep uses the same
5000-point grid from 0 to 1 mT as Figs. 1 and 2.

Input:  none
Output: Figure_3/figure3_data.npz, with keys B0_values, P0, Px, Py and Pz
"""
import sys
sys.path.insert(0, "/home/tristengwynn/nuclear-polarisation/RPM_System")

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from RPM_Experiment_Builder import RPMBuilder

# ----------------------------------------------------------------------
# Fixed physical parameters (must match Figs. 1 and 2)
# ----------------------------------------------------------------------
D_SPINS = [0.5]
A_SPINS = []

A_TENSOR_D = [np.diag([1.0, -0.25, -0.5])]
A_TENSOR_A = []

D_TENSOR = None
J_EX = 0.0

K_S = 1.0                 # must match Figs. 1 and 2
K_T = 1.0                 # must match Figs. 1 and 2
K_R = 0.0

USE_CISS = False
CHI_PERCENT = 0.0

# Off-axis field orientation, (theta, phi) in the hyperfine principal-axis
# frame, Eq. (5)
THETA, PHI = np.pi / 4, np.pi / 4

# ----------------------------------------------------------------------
# B0 sweep (same grid as Figs. 1 and 2)
# ----------------------------------------------------------------------
B0_MIN = 0.0
B0_MAX = 1.0
N_B0 = 5000

OUTPUT_FILE = "Figure_3/figure3_data.npz"

N_WORKERS = 4   # one preparation per worker

# Polarisation preparations: (p_val, pol_axis)
# p_val is the magnitude |P| and pol_axis the direction (Eq. 9).
PREPARATIONS = {
    "P0": (0.0, 'z'),   # axis irrelevant when p_val = 0
    "Px": (1.0, 'x'),
    "Py": (1.0, 'y'),
    "Pz": (1.0, 'z'),
}

# ----------------------------------------------------------------------
# Worker setup: each process builds its own RPMBuilder once, rather than
# pickling a builder (with qutip Qobj c_ops/pop_ops) for every task.
# ----------------------------------------------------------------------
_worker_builder = None


def _init_worker():
    global _worker_builder
    _worker_builder = RPMBuilder(
        d_spins=D_SPINS, a_spins=A_SPINS,
        a_tensor_d=A_TENSOR_D, a_tensor_a=A_TENSOR_A,
        d_tensor=D_TENSOR, j_ex=J_EX,
        k_s=K_S, k_t=K_T, k_r=K_R,
        use_ciss=USE_CISS, chi_percent=CHI_PERCENT
    )


def _compute_curve(task):
    """Runs the full B0 sweep for one preparation on a single worker."""
    prep_label, p_val, pol_axis, B0_values = task
    curve = np.zeros(len(B0_values))
    for i, B0 in enumerate(B0_values):
        # yield_ returns the four shelf yields. Only the singlet yield Phi_S
        # (Eq. 21) is stored.
        S_sh, Tp_sh, T0_sh, Tm_sh = _worker_builder.yield_(
            B0, p_val=p_val, pol_axis=pol_axis, theta=THETA, phi=PHI
        )
        curve[i] = S_sh
    return prep_label, curve


if __name__ == "__main__":
    B0_values = np.linspace(B0_MIN, B0_MAX, N_B0)

    # One task per preparation: 4 curves
    tasks = [
        (prep_label, p_val, pol_axis, B0_values)
        for prep_label, (p_val, pol_axis) in PREPARATIONS.items()
    ]

    results = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as executor:
        for prep_label, curve in tqdm(
            executor.map(_compute_curve, tasks), total=len(tasks)
        ):
            results[prep_label] = curve

    np.savez(OUTPUT_FILE, B0_values=B0_values, **results)
    print(f"Saved to {OUTPUT_FILE}")