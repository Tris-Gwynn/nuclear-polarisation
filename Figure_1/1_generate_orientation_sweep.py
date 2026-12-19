"""Data for paper Fig. 1.

Singlet yield Phi_S(B0) for one spin-1/2 nucleus on the donor, coupled through
the rhombic hyperfine tensor of Eq. (4), A1 = diag(1.0, -0.25, -0.5) mT. The
field is applied along each hyperfine principal axis in turn (B || x, y, z) and
the nucleus is prepared in four ways: unpolarised (P0) and completely
polarised along x, y and z (Px, Py, Pz).

The plot script forms Delta Phi_alpha = Phi_S(P_alpha = 1) - Phi_S(0), Eq. (12).

Yields come from propagating Eq. (19) to t_max = 5/k, Eq. (22), through
RPMBuilder.yield_, and not from the closed form of Eq. (27). J = D = 0 and
k_S = k_T = 1 us^-1 (Secs. II A and II C). The sweep uses 5000 uniformly
spaced fields from 0 to 1 mT (Sec. II D).

Output: Figure_1/figure1_data.npz, with the key B0_values and one key per
curve named "<orientation>_<preparation>", for example "Bz_Pz".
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
# Fixed physical parameters (must match 1_eigen_search.py)
# ----------------------------------------------------------------------
D_SPINS = [0.5]          #donor nuclear spins
A_SPINS = []              #acceptor nuclear spins

A_TENSOR_D = [np.diag([1.0, -0.25, -0.5])]   # mT, one 3x3 tensor per donor nucleus
A_TENSOR_A = []                               # mT, one 3x3 tensor per acceptor nucleus

D_TENSOR = None           # J, D = 0 per spec
J_EX = 0.0

K_S = 1.0
K_T = 1.0
K_R = 0.0

USE_CISS = False
CHI_PERCENT = 0.0

# ----------------------------------------------------------------------
# B0 sweep (same grid as 1_eigen_search.py)
# B0 is the field magnitude in mT.
# ----------------------------------------------------------------------
B0_MIN = 0.0
B0_MAX = 1.0
N_B0 = 5000

OUTPUT_FILE = "Figure_1/figure1_data.npz"

N_WORKERS = 12

# ----------------------------------------------------------------------
# Field orientations: (theta, phi) per get_n_spin_zeeman convention
#   Bx = B0 sin(theta) cos(phi)
#   By = B0 sin(theta) sin(phi)
#   Bz = B0 cos(theta)
# The angles are measured in the hyperfine principal-axis frame (Eq. 5), so
# these three entries put the field along the x, y and z principal axes.
# ----------------------------------------------------------------------
ORIENTATIONS = {
    "Bx": (np.pi / 2, 0.0),
    "By": (np.pi / 2, np.pi / 2),
    "Bz": (0.0, 0.0),
}

# Polarisation preparations: (p_val, pol_axis)
# p_val is the magnitude |P| and pol_axis the direction of the prepared nuclear
# polarisation (Eq. 9). p_val = 1 is complete polarisation.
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
    """Runs the full B0 sweep for one (orientation, preparation) combination
    on a single worker."""
    orient_label, prep_label, theta, phi, p_val, pol_axis, B0_values = task
    curve = np.zeros(len(B0_values))
    for i, B0 in enumerate(B0_values):
        # yield_ returns the four shelf yields. Only the singlet yield Phi_S
        # (Eq. 21) is stored.
        S_sh, Tp_sh, T0_sh, Tm_sh = _worker_builder.yield_(
            B0, p_val=p_val, pol_axis=pol_axis, theta=theta, phi=phi
        )
        curve[i] = S_sh
    return orient_label, prep_label, curve


if __name__ == "__main__":
    B0_values = np.linspace(B0_MIN, B0_MAX, N_B0)

    # One task per (orientation, preparation) curve: 3 x 4 = 12 curves.
    tasks = [
        (orient_label, prep_label, theta, phi, p_val, pol_axis, B0_values)
        for orient_label, (theta, phi) in ORIENTATIONS.items()
        for prep_label, (p_val, pol_axis) in PREPARATIONS.items()
    ]

    results = {}

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as executor:
        for orient_label, prep_label, curve in tqdm(
            executor.map(_compute_curve, tasks), total=len(tasks)
        ):
            results[f"{orient_label}_{prep_label}"] = curve

    np.savez(OUTPUT_FILE, B0_values=B0_values, **results)
    print(f"Saved to {OUTPUT_FILE}")