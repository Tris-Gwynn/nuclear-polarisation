"""Paper Fig. 6: two identically prepared nuclei on the donor.

Singlet yield Phi_S(B0) for two spin-1/2 nuclei coupled to the donor radical,
with coaxial hyperfine tensors A1 = diag(1.0, -0.25, -0.5) mT and A2 = lambda A1
(Sec. III E), for lambda = 0, 0.25, 0.5, 0.75, 1. The field is off-axis at
theta = phi = pi/4, as in Fig. 3. Both nuclei receive the same polarisation
vector, so the initial state is the product state of Eq. (15), whose expansion,
Eq. (16), contains terms quadratic in P.

Preparations: unpolarised (P0), complete polarisation along x, y, +z (Px, Py,
Pz) and along -z (Pz_minus). The -z preparation gives the midpoint deviation
delta_mid of Eq. (32), which is nonzero only through the quadratic terms.

Yields come from propagating Eq. (19) to t_max = 5/k, Eq. (22), through
RPMBuilder.yield_. J = D = 0 and k_S = k_T = 1 us^-1. The sweep uses the same
5000-point grid from 0 to 1 mT as Figs. 1 to 3.

Input:  none
Output: Figure_6/figure6_data.npz, with B0_values and one key per curve named
        "lambda_<value>_<preparation>", for example "lambda_0.50_Pz"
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
# Fixed physical parameters (must match Figs. 1 to 3)
# ----------------------------------------------------------------------
A1 = np.diag([1.0, -0.25, -0.5])   # mT

D_TENSOR = None
J_EX = 0.0

K_S = 1.0                 # must match Figs. 1 to 3
K_T = 1.0                 # must match Figs. 1 to 3
K_R = 0.0

USE_CISS = False
CHI_PERCENT = 0.0

THETA_FIELD, PHI_FIELD = np.pi / 4, np.pi / 4   # off-axis, as in Fig. 3

# ----------------------------------------------------------------------
# B0 sweep (same grid as Figs. 1 to 3)
# ----------------------------------------------------------------------
B0_MIN = 0.0
B0_MAX = 1.0
N_B0 = 5000

OUTPUT_FILE = "Figure_6/figure6_data.npz"

LAMBDA_VALUES = [0.00, 0.25, 0.50, 0.75, 1.00]   # A2 = lambda * A1

N_WORKERS = 28   

# ----------------------------------------------------------------------
# One builder per lambda: two donor nuclei with tensors A1 and lambda A1
CASES = {
    f"lambda_{lam:.2f}": {"a_tensor_d": [A1, lam * A1]}
    for lam in LAMBDA_VALUES
}

# Polarisation preparations: (p_val, pol_axis), applied to both nuclei.
# p_val = -1 is complete polarisation along -pol_axis.
PREPARATIONS = {
    "P0": (0.0, "z"),   # axis irrelevant when p_val = 0
    "Px": (1.0, "x"),
    "Py": (1.0, "y"),
    "Pz": (1.0, "z"),
    "Pz_minus": (-1.0, "z"),
}

# ----------------------------------------------------------------------
_worker_builders = None   # dict: case_key -> RPMBuilder, built once per worker


def _init_worker():
    global _worker_builders
    _worker_builders = {
        case_key: RPMBuilder(
            d_spins=[0.5, 0.5], a_spins=[],
            a_tensor_d=case["a_tensor_d"], a_tensor_a=[],
            d_tensor=D_TENSOR, j_ex=J_EX,
            k_s=K_S, k_t=K_T, k_r=K_R,
            use_ciss=USE_CISS, chi_percent=CHI_PERCENT
        )
        for case_key, case in CASES.items()
    }


def _compute_curve(task):
    """Runs the full B0 sweep for one (lambda, preparation) combination. The
    same p_val and pol_axis are applied to both nuclei through initial_state."""
    case_key, prep_label, p_val, pol_axis, B0_values = task
    builder = _worker_builders[case_key]
    curve = np.zeros(len(B0_values))
    for i, B0 in enumerate(B0_values):
        # Only the singlet yield Phi_S (Eq. 21) is stored
        S_sh, Tp_sh, T0_sh, Tm_sh = builder.yield_(
            B0, p_val=p_val, pol_axis=pol_axis, theta=THETA_FIELD, phi=PHI_FIELD
        )
        curve[i] = S_sh
    return case_key, prep_label, curve


if __name__ == "__main__":
    B0_values = np.linspace(B0_MIN, B0_MAX, N_B0)

    tasks = [
        (case_key, prep_label, p_val, pol_axis, B0_values)
        for case_key in CASES
        for prep_label, (p_val, pol_axis) in PREPARATIONS.items()
    ]

    results = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as executor:
        for case_key, prep_label, curve in tqdm(
            executor.map(_compute_curve, tasks),
            total=len(tasks),
        ):
            results[f"{case_key}_{prep_label}"] = curve

    np.savez(OUTPUT_FILE, B0_values=B0_values, **results)
    print(f"Saved to {OUTPUT_FILE}")

    # Largest |Delta Phi_alpha| for each lambda, Eq. (12)
    print()
    for case_key in CASES:
        p0 = results[f"{case_key}_P0"]
        cx = results[f"{case_key}_Px"] - p0
        cy = results[f"{case_key}_Py"] - p0
        cz = results[f"{case_key}_Pz"] - p0
        print(f"{case_key}: max|c_x|={np.abs(cx).max():.4e}, "
              f"max|c_y|={np.abs(cy).max():.4e}, max|c_z|={np.abs(cz).max():.4e}")

    print()
    # Midpoint deviation, Eq. (32). It is nonzero only through the terms of
    # Eq. (16) quadratic in P, which vanish as lambda -> 0.
    print("Quadratic-term check (uses Pz as representative axis; per")
    print("the docstring, this is expected to vanish only as lambda -> 0):")
    for case_key in CASES:
        p0 = results[f"{case_key}_P0"]
        pz_plus = results[f"{case_key}_Pz"]
        pz_minus = results[f"{case_key}_Pz_minus"]
        dev = np.abs(p0 - 0.5 * (pz_plus + pz_minus)).max()
        print(f"{case_key}: max midpoint deviation = {dev:.3e}")