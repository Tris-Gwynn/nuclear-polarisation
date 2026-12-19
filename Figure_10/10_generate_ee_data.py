"""Paper Fig. 10: exchange and electron-electron dipolar coupling.

Singlet yield Phi_S(B0) for one spin-1/2 nucleus on the donor with
A1 = diag(1.0, -0.25, -0.5) mT and the field off-axis at theta = phi = pi/4, as
in Fig. 3, for four electron-electron interactions:
    (a) baseline, J = 0 and D = 0 (Zeeman and hyperfine only, the Fig. 3 case);
    (b) exchange, J = 0.1 mT, Eq. (6);
    (c) dipolar, D0 = 0.1 mT with D = D0 diag(-2/3, -2/3, 4/3), Eqs. (7), (8);
    (d) exchange and dipolar together.
The dipolar tensor is given in the hyperfine principal-axis frame and is not
rotated. The nucleus is unpolarised (P0) or completely polarised along x, y or z.

Yields come from propagating Eq. (19) to t_max = 5/k, Eq. (22), through
RPMBuilder.yield_, with k_S = k_T = 1 us^-1. The sweep uses the same
5000-point grid from 0 to 1 mT as Fig. 3.

Input:  none
Output: Figure_10/figure10_data.npz, with B0_values and one key per curve named
        "<panel>_<preparation>", for example "b_exchange_Pz"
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
# Fixed physical parameters (must match the one-nucleus setup of Figs. 1 to 3)
# ----------------------------------------------------------------------
A1 = np.diag([1.0, -0.25, -0.5])   # mT, Eq. (4)

K_S = 1.0                 # must match Figs. 1 to 3
K_T = 1.0                 # must match Figs. 1 to 3
K_R = 0.0

USE_CISS = False
CHI_PERCENT = 0.0

THETA_FIELD, PHI_FIELD = np.pi / 4, np.pi / 4   # off-axis, as in Fig. 3


# Electron-electron couplings
J_VALUE = 0.1    # mT, exchange, Eq. (6)
D0_VALUE = 0.1   # mT, dipolar strength, Eq. (8)
D_TENSOR_ON = D0_VALUE * np.diag([-2/3, -2/3, 4/3])

# ----------------------------------------------------------------------
# B0 sweep (same grid as Fig. 3)
# ----------------------------------------------------------------------
B0_MIN = 0.0
B0_MAX = 1.0
N_B0 = 5000

OUTPUT_FILE = "Figure_10/figure10_data.npz"

N_WORKERS = 28   # match available cores; 16 tasks total so this caps naturally

# ----------------------------------------------------------------------
# One builder per panel of Fig. 10
PANELS = {
    "a_baseline":  {"j_ex": 0.0,      "d_tensor": None},
    "b_exchange":  {"j_ex": J_VALUE,  "d_tensor": None},
    "c_dipolar":   {"j_ex": 0.0,      "d_tensor": D_TENSOR_ON},
    "d_both":      {"j_ex": J_VALUE,  "d_tensor": D_TENSOR_ON},
}

# Polarisation vectors [Px, Py, Pz] of the donor nucleus (Eq. 9)
PREPARATIONS = {
    "P0": [0.0, 0.0, 0.0],
    "Px": [1.0, 0.0, 0.0],
    "Py": [0.0, 1.0, 0.0],
    "Pz": [0.0, 0.0, 1.0],
}

# ----------------------------------------------------------------------
_worker_builders = None   # dict: panel_key -> RPMBuilder, built once per worker


def _init_worker():
    global _worker_builders
    _worker_builders = {
        panel_key: RPMBuilder(
            d_spins=[0.5], a_spins=[],
            a_tensor_d=[A1], a_tensor_a=[],
            d_tensor=panel["d_tensor"], j_ex=panel["j_ex"],
            k_s=K_S, k_t=K_T, k_r=K_R,
            use_ciss=USE_CISS, chi_percent=CHI_PERCENT
        )
        for panel_key, panel in PANELS.items()
    }


def _compute_curve(task):
    """Runs the full B0 sweep for one (panel, preparation) combination."""
    panel_key, prep_label, p_vec, B0_values = task
    builder = _worker_builders[panel_key]
    curve = np.zeros(len(B0_values))
    for i, B0 in enumerate(B0_values):
        rho0 = builder.initial_state_custom(p_d=[p_vec], p_a=[])
        # Only the singlet yield Phi_S (Eq. 21) is stored
        S_sh, Tp_sh, T0_sh, Tm_sh = builder.yield_(
            B0, theta=THETA_FIELD, phi=PHI_FIELD, rho0=rho0
        )
        curve[i] = S_sh
    return panel_key, prep_label, curve


if __name__ == "__main__":
    B0_values = np.linspace(B0_MIN, B0_MAX, N_B0)

    tasks = [
        (panel_key, prep_label, p_vec, B0_values)
        for panel_key in PANELS
        for prep_label, p_vec in PREPARATIONS.items()
    ]

    results = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as executor:
        for panel_key, prep_label, curve in tqdm(
            executor.map(_compute_curve, tasks),
            total=len(tasks),
        ):
            results[f"{panel_key}_{prep_label}"] = curve

    np.savez(OUTPUT_FILE, B0_values=B0_values, **results)
    print(f"Saved to {OUTPUT_FILE}")

    # Largest |Delta Phi_alpha| for each panel, Eq. (12)
    print()
    for panel_key in PANELS:
        p0 = results[f"{panel_key}_P0"]
        delta_phi_x = results[f"{panel_key}_Px"] - p0
        delta_phi_y = results[f"{panel_key}_Py"] - p0
        delta_phi_z = results[f"{panel_key}_Pz"] - p0
        print(f"{panel_key}: max|ΔPhi_x|={np.abs(delta_phi_x).max():.4e}, "
              f"max|ΔPhi_y|={np.abs(delta_phi_y).max():.4e}, max|ΔPhi_z|={np.abs(delta_phi_z).max():.4e}")