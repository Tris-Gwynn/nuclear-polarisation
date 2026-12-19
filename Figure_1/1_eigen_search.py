"""Paper Fig. 1 and Table I: crossings of eigenstate pairs of the reactive Hamiltonian.

A pair of eigenstates contributes C_ij to the singlet yield, Eq. (29), with
weight k S_ji / [k + i(E_i - E_j)], so a pair matters when its gap |E_i - E_j|
is comparable to or smaller than k and the singlet projector connects it
(S_ji != 0). For a field along each hyperfine principal axis, this script
diagonalises H, Eq. (1), on the reactive manifold over the same B0 grid as
1_generate_orientation_sweep.py. It then locates the local minima of the gap
between energy-adjacent eigenstates. Each minimum is refined off the grid by
a bounded scalar minimisation of the gap between neighbouring grid points.

With the nucleus on the donor only, the acceptor spin component along the
field commutes with H, so eigenstates in different acceptor-spin sectors cross
exactly. The singlet couples these sectors, so such crossings can have
S_ij != 0 and contribute to the yield. Crossings between eigenstates in
different classes of the pi rotation, Eqs. (23), (24), have S_ij = 0 and do
not contribute. The column kind separates the two ("connected" or
"unconnected"). The refined gap at an exact crossing is limited by the
refinement tolerance xatol times the slope of the gap.

Eigenstates are numbered 1 to 8 in order of increasing energy at each field,
as in Table I. Gaps are given in units of k, |Delta E|/k, as in Table I.

Input:  none (builds the Hamiltonian from the parameters below)
Output: Figure_1/crossings_x.csv, Figure_1/crossings_y.csv,
        Figure_1/crossings_z.csv
"""
import sys
sys.path.insert(0, "/home/tristengwynn/nuclear-polarisation/RPM_System")

import numpy as np
from scipy.optimize import minimize_scalar
from RPM_Experiment_Builder import RPMBuilder

# ----------------------------------------------------------------------
# Fixed physical parameters, as in 1_generate_orientation_sweep.py
# ----------------------------------------------------------------------
D_SPINS = [0.5]                               # donor nuclear spins
A_SPINS = []                                  # acceptor nuclear spins
A_TENSOR_D = [np.diag([1.0, -0.25, -0.5])]    # mT, Eq. (4)
A_TENSOR_A = []
D_TENSOR = None                               # J = D = 0
J_EX = 0.0
K_S = 1.0                                     # us^-1
K_T = 1.0                                     # us^-1

# ----------------------------------------------------------------------
# Search settings
# ----------------------------------------------------------------------
B0_MIN = 0.0                                  # mT
B0_MAX = 1.0                                  # mT
N_B0 = 5000                                   # same grid as the yield sweep

# Report only gap minima below this value of |Delta E|/k
GAP_MAX_OVER_K = 1.0

# |S_ij| below this is treated as zero (pair not singlet-connected)
S_TOL = 1e-8

# Field direction (theta, phi) in the hyperfine principal-axis frame, Eq. (5)
ORIENTATIONS = {
    "x": (np.pi / 2, 0.0),
    "y": (np.pi / 2, np.pi / 2),
    "z": (0.0, 0.0),
}

assert np.isclose(K_S, K_T)
k = K_S

builder = RPMBuilder(
    d_spins=D_SPINS, a_spins=A_SPINS,
    a_tensor_d=A_TENSOR_D, a_tensor_a=A_TENSOR_A,
    d_tensor=D_TENSOR, j_ex=J_EX,
    k_s=K_S, k_t=K_T, k_r=0.0,
    use_ciss=False, chi_percent=0.0
)

# Reactive block: the electronic factor is first in the tensor product, so the
# four active electronic states occupy the first 4 * N_nuc basis indices.
N_NUC = int(np.prod(builder.sys_rpm.nuc_dims))
ACTIVE = np.arange(4 * N_NUC)

# Singlet projector P_S restricted to the reactive block
P_S = builder.pop_ops['S'].full()[np.ix_(ACTIVE, ACTIVE)]


def eig_active(B0, theta, phi):
    """Eigenvalues (ascending, rad us^-1) and eigenvectors of H on the reactive block."""
    H = builder._build_hamiltonian(B0, theta, phi).full()[np.ix_(ACTIVE, ACTIVE)]
    return np.linalg.eigh(H)


def gap(B0, theta, phi, i):
    """Gap E_{i+1} - E_i (rad us^-1) between energy-adjacent eigenstates (0-based i)."""
    E, _ = eig_active(B0, theta, phi)
    return E[i + 1] - E[i]


def process(label, theta, phi, B0_values):
    """Gap minima for the field along axis label."""
    print(f"\n=== B || {label} ===")

    # Eigenvalues over the whole grid, shape (N_B0, 4 * N_NUC)
    E_all = np.array([eig_active(B0, theta, phi)[0] for B0 in B0_values])
    gaps = np.diff(E_all, axis=1)

    rows = []
    for i in range(gaps.shape[1]):
        g = gaps[:, i]
        # Interior local minima of the gap on the grid
        idx = np.where((g[1:-1] <= g[:-2]) & (g[1:-1] < g[2:]))[0] + 1
        for n in idx:
            res = minimize_scalar(gap, bounds=(B0_values[n - 1], B0_values[n + 1]),
                                  args=(theta, phi, i), method="bounded",
                                  options={"xatol": 1e-9})
            B0_ref, g_ref = res.x, res.fun
            if g_ref / k > GAP_MAX_OVER_K:
                continue

            # Singlet matrix element at the grid point, where the two
            # eigenvectors are still well defined
            _, U = eig_active(B0_values[n], theta, phi)
            S_E = U.conj().T @ P_S @ U
            abs_S = abs(S_E[i + 1, i])

            kind = "connected" if abs_S > S_TOL else "unconnected"
            # 1-based numbering, as in Table I
            rows.append((i + 1, i + 2, n, B0_values[n], B0_ref,
                         g[n] / k, g_ref / k, abs_S, kind))

    rows.sort(key=lambda r: r[4])   # order by refined B0
    for r in rows:
        print(f"  ({r[0]}, {r[1]})  B0 = {r[3]:.6g}  refined B0 = {r[4]:.6g} mT  "
              f"|dE|/k = {r[6]:.3e}  |S_ij| = {r[7]:.3e}  {r[8]}")

    header = "i,j,idx,B0,B0_refined,gap_over_k,gap_over_k_refined,abs_S_ij,kind"
    with open(f"Figure_1/crossings_{label}.csv", "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.8g},{r[4]:.8g},"
                    f"{r[5]:.6e},{r[6]:.6e},{r[7]:.6e},{r[8]}\n")
    return rows


if __name__ == "__main__":
    B0_values = np.linspace(B0_MIN, B0_MAX, N_B0)
    results = {label: process(label, theta, phi, B0_values)
               for label, (theta, phi) in ORIENTATIONS.items()}