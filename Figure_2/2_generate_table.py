"""Paper Table I: eigenstate-pair contributions C_ij for B || z.

For equal rates the infinite-time singlet yield separates into eigenstate
populations and pair contributions, Eqs. (27) to (29),

    Phi_S = sum_i rho_ii S_ii + sum_{i<j} C_ij,
    C_ij  = 2 Re[ k rho_ij S_ji / (k + i(E_i - E_j)) ].

H is diagonalised on the reactive manifold only. The shelving states carry no
initial population and no singlet weight, so this is exact, and the
eigenstates are numbered 1 to 8 by increasing energy as in Table I. The
preparations are Pz = +1, 0, -1 (Fig. 2).

The fields are the singlet-connected crossings for B || z from
Figure_1/crossings_z.csv, the same fields marked in Figs. 1 and 2.

For each field the script also
    - compares the closed-form total with the propagated yield of Fig. 2,
      which differ by the finite-time error of Sec. II D;
    - lists the pairs and populations whose contribution changes most
      between Pz = +1 and Pz = 0.

Input:  Figure_1/crossings_z.csv, written by 1_eigen_search.py
        Figure_2/figure2_data.npz, written by 2_generate_eigenstate.py
Output: Figure_2/figure2_table.csv (Table I)
        Figure_2/figure2_decomposition.csv (largest changes at each field)
"""
import sys
sys.path.insert(0, "/home/tristengwynn/nuclear-polarisation/RPM_System")

import csv
import numpy as np
from RPM_Experiment_Builder import RPMBuilder

# ----------------------------------------------------------------------
# Fixed physical parameters (must match Fig. 2)
# ----------------------------------------------------------------------
D_SPINS = [0.5]
A_SPINS = []
A_TENSOR_D = [np.diag([1.0, -0.25, -0.5])]   # mT, Eq. (4)
A_TENSOR_A = []
D_TENSOR = None                               # J = D = 0
J_EX = 0.0
K_S = 1.0                                     # us^-1
K_T = 1.0                                     # us^-1
K_R = 0.0

# B parallel z
THETA, PHI = 0.0, 0.0

# ----------------------------------------------------------------------
# Files and settings
# ----------------------------------------------------------------------
CROSSINGS_FILE = "Figure_1/crossings_z.csv"
DATA_FILE = "Figure_2/figure2_data.npz"
TABLE_FILE = "Figure_2/figure2_table.csv"
DECOMP_FILE = "Figure_2/figure2_decomposition.csv"

# Number of largest changes listed per field in DECOMP_FILE
TOP = 5

# Nuclear preparations along z: Pz = +1, 0, -1
PREPARATIONS = (1.0, 0.0, -1.0)

# Rows of Table I as (position of the crossing in CROSSINGS_FILE, i, j), with
# eigenstates numbered 1 to 8 by increasing energy. The crossing pairs are
# (6, 7), (2, 3) and (4, 5). The pair (4, 5) at the second crossing is not
# near-degenerate and is listed for comparison (Sec. III B).
TABLE_ROWS = [(0, 6, 7), (1, 2, 3), (1, 4, 5), (2, 4, 5)]

# Additional fields (mT) for the decomposition only: the minor peak and the
# dip of Delta Phi_z in Fig. 1, on the sweep grid
EXTRA_FIELDS = [0.33927, 0.35107]

# Equal rates are required for the closed form, Eq. (27)
assert np.isclose(K_S, K_T)
k = K_S

builder = RPMBuilder(d_spins=D_SPINS, a_spins=A_SPINS, a_tensor_d=A_TENSOR_D,
                     a_tensor_a=A_TENSOR_A, d_tensor=D_TENSOR, j_ex=J_EX,
                     k_s=K_S, k_t=K_T, k_r=K_R, use_ciss=False, chi_percent=0.0)

# Reactive block: the electronic factor is first in the tensor product, so the
# four active electronic states occupy the first 4 * N_nuc basis indices.
N_NUC = int(np.prod(builder.sys_rpm.nuc_dims))
ACTIVE = np.arange(4 * N_NUC)

# Singlet projector P_S restricted to the reactive block
P_S = builder.pop_ops['S'].full()[np.ix_(ACTIVE, ACTIVE)]


def load_crossings(path):
    """Fields (mT) of the singlet-connected crossings, ordered by field."""
    rows = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True,
                                       dtype=None, encoding="utf-8"))
    return [float(r["B0_refined"]) for r in rows if r["kind"] == "connected"]


def decompose(B0):
    """Eigenstate decomposition of the closed-form yield, Eqs. (27) to (29).

    Returns the eigenvalues E (rad us^-1, ascending) and, for each preparation,
    the population terms rho_ii S_ii and the upper-triangular matrix of C_ij.
    Indices are 0-based here.
    """
    H = builder._build_hamiltonian(B0, THETA, PHI).full()[np.ix_(ACTIVE, ACTIVE)]
    E, U = np.linalg.eigh(H)
    # Singlet projector in the eigenbasis, S_E[j, i] = S_ji
    S_E = U.conj().T @ P_S @ U
    n = len(E)
    res = {}
    for p in PREPARATIONS:
        # Initial state, Eq. (11), in the eigenbasis, rho_E[i, j] = rho_ij
        rho = builder.initial_state(p_val=p, pol_axis='z').full()[np.ix_(ACTIVE, ACTIVE)]
        rho_E = U.conj().T @ rho @ U
        diag = np.real(np.diag(rho_E) * np.diag(S_E))
        C = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                # Pair contribution, Eq. (29)
                C[i, j] = 2 * np.real(k * rho_E[i, j] * S_E[j, i] / (k + 1j * (E[i] - E[j])))
        res[p] = (diag, C)
    return E, res


fields = load_crossings(CROSSINGS_FILE)

data = np.load(DATA_FILE)
Bgrid = data['B0_values']
curves = {1.0: data['curve_plus'], 0.0: data['curve_zero'], -1.0: data['curve_minus']}

# ----------------------------------------------------------------------
# Decomposition at each crossing field and at the extra fields
# ----------------------------------------------------------------------
rows = []
for B0 in sorted(fields + EXTRA_FIELDS):
    E, res = decompose(B0)
    print(f"\nB0 = {B0:.6g} mT")
    for p in PREPARATIONS:
        diag, C = res[p]
        total = diag.sum() + C.sum()
        # Propagated yield of Fig. 2 at this field, finite time t_max = 5/k
        phi_main = np.interp(B0, Bgrid, curves[p])
        print(f"  Pz={p:+.0f}: diag={diag.sum():.5f} pairs={C.sum():.5f} "
              f"total={total:.5f} propagated={phi_main:.5f} diff={total - phi_main:.2e}")

    # Change from Pz = 0 to Pz = +1, for populations and for pairs
    dP = res[1.0][0] - res[0.0][0]
    dC = res[1.0][1] - res[0.0][1]
    print(f"  Delta (Pz=+1 minus 0): populations={dP.sum():.5f} pairs={dC.sum():.5f}")

    flat = [(abs(dC[i, j]), i, j) for i in range(len(E)) for j in range(i + 1, len(E))]
    for _, i, j in sorted(flat, reverse=True)[:TOP]:
        gap = E[i] - E[j]
        print(f"  pair ({i + 1},{j + 1})  |dE|/k={abs(gap) / k:.3e}  dC={dC[i, j]:+.5f}")
        rows.append([B0, "pair", i + 1, j + 1, abs(gap) / k, dC[i, j]])
    for i in np.argsort(-np.abs(dP))[:TOP]:
        print(f"  state {i + 1}  d(rho_ii S_ii)={dP[i]:+.5f}")
        rows.append([B0, "population", i + 1, "", "", dP[i]])

with open(DECOMP_FILE, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["B0_mT", "kind", "i", "j", "gap_over_k", "delta_Pz+1_minus_Pz0"])
    w.writerows(rows)

# ----------------------------------------------------------------------
# Table I
# ----------------------------------------------------------------------
print("\nTable I")
table = []
for c, i, j in TABLE_ROWS:
    B0 = fields[c]
    E, res = decompose(B0)
    gap = abs(E[i - 1] - E[j - 1]) / k
    cs = [res[p][1][i - 1, j - 1] for p in PREPARATIONS]
    print(f"  B0={B0:.4f}  ({i},{j})  |dE|/k={gap:.1e}  "
          f"C(+1)={cs[0]:.4f}  C(0)={cs[1]:.4f}  C(-1)={cs[2]:.4f}")
    table.append([B0, i, j, gap, *cs])

with open(TABLE_FILE, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["B0_mT", "i", "j", "gap_over_k", "C_ij_Pz+1", "C_ij_Pz0", "C_ij_Pz-1"])
    w.writerows(table)
print(f"\nSaved {TABLE_FILE} and {DECOMP_FILE}")