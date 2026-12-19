"""Paper Table II: largest change in an eigenstate-pair contribution.

For each field orientation and each polarisation axis alpha, this script scans
the field range and reports the largest |Delta C_ij| over all pairs i < j,
with Delta C_ij = C_ij(P_alpha = 1) - C_ij(0) and C_ij from Eq. (29). This is
Table II. For reference it also reports the largest change in total yield,
max |Delta Phi_alpha|, and the largest change in a single population term
rho_ii S_ii.

For B || z the pi-rotation selection rule, Eqs. (23) to (25), makes the x and
y entries zero to numerical precision. For theta = phi = pi/4 all three are
nonzero (Sec. III C).

The decomposition uses the full Hilbert space including the shelving states.
The shelves carry no initial population and no singlet weight, so their pairs
contribute zero and do not affect the maxima. The scan starts at 0.001 mT
rather than 0, since at zero field the eigenstates are degenerate and the
pair decomposition is not unique.

Input:  none
Output: printed table and Figure_3/figure3_table.csv
"""
import sys
sys.path.insert(0, "/home/tristengwynn/nuclear-polarisation/RPM_System")
import csv
import numpy as np
from RPM_Experiment_Builder import RPMBuilder

# Hyperfine tensor (mT), Eq. (4), and equal reaction rates (us^-1)
A = np.diag([1.0, -0.25, -0.5])
K = 1.0
# Field grid (mT)
BS = np.linspace(0.001, 1.0, 5000)
# Field orientations, (theta, phi) as in Eq. (5)
GEOMS = {"B along z": (0.0, 0.0), "off-axis": (np.pi / 4, np.pi / 4)}

OUTPUT_FILE = "Figure_3/figure3_table.csv"

builder = RPMBuilder(d_spins=[0.5], a_spins=[], a_tensor_d=[A], a_tensor_a=[],
                     d_tensor=None, j_ex=0.0, k_s=K, k_t=K, k_r=0.0,
                     use_ciss=False, chi_percent=0.0)
P_S = builder.pop_ops['S'].full()
# Unpolarised and fully polarised initial states, Eq. (11)
rho0 = builder.initial_state(p_val=0.0, pol_axis='z').full()
rhoP = {a: builder.initial_state(p_val=1.0, pol_axis=a).full() for a in "xyz"}


def split(B0, theta, phi):
    """Change in the population terms and pair contributions, Eqs. (28), (29),
    from the unpolarised state to complete polarisation along each axis."""
    H = builder._build_hamiltonian(B0, theta, phi)
    E, kets = H.eigenstates()
    U = np.column_stack([ket.full().ravel() for ket in kets])
    # Singlet projector in the eigenbasis, S_E[j, i] = S_ji
    S_E = U.conj().T @ P_S @ U
    # dE[i, j] = E_i - E_j
    dE = E[:, None] - E[None, :]

    def parts(rho):
        r = U.conj().T @ rho @ U
        # Population terms rho_ii S_ii
        diag = np.real(np.diag(r) * np.diag(S_E))
        # C_ij of Eq. (29) for i < j. S_E.T[i, j] = S_ji.
        C = np.triu(2 * np.real(K * r * S_E.T / (K + 1j * dE)), 1)
        return diag, C

    d0, C0 = parts(rho0)
    res = {}
    for a in "xyz":
        d, C = parts(rhoP[a])
        res[a] = (d - d0, C - C0)
    return res


rows = []
for name, (th, ph) in GEOMS.items():
    mx_pair = {a: 0.0 for a in "xyz"}
    mx_diag = {a: 0.0 for a in "xyz"}
    mx_tot = {a: 0.0 for a in "xyz"}
    for B0 in BS:
        res = split(B0, th, ph)
        for a in "xyz":
            dd, dC = res[a]
            mx_pair[a] = max(mx_pair[a], np.abs(dC).max())
            mx_diag[a] = max(mx_diag[a], np.abs(dd).max())
            mx_tot[a] = max(mx_tot[a], abs(dd.sum() + dC.sum()))
    print(name)
    for a in "xyz":
        print(f"  P_{a}: max|dPhi|={mx_tot[a]:.5f}  max single-pair |dC|={mx_pair[a]:.5f}  max single-state |d diag|={mx_diag[a]:.5f}")
        rows.append([name, a, mx_pair[a], mx_tot[a], mx_diag[a]])

with open(OUTPUT_FILE, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["orientation", "axis", "max_abs_dC_pair", "max_abs_dPhi", "max_abs_d_population"])
    w.writerows(rows)
print(f"Saved {OUTPUT_FILE}")