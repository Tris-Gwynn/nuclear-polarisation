"""Paper Fig. 8: transverse polarisation of two nuclei with the field on axis.

For a single nucleus, polarisation transverse to a field along a principal axis
leaves the yield unchanged (Eqs. 23 to 25, Table II). With two identically
prepared nuclei, the product state of Eq. (15) contains terms quadratic in P,
Eq. (16), which are not removed by the pi-rotation argument. This script
computes Delta Phi_S for two spin-1/2 nuclei, the second with A2 = lambda A1
on either the donor or the acceptor, for lambda = 0, 0.25, 0.5, 0.75, 1, and
A1 = diag(1.0, -0.25, -0.5) mT.

    (1) Field along z, polarisation along x, -x, y and z on both nuclei.
        Paper Fig. 8 plots the x and y cases.
    (2) Field off-axis at theta = phi = pi/4, a general polarisation p and -p on
        both nuclei. Printed only: it separates Delta Phi_S into the part linear
        in P, [Delta Phi(p) - Delta Phi(-p)]/2, and the part quadratic in P,
        [Delta Phi(p) + Delta Phi(-p)]/2, the midpoint deviation of Eq. (32).

Yields are infinite-time values from the closed form, Eq. (27), which needs
equal rates k_S = k_T, by the same route as
Figure_4_5/4_generate_orientation_map.py. One diagonalisation per field point
gives every preparation. The 5000-point field grid matches Figs. 1 to 3, 7 and
8. Before the sweep, one point is compared with propagation (mesolve).

Input:  none
Output: Figure_8/figure8_data.npz, with B0_values, p_gen, lambda_values and one
        Delta Phi_S curve per key "<config>_lambda_<value>_<field>_<prep>", for
        example "donor_lambda_0.50_z_Px". The stored curves are Delta Phi_S,
        not raw yields.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RPM_System"))

import numpy as np
from tqdm import tqdm
from RPM_Experiment_Builder import RPMBuilder

A1 = np.diag([1.0, -0.25, -0.5])   # mT, Eq. (4)
K = 1.0                            # k_S = k_T = K (closed form requires equal rates)

B0_MIN, B0_MAX, N_B0 = 0.0, 1.0, 5000
LAMBDA_VALUES = [0.00, 0.25, 0.50, 0.75, 1.00]
CONFIGS = ("donor", "acceptor")
OUTPUT_FILE = "Figure_8/figure8_data.npz"

# General polarisation direction for check (2), a unit vector off every axis
THETA_P, PHI_P = np.pi / 3, np.pi / 6
P_GEN = np.array([np.sin(THETA_P) * np.cos(PHI_P),
                  np.sin(THETA_P) * np.sin(PHI_P),
                  np.cos(THETA_P)])

# Field directions (theta, phi), Eq. (5), and the polarisation vectors applied
# to both nuclei for each
FIELDS = {"z": (0.0, 0.0), "off": (np.pi / 4, np.pi / 4)}
PREPARATIONS = {
    "z": {
        "Px":       np.array([1.0, 0.0, 0.0]),
        "Px_minus": np.array([-1.0, 0.0, 0.0]),
        "Py":       np.array([0.0, 1.0, 0.0]),
        "Pz":       np.array([0.0, 0.0, 1.0]),
    },
    "off": {
        "Pgen":       P_GEN,
        "Pgen_minus": -P_GEN,
    },
}


def _make_builder(config, lam):
    """Two nuclei: both on the donor, or nucleus 2 on the acceptor, with A2 = lam * A1."""
    if config == "donor":
        d_spins, a_spins, a_d, a_a = [0.5, 0.5], [], [A1, lam * A1], []
    else:
        d_spins, a_spins, a_d, a_a = [0.5], [0.5], [A1], [lam * A1]
    return RPMBuilder(
        d_spins=d_spins, a_spins=a_spins,
        a_tensor_d=a_d, a_tensor_a=a_a,
        d_tensor=None, j_ex=0.0,
        k_s=K, k_t=K, k_r=0.0,
        use_ciss=False, chi_percent=0.0,
    )


def _rho(b, config, p):
    """Initial state, Eq. (15), with the same polarisation vector p on both nuclei."""
    p = list(p)
    if config == "donor":
        return b.initial_state_custom([p, p], []).full()
    return b.initial_state_custom([p], [p]).full()


def _delta_phis(H, P_S, drhos):
    """Closed-form Delta Phi_S, Eq. (27), for each Delta rho in drhos at Hamiltonian H."""
    E, U = np.linalg.eigh(H)
    Ud = U.conj().T
    S_E = (Ud @ P_S @ U).T                             # S_E[i, j] = S_ji
    M = K / (K + 1j * (E[:, None] - E[None, :]))      # k / (k + i(E_i - E_j))
    return [np.real(np.sum((Ud @ d @ U) * S_E * M)) for d in drhos]


def _validate(b, config, theta, phi, p, B0):
    """Closed form vs mesolve for one point (expect agreement within ~5e-4)."""
    H = b._build_hamiltonian(B0, theta, phi).full()
    P_S = b.pop_ops["S"].full()
    rho_0 = _rho(b, config, np.zeros(3))
    cf = _delta_phis(H, P_S, [_rho(b, config, p) - rho_0])[0]

    p, z = list(p), [0.0, 0.0, 0.0]
    if config == "donor":
        rho_p, rho_z = b.initial_state_custom([p, p], []), b.initial_state_custom([z, z], [])
    else:
        rho_p, rho_z = b.initial_state_custom([p], [p]), b.initial_state_custom([z], [z])
    y_p = b.yield_(B0, theta=theta, phi=phi, rho0=rho_p)[0]
    y_z = b.yield_(B0, theta=theta, phi=phi, rho0=rho_z)[0]
    print(f"   {config} B0={B0}: closed={cf:+.5f}  mesolve={y_p - y_z:+.5f}")


if __name__ == "__main__":
    B0_values = np.linspace(B0_MIN, B0_MAX, N_B0)

    print("Validation, lambda = 0.5, off-axis field, general p:")
    for config in CONFIGS:
        _validate(_make_builder(config, 0.5), config, np.pi / 4, np.pi / 4, P_GEN, 0.30)

    results = {}
    for config in CONFIGS:
        for lam in tqdm(LAMBDA_VALUES, desc=config):
            b = _make_builder(config, lam)
            P_S = b.pop_ops["S"].full()
            rho_0 = _rho(b, config, np.zeros(3))
            for field_key, (theta, phi) in FIELDS.items():
                labels = list(PREPARATIONS[field_key])
                # Delta rho = rho(P) - rho(0) for each preparation
                drhos = [_rho(b, config, PREPARATIONS[field_key][l]) - rho_0 for l in labels]
                curves = np.zeros((len(labels), N_B0))
                for i, B0 in enumerate(B0_values):
                    H = b._build_hamiltonian(B0, theta, phi).full()
                    curves[:, i] = _delta_phis(H, P_S, drhos)
                for l, c in zip(labels, curves):
                    results[f"{config}_lambda_{lam:.2f}_{field_key}_{l}"] = c

    np.savez(OUTPUT_FILE, B0_values=B0_values, p_gen=P_GEN,
             lambda_values=np.array(LAMBDA_VALUES), **results)
    print(f"Saved to {OUTPUT_FILE}  (stored curves are Delta Phi_S, not raw yields)")

    def r(config, lam, field, prep):
        return results[f"{config}_lambda_{lam:.2f}_{field}_{prep}"]

    print("\n(1) Field along z, transverse polarisation on both nuclei")
    print("    max|dPhi_x|  max|dPhi_y|  max|dPhi_z|  max|dPhi_x(+) - dPhi_x(-)|")
    for config in CONFIGS:
        for lam in LAMBDA_VALUES:
            dx, dxm = r(config, lam, "z", "Px"), r(config, lam, "z", "Px_minus")
            dy, dz = r(config, lam, "z", "Py"), r(config, lam, "z", "Pz")
            print(f"{config:8s} lambda={lam:.2f}: "
                  f"{np.abs(dx).max():.3e}  {np.abs(dy).max():.3e}  "
                  f"{np.abs(dz).max():.3e}  {np.abs(dx - dxm).max():.3e}")

    print("\n(2) Off-axis field, general polarisation p on both nuclei")
    print("    max|dPhi(p)|  max|linear part|  max|quadratic part|")
    for config in CONFIGS:
        for lam in LAMBDA_VALUES:
            dp, dm = r(config, lam, "off", "Pgen"), r(config, lam, "off", "Pgen_minus")
            print(f"{config:8s} lambda={lam:.2f}: "
                  f"{np.abs(dp).max():.3e}  {np.abs(0.5 * (dp - dm)).max():.3e}  "
                  f"{np.abs(0.5 * (dp + dm)).max():.3e}")