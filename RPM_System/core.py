"""Spin system and Hamiltonian construction for the radical pair model.

Corresponds to paper Sec. II A (spin Hamiltonian, Eqs. 1 to 8) and the Hilbert
space of Eq. (17), H = (H_e,RP (+) H_e,shelf) (x) H_N.

Units (hbar = 1)
    Fields, hyperfine and dipolar tensors and J are given in mT and multiplied
    by GYRO_E (rad us^-1 mT^-1), so every Hamiltonian here is in rad us^-1.
"""
import numpy as np
import qutip as qt
import scipy.sparse as sp
from constants import GYRO_E


class NSpinRPMSystem:
    """Operators for two electrons and any number of spin-I nuclei.

    Tensor-product ordering of the full Hilbert space (self.dims)
        [electronic, donor nuclei..., acceptor nuclei...]

    Electronic space, dimension 8 (Eq. 17)
        index 0   |up,up>     active (reactive) state, the T+ triplet
        index 1   |up,down>    active
        index 2   |down,up>    active
        index 3   |down,down>  active, the T- triplet
        index 4   S shelving state
        index 5   T+ shelving state
        index 6   T0 shelving state
        index 7   T- shelving state
    Indices 0 to 3 are H_e,RP and 4 to 7 are H_e,shelf. The first factor of each
    two-electron ket is the donor and the second is the acceptor.

    use_ciss adds a ninth electronic state (index 8, a backscatter shelf). This
    belongs to the CISS extension and is not used in the paper.
    """

    def __init__(self, d_spins=[0.5], a_spins=[], use_ciss=False):
        self.d_spins = d_spins
        self.a_spins = a_spins
        self.use_ciss = use_ciss

        # 8D electronic space (standard) or 9D (CISS active).
        self.el_dim = 9 if self.use_ciss else 8
        self.nuc_dims = [int(2*s + 1) for s in d_spins + a_spins]
        self.dims = [self.el_dim] + self.nuc_dims

        # --- Electron spin operators ---
        # Built on the 4x4 two-electron product space (spin-1/2 operators
        # S = sigma/2), then padded to el_dim x el_dim.
        S_x, S_y, S_z = 0.5 * qt.sigmax(), 0.5 * qt.sigmay(), 0.5 * qt.sigmaz()
        I2 = qt.qeye(2)

        # Donor is the first tensor factor and acceptor the second.
        SD_x_4, SD_y_4, SD_z_4 = qt.tensor(S_x, I2), qt.tensor(S_y, I2), qt.tensor(S_z, I2)
        SA_x_4, SA_y_4, SA_z_4 = qt.tensor(I2, S_x), qt.tensor(I2, S_y), qt.tensor(I2, S_z)

        def pad_el(op4):
            # Place the 4x4 operator in the top-left block and fill the rest with
            # zeros. The padded operator therefore annihilates the shelving
            # states, so any Hamiltonian built from it acts only on the reactive
            # manifold, as required for Eq. (19).
            pad_size = self.el_dim - 4
            return qt.Qobj(sp.block_diag([op4.full(), np.zeros((pad_size, pad_size))], format="csr"))

        # Electron operators on the full space, keyed by Cartesian component.
        self.SD = {'x': self._tensor_op(pad_el(SD_x_4), 0),
                   'y': self._tensor_op(pad_el(SD_y_4), 0),
                   'z': self._tensor_op(pad_el(SD_z_4), 0)}

        self.SA = {'x': self._tensor_op(pad_el(SA_x_4), 0),
                   'y': self._tensor_op(pad_el(SA_y_4), 0),
                   'z': self._tensor_op(pad_el(SA_z_4), 0)}

        # --- Nuclear operators ---
        # self.ID[k] and self.IA[k] hold the x, y, z operators of the k-th donor
        # and acceptor nucleus. qt.jmat orders states by m = +I, ..., -I, so
        # basis(dim, 0) is the spin-up state.
        self.ID = []
        self.IA = []

        idx = 1  # position 0 is the electronic factor
        for s in self.d_spins:
            self.ID.append({
                'x': self._tensor_op(qt.jmat(s, 'x'), idx),
                'y': self._tensor_op(qt.jmat(s, 'y'), idx),
                'z': self._tensor_op(qt.jmat(s, 'z'), idx)
            })
            idx += 1

        for s in self.a_spins:
            self.IA.append({
                'x': self._tensor_op(qt.jmat(s, 'x'), idx),
                'y': self._tensor_op(qt.jmat(s, 'y'), idx),
                'z': self._tensor_op(qt.jmat(s, 'z'), idx)
            })
            idx += 1

        # Projectors onto the shelving states (identity on the nuclei). The
        # accumulated population of a shelf is the reaction yield of its channel
        # (Eq. 21). Indices follow the table in the class docstring.
        self.P_shelf_S  = self._tensor_op(qt.fock_dm(self.el_dim, 4), 0)
        self.P_shelf_Tp = self._tensor_op(qt.fock_dm(self.el_dim, 5), 0)
        self.P_shelf_T0 = self._tensor_op(qt.fock_dm(self.el_dim, 6), 0)
        self.P_shelf_Tm = self._tensor_op(qt.fock_dm(self.el_dim, 7), 0)

        if self.use_ciss:
            self.P_shelf_R = self._tensor_op(qt.fock_dm(self.el_dim, 8), 0)

    def _tensor_op(self, op, pos):
        """Embed a local operator at tensor position pos of the full Hilbert
        space (identity on every other factor)."""
        op_list = [qt.qeye(d) for d in self.dims]
        op_list[pos] = op
        return qt.tensor(*op_list)


# --- N-Spin Hamiltonians ---
def get_rotation_matrix(theta, phi):
    """Rotation R = R_z(phi) R_y(theta) as a 3x3 matrix.

    Used to rotate a tensor by (theta, phi). R_y is applied first, then R_z.
    """
    r_y = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
    r_z = np.array([[np.cos(phi), -np.sin(phi), 0], [np.sin(phi), np.cos(phi), 0], [0, 0, 1]])
    return r_z @ r_y


def get_n_spin_anisotropic_hyperfine(sys: NSpinRPMSystem, A_tensor_D_list, A_tensor_A_list, theta=0.0, phi=0.0):
    """Hyperfine Hamiltonian, paper Eq. (3).

        H_hf = sum_i sum_k  S_i . A_ik . I_k

    The k-th tensor in A_tensor_D_list couples the donor electron to the k-th
    donor nucleus, and likewise for the acceptor. Tensors are in mT and are
    converted to rad us^-1 with GYRO_E. Each tensor is rotated as R A R^T by
    (theta, phi). With theta = phi = 0 the tensor stays in its principal-axis
    frame, which is how the builder calls it.
    """
    R = get_rotation_matrix(theta, phi)
    H_accum = 0
    dirs = ['x', 'y', 'z']

    # Donor tensors. Component (i, j) couples S_D,d1 to I_d2.
    for k, A_matrix in enumerate(A_tensor_D_list):
        A_rot = R @ A_matrix @ R.T
        for i, d1 in enumerate(dirs):
            for j, d2 in enumerate(dirs):
                if A_rot[i, j] != 0:
                    H_accum += (A_rot[i, j] * GYRO_E) * sys.SD[d1] * sys.ID[k][d2]

    # Acceptor tensors
    for k, A_matrix in enumerate(A_tensor_A_list):
        A_rot = R @ A_matrix @ R.T
        for i, d1 in enumerate(dirs):
            for j, d2 in enumerate(dirs):
                if A_rot[i, j] != 0:
                    H_accum += (A_rot[i, j] * GYRO_E) * sys.SA[d1] * sys.IA[k][d2]

    # No nuclei, or all tensors zero. Return an explicit zero operator of the
    # correct dimensions so that it can still be added to the other terms.
    if isinstance(H_accum, int) and H_accum == 0:
        return qt.tensor(*[qt.qzero(d) for d in sys.dims])

    return H_accum


def get_n_spin_zeeman(sys: NSpinRPMSystem, B0, theta=0.0, phi=0.0):
    """Electron Zeeman Hamiltonian, paper Eq. (2), for the field of Eq. (5).

        B = B0 (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))

    The angles are measured in the hyperfine principal-axis frame. The tensors
    are not rotated, only the field direction changes. Nuclear Zeeman terms are
    neglected, as in the paper.
    """
    Bx = B0 * np.sin(theta) * np.cos(phi)
    By = B0 * np.sin(theta) * np.sin(phi)
    Bz = B0 * np.cos(theta)

    omega_x = Bx * GYRO_E
    omega_y = By * GYRO_E
    omega_z = Bz * GYRO_E

    return (omega_x * (sys.SD['x'] + sys.SA['x']) +
            omega_y * (sys.SD['y'] + sys.SA['y']) +
            omega_z * (sys.SD['z'] + sys.SA['z']))


def get_n_spin_dipolar(sys: NSpinRPMSystem, D_tensor, theta=0.0, phi=0.0):
    """Electron-electron dipolar coupling, paper Eq. (7), H = S_D . D . S_A.

    D_tensor is a 3x3 tensor in mT (Eq. 8 uses D0 diag(-2/3, -2/3, 4/3)).
    theta and phi rotate the tensor as R D R^T.
    """
    R = get_rotation_matrix(theta, phi)
    D_rot = R @ D_tensor @ R.T

    H_accum = 0
    dirs = ['x', 'y', 'z']
    for i, d1 in enumerate(dirs):
        for j, d2 in enumerate(dirs):
            if D_rot[i, j] != 0:
                H_accum += (D_rot[i, j] * GYRO_E) * sys.SD[d1] * sys.SA[d2]

    # Zero tensor (no dipolar coupling). Return an explicit zero operator.
    if isinstance(H_accum, int) and H_accum == 0:
        return qt.tensor(*[qt.qzero(d) for d in sys.dims])
    return H_accum


def get_n_spin_exchange(sys: NSpinRPMSystem, J):
    """Isotropic exchange, paper Eq. (6).

        H_ex = -J (2 S_D . S_A + 1/2 I_RP)

    I_RP is the identity on the electron spin space of the reactive manifold,
    so the constant 1/2 shift is applied to the four active states only and not
    to the shelving states.
    """
    dot = (sys.SD['x'] @ sys.SA['x'] +
           sys.SD['y'] @ sys.SA['y'] +
           sys.SD['z'] @ sys.SA['z'])

    # I_RP: projector onto the active 4x4 block (identity on the nuclei).
    diag_vals = [1, 1, 1, 1] + [0] * (sys.el_dim - 4)
    P_active_el = qt.qdiags(diag_vals, 0)
    active_ident = sys._tensor_op(P_active_el, 0)

    return -J * GYRO_E * (2 * dot + 0.5 * active_ident)