"""Collapse operators, population operators and initial state.

Corresponds to paper Secs. II B and II C: the initial density matrix
(Eqs. 9, 11, 15) and the shelving-state jump operators (Eqs. 17, 18).
"""
import numpy as np
import qutip as qt
from core import NSpinRPMSystem


class NPolarizedSolver:
    """Builds the ingredients of Eq. (19) for a given NSpinRPMSystem."""

    def __init__(self, sys: NSpinRPMSystem):
        self.sys = sys
        dim = self.sys.el_dim

        # Electronic states in the product basis (indices 0 to 3, the active
        # block). The first label is the donor and the second the acceptor.
        # |0> = |up, up>     (T+)
        # |1> = |up, down>
        # |2> = |down, up>
        # |3> = |down, down> (T-)
        self.ket_Tp_act = qt.basis(dim, 0)
        self.ket_Tm_act = qt.basis(dim, 3)
        # Singlet |psi_S> = (|up,down> - |down,up>)/sqrt(2) and T0 with the plus sign.
        self.ket_S_act  = (qt.basis(dim, 1) - qt.basis(dim, 2)).unit()
        self.ket_T0_act = (qt.basis(dim, 1) + qt.basis(dim, 2)).unit()

        # Shelving states (indices 4 to 7), where reacted population accumulates.
        self.ket_S_sh  = qt.basis(dim, 4)
        self.ket_Tp_sh = qt.basis(dim, 5)
        self.ket_T0_sh = qt.basis(dim, 6)
        self.ket_Tm_sh = qt.basis(dim, 7)

        # CISS shelving state (index 8) if applicable. Not part of this paper.
        if self.sys.use_ciss:
            self.ket_R_sh = qt.basis(dim, 8)

        # Electronic part of the jump operators of Eq. (18), |shelf><reactive|.
        # The rate and the identity on the nuclei are added in get_collapse_ops.
        self.C_S_el  = self.ket_S_sh @ self.ket_S_act.dag()
        self.C_Tp_el = self.ket_Tp_sh @ self.ket_Tp_act.dag()
        self.C_T0_el = self.ket_T0_sh @ self.ket_T0_act.dag()
        self.C_Tm_el = self.ket_Tm_sh @ self.ket_Tm_act.dag()


    def get_collapse_ops(self, ks, kt, kr=0.0, chi=0.0):
        """Jump operators of Eq. (18).

            L_S    = sqrt(k_S) |S_sh><psi_S|    (x) I_N
            L_Tm   = sqrt(k_T) |T_m,sh><psi_Tm| (x) I_N,   m = +, 0, -

        Each acts as the identity on the nuclei, so population moves to a
        shelf without resolving the nuclear configuration. Rates are in us^-1.
        The three triplet channels share the rate k_T.
        """
        c_ops = [
            np.sqrt(ks) * self.sys._tensor_op(self.C_S_el, 0),
            np.sqrt(kt) * self.sys._tensor_op(self.C_Tp_el, 0),
            np.sqrt(kt) * self.sys._tensor_op(self.C_T0_el, 0),
            np.sqrt(kt) * self.sys._tensor_op(self.C_Tm_el, 0)
        ]

        # CISS backscatter channel. Not used in this paper (needs use_ciss, kr > 0).
        if self.sys.use_ciss and kr > 0:
            c = np.cos(chi / 2.0)
            s = np.sin(chi / 2.0)
            # Create coherent backscatter state in electronic space
            ket_back_act = c * self.ket_S_act - s * self.ket_T0_act
            C_R_el = self.ket_R_sh @ ket_back_act.dag()
            c_ops.append(np.sqrt(kr) * self.sys._tensor_op(C_R_el, 0))

        return c_ops

    def get_population_ops(self):
        """Full-space projectors (identity on the nuclei) onto each electronic
        state. The shelf projectors give the yields. In particular 'S_sh' is the
        operator in the singlet yield of Eq. (21),

            Phi_S = Tr[(|S_sh><S_sh| (x) I_N) rho(t_max)].
        """
        P_S  = self.ket_S_act @ self.ket_S_act.dag()
        P_Tp = self.ket_Tp_act @ self.ket_Tp_act.dag()
        P_T0 = self.ket_T0_act @ self.ket_T0_act.dag()
        P_Tm = self.ket_Tm_act @ self.ket_Tm_act.dag()

        P_S_sh  = self.ket_S_sh @ self.ket_S_sh.dag()
        P_Tp_sh = self.ket_Tp_sh @ self.ket_Tp_sh.dag()
        P_T0_sh = self.ket_T0_sh @ self.ket_T0_sh.dag()
        P_Tm_sh = self.ket_Tm_sh @ self.ket_Tm_sh.dag()

        return {
            'S': self.sys._tensor_op(P_S, 0),
            'Tp': self.sys._tensor_op(P_Tp, 0),
            'T0': self.sys._tensor_op(P_T0, 0),
            'Tm': self.sys._tensor_op(P_Tm, 0),
            'S_sh': self.sys._tensor_op(P_S_sh, 0),
            'Tp_sh': self.sys._tensor_op(P_Tp_sh, 0),
            'T0_sh': self.sys._tensor_op(P_T0_sh, 0),
            'Tm_sh': self.sys._tensor_op(P_Tm_sh, 0)
        }

    def get_initial_rho(self, P_D_list, P_A_list, chi_init=0.0):
        """Initial state rho(0) = |psi_S><psi_S| (x) rho_I, Eqs. (11) and (15).

        P_D_list and P_A_list hold one polarisation vector [Px, Py, Pz] per
        donor and per acceptor nucleus. The nuclei are prepared independently
        and combined as a product state, so there are no initial nuclear
        correlations (Eq. 15). chi_init is a CISS parameter and is zero here.
        """
        # 1. Pure singlet electronic state (Eq. 11)
        if self.sys.use_ciss:
            c = np.cos(chi_init / 2.0)
            s = np.sin(chi_init / 2.0)
            ket_el_act = c * self.ket_S_act + s * self.ket_T0_act
        else:
            # Pure Singlet
            ket_el_act = self.ket_S_act

        rho_el = ket_el_act @ ket_el_act.dag()

        # 2. Polarised nuclear states helper
        def make_nuc_rho(spins, p_vecs):
            # Product of single-nucleus states, in the same order as the
            # nuclear tensor factors of the system.
            # Return None if the spin list is empty (e.g., no acceptor spins)
            if not spins:
                return None

            if len(spins) != len(p_vecs):
                raise ValueError("Number of spins must match number of polarization vectors.")

            nuc_rho_list = []

            for I, P_vec in zip(spins, p_vecs):
                P_norm = float(np.linalg.norm(P_vec))
                dim = int(2*I + 1)
                rho_mixed = qt.qeye(dim) / dim   # unpolarised state, I/dim

                if P_norm == 0:
                    nuc_rho_list.append(rho_mixed)
                    continue

                if P_norm > 1.0:
                    P_norm = 1.0  # Constrain to physical bounds

                # Direction of P as polar angles (theta, phi), as in Eq. (5).
                nx, ny, nz = np.array(P_vec) / P_norm
                theta = np.arccos(nz)
                phi = np.arctan2(ny, nx)

                # Start from the pure spin-up state |+I> and rotate it to point
                # along (theta, phi): R_y(theta) first, then R_z(phi).
                pure_state = qt.basis(dim, 0)
                Jy = qt.jmat(I, 'y')
                Jz = qt.jmat(I, 'z')

                R_y = (-1j * theta * Jy).expm()
                R_z = (-1j * phi * Jz).expm()

                rotated_state = R_z * R_y * pure_state
                rho_pure = rotated_state * rotated_state.dag()

                # Mix the unpolarised and fully polarised states with weights
                # (1 - |P|) and |P|. For spin-1/2 this equals
                # rho_I = (1/2)(I + P . sigma), Eq. (9). The paper only uses
                # spin-1/2 nuclei.
                nuc_rho_list.append((1 - P_norm) * rho_mixed + P_norm * rho_pure)

            # Tensor product fuses all the nuclei in this specific list together
            return qt.tensor(*nuc_rho_list)

        # 3. Assemble the full system density matrix.
        # Order [electronic, donor nuclei, acceptor nuclei] matches sys.dims.
        final_rho_list = [rho_el]

        # Generate and append donor nuclear states (if any exist)
        rho_D = make_nuc_rho(self.sys.d_spins, P_D_list)
        if rho_D is not None:
            final_rho_list.append(rho_D)

        # Generate and append acceptor nuclear states (if any exist)
        rho_A = make_nuc_rho(self.sys.a_spins, P_A_list)
        if rho_A is not None:
            final_rho_list.append(rho_A)

        return qt.tensor(*final_rho_list)