"""Linearised modal analysis of the N1 arm about a static equilibrium q_eq:
    M0 * epsilon'' + K0 * epsilon = 0,   M0 = M(q_eq),   K0 = K + dG/dq(q_eq)
"""
import numpy as np
from scipy.linalg import eigh
from n1.params import ArmParams
from n1.dynamics import mass_matrix, gravity_stiffness, tcp_jacobian

def linearized_matrices(q_eq: np.ndarray, p: ArmParams):
    q_eq = np.asarray(q_eq, dtype=float)
    M0 = mass_matrix(q_eq, p)
    K0 = p.K + gravity_stiffness(q_eq, p)
    return M0, K0

def modal_analysis(q_eq: np.ndarray, p: ArmParams):
    """ Solve the system M0 * epsilon'' + K0 * epsilon = 0
    and return the undamped modes : f natural frequencies (ascending)
    and phi modes mass-normalized and positive"""
    M0, K0 = linearized_matrices(q_eq, p)
    omega_squared, phi = eigh(K0,M0)
    if omega_squared[0] <= 0.0:
        raise RuntimeError("modal_analysis: K0 not positive definite")
    for r in range(phi.shape[1]): # normalize the sign of every eigenvector.
     # one mode equal one column
        if phi[np.argmax(np.abs(phi[:, r])), r] < 0:
            phi[:, r] = -phi[:, r]
    f = (np.sqrt(omega_squared)) / (2 * np.pi)
    return f, phi

def tcp_mode_shape(q_eq: np.ndarray, phi: np.ndarray, p: ArmParams):
    """ Return the direction and the amplitude of the vibration at the TCP"""
    q_eq = np.asarray(q_eq, dtype=float)
    J = tcp_jacobian(q_eq, p)
    U = J @ phi
    return U

def strain_energy_share(phi: np.ndarray, p: ArmParams):
    """Share of the strain energy of mode r stored in joint i: e_ir = k_i phi_ir^2 / sum_j k_j phi_jr^2.
    Each column sums to 1. With g = 0, e_ir = d ln(omega_r^2) / d ln(k_i), so
    delta f_r / f_r ~ (e_ir / 2) * delta k_i / k_i  (Wu 2021, eq. 54; Busch et al. 2022, p. 7-8)."""
    energy = np.diag(p.K)[:, None] * phi**2
    return energy / energy.sum(axis=0)






def locked_joint_frequencies(q_eq: np.ndarray, p: ArmParams):
    """Closed-form limits of the first natural frequency when one joint becomes rigid
    (Spong 1987, k -> infinity), gravity stiffness included:
        k1 -> inf (shoulder locked): f = sqrt(K0_22 / M0_22) / 2pi,  M0_22 = a3
        k2 -> inf (elbow locked):    f = sqrt(K0_11 / M0_11) / 2pi,  M0_11 = a1 + 2 a2 cos q2
    K0 = K + dG/dq(q_eq), M0 = M(q_eq). Returns (f_shoulder_locked, f_elbow_locked) [Hz];
    NaN when the remaining 1-DOF system is unstable (K0_ii <= 0). With g = 0 they equal
    metrics.effective_inertias f_lock2, f_lock1."""
    M0, K0 = linearized_matrices(q_eq, p)
    out = []
    for i in (1, 0):
        out.append(np.sqrt(K0[i, i] / M0[i, i]) / (2 * np.pi) if K0[i, i] > 0 else np.nan)
    return tuple(out)
