"""Linearised modal analysis of the N1 arm about a static equilibrium q_eq:
    M0 alpha'' + K0 alpha = 0,   M0 = M(q_eq),   K0 = K + dG/dq(q_eq)
alpha = q - q_eq: small joint deflection about the equilibrium.
Also: static compliance at the TCP, modal damping, and linear responses (FRF, hammer test).
"""
import numpy as np
from scipy.linalg import eigh

from n1.params import ArmParams
from n1.model import mass_matrix, gravity_stiffness, tcp_jacobian


# Modes

def linearized_matrices(q_eq: np.ndarray, p: ArmParams):
    """M0 = M(q_eq) and K0 = K + dG/dq(q_eq) (joint stiffness + gravity stiffness)."""
    q_eq = np.asarray(q_eq, dtype=float)
    M0 = mass_matrix(q_eq, p)
    K0 = p.K + gravity_stiffness(q_eq, p)
    return M0, K0


def modal_analysis(q_eq: np.ndarray, p: ArmParams):
    """Solve M0 alpha'' + K0 alpha = 0 and return the undamped modes:
    f natural frequencies [Hz] (ascending), phi mode shapes (columns), mass-normalised
    (phi^T M0 phi = I), largest component of each column positive."""
    M0, K0 = linearized_matrices(q_eq, p)
    omega_squared, phi = eigh(K0, M0)
    if omega_squared[0] <= 0.0:
        raise RuntimeError("modal_analysis: K0 not positive definite")
    for r in range(phi.shape[1]):                     # one mode = one column
        if phi[np.argmax(np.abs(phi[:, r])), r] < 0:
            phi[:, r] = -phi[:, r]
    f = np.sqrt(omega_squared) / (2 * np.pi)
    return f, phi


def tcp_mode_shape(q_eq: np.ndarray, phi: np.ndarray, p: ArmParams):
    """Mode shapes at the TCP, U = J phi [m/rad]: column r = direction and relative
    amplitude of the TCP motion in mode r."""
    q_eq = np.asarray(q_eq, dtype=float)
    J = tcp_jacobian(q_eq, p)
    return J @ phi


def strain_energy_share(phi: np.ndarray, p: ArmParams):
    """Share of the strain energy of mode r stored in joint i: e_ir = k_i phi_ir^2 / sum_j k_j phi_jr^2.
    Each column sums to 1. With g = 0, e_ir = d ln(omega_r^2) / d ln(k_i), so
    delta f_r / f_r ~ (e_ir / 2) * delta k_i / k_i  (Wu 2021, eq. 54; Busch et al. 2022, p. 7-8)."""
    energy = np.diag(p.K)[:, None] * phi**2
    return energy / energy.sum(axis=0)



# Static compliance


def static_compliance(q_eq, p: ArmParams):
    """Static compliance at the TCP, C = J K0^-1 J^T [m/N] (Busch et al. 2022 eq. 4;
    Chan et al. 2026 eq. 7). A force F at the TCP gives the displacement C F."""
    q_eq = np.asarray(q_eq, dtype=float)
    _, K0 = linearized_matrices(q_eq, p)
    J = tcp_jacobian(q_eq, p)
    return J @ np.linalg.solve(K0, J.T)


def compliance_ellipse(C):
    """Ellipse of C: (largest compliance, smallest compliance [m/N], angle of the most
    compliant direction from the x axis [rad]). Stretched arm: smallest ~ 0 (det J = 0)."""
    values, vectors = np.linalg.eigh(C)                 # ascending eigenvalues
    v = vectors[:, 1]                                   # direction of the largest one
    return values[1], max(values[0], 0.0), float(np.arctan2(v[1], v[0]))



# Damping


def with_joint_damping(p: ArmParams, zeta: float, q_ref):
    """Joint dampers proportional to the stiffness, d_i = 2 zeta k_i / omega_1(q_ref)
    (Bottin et al. 2020 eq. 12). Then D = (2 zeta / omega_1) K: mode 1 has zeta at q_ref,
    mode r has zeta * omega_r / omega_1 (stiffness-proportional damping).
    Returns a new ArmParams; p is unchanged."""
    f, _ = modal_analysis(q_ref, p)
    beta = 2 * zeta / (2 * np.pi * f[0])
    return p.with_(d1=beta * p.k1, d2=beta * p.k2)


def modal_damping(f, phi, p: ArmParams, model: str = "joint", zeta: float = None):
    """Damping ratio of each mode.
    model = 'joint': from the joint dampers of p, zeta_r = phi_r^T D phi_r / (2 omega_r)
                     (exact for proportional damping, first order otherwise).
    model = 'modal': the same zeta for every mode (Wu 2021 eq. 41a); zeta required."""
    omega = 2 * np.pi * np.asarray(f)
    if model == "joint":
        return np.einsum("ir,ij,jr->r", phi, p.D, phi) / (2 * omega)   # diag(phi^T D phi)
    if model == "modal":
        if zeta is None:
            raise ValueError("modal_damping: model='modal' needs zeta")
        return np.full(len(omega), float(zeta))
    raise ValueError(f"modal_damping: unknown model {model!r} ('joint' or 'modal')")


# Responses
