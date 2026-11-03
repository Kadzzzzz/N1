"""Linearised modal analysis of the N1 arm about a static equilibrium q_eq:
    M0 alpha'' + K0 alpha = 0,   M0 = M(q_eq),   K0 = K + dG/dq(q_eq)
alpha = q - q_eq: small joint deflection about the equilibrium.
Also: energy shares (strain per joint, kinetic per body), static compliance at the TCP,
modal damping, and linear responses (FRF, hammer test).
"""
import numpy as np
from scipy.linalg import eigh

from n1.params import ArmParams
from n1.model import mass_matrix, gravity_stiffness, tcp_jacobian


# =============================================================================
# 1. Modes
# =============================================================================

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


def one_joint_frequency(k, J):
    """Frequency of one elastic joint of stiffness k [N m/rad] driving the inertia J [kg m^2],
    the other joint rigid: f = sqrt(k / J) / 2 pi [Hz]. Scalars or arrays.
    For N1: f_sh = one_joint_frequency(k1, M11) (elbow rigid, only the shoulder is elastic),
    f_el = one_joint_frequency(k2, M22) (shoulder rigid)."""
    return np.sqrt(np.asarray(k, dtype=float) / np.asarray(J, dtype=float)) / (2 * np.pi)


def dunkerley_bound(ratio):
    """Lower bound of f1 / min(f_sh, f_el) as a function of ratio = f_el / f_sh.
    Dunkerley (trace of K^-1 M): 1 / f1^2 <= 1 / f_sh^2 + 1 / f_el^2, hence
        f1 / min(f_sh, f_el) >= 1 / sqrt(1 + min(ratio, 1 / ratio)^2).
    The upper bound is 1 (Rayleigh quotient with the trial shapes (1, 0) and (0, 1)):
        f1 <= min(f_sh, f_el).
    Both bounds are exact for g = 0. The band is widest at ratio = 1 (bound 1 / sqrt(2))."""
    ratio = np.asarray(ratio, dtype=float)
    return 1.0 / np.sqrt(1.0 + np.minimum(ratio, 1.0 / ratio) ** 2)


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


BODIES = {                       # body name -> (mass field, inertia field) of ArmParams
    "link1": ("m1", "Ic1"),
    "elbow": ("m_B", "I_B"),     # actuator at the elbow B
    "link2": ("m2", "Ic2"),
    "wrist": ("m_C", "I_C"),     # wrist actuators at the TCP C
    "payload": ("m_P", "I_P"),
}


def kinetic_energy_share(q_eq, phi: np.ndarray, p: ArmParams):
    """Share of the kinetic energy of mode r carried by each body b:
    t_br = phi_r^T M_b phi_r / phi_r^T M0 phi_r, where M_b is the part of M0 due to body b.
    For each mode, the shares sum to 1. With g = 0, t_br = -d ln(omega_r^2) / d ln(s_b) when
    the mass and inertia of body b are scaled by s_b: the body that carries the kinetic energy
    is the one whose mass lowers the frequency (dual of strain_energy_share; "modal energy
    analysis" in FE codes). Returns {body: array of n_modes shares}.
    M0 is linear in the mass and inertia of each body (geometry fixed), so
    M_b = M0(body b doubled) - M0(p) exactly."""
    q_eq = np.asarray(q_eq, dtype=float)
    M0 = mass_matrix(q_eq, p)
    total = np.einsum("ir,ij,jr->r", phi, M0, phi)                  # = 1 (mass-normalised)
    shares = {}
    for body, (m, I) in BODIES.items():
        doubled = p.with_(**{m: 2 * getattr(p, m), I: 2 * getattr(p, I)})
        M_b = mass_matrix(q_eq, doubled) - M0
        shares[body] = np.einsum("ir,ij,jr->r", phi, M_b, phi) / total
    return shares


# =============================================================================
# 2. Static compliance
# =============================================================================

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


# =============================================================================
# 3. Damping
# =============================================================================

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


# =============================================================================
# 4. Responses
# =============================================================================

def frf_tcp(q_eq, p: ArmParams, freqs, zetas):
    """Receptance at the TCP by modal superposition (Mousavi et al. 2018 eq. 6-7):
    H(w) = sum_r U_r U_r^T / (w_r^2 - w^2 + 2 i zeta_r w_r w)   [m/N], shape (n_freqs, 2, 2).
    zetas: one damping ratio per mode (e.g. from modal_damping) or a single value.
    H(0) = static_compliance(q_eq, p)."""
    q_eq = np.asarray(q_eq, dtype=float)
    f, phi = modal_analysis(q_eq, p)
    U = tcp_mode_shape(q_eq, phi, p)
    omega_r = 2 * np.pi * f
    omega = 2 * np.pi * np.asarray(freqs, dtype=float)
    zetas = np.broadcast_to(np.asarray(zetas, dtype=float), omega_r.shape)   # scalar -> one per mode
    H = np.zeros((len(omega), 2, 2), dtype=complex)
    for r in range(len(omega_r)):
        den = omega_r[r]**2 - omega**2 + 2j * zetas[r] * omega_r[r] * omega   # (n_freqs,)
        H += np.outer(U[:, r], U[:, r]) / den[:, None, None]
    return H


def hammer_response(q_eq, p: ArmParams, impulse, t, zetas):
    """Linear response to an impulse I [N s] at the TCP at t = 0 (modal superposition):
    eta_r(0) = 0, eta_r'(0) = U_r^T I,
    eta_r(t) = eta_r'(0) exp(-zeta_r w_r t) sin(w_dr t) / w_dr,   w_dr = w_r sqrt(1 - zeta_r^2).
    Returns alpha = phi eta (2, N) [rad] and eta (n_modes, N).
    Contribution of mode r to alpha: np.outer(phi[:, r], eta[r])."""
    q_eq = np.asarray(q_eq, dtype=float)
    t = np.asarray(t, dtype=float)
    f, phi = modal_analysis(q_eq, p)
    U = tcp_mode_shape(q_eq, phi, p)
    omega_r = 2 * np.pi * f
    zetas = np.broadcast_to(np.asarray(zetas, dtype=float), omega_r.shape)
    omega_d = omega_r * np.sqrt(1 - zetas**2)
    eta_dot0 = U.T @ np.asarray(impulse, dtype=float)
    eta = np.zeros((len(omega_r), len(t)))
    for r in range(len(omega_r)):
        eta[r] = (eta_dot0[r] * np.exp(-zetas[r] * omega_r[r] * t)
                  * np.sin(omega_d[r] * t) / omega_d[r])
    return phi @ eta, eta
