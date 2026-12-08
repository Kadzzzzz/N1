"""Linearised modal analysis of the N1 arm about a static equilibrium q_eq (path B, main tool):
    M0 alpha'' + K0 alpha = 0,   M0 = M(q_eq),   K0 = K + dG/dq(q_eq)   (Huynh et al. 2020, eq. 18)
alpha = q - q_eq: small joint deflection about the equilibrium, motors locked at theta_eq.

Third module of the chain params -> model -> modal -> sweeps -> plots; uses the
matrices of model.py and provides everything derived from the linear model: modes, energy
shares (strain per joint, kinetic per body), static compliance at the TCP, damping, and
linear responses (FRF, hammer test). The linearisation is in the vibration alpha, not in q:
M0 and K0 are exact at any pose. Assumptions: small vibrations, arm at rest (frozen
configuration), viscous damping. Conventions: see model.py.
"""
import numpy as np
from scipy.linalg import eigh

from n1.params import ArmParams
from n1.model import mass_matrix, gravity_stiffness, tcp_jacobian


# =============================================================================
# 1. Modes
# =============================================================================

def linearized_matrices(q_eq: np.ndarray, p: ArmParams):
    """Linearised mass and stiffness matrices at the equilibrium q_eq (2,) [rad].

    Returns
    -------
    M0 : ndarray, shape (2, 2)
        M(q_eq) [kg m^2].
    K0 : ndarray, shape (2, 2)
        K + dG/dq(q_eq) [N m/rad] (joint stiffness + gravity stiffness), symmetric.
    """
    q_eq = np.asarray(q_eq, dtype=float)
    M0 = mass_matrix(q_eq, p)
    K0 = p.K + gravity_stiffness(q_eq, p)
    return M0, K0


def modal_analysis(q_eq: np.ndarray, p: ArmParams):
    """Undamped modes of M0 alpha'' + K0 alpha = 0 at the equilibrium q_eq.

    Parameters
    ----------
    q_eq : array_like, shape (2,)
        Equilibrium link angles [rad].
    p : ArmParams

    Returns
    -------
    f : ndarray, shape (2,)
        Natural frequencies [Hz], ascending.
    phi : ndarray, shape (2, 2)
        Mode shapes as columns (phi[:, r] = mode r, rows = joints), mass-normalised
        (phi^T M0 phi = I, so phi^T K0 phi = diag(omega^2)), largest component positive.

    Raises
    ------
    RuntimeError
        K0 not positive definite (unstable equilibrium, buckling).
    """
    M0, K0 = linearized_matrices(q_eq, p)
    # eigh, not eig: K0 and M0 are symmetric and M0 is positive definite, so eigh returns real
    # ascending eigenvalues and M0-orthonormal eigenvectors (mass normalisation for free)
    omega_squared, phi = eigh(K0, M0)
    if omega_squared[0] <= 0.0:
        raise RuntimeError("modal_analysis: K0 not positive definite")
    for r in range(phi.shape[1]):                     # one mode = one column
        # eigenvectors have an arbitrary sign: fix it so results are reproducible
        if phi[np.argmax(np.abs(phi[:, r])), r] < 0:
            phi[:, r] = -phi[:, r]
    f = np.sqrt(omega_squared) / (2 * np.pi)
    return f, phi


def one_joint_frequency(k, J):
    """Frequency of one elastic joint driving one inertia, the other joint rigid.

    Parameters
    ----------
    k : float or array_like
        Joint stiffness [N m/rad].
    J : float or array_like
        Inertia seen by the joint [kg m^2] (broadcast with k).

    Returns
    -------
    float or ndarray
        f = sqrt(k / J) / 2 pi [Hz], gravity ignored.

    Notes
    -----
    For N1: f_sh = one_joint_frequency(k1, M11) (elbow rigid, only the shoulder is elastic),
    f_el = one_joint_frequency(k2, M22) (shoulder rigid).
    """
    return np.sqrt(np.asarray(k, dtype=float) / np.asarray(J, dtype=float)) / (2 * np.pi)


def dunkerley_bound(ratio):
    """Dunkerley lower bound of f1 / min(f_sh, f_el) [-] as a function of ratio = f_el / f_sh [-].

    Scalar or array, same shape as ratio.

    Notes
    -----
    Dunkerley (trace of K^-1 M): 1 / f1^2 <= 1 / f_sh^2 + 1 / f_el^2, hence
        f1 / min(f_sh, f_el) >= 1 / sqrt(1 + min(ratio, 1 / ratio)^2).
    The upper bound is 1 (Rayleigh quotient with the trial shapes (1, 0) and (0, 1)):
        f1 <= min(f_sh, f_el).
    Both bounds hold exactly for g = 0. The band is widest at ratio = 1 (bound 1 / sqrt(2)).
    """
    ratio = np.asarray(ratio, dtype=float)
    return 1.0 / np.sqrt(1.0 + np.minimum(ratio, 1.0 / ratio) ** 2)


def tcp_mode_shape(q_eq: np.ndarray, phi: np.ndarray, p: ArmParams):
    """Mode shapes at the TCP, U = J(q_eq) phi.

    Parameters
    ----------
    q_eq : array_like, shape (2,)
        Equilibrium link angles [rad].
    phi : ndarray, shape (2, n_modes)
        Joint mode shapes from modal_analysis.
    p : ArmParams

    Returns
    -------
    ndarray, shape (2, n_modes)
        Column r = (x, y) direction and relative amplitude of the TCP motion in mode r.
        J is in m/rad; U inherits the mass normalisation of phi (TCP displacement [m] per
        unit modal coordinate eta, alpha = phi eta).
    """
    q_eq = np.asarray(q_eq, dtype=float)
    J = tcp_jacobian(q_eq, p)
    return J @ phi


def strain_energy_share(phi: np.ndarray, p: ArmParams):
    """Share of the strain energy of each mode stored in each joint spring.

    Parameters
    ----------
    phi : ndarray, shape (2, n_modes)
        Joint mode shapes (any normalisation: the ratio removes it).
    p : ArmParams

    Returns
    -------
    ndarray, shape (2, n_modes)
        e_ir = k_i phi_ir^2 / sum_j k_j phi_jr^2 [-]; each column sums to 1.

    Notes
    -----
    Only the joint springs K count, not the gravity stiffness. With g = 0,
    e_ir = d ln(omega_r^2) / d ln(k_i), so delta f_r / f_r ~ (e_ir / 2) * delta k_i / k_i
    (Wu 2021, eq. 54; Busch et al. 2022, p. 7-8).
    """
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
    """Share of the kinetic energy of each mode carried by each body of BODIES.

    Parameters
    ----------
    q_eq : array_like, shape (2,)
        Equilibrium link angles [rad].
    phi : ndarray, shape (2, n_modes)
        Joint mode shapes from modal_analysis.
    p : ArmParams

    Returns
    -------
    dict
        {body: ndarray (n_modes,)}, t_br = phi_r^T M_b phi_r / phi_r^T M0 phi_r [-], where M_b
        is the part of M0 due to body b. For each mode, the shares sum to 1.

    Notes
    -----
    With g = 0, t_br = -d ln(omega_r^2) / d ln(s_b) when the mass and inertia of body b are
    scaled by s_b: the body that carries the kinetic energy is the one whose mass lowers the
    frequency (dual of strain_energy_share; "modal energy analysis" in FE codes).
    """
    q_eq = np.asarray(q_eq, dtype=float)
    M0 = mass_matrix(q_eq, p)
    total = np.einsum("ir,ij,jr->r", phi, M0, phi)                  # = 1 (mass-normalised)
    shares = {}
    for body, (m, I) in BODIES.items():
        # M0 is linear in the mass and inertia of each body (geometry fixed), so
        # M_b = M0(body b doubled) - M0(p) exactly, without writing M_b by hand
        doubled = p.with_(**{m: 2 * getattr(p, m), I: 2 * getattr(p, I)})
        M_b = mass_matrix(q_eq, doubled) - M0
        shares[body] = np.einsum("ir,ij,jr->r", phi, M_b, phi) / total
    return shares


# =============================================================================
# 2. Static compliance
# =============================================================================

def static_compliance(q_eq, p: ArmParams):
    """Static compliance at the TCP, C = J K0^-1 J^T (Busch et al. 2022 eq. 4; Chan et al. 2026 eq. 7).

    Parameters
    ----------
    q_eq : array_like, shape (2,)
        Equilibrium link angles [rad].
    p : ArmParams

    Returns
    -------
    ndarray, shape (2, 2)
        C [m/N], symmetric: a small extra force F (2,) [N] at the TCP moves it by C F [m].
        K0 includes the gravity stiffness, so C is the compliance about the loaded pose.
    """
    q_eq = np.asarray(q_eq, dtype=float)
    _, K0 = linearized_matrices(q_eq, p)
    J = tcp_jacobian(q_eq, p)
    return J @ np.linalg.solve(K0, J.T)


def compliance_ellipse(C):
    """Principal axes of a 2x2 compliance matrix C [m/N].

    Returns
    -------
    c_max, c_min : float
        Largest and smallest compliance [m/N]. c_min is clipped at 0: for the stretched arm
        (det J = 0) it is 0 up to round-off, which could be slightly negative.
    angle : float
        Angle of the most compliant direction from the +x axis [rad], in (-pi, pi].
    """
    values, vectors = np.linalg.eigh(C)                 # ascending eigenvalues
    v = vectors[:, 1]                                   # direction of the largest one
    return values[1], max(values[0], 0.0), float(np.arctan2(v[1], v[0]))


# =============================================================================
# 3. Damping
# =============================================================================

def with_joint_damping(p: ArmParams, zeta: float, q_ref):
    """Arm with joint dampers proportional to the stiffness, d_i = 2 zeta k_i / omega_1(q_ref)
    (Bottin et al. 2020 eq. 12).

    Parameters
    ----------
    p : ArmParams
    zeta : float
        Target damping ratio of mode 1 [-] (e.g. 0.02).
    q_ref : array_like, shape (2,)
        Pose [rad] at which omega_1 is computed.

    Returns
    -------
    ArmParams
        Copy of p with d1, d2 [N m s/rad] set; p is unchanged.

    Notes
    -----
    D = (2 zeta / omega_1) K: mode 1 has zeta at q_ref, mode r has zeta * omega_r / omega_1
    (stiffness-proportional damping). Exact for g = 0 only: with gravity, D is proportional
    to K, not to K0 = K + dG/dq, so these damping ratios are approximate (modal_damping
    with model='joint' gives the values actually obtained).
    """
    f, _ = modal_analysis(q_ref, p)
    beta = 2 * zeta / (2 * np.pi * f[0])
    return p.with_(d1=beta * p.k1, d2=beta * p.k2)


def modal_damping(f, phi, p: ArmParams, model: str = "joint", zeta: float = None):
    """Damping ratio of each mode [-], shape (n_modes,).

    Parameters
    ----------
    f : array_like, shape (n_modes,)
        Natural frequencies [Hz].
    phi : ndarray, shape (2, n_modes)
        Mass-normalised mode shapes (the formula below relies on phi^T M0 phi = I).
    p : ArmParams
    model : {'joint', 'modal'}
        'joint': from the joint dampers of p, zeta_r = phi_r^T D phi_r / (2 omega_r)
        (exact for proportional damping, first order otherwise).
        'modal': the same zeta for every mode (Wu 2021 eq. 41a); zeta required.
    zeta : float, optional
        Damping ratio for model='modal'.
    """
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
    """Receptance (displacement / force) at the TCP by modal superposition (Mousavi et al.
    2018 eq. 6-7).

    Parameters
    ----------
    q_eq : array_like, shape (2,)
        Equilibrium link angles [rad].
    p : ArmParams
    freqs : array_like, shape (n_freqs,)
        Excitation frequencies [Hz].
    zetas : float or array_like, shape (n_modes,)
        Modal damping ratios [-] (e.g. from modal_damping), or one value for all modes.

    Returns
    -------
    ndarray, complex, shape (n_freqs, 2, 2)
        H(w) = sum_r U_r U_r^T / (w_r^2 - w^2 + 2 i zeta_r w_r w) [m/N], (x, y) x (x, y).
        H(0) = static_compliance(q_eq, p).
    """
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
    """Linear response to an impulse at the TCP at t = 0 (hammer test, modal superposition).

    Parameters
    ----------
    q_eq : array_like, shape (2,)
        Equilibrium link angles [rad].
    p : ArmParams
    impulse : array_like, shape (2,)
        Impulse I = (I_x, I_y) applied at the TCP [N s].
    t : array_like, shape (N,)
        Times [s].
    zetas : float or array_like, shape (n_modes,)
        Modal damping ratios [-] (each < 1).

    Returns
    -------
    alpha : ndarray, shape (2, N)
        Joint vibration phi eta [rad]. Contribution of mode r: np.outer(phi[:, r], eta[r]).
    eta : ndarray, shape (n_modes, N)
        Modal coordinates: eta_r(0) = 0, eta_r'(0) = U_r^T I (mass-normalised modes),
        eta_r(t) = eta_r'(0) exp(-zeta_r w_r t) sin(w_dr t) / w_dr, w_dr = w_r sqrt(1 - zeta_r^2).
    """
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
