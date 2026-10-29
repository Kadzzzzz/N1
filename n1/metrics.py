"""Metrics of the N1 model built on the linearised modal analysis (path B).

TCP metrics (amplitudes, not only frequencies):
    static_compliance, compliance_ellipse, tcp_sag, christian_estimate
Damping (one definition shared by the linear and the non-linear models):
    with_joint_damping, modal_damping, damped_poles
Responses by modal superposition:
    frf_tcp, frf_max_singular_value, hammer_response_linear, modal_coordinates,
    tcp_displacement, operating_deflection, frf_point
Mode analysis:
    effective_inertias, participation, mac, mode_table
Parameter influence:
    sensitivities, tornado

Conventions: SI units, angles in rad, modes mass-normalised (Phi^T M0 Phi = I),
U = J(q_eq) Phi = TCP motion per unit modal coordinate.
"""
import numpy as np
import pandas as pd

from n1.params import ArmParams
from n1.dynamics import tcp_jacobian, tcp_position, mass_matrix
from n1.kinematics import point_on_link_jacobian
from n1.statics import motor_angles_for_equilibrium_pose
from n1.modal import linearized_matrices, modal_analysis, strain_energy_share, tcp_mode_shape


# ----------------------------------------------------------------------------- TCP statics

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
    values, vectors = np.linalg.eigh(C)                 # ascending
    v = vectors[:, 1]
    return values[1], max(values[0], 0.0), float(np.arctan2(v[1], v[0]))


def tcp_sag(q_eq, p: ArmParams):
    """TCP displacement due to gravity: p(q_eq) - p(theta_eq) [m], i.e. real TCP minus the TCP
    of the rigid arm commanded at the motor angles."""
    q_eq = np.asarray(q_eq, dtype=float)
    theta = motor_angles_for_equilibrium_pose(q_eq, p)
    return tcp_position(q_eq, p) - tcp_position(theta, p)


def christian_estimate(q_eq, p: ArmParams):
    """Estimate of the first natural frequency from the vertical static sag delta_y of the TCP:
    f_g = (1/2pi) sqrt(g / |delta_y|) [Hz] (Christian & Seering 1989, eq. 4).
    Christian & Seering find it to be a lower bound for their two-mass arm (p. 5), when gravity
    loads the arm along its first mode. This is NOT general: for the N1 arm it is below f1 for
    the stretched horizontal arm (set A, 16 kg: 3.27 vs 3.39 Hz) but above f1 at q2 = 90 deg,
    where gravity hardly loads mode 1 (6.9 vs 4.6 Hz). Use it as an order-of-magnitude check
    in poses where the sag direction matches the mode-1 TCP motion.
    NaN when g = 0 or no vertical sag."""
    dy = tcp_sag(q_eq, p)[1]
    if p.g == 0.0 or dy == 0.0:
        return np.nan
    return np.sqrt(p.g / abs(dy)) / (2 * np.pi)


# ----------------------------------------------------------------------------- damping

def with_joint_damping(p: ArmParams, zeta: float, q_ref):
    """Joint dampers proportional to the stiffness, d_i = 2 zeta k_i / omega_1(q_ref)
    (Bottin et al. 2020 eq. 12). Then D = (2 zeta / omega_1) K: mode 1 has zeta at q_ref,
    mode r has zeta * omega_r / omega_1 (stiffness-proportional damping)."""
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
        return np.einsum("ir,ij,jr->r", phi, p.D, phi) / (2 * omega)
    if model == "modal":
        if zeta is None:
            raise ValueError("modal_damping: model='modal' needs zeta")
        return np.full(len(omega), float(zeta))
    raise ValueError(f"modal_damping: unknown model {model!r} ('joint' or 'modal')")


def damped_poles(q_eq, p: ArmParams):
    """Poles of the damped linearised model from the state matrix
    A = [[0, I], [-M0^-1 K0, -M0^-1 D]] (Huynh et al. 2020 eq. 19-21).
    Returns f_n = |lambda|/2pi, zeta = -Re(lambda)/|lambda|, f_d = Im(lambda)/2pi, ascending."""
    M0, K0 = linearized_matrices(q_eq, p)
    n = M0.shape[0]
    A = np.block([[np.zeros((n, n)), np.eye(n)],
                  [-np.linalg.solve(M0, K0), -np.linalg.solve(M0, p.D)]])
    lam = np.linalg.eigvals(A)
    lam = lam[lam.imag > 0]
    lam = lam[np.argsort(np.abs(lam))]
    return np.abs(lam) / (2 * np.pi), -lam.real / np.abs(lam), lam.imag / (2 * np.pi)


# ----------------------------------------------------------------------------- responses

def frf_tcp(q_eq, p: ArmParams, freqs, zetas):
    """Receptance at the TCP by modal superposition (Mousavi et al. 2018 eq. 6-7):
    H(w) = sum_r U_r U_r^T / (w_r^2 - w^2 + 2 i zeta_r w_r w)   [m/N], shape (n_f, 2, 2).
    H(0) = static_compliance."""
    q_eq = np.asarray(q_eq, dtype=float)
    f, phi = modal_analysis(q_eq, p)
    U = tcp_mode_shape(q_eq, phi, p)
    wr = 2 * np.pi * f
    w = 2 * np.pi * np.asarray(freqs, dtype=float)[:, None]
    zetas = np.broadcast_to(np.asarray(zetas, dtype=float), wr.shape)
    den = wr ** 2 - w ** 2 + 2j * zetas * wr * w                        # (n_f, n_modes)
    return np.einsum("ir,jr,fr->fij", U, U, 1.0 / den)


def frf_max_singular_value(H):
    """Largest singular value of H(w) at each frequency [m/N]: compliance in the worst
    force direction."""
    return np.linalg.svd(H, compute_uv=False)[:, 0]


def hammer_response_linear(q_eq, p: ArmParams, impulse, t, zetas):
    """Free response of the linearised damped model to an impulse I [N s] at the TCP:
    eta_r(0) = 0, eta_r'(0) = phi_r^T J^T I,
    eta_r(t) = eta_r'(0) exp(-zeta_r w_r t) sin(w_dr t) / w_dr,   alpha = sum_r phi_r eta_r.
    Returns alpha (2, N) [rad] and the per-mode contributions (n_modes, 2, N)."""
    q_eq = np.asarray(q_eq, dtype=float)
    t = np.asarray(t, dtype=float)
    f, phi = modal_analysis(q_eq, p)
    J = tcp_jacobian(q_eq, p)
    wr = 2 * np.pi * f
    zetas = np.broadcast_to(np.asarray(zetas, dtype=float), wr.shape)
    wd = wr * np.sqrt(1 - zetas ** 2)
    eta_dot0 = phi.T @ J.T @ np.asarray(impulse, dtype=float)
    eta = (eta_dot0[:, None] * np.exp(-zetas[:, None] * wr[:, None] * t)
           * np.sin(wd[:, None] * t) / wd[:, None])                     # (n_modes, N)
    per_mode = phi.T[:, :, None] * eta[:, None, :]                       # (n_modes, 2, N)
    return per_mode.sum(axis=0), per_mode


def modal_coordinates(alpha, q_eq, p: ArmParams):
    """Modal coordinates of a joint vibration alpha (2, N): eta = Phi^T M0 alpha (n_modes, N).
    Gives the share of each mode in any free or residual response (Pietrus Fig. 9)."""
    M0, _ = linearized_matrices(q_eq, p)
    _, phi = modal_analysis(q_eq, p)
    return phi.T @ M0 @ np.asarray(alpha)


def tcp_displacement(alpha, q_eq, p: ArmParams):
    """Linearised TCP displacement of a joint vibration, u = J(q_eq) alpha [m].
    alpha: (2,), (2, N) or per-mode (n_modes, 2, N) as returned by hammer_response_linear."""
    J = tcp_jacobian(np.asarray(q_eq, dtype=float), p)
    return J @ np.asarray(alpha)


def operating_deflection(q_eq, p: ArmParams, freq, force, zetas):
    """Operating deflection shape at one frequency (Ansys 'harmonic response'): steady-state
    joint vibration alpha(w) [rad, complex] under a harmonic force F e^{iwt} [N] at the TCP,
        alpha(w) = sum_r phi_r (phi_r^T J^T F) / (w_r^2 - w^2 + 2 i zeta_r w_r w),  w = 2 pi freq
    (modal superposition, Ewins 2000 eq. 2.75; same denominator as frf_tcp).
    Physical motion: Re(alpha e^{iwt}). J alpha = frf_tcp(w) F; freq -> 0: J alpha = C F."""
    q_eq = np.asarray(q_eq, dtype=float)
    f, phi = modal_analysis(q_eq, p)
    J = tcp_jacobian(q_eq, p)
    wr = 2 * np.pi * f
    w = 2 * np.pi * float(freq)
    zetas = np.broadcast_to(np.asarray(zetas, dtype=float), wr.shape)
    eta = (phi.T @ J.T @ np.asarray(force, dtype=float)) / (wr ** 2 - w ** 2 + 2j * zetas * wr * w)
    return phi @ eta


def frf_point(q_eq, p: ArmParams, freqs, zetas, link: int, s):
    """Receptance from a force at the TCP to the displacement of the point at distance s on
    link 1 or 2 (probe), by modal superposition:
        H_s(w) = sum_r (J_s phi_r)(J phi_r)^T / (w_r^2 - w^2 + 2 i zeta_r w_r w)  [m/N] (n_f, 2, 2)
    J_s = point_on_link_jacobian. link 2, s = l2 gives frf_tcp; H_s(0) = J_s K0^-1 J^T."""
    q_eq = np.asarray(q_eq, dtype=float)
    f, phi = modal_analysis(q_eq, p)
    U = tcp_mode_shape(q_eq, phi, p)
    Us = point_on_link_jacobian(q_eq, p, link, s) @ phi
    wr = 2 * np.pi * f
    w = 2 * np.pi * np.asarray(freqs, dtype=float)[:, None]
    zetas = np.broadcast_to(np.asarray(zetas, dtype=float), wr.shape)
    den = wr ** 2 - w ** 2 + 2j * zetas * wr * w                        # (n_f, n_modes)
    return np.einsum("ir,jr,fr->fij", Us, U, 1.0 / den)


# ----------------------------------------------------------------------------- modes

def effective_inertias(q_eq, p: ArmParams):
    """Terms of M(q_eq) and the 'single joint' frequencies.
    M11 = inertia seen by the shoulder with the elbow locked, M22 = a3 = inertia seen by the
    elbow with the shoulder locked. f_lock_i = sqrt(k_i / M_ii) / 2pi (gravity stiffness
    neglected). Thomsen et al. 2021 plot f against this inertia (Fig. 21-25)."""
    M = mass_matrix(np.asarray(q_eq, dtype=float), p)
    return {"M11": M[0, 0], "M12": M[0, 1], "M22": M[1, 1],
            "f_lock1": np.sqrt(p.k1 / M[0, 0]) / (2 * np.pi),
            "f_lock2": np.sqrt(p.k2 / M[1, 1]) / (2 * np.pi)}


def _first_moment_jacobian(q, p: ArmParams):
    """S = sum_i m_i J_i (2x2): Jacobian of the mass-weighted position of all bodies
    (link 1, elbow mass, link 2, wrist + payload). S = m_tot * J_G (centre of mass)."""
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    e1 = np.array([[-s1, 0.0], [c1, 0.0]])                 # d(dir. of link 1)/dq
    e12 = np.array([[-s12, -s12], [c12, c12]])              # d(dir. of link 2)/dq
    m_tip = p.m_C + p.m_P
    return ((p.m1 * p.lc1 + (p.m_B + p.m2 + m_tip) * p.l1) * e1
            + (p.m2 * p.lc2 + m_tip * p.l2) * e12)


def participation(q_eq, p: ArmParams):
    """Participation factors for a base translation, as in FE modal software (Ansys
    'participation factor' and 'ratio of effective mass to total mass', per direction).
    Base acceleration a_b -> modal force -Gamma_r . a_b with Gamma_r = S phi_r (2 components:
    x, y) and S = sum_i m_i J_i. Effective mass m_eff,r = Gamma_r^2 [kg].
    The sum over the modes is < total mass: part of the mass moves rigidly with the base.
    Returns Gamma (2, n_modes) [kg^0.5] and m_eff / m_total (2, n_modes)."""
    q_eq = np.asarray(q_eq, dtype=float)
    _, phi = modal_analysis(q_eq, p)
    gamma = _first_moment_jacobian(q_eq, p) @ phi
    return gamma, gamma ** 2 / p.total_moving_mass


def mac(phi_a, phi_b, M=None):
    """Modal Assurance Criterion matrix, MAC_ij = |a_i^T M b_j|^2 / ((a_i^T M a_i)(b_j^T M b_j)),
    M = identity by default. 1 = same shape, 0 = orthogonal. Used to track modes in sweeps
    and to compare two models (Huynh et al. 2020 Fig. 11)."""
    phi_a, phi_b = np.atleast_2d(phi_a), np.atleast_2d(phi_b)
    M = np.eye(phi_a.shape[0]) if M is None else np.asarray(M)
    cross = phi_a.T @ M @ phi_b
    na = np.einsum("ir,ij,jr->r", phi_a, M, phi_a)
    nb = np.einsum("ir,ij,jr->r", phi_b, M, phi_b)
    return np.abs(cross) ** 2 / np.outer(na, nb)


def mode_table(q_eq, p: ArmParams, damping_model: str = "joint", zeta: float = None):
    """One row per mode, like the 'Tabular Data' of FE modal software:
    f, zeta, f_d, joint energy shares, TCP motion, participation and effective mass ratios."""
    q_eq = np.asarray(q_eq, dtype=float)
    f, phi = modal_analysis(q_eq, p)
    z = modal_damping(f, phi, p, damping_model, zeta)
    e = strain_energy_share(phi, p)
    U = tcp_mode_shape(q_eq, phi, p)
    gamma, ratio = participation(q_eq, p)
    rows = []
    for r in range(len(f)):
        rows.append({"mode": r + 1, "f [Hz]": f[r], "zeta [-]": z[r],
                     "f_d [Hz]": f[r] * np.sqrt(1 - z[r] ** 2),
                     "phi1": phi[0, r], "phi2": phi[1, r],
                     "e_shoulder": e[0, r], "e_elbow": e[1, r],
                     "Ux": U[0, r], "Uy": U[1, r],
                     "Gamma_x": gamma[0, r], "Gamma_y": gamma[1, r],
                     "meff_ratio_x": ratio[0, r], "meff_ratio_y": ratio[1, r]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- parameter influence

def _frequencies_or_nan(q_eq, p):
    try:
        return modal_analysis(q_eq, p)[0]
    except RuntimeError:
        return np.full(2, np.nan)


def sensitivities(p: ArmParams, q_eq, names, rel_step: float = 1e-4):
    """Normalised sensitivities (x / f) df/dx for each mode, by central finite differences
    on log(x) (Wu 2021 eq. 54 gives the analytical form). Returns {name: array(n_modes)};
    NaN for a parameter equal to zero. With g = 0: (k_i / f_r) df_r/dk_i = e_ir / 2."""
    out = {}
    for name in names:
        x = getattr(p, name)
        if x == 0:
            out[name] = np.full(2, np.nan)
            continue
        fp = _frequencies_or_nan(q_eq, p.with_(**{name: x * (1 + rel_step)}))
        fm = _frequencies_or_nan(q_eq, p.with_(**{name: x * (1 - rel_step)}))
        out[name] = (np.log(fp) - np.log(fm)) / (np.log(1 + rel_step) - np.log(1 - rel_step))
    return out


def tornado(p: ArmParams, q_eq, names, spread: float = 0.2, mode: int = 1):
    """f_mode at (1 - spread) x and (1 + spread) x for each parameter (others nominal).
    Returns a DataFrame sorted by decreasing effect (tornado chart). Zero-valued
    parameters are skipped."""
    f0 = _frequencies_or_nan(q_eq, p)[mode - 1]
    rows = []
    for name in names:
        x = getattr(p, name)
        if x == 0:
            continue
        lo = _frequencies_or_nan(q_eq, p.with_(**{name: x * (1 - spread)}))[mode - 1]
        hi = _frequencies_or_nan(q_eq, p.with_(**{name: x * (1 + spread)}))[mode - 1]
        rows.append({"parameter": name, "f_nominal": f0, "f_low": lo, "f_high": hi,
                     "rel_low": lo / f0 - 1, "rel_high": hi / f0 - 1,
                     "range": abs(hi - lo) / f0})
    return pd.DataFrame(rows).sort_values("range", ascending=False, ignore_index=True)
