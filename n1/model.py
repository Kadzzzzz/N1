"""Model of the N1 arm: equations of motion, kinematics and static equilibrium.

Second module of the chain params -> model -> modal -> sweeps -> plots; also used by
simulate.py (path A, beside the chain).
Full non-linear model, rigid links and elastic joints, reduced form of De Luca & Book
(2008, eq. 13.9), topology of Pietruś & Gierlak (2023):

    M(q) q'' + h(q, q') + G(q) + K (q - theta) + D (q' - theta') = 0

* M(q): mass matrix, h(q, q'): Coriolis / centrifugal terms, G(q): gravity torque
* K, D: joint stiffness and viscous damping between link and motor
* theta(t): motor angles (link side), imposed (no motor dynamics, open loop)
Static equilibrium: G(q) + K (q - theta) = 0 (direct: theta from q; inverse: q from theta).
Provides M, h, G, dG/dq and the energies to modal.py, rhs() to simulate.py, kinematics to all.

Conventions of the whole package (the other modules refer here)
* Units: SI everywhere (m, kg, s, N m/rad); frequencies f in Hz, angular frequencies in rad/s.
* Frame: base A at the origin, x horizontal, y vertical upwards; gravity g acts along -y.
* Angles, counter-clockwise positive: q1 = link 1 from the +x axis (horizontal), q2 = link 2
  relative to link 1 (q2 = 0: stretched arm). theta = motor angles on the link side (gear
  ratio already applied), so that K (q - theta) is the spring torque. alpha = q - q_eq is
  the vibration about a static equilibrium q_eq.
* DOF ordering: always (shoulder, elbow) = (joint A with k1, joint B with k2);
  state x = [q1, q2, q1', q2'].
* Radians in every function of n1; degrees only at the table interface: the q1, q2 inputs
  of sweeps.sweep, the columns q1_deg, q2_deg, C_angle_deg, and therefore plots.
* Mode shapes (modal.modal_analysis): columns of phi, ascending frequency, mass-normalised
  (phi^T M0 phi = I), sign fixed so that the largest component of each column is positive.
"""
import numpy as np
from n1.params import ArmParams

from scipy.optimize import root

# Equation-of-motion terms

def mass_matrix(q: np.ndarray, p: ArmParams):
    """Mass matrix M(q).

    Parameters
    ----------
    q : array_like, shape (2,)
        Link angles (q1, q2) [rad].
    p : ArmParams

    Returns
    -------
    ndarray, shape (2, 2)
        Symmetric positive definite M(q) [kg m^2]; depends on q2 only.

    Notes
    -----
    M11 = a1 + 2 a2 cos q2,  M12 = a3 + a2 cos q2,  M22 = a3 (ArmParams.inertia_coeffs).
    """
    a1, a2, a3 = p.inertia_coeffs
    c2 = np.cos(q[1])
    return np.array([[a1 + 2 * a2 * c2, a3 + a2 * c2],
                     [a3 + a2 * c2, a3]])


def coriolis_vector(q: np.ndarray, qd: np.ndarray, p: ArmParams):
    """Coriolis and centrifugal torques h(q, q') [N m], shape (2,).

    q : (2,) [rad], qd : (2,) link velocities [rad/s].
    h = a2 sin q2 (-(2 q1' q2' + q2'^2), q1'^2).
    """
    _, a2, _ = p.inertia_coeffs
    s2 = np.sin(q[1])
    return np.array([-a2 * s2 * (2 * qd[0] * qd[1] + qd[1] ** 2),
                     a2 * s2 * qd[0] ** 2])


def gravity_vector(q: np.ndarray, p: ArmParams):
    """Gravity term G(q) = dV/dq [N m], shape (2,), for q (2,) [rad].

    G = g (A cos q1 + B cos(q1 + q2), B cos(q1 + q2)) (ArmParams.gravity_coeffs).
    Sign: G is on the left-hand side of the equation of motion, so it is the torque the
    springs must supply to hold the pose; the torque of gravity on the links is -G.
    """
    A, B = p.gravity_coeffs
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    return p.g * np.array([A * c1 + B * c12, B * c12])


def gravity_stiffness(q: np.ndarray, p: ArmParams):
    """Gravity ('geometric') stiffness dG/dq [N m/rad], shape (2, 2), symmetric.

    Added to K in the linearised stiffness K0 = K + dG/dq (Huynh et al. 2020, eq. 18).
    Its terms are negative (softening) when the centres of mass lie above their joint
    (sin > 0, arm pointing up) and positive when they hang below.
    """
    A, B = p.gravity_coeffs
    s1, s12 = np.sin(q[0]), np.sin(q[0] + q[1])
    return -p.g * np.array([[A * s1 + B * s12, B * s12],
                            [B * s12, B * s12]])

def gravitational_potential_energy(q: np.ndarray, p: ArmParams):
    """Gravitational potential energy V_g(q) [J], zero when both links are horizontal."""
    A, B = p.gravity_coeffs
    return p.g * (A * np.sin(q[0]) + B * np.sin(q[0] + q[1]))


def potential_energy(q: np.ndarray, theta: np.ndarray, p: ArmParams):
    """Potential energy V = 1/2 (q - theta)^T K (q - theta) + V_g(q) [J].

    q, theta : (2,) link and motor angles [rad].
    """
    dq = np.asarray(q) - np.asarray(theta)
    return 0.5 * dq @ p.K @ dq + gravitational_potential_energy(q, p)


def kinetic_energy(q: np.ndarray, qd: np.ndarray, p: ArmParams):
    """Kinetic energy T = 1/2 q'^T M(q) q' [J]; q (2,) [rad], qd (2,) [rad/s]."""
    qd = np.asarray(qd)
    return 0.5 * qd @ mass_matrix(q, p) @ qd

def total_energy(q: np.ndarray, qd: np.ndarray, theta: np.ndarray, p: ArmParams):
    """Mechanical energy T + V [J]; constant in time when D = 0 and theta is constant."""
    return potential_energy(q, theta, p) + kinetic_energy(q, qd, p)

# Kinematic

def joint_positions(q: np.ndarray, p: ArmParams):
    """Positions of A (base), B (elbow) and C (TCP) for the link angles q (2,) [rad].

    Returns
    -------
    ndarray, shape (3, 2)
        Rows A, B, C; columns x, y [m]. A is always (0, 0).
    """
    q1, q12 = q[0], q[0] + q[1]
    B = np.array([p.l1 * np.cos(q1), p.l1 * np.sin(q1)])
    C = B + np.array([p.l2 * np.cos(q12), p.l2 * np.sin(q12)])
    return np.vstack([np.zeros(2), B, C])


def tcp_position(q: np.ndarray, p: ArmParams):
    """TCP position (x_C, y_C) [m], shape (2,), for q (2,) [rad]."""
    return joint_positions(q, p)[2]


def tcp_jacobian(q: np.ndarray, p: ArmParams):
    """TCP Jacobian J = d(x_C, y_C)/dq [m/rad], shape (2, 2), for q (2,) [rad].

    Column i is the TCP velocity per unit velocity of joint i. Singular (det J = 0) for
    the stretched or folded arm (sin q2 = 0).
    """
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([[-p.l1 * s1 - p.l2 * s12, -p.l2 * s12],
                     [p.l1 * c1 + p.l2 * c12, p.l2 * c12]])

# Static equilibrium


def _residual(q: np.ndarray, theta: np.ndarray, p: ArmParams):
    """Static balance G(q) + K (q - theta) [N m]; zero at equilibrium."""
    return gravity_vector(q, p) + p.K @ (q - theta)

def _equilibrium_jacobian(q: np.ndarray, p: ArmParams):
    """d(residual)/dq = K + dG/dq = K0 [N m/rad]."""
    return gravity_stiffness(q, p) + p.K

def stability_control(q: np.ndarray, p: ArmParams):
    """True if the equilibrium q (2,) [rad] is stable, i.e. K0 = K + dG/dq is positive definite.

    A non positive definite K0 means the arm buckles under gravity; it would also make the
    Newton-type solve of equilibrium_pose_from_motor_angle unreliable.
    """
    K0= _equilibrium_jacobian(q, p)
    return np.linalg.eigvalsh(K0)[0] > 0 # K0 symmetric: eigvalsh, ascending, [0] = smallest

def motor_angles_for_equilibrium_pose(q_eq: np.ndarray, p: ArmParams):
    """Direct problem: motor angles theta such that q_eq is a static equilibrium.

    Parameters
    ----------
    q_eq : array_like, shape (2,)
        Desired link angles [rad].
    p : ArmParams

    Returns
    -------
    ndarray, shape (2,)
        theta = q_eq + K^-1 G(q_eq) [rad] (closed form, from G(q_eq) + K (q_eq - theta) = 0).
        The stability of q_eq is not checked here (see stability_control).
    """
    q_eq = np.asarray(q_eq, dtype=float)
    return q_eq + np.linalg.solve(p.K, gravity_vector(q_eq, p))

def equilibrium_pose_from_motor_angle(theta: np.ndarray, p: ArmParams, q0=None):
    """Inverse problem: link angles q reached at rest for given motor angles theta.

    Parameters
    ----------
    theta : array_like, shape (2,)
        Motor angles [rad].
    p : ArmParams
    q0 : array_like, shape (2,), optional
        Initial guess [rad]; default theta.

    Returns
    -------
    ndarray, shape (2,)
        q [rad] solving G(q) + K (q - theta) = 0 (scipy root, 'hybr', analytic Jacobian K0).
        If several equilibria exist, the one reached from q0.

    Raises
    ------
    RuntimeError
        Solver failure, residual too large, or unstable equilibrium (K0 not positive definite).
    """
    theta = np.asarray(theta, dtype=float)
    q0 = theta.copy() if q0 is None else np.array(q0, dtype=float) # q differs from theta only by the small deflection K^-1 G
    sol = root(_residual,q0, jac=lambda q,theta ,p: _equilibrium_jacobian(q,p),
               args=(theta,p), method="hybr", tol=1e-12)
    if not sol.success:
        raise RuntimeError(f"equilibrium_pose: solver failed ({sol.message})")
    q = sol.x
    # Residual check: success alone does not prove the balance is satisfied.
    # Tolerance relative to the torques involved; the absolute 1e-12 N m covers scale = 0 (g = 0, q = theta)
    res = np.linalg.norm(_residual(q, theta, p))
    scale = np.linalg.norm(gravity_vector(q, p)) + np.linalg.norm(p.K @ (q - theta))
    if res > 1e-9 * scale + 1e-12:
        raise RuntimeError(f"equilibrium_pose: residual too large ({res:.3e} N m)")

    # Stability check: K0 must be positive definite (otherwise the arm buckles)
    if not stability_control(q,p):
        raise RuntimeError("equilibrium_pose: unstable equilibrium (K0 not positive definite)")
    return q

def static_deflection(q_eq: np.ndarray, p: ArmParams):
    """Joint deflection q_eq - theta = -K^-1 G(q_eq) [rad], shape (2,), due to gravity at pose q_eq."""
    return np.asarray(q_eq) - motor_angles_for_equilibrium_pose(q_eq,p)


# State-space right-hand side for scipy.integrate.solve_ivp

def constant_motors(theta: np.ndarray):
    """Motor trajectory for a fixed pose: theta(t) = const, theta'(t) = 0.

    Returns a callable t -> (theta (2,) [rad], theta' (2,) [rad/s]), as expected by rhs.
    """
    theta = np.array(theta, dtype=float)
    zero = np.zeros_like(theta)
    return lambda t: (theta, zero)


def rhs(t: float, x: np.ndarray, p: ArmParams, motors):
    """State derivative x' of the full non-linear model, for scipy.integrate.solve_ivp.

    Parameters
    ----------
    t : float
        Time [s].
    x : ndarray, shape (4,)
        State [q1, q2, q1', q2'] [rad, rad/s].
    p : ArmParams
    motors : callable
        motors(t) -> (theta (2,) [rad], theta' (2,) [rad/s]), e.g. constant_motors(theta).

    Returns
    -------
    ndarray, shape (4,)
        [q1', q2', q1'', q2''] [rad/s, rad/s^2], with
        q'' = M(q)^-1 (-h - G - K (q - theta) - D (q' - theta')).
    """
    q, qd = x[:2], x[2:]
    theta, thetad = motors(t)
    tau = -(coriolis_vector(q, qd, p) + gravity_vector(q, p)
            + p.K @ (q - theta) + p.D @ (qd - thetad))
    qdd = np.linalg.solve(mass_matrix(q, p), tau)
    return np.concatenate([qd, qdd])
