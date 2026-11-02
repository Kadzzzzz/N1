"""Model of the N1 arm: equations of motion, kinematics and static equilibrium.

    M(q) q'' + h(q, q') + G(q) + K (q - theta) + D (q' - theta') = 0

* M(q): mass matrix, h(q, q'): Coriolis / centrifugal terms, G(q): gravity torque
* K, D: joint stiffness and viscous damping between link and motor
* theta(t): motor angles (link side)
Static equilibrium: G(q) + K (q - theta) = 0 (direct: theta from q; inverse: q from theta).
"""
import numpy as np
from n1.params import ArmParams

from scipy.optimize import root

# Equation-of-motion terms

def mass_matrix(q: np.ndarray, p: ArmParams):
    a1, a2, a3 = p.inertia_coeffs
    c2 = np.cos(q[1])
    return np.array([[a1 + 2 * a2 * c2, a3 + a2 * c2],
                     [a3 + a2 * c2, a3]])


def coriolis_vector(q: np.ndarray, qd: np.ndarray, p: ArmParams):
    _, a2, _ = p.inertia_coeffs
    s2 = np.sin(q[1])
    return np.array([-a2 * s2 * (2 * qd[0] * qd[1] + qd[1] ** 2),
                     a2 * s2 * qd[0] ** 2])


def gravity_vector(q: np.ndarray, p: ArmParams):
    A, B = p.gravity_coeffs
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    return p.g * np.array([A * c1 + B * c12, B * c12])


def gravity_stiffness(q: np.ndarray, p: ArmParams):
    """dG/dq: 'geometric' stiffness"""
    A, B = p.gravity_coeffs
    s1, s12 = np.sin(q[0]), np.sin(q[0] + q[1])
    return -p.g * np.array([[A * s1 + B * s12, B * s12],
                            [B * s12, B * s12]])

def gravitational_potential_energy(q: np.ndarray, p: ArmParams):
    A, B = p.gravity_coeffs
    return p.g * (A * np.sin(q[0]) + B * np.sin(q[0] + q[1]))


def potential_energy(q: np.ndarray, theta: np.ndarray, p: ArmParams):
    dq = np.asarray(q) - np.asarray(theta)
    return 0.5 * dq @ p.K @ dq + gravitational_potential_energy(q, p)


def kinetic_energy(q: np.ndarray, qd: np.ndarray, p: ArmParams):
    qd = np.asarray(qd)
    return 0.5 * qd @ mass_matrix(q, p) @ qd

def total_energy(q: np.ndarray, qd: np.ndarray, theta: np.ndarray, p: ArmParams):
    return potential_energy(q, theta, p) + kinetic_energy(q, qd, p)

# Kinematic

def joint_positions(q: np.ndarray, p: ArmParams):
    """Coordinates of A, B, C as a (3, 2) array."""
    q1, q12 = q[0], q[0] + q[1]
    B = np.array([p.l1 * np.cos(q1), p.l1 * np.sin(q1)])
    C = B + np.array([p.l2 * np.cos(q12), p.l2 * np.sin(q12)])
    return np.vstack([np.zeros(2), B, C])


def tcp_position(q: np.ndarray, p: ArmParams):
    return joint_positions(q, p)[2]


def tcp_jacobian(q: np.ndarray, p: ArmParams):
    """d(x_C, y_C)/dq, (2, 2)."""
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([[-p.l1 * s1 - p.l2 * s12, -p.l2 * s12],
                     [p.l1 * c1 + p.l2 * c12, p.l2 * c12]])

# Static equilibrium


def _residual(q: np.ndarray, theta: np.ndarray, p: ArmParams):
    """Static equilibrium G(q) + K(q - theta) = 0 at equilibrium"""
    return gravity_vector(q, p) + p.K @ (q - theta)

def _equilibrium_jacobian(q: np.ndarray, p: ArmParams):
    """ d(residual)/dq = K + dG/dq = K0"""
    return gravity_stiffness(q, p) + p.K

def stability_control(q: np.ndarray, p: ArmParams):
    """K0 = K + dG/dq needs to be positive-definite
    to ensure the stability of the equilibrium
    and the convergence of resolution
    return true if K0 positive-definite"""
    K0= _equilibrium_jacobian(q, p)
    return np.linalg.eigvalsh(K0)[0] > 0 # check if the lowest eigenvalue > 0

def motor_angles_for_equilibrium_pose(q_eq: np.ndarray, p: ArmParams):
    """Direct problem: motor angles theta such that q_eq is a static equilibrium:
    G(q_eq) + K (q_eq - theta) = 0  ->  theta = q_eq + K^-1 G(q_eq)."""
    q_eq = np.asarray(q_eq, dtype=float)
    return q_eq + np.linalg.solve(p.K, gravity_vector(q_eq, p))

def equilibrium_pose_from_motor_angle(theta: np.ndarray, p: ArmParams, q0=None):
    """Inverse problem: link angles reached for given motor angles.
    Solves G(q) + K (q - theta) = 0"""
    theta = np.asarray(theta, dtype=float)
    q0 = theta.copy() if q0 is None else np.array(q0, dtype=float) # q0 is already same order of magnitude than theta
    sol = root(_residual,q0, jac=lambda q,theta ,p: _equilibrium_jacobian(q,p),
               args=(theta,p), method="hybr", tol=1e-12)
    if not sol.success:
        raise RuntimeError(f"equilibrium_pose: solver failed ({sol.message})")
    q = sol.x
    # Residual check: success alone does not prove the balance is satisfied
    res = np.linalg.norm(_residual(q, theta, p))
    scale = np.linalg.norm(gravity_vector(q, p)) + np.linalg.norm(p.K @ (q - theta))
    if res > 1e-9 * scale + 1e-12:
        raise RuntimeError(f"equilibrium_pose: residual too large ({res:.3e} N m)")

    # Stability check: K0 must be positive definite (otherwise the arm buckles)
    if not stability_control(q,p):
        raise RuntimeError("equilibrium_pose: unstable equilibrium (K0 not positive definite)")
    return q

def static_deflection(q_eq: np.ndarray, p: ArmParams):
    """Joint deflection q - theta due to gravity in pose q_eq"""
    return np.asarray(q_eq) - motor_angles_for_equilibrium_pose(q_eq,p)


# State-space right-hand side for scipy.integrate.solve_ivp

def constant_motors(theta: np.ndarray):
    """Motor trajectory for a fixed pose: theta(t) = const, theta'(t) = 0."""
    theta = np.array(theta, dtype=float)
    zero = np.zeros_like(theta)
    return lambda t: (theta, zero)


def rhs(t: float, x: np.ndarray, p: ArmParams, motors):
    """x = [q1, q2, q1', q2'];  motors(t) -> (theta, theta')."""
    q, qd = x[:2], x[2:]
    theta, thetad = motors(t)
    tau = -(coriolis_vector(q, qd, p) + gravity_vector(q, p)
            + p.K @ (q - theta) + p.D @ (qd - thetad))
    qdd = np.linalg.solve(mass_matrix(q, p), tau)
    return np.concatenate([qd, qdd])



