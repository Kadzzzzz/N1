"""Full non-linear equations of motion of the N1 arm

    M(q) q'' + C(q, q') + G(q) + K (q - theta) + D (q' - theta') = 0

* M(q)      : mass matrix
* C(q, q')  : Coriolis / centrifugal terms
* G(q)      : Gravity torque
* K, D      : joint stiffness
* K, D      : viscous damping between link and locked motor
* theta(t)  : motor angles
"""
import numpy as np

from n1.params import ArmParams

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



