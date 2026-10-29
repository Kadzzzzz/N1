
import numpy as np
from scipy.optimize import root

from n1.params import ArmParams
from n1.dynamics import (gravity_vector, gravity_stiffness)

def _residual(q: np.ndarray, theta: np.ndarray, p: ArmParams):
    """Static equilibrium G(q) + K(q - theta) = 0 at equilibrium"""
    return gravity_vector(q, p) + p.K @ (q - theta)

def _jacobian(q: np.ndarray, p: ArmParams):
    """ d(residual)/dq = K + dG/dq = K0"""
    return gravity_stiffness(q, p) + p.K

def stability_control(q: np.ndarray, p: ArmParams):
    """K0 = K + dG/dq needs to be positive-definite
    to ensure the stability of the equilibrium
    and the convergence of resolution
    return true if K0 positive-definite"""
    K0= _jacobian(q, p)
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
    sol = root(_residual,q0, jac=lambda q,theta ,p: _jacobian(q,p),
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



def gravity_to_stiffness_ratios(p: ArmParams):
    """Dimensionless gravity / joint stiffness ratios (g A / k1, g B / k2) [-] (printed by
    ArmParams.summary). They are gearbox deflections [rad] in two reference poses:
        q = (0, 90 deg):   G = (g A, 0)  ->  q1 - theta1 = -g A / k1
        q = (-90, 90 deg): G = (g B, g B) -> q2 - theta2 = -g B / k2
    and measure how much gravity softens K0 = K + dG/dq (|dG2/dq2| <= g B)."""
    A, B = p.gravity_coeffs
    return p.g * A / p.k1, p.g * B / p.k2
