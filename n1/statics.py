
import numpy as np

from n1.params import ArmParams

def motor_angles_for_pose(q_eq: np.ndarray, p: ArmParams) -> np.ndarray:
    """Motor angles theta such that q_eq is a static equilibrium (exact):
    G(q_eq) + K (q_eq - theta) = 0  ->  theta = q_eq + K^-1 G(q_eq)."""
    q_eq = np.asarray(q_eq, dtype=float)
    return q_eq + np.linalg.solve(p.K, gravity_vector(q_eq, p))


def static_deflection(q_eq: np.ndarray, p: ArmParams) -> np.ndarray:
    """Joint deflection q - theta due to gravity in pose q_eq (P&G alpha_st)."""
    return np.asarray(q_eq) - motor_angles_for_pose(q_eq, p)


def equilibrium_from_motors(theta: np.ndarray, p: ArmParams) -> np.ndarray:
    """Inverse problem: link angles reached for given motor angles."""
    theta = np.asarray(theta, dtype=float)
    def residual(q):
        return gravity_vector(q, p) + p.K @ (q - theta)
    sol = fsolve(residual, theta, xtol=1e-12)
    if np.max(np.abs(residual(sol))) > 1e-8 * max(p.k1, p.k2):
        raise RuntimeError("equilibrium not found")
    return sol