"""Time integration of the full non-linear N1 model:
    x = [q, q'],  x' = rhs(t, x) from dynamics.py
Used to cross-check the linearised modal analysis and for motions (point-to-point)."""

import numpy as np
from scipy.integrate import solve_ivp
from n1.params import ArmParams
from n1.dynamics import rhs, constant_motors, total_energy, potential_energy, mass_matrix, tcp_jacobian
from n1.statics import motor_angles_for_equilibrium_pose

def simulate(x0, p, motors, t_end, fs=1000.0, rtol=1e-10, atol=1e-12):
    """Generic integrator. Returns t , q , qd"""
    t = np.arange(0.0,t_end,1.0/fs)
    x0 = np.asarray(x0, dtype=float)
    sol = solve_ivp(rhs, (0.0, t[-1]), x0, method="DOP853", t_eval=t, rtol=rtol, atol=atol, args=(p, motors))
    if not sol.success:
        raise RuntimeError(f"simulate: solver failed ({sol.message})")
    q, qd = sol.y[:2], sol.y[2:]
    return t, q, qd

def free_vibration(q_eq, p, alpha0=None, qd0=None, t_end=20.0, fs=1000.0):
    """Free vibration about the equilibrium q_eq, motors locked at theta_eq.
    Initial state: q = q_eq + alpha0, q' = qd0. Returns t, q, qd, theta_eq."""
    q_eq = np.asarray(q_eq, dtype=float)
    theta_eq = motor_angles_for_equilibrium_pose(q_eq, p)
    motors = constant_motors(theta_eq)
    if alpha0 is None:
        alpha0 = np.zeros(2)
    else:
        alpha0 = np.asarray(alpha0, dtype=float)
    if qd0 is None:
        qd0 = np.zeros(2)
    else:
        qd0 = np.asarray(qd0, dtype=float)
    x0 = np.concatenate([q_eq + alpha0, qd0])
    t, q, qd = simulate(x0, p, motors, t_end=t_end, fs=fs)
    return t, q, qd, theta_eq


def hammer_velocity(q_eq, p, impulse):
    """Initial joint velocity after an impulse I [N s] (2-vector) at the TCP: qd0 = M0^-1 J^T I."""
    q_eq = np.asarray(q_eq, dtype=float)
    M0 = mass_matrix(q_eq, p)
    J = tcp_jacobian(q_eq, p)
    return np.linalg.solve(M0, J.T @ np.asarray(impulse, dtype=float))

def vibration_energy(q, qd, theta, q_eq, p):
    """Mechanical energy above the equilibrium level, H(t) - V(q_eq), for each time sample"""
    V_eq = potential_energy(q_eq, theta, p)
    H = np.array([total_energy(q[:,i], qd[:,i], theta, p)
                  for i in range(q.shape[1])])
    return H - V_eq
