"""Point-to-point motions of the N1 arm and residual vibration (path A, full non-linear model).

Link-side reference q_d(t): polynomial rest-to-rest profile, septic by default
    s(tau) = 35 tau^4 - 84 tau^5 + 70 tau^6 - 20 tau^7   (velocity, acceleration, jerk = 0 at ends;
    Hubert et al. 2025a use a 7th-order polynomial; De Luca & Book p. 294-295 require a smooth q_d)
Motor command = quasi-static gravity compensation along the path (De Luca & Book eq. 13.19):
    theta_d = q_d + K^-1 G(q_d),   theta_d' = q_d' + K^-1 dG/dq(q_d) q_d'
so that the springs are excited by inertia only: the TCP deviation from the rigid arm at
q_d(t) measures the flexibility. Full inverse dynamics (De Luca eq. 13.13) would cancel it:
that is the control lever (DC6), not modelled here.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from n1.params import ArmParams
from n1.dynamics import gravity_vector, gravity_stiffness, tcp_position
from n1.modal import modal_analysis
from n1.simulate import simulate


# ----------------------------------------------------------------------------- profiles

def septic(tau):
    """s, s', s'', s''' (derivatives w.r.t. tau) of the 7th-order rest-to-rest profile."""
    tau = np.clip(tau, 0.0, 1.0)
    s = 35 * tau**4 - 84 * tau**5 + 70 * tau**6 - 20 * tau**7
    ds = 140 * tau**3 - 420 * tau**4 + 420 * tau**5 - 140 * tau**6
    dds = 420 * tau**2 - 1680 * tau**3 + 2100 * tau**4 - 840 * tau**5
    ddds = 840 * tau - 5040 * tau**2 + 8400 * tau**3 - 4200 * tau**4
    return s, ds, dds, ddds


def quintic(tau):
    """s, s', s'', s''' of the 5th-order profile 10 tau^3 - 15 tau^4 + 6 tau^5
    (velocity and acceleration = 0 at ends, jerk not)."""
    tau = np.clip(tau, 0.0, 1.0)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    dds = 60 * tau - 180 * tau**2 + 120 * tau**3
    ddds = 60 - 360 * tau + 360 * tau**2
    return s, ds, dds, ddds


PROFILES = {"septic": septic, "quintic": quintic}


def joint_profile(qA, qB, T, kind: str = "septic"):
    """Returns a function t -> (q_d, q_d', q_d'') going from qA to qB in T [s], at rest after T."""
    qA, qB = np.asarray(qA, dtype=float), np.asarray(qB, dtype=float)
    dq = qB - qA
    shape = PROFILES[kind]

    def reference(t):
        if t >= T:
            return qB.copy(), np.zeros_like(qB), np.zeros_like(qB)
        s, ds, dds, _ = shape(max(t, 0.0) / T)
        return qA + s * dq, ds / T * dq, dds / T**2 * dq

    return reference


def motor_command(reference, p: ArmParams):
    """Motor trajectory theta_d(t) = q_d + K^-1 G(q_d) and its derivative, in the format
    motors(t) -> (theta, theta') expected by dynamics.rhs."""
    def motors(t):
        q, qd, _ = reference(t)
        theta = q + np.linalg.solve(p.K, gravity_vector(q, p))
        thetad = qd + np.linalg.solve(p.K, gravity_stiffness(q, p) @ qd)
        return theta, thetad
    return motors


# ----------------------------------------------------------------------------- point to point

@dataclass
class PointToPointResult:
    t: np.ndarray            # (N,) [s]
    q: np.ndarray            # (2, N) link angles [rad]
    qd: np.ndarray           # (2, N)
    q_ref: np.ndarray        # (2, N) link-side reference q_d(t)
    theta: np.ndarray        # (2, N) motor angles theta_d(t)
    deviation: np.ndarray    # (2, N) TCP(q) - TCP(q_d) [m]
    T: float                 # motion duration [s]
    residual: float          # max |deviation| for t >= T [m]
    settling_time: float     # time after T to stay inside the band [s] (NaN if never)
    band: float              # settling band [m]
    f1_end: float            # first natural frequency at the end pose [Hz]

    def to_frame(self):
        """Time histories as a DataFrame (for CSV export)."""
        return pd.DataFrame({"t [s]": self.t,
                             "q1 [rad]": self.q[0], "q2 [rad]": self.q[1],
                             "q1_ref [rad]": self.q_ref[0], "q2_ref [rad]": self.q_ref[1],
                             "theta1 [rad]": self.theta[0], "theta2 [rad]": self.theta[1],
                             "dev_x [m]": self.deviation[0], "dev_y [m]": self.deviation[1],
                             "dev_norm [m]": np.linalg.norm(self.deviation, axis=0)})


def settling_time(t, deviation_norm, T, band):
    """Time after T from which |deviation| stays inside the band (ISO 9283-like definition:
    band = e.g. the announced repeatability). NaN if it leaves the band at the last sample."""
    after = t >= T
    outside = np.nonzero(after & (deviation_norm > band))[0]
    if outside.size == 0:
        return 0.0
    last = outside[-1]
    if last == len(t) - 1:
        return np.nan
    return t[last + 1] - T


def point_to_point(p: ArmParams, qA, qB, T, t_after: float = 2.0, fs: float = 1000.0,
                   kind: str = "septic", band: float = 5e-5,
                   rtol: float = 1e-8, atol: float = 1e-11) -> PointToPointResult:
    """Rest-to-rest motion qA -> qB in T seconds, then t_after seconds at rest.
    Starts at the static equilibrium of qA (motors at theta_d(0)). Damping = joint dampers of p
    (see metrics.with_joint_damping). band = settling band on |deviation| [m] (default 0.05 mm)."""
    reference = joint_profile(qA, qB, T, kind)
    motors = motor_command(reference, p)
    x0 = np.concatenate([np.asarray(qA, dtype=float), np.zeros(2)])
    t, q, qd = simulate(x0, p, motors, T + t_after, fs=fs, rtol=rtol, atol=atol)
    q_ref = np.array([reference(ti)[0] for ti in t]).T
    theta = np.array([motors(ti)[0] for ti in t]).T
    deviation = np.array([tcp_position(q[:, i], p) - tcp_position(q_ref[:, i], p)
                          for i in range(len(t))]).T
    norm = np.linalg.norm(deviation, axis=0)
    after = t >= T
    return PointToPointResult(
        t=t, q=q, qd=qd, q_ref=q_ref, theta=theta, deviation=deviation, T=T,
        residual=float(norm[after].max()) if after.any() else np.nan,
        settling_time=settling_time(t, norm, T, band), band=band,
        f1_end=float(modal_analysis(qB, p)[0][0]))


def residual_vs_duration(p: ArmParams, qA, qB, durations, t_after: float = 1.5,
                         fs: float = 1000.0, kind: str = "septic", band: float = 5e-5):
    """Residual vibration and settling time for several motion durations
    (expected: lobes in T * f1, Biagiotti et al. 2020). One row per duration."""
    rows = []
    for T in durations:
        r = point_to_point(p, qA, qB, T, t_after=t_after, fs=fs, kind=kind, band=band)
        rows.append({"T [s]": T, "f1_end [Hz]": r.f1_end, "T*f1 [-]": T * r.f1_end,
                     "residual [m]": r.residual, "settling_time [s]": r.settling_time})
    return pd.DataFrame(rows)
