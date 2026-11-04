""" Unit tests for n1/model.py (equations of motion, energies, kinematics)
Each test compares a function of model.py with a quantity computed independently
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp, trapezoid

from n1.params import ArmParams
from n1.model import (mass_matrix, coriolis_vector, gravity_vector, gravity_stiffness,
                         gravitational_potential_energy, potential_energy, kinetic_energy,
                         total_energy, joint_positions, tcp_position, tcp_jacobian,
                         constant_motors, rhs)


def make_arm(**changes):
    """ Reference arm used by all tests"""
    base = dict(l1=0.5, l2=0.4,
                m1=4.0, lc1=0.2, Ic1=0.05,
                m2=3.0, lc2=0.18, Ic2=0.03,
                k1=1e4, k2=1e4,
                m_B=2.0, I_B=0.004,
                m_C=1.5, I_C=0.01,
                m_P=5.0, I_P=0.02)
    base.update(changes)
    return ArmParams(**base)


# helpers (independent of model.py)

def random_states(n=5, seed=0):
    """ n reproducible random (q, qd) pairs """
    rng = np.random.default_rng(seed)
    return [(rng.uniform(-3, 3, 2), rng.uniform(-5, 5, 2)) for _ in range(n)]


def num_grad(f, q, h=1e-6):
    """ Central finite-difference gradient of a scalar function f(q), shape (2,) """
    grad = np.zeros(2)
    for k in range(2):
        e = np.zeros(2)
        e[k] = h
        grad[k] = (f(q + e) - f(q - e)) / (2 * h)
    return grad


def num_jac(f, q, h=1e-6):
    """ Central finite-difference Jacobian of a vector function f(q): J[i, j] = d f_i / d q_j """
    cols = []
    for k in range(2):
        e = np.zeros(2)
        e[k] = h
        cols.append((f(q + e) - f(q - e)) / (2 * h))
    return np.column_stack(cols)


def tangent(angle):
    """ Unit vector perpendicular to the direction at `angle` """
    return np.array([-np.sin(angle), np.cos(angle)])


def direct_kinetic(p, q, qd):
    """ Kinetic energy body by body, from the raw parameters (no a1, a2, a3) """
    q12 = q[0] + q[1]
    q1d, q12d = qd[0], qd[0] + qd[1]
    v_B = p.l1 * q1d * tangent(q[0])                 # velocity of the elbow B

    def v_on_link2(r):                               # point at distance r from B along link 2
        return v_B + r * q12d * tangent(q12)

    T = 0.5 * (p.Ic1 + p.I_B) * q1d ** 2             # spin of link 1 and of the elbow actuator
    T += 0.5 * p.m1 * (p.lc1 * q1d) ** 2             # link 1, center of mass at lc1 from A
    T += 0.5 * p.m_B * (p.l1 * q1d) ** 2             # elbow actuator at B
    T += 0.5 * (p.Ic2 + p.I_C + p.I_P) * q12d ** 2   # spin of link 2, wrist, payload
    T += 0.5 * p.m2 * np.sum(v_on_link2(p.lc2) ** 2)
    T += 0.5 * (p.m_C + p.m_P) * np.sum(v_on_link2(p.l2) ** 2)
    return T


def direct_gravity_potential(p, q):
    """ Gravity potential sum(m g y) body by body (gravity along -y) """
    y_B = p.l1 * np.sin(q[0])

    def y_on_link2(r):
        return y_B + r * np.sin(q[0] + q[1])

    return p.g * (p.m1 * p.lc1 * np.sin(q[0]) + p.m_B * y_B
                  + p.m2 * y_on_link2(p.lc2) + (p.m_C + p.m_P) * y_on_link2(p.l2))


def equilibrium_theta(q, p):
    """ Motor angles for which q is a static equilibrium: theta = q + K^-1 g(q) """
    return q + np.linalg.solve(p.K, gravity_vector(q, p))


#  mass matrix and kinetic

def test_TD1_kinetic_vs_bodies():
    """ 1/2 qd^T M qd vs kinetic energy computed body by body (also checks the composites) """
    p = make_arm()
    # M has 3 independent entries: 5 random states fix them
    for q, qd in random_states():
        assert kinetic_energy(q, qd, p) == pytest.approx(direct_kinetic(p, q, qd))


def test_TD2_mass_matrix_structure():
    """ M symmetric, positive definite, independent of q1; M[1,1] = inertia of link 2 about B """
    p = make_arm()
    M = mass_matrix(np.array([0.3, 1.2]), p)
    assert np.allclose(M, M.T)
    assert np.all(np.linalg.eigvalsh(M) > 0)
    assert np.allclose(M, mass_matrix(np.array([2.5, 1.2]), p))    # rotating the whole arm changes nothing
    direct = ((p.Ic2 + p.m2 * p.lc2 ** 2)
              + (p.I_C + p.m_C * p.l2 ** 2)
              + (p.I_P + p.m_P * p.l2 ** 2))
    assert M[1, 1] == pytest.approx(direct)


def test_TD6_kinetic_energy_properties():
    """ T = 0 at rest, T > 0 otherwise, T(2 qd) = 4 T(qd) """
    p = make_arm()
    q = np.array([0.4, 0.9])
    qd = np.array([1.0, -2.0])
    assert kinetic_energy(q, np.zeros(2), p) == 0.0
    assert kinetic_energy(q, qd, p) > 0.0
    assert kinetic_energy(q, 2 * qd, p) == pytest.approx(4 * kinetic_energy(q, qd, p))


# Coriolis / centrifugal

def test_TD3_coriolis_vs_finite_differences():
    """ c = Mdot qd - 1/2 d(qd^T M qd)/dq, with dM/dq by central differences on mass_matrix """
    p = make_arm()
    h = 1e-6
    for q, qd in random_states():
        dM = []
        for k in range(2):
            e = np.zeros(2)
            e[k] = h
            dM.append((mass_matrix(q + e, p) - mass_matrix(q - e, p)) / (2 * h))
        Mdot = dM[0] * qd[0] + dM[1] * qd[1]
        grad_T = np.array([0.5 * qd @ dM[k] @ qd for k in range(2)])
        assert np.allclose(coriolis_vector(q, qd, p), Mdot @ qd - grad_T, atol=1e-6)


def test_TD3b_coriolis_limit_cases():
    """ c = 0 at rest, c = 0 when q2 = 0 or pi, c is quadratic in the velocity """
    p = make_arm()
    qd = np.array([1.3, -0.7])
    assert np.allclose(coriolis_vector(np.array([0.4, 0.9]), np.zeros(2), p), 0.0)
    assert np.allclose(coriolis_vector(np.array([0.4, 0.0]), qd, p), 0.0)
    assert np.allclose(coriolis_vector(np.array([0.4, np.pi]), qd, p), 0.0)
    q = np.array([0.4, 0.9])
    assert np.allclose(coriolis_vector(q, 2 * qd, p), 4 * coriolis_vector(q, qd, p))


# gravity

def test_TD4_gravity():
    """ V_g vs sum(m g y) body by body; g(q) vs finite-difference gradient of that direct V_g """
    p = make_arm()
    for q, _ in random_states():
        assert gravitational_potential_energy(q, p) == pytest.approx(direct_gravity_potential(p, q))
        grad = num_grad(lambda x: direct_gravity_potential(p, x), q)
        assert np.allclose(gravity_vector(q, p), grad, atol=1e-6)


def test_TD5_gravity_stiffness():
    """ dg/dq vs finite differences of gravity_vector; symmetric; sign depends on the pose """
    p = make_arm()
    for q, _ in random_states():
        Kg = gravity_stiffness(q, p)
        assert np.allclose(Kg, num_jac(lambda x: gravity_vector(x, p), q), atol=1e-5)
        assert np.allclose(Kg, Kg.T)                                  # Hessian of V_g
    up = gravity_stiffness(np.array([np.pi / 2, 0.0]), p)            # arm pointing up: softens
    down = gravity_stiffness(np.array([-np.pi / 2, 0.0]), p)         # arm pointing down: stiffens
    flat = gravity_stiffness(np.array([0.0, 0.0]), p)                # horizontal: no effect
    assert np.all(np.linalg.eigvalsh(up) < 0)
    assert np.all(np.linalg.eigvalsh(down) > 0)
    assert np.allclose(flat, 0.0)


def test_TD8_no_gravity():
    """ g = 0 : gravity vector and stiffness vanish, potential reduces to the springs """
    p = make_arm(g=0.0)
    q = np.array([0.7, 1.1])
    theta = q + np.array([1e-3, -2e-3])
    assert np.allclose(gravity_vector(q, p), 0.0)
    assert np.allclose(gravity_stiffness(q, p), 0.0)
    spring = 0.5 * (p.k1 * 1e-3 ** 2 + p.k2 * 2e-3 ** 2)
    assert potential_energy(q, theta, p) == pytest.approx(spring)


# static equilibrium

def test_TD7_static_equilibrium():
    """ At theta = q + K^-1 g(q), dV/dq = 0; with theta = q (no compensation), dV/dq = g(q) """
    p = make_arm()
    for q, _ in random_states():
        theta = equilibrium_theta(q, p)
        grad = num_grad(lambda x: potential_energy(x, theta, p), q)
        assert np.allclose(grad, 0.0, atol=1e-6)
        grad0 = num_grad(lambda x: potential_energy(x, q, p), q)
        assert np.allclose(grad0, gravity_vector(q, p), atol=1e-6)


# right-hand side

def test_TD9_rhs_zero_at_equilibrium():
    """ At rest at the static equilibrium, x' = 0 (damping or not) """
    p = make_arm(d1=5.0, d2=3.0)
    for q, _ in random_states():
        motors = constant_motors(equilibrium_theta(q, p))
        x = np.concatenate([q, np.zeros(2)])
        assert np.allclose(rhs(0.0, x, p, motors), 0.0, atol=1e-9)


def test_TD10_rhs_structure():
    """ x' has shape (4,), its first half is qd, the input is not modified, the call is repeatable """
    p = make_arm()
    q, qd = random_states(1)[0]
    x = np.concatenate([q, qd])
    x_before = x.copy()
    motors = constant_motors(equilibrium_theta(q, p))
    xdot = rhs(0.0, x, p, motors)
    assert xdot.shape == (4,)
    assert np.allclose(xdot[:2], qd)
    assert np.array_equal(x, x_before)
    assert np.array_equal(xdot, rhs(0.0, x, p, motors))


def test_TD11_acceleration_balance():
    """ M qdd + c + g + K(q - theta) + D(qd - thetad) = 0 with the qdd returned by rhs """
    p = make_arm(d1=5.0, d2=3.0)
    K = np.diag([p.k1, p.k2])
    D = np.diag([p.d1, p.d2])
    q, qd = random_states(1)[0]
    theta = q + np.array([0.01, -0.02])
    thetad = np.array([0.3, -0.1])
    motors = lambda t: (theta, thetad)
    qdd = rhs(0.0, np.concatenate([q, qd]), p, motors)[2:]
    balance = (mass_matrix(q, p) @ qdd + coriolis_vector(q, qd, p) + gravity_vector(q, p)
               + K @ (q - theta) + D @ (qd - thetad))
    assert np.allclose(balance, 0.0, atol=1e-8)
    # damping acts on the RELATIVE velocity: when qd = thetad it has no effect
    x = np.concatenate([q, thetad])
    p_nodamp = make_arm()
    assert np.allclose(rhs(0.0, x, p, motors), rhs(0.0, x, p_nodamp, motors))


# energy (needs the integrator)

def integrate(p, theta, x0, t_end, n_points):
    """ Integrate with DOP853 and return the solution on a uniform grid """
    motors = constant_motors(theta)
    t = np.linspace(0.0, t_end, n_points)
    return solve_ivp(rhs, (0.0, t_end), x0, args=(p, motors), method="DOP853",
                     rtol=1e-10, atol=1e-12, t_eval=t)


def test_TD12_energy_conservation():
    """ D = 0, theta constant : H = T + V must stay constant (relative to the oscillation energy) """
    p = make_arm()                                    # d1 = d2 = 0
    q_eq = np.array([0.7, 1.1])
    theta = equilibrium_theta(q_eq, p)
    x0 = np.concatenate([q_eq + np.array([1e-3, -2e-3]), [0.1, -0.05]])
    sol = integrate(p, theta, x0, 2.0, 2001)
    H = np.array([total_energy(x[:2], x[2:], theta, p) for x in sol.y.T])
    T = np.array([kinetic_energy(x[:2], x[2:], p) for x in sol.y.T])
    assert np.max(np.abs(H - H[0])) / np.max(T) < 1e-8


def test_TD13_dissipation():
    """ D > 0 : H never increases and H(0) - H(end) = integral of qd^T D qd """
    p = make_arm(d1=20.0, d2=10.0)
    q_eq = np.array([0.7, 1.1])
    theta = equilibrium_theta(q_eq, p)
    x0 = np.concatenate([q_eq + np.array([1e-3, -2e-3]), [0.1, -0.05]])
    sol = integrate(p, theta, x0, 1.0, 20001)
    H = np.array([total_energy(x[:2], x[2:], theta, p) for x in sol.y.T])
    T = np.array([kinetic_energy(x[:2], x[2:], p) for x in sol.y.T])
    assert np.all(np.diff(H) <= 1e-9 * np.max(T))
    power = np.array([x[2:] @ p.D @ x[2:] for x in sol.y.T])
    assert H[0] - H[-1] == pytest.approx(trapezoid(power, sol.t), rel=1e-3)


# motors

def test_TD15_constant_motors():
    """ theta constant, theta' = 0, independent of t, and the input array is copied """
    theta0 = np.array([0.4, -0.2])
    motors = constant_motors(theta0)
    theta, thetad = motors(0.0)
    assert np.allclose(theta, theta0)
    assert np.allclose(thetad, 0.0)
    assert np.allclose(motors(123.4)[0], theta0)
    theta0[0] = 99.0                                  # modifying the input must not move the motors
    assert motors(0.0)[0][0] == pytest.approx(0.4)


# kinematics

def test_TD16_positions():
    """ Special poses and segment lengths """
    p = make_arm()
    pts = joint_positions(np.array([0.0, 0.0]), p)
    assert pts.shape == (3, 2)
    assert np.allclose(pts[0], [0.0, 0.0])                                        # A at the origin
    assert np.allclose(pts[2], [p.l1 + p.l2, 0.0])                                # stretched, horizontal
    assert np.allclose(tcp_position(np.array([np.pi / 2, 0.0]), p), [0.0, p.l1 + p.l2])   # stretched, up
    assert np.allclose(tcp_position(np.array([0.0, np.pi / 2]), p), [p.l1, p.l2])         # elbow at 90 deg
    assert np.allclose(tcp_position(np.array([0.0, np.pi]), p), [p.l1 - p.l2, 0.0])       # folded back
    for q, _ in random_states():
        A, B, C = joint_positions(q, p)
        assert np.linalg.norm(B - A) == pytest.approx(p.l1)
        assert np.linalg.norm(C - B) == pytest.approx(p.l2)


def test_TD17_jacobian():
    """ J vs finite differences of tcp_position; det J = l1 l2 sin(q2); singular when stretched """
    p = make_arm()
    for q, _ in random_states():
        J = tcp_jacobian(q, p)
        assert np.allclose(J, num_jac(lambda x: tcp_position(x, p), q), atol=1e-8)
        assert np.linalg.det(J) == pytest.approx(p.l1 * p.l2 * np.sin(q[1]))
    assert abs(np.linalg.det(tcp_jacobian(np.array([0.3, 0.0]), p))) < 1e-12