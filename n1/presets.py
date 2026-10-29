"""Reference parameter sets of the N1 model (single source of truth for tests, scripts, interface).

Mapping of a 6-axis cobot onto the planar N1 arm (Pietrus & Gierlak 2023, links 2 and 3):
    link 1 = upper arm (axis 2 -> axis 3) INCLUDING the elbow actuator  -> m_B = 0 here
    link 2 = forearm + wrist actuators, l2 = elbow -> TCP distance        -> m_C = 0 here
    payload = point mass at the TCP (m_P), own inertia neglected (I_P = 0)
Inertias given in the sources about the shoulder A are converted to the centre of mass:
    Ic1 = I_A1 - m1 * lc1**2   (Huygens)

Values: 01_etat_these.md, par. 5.1 (proposed 26.10.2026, to be validated with Dara).
Joint damping is zero here: add it with metrics.with_joint_damping(p, zeta, q_ref).
"""
from n1.params import ArmParams


def set_A(m_P: float = 16.0, g: float = 9.81, **changes) -> ArmParams:
    """Set A: UR16e-based 'minimum deflection' design of Hubert et al. 2025a
    (IEEE Access 13, 129787-129802; Tab. 1, 2, 5). Nominal payload 16 kg."""
    m1, lc1, I_A1 = 4.83, 0.377, 0.794          # [SOURCE] Hubert 2025a Tab. 2 (my composite calc.)
    base = dict(
        l1=0.4784,                               # [SOURCE] Hubert Tab. 1, a2
        l2=0.480,                                # [SOURCE] Hubert eq. 24, a3 + d5
        m1=m1, lc1=lc1, Ic1=I_A1 - m1 * lc1 ** 2,
        m2=3.65, lc2=0.352, Ic2=0.037,           # [SOURCE] Hubert Tab. 2 (my composite calc.)
        k1=1.0e4, k2=1.0e4,                      # [SOURCE] Hubert Tab. 5, read as 10 kN m/rad
        m_P=m_P, g=g, name="Set A (UR16e, Hubert 2025a)")
    base.update(changes)
    return ArmParams(**base)


def set_B(m_P: float = 5.0, g: float = 9.81, **changes) -> ArmParams:
    """Set B: 5-axis lightweight arm of Wu 2021 (Intell. Robot. 1(2) 99-115; Tab. 1-3, p. 107).
    Nominal payload 5 kg."""
    m1, lc1, I_A1 = 6.62, 0.383, 1.231          # [SOURCE] Wu Tab. 2-3 (my composite calc.)
    base = dict(
        l1=0.600,                                # [SOURCE] Wu Tab. 1, a2
        l2=0.750,                                # [SOURCE] Wu Tab. 1, d4 + d5
        m1=m1, lc1=lc1, Ic1=I_A1 - m1 * lc1 ** 2,
        m2=7.33, lc2=0.554, Ic2=0.227,           # [SOURCE] Wu Tab. 2-3 (my composite calc.)
        k1=2.0e4, k2=2.0e4,                      # [SOURCE] Wu p. 107, K_act
        m_P=m_P, g=g, name="Set B (Wu 2021)")
    base.update(changes)
    return ArmParams(**base)


PRESETS = {"A": set_A, "B": set_B}


def get(name: str, **changes) -> ArmParams:
    """get('A'), get('B', m_P=0.0, g=0.0), ..."""
    try:
        return PRESETS[name](**changes)
    except KeyError:
        raise ValueError(f"unknown preset {name!r}, choose among {list(PRESETS)}") from None
