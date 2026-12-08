"""Physical parameters of the N1 arm: first module of the chain
params -> model -> modal -> sweeps -> plots (simulate beside it, see __init__.py).

`ArmParams` describes one arm (geometry, masses, joint stiffness and damping, gravity) as a
frozen and validated dataclass; every other module takes it as argument `p`. It also lumps the
bodies into the composite coefficients used by model.py (inertia a1, a2, a3; gravity A, B).
Reference sets: set A (nominal, UR16e-based design of Hubert et al. 2025a) and set B
(Wu 2021, cross-check), by name with preset().
Assumptions: rigid links, point masses at B, C and the payload, linear torsional springs.
Conventions: see model.py.
"""

from dataclasses import dataclass, field, replace, asdict, fields
import numpy as np

@dataclass(frozen=True)
class ArmParams:
    """Parameters of one N1 arm (SI units, angles in rad).

    Points: A = shoulder (base), B = elbow, C = TCP (end of link 2). Link 1 goes from A to B,
    link 2 from B to C. Joint 1 (shoulder) is at A, joint 2 (elbow) at B.
    Fields are listed with their unit below; `name` is a label, ignored by ==.
    Invalid values (non-positive masses, lengths or stiffnesses, negative inertias, dampers
    or g) raise ValueError, with every error listed at once.
    Use `with_(**changes)` to get a modified copy (the dataclass is frozen).
    """
    l1 : float # length A - B [m]
    l2 : float # length B - C [m]

    # Link 1:
    m1 : float # mass of link 1 [kg]
    lc1 : float # distance A - centre of mass of link 1 [m]
    Ic1 : float # inertia of link 1 about its centre of mass [kg m^2]
    # Link 2:
    m2 : float # mass of link 2 [kg]
    lc2 : float # distance B - centre of mass of link 2 [m]
    Ic2 : float # inertia of link 2 about its centre of mass [kg m^2]

    # Joints
    k1 : float # torsional stiffness of joint A (shoulder) [N m/rad]
    k2 : float # torsional stiffness of joint B (elbow) [N m/rad]
    d1 : float = 0.0 # viscous damping of joint A [N m s/rad]
    d2 : float = 0.0 # viscous damping of joint B [N m s/rad]

    # Lumped masses [kg] and their own inertias [kg m^2]
    m_B : float = 0.0 # elbow actuator (motor + gearbox), carried by link 1 at B
    I_B : float = 0.0 # inertia of the elbow actuator about its own centre at B
    m_C : float = 0.0 # wrist actuators / tool, carried by link 2 at C
    I_C : float = 0.0 # inertia of the wrist about C
    m_P : float = 0.0 # point payload at C
    I_P : float = 0.0 # inertia of the payload about C

    # Environment
    g : float = 9.81 # gravity [m/s^2], acting along -y; g = 0 removes gravity

    name: str = field(default="unnamed", compare=False)

    def __post_init__(self):
        """Validate the fields; raise ValueError listing every invalid one."""
        errors = []
        if self.m1 <= 0:
            errors.append(f"m1 must be strictly positive (got {self.m1})")
        if self.m2 <= 0:
            errors.append(f"m2 must be strictly positive (got {self.m2})")
        if self.m_B < 0:
            errors.append(f"m_B must be positive (got {self.m_B})")
        if self.m_C < 0:
            errors.append(f"m_C must be positive (got {self.m_C})")
        if self.m_P < 0:
            errors.append(f"m_P must be positive (got {self.m_P})")
        if self.l1 <= 0:
            errors.append(f"l1 must be strictly positive (got {self.l1})")
        if self.l2 <= 0:
            errors.append(f"l2 must be strictly positive (got {self.l2})")
        if self.lc1 < 0:
            errors.append(f"lc1 must be positive (got {self.lc1})")
        if self.lc2 < 0:
            errors.append(f"lc2 must be positive (got {self.lc2})")
        if self.k1 <= 0:
            errors.append(f"k1 must be strictly positive (got {self.k1})")
        if self.k2 <= 0:
            errors.append(f"k2 must be strictly positive (got {self.k2})")
        if self.I_B < 0:
            errors.append(f"I_B must be positive (got {self.I_B})")
        if self.I_C < 0:
            errors.append(f"I_C must be positive (got {self.I_C})")
        if self.I_P < 0:
            errors.append(f"I_P must be positive (got {self.I_P})")
        if self.d1 < 0:
            errors.append(f"d1 must be positive (got {self.d1})")
        if self.d2 < 0:
            errors.append(f"d2 must be positive (got {self.d2})")
        if self.g < 0:
            errors.append(f"g must be positive (got {self.g})")
        if errors:
            raise ValueError(f"ArmParams '{self.name}': " + "; ".join(errors))

    @property
    def composite_link1(self):
        """Link 1 + elbow actuator seen as one body rotating about A.

        Returns
        -------
        I_A1 : float
            Inertia about A [kg m^2] (Huygens: Ic1 + m1 lc1^2 + I_B + m_B l1^2).
        S1 : float
            First moment of mass about A, m1 lc1 + m_B l1 [kg m].
        """
        I_A1 = self.Ic1 + self.m1 * (self.lc1) ** 2 + self.I_B + self.m_B * (self.l1) ** 2
        S1 = self.m1 * self.lc1 + self.m_B * self.l1
        return I_A1, S1

    @property
    def composite_link2(self):
        """Link 2 + wrist + payload seen as one body.

        Returns
        -------
        M2 : float
            Total mass [kg].
        lc2_eff : float
            Distance B - composite centre of mass [m].
        Ic2_eff : float
            Inertia about the composite centre of mass [kg m^2] (Huygens).
        """

        M2 = self.m2 + self.m_C + self.m_P
        lc2_eff = (self.m2 * self.lc2 + (self.m_C + self.m_P) * self.l2) / M2
        Ic2_eff = self.Ic2 + self.m2 * (self.lc2 - lc2_eff) ** 2 + (self.m_C + self.m_P) * (self.l2 - lc2_eff) ** 2 + self.I_C + self.I_P
        return M2, lc2_eff, Ic2_eff

    @property
    def inertia_coeffs(self):
        """Inertia coefficients (a1, a2, a3) [kg m^2] of the mass matrix M(q) (model.mass_matrix).

        M11 = a1 + 2 a2 cos q2,  M12 = a3 + a2 cos q2,  M22 = a3.
        """
        I_A1, _ = self.composite_link1
        M2, lc2_eff, Ic2_eff = self.composite_link2
        a1= I_A1 + Ic2_eff + M2 * (self.l1**2 + lc2_eff**2)
        a2 = M2 * self.l1 * lc2_eff
        a3 = Ic2_eff + M2 * lc2_eff**2
        return a1, a2, a3

    @property
    def gravity_coeffs(self):
        """Gravity coefficients (A, B) [kg m] of the gravity vector G(q) (model.gravity_vector).

        G(q) = g (A cos q1 + B cos(q1 + q2), B cos(q1 + q2)).
        """
        _, S1 = self.composite_link1
        M2, lc2_eff, _ = self.composite_link2
        A = S1 + M2 * self.l1
        B = M2 * lc2_eff
        return A, B

    @property
    def total_moving_mass(self):
        """Mass carried by the shoulder: links, actuators, wrist and payload [kg]."""
        return self.m1 + self.m_B + self.composite_link2[0]

    @property
    def K(self):
        """Joint stiffness matrix diag(k1, k2), shape (2, 2) [N m/rad]."""
        return np.diag([self.k1, self.k2])

    @property
    def D(self):
        """Joint damping matrix diag(d1, d2), shape (2, 2) [N m s/rad]."""
        return np.diag([self.d1, self.d2])



    def with_(self, **changes):
        """Copy of the arm with some fields changed (validated again): p.with_(m_P=0.0)."""
        return replace(self, **changes)

    def to_dict(self):
        """All fields as a dict {name: value}, `name` included (one row of sweeps.evaluate)."""
        return asdict(self)

    @classmethod
    def field_names(cls):
        """Names of all fields, in declaration order."""
        return [f.name for f in fields(cls)]

    def summary(self):
        """Printable text: every field, the coefficients a1-a3, A, B and the ratios g A / k1,
        g B / k2 (order of magnitude of the static joint deflection [rad])."""
        a1, a2, a3 = self.inertia_coeffs
        A, B = self.gravity_coeffs
        lines = [f"ArmParams '{self.name}'"]
        lines += [f"  {k:>4s} = {v:.6g}" for k, v in self.to_dict().items() if k != "name"]
        lines += [f"  a1, a2, a3 = {a1:.4g}, {a2:.4g}, {a3:.4g} kg m^2",
                  f"  gravity A, B = {A:.4g}, {B:.4g} kg m",
                  f"  g*A/k1 = {self.g * A / self.k1:.2e}, g*B/k2 = {self.g * B / self.k2:.2e}"]
        return "\n".join(lines)

### Reference parameter sets

def set_A(m_P: float = 16.0, g: float = 9.81, **changes) -> ArmParams:
    """Set A (nominal arm): UR16e-based 'minimum deflection' design of Hubert et al. 2025a
    (IEEE Access 13, 129787-129802; Tab. 1, 2, 5). Nominal payload 16 kg.

    Parameters
    ----------
    m_P : float
        Payload at the TCP [kg].
    g : float
        Gravity [m/s^2]; 0 for a horizontal arm or a gravity-free check.
    **changes
        Any other ArmParams field, overriding the preset value.

    Returns
    -------
    ArmParams
    """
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
    """Set B (cross-check): 5-axis lightweight arm of Wu 2021 (Intell. Robot. 1(2) 99-115;
    Tab. 1-3, p. 107). Nominal payload 5 kg. Parameters and return as set_A."""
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


PRESETS = {"A": set_A, "B": set_B}            # name -> function returning the ArmParams


def preset(name: str, **changes) -> ArmParams:
    """Reference arm by name, with optional changes: preset('A'), preset('B', m_P=0.0, g=0.0).

    Parameters
    ----------
    name : str
        Key of PRESETS ('A' or 'B').
    **changes
        Passed to the preset function (m_P, g or any ArmParams field).

    Returns
    -------
    ArmParams

    Raises
    ------
    ValueError
        Unknown name.
    """
    try:
        return PRESETS[name](**changes)
    except KeyError:
        raise ValueError(f"unknown preset {name!r}, choose among {list(PRESETS)}") from None




