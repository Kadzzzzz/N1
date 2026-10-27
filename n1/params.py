""" Physical parameters of the N1 model
"""

from dataclasses import dataclass, field, replace, asdict, fields
import numpy as np

@dataclass(frozen=True)
class ArmParams:
    l1 : float # length A - B
    l2 : float # length B - C

    # Link 1:
    m1 : float # masse link 1
    lc1 : float # distance A - center of mass link 1
    Ic1 : float # Inertia about center of mass
    # Link 2:
    m2 : float
    lc2 : float # distance B center of mass link 2
    Ic2 : float

    # Joints
    k1 : float # torsional stiffness joint A
    k2 : float # torsional stiffness joint B
    d1 : float = 0.0 # viscous damping joint A
    d2 : float = 0.0 # viscous damping joint B

    # lumped mass
    m_B : float = 0.0 # mass elbow actuator (motor + gearbox) carried by link 1 at B
    I_B : float = 0.0 # inertia of elbow actuator
    m_C : float = 0.0 # mass of wrist tool carried by link 2 at C
    I_C : float = 0.0 # inertia wrist
    m_P : float = 0.0 # mass payload
    I_P : float = 0.0 # inertia payload

    # Environment
    g : float = 9.81

    name: str = field(default="unnamed", compare=False)

    def __post_init__(self):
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
        """ Return (I_A1, S1): inertia of link 1 + actuator B about A and its first
        moment of mass about A
        """
        I_A1 = self.Ic1 + self.m1 * (self.lc1) ** 2 + self.I_B + self.m_B * (self.l1) ** 2
        S1 = self.m1 * self.lc1 + self.m_B * self.l1
        return I_A1, S1

    @property
    def composite_link2(self):
        """Return (M2, lc2_eff, Ic2_eff) : totale mass,
        distance B to composite center of mass,
        inertia about center of composite
         of link 2 + wrist + payload."""

        M2 = self.m2 + self.m_C + self.m_P
        lc2_eff = (self.m2 * self.lc2 + (self.m_C + self.m_P) * self.l2) / M2
        Ic2_eff = self.Ic2 + self.m2 * (self.lc2 - lc2_eff) ** 2 + (self.m_C + self.m_P) * (self.l2 - lc2_eff) ** 2 + self.I_C + self.I_P
        return M2, lc2_eff, Ic2_eff

    @property
    def inertia_coeffs(self):
        """ Return inertia coeffs a1 a2 a3 for matrice M(q)"""
        I_A1, _ = self.composite_link1
        M2, lc2_eff, Ic2_eff = self.composite_link2
        a1= I_A1 + Ic2_eff + M2 * (self.l1**2 + lc2_eff**2)
        a2 = M2 * self.lc1 * lc2_eff
        a3 = Ic2_eff + M2 * lc2_eff**2
        return a1, a2, a3

    @property
    def gravity_coeffs(self):
        """ Return gravity coeffs A B for g(q) matrice """
        _, S1 = self.composite_link1
        M2, lc2_eff, _ = self.composite_link2
        A = S1 + M2 * self.l1
        B = M2 * lc2_eff
        return A, B

    @property
    def total_moving_mass(self):
        return self.m1 + self.m_B + self.composite_link2[0]

    @property
    def K(self):
        return np.diag([self.k1, self.k2])

    @property
    def D(self):
        return np.diag([self.d1, self.d2])



    def with_(self, **changes):
        return replace(self, **changes)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def field_names(cls):
        return [f.name for f in fields(cls)]

    def summary(self):
        a1, a2, a3 = self.inertia_coeffs
        A, B = self.gravity_coeffs
        lines = [f"ArmParams '{self.name}'"]
        lines += [f"  {k:>4s} = {v:.6g}" for k, v in self.to_dict().items() if k != "name"]
        lines += [f"  a1, a2, a3 = {a1:.4g}, {a2:.4g}, {a3:.4g} kg m^2",
                  f"  gravity A, B = {A:.4g}, {B:.4g} kg m",
                  f"  g*A/k1 = {self.g * A / self.k1:.2e}, g*B/k2 = {self.g * B / self.k2:.2e}"]
        return "\n".join(lines)







