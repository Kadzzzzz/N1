# N1: planar two-link arm with rigid links and elastic joints

N1 models a planar arm in the vertical plane: two **rigid links** and two **elastic joints** (shoulder
and elbow, linear torsional springs with viscous dampers), with **imposed motor angles** (open loop,
no motor dynamics). It is used to study how joint stiffness, link and payload mass, and configuration
drive the vibration behaviour of a lightweight cobot, and it is the reference model and data format
for N2 (flexible links). First model of the master thesis *Dynamic Analysis of a Lightweight Robotic
Arm* (IRM, TU Darmstadt, SureROB).

This README is the map of the code. The model (assumptions, equations) and worked examples are in the
notebook [`N1_tutorial.ipynb`](N1_tutorial.ipynb).

## Organisation

```mermaid
flowchart LR
    subgraph N["n1/ package"]
        direction LR
        P["params.py<br/>one arm"]
        M["model.py<br/>equations"]
        subgraph B["path B: statics + linearised modal analysis"]
            direction LR
            MO["modal.py<br/>linear model"] -->|"f, Φ"| S["sweeps.py<br/>tables"]
            S -->|"DataFrame / CSV"| PL["plots.py<br/>figures"]
        end
        subgraph A["path A: non-linear time integration (verification, motions)"]
            SI["simulate.py<br/>non-linear model"]
        end
        P -->|ArmParams| M
        M -->|"M(q), ∂G/∂q, J(q)"| MO
        M -->|"M(q), static deflection"| S
        MO -->|"one-joint law, Dunkerley bound"| PL
        M -->|"rhs(t, x), energies"| SI
        MO -->|modal_analysis| SI
    end
    T["tests/<br/>pytest"] -.->|verify| N
    NB["N1_tutorial*.ipynb<br/>main.py, verification.py"] -.->|use| N
    PL -.->|"save(): PNG, PDF, CSV"| R["results/, figures/<br/>outputs"]
    classDef mod fill:#f6f6f6,stroke:#777,color:#222
    classDef ext fill:#ffffff,stroke:#aaa,stroke-dasharray:3 3,color:#555
    class P,M,MO,S,PL,SI mod
    class T,NB,R ext
    style N fill:#ffffff,stroke:#999
    style A fill:#fafafa,stroke:#bbb
    style B fill:#fafafa,stroke:#bbb
```

Every function takes the arm as argument `p` (an `ArmParams`); `plots` reads tables only.

## Modules

### `params.py`: one arm
Physical parameters of one arm (frozen, validated dataclass) and the reference sets → `ArmParams`.

| Name | Signature (short) | Description |
|---|---|---|
| `ArmParams` | `ArmParams(l1, l2, m1, lc1, Ic1, m2, lc2, Ic2, k1, k2, ...)` | One arm, SI units; invalid values raise `ValueError` listing every error |
| ↳ fields | geometry, links | `l1`, `l2` [m]; `m1`, `lc1`, `Ic1`, `m2`, `lc2`, `Ic2` (mass [kg], A→CoM or B→CoM distance [m], inertia about the CoM [kg m²]) |
| ↳ fields | joints, lumped masses, environment | `k1`, `k2` [N m/rad], `d1`, `d2` [N m s/rad]; elbow actuator `m_B`, `I_B`; wrist `m_C`, `I_C`; payload `m_P`, `I_P` [kg, kg m²]; `g` [m/s²] (0 removes gravity); `name` |
| ↳ properties | `composite_link1`, `composite_link2` | Link 1 + elbow actuator about A (`I_A1`, `S1`); link 2 + wrist + payload (`M2`, `lc2_eff`, `Ic2_eff`) |
| ↳ properties | `inertia_coeffs`, `gravity_coeffs` | (a1, a2, a3) [kg m²] of M(q); (A, B) [kg m] of G(q) |
| ↳ properties | `total_moving_mass`, `K`, `D` | Mass carried by the shoulder [kg]; diag(k1, k2); diag(d1, d2) |
| ↳ methods | `with_(**changes)`, `to_dict()`, `field_names()`, `summary()` | Modified validated copy; dict of fields; field names (classmethod); printable summary |
| `set_A` | `set_A(m_P=16.0, g=9.81, **changes)` | Set A, nominal: UR16e-based design of Hubert et al. 2025a |
| `set_B` | `set_B(m_P=5.0, g=9.81, **changes)` | Set B, cross-check: 5-axis arm of Wu 2021 |
| `PRESETS` | `{"A": set_A, "B": set_B}` | Name → preset function |
| `preset` | `preset(name, **changes)` | Reference arm by name, e.g. `preset("B", m_P=0.0, g=0.0)` |

The reference values (with their sources: table, equation) are written only in `set_A` and `set_B`.

### `model.py`: equations
Full non-linear model M(q) q'' + h(q, q') + G(q) + K (q − θ) + D (q' − θ') = 0 (De Luca & Book 2008,
eq. 13.9; topology of Pietruś & Gierlak 2023), kinematics and statics: `q`, `θ`, `p` → matrices, vectors, energies.

| Name | Signature (short) | Description |
|---|---|---|
| `mass_matrix` | `mass_matrix(q, p)` | M(q), (2, 2) [kg m²], depends on q2 only |
| `coriolis_vector` | `coriolis_vector(q, qd, p)` | Coriolis and centrifugal torques h(q, q') [N m] |
| `gravity_vector` | `gravity_vector(q, p)` | G(q) = ∂V_g/∂q [N m]; torque the springs must supply |
| `gravity_stiffness` | `gravity_stiffness(q, p)` | ∂G/∂q [N m/rad], added to K in K0 (Huynh et al. 2020, eq. 18) |
| `gravitational_potential_energy` | `gravitational_potential_energy(q, p)` | V_g(q) [J], zero with both links horizontal |
| `potential_energy` | `potential_energy(q, theta, p)` | ½ (q − θ)ᵀK(q − θ) + V_g [J] |
| `kinetic_energy` | `kinetic_energy(q, qd, p)` | ½ q'ᵀM(q)q' [J] |
| `total_energy` | `total_energy(q, qd, theta, p)` | T + V [J]; constant if D = 0 and θ constant |
| `joint_positions` | `joint_positions(q, p)` | Positions of A, B, C, (3, 2) [m] |
| `tcp_position` | `tcp_position(q, p)` | TCP (x_C, y_C) [m] |
| `tcp_jacobian` | `tcp_jacobian(q, p)` | J = ∂(x_C, y_C)/∂q [m/rad]; singular for sin q2 = 0 |
| `stability_control` | `stability_control(q, p)` | True if K0 = K + ∂G/∂q is positive definite |
| `motor_angles_for_equilibrium_pose` | `motor_angles_for_equilibrium_pose(q_eq, p)` | Direct statics: θ = q_eq + K⁻¹G(q_eq) [rad] (closed form) |
| `equilibrium_pose_from_motor_angle` | `equilibrium_pose_from_motor_angle(theta, p, q0=None)` | Inverse statics: q at rest for θ (`scipy` root); `RuntimeError` if unstable |
| `static_deflection` | `static_deflection(q_eq, p)` | Joint deflection q_eq − θ = −K⁻¹G(q_eq) [rad] |
| `constant_motors` | `constant_motors(theta)` | **Control entry point**: motor law t → (θ, θ'), here fixed θ |
| `rhs` | `rhs(t, x, p, motors)` | State derivative for `solve_ivp`, x = [q1, q2, q1', q2']; **motors(t) → (θ, θ') is where a motor law enters** (time only: open loop) |

### `modal.py`: linear model
Linearisation about a static equilibrium, M0 α'' + K0 α = 0 with M0 = M(q_eq), K0 = K + ∂G/∂q(q_eq):
`q_eq`, `p` → modes, energy shares, TCP compliance, damping, linear responses.

| Name | Signature (short) | Description |
|---|---|---|
| `linearized_matrices` | `linearized_matrices(q_eq, p)` | (M0, K0) [kg m², N m/rad] |
| `modal_analysis` | `modal_analysis(q_eq, p)` | f [Hz] ascending, Φ (2, 2) mass-normalised (`scipy.linalg.eigh`); `RuntimeError` if K0 not positive definite |
| `one_joint_frequency` | `one_joint_frequency(k, J)` | √(k/J)/2π [Hz], other joint rigid, gravity ignored |
| `dunkerley_bound` | `dunkerley_bound(ratio)` | Dunkerley lower bound of f1 / min(f_sh, f_el) vs f_el / f_sh [-] |
| `tcp_mode_shape` | `tcp_mode_shape(q_eq, phi, p)` | TCP mode shapes U = J Φ, (2, n_modes) |
| `strain_energy_share` | `strain_energy_share(phi, p)` | Share of each mode's strain energy in each joint spring [-] |
| `BODIES` | `{body: (mass field, inertia field)}` | link1, elbow, link2, wrist, payload |
| `kinetic_energy_share` | `kinetic_energy_share(q_eq, phi, p)` | Share of each mode's kinetic energy per body of `BODIES` [-] |
| `static_compliance` | `static_compliance(q_eq, p)` | C = J K0⁻¹ Jᵀ [m/N] at the TCP (Busch et al. 2022, eq. 4) |
| `compliance_ellipse` | `compliance_ellipse(C)` | (c_max, c_min [m/N], angle [rad]) of C |
| `with_joint_damping` | `with_joint_damping(p, zeta, q_ref)` | Copy of p with d_i = 2ζ k_i / ω1(q_ref) (Bottin et al. 2020, eq. 12) |
| `modal_damping` | `modal_damping(f, phi, p, model="joint", zeta=None)` | ζ per mode [-]: from the joint dampers, or constant (Wu 2021, eq. 41a) |
| `frf_tcp` | `frf_tcp(q_eq, p, freqs, zetas)` | TCP receptance H(ω), (n_freqs, 2, 2) [m/N], modal superposition |
| `hammer_response` | `hammer_response(q_eq, p, impulse, t, zetas)` | Linear response (α, η) to a TCP impulse [N s] |

### `simulate.py`: non-linear model
Beside the main chain: the other way of solving the problem, by time integration of `model.rhs`
(DOP853), with FFT, point-to-point motions and validity checks of path B: initial state, `p`, motor law → time histories.

| Name | Signature (short) | Description |
|---|---|---|
| `simulate` | `simulate(x0, p, motors, t_end, fs=1000.0, rtol=1e-10, atol=1e-12)` | **Control entry point**: integrates the model under any motor law `motors(t)`; returns t, q, q' |
| `free_vibration` | `free_vibration(q_eq, p, alpha0=None, qd0=None, t_end=20.0, fs=1000.0)` | Free vibration about q_eq, motors locked at θ_eq |
| `hammer_velocity` | `hammer_velocity(q_eq, p, impulse)` | q'(0) = M0⁻¹Jᵀ I after a TCP impulse [rad/s] |
| `vibration_energy` | `vibration_energy(q, qd, theta, q_eq, p)` | Mechanical energy above the equilibrium level [J] |
| `amplitude_spectrum` | `amplitude_spectrum(x, fs, pad=8)` | One-sided spectrum (Hann window, zero-padding) |
| `refine_peak` | `refine_peak(freqs, amp, k)` | Parabolic interpolation in dB around bin k |
| `peak_frequencies` | `peak_frequencies(freqs, amp, n_peaks=2, fmin=0.5, prominence_db=20.0)` | Highest spectral peaks [Hz], refined |
| `response_frequencies` | `response_frequencies(t, q, n_modes=2, pad=8)` | Natural frequencies [Hz] from a free response of both joints |
| `septic` | `septic(tau)` | Rest-to-rest 7th-order profile s(τ) and its derivatives |
| `joint_profile` | `joint_profile(qA, qB, T)` | **Control entry point**: link-side reference t → (q_d, q_d', q_d'') |
| `motor_command` | `motor_command(reference, p)` | **Control entry point**: θ_d = q_d + K⁻¹G(q_d) (De Luca & Book eq. 13.19), as `motors(t)` |
| `settling_time` | `settling_time(t, deviation_norm, T, band)` | Time after T to stay within `band` [s] (ISO 9283-like) |
| `point_to_point` | `point_to_point(p, qA, qB, T, t_after=2.0, fs=1000.0, band=5e-4, ...)` | Motion qA → qB in T; dict with TCP deviation [m], residual [m], settling time [s] |
| `nonlinear_frequencies` | `nonlinear_frequencies(q_eq, p, alpha0=None, qd0=None, t_end=5.0, n_modes=2)` | Path A frequencies [Hz] at finite amplitude, to compare with `modal_analysis` |
| `rotating_frequencies` | `rotating_frequencies(q2, p, omega, t_end=8.0, kick=0.02)` | Frequencies [Hz] while the shoulder turns at ω [rad/s]; needs g = 0 |

### `sweeps.py`: tables
Parameter studies: `p` and ranges of poses or parameters → `pandas.DataFrame`, one row per point.

| Name | Signature (short) | Description |
|---|---|---|
| `N_MODES`, `N_JOINTS` | `2`, `2` | Modes and joints written per row |
| `scale_links` | `scale_links(p, factor)` | Link masses and inertias × factor; motors and payload unchanged |
| `scale_joints` | `scale_joints(p, factor)` | k1, k2, d1, d2 × factor |
| `evaluate` | `evaluate(p, q, extra=None)` | Statics + modal analysis at pose q [rad] → one row (dict) |
| `FACTORS` | `{"mass_factor": scale_links, "stiffness_factor": scale_joints}` | Sweep keyword → arm modifier |
| `sweep` | `sweep(p, q1=0.0, q2=90.0, extra=None, **ranges)` | Every combination of q1, q2 [deg], `ArmParams` fields and factors → DataFrame |
| `relative_to` | `relative_to(df, column, reference, by=None)` | Column divided by its value on a reference row [-] |

Columns of `evaluate` (full list in its docstring). **This is the data contract: N2 must export the
same column names to reuse `plots.py`.**

- arm: every `ArmParams` field (`l1` … `g`, `name`), plus `mass_factor`, `stiffness_factor` from `sweep`
- pose: `q1_deg`, `q2_deg`; positions `x_elbow`, `y_elbow`, `x_tcp`, `y_tcp` [m]
- inertia: `M11`, `M12`, `M22` [kg m²]; one-joint frequencies `f_sh`, `f_el` [Hz]
- statics: `dq1_static`, `dq2_static` [rad]; TCP sag `sag_x`, `sag_y` [m]; `stable` (bool)
- modes: `f1`, `f2` [Hz]; `phi{i}{r}`; strain shares `e{i}{r}`; kinetic shares `kin_{body}_{r}`; TCP shapes `Ux{r}`, `Uy{r}`
- compliance: `C_max`, `C_min` [m/N], `C_angle_deg`; plus the keys of `extra(p, q)`

### `plots.py`: figures
Figures that read DataFrames with the columns above (never a model object): DataFrame → matplotlib Figure.

| Name | Signature (short) | Description |
|---|---|---|
| `LABELS` | `{column: axis label}` | Axis labels with units |
| `JOINT_NAMES`, `BODY_NAMES` | dicts | Display names of joints and bodies |
| `STRAIN_COLOR`, `KINETIC_COLOR`, `ARM_COLOR` | colour strings | Colours of joints, bodies and arm drawings |
| `SIZES` | `{"full": ..., "half": ...}` | Printed figure sizes for the report [inch] |
| `use_style` | `use_style(context="screen")` | Global style, `"screen"` or `"paper"` |
| `label` | `label(column)` | Axis label of a column |
| `lines` | `lines(df, x, y, by=None, ...)` | y vs x, one curve per value of `by` |
| `inertia_collapse` | `inertia_collapse(df, mode=1, joint=1, ...)` | f vs inertia seen by a joint, against √(k/J)/2π |
| `first_mode_bounds` | `first_mode_bounds(df, ax=None)` | f1 between its Dunkerley and Rayleigh bounds |
| `energy_budget` | `energy_budget(df, mode=1, label_column=None)` | Strain (joints) and kinetic (bodies) shares, one panel per row |
| `colormap` | `colormap(df, x, y, z, by=None, ...)` | Any z over two parameters; NaN (buckling) left blank |
| `iso_frequency` | `iso_frequency(df, x="mass_factor", y="stiffness_factor", ...)` | f / f_nominal over (mass, stiffness) factors, iso-f line |
| `stiffness_curves` | `stiffness_curves(df, by="m_P", ax=None)` | f1, f2 vs k2 / k1 with the one-joint frequencies |
| `stiffness_map` | `stiffness_map(df, f="f1", by=None, nominal=None, box=None, levels=None)` | f over the (k1, k2) plane, log-log |
| `workspace` | `workspace(df, f="f1", arms=None, cmap="viridis")` | f over TCP positions, arms, compliance ellipses, mode 1 direction |
| `parity` | `parity(df, pairs, ...)` | Two computations of the same quantity (path A vs B, later N1 vs N2) |
| `validity` | `validity(df, x, y, by, threshold=0.01, ...)` | Error of path B vs amplitude or speed, with a threshold |
| `save` | `save(fig, name, df=None, folder="results")` | Writes PNG, PDF and the data as CSV |

## Conventions

- SI units everywhere (m, kg, s, N m/rad); frequencies f in Hz, angular frequencies in rad/s.
- Angles in rad in every function; degrees only at the table interface: the `q1`, `q2` inputs of
  `sweep` and the `*_deg` columns.
- Frame: base A at the origin, x horizontal, y upwards, gravity along −y. q1 = link 1 from the
  horizontal, q2 = link 2 relative to link 1 (q2 = 0: stretched arm), counter-clockwise positive.
  DOF order always (shoulder, elbow); state x = [q1, q2, q1', q2'].
- θ = motor angles on the link side (gear ratio applied), so K (q − θ) is the spring torque;
  α = q − q_eq is the vibration about the equilibrium.
- Inertias `Ic1`, `Ic2` are about the link centres of mass; `I_B`, `I_C`, `I_P` are the own inertias
  of the lumped masses; composite inertias about the pivots are computed by `ArmParams`.
- Mode shapes: columns of Φ, ascending frequency, mass-normalised (ΦᵀM0Φ = I), sign chosen so that
  the largest component of each column is positive.
- If K0 is not positive definite (buckling under gravity): `modal_analysis` and
  `equilibrium_pose_from_motor_angle` raise `RuntimeError`; `evaluate` writes `stable = False` and
  `f1`, `f2` = NaN.

## Verification

`tests/` holds 228 tests (7 files, one per module, plus `test_dynamics.py` for the equations of
motion). Each compares a function with a quantity obtained independently: a separate derivation of
the energies and finite differences (Coriolis terms, ∂G/∂q, Jacobian), closed-form frequencies for
g = 0 (Pietruś & Gierlak 2023, eq. 44-45), limit cases (one joint rigid, q1 independence without
gravity, mass scaling), energy conservation and dissipation, FFT on synthetic signals, and the
cross-validation of path A (non-linear integration + FFT) against path B (linearised modes).
Run `pytest` from the repository root.

## Installation and usage

Python 3.10 or newer. On Debian/Ubuntu, `venv` may need the system package `python3-venv`.

```bash
git clone https://github.com/Kadzzzzz/N1.git     # or git@github.com:Kadzzzzz/N1.git
cd N1
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # n1 package + pytest (or: pip install -r requirements.txt)
pip install jupyterlab           # to open the notebooks (or use PyCharm / VS Code)
pytest                           # all tests must pass
```

- [`N1_tutorial.ipynb`](N1_tutorial.ipynb): model documentation and tutorial, exercises solved.
- [`N1_tutorial_exercises.ipynb`](N1_tutorial_exercises.ipynb): same notebook, exercises left empty.

```python
import numpy as np
from n1.params import preset
from n1.sweeps import sweep
df = sweep(preset("A", m_P=0.0), q2=np.linspace(-150, 150, 61))   # f1, f2, ... vs elbow angle
```

## Repository layout

```
N1/
├── n1/                          the package: params, model, modal, simulate, sweeps, plots
├── tests/                       pytest, one file per module
├── N1_tutorial.ipynb            documentation and tutorial (solved)
├── N1_tutorial_exercises.ipynb  same, exercises left empty
├── main.py                      figures and tables of the report
├── verification.py              validity of path B against path A (~3 min)
├── figures/                     figures of the report, written by main.py (tracked)
├── pyproject.toml, requirements.txt
├── results/                     tables and figure data of the scripts (not tracked)
└── tutorial_results/            outputs of the notebooks (not tracked)
```
