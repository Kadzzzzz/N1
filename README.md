# N1: planar two-link arm with rigid links and elastic joints

N1 models a planar arm in the vertical plane: two **rigid links** and two **elastic joints** (shoulder
and elbow, linear torsional springs with viscous dampers), with **imposed motor angles** (open loop,
no motor dynamics). It is used to study how joint stiffness, link and payload mass, and configuration
drive the vibration behaviour of a lightweight cobot, and it is the reference model and data format
for N2 (flexible links). First model of the master thesis *Dynamic Analysis of a Lightweight Robotic
Arm* (IRM, TU Darmstadt, SureROB).

<p align="center"><img src="figures/n1_schematic.png" alt="N1 system: two rigid links, elastic joints A and B, payload at C" width="520"></p>

q = link-side joint angles, θ = motor angles (link side), k, d = joint stiffness and damping,
m_P = payload at the TCP C. Three documents, to read in this order:

1. this README: how to install the code and where things are;
2. [`Theory_manual.pdf`](Theory_manual.pdf): assumptions, equations and their derivations, with
   the function that implements each one;
3. [`N1_tutorial.ipynb`](N1_tutorial.ipynb): how to use, check and modify the code, with
   exercises (including how to add a controller).

## Installation and usage

Python 3.10 or newer. On Debian/Ubuntu, `venv` may need the system package `python3-venv`.

```bash
git clone https://github.com/Kadzzzzz/N1.git     # or git@github.com:Kadzzzzz/N1.git
cd N1
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # numpy, scipy, pandas, matplotlib, pytest + the n1 package
pip install jupyterlab           # to open the notebooks (or use PyCharm / VS Code)
pytest                           # all tests must pass
```

Then open one of the notebooks:

- [`N1_tutorial.ipynb`](N1_tutorial.ipynb): how to use and modify the code, exercises solved.
- [`N1_tutorial_exercises.ipynb`](N1_tutorial_exercises.ipynb): same notebook, solution cells empty.
  Do not edit it by hand: it is generated from the tutorial by `python tools/make_exercises.py`
  (code cells tagged `solution` are emptied).

Minimal example: write it in a file at the repository root (e.g. `example.py`) and run
`python example.py`.

```python
import numpy as np
import matplotlib.pyplot as plt
from n1.params import preset
from n1.sweeps import sweep
from n1.plots import lines

df = sweep(preset("A", m_P=0.0), q2=np.linspace(-150, 150, 61))   # f1, f2, ... vs elbow angle
lines(df, "q2_deg", ["f1", "f2"], ylabel="natural frequency [Hz]")
plt.show()
```

## Repository layout

```
N1/
├── n1/                          the package: params, model, modal, simulate, sweeps, plots
├── tests/                       pytest, one file per module
├── Theory_manual.pdf            assumptions, equations, derivations
├── N1_tutorial.ipynb            how to use and modify the code (solved)
├── N1_tutorial_exercises.ipynb  same, solution cells empty (generated)
├── tools/make_exercises.py      writes the exercise notebook from the tutorial
├── main.py                      figures and tables of the report
├── verification.py              validity of the linear model against the non-linear one
├── figures/                     figures of the report, written by main.py (tracked)
├── pyproject.toml, requirements.txt
├── results/                     tables and figure data of the scripts (not tracked)
└── tutorial_results/            outputs of the notebooks (not tracked)
```

## Code organisation

<p align="center"><img src="figures/n1_code_structure.png" alt="Modules of the n1 package" width="900"></p>

Every function takes the arm as argument `p` (an `ArmParams`). The main chain computes static
equilibria and linearised modes, then tables and figures; `simulate.py` solves the same problem
another way, by integrating the non-linear equations in time. The notebooks go through each
function in detail; below is what each file contains.

### Package `n1/`

#### `params.py`: one arm
Physical parameters of one arm and the reference arms. Reference values are written only here.

| Name | What it does |
|---|---|
| `ArmParams` | Parameters of one arm (frozen, validated, SI units): lengths `l1`, `l2`; link masses, CoM positions and inertias `m1`, `lc1`, `Ic1`, `m2`, `lc2`, `Ic2`; joint stiffness and damping `k1`, `k2`, `d1`, `d2`; elbow actuator `m_B`, `I_B`; wrist `m_C`, `I_C`; payload `m_P`, `I_P`; gravity `g`; `name` |
| ↳ `composite_link1`, `composite_link2` | Link 1 + elbow actuator; link 2 + wrist + payload, as equivalent bodies |
| ↳ `inertia_coeffs`, `gravity_coeffs` | Constant coefficients of M(q) and G(q) |
| ↳ `total_moving_mass`, `K`, `D` | Mass carried by the shoulder; stiffness and damping matrices |
| ↳ `with_`, `to_dict`, `field_names`, `summary` | Modified copy; fields as a dict; list of field names; printable summary |
| `set_A` | Set A, nominal: UR16e-based arm of Hubert et al. 2025a |
| `set_B` | Set B, cross-check: 5-axis arm of Wu 2021 |
| `PRESETS`, `preset` | Reference arms by name, e.g. `preset("A", m_P=0.0)` |

#### `model.py`: equations
Non-linear model M(q) q'' + h(q, q') + G(q) + K (q − θ) + D (q' − θ') = 0 (De Luca & Book 2008),
kinematics and statics.

| Name | What it does |
|---|---|
| `mass_matrix` | Mass matrix M(q) |
| `coriolis_vector` | Coriolis and centrifugal torques h(q, q') |
| `gravity_vector` | Gravity torques G(q) |
| `gravity_stiffness` | ∂G/∂q, the gravity contribution to the stiffness K0 |
| `gravitational_potential_energy`, `potential_energy`, `kinetic_energy`, `total_energy` | Energies of the arm (gravity, springs, motion) |
| `joint_positions`, `tcp_position` | Positions of A, B, C; position of the TCP |
| `tcp_jacobian` | Jacobian of the TCP position with respect to q |
| `stability_control` | True if the pose is a stable equilibrium (K0 positive definite) |
| `motor_angles_for_equilibrium_pose` | Motor angles θ that hold a given pose at rest |
| `equilibrium_pose_from_motor_angle` | Pose at rest for given motor angles (inverse of the above) |
| `static_deflection` | Joint deflection under gravity, q − θ |
| `constant_motors` | Motor law with fixed motor angles |
| `rhs` | State derivative for the time integration, with the motor law `motors(t)` as input |

#### `modal.py`: linear model
Linearisation about a static equilibrium, M0 α'' + K0 α = 0 with M0 = M(q_eq), K0 = K + ∂G/∂q.

| Name | What it does |
|---|---|
| `linearized_matrices` | M0 and K0 at an equilibrium pose |
| `modal_analysis` | Natural frequencies and mass-normalised mode shapes |
| `one_joint_frequency` | Frequency of one joint alone, √(k/J)/2π (other joint rigid) |
| `dunkerley_bound` | Dunkerley lower bound of the first frequency |
| `tcp_mode_shape` | Mode shapes seen at the TCP |
| `strain_energy_share` | Share of each mode's strain energy in each joint |
| `BODIES`, `kinetic_energy_share` | Bodies of the arm; share of each mode's kinetic energy per body |
| `static_compliance`, `compliance_ellipse` | Static compliance of the TCP; its principal values and direction |
| `with_joint_damping` | Copy of the arm with joint dampers set from a target damping ratio |
| `modal_damping` | Damping ratio of each mode |
| `frf_tcp` | Frequency response function at the TCP |
| `hammer_response` | Linear response to an impulse at the TCP |

#### `simulate.py`: non-linear model
Time integration of `model.rhs` (DOP853), frequency extraction and motions.

| Name | What it does |
|---|---|
| `simulate` | Integrates the non-linear model under any motor law `motors(t)` |
| `free_vibration` | Free vibration about an equilibrium, motors locked |
| `hammer_velocity` | Joint velocities just after an impulse at the TCP |
| `vibration_energy` | Mechanical energy above the equilibrium level |
| `amplitude_spectrum` | Amplitude spectrum of a signal (FFT) |
| `refine_peak`, `peak_frequencies` | Refined position of a spectral peak; highest peaks of a spectrum |
| `response_frequencies` | Natural frequencies read from a free response |
| `septic`, `joint_profile` | Smooth rest-to-rest profile; joint trajectory from pose A to pose B |
| `motor_command` | Motor law that follows a joint trajectory, gravity compensated |
| `settling_time` | Time for the TCP to settle after a motion |
| `point_to_point` | Full point-to-point motion: TCP deviation, residual vibration, settling time |
| `nonlinear_frequencies` | Frequencies from the non-linear model, to compare with `modal_analysis` |
| `rotating_frequencies` | Frequencies while the shoulder rotates at constant speed |

#### `sweeps.py`: tables
Parameter studies, one row per point, as a `pandas.DataFrame`.

| Name | What it does |
|---|---|
| `N_MODES`, `N_JOINTS` | Number of modes and joints written per row |
| `scale_links` | Multiplies link masses and inertias by a factor |
| `scale_joints` | Multiplies joint stiffness and damping by a factor |
| `FACTORS` | Sweep keywords `mass_factor`, `stiffness_factor` and their functions |
| `evaluate` | Statics + modal analysis at one pose → one row |
| `sweep` | `evaluate` over every combination of poses and parameters → DataFrame |
| `relative_to` | A column divided by its value at a reference row |

#### `plots.py`: figures
Figures built from the tables only, never from a model object.

| Name | What it does |
|---|---|
| `LABELS`, `label` | Axis label (with unit) of each column |
| `JOINT_NAMES`, `BODY_NAMES` | Display names of joints and bodies |
| `STRAIN_COLOR`, `KINETIC_COLOR`, `ARM_COLOR`, `SIZES` | Colours and printed figure sizes |
| `use_style` | Global style, for screen or paper |
| `lines` | Curves y vs x, one per value of a parameter |
| `inertia_collapse` | Frequency vs inertia seen by a joint, against √(k/J)/2π |
| `first_mode_bounds` | First frequency between its lower and upper bounds |
| `energy_budget` | Strain and kinetic energy shares of a mode |
| `colormap` | Any quantity over two parameters |
| `iso_frequency` | Frequency over (mass factor, stiffness factor), with the iso-frequency line |
| `stiffness_curves` | Frequencies vs elbow / shoulder stiffness ratio |
| `stiffness_map` | Frequency over the (k1, k2) plane |
| `workspace` | Frequency over the TCP positions, with arms and compliance ellipses |
| `parity` | Two computations of the same quantity against each other |
| `validity` | Error of the linear model vs amplitude or speed |
| `save` | Writes a figure as PNG and PDF, and its data as CSV |

**For control:** the motors enter through a function `motors(t) → (θ, θ')` passed to `model.rhs` and
`simulate.simulate`. It depends on time only, so the model is open loop. `model.constant_motors`,
`simulate.joint_profile` and `simulate.motor_command` are the existing motor laws. A controller
that computes the motor angles from the state can be added without changing the package, by
wrapping `model.rhs` (tutorial, section 8; Theory manual §14).

**Data contract with N2:** the column names written by `evaluate` (`q1_deg`, `f1`, `f2`, energy
shares, `C_max`, ...; full list in its docstring) are what `plots.py` reads. N2 must export the same
columns to reuse the figures.

### Scripts and tests

- **`main.py`** runs the parameter studies of the report and writes the figures to `figures/` and
  the tables to `results/`.
- **`verification.py`** compares the linear model with the non-linear integration (frequencies vs
  amplitude and rotation speed) to define where the linear model is valid.
- **`tests/`** (228 tests, one file per module plus `test_dynamics.py`) checks each function against
  an independent result: separate derivation of the energies, finite differences, closed-form
  frequencies for g = 0 (Pietruś & Gierlak 2023, eq. 44-45), limit cases, energy conservation,
  FFT on synthetic signals, linear vs non-linear model. Run `pytest` from the repository root.

## Conventions

- SI units everywhere; frequencies f in Hz, angular frequencies in rad/s.
- Angles in rad in every function; degrees only at the table interface (the `q1`, `q2` inputs of
  `sweep` and the `*_deg` columns).
- Frame: base A at the origin, x horizontal, y upwards, gravity along −y. q1 = link 1 from the
  horizontal, q2 = link 2 relative to link 1 (q2 = 0: stretched arm), counter-clockwise positive.
  DOF order always (shoulder, elbow); state x = [q1, q2, q1', q2'].
- θ = motor angles on the link side (gear ratio applied), so K (q − θ) is the spring torque;
  α = q − q_eq is the vibration about the equilibrium.
- Mode shapes: columns of Φ, ascending frequency, mass-normalised (ΦᵀM0Φ = I).
- If K0 is not positive definite (buckling under gravity), `modal_analysis` raises `RuntimeError`
  and `evaluate` writes `stable = False` and `f1`, `f2` = NaN.
