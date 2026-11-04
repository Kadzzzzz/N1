<!-- Explanation texts of the figures: one "# <id>" section per figure, "## " sub-sections
     (the first two are open in the drawer).
     F1-F5, G1, V1-V3: English translation of "Figures N1 - reproduire, lire, justifier"
     (J. Luccioni, 3 Nov 2026). F6a, F6b: placeholders (plots.py docstring) until their text. -->

# F1

## In short

With 16 kg, f1 goes from 3.4 Hz with the arm stretched to 7.7 Hz with the elbow folded: the pose alone changes the first frequency by a factor of 2.3.

## What it shows

| Quantity | No payload | 16 kg |
|---|---|---|
| f1, arm stretched (q2 = 0°) | 8.2 Hz | 3.4 Hz |
| f1, maximum (q2 = −150°) | 15.5 Hz | 7.7 Hz |
| f2, arm stretched | 47.4 Hz | 38.9 Hz |
| f2, minimum | 22.8 Hz (q2 = 145°) | 9.8 Hz (q2 = 130°) |
| Smallest gap f2/f1 | 1.47 (q2 = 150°) | 1.37 (q2 = −140°) |

- **f1 is lowest with the arm stretched.** This is the pose where the payload is furthest from the shoulder, so where the inertia seen by the shoulder is largest. Folding the elbow brings the payload closer and raises f1.
- **f2 does the opposite.** It is highest with the arm stretched and drops when the elbow folds.
- **The two modes come closer at large angles:** with 16 kg, f2 is only 1.4 times f1 around ±140°. Without payload, the gap is 11 with the arm stretched.
- **The curves are almost symmetric in ±q2.** The remaining difference (4.60 Hz at +90°, 4.68 Hz at −90°, i.e. 1.6 %) comes from gravity: the forearm points up in one case, down in the other. Without gravity the symmetry is exact (test in `test_modal.py`).

## How it is computed

```python
df = sweep(p, q2=np.linspace(-150, 150, 61), m_P=[0, 4, 8, 12, 16])
fig = plots.lines(df, "q2_deg", ["f1", "f2"], by="m_P", ylabel="natural frequency [Hz]")
plots.save(fig, "F1_frequencies_vs_elbow_angle", df)
```

`sweep` computes 61 angles × 5 payloads = 305 points (about 0.1 s). `lines` draws one curve per payload and per column: the colour codes the payload (light = light), the line style the mode (solid = f1, dashed = f2). For another arm or another range, change `p` or the `linspace`.

## Why it matters

- **It is the base figure of sub-task 6** (influence of the configuration). Any reader understands it without explanation.
- **It allows comparison with the literature.** It is the representation of Pietruś & Gierlak 2023 (Fig. 3, f1 and f2 vs β2). Their numerical values are inconsistent, but the trends compare: f1 rises with |q2|, f2 decreases.
- **It states the control problem (DC6).** A controller or a filter tuned at 4.6 Hz for the elbow at 90° is 36 % too high with the arm stretched (3.4 Hz).
- **It carries over as it is to N2.** The N1 and N2 curves will be drawn on the same axes: the gap will be the effect of the flexible links.

## Limits

- A single value of q1 (0°, shoulder horizontal). With gravity, q1 matters a little; F5 covers the whole workspace.
- The figure says *that* pose and payload matter, not *why*: that is the role of F2.

# F2a

## In short

The 305 points of F1 (all poses, all payloads) line up along a single law, f = √(k1/M11)/2π: pose and payload act on f1 only through the inertia seen by the shoulder.

## What it shows

- **M11 spans a factor of 17** (1.05 to 18.0 kg m²) between the folded elbow without payload and the stretched arm with 16 kg. This variation is what makes f1 vary.
- **All points lie below the line.** This is no accident: without gravity, the line is an exact upper bound. The Rayleigh quotient with the trial shape φ = (1, 0), i.e. "only the shoulder turns", equals k1/M11 and always bounds ω1² from above. With gravity, the gap does not exceed 0.02 % (checked, and tested without gravity in `test_plots.py`).
- **The colour explains the distance to the line.** When the shoulder carries more than 90 % of the deformation (yellow points), f1 is between 95 % and 100 % of the law. When the elbow works (e11 < 0.5, purple points at large angles with payload), f1 drops to 69 % of the law.

| Shoulder share e11 | f1 / one-DOF law | Points |
|---|---|---|
| 0.9 to 1 | 0.95 to 1.00 | 46 |
| 0.8 to 0.9 | 0.90 to 0.95 | 154 |
| 0.5 to 0.8 | 0.86 to 0.96 | 77 |
| below 0.5 | 0.69 to 0.95 | 28 |

## How it is computed

```python
# same data as F1
fig = plots.inertia_collapse(df, mode=1, joint=1)
plots.save(fig, "F2a_mode1_vs_shoulder_inertia", df)
```

`inertia_collapse` reads three columns: `f1`, `M11` (inertia seen by the shoulder with the elbow locked, term of M(q)) and `e11` (shoulder share of the strain energy of mode 1). One point per row, coloured by `e11`. The dashed line is the law of a one-degree-of-freedom oscillator, f = √(k1/M11)/2π. The axes are logarithmic: this law becomes a straight line of slope −1/2. `mode=2, joint=2` gives the same figure for the elbow, but it is hard to read: M22 does not depend on the pose, so the points pile up in five columns (one per payload). F2b solves this problem.

## Why it matters

- **It explains F1 with one law.** F1 shows that pose and payload matter; F2 shows why. A reader who knows f = √(k/J)/2π understands it at once.
- **It comes from measurements on a cobot.** Thomsen et al. 2021 (Fig. 21–25) plot the measured frequencies of a UR5e against the joint inertia: 208 configurations fall on one curve. N1 finds the same behaviour by computation, which links the model to experiments.
- **It gives a prediction rule.** For a pose or a payload not computed, compute M11 (a kinematic formula) and read a bound of f1 on the line.
- **It measures the coupling between joints.** The distance to the line says how far a one-DOF model is enough. It is the argument for keeping two elastic joints, not one.
- **It will be a test for N2.** With flexible links, the N2 points should fall below the N1 points: the link flexibility adds in series to the joint springs.

## Limits

- M11 assumes rigid links. In N2 and N3, it will be computed with the rigid model of the same geometry.
- A single stiffness k1 here: varying k1 gives one line per value (the function draws one per stiffness present in the data).

# F2b

## In short

The 305 points fall between two bounds computed with the "one-joint" frequencies only: f1 is between 86 % and 100 % of the smaller of the two, and the points governed by the elbow stick to the elbow bound.

## What it shows

Two classical results bound f1 (exact without gravity):

1 / √(1/f_sh² + 1/f_el²)  ≤  f1  ≤  min(f_sh, f_el)

- **The upper bound is the Rayleigh quotient** applied to the two trial shapes "only the shoulder turns" and "only the elbow turns".
- **The lower bound is Dunkerley's formula:** 1/ω1² is smaller than the trace of K⁻¹M, which equals M11/k1 + M22/k2.
- **The band is widest when f_sh = f_el** (ratio 1): the lower bound drops to 0.71 there. Both joints are then equally soft and couple the most. Away from 1, the band narrows: one joint dominates and the one-joint law is enough.
- **The data follow this pattern.** The lowest points (0.86) are near ratio 1 (q2 = 125°, 16 kg). The yellow points (shoulder dominant) are on the right, near the upper bound. The purple points (elbow dominant) are on the left, at 87–99 % of the elbow law, whereas they were only at 69 % of the shoulder law in F2a.
- With gravity, one point exceeds the upper bound by 0.02 %: the only trace of ∂G/∂q on this figure.

## How it is computed

```python
# same data as F1
fig = plots.first_mode_bounds(df)
plots.save(fig, "F2b_mode1_bounds", df)
```

`first_mode_bounds` uses for each row the two "one-joint" frequencies, f_sh = √(k1/M11)/2π (elbow rigid, only the shoulder is elastic) and f_el = √(k2/M22)/2π (shoulder rigid), columns `f_sh` and `f_el` of `sweep`. On the x axis, their ratio f_el/f_sh (log scale); on the y axis, f1 divided by the smaller of the two. The colour is the shoulder share e11, as in F2a. The grey area is the band where theory requires f1 to lie (lower bound: `modal.dunkerley_bound`).

## Why it matters

- **It answers the question left open by F2a.** The points that left the shoulder law are not "outside the law": they follow the elbow law.
- **It rests on established results.** Rayleigh and Dunkerley are classical bounds of structural dynamics: the figure stands as it is in the thesis, without a new derivation.
- **It gives a bound without modal analysis.** With only k1, k2 and two terms of the mass matrix, f1 is bounded in a band from 0.71 to 1 times the smaller of the two frequencies in the worst case, and from 0.86 to 1 on the data of F1. This is useful for a first sizing of a gearbox (DC1–DC3).
- **It measures the coupling with one number,** the ratio f_el/f_sh. It is also an indicator of how close the modes are (Q5): the closer it is to 1, the more the two joints interact.
- **It stays valid in N2 and N3** if f_sh and f_el are computed with the flexible links. The number of joints grows, but Rayleigh and Dunkerley generalise to n joints.

## Limits

- The bounds are exact without gravity; with it, the gap stays negligible at nominal stiffness (see G1).
- They only concern f1; f2 has other bounds, not drawn here.

# F3a

## In short

With 16 kg, more than 80 % of the kinetic energy of mode 1 is in the payload, in all three poses; the joint that deforms changes with the pose (the shoulder at 0° and 90°, the elbow at 150°).

## What it shows

| Configuration (16 kg) | f1 | Shoulder | Elbow | Link 1 | Link 2 | Payload |
|---|---|---|---|---|---|---|
| q2 = 0°, arm stretched | 3.39 Hz | 82 % | 18 % | 3 % | 14 % | 83 % |
| q2 = 90° | 4.60 Hz | 76 % | 24 % | 5 % | 13 % | 82 % |
| q2 = 150°, elbow folded | 7.68 Hz | 4 % | 96 % | 1 % | 11 % | 88 % |

The first two share columns are the strain energy (joints), the last three the kinetic energy (bodies).

- **What moves is the payload.** The links carry only 12 to 18 % of the kinetic energy. Making them lighter will therefore change f1 little as long as the payload is there (F4 gives the number).
- **What deforms depends on the pose.** With the elbow folded, the payload is close to the shoulder and turns mostly about the elbow: mode 1 becomes an elbow mode.
- **Reading as sensitivities.** Without gravity, these shares are exactly the sensitivities of the frequency: ∂ln f/∂ln k_i = e_i/2 and ∂ln f/∂ln m_b = −t_b/2. At 90°, +10 % shoulder stiffness raises f1 by about 3.8 %, −10 % payload mass also by about 4 %. With gravity, the gap is below 1 % here. Both relations are tested by finite differences in `test_modal.py`.

## How it is computed

```python
df = sweep(p, q2=[0, 90, 150])           # three representative poses, 16 kg
fig = plots.energy_budget(df, mode=1, label_column="q2_deg")
plots.save(fig, "F3a_energy_budget_mode1", df)
```

One panel per row of the table, so per configuration. On the right (red), the share of the strain energy of the mode stored in each joint, columns `e11` and `e21`. On the left (blue), the share of its kinetic energy carried by each body, columns `kin_<body>_1`. Each side sums to 100 %. Absent bodies (actuators, zero in set A) are not drawn. Any poses can be passed, or several arms (e.g. two payloads).

## Why it matters

- **It answers "where to act?" directly.** It is the *modal energy analysis* of finite-element codes: the component with the most strain energy is the candidate for stiffening, the one with the most kinetic energy the candidate for lightening (Ansys tutorial). Busch et al. 2022 (p. 7–8) reason the same way for the joint stiffnesses of a robot.
- **It speaks to the other SureROB PhD students.** The right side says which gearbox matters (DC1–DC3), the left side what lightening is good for (DC5).
- **It replaces a table of sensitivities.** The same numbers, but readable at a glance, and summing to 100 %.
- **It will exist in N2 and N3.** Ansys gives the strain and kinetic energy per element; it is enough to sum them per body. In N2, the flexible links will appear in addition on the strain side: one will see directly which part of the compliance comes from the links.

## Limits

- Three poses only: it is a snapshot. Map F3b shows the same information over the whole (q2, payload) plane.
- The shares say where to act to first order (small changes). For a 20 % reduction, F4 gives the exact answer.

# F3b

## In short

Mode 1 is a shoulder mode almost everywhere; it becomes an elbow mode only with the elbow strongly folded (|q2| ≥ 130–150°) and from about 3.5 kg of payload.

## What it shows

| Payload | Mode 1 governed by the elbow (e11 < 0.5) |
|---|---|
| 0 to 2 kg | nowhere |
| 4 kg | only at ±150° |
| 8 kg | from ±135° |
| 16 kg | from ±130° |

- **The shoulder dominates most of the plane.** Without payload, it carries more than 90 % of the deformation at almost every pose.
- **The boundary is sharp.** The switch from "shoulder" to "elbow" happens over about ten degrees. It is the trace of the modes coming closer seen in F1: at large angles with payload, f1 and f2 come close and exchange their character.

## How it is computed

```python
df = sweep(p, q2=np.linspace(-150, 150, 61), m_P=np.linspace(0, 16, 17))   # 1037 points
fig = plots.colormap(df, "q2_deg", "m_P", "e11", contours=[0.5], cmap="PuOr",
                     vmin=0, vmax=1, zlabel="shoulder share of the strain energy of mode 1 [-]")
plots.save(fig, "F3b_dominant_joint_mode1", df)
```

`colormap` fills a map of the column `e11` over the (q2, payload) plane. The diverging palette is centred on 0.5: purple = shoulder, orange = elbow, white = equal shares. `contours=[0.5]` draws the boundary in black. The same function draws any column over any plane: `colormap(df, "q2_deg", "m_P", "f1")` gives the map of f1, and `by="..."` makes one panel per value of a third parameter.

## Why it matters

- **It splits the parameter space into behaviours.** It is the "partitioning" task of Sedlmair et al. 2014 (visual analysis of a parameter space): how many different behaviours, and where the boundaries are.
- **It says which gearbox matters, and where (DC1–DC3).** For most of the use, the shoulder stiffness sets f1.
- **It warns the control (DC6).** In the orange zone, a filter tuned on "the shoulder mode" aims at the wrong mode.
- **It stays readable in N2.** With flexible links, the share of the joints against that of the links will be drawn on the same plane.

## Limits

- The boundary at 0.5 is a convenient convention, not a physical threshold.
- At q1 = 0° only: with gravity, the boundary moves a little with q1.

# F4

## In short

Making the links 20 % lighter allows the joint stiffness to be reduced by 20 % without payload, but by only 4 % with 16 kg, at constant f1 (elbow at 90°).

## What it shows

- **Without payload, mass and stiffness trade one for one:** links × 0.8 → joints × 0.80. The links carry all the kinetic energy, so f ∝ √(k/m), up to gravity.
- **With 16 kg, the trade is very unfavourable:** links × 0.8 → joints × 0.96. The black line is almost horizontal, because the payload carries the kinetic energy (F3a).
- **A simple rule links F3a and F4.** In logarithmic coordinates, the slope of the black line is the share of kinetic energy carried by the links, t_seg. At constant f1: κ_joints = μ_links^t_seg. With 16 kg, t_seg = 0.18, so 0.8^0.18 = 0.96; without payload, t_seg = 1, so 0.8. This is my derivation (first order, without gravity): it gives the exact result of the figure to within 0.3 %.

## How it is computed

```python
df = sweep(p, mass_factor=np.linspace(0.5, 1.2, 15),
           stiffness_factor=np.linspace(0.8, 1.2, 41), m_P=[0, 16])   # q2 = 90 deg by default
fig = plots.iso_frequency(df, by="m_P", mark_x=0.8)
plots.save(fig, "F4_mass_stiffness_exchange", df)
```

`mass_factor` multiplies the masses and inertias of both links (geometry unchanged); `stiffness_factor` multiplies k1 and k2 together. The grid must contain the nominal arm (1, 1): `iso_frequency` divides f1 by its nominal value (`sweeps.relative_to`), so the map shows a relative change and the panels compare. The thick black line joins all the arms with the same f1 as the nominal one. `mark_x=0.8` reads on this line the stiffness that keeps f1 when the links lose 20 % of their mass.

## Why it matters

- **It puts the SureROB question in numbers.** The goal is −20 % mass without loss of performance. The figure says what this lightening "pays for" in gearbox stiffness, depending on the payload.
- **It corrects an intuition.** Making a cobot lighter hardly raises its frequencies when it carries its nominal payload. The gain of lighter links is elsewhere: torques, motors, safety.
- **It can be read without knowing the dynamics.** A point on the black line = an arm as "fast" as the nominal one. A PhD student working on gearboxes (DC1–DC3) or on design (DC5) reads their margin directly.
- **It extends to N2.** The vertical axis will be replaced by the link stiffness (EI): same figure, same reading.

## Limits

- A single pose (q2 = 90°). The slope changes little with the pose as long as the payload dominates, but this should be checked by drawing two or three poses.
- I have not found this chart in this form in the project papers. Before presenting it as a contribution, a targeted literature search is needed.

# F5

## In short

f1 depends almost only on the distance between the TCP and the base (from 3.3 Hz at the outer edge to 7.7 Hz near the base), and the TCP vibrates in the direction where it is the most compliant statically.

## What it shows

- **The map is made of rings.** The correlation between f1 and the TCP–base distance is −0.99. At fixed q2, changing q1 moves f1 by 0.09 Hz at most (effect of gravity). It is F2 in space: the further the payload, the more inertia the shoulder sees.
- **The ellipse says in which direction the TCP yields under a force.** Its long axis is the most compliant direction, its short axis the stiffest. With the arm almost stretched (pose at q2 = 30°), it flattens into a line: the TCP can hardly move along the arm.
- **Mode 1 vibrates along the long axis of the ellipse.** Over the 1147 points of the grid, the angle between the two is 1.4° on average and 5.5° at most. The explanation: when a point mass at the TCP carries almost all the inertia, the mass seen at the TCP is the same in all directions, so the mode follows the most compliant direction. **Without payload, this is no longer true** (mean gap 15°, up to 78°): the inertia of the links then orients the mode.

## How it is computed

```python
grid = sweep(p, q1=np.linspace(-90, 90, 37), q2=np.linspace(0, 150, 31))   # one elbow branch
poses = [(-60, 90), (0, 30), (40, 100), (70, 145)]                         # arms to draw (deg)
arms = pd.concat([sweep(p, q1=a, q2=b) for a, b in poses], ignore_index=True)
fig = plots.workspace(grid, f="f1", arms=arms)
plots.save(fig, "F5_workspace_f1", grid)
```

The background is a map of f1 over the positions (`x_tcp`, `y_tcp`). The grid covers only one elbow branch (q2 from 0 to 150°), otherwise each position would appear twice. The triangles of the map are built in the (q1, q2) plane, where the grid is regular, then carried to the TCP positions: the map does not spill over inaccessible areas. For each arm of `arms`, the function draws the arm (base, elbow, TCP), the static compliance ellipse at the TCP and a double arrow in the direction of mode 1. All ellipses are at the same scale, so their sizes compare.

## Why it matters

- **The reader thinks in positions, not in angles.** "The arm is more compliant far from the base" is read at once; "f1 is minimal at q2 = 0" takes an effort. It is the representation of Bottin et al. 2020 (Fig. 14–16) and of Wu 2021 (Fig. 4–7).
- **It links statics and dynamics.** The static compliance J K0⁻¹ Jᵀ (Busch et al. 2022, eq. 4) is a precision criterion. That mode 1 follows the long axis of the ellipse means that, with a payload, a static compliance measurement at the TCP predicts the vibration direction.
- **Roboticists already know this drawing.** The ellipses recall manipulability ellipses: no need to explain the convention.
- **It helps choose the representative configurations** (sub-task 2): the outer edge for the lowest f1, the area near the base for the highest, a middle pose for the nominal one.
- **For DC9 (trajectories), it shows where to go.** Staying close to the base keeps f1 high; orienting the motion along the short axis of the ellipse should excite mode 1 less (hypothesis to check with the residual vibration, Q6).

## Limits

- One elbow branch only. For the other one, draw a second map (q2 from −150 to 0°).
- The arrow gives a direction, not an amplitude: the amplitude depends on the excitation and the damping.

# G1

## In short

At the nominal stiffness (10⁴ N m/rad), gravity changes f1 by only ±1.2 %; but the effect grows like 1/k and exceeds ±10 % around 10³ N m/rad, up to the buckling of the upright arm.

## What it shows

| k1 = k2 [N m/rad] | f1(g)/f1(0): min → max | Static deflection at the shoulder (max) |
|---|---|---|
| 10⁵ | 0.999 → 1.001 | 0.002 rad |
| 10⁴ (nominal) | 0.988 → 1.012 | 0.02 rad |
| 3·10³ | 0.96 → 1.04 | 0.06 rad |
| 10³ | 0.87 → 1.12 | 0.20 rad |
| 3·10² | 0.47 → 1.33 | 0.63 rad |

- **Arm horizontal (q1 = 0): no effect.** The gravity stiffness ∂G/∂q contains sines that vanish there.
- **Arm pointing up (q1 > 0): gravity softens.** It tends to tip the arm over and opposes the springs: f1 drops. Below about 200 N m/rad and above q1 ≈ 25°, K0 is no longer positive definite: the arm buckles (grey crosses).
- **Arm pointing down (q1 < 0): gravity stiffens,** like a pendulum.
- **The parameter that matters is the ratio m·g·l/k** (gravity torque over stiffness). For set A stretched, the torque is about 200 N m: it weighs 2 % of k1 at nominal, 20 % at 10³ N m/rad.

## How it is computed

```python
grid = dict(q1=np.linspace(-90, 90, 37), q2=0.0, stiffness_factor=np.geomspace(0.01, 10, 31))
df_g = sweep(p, **grid)                          # k1 = k2 from 100 to 1e5 N m/rad
df_0 = sweep(p.with_(g=0.0), **grid)             # same grid, same row order, no gravity
df_g["f1_gravity_ratio"] = df_g["f1"] / df_0["f1"]
fig = plots.colormap(df_g, "q1_deg", "k1", "f1_gravity_ratio", cmap="RdBu", center=1.0,
                     vmin=0.5, vmax=1.5, contours=[0.9, 0.99, 1.01, 1.1], logy=True,
                     zlabel=r"$f_1$ with gravity / $f_1$ without gravity [-]")
plots.save(fig, "G1_gravity_effect", df_g)
```

Two identical sweeps are made, with and without gravity, and f1 is divided row by row (the rows come out in the same order). The arm is stretched (q2 = 0) with 16 kg: it is the case where the gravity torque is largest. `stiffness_factor` multiplies k1 and k2 together. `colormap` uses a diverging palette centred on 1 (blue = gravity raises f1, red = it lowers it), a logarithmic stiffness axis, and marks with a grey cross the points without a stable equilibrium.

## Why it matters

- **It justifies keeping gravity in the model** without making it a topic at nominal: ±1 % is less than the uncertainty on the stiffnesses (±9 % in Busch et al. 2022).
- **It shows where gravity becomes a topic: when the gearboxes get lighter.** Lighter gearboxes are often softer (DC1–DC3); the figure says from which stiffness the "negligible gravity" assumption fails.
- **It settles a point of method of §4 of `01_etat_these.md`.** The sources disagreed on ∂G/∂q (included by Huynh and Wu, neglected by Bottin outside the vertical). N1 quantifies the effect instead of choosing a source.
- **It stays valid in N2:** with flexible links, the total stiffness drops further, so the effect of gravity grows.

## Limits

- **The lower part of the map is not realistic for a robot.** Below about 2·10³ N m/rad, the static deflection exceeds 0.1 rad: it is there only to show the trend towards buckling.
- Stretched arm only, which is the worst case; with the elbow folded, the gravity torque, and thus the effect, are smaller.

# F6a

## What it shows

*Placeholder — docstring of `plots.stiffness_curves`:*

f1 (solid) and f2 (dashed) vs the stiffness ratio k2 / k1, k1 fixed, one colour per
value of `by`. Dotted lines: the two one-joint frequencies, f_sh = sqrt(k1 / M11) / 2 pi
(elbow rigid, horizontal) and f_el = sqrt(k2 / M22) / 2 pi (shoulder rigid, rising).
f1 stays below both (Rayleigh) and follows the smaller one: the softer joint limits f1,
and stiffening the other one stops paying once f1 has reached its plateau.
With g = 0, f / sqrt(k1) depends only on k2 / k1: this figure holds the whole joint
stiffness dependence, up to the common scale sqrt(k1) shown by F4.

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F6a - frequencies vs elbow / shoulder stiffness ratio (k1 nominal, q2 = 90 deg)
df_k = sweep(p, k2=p.k1 * np.geomspace(0.05, 100, 61), m_P=[0, 8, 16])
fig = plots.stiffness_curves(df_k, by="m_P")
plots.save(fig, "F6a_frequencies_vs_stiffness_ratio", df_k)
```

# F6b

## What it shows

*Placeholder — docstring of `plots.stiffness_map`:*

f over the (k1, k2) plane in log-log, one panel per value of `by`. Labelled iso-f lines
are L-shaped: vertical where the shoulder limits f (only k1 matters), horizontal where the
elbow limits it. Dashed line: e11 = 0.5, the boundary between the two zones (needs the
e11 column). nominal = (k1, k2): marked point. box = (k_min, k_max): square of the joint
stiffnesses reported for cobots, drawn on both axes.
Computed on log10(k) so that the interpolation is even in the log plane; logarithmic
colour scale, since f varies like sqrt(k). levels: values of the iso-f lines [Hz]
(default: round values 1, 1.5, 2, 3, 5, 7, 10... inside the data range).

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F6b - f1 over the (k1, k2) plane, nominal payload, q2 = 90 deg; red square = cobot range
K = np.geomspace(1e3, 1e6, 31)
df_kk = sweep(p, k1=K, k2=K)
fig = plots.stiffness_map(df_kk, f="f1", nominal=(p.k1, p.k2), box=(6e3, 1e5))
plots.save(fig, "F6b_f1_over_k1_k2", df_kk)
```

# V1

## In short

Over 117 configurations (3 shoulder angles × 13 elbow angles × 3 payloads, gravity included), the frequencies taken from a non-linear simulation (path A) and those of the linearised modal analysis (path B) agree to better than 2.3·10⁻⁶, for both modes.

## What it shows

- **On the left, all points are on the identity line,** from 3.4 Hz (16 kg, arm stretched) to 47.4 Hz (no payload, arm stretched).
- **On the right, the relative error is between 10⁻⁸ and 2.3·10⁻⁶.** It is the order of magnitude of the error of the FFT estimator itself (about 10⁻⁶ on a 5 s synthetic signal). The two paths therefore agree to the precision of the measurement, including with gravity and an inclined shoulder.
- **Two traps met while doing it, both related to the excitation.** A vertical hammer blow missed mode 2 at q2 = ±25°, where this mode moves the TCP horizontally. A diagonal blow excited nothing at all at q1 = −45° with the arm stretched, because it was along the arm: the TCP cannot move in this direction, and Jᵀ I = 0. The initial velocity is now put directly on both modes, which excites them everywhere.

## How it is computed

```python
# in verification.py
from n1.modal import modal_analysis
from n1.simulate import nonlinear_frequencies

def fft_frequencies(arm, q):
    _, phi = modal_analysis(q, arm)
    f = nonlinear_frequencies(q, arm, qd0=0.02 * (phi[:, 0] + phi[:, 1]))   # both modes excited
    return {"f1_fft": f[0], "f2_fft": f[1]}

df = sweep(p, q1=[-45, 0, 45], q2=np.linspace(-150, 150, 13), m_P=[0, 8, 16],
           extra=fft_frequencies)                                # 117 runs, ~3.5 min
fig = plots.parity(df, [("f1", "f1_fft"), ("f2", "f2_fft")], names=["mode 1", "mode 2"],
                   xlabel="modal analysis (path B) [Hz]", ylabel="simulation + FFT (path A) [Hz]")
plots.save(fig, "V1_path_A_vs_B_grid", df)
```

`extra` adds to each point of the sweep columns computed by the user, without touching `sweeps.py`. Here, for each configuration: an initial velocity spread over both modes, 5 s of simulation of the full model (Coriolis, non-linear gravity), then extraction of the peaks by FFT (`nonlinear_frequencies`, in `simulate.py`). `parity` draws on the left the checked value against the reference with the identity line, on the right the relative error on a logarithmic scale.

In the browser, "Run quick" runs the 13 elbow angles at q1 = 0 with 16 kg; "Run full" the 117 configurations of `verification.py`.

## Why it matters

- **It is the verification asked by sub-task 4.** It compares two independent methods: one linearises then solves an eigenvalue problem, the other integrates the full non-linear model without linearising anything. The same principle is used by Pietruś & Gierlak 2023 (simulation + spectrum) and by Niemiec & Gierlak 2026.
- **It validates the small-vibration assumption (H6)** at the amplitude of a realistic hammer blow.
- **The form comes from Palmieri et al. 2014** (Fig. 11, numerical against experimental frequencies). It is the standard representation for comparing two models.
- **The same function will serve for everything that follows:** N1 against N2 with EI → ∞ (which must coincide), N1 against real N2 (the gap = effect of the links), N2 against N3. It is enough to put both results in one table.
- **The trap of the vertical blow is an argument for experiments** (N3, or a perspective on the lab robots): one must excite in two directions.

## Limits

- It checks the internal consistency of N1 (linear against non-linear), not its accuracy with respect to a real cobot. That comparison will go through N2, the literature (trends of Pietruś, orders of magnitude of Thomsen) and, possibly, a measurement.
- It tests the arm at rest and at small amplitude. The two corresponding assumptions are tested separately by V2 (amplitude) and V3 (speed).

# V2

## In short

Path B stays within 1 % of the full model up to about 70 mm of vibration at the TCP in the worst case (elbow at 150°, 16 kg), and within 0.4 % up to 100 mm everywhere else.

## What it shows

- **The curves rise with a slope of 2.** The error grows like the square of the amplitude, as expected: the terms neglected by the linearisation are of order α². Below a few millimetres, the precision floor of the FFT is reached (about 10⁻⁶).
- **The worst case is the folded elbow with payload** (150°, 16 kg): 1 % around 70 mm. The stretched arm is the most linear (below 10⁻⁴ at 100 mm).
- **A residual vibration of a cobot is counted in millimetres** (1.3 mm after the point-to-point motion of 1 s, computed with `point_to_point`). The error there is below 10⁻⁴: four orders of magnitude of margin.

## How it is computed

```python
# in verification.py
CONFIGS = [(q2, m) for m in (0, 16) for q2 in (0, 90, 150)]     # (elbow angle [deg], payload [kg])
rows = []
for q2, m in CONFIGS:
    arm, q = p.with_(m_P=m), np.radians([0.0, q2])
    f, phi = modal_analysis(q, arm)
    U1 = np.linalg.norm(tcp_mode_shape(q, phi, arm)[:, 0])       # TCP motion per unit of eta_1 [m]
    for amplitude_mm in (1, 3, 10, 30, 100):
        alpha0 = amplitude_mm * 1e-3 / U1 * phi[:, 0]             # start on mode 1 only
        fA = nonlinear_frequencies(q, arm, alpha0=alpha0, n_modes=1)[0]
        rows.append({"config": f"q2 = {q2} deg, {m} kg", "amplitude_mm": amplitude_mm,
                     "error_f1": abs(fA / f[0] - 1)})
df_v2 = pd.DataFrame(rows)
fig = plots.validity(df_v2, "amplitude_mm", "error_f1", by="config",
                     xlabel="vibration amplitude at the TCP [mm]")
plots.save(fig, "V2_validity_amplitude", df_v2)
```

For each configuration, the full model is started on the shape of mode 1 only, with an amplitude chosen at the TCP (from 1 to 100 mm). The frequency is measured by FFT and compared with f1 of path B. `validity` draws the error in log-log, one curve per configuration, with the 1 % line dashed.

In the browser, "Run quick" runs two configurations (q2 = 0° and 150°, 16 kg); "Run full" the six configurations of `verification.py`.

## Why it matters

- **It tests the small-vibration assumption (H6) in numbers,** instead of stating it.
- **It answers a natural objection:** "a linearised model on an arm that makes large angles". The linearisation is on the amplitude of the vibration about the pose, not on the pose; the pose itself can be anything.
- **The form "error against distance from the assumption, with a threshold"** directly gives a limit of use readable by another PhD student.

## Limits

- Mode 1 only, at rest, without damping. Mode 2 would follow the same trend.
- The model has no stiffness non-linearity (the stiffness of real gearboxes grows with the torque, Thomsen et al. 2021): V2 only says that the *kinematics* stays linear.

# V3

## In short

At the maximum shoulder speed of a UR16e (120°/s), path B is wrong by at most 0.25 %; the error reaches 1 % only when the shoulder turns at more than 9 % of ω1, in the worst case (elbow at 150°, 16 kg).

## What it shows

- **The error grows like (Ω/ω1)²** (slope of 2 in log-log). The right parameter is therefore the speed relative to the first natural angular frequency, not the speed alone.
- **The worst case is again the folded elbow with payload,** where the two modes are close (F1): the motion couples them more.
- **The grey band shows the real speeds.** It goes up to 0.10, the value reached with the lowest ω1 (arm stretched, 16 kg). Configuration by configuration, the maximum speed of the UR16e gives:

| Configuration | ω1 [rad/s] | 120°/s relative to ω1 | Error at this speed | Ratio for 1 % error |
|---|---|---|---|---|
| q2 = 0°, 16 kg | 21.3 | 0.098 | 0.08 % | > 0.3 |
| q2 = 90°, 16 kg | 29.2 | 0.072 | 0.16 % | 0.18 |
| q2 = 150°, 16 kg | 48.4 | 0.043 | 0.25 % | 0.09 |
| q2 = 0°, 0 kg | 51.8 | 0.040 | 0.01 % | > 0.3 |
| q2 = 90°, 0 kg | 66.6 | 0.031 | 0.02 % | 0.24 |
| q2 = 150°, 0 kg | 97.3 | 0.022 | 0.02 % | 0.18 |

## How it is computed

```python
# in verification.py
rows = []
for q2, m in CONFIGS:
    arm = p.with_(m_P=m, g=0.0)                                   # no gravity: see below
    f, _ = modal_analysis(np.radians([0.0, q2]), arm)
    omega_1 = 2 * np.pi * f[0]
    for ratio in (0.02, 0.05, 0.1, 0.2, 0.3):
        fA = rotating_frequencies(np.radians(q2), arm, ratio * omega_1)
        rows.append({"config": f"q2 = {q2} deg, {m} kg", "speed_ratio": ratio, "omega_1": omega_1,
                     "error_f1": abs(fA[0] / f[0] - 1), "error_f2": abs(fA[1] / f[1] - 1)})
df_v3 = pd.DataFrame(rows)
df_v3["error_max"] = df_v3[["error_f1", "error_f2"]].max(axis=1)
real = np.radians(120) / df_v3["omega_1"].min()                  # UR16e shoulder, 120 deg/s
fig = plots.validity(df_v3, "speed_ratio", "error_max", by="config", band=(0.02, real),
                     band_label=f"UR16e shoulder <= 120 deg/s (<= {real:.2f})",
                     xlabel=r"shoulder speed / $\omega_1$ [-]")
plots.save(fig, "V3_validity_speed", df_v3)
```

`rotating_frequencies` (in `simulate.py`) turns the shoulder motor at constant speed Ω while keeping the elbow at q2, gives a small kick on both modes and measures their frequencies by FFT about the rotation. It works **without gravity**: then f does not depend on q1, so the "frozen" configuration is the same during the whole rotation, and any difference with path B comes from the motion itself (Coriolis, centrifugal). The function refuses an arm with gravity. To keep q2 constant despite the centrifugal force, the elbow motor is offset by a2 sin q2 Ω²/k2.

In the browser, "Run quick" runs two configurations (q2 = 0° and 150°, 16 kg) at three speeds (0.05, 0.1, 0.3); "Run full" the six configurations × five speeds of `verification.py`.

## Why it matters

- **It is the real limit of path B.** The "frozen" (quasi-static) modal analysis assumes that the configuration changes slowly compared with the natural periods. V3 puts a number on "slowly": Ω/ω1 < 0.08 keeps the error below 1 % in all tested configurations.
- **It validates path B for a real cobot,** whose speeds are limited (120°/s at the shoulder, according to the UR16e datasheet).
- **It speaks to DC6 and DC9.** Gain-scheduled control or variable-frequency input shaping (Thomsen et al. 2021) assume that the "frozen" frequency is the right one at every instant: V3 says up to which speed this is true.
- **The dimensionless number Ω/ω1 carries over to N2 and N3,** and to any other arm.

## Limits

- Rotation of the shoulder alone at constant speed, without gravity. A motion of the elbow, or accelerations, add other terms; the point-to-point motion (Q6, path A) will cover them.
- The elbow is held still here; the elbow of a UR16e can go to 180°/s.
