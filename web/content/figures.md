<!-- Explanation texts of the figures, one '# <id>' section each, '## ' sub-sections.
     PLACEHOLDERS: docstring of the n1/plots.py function and the main.py lines, until the
     final texts (translation of 'Figures N1 - reproduire, lire, justifier') are written. -->

# F1

## What it shows

*Placeholder — docstring of `plots.lines`:*

y (one column or a list) vs x, one curve per value of `by`.
Colour = value of `by` (ordered colormap, light = small), line style = column of y.
logx: logarithmic x axis (e.g. for a stiffness).
Example: lines(df, "q2_deg", ["f1", "f2"], by="m_P").

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F1 - frequencies vs elbow angle, one curve per payload
df_q2 = sweep(p, q2=Q2, m_P=PAYLOADS)
fig = plots.lines(df_q2, "q2_deg", ["f1", "f2"], by="m_P", ylabel="natural frequency [Hz]")
plots.save(fig, "F1_frequencies_vs_elbow_angle", df_q2)
```

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

# F2a

## What it shows

*Placeholder — docstring of `plots.inertia_collapse`:*

f_mode vs the inertia M_jj seen by joint j (log-log), coloured by the share of the
strain energy of the mode stored in that joint (e_j,mode). Dashed line: one-joint law
f = sqrt(k_j / M_jj) / 2 pi (other joint rigid). Points with e close to 1 sit on it;
the distance to the line measures the coupling between the two joints (Thomsen et al.
2021, Fig. 21-25, for measured frequencies vs joint inertia).

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F2a - same data, frequency vs inertia seen by the shoulder (one-joint law)
fig = plots.inertia_collapse(df_q2, mode=1, joint=1)
plots.save(fig, "F2a_mode1_vs_shoulder_inertia", df_q2)
```

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

# F2b

## What it shows

*Placeholder — docstring of `plots.first_mode_bounds`:*

f1 against the two one-joint frequencies f_sh = sqrt(k1 / M11) / 2 pi (elbow rigid) and
f_el = sqrt(k2 / M22) / 2 pi (shoulder rigid). x = f_el / f_sh (log), y = f1 / min(f_sh, f_el).
Two classical bounds, exact for g = 0, close every point in:
  Rayleigh (trial shapes (1, 0) and (0, 1)):  f1 <= min(f_sh, f_el)            -> y <= 1
  Dunkerley (trace of K^-1 M):  1 / f1^2 <= 1 / f_sh^2 + 1 / f_el^2
                                -> y >= 1 / sqrt(1 + min(x, 1/x)^2)
The band is narrowest when one joint is much softer than the other (one-joint law exact)
and widest when both one-joint frequencies are equal (x = 1): the joints are coupled.

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F2b - same data, f1 between its Rayleigh (upper) and Dunkerley (lower) bounds
fig = plots.first_mode_bounds(df_q2)
plots.save(fig, "F2b_mode1_bounds", df_q2)
```

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

# F3a

## What it shows

*Placeholder — docstring of `plots.energy_budget`:*

One panel per row of df (a few representative configurations). Bars to the right:
share of the strain energy of the mode in each joint (where to add stiffness).
Bars to the left: share of its kinetic energy in each body (where to remove mass).
Each side sums to 1. With g = 0 these shares are the sensitivities of the frequency:
d ln f / d ln k_i = +e_i / 2 and d ln f / d ln m_b = -t_b / 2.
Bodies with zero share in every row (absent masses) are not drawn.

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F3a - energy budget of mode 1 at three representative elbow angles (nominal payload)
df_rep = sweep(p, q2=[0, 90, 150])
fig = plots.energy_budget(df_rep, mode=1, label_column="q2_deg")
plots.save(fig, "F3a_energy_budget_mode1", df_rep)
```

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

# F3b

## What it shows

*Placeholder — docstring of `plots.colormap`:*

Filled colour map of z over the (x, y) plane, one panel per value of `by`, with one
shared colour scale. contours: list of z values drawn as labelled black lines
(e.g. [0.5] for the boundary between shoulder- and elbow-dominated zones).
center: value at the middle of a diverging colormap (e.g. 1.0 for a ratio).
logy: logarithmic y axis (e.g. for a stiffness). Points where z is NaN (e.g. buckling,
no modes) are left blank and marked with grey crosses.

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F3b - which joint governs mode 1, over elbow angle x payload (0.5 = boundary)
df_map = sweep(p, q2=Q2, m_P=np.linspace(0, 16, 17))
fig = plots.colormap(df_map, "q2_deg", "m_P", "e11", contours=[0.5], cmap="PuOr",
                     vmin=0, vmax=1, zlabel="shoulder share of the strain energy of mode 1 [-]")
plots.save(fig, "F3b_dominant_joint_mode1", df_map)
```

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

# F4

## What it shows

*Placeholder — docstring of `plots.iso_frequency`:*

f relative to the nominal design (x, y) = ref, over the plane (link mass factor,
joint stiffness factor). Black line: designs with the same f as the nominal one.
mark_x (e.g. 0.8 for -20 % link mass): reads on that line the stiffness factor that
keeps f, i.e. how much stiffness the mass reduction 'pays for'.

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F4 - mass / stiffness exchange at q2 = 90 deg, without and with payload
df_ex = sweep(p, mass_factor=np.linspace(0.5, 1.2, 15),
              stiffness_factor=np.linspace(0.8, 1.2, 41), m_P=[0, 16])
fig = plots.iso_frequency(df_ex, by="m_P", mark_x=0.8)
plots.save(fig, "F4_mass_stiffness_exchange", df_ex)
```

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

# F5

## What it shows

*Placeholder — docstring of `plots.workspace`:*

Map of f over the TCP positions, with a few arms drawn on top.
df: a grid over (q1, q2) on ONE elbow branch (e.g. q2 in [0, 150] deg), so that each TCP
position appears once. The triangles are built in the (q1, q2) plane and carried to the
TCP plane, which avoids triangles across unreachable areas.
arms: rows (same columns) of the poses to draw: arm (base, elbow, TCP), static compliance
ellipse at the TCP (axes = largest / smallest displacement under a unit force, all arms
on the same scale) and the direction of the TCP motion in mode 1 (double arrow).

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# F5 - f1 over the workspace (elbow-down branch q2 > 0) with four arms drawn
df_ws = sweep(p, q1=np.linspace(-90, 90, 37), q2=np.linspace(0, 150, 31))
poses = [(-60, 90), (0, 30), (40, 100), (70, 145)]
arms = pd.concat([sweep(p, q1=a, q2=b) for a, b in poses], ignore_index=True)
fig = plots.workspace(df_ws, f="f1", arms=arms)
plots.save(fig, "F5_workspace_f1", df_ws)
```

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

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

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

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

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*

# G1

## What it shows

*Placeholder — docstring of `plots.colormap`:*

Filled colour map of z over the (x, y) plane, one panel per value of `by`, with one
shared colour scale. contours: list of z values drawn as labelled black lines
(e.g. [0.5] for the boundary between shoulder- and elbow-dominated zones).
center: value at the middle of a diverging colormap (e.g. 1.0 for a ratio).
logy: logarithmic y axis (e.g. for a stiffness). Points where z is NaN (e.g. buckling,
no modes) are left blank and marked with grey crosses.

## How it is computed

Path B (linearised modal analysis). Lines of `main.py`:

```python
# G1 - effect of gravity on f1, stretched arm (q2 = 0), 16 kg, over shoulder angle x stiffness.
# Below ~2e3 N m/rad the static deflection exceeds 0.1 rad: unrealistic for a robot, shown
# only to see the trend towards buckling (q1 > 0: arm pointing up).
grid = dict(q1=np.linspace(-90, 90, 37), q2=0.0, stiffness_factor=np.geomspace(0.01, 10, 31))
df_g = sweep(p, **grid)                          # k1 = k2 from 100 to 1e5 N m/rad
df_0 = sweep(p.with_(g=0.0), **grid)             # same grid, same row order, no gravity
df_g["f1_gravity_ratio"] = df_g["f1"] / df_0["f1"]
fig = plots.colormap(df_g, "q1_deg", "k1", "f1_gravity_ratio", cmap="RdBu", center=1.0,
                     vmin=0.5, vmax=1.5, contours=[0.9, 0.99, 1.01, 1.1], logy=True,
                     zlabel=r"$f_1$ with gravity / $f_1$ without gravity [-]")
plots.save(fig, "G1_gravity_effect", df_g)
```

## How to read it

*Text to come.*

## Why it matters

*Text to come.*

## Limits

*Text to come.*

## Reference

*Text to come.*
