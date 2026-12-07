# N1

Planar two-link arm in the vertical plane, with rigid links and elastic joints (shoulder and
elbow of a lightweight cobot): equations of motion, linearised modal analysis, frequency response
and non-linear time simulation. First model of the master thesis *Dynamic Analysis of a
Lightweight Robotic Arm* (IRM, TU Darmstadt, SureROB).

## Documentation

The documentation is the notebook **[`N1_tutorial.ipynb`](N1_tutorial.ipynb)**: the
model (assumptions, equations), then how to use every part of the code, with solved exercises.
To practise, use **[`N1_tutorial_exercises.ipynb`](N1_tutorial_exercises.ipynb)**
(same notebook, exercises left empty).

## Installation

Python 3.10 or newer. On Debian/Ubuntu, `venv` may need the system package `python3-venv`.

```bash
git clone https://github.com/Kadzzzzz/N1.git     # or git@github.com:Kadzzzzz/N1.git
cd N1
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # numpy, scipy, pandas, matplotlib, pytest and the n1 package
pip install jupyterlab           # to open the notebooks (or use PyCharm / VS Code)
```

Check the installation, then open the tutorial:

```bash
pytest                           # all tests must pass
jupyter lab N1_tutorial.ipynb    # then "Restart kernel and run all"
```

## Contents

| Path | Content |
|---|---|
| `n1/` | the package: `params` → `model` → `modal` / `simulate` → `sweeps` → `plots` |
| `N1_tutorial.ipynb` | documentation and tutorial, exercises solved |
| `N1_tutorial_exercises.ipynb` | same notebook, exercises left empty |
| `main.py` | figures and tables of the report (written to `results/`) |
| `verification.py` | validity of the linearised model against the non-linear one |
| `tests/` | unit tests: `pytest` |
| `figures/` | figures of the report |

Generated outputs (`results/`, `tutorial_results/`) are not tracked by git.
