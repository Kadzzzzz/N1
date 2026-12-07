# N1

## Installation

Python 3.10 or newer.

```bash
git clone git@github.com:Kadzzzzz/N1.git
cd N1
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

From the repository root, with the virtual environment active:

```bash
python main.py                # all figures (figures/) and tables (results/)
python demo.py                # step-by-step tutorial (demo_results/)
python workshop_examples.py   # workshop examples (workshop_results/)
python verification.py        # checks of the linear model (~3 min)
pytest                        # tests
```
