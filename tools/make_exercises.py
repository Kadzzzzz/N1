"""Writes N1_tutorial_exercises.ipynb from N1_tutorial.ipynb: the code cells tagged 'solution'
are replaced by an empty cell, all outputs are cleared. Run from the repository root after any
change of the tutorial:
    python tools/make_exercises.py
To tag a cell in Jupyter: View > Cell toolbar > Tags (Notebook 7: right panel, property inspector)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "N1_tutorial.ipynb"
TARGET = ROOT / "N1_tutorial_exercises.ipynb"

nb = json.loads(SOURCE.read_text(encoding="utf-8"))
n = 0
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    if "solution" in cell.get("metadata", {}).get("tags", []):
        cell["source"] = ["# Your code here\n"]
        n += 1
    cell["outputs"] = []
    cell["execution_count"] = None
TARGET.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{TARGET.name}: {n} solution cells emptied")
