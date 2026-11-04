# N1 Arm Explorer (browser interface)

- **Hosted:** open the published URL (to be added); nothing to install.
- **Local:** from the repository root run `python -m http.server`, then open <http://localhost:8000/web/>.
- The page runs the current `n1/*.py` files in the browser (Pyodide): first load about 20 s, path-B figures in about 1–5 s, path-A runs (V1–V3) one simulation at a time with progress and Cancel.
