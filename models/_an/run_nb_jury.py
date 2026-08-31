import matplotlib; matplotlib.use("Agg")
"""Execute the shipped Kaggle notebook's code cells in order, locally.

Runs the real artifact rather than a parallel train.py path, so a mistake in
the notebook itself cannot hide. Off Kaggle its install cell resolves the live
src/, which is what we want to validate.
"""
import json, pathlib, sys, time

nb = pathlib.Path("/home/sarpowsky/Development/Projects/GDZ-DATATHON/"
                  "notebooks/submission/01-gdz-forecast.ipynb")
cells = [c for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
         if c["cell_type"] == "code"]
print(f"{len(cells)} code cells")
ns = {"__name__": "__main__"}
for i, c in enumerate(cells, 1):
    src = "".join(c["source"])
    t0 = time.time()
    print(f"\n===== cell {i}/{len(cells)} =====", flush=True)
    try:
        exec(compile(src, f"<cell {i}>", "exec"), ns)
    except Exception:
        import traceback; traceback.print_exc()
        print(f"FAILED at cell {i}")
        sys.exit(1)
    print(f"----- cell {i} ok ({round(time.time()-t0)}s)", flush=True)
print("\nNOTEBOOK RAN CLEAN")
