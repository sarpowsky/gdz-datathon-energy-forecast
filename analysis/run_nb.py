"""Execute the shipped Kaggle notebook's code cells in order, locally.

Runs the real artifact rather than a parallel train.py path, so a mistake in
the notebook itself cannot hide. Off Kaggle its install cell resolves the live
src/, which is what we want to validate.

  .venv/bin/python analysis/run_nb.py [--digest PATH]

--digest writes src/reproduce.py's fingerprint of the design matrices as soon
as the notebook has built them, so the notebook and reproduce.py can be
compared bit for bit rather than through their CSVs.
"""
import argparse, json, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--digest", type=pathlib.Path, default=None)
args = ap.parse_args()

nb = ROOT / "notebooks/kaggle/01-submission.ipynb"
cells = [c for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
         if c["cell_type"] == "code"]
print(f"{len(cells)} code cells")
ns = {"__name__": "__main__"}
digest_done = args.digest is None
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
    if not digest_done and {"Xtr", "Xte", "cols"} <= ns.keys():
        sys.path.insert(0, str(ROOT / "src"))
        from reproduce import frames_digest
        args.digest.parent.mkdir(parents=True, exist_ok=True)
        args.digest.write_text(json.dumps(
            frames_digest(ns["Xtr"], ns["Xte"], ns["cols"]), indent=1))
        print(f"digest -> {args.digest}", flush=True)
        digest_done = True
print("\nNOTEBOOK RAN CLEAN")
