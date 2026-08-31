"""Re-run the leakage suite with BOTH new switches ON."""
import sys, runpy
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import features as F
F.PRIOR_ACTIVE_ORDINAL_GUC = True
F.PRIOR_ACTIVE_EXTRA_LAYERS = [(("tanim_len",), 40.0)]
sys.argv = ["check_leakage.py"]
runpy.run_path("/home/sarpowsky/Development/Projects/GDZ-DATATHON/src/check_leakage.py",
               run_name="__main__", init_globals={})
