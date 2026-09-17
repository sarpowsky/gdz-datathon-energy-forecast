"""Re-run the leakage suite with BOTH new switches ON."""
import sys, runpy
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import features as F
F.PRIOR_ACTIVE_ORDINAL_GUC = True
F.PRIOR_ACTIVE_EXTRA_LAYERS = [(("tanim_len",), 40.0)]
sys.argv = ["check_leakage.py"]
runpy.run_path(str(ROOT / "src/check_leakage.py"),
               run_name="__main__", init_globals={})
