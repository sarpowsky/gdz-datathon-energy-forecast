"""Compare a submission's monthly profile against the Apr-Jul 2025 actuals.

CV cannot cover Apr-Jul (see docs/MODELING-PLAN.md), so this is the only check
that catches a flattened summer ramp. Run it before every upload.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D
from config import TARGET


def main(path):
    sub = pd.read_csv(path, dtype={"id": "string"})
    te = D.load_test()
    te["pred"] = te["id"].map(dict(zip(sub["id"], sub[TARGET])))
    pred = te.groupby(te["tarih"].dt.month)["pred"].mean()

    tr = D.load_train()
    a = tr[(tr["tarih"] >= "2025-04-01") & (tr["tarih"] <= "2025-07-31")]
    act = a.groupby(a["tarih"].dt.month)[TARGET].mean()

    out = pd.DataFrame({"pred_2026": pred, "actual_2025": act})
    out["ratio"] = (out["pred_2026"] / out["actual_2025"]).round(3)
    print(out.round(1).to_string())
    pj, aj = pred[7] / pred[5], act[7] / act[5]
    print(f"\nJul/May ramp -- predicted {pj:.2f}  vs  2025 actual {aj:.2f}")
    if pj < 0.8 * aj:
        print("WARNING: summer ramp is flattened; July will be under-predicted.")
    else:
        print("Ramp looks plausible.")


if __name__ == "__main__":
    main(sys.argv[1])
