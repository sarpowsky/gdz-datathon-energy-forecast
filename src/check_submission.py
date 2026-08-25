"""Validate a submission file against sample_submission before uploading."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TARGET
import data as D


def check(path):
    sub = pd.read_csv(path, dtype={"id": "string"})
    sample = D.load_sample_submission()
    ok = True

    def bad(msg):
        nonlocal ok
        ok = False
        print("FAIL:", msg)

    if list(sub.columns) != list(sample.columns):
        bad(f"columns {list(sub.columns)} != {list(sample.columns)}")
    if len(sub) != len(sample):
        bad(f"row count {len(sub)} != {len(sample)}")
    if set(sub["id"]) != set(sample["id"]):
        bad(f"id set mismatch: missing {len(set(sample['id'])-set(sub['id']))}, "
            f"extra {len(set(sub['id'])-set(sample['id']))}")
    if not sub["id"].equals(sample["id"]):
        bad("id ORDER differs from sample_submission (usually tolerated, but align to be safe)")
    v = pd.to_numeric(sub[TARGET], errors="coerce")
    if v.isna().any():
        bad(f"{int(v.isna().sum())} NaN/non-numeric predictions")
    if (v < 0).any():
        bad(f"{int((v<0).sum())} negative predictions")
    if np.isinf(v).any():
        bad(f"{int(np.isinf(v).sum())} infinite predictions")

    print(f"\nrows={len(sub):,}  mean={v.mean():.1f}  median={v.median():.1f}  "
          f"min={v.min():.1f}  max={v.max():.1f}  zeros={(v==0).sum():,}")
    print("PASS" if ok else "\n^ fix the above before submitting")
    return ok


if __name__ == "__main__":
    sys.exit(0 if check(sys.argv[1]) else 1)
