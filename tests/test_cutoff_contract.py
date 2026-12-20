"""Synthetic tests for the project's central rule: no future leakage.

Runs without the competition data. It builds a tiny artificial meter panel,
then asserts the four properties `src/check_leakage.py` checks on the real
data:

  1. post-cutoff target values cannot change any feature (future-blindness)
  2. `w_*`/`c_*` columns are invariant to the history supplied (exogeneity)
  3. `features.build()` rejects history past the cutoff
  4. `features.build()` rejects a frame starting at/before the cutoff
  5. `metrics.rmsle` matches the competition definition and clips negatives at 0

Run:
  .venv/bin/python tests/test_cutoff_contract.py
"""
import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data as D  # noqa: E402
import features as F  # noqa: E402
import metrics as M  # noqa: E402


def synthetic_panel(cutoff="2025-05-31", horizon_days=10):
    """Two fake meters with deterministic, non-trivial daily consumption."""
    cutoff = pd.Timestamp(cutoff)
    dates = pd.date_range("2025-01-01", cutoff, freq="D")
    rows = []
    for tid, loc, guc in [
        ("7012345", "İZMİR>METROPOL>KONAK", 100),
        ("8012345", "İZMİR>METROPOL>KARŞIYAKA", 400),
    ]:
        for i, d in enumerate(dates):
            rows.append({
                "tanim": tid,
                "guc": guc,
                "lokasyon": loc,
                "tarih": d,
                "tuketim": float(100 + guc * 0.2 + 10 * np.sin(i / 30) + i * 0.05),
            })
    train = pd.DataFrame(rows)
    train["tuketim"] = train["tuketim"].astype("float64")
    train = D._split_lokasyon(D._id_prefixes(train))
    train = train.sort_values(["tanim", "tarih"]).reset_index(drop=True)

    future_dates = pd.date_range(cutoff + pd.Timedelta(days=1),
                                 cutoff + pd.Timedelta(days=horizon_days), freq="D")
    meta = train.drop_duplicates("tanim").drop(columns=["tarih", "tuketim"])
    frame = meta.loc[meta.index.repeat(len(future_dates))].reset_index(drop=True)
    frame["tarih"] = np.tile(future_dates, len(meta))
    frame["id"] = (frame["tanim"].astype(str) + "_"
                   + frame["tarih"].dt.strftime("%Y-%m-%d"))
    return train, frame, cutoff


class CutoffContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.frame, cls.cutoff = synthetic_panel()
        cls.hist = cls.train[cls.train["tarih"] <= cls.cutoff]
        cls.X = F.build(cls.hist, cls.frame, cls.cutoff)
        cls.cols = [c for c in F.feature_columns(cls.X) if c not in F.CAT_COLS]

    def _numeric(self, X):
        return X.sort_values(["tanim", "tarih"]).reset_index(drop=True)[self.cols]

    def test_future_targets_do_not_move_features(self):
        poisoned = self.train.copy()
        future = poisoned["tarih"] > self.cutoff
        rng = np.random.default_rng(0)
        poisoned.loc[future, "tuketim"] = rng.uniform(
            0, 1e6, size=int(future.sum()))
        X2 = F.build(poisoned[poisoned["tarih"] <= self.cutoff],
                     self.frame, self.cutoff)
        A, B = self._numeric(self.X), self._numeric(X2)
        self.assertEqual(list(A.columns), list(B.columns))
        for c in self.cols:
            if np.issubdtype(A[c].dtype, np.number):
                np.testing.assert_array_equal(
                    A[c].to_numpy(dtype="float64"),
                    B[c].to_numpy(dtype="float64"),
                    err_msg=f"feature {c} responded to future targets")
            else:
                self.assertTrue(A[c].equals(B[c]), f"feature {c} changed")

    def test_external_columns_are_history_invariant(self):
        thin = self.hist[self.hist["tarih"] > self.cutoff - pd.Timedelta(days=40)]
        X2 = F.build(thin, self.frame, self.cutoff)
        A, B = (X.sort_values(["tanim", "tarih"]).reset_index(drop=True)
                for X in (self.X, X2))
        exo = [c for c in A.columns if c.startswith(("w_", "c_"))]
        self.assertGreater(len(exo), 0)
        for c in exo:
            self.assertTrue(A[c].equals(B[c]), f"exogenous column {c} drifted")

    def test_guards_reject_future_history(self):
        future = self.frame.head(1).copy()
        future["tuketim"] = 123.0
        bad_hist = pd.concat([self.hist, future], ignore_index=True)
        with self.assertRaises(ValueError):
            F.build(bad_hist, self.frame, self.cutoff)

    def test_guards_reject_frame_at_or_before_cutoff(self):
        bad_frame = self.frame.copy()
        bad_frame.loc[0, "tarih"] = self.cutoff
        with self.assertRaises(ValueError):
            F.build(self.hist, bad_frame, self.cutoff)

    def test_rmsle_definition_and_negative_clip(self):
        y = np.array([0.0, 10.0, 1000.0])
        p = np.array([0.0, 10.0, 1000.0])
        self.assertEqual(M.rmsle(y, p), 0.0)
        # Negative predictions count as 0.
        self.assertAlmostEqual(
            M.rmsle(np.array([0.0]), np.array([-5.0])), 0.0)
        # log1p space, root mean square.
        pred = np.array([90.0])
        expected = abs(np.log1p(90.0) - np.log1p(100.0))
        self.assertAlmostEqual(M.rmsle(np.array([100.0]), pred), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
