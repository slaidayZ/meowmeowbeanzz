"""Experiment: current Team A blend + order-rhythm features (frequency, batch size).

  python team/a/order_rhythm_feature.py --data data
  -> team/a/review/oof_pred_blend_rhythm.csv  (outlet_id,sku_id,pred)

Same pipeline as solution.py (nested tuning inside the four training folds, five shared folds),
only the feature list is extended with history-based rhythm features from order_rhythm.py.
Does not touch the main model outputs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "team" / "common"))
import features as fe  # noqa: E402
from order_rhythm import rhythm_features  # noqa: E402
from solution import fit_family, fold_of, predict_family  # noqa: E402

RHYTHM = ["l_freq", "l_batch", "fi", "bi", "l_rhythm"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=HERE / "review" / "oof_pred_blend_rhythm.csv")
    a = ap.parse_args()
    np.random.seed(42)
    F = fe.build(a.data)
    val = pd.read_csv(a.data / "val_pairs.csv", encoding="utf-8-sig", dtype={"outlet_id": str, "sku_id": str})
    val["fold"] = val["outlet_id"].map(fold_of)
    v = fe.add_model_columns(fe.pair_frame(F, val))
    r = rhythm_features(F, val[["outlet_id", "sku_id"]])[["outlet_id", "sku_id"] + RHYTHM]
    v = v.merge(r, on=["outlet_id", "sku_id"], how="left", validate="one_to_one")
    assert v[RHYTHM].notna().all().all()
    ly = np.log1p(v["units_per_month"].to_numpy(float))
    folds = v["fold"].to_numpy()
    cols = fe.ALL_FEATURES + RHYTHM
    pred = np.zeros(len(v))
    for k in range(5):
        tr, ho = folds != k, folds == k
        dtr, dho = v[tr].reset_index(drop=True), v[ho].reset_index(drop=True)
        p, m1, m2 = fit_family(dtr, ly[tr], folds[tr], cols)
        pred[ho] = np.expm1(np.clip(predict_family(p, m1, m2, dho)[0]["blend"], 0, None))
        print(f"fold {k}: alpha={p['alpha']} trees={p['trees']} w={p['w_capacity_share']}", flush=True)
    pd.DataFrame({"outlet_id": v["outlet_id"], "sku_id": v["sku_id"], "pred": pred}).to_csv(a.out, index=False)
    print("written", a.out, len(v))


if __name__ == "__main__":
    main()
