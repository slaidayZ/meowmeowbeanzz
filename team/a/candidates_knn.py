"""Experiment: the KNN similar-outlets feature added to the remaining top models (no LightGBM/CatBoost).

  python team/a/candidates_knn.py --data data

l_knn comes from candidates.knn_feature (shipment history only, no val answers). Every model is the current
pipeline (solution.fit_family: nested tuning inside the four training folds) with l_knn added to its features:
  capacity_share_knn, hurdle_gbm_knn   the two parts of the current blend (Смесь 1+2), each with l_knn
  blend_nocap_knn                      blend without capacity features (ABLATION_FEATURES) + l_knn
The FM / hierarchical / Смесь 1+2 variants with KNN are in candidates2.py --knn. Main model untouched. Seed 42.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "team" / "common"))
import features as fe  # noqa: E402
from candidates import knn_feature  # noqa: E402
from factorization import HistoryMF, choose_mf  # noqa: E402
from solution import fit_family, fold_of, predict_family  # noqa: E402

SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--review", type=Path, default=HERE / "review")
    a = ap.parse_args()
    np.random.seed(SEED)
    t0 = time.time()
    F = fe.build(a.data)
    val = pd.read_csv(a.data / "val_pairs.csv", encoding="utf-8-sig", dtype={"outlet_id": str, "sku_id": str})
    val["fold"] = val["outlet_id"].map(fold_of)
    v = fe.add_model_columns(fe.pair_frame(F, val))
    k_mf, lam_mf, _ = choose_mf(F)
    v["l_mf"] = HistoryMF().fit(F, k_mf, lam_mf).predict(v)
    knn, _ = knn_feature(F, v)
    v["l_knn"] = np.where(np.isnan(knn), np.log1p(v["hist_rate"]), knn)
    ly = np.log1p(v["units_per_month"].to_numpy(float))
    folds = v["fold"].to_numpy()
    print(f"features ready ({time.time() - t0:.0f}s)", flush=True)

    def save(name, pred):
        pd.DataFrame({"outlet_id": v["outlet_id"], "sku_id": v["sku_id"], "pred": pred}).to_csv(
            a.review / f"oof_pred_{name}.csv", index=False)
        print(f"{name}: error x {np.exp(np.mean(np.abs(np.log1p(pred) - ly))):.4f} ({time.time() - t0:.0f}s)", flush=True)

    def run(cols, parts):
        out = {p: np.zeros(len(v)) for p in parts}
        for k in range(5):
            tr, ho = folds != k, folds == k
            dtr, dho = v[tr].reset_index(drop=True), v[ho].reset_index(drop=True)
            p, m1, m2 = fit_family(dtr, ly[tr], folds[tr], list(dict.fromkeys(cols)))
            pr = predict_family(p, m1, m2, dho)[0]
            for name in parts:
                out[name][ho] = np.expm1(np.clip(pr[name], 0, None))
        return out

    o = run(fe.ALL_FEATURES + ["l_knn"], ["capacity_share", "hurdle_gbm"])
    save("capacity_share_knn", o["capacity_share"])
    save("hurdle_gbm_knn", o["hurdle_gbm"])
    save("blend_nocap_knn", run(fe.ABLATION_FEATURES + ["l_knn"], ["blend"])["blend"])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
