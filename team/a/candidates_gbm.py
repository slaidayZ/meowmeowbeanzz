"""Experiment: LightGBM and CatBoost on the Team A features, alone and blended with the current blend.

  python team/a/candidates_gbm.py --data data

Needs `lightgbm` and `catboost` (installed in .venv for this experiment only; the main model does not use them).
Target log1p(units_per_month), L1 objective (median, matches the |log1p| metric). Features: the main model's
numeric features (capacity, share, factorisation, size, ...) plus format, group, locality, district, rep and
SKU as categories. For every outer fold k (shared five outlet folds):
  - the number of trees is chosen by inner CV over the four training folds (staged predictions);
  - the weight against the current blend is chosen on inner out-of-fold predictions of both;
  - nothing from fold k's answers is used.
Writes review/oof_pred_{lgbm,cat,blend_lgbm,blend_cat}.csv. Seed 42, fixed thread count for repeatability.
With --knn the KNN similar-outlets feature l_knn is added to both GBMs and to the current blend they are mixed
with; files get the suffix _knn.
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
from factorization import HistoryMF, choose_mf  # noqa: E402
from solution import fit_family, fold_of, predict_family  # noqa: E402
from candidates import knn_feature  # noqa: E402

SEED = 42
THREADS = 4
CATS = ["format", "group", "locality", "district", "rep_id", "sku_id"]
LGB_STOPS = [200, 400, 800]
CAT_STOPS = [300, 600, 1000]
WEIGHTS = np.round(np.linspace(0, 1, 11), 2)


def frame(v: pd.DataFrame, cats_levels: dict, feats: list) -> pd.DataFrame:
    x = v[feats].astype(float).copy()
    for c in CATS:
        x[c] = pd.Categorical(v[c].astype(str), categories=cats_levels[c])
    return x


def lgb_fit_staged(xtr, ytr, xte, stops):
    import lightgbm as lgb
    params = {"objective": "l1", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 20,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "cat_smooth": 20, "min_data_per_group": 30, "seed": SEED, "deterministic": True,
              "num_threads": THREADS, "verbose": -1}
    m = lgb.train(params, lgb.Dataset(xtr, ytr, categorical_feature=CATS), num_boost_round=max(stops))
    return {s: m.predict(xte, num_iteration=s) for s in stops}


def cat_fit_staged(xtr, ytr, xte, stops):
    from catboost import CatBoostRegressor, Pool
    def pool(x, y=None):
        xx = x.copy()
        for c in CATS:
            xx[c] = xx[c].astype(str)
        return Pool(xx, y, cat_features=CATS)
    m = CatBoostRegressor(loss_function="MAE", iterations=max(stops), learning_rate=0.05, depth=4, l2_leaf_reg=3,
                          random_seed=SEED, thread_count=THREADS, verbose=False, allow_writing_files=False)
    m.fit(pool(xtr, ytr))
    pte = pool(xte)
    return {s: m.predict(pte, ntree_end=s) for s in stops}


def mae(p, y):
    return float(np.mean(np.abs(np.clip(p, 0, None) - y)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--review", type=Path, default=HERE / "review")
    ap.add_argument("--knn", action="store_true")
    a = ap.parse_args()
    sfx = "_knn" if a.knn else ""
    np.random.seed(SEED)
    t0 = time.time()
    F = fe.build(a.data)
    val = pd.read_csv(a.data / "val_pairs.csv", encoding="utf-8-sig", dtype={"outlet_id": str, "sku_id": str})
    val["fold"] = val["outlet_id"].map(fold_of)
    v = fe.add_model_columns(fe.pair_frame(F, val))
    k_mf, lam_mf, _ = choose_mf(F)
    v["l_mf"] = HistoryMF().fit(F, k_mf, lam_mf).predict(v)
    feats = list(fe.ALL_FEATURES)
    if a.knn:
        knn, _ = knn_feature(F, v)
        v["l_knn"] = np.where(np.isnan(knn), np.log1p(v["hist_rate"]), knn)
        feats.append("l_knn")
    levels = {c: sorted(v[c].astype(str).unique()) for c in CATS}
    X = frame(v, levels, feats)
    ly = np.log1p(v["units_per_month"].to_numpy(float))
    folds = v["fold"].to_numpy()
    learners = {"lgbm": (lgb_fit_staged, LGB_STOPS), "cat": (cat_fit_staged, CAT_STOPS)}
    oof = {n: np.zeros(len(v)) for n in ["lgbm", "cat", "blend_lgbm", "blend_cat"]}
    log = []
    for k in range(5):
        tr, ho = folds != k, folds == k
        dtr, dho = v[tr].reset_index(drop=True), v[ho].reset_index(drop=True)
        p, m1, m2 = fit_family(dtr, ly[tr], folds[tr], feats)
        blend_inner = p["inner_blend_log"]
        blend_ho = predict_family(p, m1, m2, dho)[0]["blend"]
        for name, (fit, stops) in learners.items():
            inner = {s: np.zeros(int(tr.sum())) for s in stops}
            ftr = folds[tr]
            for j in np.unique(ftr):
                itr, iho = ftr != j, ftr == j
                st = fit(X[tr][itr], ly[tr][itr], X[tr][iho], stops)
                for s in stops:
                    inner[s][iho] = st[s]
            best = min(stops, key=lambda s: mae(inner[s], ly[tr]))
            w = min(WEIGHTS, key=lambda w: mae(w * blend_inner + (1 - w) * inner[best], ly[tr]))
            pred_ho = fit(X[tr], ly[tr], X[ho], [best])[best]
            oof[name][ho] = np.expm1(np.clip(pred_ho, 0, None))
            oof["blend_" + name][ho] = np.expm1(np.clip(w * blend_ho + (1 - w) * pred_ho, 0, None))
            log.append({"fold": k, "model": name, "trees": best, "w_current_blend": float(w)})
            print(f"fold {k} {name}: trees={best} w_blend={w} ({time.time() - t0:.0f}s)", flush=True)
    for n, pr in oof.items():
        pd.DataFrame({"outlet_id": v["outlet_id"], "sku_id": v["sku_id"], "pred": pr}).to_csv(
            a.review / f"oof_pred_{n}{sfx}.csv", index=False)
        print(f"{n}{sfx}: error x {np.exp(np.mean(np.abs(np.log1p(pr) - ly))):.4f}")
    pd.DataFrame(log).to_csv(a.review / f"gbm_fold_params{sfx}.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
