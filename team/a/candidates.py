"""Experiment: two candidate models for new outlet × SKU pairs, compared with the current blend.

  python team/a/candidates.py --data data

Candidates (history signals use shipments only, never val answers):
  mf   matrix factorisation of log1p(units per active month) over the outlet × SKU table:
       x[o,s] ≈ mu[format(o), s] + b[o] + u[o]·v[s], fitted by ALS on observed (shipped) cells only.
       Empty cells are unknown, not zero. Rank and L2 chosen on 10% of held-out *history* cells.
  knn  similar outlets: neighbours of the same format that already ship the SKU, distance on the
       log capacity profile of the other SKUs (group capacity without that SKU) plus area/checkouts;
       prediction = distance-weighted median of the neighbours' log rate for the SKU.
For each candidate two OOF files are written:
  oof_pred_<c>.csv        candidate alone, calibrated by an L1 regression fitted on the other four folds
  oof_pred_blend_<c>.csv  current blend pipeline (solution.fit_family, nested tuning) + candidate feature
The main model, plan and interface are not touched.
Note: since the factorisation was adopted, fe.ALL_FEATURES already contains l_mf.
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
from factorization import choose_mf, mf_feature  # noqa: E402
from learners import Design, LADRidge  # noqa: E402
from solution import fit_family, fold_of, predict_family  # noqa: E402

SEED = 42


# factorisation lives in factorization.py (shared with solution.py)


# --------------------------------------------------------------------------- knn
def knn_feature(F, pairs, k=15):
    o = F["outlets"].set_index("outlet_id")
    grid = F["grid"].pivot(index="outlet_id", columns="group", values="raw_cap").reindex(o.index)
    pair = F["pair"][F["pair"]["n_ship"] >= 2][["outlet_id", "sku_id", "group", "rate_outlet"]]
    size = np.column_stack([np.log1p(o["area_m2_imp"]), np.log1p(o["checkouts_imp"])])
    size = (size - size.mean(0)) / size.std(0)
    logcap = np.log1p(grid.to_numpy())
    groups = list(grid.columns)
    pos = {oid: i for i, oid in enumerate(o.index)}
    fmt = o["format"].to_numpy()
    out = np.full(len(pairs), np.nan)
    n_nb = np.zeros(len(pairs))
    for s, idx in pairs.groupby("sku_id").groups.items():
        st = pair[pair["sku_id"] == s]
        if st.empty:
            continue
        g = groups.index(st["group"].iloc[0])
        nb_i = st["outlet_id"].map(pos).to_numpy()
        nb_rate = np.log1p(st["rate_outlet"].to_numpy())
        # neighbour profile without the SKU itself
        nb_prof = logcap[nb_i].copy()
        nb_prof[:, g] = np.log1p(np.maximum(grid.to_numpy()[nb_i, g] - st["rate_outlet"].to_numpy(), 0))
        nb_feat = np.hstack([nb_prof, 0.5 * size[nb_i]])
        nb_fmt = fmt[nb_i]
        for r in idx:
            q = pos[pairs.at[r, "outlet_id"]]
            same = nb_fmt == fmt[q]
            if same.sum() < 5:      # too few outlets of this format ship the SKU: fall back to all formats
                same = np.ones(len(nb_i), bool)
            qf = np.concatenate([logcap[q], 0.5 * size[q]])
            dist = np.sqrt(((nb_feat[same] - qf) ** 2).sum(1))
            order = np.argsort(dist)[:k]
            w = 1.0 / (dist[order] + 0.25)
            vals = nb_rate[same][order]
            srt = np.argsort(vals)
            cw = np.cumsum(w[srt]) / w.sum()
            out[pairs.index.get_loc(r)] = vals[srt][np.searchsorted(cw, 0.5)]
            n_nb[pairs.index.get_loc(r)] = same.sum()
    return out, n_nb


# --------------------------------------------------------------------------- evaluation helpers
def oof_alone(v, ly, folds, col):
    pred = np.zeros(len(v))
    for k in range(5):
        tr, ho = folds != k, folds == k
        D = Design([col], ["format", "group"]).fit(v[tr])
        m = LADRidge(1.0).fit(D.transform(v[tr]), ly[tr])
        pred[ho] = m.predict(D.transform(v[ho]))
    return np.expm1(np.clip(pred, 0, None))


def oof_blend(v, ly, folds, extra):
    pred = np.zeros(len(v))
    for k in range(5):
        tr, ho = folds != k, folds == k
        dtr, dho = v[tr].reset_index(drop=True), v[ho].reset_index(drop=True)
        p, m1, m2 = fit_family(dtr, ly[tr], folds[tr], list(dict.fromkeys(fe.ALL_FEATURES + extra)))
        pred[ho] = np.expm1(np.clip(predict_family(p, m1, m2, dho)[0]["blend"], 0, None))
        print(f"  fold {k}: alpha={p['alpha']} trees={p['trees']} w={p['w_capacity_share']}", flush=True)
    return pred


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
    ly = np.log1p(v["units_per_month"].to_numpy(float))
    folds = v["fold"].to_numpy()

    k, lam, grid = choose_mf(F)
    grid.to_csv(a.review / "mf_history_tuning.csv", index=False)
    v["l_mf"] = mf_feature(F, v, k, lam)
    knn, n_nb = knn_feature(F, v)
    v["l_knn"] = np.where(np.isnan(knn), np.log1p(v["hist_rate"]), knn)
    print(f"history features ready: mf rank={k} lambda={lam}; knn fallback={int(np.isnan(knn).sum())} "
          f"({time.time() - t0:.0f}s)", flush=True)
    for c in ("l_mf", "l_knn"):
        print(f"{c}: raw history-only error x = {np.exp(np.mean(np.abs(np.clip(v[c], 0, None) - ly))):.3f}")

    def save(name, pred):
        pd.DataFrame({"outlet_id": v["outlet_id"], "sku_id": v["sku_id"], "pred": pred}).to_csv(
            a.review / f"oof_pred_{name}.csv", index=False)

    save("mf", oof_alone(v, ly, folds, "l_mf"))
    save("knn", oof_alone(v, ly, folds, "l_knn"))
    print("blend + mf", flush=True)
    save("blend_mf", oof_blend(v, ly, folds, ["l_mf"]))
    print("blend + knn", flush=True)
    save("blend_knn", oof_blend(v, ly, folds, ["l_knn"]))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
