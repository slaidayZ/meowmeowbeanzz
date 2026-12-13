"""Experiment: factorisation machine (FM) with outlet/SKU features, and a hierarchical residual correction.

  python team/a/candidates2.py --data data [--only fm_hist,fm_sel,hier]

Candidates (OOF on the five shared outlet folds, written to team/a/review/oof_pred_<name>.csv):
  fm_hist        FM on the shipment history only (no val answers): latent factors of outlet and SKU plus
                 side features (format, group, district, rep, locality, format×SKU, size, group capacity
                 without the SKU itself). Target log1p(units per active month). Calibrated per fold by L1
                 regression with format and group fitted on the other four folds.
  blend_fm_hist  current blend (solution.fit_family, nested tuning) + l_fm_hist feature.
  fm_sel         FM on history cells + val answers of the four training folds, with a "new placement" flag
                 and its interactions with format, group and SKU: learns the selection bias between pairs
                 already stocked and new placements. Holdout pairs are predicted with the flag on.
  blend_fm_sel   current blend + l_fm_sel; for training rows the feature is itself out-of-fold (inner FMs
                 trained without that inner fold's answers), for the holdout it comes from the FM trained on
                 all four training folds — no answer of a row ever reaches its own feature.
  blend_hier     current blend + empirical-Bayes correction of its residuals: group×format, then
                 SKU×format, each shrunk to the level above. Residuals are inner-OOF on the training folds.
FM hyper-parameters are fixed in advance (not tuned on val OOF). Seed 42. The main model is not touched.

With --knn every candidate also gets the KNN similar-outlets feature l_knn (candidates.knn_feature, history only)
and is saved with the suffix _knn; --only base adds blend12_knn = current blend (Смесь 1+2) + l_knn.
Standalone FM+KNN models are an L1 calibration on both features fitted on the other four folds.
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
from learners import Design, LADRidge  # noqa: E402
from solution import fit_family, fold_of, predict_family  # noqa: E402
from candidates import knn_feature  # noqa: E402

SEED = 42
FM_K, FM_EPOCHS, FM_LR, FM_BATCH, FM_L2, FM_DELTA, VAL_WEIGHT = 8, 12, 0.01, 512, 1e-5, 0.5, 5.0
CAT_FIELDS = ["outlet_id", "sku_id", "format", "group", "district", "rep_id", "locality", "fmt_sku"]
NEW_FIELDS = ["new", "new_format", "new_group", "new_sku"]
NUM_FIELDS = ["l_area", "l_chk", "l_gcap", "l_tcap", "is_new_outlet"]


# --------------------------------------------------------------------------- FM data
def fm_rows(F, pairs: pd.DataFrame, y_log: np.ndarray, new_flag: int, history: bool) -> pd.DataFrame:
    o = F["outlets"][["outlet_id", "format", "district", "rep_id", "locality", "area_m2_imp", "checkouts_imp", "is_new_outlet"]]
    d = pairs[["outlet_id", "sku_id"]].copy()
    d["y"] = y_log
    d = d.merge(o, on="outlet_id", how="left").merge(F["skus"][["sku_id", "group"]], on="sku_id", how="left")
    g = F["grid"][["outlet_id", "group", "raw_cap"]]
    d = d.merge(g, on=["outlet_id", "group"], how="left")
    tot = F["grid"].groupby("outlet_id")["raw_cap"].sum().rename("tcap")
    d = d.join(tot, on="outlet_id")
    own = np.expm1(y_log) if history else 0.0      # history cell: its own rate is inside the group capacity
    d["l_gcap"] = np.log1p(np.maximum(d["raw_cap"] - own, 0))
    d["l_tcap"] = np.log1p(np.maximum(d["tcap"] - own, 0))
    d["l_area"] = np.log1p(d["area_m2_imp"])
    d["l_chk"] = np.log1p(d["checkouts_imp"])
    d["is_new_outlet"] = d["is_new_outlet"].astype(float)
    d["fmt_sku"] = d["format"] + "|" + d["sku_id"]
    d["new"] = "1" if new_flag else "-"
    d["new_format"] = d["format"] if new_flag else "-"
    d["new_group"] = d["group"] if new_flag else "-"
    d["new_sku"] = d["sku_id"] if new_flag else "-"
    d["w"] = VAL_WEIGHT if new_flag else 1.0
    return d


class FMEncoder:
    def fit(self, d):
        self.vocab, off = {}, 0
        for f in CAT_FIELDS + NEW_FIELDS:
            levels = sorted(set(d[f].astype(str)) - {"-"})
            self.vocab[f] = {lv: off + i for i, lv in enumerate(levels)}
            off += len(levels)
        self.num_idx = {f: off + i for i, f in enumerate(NUM_FIELDS)}
        self.n = off + len(NUM_FIELDS) + 1           # last index = padding (value 0)
        self.mu = d[NUM_FIELDS].mean().to_numpy()
        self.sd = d[NUM_FIELDS].std().to_numpy() + 1e-9
        return self

    def transform(self, d):
        idx, val = [], []
        for f in CAT_FIELDS + NEW_FIELDS:
            m = d[f].astype(str).map(self.vocab[f])
            idx.append(m.fillna(self.n - 1).to_numpy(int))
            val.append(m.notna().to_numpy(float))
        z = (d[NUM_FIELDS].to_numpy(float) - self.mu) / self.sd
        for j, f in enumerate(NUM_FIELDS):
            idx.append(np.full(len(d), self.num_idx[f]))
            val.append(z[:, j])
        return np.stack(idx, 1), np.stack(val, 1)


class FM:
    """Second-order factorisation machine, Huber loss on log1p, Adam, numpy."""

    def fit(self, idx, val, y, w, n_feat, seed=SEED):
        rng = np.random.default_rng(seed)
        self.w0 = float(np.median(y))
        self.w = np.zeros(n_feat)
        self.V = 0.01 * rng.standard_normal((n_feat, FM_K))
        params = [self.w, self.V]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        n = len(y)
        for _ in range(FM_EPOCHS):
            order = rng.permutation(n)
            for b in range(0, n, FM_BATCH):
                rows = order[b:b + FM_BATCH]
                I, X = idx[rows], val[rows]
                emb = self.V[I] * X[..., None]
                S = emb.sum(1)
                pred = self.w0 + (self.w[I] * X).sum(1) + 0.5 * (S ** 2 - (emb ** 2).sum(1)).sum(1)
                r = pred - y[rows]
                g = np.clip(r, -FM_DELTA, FM_DELTA) * w[rows] / w[rows].sum()
                self.w0 -= FM_LR * g.sum()
                gw = np.zeros(n_feat)
                np.add.at(gw, I.ravel(), (g[:, None] * X).ravel())
                gV = np.zeros_like(self.V)
                local = g[:, None, None] * X[..., None] * (S[:, None, :] - emb)
                np.add.at(gV, I.ravel(), local.reshape(-1, FM_K))
                gV += FM_L2 * self.V
                t += 1
                for p, gr, mm, vv in zip(params, (gw, gV), m, v):
                    mm *= 0.9
                    mm += 0.1 * gr
                    vv *= 0.999
                    vv += 0.001 * gr ** 2
                    p -= FM_LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        return self

    def predict(self, idx, val):
        emb = self.V[idx] * val[..., None]
        S = emb.sum(1)
        return self.w0 + (self.w[idx] * val).sum(1) + 0.5 * (S ** 2 - (emb ** 2).sum(1)).sum(1)


def train_fm(hist_rows: pd.DataFrame, val_rows: pd.DataFrame | None):
    d = hist_rows if val_rows is None else pd.concat([hist_rows, val_rows], ignore_index=True)
    enc = FMEncoder().fit(d)
    I, X = enc.transform(d)
    fm = FM().fit(I, X, d["y"].to_numpy(float), d["w"].to_numpy(float), enc.n)
    return enc, fm


def fm_predict(enc, fm, rows):
    I, X = enc.transform(rows)
    return fm.predict(I, X)


# --------------------------------------------------------------------------- helpers
def calibrate_alone(v, ly, folds, cols, feat_by_fold=None):
    pred = np.zeros(len(v))
    cols = [cols] if isinstance(cols, str) else list(cols)
    for k in range(5):
        tr, ho = folds != k, folds == k
        if feat_by_fold is not None:      # fold-specific out-of-fold feature (fm_sel)
            v = v.copy()
            v[cols[0]] = feat_by_fold[k]
        D = Design(cols, ["format", "group"]).fit(v[tr])
        pred[ho] = LADRidge(1.0).fit(D.transform(v[tr]), ly[tr]).predict(D.transform(v[ho]))
    return np.expm1(np.clip(pred, 0, None))


def hier_effects(df, resid, n_gf=30.0, n_sf=30.0):
    """Empirical-Bayes residual effects: group×format, then SKU×format on what remains."""
    t = df[["group", "format", "sku_id"]].copy()
    t["r"] = resid
    gf = t.groupby(["group", "format"])["r"].agg(["sum", "count"])
    gf_eff = (gf["sum"] / (gf["count"] + n_gf)).rename("e_gf")
    t = t.join(gf_eff, on=["group", "format"])
    t["r2"] = t["r"] - t["e_gf"]
    sf = t.groupby(["sku_id", "format"])["r2"].agg(["sum", "count"])
    sf_eff = (sf["sum"] / (sf["count"] + n_sf)).rename("e_sf")
    return gf_eff, sf_eff


def apply_hier(df, gf_eff, sf_eff):
    e = np.array(df.join(gf_eff, on=["group", "format"])["e_gf"].fillna(0).to_numpy(), dtype=float)
    e += df.join(sf_eff, on=["sku_id", "format"])["e_sf"].fillna(0).to_numpy()
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--review", type=Path, default=HERE / "review")
    ap.add_argument("--only", default="fm_hist,fm_sel,hier")
    ap.add_argument("--knn", action="store_true")
    a = ap.parse_args()
    sfx = "_knn" if a.knn else ""
    knn_cols = ["l_knn"] if a.knn else []
    todo = set(a.only.split(","))
    np.random.seed(SEED)
    t0 = time.time()
    F = fe.build(a.data)
    val = pd.read_csv(a.data / "val_pairs.csv", encoding="utf-8-sig", dtype={"outlet_id": str, "sku_id": str})
    val["fold"] = val["outlet_id"].map(fold_of)
    v = fe.add_model_columns(fe.pair_frame(F, val))
    k_mf, lam_mf, _ = choose_mf(F)
    v["l_mf"] = HistoryMF().fit(F, k_mf, lam_mf).predict(v)
    ly = np.log1p(v["units_per_month"].to_numpy(float))
    folds = v["fold"].to_numpy()
    if a.knn:
        knn, _ = knn_feature(F, v)
        v["l_knn"] = np.where(np.isnan(knn), np.log1p(v["hist_rate"]), knn)
    hp = F["pair"][["outlet_id", "sku_id", "rate_outlet"]]
    hist_rows = fm_rows(F, hp, np.log1p(hp["rate_outlet"].to_numpy()), 0, history=True)
    query_rows = fm_rows(F, v, np.zeros(len(v)), 1, history=False)   # y unused for prediction
    print(f"ready: {len(hist_rows)} history cells, {len(v)} val pairs ({time.time() - t0:.0f}s)", flush=True)

    def save(name, pred):
        pd.DataFrame({"outlet_id": v["outlet_id"], "sku_id": v["sku_id"], "pred": pred}).to_csv(
            a.review / f"oof_pred_{name}{sfx}.csv", index=False)
        e = np.exp(np.mean(np.abs(np.log1p(pred) - ly)))
        print(f"{name}{sfx}: error x {e:.4f} ({time.time() - t0:.0f}s)", flush=True)

    def blend_with(extra_cols, feat_by_fold=None):
        pred = np.zeros(len(v))
        for k in range(5):
            tr, ho = folds != k, folds == k
            vv = v.copy()
            if feat_by_fold is not None:
                vv[extra_cols[0]] = feat_by_fold[k]
            dtr, dho = vv[tr].reset_index(drop=True), vv[ho].reset_index(drop=True)
            p, m1, m2 = fit_family(dtr, ly[tr], folds[tr], list(dict.fromkeys(fe.ALL_FEATURES + extra_cols + knn_cols)))
            pred[ho] = np.expm1(np.clip(predict_family(p, m1, m2, dho)[0]["blend"], 0, None))
        return pred

    if "base" in todo and a.knn:
        save("mf", calibrate_alone(v, ly, folds, ["l_mf", "l_knn"]))
        save("blend12", blend_with([]))

    if "fm_hist" in todo:
        enc, fm = train_fm(hist_rows, None)
        hq = query_rows.copy()
        for c in NEW_FIELDS:
            hq[c] = "-"                     # history-only FM has no new-placement fields
        v["l_fm_hist"] = fm_predict(enc, fm, hq)
        print(f"fm_hist raw history-only error x {np.exp(np.mean(np.abs(np.clip(v['l_fm_hist'], 0, None) - ly))):.4f}", flush=True)
        save("fm_hist", calibrate_alone(v, ly, folds, ["l_fm_hist"] + knn_cols))
        save("blend_fm_hist", blend_with(["l_fm_hist"]))

    if "fm_sel" in todo:
        alone = np.zeros(len(v))
        feat_by_fold = {}
        for k in range(5):
            tr = folds != k
            val_rows = fm_rows(F, v[tr], ly[tr], 1, history=False)
            enc, fm = train_fm(hist_rows, val_rows)
            feat = np.zeros(len(v))
            feat[~tr] = fm_predict(enc, fm, query_rows[~tr])
            alone[~tr] = feat[~tr]
            # inner out-of-fold feature for the training rows of this outer fold
            for j in np.unique(folds[tr]):
                inner_tr = tr & (folds != j)
                inner_ho = folds == j
                enc_i, fm_i = train_fm(hist_rows, fm_rows(F, v[inner_tr], ly[inner_tr], 1, history=False))
                feat[inner_ho] = fm_predict(enc_i, fm_i, query_rows[inner_ho])
            feat_by_fold[k] = feat
            print(f"  fm_sel fold {k} done ({time.time() - t0:.0f}s)", flush=True)
        if a.knn:
            v["l_fm_sel"] = 0.0
            save("fm_sel", calibrate_alone(v, ly, folds, ["l_fm_sel", "l_knn"], feat_by_fold))
        else:
            save("fm_sel", np.expm1(np.clip(alone, 0, None)))
        save("blend_fm_sel", blend_with(["l_fm_sel"], feat_by_fold))

    if "hier" in todo:
        pred = np.zeros(len(v))
        for k in range(5):
            tr, ho = folds != k, folds == k
            dtr, dho = v[tr].reset_index(drop=True), v[ho].reset_index(drop=True)
            p, m1, m2 = fit_family(dtr, ly[tr], folds[tr], fe.ALL_FEATURES + knn_cols)
            resid = ly[tr] - p["inner_blend_log"]            # inner out-of-fold residuals of the blend
            gf, sf = hier_effects(dtr, resid)
            base = predict_family(p, m1, m2, dho)[0]["blend"]
            pred[ho] = np.expm1(np.clip(base + apply_hier(dho, gf, sf), 0, None))
        save("blend_hier", pred)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
