"""Candidate (experiment only): order rhythm = order frequency × batch size, per SKU and outlet format.

  python team/a/order_rhythm.py --data data
  -> team/a/review/oof_pred_order_rhythm.csv  (outlet_id,sku_id,pred)

History part (no val answers):
  order event   = one (outlet, sku, date) with cleaned is_sale units > 0
  freq          = orders per month counted from the pair's first order to the history end
                  (a month without an order is a gap between batches, not zero demand)
  batch         = median units per order
  format prior  = median freq and median batch of the SKU among outlets of the same format
                  that ordered it >= 2 times, shrunk to the SKU median over all formats
  outlet index  = how often / how large this outlet orders the SKUs of the same group,
                  relative to the format medians of those SKUs (log, shrunk to 0)
  rhythm        = freq_prior × exp(freq_index) × batch_prior × exp(batch_index)
Answer part: per fold k, a median (L1) regression on log1p(y) with log freq / log batch terms,
format and group, fitted only on the other four folds. Alpha is fixed in advance (no tuning on OOF).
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
from base_clean import HIST_END  # noqa: E402
from learners import Design, LADRidge  # noqa: E402
from solution import fold_of  # noqa: E402

PRIOR_N = 10.0   # pseudo-outlets for format → SKU shrinkage
INDEX_N = 3.0    # pseudo-SKUs for outlet index shrinkage
ALPHA = 1.0


def shrunk(df, val, n0):
    cell = df.groupby(["format", "sku_id"])[val].agg(["median", "count"])
    base = df.groupby("sku_id")[val].median()
    b = cell.index.get_level_values("sku_id").map(base).to_numpy()
    return ((cell["count"] * cell["median"] + n0 * b) / (cell["count"] + n0)), base


def rhythm_features(F: dict, pairs: pd.DataFrame) -> pd.DataFrame:
    s = F["ship"]
    sales = s[s["is_sale"]]
    ev = sales.groupby(["outlet_id", "sku_id", "date"], as_index=False)["units"].sum()
    p = ev.groupby(["outlet_id", "sku_id"]).agg(n=("date", "size"), first=("date", "min"), batch=("units", "median")).reset_index()
    months = ((HIST_END - pd.to_datetime(p["first"])).dt.days + 1) / fe.DAYS_PER_MONTH
    p["freq"] = p["n"] / months.clip(1.0, 12.0)
    o = F["outlets"][["outlet_id", "format"]]
    p = p.merge(o, on="outlet_id").merge(F["skus"][["sku_id", "group"]], on="sku_id")
    p["lf"], p["lb"] = np.log(p["freq"]), np.log(p["batch"])
    rep = p[p["n"] >= 2]
    lf_fs, lf_s = shrunk(rep, "lf", PRIOR_N)
    lb_fs, lb_s = shrunk(rep, "lb", PRIOR_N)
    # outlet index per group: deviation of its log freq / log batch from the format prior of each SKU
    p = p.join(lf_fs.rename("lf_prior"), on=["format", "sku_id"]).join(lb_fs.rename("lb_prior"), on=["format", "sku_id"])
    p["lf_prior"] = p["lf_prior"].fillna(p["sku_id"].map(lf_s))
    p["lb_prior"] = p["lb_prior"].fillna(p["sku_id"].map(lb_s))
    p["df"], p["db"] = p["lf"] - p["lf_prior"], p["lb"] - p["lb_prior"]
    g = p.groupby(["outlet_id", "group"]).agg(sf=("df", "sum"), sb=("db", "sum"), k=("df", "size")).reset_index()
    a = p.groupby("outlet_id").agg(af=("df", "sum"), ab=("db", "sum"), ak=("df", "size"))
    a["fi_all"], a["bi_all"] = a["af"] / (a["ak"] + INDEX_N), a["ab"] / (a["ak"] + INDEX_N)

    d = pairs.merge(o, on="outlet_id", how="left").merge(F["skus"][["sku_id", "group", "min_pack"]], on="sku_id", how="left")
    d = d.join(a[["fi_all", "bi_all"]], on="outlet_id").merge(g, on=["outlet_id", "group"], how="left")
    d[["fi_all", "bi_all"]] = d[["fi_all", "bi_all"]].fillna(0.0)
    d[["sf", "sb", "k"]] = d[["sf", "sb", "k"]].fillna(0.0)
    # group index shrinks to the outlet's overall index
    d["fi"] = (d["sf"] + INDEX_N * d["fi_all"]) / (d["k"] + INDEX_N)
    d["bi"] = (d["sb"] + INDEX_N * d["bi_all"]) / (d["k"] + INDEX_N)
    d = d.join(lf_fs.rename("lf_prior"), on=["format", "sku_id"]).join(lb_fs.rename("lb_prior"), on=["format", "sku_id"])
    d["lf_prior"] = d["lf_prior"].fillna(d["sku_id"].map(lf_s))
    d["lb_prior"] = d["lb_prior"].fillna(d["sku_id"].map(lb_s))
    d["l_freq"] = d["lf_prior"] + d["fi"]
    d["l_batch"] = d["lb_prior"] + d["bi"]
    d["l_pack"] = np.log(d["min_pack"])
    d["rhythm"] = np.exp(d["l_freq"] + d["l_batch"])
    d["l_rhythm"] = np.log1p(d["rhythm"])
    return d


NUM = ["l_rhythm", "l_freq", "l_batch", "fi", "bi", "l_pack"]
CAT = ["format", "group"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=HERE / "review" / "oof_pred_order_rhythm.csv")
    a = ap.parse_args()
    np.random.seed(42)
    F = fe.build(a.data)
    val = pd.read_csv(a.data / "val_pairs.csv", encoding="utf-8-sig", dtype={"outlet_id": str, "sku_id": str})
    val["fold"] = val["outlet_id"].map(fold_of)
    d = rhythm_features(F, val)
    ly = np.log1p(d["units_per_month"].to_numpy(float))
    folds = d["fold"].to_numpy()
    raw = np.log1p(d["rhythm"].to_numpy())
    pred = np.zeros(len(d))
    for k in range(5):
        tr, ho = folds != k, folds == k
        D = Design(NUM, CAT).fit(d[tr])
        m = LADRidge(ALPHA).fit(D.transform(d[tr]), ly[tr])
        pred[ho] = m.predict(D.transform(d[ho]))
    out = pd.DataFrame({"outlet_id": d["outlet_id"], "sku_id": d["sku_id"], "pred": np.expm1(np.clip(pred, 0, None))})
    out.to_csv(a.out, index=False)
    print("raw rhythm (no answers) error x:", round(float(np.exp(np.mean(np.abs(raw - ly)))), 3))
    print("written", a.out, len(out))


if __name__ == "__main__":
    main()
