"""Checks behind method.md: number of categories, category portraits, selection bias, simple rules.

  python team/a/method_checks.py --data data

Needs a finished solution.py run (review/all_pairs_pred.csv, review/oof_pred_blend.csv, review/oof_pred_starter_clean.csv).
Writes review/category_check.csv, category_portrait.csv, selection_bias.csv, simple_rules.csv.

S2 cannot be computed locally (the true potential of all pairs is known only to the data generator), so two proxies:
  proxy_pred  category median of OUR predicted potential over the category's outlets (val and test pairs excluded),
              error against the val answer — the S2 formula with our prediction standing in for the potential;
  proxy_val   leave-one-out median of the other val answers of the same SKU and category (falls back to the SKU
              median below 3 pairs) — uses only real answers, noisier with more categories.
Val pairs are placed in categories by their out-of-fold prediction against the per-SKU quantile edges of all outlets,
so no answer of a pair decides its own category.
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

STR = {"outlet_id": str, "sku_id": str, "rep_id": str}


def err(p, y):
    return float(np.exp(np.mean(np.abs(np.log1p(p) - np.log1p(y)))))


def edges_by_sku(allp: pd.DataFrame, k: int) -> dict:
    q = np.linspace(0, 1, k + 1)[1:-1]
    return {s: np.quantile(g["pred"], q) for s, g in allp[~allp["ka"]].groupby("sku_id")}


def assign(df: pd.DataFrame, edges: dict, pred_col: str) -> pd.Series:
    c = [f"C{int(np.searchsorted(edges[s], p, side='right')) + 1}" for s, p in zip(df["sku_id"], df[pred_col])]
    return pd.Series(np.where(df["ka"], "KA", c), index=df.index)


def proxies(allp, v, cat_all, cat_val):
    a = allp.assign(category=cat_all)
    pool = a[~a["is_test"] & ~a["is_val"]]
    med = pool.groupby(["sku_id", "category"])["pred"].median()
    sku_med = pool.groupby("sku_id")["pred"].median()
    vv = v.assign(category=cat_val.to_numpy())
    p_pred = [med.get((s, c), sku_med[s]) for s, c in zip(vv["sku_id"], vv["category"])]
    y = vv["units_per_month"].to_numpy(float)
    sk, cc = vv["sku_id"].to_numpy(), vv["category"].to_numpy()
    p_val = np.empty(len(vv))
    for i in range(len(vv)):
        m = (sk == sk[i]) & (cc == cc[i])
        m[i] = False
        if m.sum() < 3:
            m = sk == sk[i]
            m[i] = False
        p_val[i] = np.median(y[m])
    return err(np.array(p_pred), y), err(p_val, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--review", type=Path, default=HERE / "review")
    a = ap.parse_args()
    R, D = a.review, a.data
    outlets = pd.read_csv(D / "outlets.csv", dtype=STR)
    skus = pd.read_csv(D / "skus.csv", dtype=STR)
    test = pd.read_csv(D / "test_pairs.csv", dtype=STR)
    val = pd.read_csv(D / "val_pairs.csv", dtype=STR)
    allp = pd.read_csv(R / "all_pairs_pred.csv", dtype=STR)
    allp["pred"] = allp["pred"].astype(float)
    allp = allp.merge(outlets[["outlet_id", "type", "is_key_account"]], on="outlet_id")
    allp["ka"] = allp["is_key_account"] == "1"
    key = lambda d: d["outlet_id"] + "|" + d["sku_id"]  # noqa: E731
    allp["is_test"] = key(allp).isin(set(key(test)))
    allp["is_val"] = key(allp).isin(set(key(val)))
    v = val.merge(pd.read_csv(R / "oof_pred_blend.csv", dtype=STR), on=["outlet_id", "sku_id"])
    v["pred"] = v["pred"].astype(float)
    v["units_per_month"] = v["units_per_month"].astype(float)
    v = v.merge(outlets[["outlet_id", "type", "is_key_account"]], on="outlet_id")
    v["ka"] = v["is_key_account"] == "1"

    # ---- number of categories
    rows = []
    for k in (1, 2, 3, 4, 5, 6):
        e = edges_by_sku(allp, k)
        pp, pv = proxies(allp, v, assign(allp, e, "pred"), assign(v, e, "pred"))
        rows.append({"категории": f"{k} квантил{'ь' if k == 1 else 'я' if k < 5 else 'ей'} прогноза + KA",
                     "k": k, "S2-прокси по прогнозу ×": pp, "S2-прокси по ответам val ×": pv})
    by_type = lambda d: np.where(d["ka"], "KA", d["type"])  # noqa: E731
    pp, pv = proxies(allp, v, pd.Series(by_type(allp), index=allp.index), pd.Series(by_type(v), index=v.index))
    rows.append({"категории": "тип точки (как в стартере)", "k": 0, "S2-прокси по прогнозу ×": pp, "S2-прокси по ответам val ×": pv})
    pd.DataFrame(rows).round(4).to_csv(R / "category_check.csv", index=False, encoding="utf-8")

    # ---- portrait of the categories for one SKU (the one with the most val pairs)
    sku = v["sku_id"].value_counts().idxmax()
    g = allp[allp["sku_id"] == sku].merge(outlets[["outlet_id", "area_m2", "checkouts"]], on="outlet_id")
    port = []
    for c, h in g.groupby("category"):
        mid = h.iloc[(h["pred"] - h["pred"].median()).abs().argsort().iloc[0]]
        port.append({"товар": f"{sku} {skus.set_index('sku_id').at[sku, 'name']}", "категория": c, "точек": len(h),
                     "прогноз от": h["pred"].min(), "прогноз до": h["pred"].max(), "медиана прогноза": h["pred"].median(),
                     "главные типы": ", ".join(f"{t} {100 * n / len(h):.0f}%" for t, n in h["type"].value_counts().head(3).items()),
                     "точка-пример": f"{mid['outlet_id']} ({mid['type']}, {mid['area_m2']} м², касс {mid['checkouts']})",
                     "прогноз примера": mid["pred"]})
    pd.DataFrame(port).round(2).to_csv(R / "category_portrait.csv", index=False, encoding="utf-8")

    # ---- selection bias: history of stocked pairs vs answers of new placements
    F = fe.build(D)
    pair = F["pair"] if "format" in F["pair"] else F["pair"].merge(F["outlets"][["outlet_id", "format"]], on="outlet_id")
    hist_med = pair[pair["n_ship"] >= 2].groupby(["format", "sku_id"])["rate_outlet"].median().rename("hist_med")
    vb = v.merge(F["outlets"][["outlet_id", "format"]], on="outlet_id").join(hist_med, on=["format", "sku_id"])
    vb = vb.merge(skus[["sku_id", "group"]], on="sku_id")
    vb = vb[vb["hist_med"].notna()]
    sb = [{"срез": "все", "n": len(vb), "медиана факт/история": float((vb["units_per_month"] / vb["hist_med"]).median()),
           "сумма факт / сумма истории": float(vb["units_per_month"].sum() / vb["hist_med"].sum())}]
    for grp, h in vb.groupby("group"):
        sb.append({"срез": grp, "n": len(h), "медиана факт/история": float((h["units_per_month"] / h["hist_med"]).median()),
                   "сумма факт / сумма истории": float(h["units_per_month"].sum() / h["hist_med"].sum())})
    pd.DataFrame(sb).round(3).to_csv(R / "selection_bias.csv", index=False, encoding="utf-8")

    # ---- simple rules vs the model
    y = vb["units_per_month"].to_numpy(float)
    ratio = float(np.median(vb["units_per_month"] / vb["hist_med"]))
    st = val.merge(pd.read_csv(R / "oof_pred_starter_clean.csv", dtype=STR), on=["outlet_id", "sku_id"])
    simple = [
        {"правило": "стартер после очистки (медиана по типу точки)", "ошибка×": err(st["pred"].astype(float), st["units_per_month"].astype(float))},
        {"правило": "медиана истории того же SKU в точках того же формата", "ошибка×": err(vb["hist_med"].to_numpy(), y)},
        {"правило": f"то же × {ratio:.2f} (поправка на перекос выбора, подобрана на val — оптимистично)",
         "ошибка×": err(ratio * vb["hist_med"].to_numpy(), y)},
        {"правило": "наша смесь (OOF) на тех же парах", "ошибка×": err(vb["pred"].to_numpy(), y)},
    ]
    pd.DataFrame(simple).round(4).to_csv(R / "simple_rules.csv", index=False, encoding="utf-8")
    # ---- error by segment for the four finalist models and the starter (method.md, point 4)
    fin = {"starter_clean": "Стартер после очистки", "blend": "Смесь 1+2", "capacity_share": "Ёмкость × доля",
           "blend_fm_hist": "Смесь + FM по истории", "blend_hier": "Смесь + иерархия"}
    seg = val.merge(outlets[["outlet_id", "type", "opened_at"]], on="outlet_id").merge(skus[["sku_id", "group"]], on="sku_id")
    seg["y"] = seg["units_per_month"].astype(float)
    seg["новая точка"] = np.where(seg["outlet_id"].isin(set(F["outlets"].loc[F["outlets"]["is_new_outlet"].astype(bool), "outlet_id"])),
                                  "новая точка", "работает >3 мес.")
    fin = {m: lab for m, lab in fin.items() if (R / f"oof_pred_{m}.csv").exists()}   # candidates may not be run
    for m in fin:
        seg[m] = seg[["outlet_id", "sku_id"]].merge(pd.read_csv(R / f"oof_pred_{m}.csv", dtype=STR), how="left")["pred"].astype(float).to_numpy()
    out = []
    for cut, col in (("все", None), ("товарная группа", "group"), ("тип точки", "type"), ("новая точка", "новая точка")):
        groups = [("все", seg)] if col is None else list(seg.groupby(col))
        for key_, h in groups:
            out.append({"срез": cut, "значение": key_, "n": len(h), **{lab: err(h[m], h["y"]) for m, lab in fin.items()}})
    pd.DataFrame(out).round(3).to_csv(R / "finalists_segments.csv", index=False, encoding="utf-8")

    for f in ("finalists_segments", "category_check", "category_portrait", "selection_bias", "simple_rules"):
        print(f"\n== {f}\n" + pd.read_csv(R / f"{f}.csv").to_string(index=False))


if __name__ == "__main__":
    main()
