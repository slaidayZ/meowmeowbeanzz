"""Прогноз стартера на val в формате oof.csv — эталон для проверки, что всё работает.

Стартер не учится на val, поэтому его прогноз честный для всех частей.
Должно получиться ошибка× ≈ 2,61.

  python team/common/starter_oof.py --data data --out starter_oof.csv
  python team/common/evaluate.py --data data --pred starter_oof.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HIST_END = pd.Timestamp("2026-11-29")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = a.data
    outlets = pd.read_csv(d / "outlets.csv")
    skus = pd.read_csv(d / "skus.csv")
    ship = pd.read_csv(d / "shipments.csv")
    val = pd.read_csv(d / "val_pairs.csv")

    ship = ship.drop_duplicates(["doc_id", "sku_id", "units", "doc_type"])
    sales = ship[(ship["doc_type"] == "отгрузка") & (ship["units"] > 0)]
    g = sales.groupby(["outlet_id", "sku_id"])
    st = pd.DataFrame({"first": g["date"].min(), "n_ship": g.size()})
    st["units"] = ship.groupby(["outlet_id", "sku_id"])["units"].sum().reindex(st.index).clip(lower=0)
    first = pd.to_datetime(st["first"])
    months = (HIST_END.year - first.dt.year) * 12 + (HIST_END.month - first.dt.month) + 1
    st["q"] = st["units"] / months.clip(lower=1)
    stocked = st[st["n_ship"] >= 2].reset_index()

    cat = dict(zip(outlets["outlet_id"], np.where(outlets["is_key_account"] == 1, "KA", outlets["type"])))
    stocked["category"] = stocked["outlet_id"].map(cat)
    rate = stocked.groupby(["sku_id", "category"])["q"].median().rename("rate").reset_index()
    sku_med = stocked.groupby("sku_id")["q"].median().rename("sku_median").reset_index()

    f = val[["outlet_id", "sku_id"]].copy()
    f["category"] = f["outlet_id"].map(cat)
    f = f.merge(rate, on=["sku_id", "category"], how="left").merge(sku_med, on="sku_id", how="left")
    f["pred"] = f["rate"].fillna(f["sku_median"]).fillna(0)
    f[["outlet_id", "sku_id", "pred"]].to_csv(a.out, index=False)
    print("записано:", a.out, len(f))


if __name__ == "__main__":
    main()
