"""Прогноз стартера (логика starter_oof.py) на очищенных данных.

  python team/common/starter_clean.py --data data --out team/processed/starter_clean_oof.csv [--mode full|dedup|x10|amount]
  python team/common/evaluate.py --data data --pred team/processed/starter_clean_oof.csv
mode: full — очищенные units (по умолчанию); dedup — только дубли, как у стартера на сырых;
      amount — плюс оценка по сумме для строк 0/1/2 шт. (проверка, не рекомендуется).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_clean import HIST_END, load_clean  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", default="full", choices=["full", "dedup", "amount"])
    a = p.parse_args()
    ship, outlets = load_clean(a.data)  # units_est — оценка по сумме, в units не применена
    val = pd.read_csv(a.data / "val_pairs.csv", encoding="utf-8-sig")
    ship = ship[~ship["is_dup"]].copy()
    ship["u"] = ship["units_raw"] if a.mode == "dedup" else ship["units"]  # full = x10-исправления
    if a.mode == "amount":
        ship["u"] = ship["units_est"].fillna(ship["units"])
    sales = ship[(ship["doc_type"] == "отгрузка") & (ship["u"] > 0)]
    g = sales.groupby(["outlet_id", "sku_id"])
    st = pd.DataFrame({"first": g["date"].min(), "n_ship": g.size()})
    st["units"] = ship.groupby(["outlet_id", "sku_id"])["u"].sum().reindex(st.index).clip(lower=0)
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
    a.out.parent.mkdir(parents=True, exist_ok=True)
    f[["outlet_id", "sku_id", "pred"]].to_csv(a.out, index=False)
    print("записано:", a.out, len(f))


if __name__ == "__main__":
    main()
