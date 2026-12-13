"""Базовая общая очистка данных кейса. Консервативная: строки не удаляем, только флаги.

  python team/common/base_clean.py --data data --out data/processed

Пишет shipments_clean.csv и outlets_clean.csv, печатает отчёт со счётчиками.
В коде:  from base_clean import load_clean;  ship, outlets = load_clean("data")

Что делаем (подробности в CLEANING.md):
  is_dup      полный дубль строки (все 7 полей) — вторая и далее копии
  units_raw   исходные штуки;  units — исправленные
  qty_fixed   штуки исправлены по сумме (amount_kzt) и цене из skus.csv
  fix_method  x10 (лишняя цифра в конце); from_amount только с --fix-from-amount
  units_est   оценка штук по сумме для строк с 0/1/2 шт. (не подставляется в units по умолчанию)
  qty_suspect штуки/сумма не сходятся, но надёжно исправить нельзя — только флаг
  is_return   doc_type == возврат
  is_sale     отгрузка, не дубль, units > 0  (то, что считается продажей)
Детерминированно, только pandas/numpy, без сети.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HIST_END = pd.Timestamp("2026-11-29")
HIST_START = pd.Timestamp("2025-12-01")
MID_DISCOUNT = 0.965  # цена в накладной = 93..100% прайса, середина ~96,5%


def clean_shipments(ship: pd.DataFrame, skus: pd.DataFrame, fix_from_amount: bool = False) -> pd.DataFrame:
    s = ship.copy()
    s["units_raw"] = s["units"]
    s["is_dup"] = s.duplicated(["doc_id", "date", "outlet_id", "sku_id", "doc_type", "units", "amount_kzt"])
    s["is_return"] = s["doc_type"] == "возврат"
    p = skus.set_index("sku_id")
    price = s["sku_id"].map(p["price_kzt"]).to_numpy(float)
    pack = s["sku_id"].map(p["min_pack"]).to_numpy(float)
    u = s["units_raw"].to_numpy(float)
    amt = s["amount_kzt"].to_numpy(float)
    sg = np.where(amt < 0, -1.0, 1.0)  # знак берём из суммы: у возвратов она отрицательная

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(u != 0, amt / (u * price), np.nan)  # норма 0.93..1.0 (скидка до 7%)

    def ok(r):  # «сходится с ценой»
        return (r >= 0.92) & (r <= 1.01)

    new = u.copy()
    method = np.full(len(s), "", dtype=object)

    # 1. лишняя цифра в конце: штуки в ~10 раз больше, чем по сумме
    m10 = (u != 0) & (ratio < 0.5) & (ratio > 0)
    cand = np.sign(u) * (np.abs(u) // 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        r10 = amt / (cand * price)
    good = m10 & (cand != 0) & ok(r10) & (cand % pack == 0)
    new[good] = cand[good]
    method[good] = "x10"

    # 2. штуки 0/1/2 (не кратны упаковке), а по сумме много: восстановить по сумме
    msm = ~good & ((u == 0) | (ratio > 1.1)) & (amt != 0) & ((u == 0) | ((u % pack) != 0))
    est = sg * np.maximum(1, np.round(np.abs(amt) / (price * MID_DISCOUNT) / pack)) * pack
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = amt / (est * price)
    good2 = msm & ((r2 >= 0.90) & (r2 <= 1.05))
    # оценка по сумме всегда сохраняется в units_est; в units попадает только при fix_from_amount=True
    # (по умолчанию нет: на стартере это дало 2,615× против 2,609× — см. CLEANING.md)
    s["units_est"] = np.where(good2, est, np.nan)
    if fix_from_amount:
        new[good2] = est[good2]
        method[good2] = "from_amount"
    else:
        good2 = np.zeros(len(s), dtype=bool)

    s["units"] = new.astype(int)
    s["qty_fixed"] = good | good2
    s["fix_method"] = method
    with np.errstate(divide="ignore", invalid="ignore"):
        r_after = np.where(new != 0, amt / (new * price), np.nan)
    s["price_ratio"] = r_after.round(4)
    # не исправлено, но не сходится: нулевые штуки, сумма/цена вне нормы
    s["qty_suspect"] = ~s["qty_fixed"] & ((new == 0) | ~ok(r_after))
    s["qty_suspect"] |= s["units_est"].notna() & ~s["qty_fixed"]
    s["is_sale"] = (s["doc_type"] == "отгрузка") & (s["units"] > 0) & ~s["is_dup"]
    # очень крупные отгрузки (>= 99.9-й процентиль по товару среди продаж): не ошибка, а предупреждение
    thr = s[s["is_sale"]].groupby("sku_id")["units"].quantile(0.999)
    s["is_big"] = s["is_sale"] & (s["units"] >= s["sku_id"].map(thr))
    s["month"] = s["date"].str[:7]
    s["out_of_history"] = (pd.to_datetime(s["date"]) > HIST_END) | (pd.to_datetime(s["date"]) < HIST_START)
    return s


def clean_outlets(outlets: pd.DataFrame, ship_clean: pd.DataFrame) -> pd.DataFrame:
    o = outlets.copy()
    o["area_missing"] = o["area_m2"].isna()
    o["checkouts_missing"] = o["checkouts"].isna()
    # opened_at заполнен только у новых точек (сент.–нояб. 2026), пусто = работает давно, это не пропуск
    o["is_new_outlet"] = o["opened_at"].notna()
    # заполнение медианой типа — отдельными колонками, исходные не трогаем
    o["area_m2_imp"] = o["area_m2"].fillna(o.groupby("type")["area_m2"].transform("median"))
    o["checkouts_imp"] = o["checkouts"].fillna(o.groupby("type")["checkouts"].transform("median"))
    first = ship_clean[~ship_clean["is_dup"]].groupby("outlet_id")["date"].min().rename("first_ship_date")
    return o.join(first, on="outlet_id")


def load_clean(data_dir, fix_from_amount: bool = False):
    """(shipments_clean, outlets_clean) из сырых файлов data_dir; ничего не пишет на диск."""
    d = Path(data_dir)
    skus = pd.read_csv(d / "skus.csv", encoding="utf-8-sig")
    ship = pd.read_csv(d / "shipments.csv", encoding="utf-8-sig")
    outlets = pd.read_csv(d / "outlets.csv", encoding="utf-8-sig")
    sc = clean_shipments(ship, skus, fix_from_amount)
    return sc, clean_outlets(outlets, sc)


def report(sc: pd.DataFrame, oc: pd.DataFrame, monthly: pd.DataFrame | None) -> None:
    n = len(sc)
    print(f"строк в shipments: {n}")
    print(f"  полных дублей (is_dup): {int(sc.is_dup.sum())}")
    print(f"  возвратов: {int(sc.is_return.sum())}; возвратов без прошлой отгрузки пары: {int(returns_without_ship(sc))}")
    print(f"  нулевых штук (raw): {int((sc.units_raw == 0).sum())}; после очистки: {int((sc.units == 0).sum())}")
    print(f"  исправлено штук (qty_fixed): {int(sc.qty_fixed.sum())}  {sc[sc.qty_fixed].fix_method.value_counts().to_dict()}")
    print(f"  строк с оценкой штук по сумме (units_est, не применено): {int(sc.units_est.notna().sum()) - int((sc.fix_method=='from_amount').sum())}")
    print(f"  подозрительных, не исправлено (qty_suspect): {int(sc.qty_suspect.sum())}")
    print(f"  крупных отгрузок (is_big): {int(sc.is_big.sum())}")
    print(f"  дат вне истории: {int(sc.out_of_history.sum())}")
    print(f"  продаж (is_sale): {int(sc.is_sale.sum())}; штук: raw-логика {int(sc.loc[(sc.doc_type=='отгрузка')&(sc.units_raw>0)&~sc.is_dup,'units_raw'].sum())} -> {int(sc.loc[sc.is_sale,'units'].sum())}")
    if monthly is not None:
        agg = sc.groupby(["month", "outlet_id", "sku_id"])[["units_raw", "amount_kzt"]].sum().reset_index()
        mm = monthly.merge(agg, on=["month", "outlet_id", "sku_id"], how="outer", indicator=True)
        same = ((mm.units == mm.units_raw) & (mm.amount_kzt_x == mm.amount_kzt_y)).mean()
        print(f"  shipments_monthly == сумма сырых shipments: строк {len(monthly)}, совпадает {same:.4f}, только в одном из файлов {int((mm._merge!='both').sum())}")
    print(f"outlets: {len(oc)}; без area_m2 {int(oc.area_missing.sum())}; без checkouts {int(oc.checkouts_missing.sum())}; новых (opened_at) {int(oc.is_new_outlet.sum())}")


def returns_without_ship(sc: pd.DataFrame) -> int:
    sh = sc[(sc.doc_type == "отгрузка") & ~sc.is_dup].groupby(["outlet_id", "sku_id"])["date"].min().rename("fs")
    r = sc[sc.is_return].join(sh, on=["outlet_id", "sku_id"])
    return int((r.fs.isna() | (r.date < r.fs)).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fix-from-amount", dest="fix_from_amount", action="store_true",
                    help="подставлять штуки, восстановленные по сумме, в units (по умолчанию только колонка units_est)")
    a = ap.parse_args()
    sc, oc = load_clean(a.data, a.fix_from_amount)
    a.out.mkdir(parents=True, exist_ok=True)
    cols = ["doc_id", "date", "month", "outlet_id", "sku_id", "doc_type", "units_raw", "units", "amount_kzt",
            "is_dup", "is_return", "is_sale", "qty_fixed", "fix_method", "qty_suspect", "units_est", "is_big", "price_ratio"]
    sc[cols].to_csv(a.out / "shipments_clean.csv", index=False, encoding="utf-8")
    oc.to_csv(a.out / "outlets_clean.csv", index=False, encoding="utf-8")
    monthly = pd.read_csv(a.data / "shipments_monthly.csv", encoding="utf-8-sig")
    report(sc, oc, monthly)
    print("записано:", a.out)


if __name__ == "__main__":
    main()
