"""В · подготовка: темп пары (сезонно выровненный), профиль точки, ритм заказов.

Всё считается только по истории отгрузок (shipments, очищенные team/common/base_clean.py),
ответы val сюда не попадают.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from base_clean import load_clean  # noqa: E402

MONTHS = pd.period_range("2025-12", "2026-11", freq="M")
HIST_END = pd.Timestamp("2026-11-29")
TARGET_MONTHS = [1, 2]  # январь, февраль — по ним считается ответ
CENSOR_C = 0.5  # доля границы «партия / время» для пар с одной отгрузкой


def seasonal_index(sales: pd.DataFrame, first_m: pd.Series) -> pd.DataFrame:
    """Сезонный индекс месяца по группе товаров: только пары, которые стоят весь год
    (первая отгрузка в 2025-12), чтобы состав пар не менялся. Среднее по году = 1."""
    s = sales.join(first_m, on=["outlet_id", "sku_id"])
    s = s[s["fm"] == MONTHS[0]]
    m = s.groupby(["month", "group"])["units"].sum().unstack()
    m = m / m.mean()
    m.index = pd.PeriodIndex(m.index, freq="M")
    return m


def set_rate(keys: pd.DataFrame, mode: str = "mix", censor_c: float = CENSOR_C) -> pd.DataFrame:
    """Темп пары -> q (штук в месяц при сезоне янв–фев) и y_hist = ln(1+q).
    mode: tot = всё / всё время; sell = между первой и последней отгрузкой; mix = среднее двух.
    Пары с одной отгрузкой: censor_c * партия / прошедшее время."""
    multi = keys["multi"].to_numpy()
    if mode == "tot":
        r = keys["rate_tot"]
    elif mode == "sell":
        r = keys["rate_sell"]
    else:
        r = 0.5 * (keys["rate_sell"] + keys["rate_tot"])
    keys["rate"] = np.where(multi, r, censor_c * keys["rate_one"])
    keys["q"] = keys["rate"] * keys["tidx"]
    keys["y_hist"] = np.log1p(keys["q"].clip(lower=0))
    return keys


def build(data: Path) -> dict:
    ship, out = load_clean(data)
    skus = pd.read_csv(data / "skus.csv", encoding="utf-8-sig")
    val = pd.read_csv(data / "val_pairs.csv", encoding="utf-8-sig")
    test = pd.read_csv(data / "test_pairs.csv", encoding="utf-8-sig")
    sales = ship[ship["is_sale"]].merge(skus[["sku_id", "group"]], on="sku_id")
    sales = sales.assign(month=pd.PeriodIndex(sales["month"], freq="M"), date=pd.to_datetime(sales["date"]))

    first_m = sales.groupby(["outlet_id", "sku_id"])["date"].min().dt.to_period("M").rename("fm")
    sidx = seasonal_index(sales, first_m)
    target_idx = sidx.loc[[p for p in sidx.index if p.month in TARGET_MONTHS]].mean()  # по группе

    # --- темп пары. Отгрузки идут целыми упаковками при пополнении запаса, поэтому темп продаж
    # оцениваем «по сезонным дням»: штуки / сумма сезонного индекса по дням (индекс 1 = средний месяц).
    grp_of = skus.set_index("sku_id")["group"]
    pack_of = skus.set_index("sku_id")["min_pack"]
    day0 = MONTHS[0].start_time
    days = pd.date_range(day0, HIST_END + pd.Timedelta(days=1), freq="D")
    dper = days.to_period("M")
    groups = list(sidx.columns)
    W = np.vstack([sidx.reindex(dper)[g].to_numpy() / 30.44 for g in groups])  # [группа, день]
    CW = np.hstack([np.zeros((len(groups), 1)), np.cumsum(W, axis=1)])        # CW[g, d] = сумма до дня d
    gpos = {g: i for i, g in enumerate(groups)}

    s = sales.sort_values(["outlet_id", "sku_id", "date"])
    g = s.groupby(["outlet_id", "sku_id"])
    keys = g.agg(first_date=("date", "min"), last_date=("date", "max"), U=("units", "sum"),
                 n_ship=("units", "size"), u_first=("units", "first"), u_last=("units", "last")).reset_index()
    keys["group"] = keys["sku_id"].map(grp_of)
    keys["pack"] = keys["sku_id"].map(pack_of)
    keys["fm"] = keys["first_date"].dt.to_period("M")
    gi = keys["group"].map(gpos).to_numpy()
    d0 = (keys["first_date"] - day0).dt.days.to_numpy()
    d1 = (keys["last_date"] - day0).dt.days.to_numpy()
    dend = (HIST_END - day0).days + 1
    sd_all = CW[gi, dend] - CW[gi, d0]          # сезонных месяцев от первой отгрузки до конца истории
    sd_ship = CW[gi, d1] - CW[gi, d0]           # от первой до последней отгрузки
    keys["months_obs"] = sd_all
    multi = (keys["n_ship"] >= 2).to_numpy()
    # E_tot: всё отгруженное / всё время (верхняя оценка — часть последней партии ещё на полке)
    r_tot = keys["U"] / np.maximum(sd_all, 0.25)
    # E_sell: продано между первой и последней отгрузкой (пополняют, когда запас кончился)
    r_sell = (keys["U"] - keys["u_last"]) / np.maximum(sd_ship, 0.25)
    keys["rate_tot"] = r_tot
    keys["rate_sell"] = np.where(multi, r_sell, np.nan)
    keys["rate_one"] = keys["U"] / np.maximum(sd_all, 0.5)  # граница для пар с одной отгрузкой
    keys["multi"] = multi
    keys["tidx"] = keys["group"].map(target_idx)
    set_rate(keys)
    keys["dead"] = (~multi) & (sd_all >= 2.5)                  # одна партия и 2,5+ мес. без повтора
    keys["ship_gap"] = np.where(multi, (d1 - d0) / np.maximum(keys["n_ship"] - 1, 1), np.nan)
    keys["packs_per_ship"] = keys["U"] / keys["n_ship"] / keys["pack"]
    ret = ship[ship["is_return"]].groupby(["outlet_id", "sku_id"])["units"].sum().rename("ret_units")
    keys = keys.join(ret, on=["outlet_id", "sku_id"])
    keys["ret_units"] = keys["ret_units"].fillna(0)
    keys["w"] = np.clip(sd_all, 0.5, None)  # надёжность темпа: сколько месяцев наблюдали

    # --- профиль точки
    o = out.copy()
    o["first_ship_date"] = pd.to_datetime(o["first_ship_date"])
    o_first_m = o["first_ship_date"].dt.to_period("M")
    o["hist_months"] = [(MONTHS[-1] - p).n + 1 if pd.notna(p) else 0 for p in o_first_m]
    sku_price = skus.set_index("sku_id")["price_kzt"]
    kp = keys.assign(kzt=keys["q"] * keys["sku_id"].map(sku_price))
    tot = kp.groupby("outlet_id").agg(n_sku=("sku_id", "size"), q_tot=("q", "sum"), kzt_tot=("kzt", "sum"))
    o = o.join(tot, on="outlet_id")
    gsh = kp.pivot_table(index="outlet_id", columns="group", values="q", aggfunc="sum", fill_value=0)
    gsh = gsh.div(gsh.sum(axis=1), axis=0)
    gsh.columns = [f"sh_{c}" for c in gsh.columns]
    o = o.join(gsh, on="outlet_id")
    # ритм: медианный интервал между днями заказа, доля активных месяцев (месяцы с любой отгрузкой)
    days = sales.drop_duplicates(["outlet_id", "date"]).sort_values(["outlet_id", "date"])
    days["dt"] = days.groupby("outlet_id")["date"].diff().dt.days
    rh = days.groupby("outlet_id").agg(order_gap=("dt", "median"), n_orders=("date", "size"))
    am = sales.groupby("outlet_id")["month"].nunique().rename("active_months")
    o = o.join(rh, on="outlet_id").join(am, on="outlet_id")
    o["active_share"] = o["active_months"] / o["hist_months"].clip(lower=1)
    o["orders_per_month"] = o["n_orders"] / o["hist_months"].clip(lower=1)
    o["log_area"] = np.log1p(o["area_m2_imp"])
    o["log_qtot"] = np.log1p(o["q_tot"])
    o["log_kzt"] = np.log1p(o["kzt_tot"])
    o["seg"] = np.where(o["is_key_account"] == 1, "KA", o["type"])
    return {"keys": keys, "out": o, "skus": skus, "val": val, "test": test, "sidx": sidx,
            "target_idx": target_idx, "sales": sales, "ship": ship}
