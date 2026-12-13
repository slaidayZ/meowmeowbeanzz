"""Team A feature layer: data audit, outlet capacity, SKU shares (no val labels used here).

Everything in this module is computed from the cleaned shipment history only
(team/common/base_clean.load_clean) plus outlet/SKU reference tables. Labels from
val_pairs are never read here, so these features are safe to use in every OOF fold.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "team" / "common"))
from base_clean import HIST_END, load_clean  # noqa: E402

DAYS_PER_MONTH = 30.44
GROUP_PRIOR_N = 3.0      # pseudo-SKUs used to shrink a group's capacity to the format norm
SHARE_PRIOR_N = 20.0     # pseudo-outlets used to shrink an SKU share to the group/format median
INDEX_PRIOR_N = 4.0      # pseudo-SKUs used to shrink an outlet strength index to 0 (= format norm)


def fmt_of(outlets: pd.DataFrame) -> pd.Series:
    """Format = outlet type, but key accounts (chains) get their own profile."""
    return pd.Series(np.where(outlets["is_key_account"].fillna(0).astype(int) == 1, "сеть (KA)", outlets["type"].astype(str)),
                     index=outlets.index)


def audit(ship: pd.DataFrame, outlets: pd.DataFrame, skus: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Count data anomalies. Raw CSVs are read, never rewritten."""
    val = pd.read_csv(data_dir / "val_pairs.csv", encoding="utf-8-sig", dtype={"outlet_id": str, "sku_id": str})
    test = pd.read_csv(data_dir / "test_pairs.csv", encoding="utf-8-sig", dtype={"outlet_id": str, "sku_id": str})
    pack = ship["sku_id"].map(skus.set_index("sku_id")["min_pack"])
    sales = ship[ship["is_sale"]]
    not_mult = sales["units"] % sales["sku_id"].map(skus.set_index("sku_id")["min_pack"]) != 0
    rows = [
        ("Строк в shipments.csv", len(ship), "исходные строки сохранены"),
        ("Полные дубли строки (is_dup)", int(ship["is_dup"].sum()), "исключены из продаж, строки не удалены"),
        ("Возвраты (doc_type=возврат)", int(ship["is_return"].sum()), "не считаются продажами"),
        ("Исправлено x10 (лишняя цифра в штуках)", int(ship["qty_fixed"].sum()), "units//10 сходится с суммой и ценой и кратно min_pack; исходное в units_raw"),
        ("Подозрительные штуки, не исправлены (qty_suspect)", int(ship["qty_suspect"].sum()), "только флаг, без догадок"),
        ("  из них отгрузки с 0 шт. и суммой > 0", int(((ship["units_raw"] == 0) & (ship["amount_kzt"] > 0)).sum()), "не входят в продажи"),
        ("  из них 1–2 шт. при большой сумме", int((ship["units_raw"].isin([1, 2]) & ship["qty_suspect"]).sum()), "не входят в ёмкость как есть: оставлены units"),
        ("Продажи, не кратные min_pack после очистки", int(not_mult.sum()), "оставлены (в основном 1–2 шт. с подозрением)"),
        ("Очень крупные отгрузки (is_big, сумма сходится)", int(ship["is_big"].sum()), "реальные, оставлены"),
        ("Строк с ненулевым price_ratio вне 0,92–1,01", int(((ship["price_ratio"] < 0.92) | (ship["price_ratio"] > 1.01)).sum()), "сумма/цена не сходятся"),
        ("Отгрузок до открытия точки", int((pd.to_datetime(ship["date"]) < pd.to_datetime(ship["outlet_id"].map(outlets.set_index("outlet_id")["opened_at"]))).sum()), ""),
        ("Точек без площади (area_m2)", int(outlets["area_missing"].sum()), "заполнено медианой типа"),
        ("Точек без касс (checkouts)", int(outlets["checkouts_missing"].sum()), "заполнено медианой типа"),
        ("Новых точек (opened_at заполнен)", int(outlets["is_new_outlet"].sum()), "ёмкость по активным месяцам"),
        ("Пропуски в val/test", int(val.isna().sum().sum() + test.isna().sum().sum()), ""),
        ("Дубли пар в val/test", int(val.duplicated(["outlet_id", "sku_id"]).sum() + test.duplicated(["outlet_id", "sku_id"]).sum()), ""),
        ("Пары val, уже продававшиеся в истории", int(len(val.merge(sales[["outlet_id", "sku_id"]].drop_duplicates()))), "должно быть 0: это новые постановки"),
        ("Пары test, уже продававшиеся в истории", int(len(test.merge(sales[["outlet_id", "sku_id"]].drop_duplicates()))), "должно быть 0"),
        ("Пары test с непроданными строками истории (0 шт.)", int(len(test.merge(ship[["outlet_id", "sku_id"]].drop_duplicates()))), "строки с 0 шт. и суммой — подозрительные"),
        ("Пересечение точек val и test", len(set(val["outlet_id"]) & set(test["outlet_id"])), "фолды по точкам повторяют условия test"),
    ]
    _ = pack
    return pd.DataFrame(rows, columns=["проверка", "значение", "что делаем"])


def build(data_dir: Path, cutoff: pd.Timestamp | None = None) -> dict:
    """Features from the cleaned history up to HIST_END, or up to `cutoff` for the backtest (finalists.py):
    shipments after the cutoff are dropped, outlets without a shipment by then are removed, and an outlet counts
    as new when its first shipment is within 90 days before the cutoff."""
    data_dir = Path(data_dir)
    ship, outlets = load_clean(data_dir)
    end = HIST_END
    if cutoff is not None:
        end = pd.Timestamp(cutoff)
        ship = ship[pd.to_datetime(ship["date"]) <= end].copy()
        first_c = ship[~ship["is_dup"]].groupby("outlet_id")["date"].min()
        outlets = outlets.drop(columns=["first_ship_date"]).join(first_c.rename("first_ship_date"), on="outlet_id")
        outlets = outlets[outlets["first_ship_date"].notna()].copy()
        outlets["is_new_outlet"] = pd.to_datetime(outlets["first_ship_date"]) > end - pd.Timedelta(days=90)
    ship["outlet_id"] = ship["outlet_id"].astype(str)
    ship["sku_id"] = ship["sku_id"].astype(str)
    outlets["outlet_id"] = outlets["outlet_id"].astype(str)
    skus = pd.read_csv(data_dir / "skus.csv", encoding="utf-8-sig", dtype={"sku_id": str})
    o = outlets.copy()
    o["format"] = fmt_of(o)
    first = pd.to_datetime(o["first_ship_date"])
    o["active_months"] = ((end - first).dt.days + 1).div(DAYS_PER_MONTH).clip(1.0, 12.0)

    sales = ship[ship["is_sale"]].merge(skus[["sku_id", "group"]], on="sku_id")
    rets = ship[ship["is_return"] & ~ship["is_dup"]]
    am = o.set_index("outlet_id")["active_months"]

    # ---- pair level history: units per active month of the pair (first pair shipment → end)
    pair = sales.groupby(["outlet_id", "sku_id", "group"]).agg(
        units=("units", "sum"), amount=("amount_kzt", "sum"), n_ship=("date", "nunique"), first=("date", "min")).reset_index()
    pair_months = ((end - pd.to_datetime(pair["first"])).dt.days + 1).div(DAYS_PER_MONTH).clip(1.0, 12.0)
    # capacity uses outlet active months (a month without shipment is not zero demand,
    # but an SKU that sat on the shelf the whole active period is part of the outlet's pace)
    pair["rate_outlet"] = pair["units"] / pair["outlet_id"].map(am)
    pair["rate_pair"] = pair["units"] / pair_months
    ret_pair = rets.groupby(["outlet_id", "sku_id"])["units"].sum().abs()
    pair["returned"] = pair.set_index(["outlet_id", "sku_id"]).index.map(ret_pair).fillna(0).to_numpy()

    groups = sorted(skus["group"].unique())
    # ---- outlet × group capacity grid
    grid = o[["outlet_id", "format", "type", "area_m2_imp", "checkouts_imp", "is_new_outlet", "active_months"]].merge(
        pd.DataFrame({"group": groups}), how="cross")
    g = pair.groupby(["outlet_id", "group"]).agg(raw_cap=("rate_outlet", "sum"), n_sku=("sku_id", "nunique")).reset_index()
    grid = grid.merge(g, on=["outlet_id", "group"], how="left")
    grid[["raw_cap", "n_sku"]] = grid[["raw_cap", "n_sku"]].fillna(0)
    sku_per_group = skus.groupby("group").size()
    grid["assort_cov"] = grid["n_sku"] / grid["group"].map(sku_per_group)

    # outlet strength index: median log ratio of outlet's SKU rate vs format median for that SKU.
    pair = pair.merge(o[["outlet_id", "format"]], on="outlet_id")
    stock = pair[pair["n_ship"] >= 2].copy()
    med_fs = stock.groupby(["format", "sku_id"])["rate_outlet"].median().rename("fmt_sku_med")
    pair = pair.join(med_fs, on=["format", "sku_id"])
    pair["lr"] = np.log(pair["rate_outlet"].clip(lower=0.1) / pair["fmt_sku_med"].clip(lower=0.1))
    idx_all = pair.groupby("outlet_id")["lr"].agg(["sum", "count"])
    o["strength"] = o["outlet_id"].map(idx_all["sum"] / (idx_all["count"] + INDEX_PRIOR_N)).fillna(0.0)
    idx_g = pair.groupby(["outlet_id", "group"])["lr"].agg(["sum", "count"]).reset_index()
    grid = grid.merge(idx_g, on=["outlet_id", "group"], how="left")
    grid[["sum", "count"]] = grid[["sum", "count"]].fillna(0)
    grid = grid.merge(o[["outlet_id", "strength"]], on="outlet_id")
    # group index shrinks to the outlet's overall strength, which shrinks to the format norm (0)
    grid["strength_group"] = (grid["sum"] + INDEX_PRIOR_N * grid["strength"]) / (grid["count"] + INDEX_PRIOR_N)
    grid = grid.drop(columns=["sum", "count"])

    # format norm of group capacity: median over outlets of that format that carry the group
    carriers = grid[grid["n_sku"] > 0]
    fmt_med = carriers.groupby(["format", "group"])["raw_cap"].median().rename("fmt_group_med")
    fmt_nsku = carriers.groupby(["format", "group"])["n_sku"].median().rename("fmt_group_nsku")
    fmt_pen = grid.assign(c=grid["n_sku"] > 0).groupby(["format", "group"])["c"].mean().rename("group_penetration")
    grid = grid.join(fmt_med, on=["format", "group"]).join(fmt_nsku, on=["format", "group"]).join(fmt_pen, on=["format", "group"])
    # size adjustment (area, checkouts) within format, dampened
    ref = o.groupby("format")[["area_m2_imp", "checkouts_imp"]].median()
    ar = (grid["area_m2_imp"] / grid["format"].map(ref["area_m2_imp"])).clip(0.25, 4)
    cr = (grid["checkouts_imp"] / grid["format"].map(ref["checkouts_imp"])).clip(0.25, 4)
    grid["size_index"] = np.exp(0.25 * np.log(ar) + 0.25 * np.log(cr))
    # expected capacity per carried SKU from the format norm, scaled by outlet strength and size
    per_sku_norm = grid["fmt_group_med"] / grid["fmt_group_nsku"].clip(lower=1)
    grid["expected_cap"] = grid["fmt_group_med"] * np.exp(grid["strength_group"]) * grid["size_index"]
    # smoothed capacity of the group: few carried SKUs → lean on the format norm
    w = grid["n_sku"] / (grid["n_sku"] + GROUP_PRIOR_N)
    obs_full = grid["raw_cap"] / grid["n_sku"].clip(lower=1) * grid["fmt_group_nsku"]  # scale to typical assortment
    grid["capacity"] = (w * obs_full + (1 - w) * grid["expected_cap"]).fillna(0)
    grid["per_sku_capacity"] = grid["capacity"] / grid["fmt_group_nsku"].clip(lower=1)
    _ = per_sku_norm
    tot = grid.groupby("outlet_id").agg(total_cap=("raw_cap", "sum"), total_capacity=("capacity", "sum"), n_sku_total=("n_sku", "sum"))
    o = o.join(tot, on="outlet_id")

    # order rhythm of the outlet
    docs = sales.groupby("outlet_id").agg(n_days=("date", "nunique"))
    o = o.join(docs, on="outlet_id")
    o["orders_per_month"] = o["n_days"].fillna(0) / o["active_months"]
    rt = rets.groupby("outlet_id")["units"].sum().abs()
    o["return_rate"] = (o["outlet_id"].map(rt).fillna(0) / (o["total_cap"] * o["active_months"]).clip(lower=1)).clip(0, 1)

    # ---- SKU priors from history (format-level, no val labels)
    stock = pair[pair["n_ship"] >= 2].merge(grid[["outlet_id", "group", "raw_cap", "n_sku"]], on=["outlet_id", "group"])
    stock["share"] = stock["rate_outlet"] / stock["raw_cap"].clip(lower=1e-6)
    stock["share_norm"] = stock["share"] * stock["n_sku"]  # SKU share relative to an equal split of the group
    def shrunk_median(df, val, keys, base_keys, n0):
        cell = df.groupby(keys)[val].agg(["median", "count"])
        base = df.groupby(base_keys)[val].median()
        b = cell.index.droplevel([k for k in keys if k not in base_keys]).map(base)
        return (cell["count"] * cell["median"] + n0 * np.asarray(b)) / (cell["count"] + n0)
    sku_g = skus.set_index("sku_id")["group"]
    stock["lrate"] = np.log1p(stock["rate_pair"])
    hist_share = shrunk_median(stock, "share_norm", ["format", "group", "sku_id"], ["group", "sku_id"], SHARE_PRIOR_N).rename("hist_share_norm")
    hist_rate = np.expm1(shrunk_median(stock, "lrate", ["format", "group", "sku_id"], ["group", "sku_id"], SHARE_PRIOR_N)).rename("hist_rate")
    n_fs = stock.groupby(["format", "group", "sku_id"]).size().rename("hist_n")
    n_out_fmt = o.groupby("format").size()
    sku_tab = pd.concat([hist_share, hist_rate, n_fs], axis=1).reset_index()
    sku_tab["sku_penetration"] = sku_tab["hist_n"] / sku_tab["format"].map(n_out_fmt)
    # format × group fallback for SKUs never stocked in a format
    fb = stock.groupby(["group", "sku_id"]).agg(fb_share=("share_norm", "median"), fb_lrate=("lrate", "median")).reset_index()

    return dict(ship=ship, outlets=o, skus=skus, grid=grid, pair=pair, sku_tab=sku_tab, sku_fb=fb,
                sku_group=sku_g, groups=groups)


def pair_frame(F: dict, pairs: pd.DataFrame) -> pd.DataFrame:
    """Attach history features to (outlet_id, sku_id) pairs."""
    o, skus, grid = F["outlets"], F["skus"], F["grid"]
    df = pairs.merge(o[["outlet_id", "type", "format", "district", "locality", "is_key_account", "rep_id", "is_new_outlet",
                        "area_m2_imp", "checkouts_imp", "active_months", "strength", "total_cap", "total_capacity",
                        "n_sku_total", "orders_per_month", "return_rate"]], on="outlet_id", how="left")
    df = df.merge(skus[["sku_id", "group", "price_kzt", "weight_kg", "min_pack"]], on="sku_id", how="left")
    df = df.merge(grid[["outlet_id", "group", "raw_cap", "n_sku", "assort_cov", "strength_group", "size_index",
                        "fmt_group_med", "fmt_group_nsku", "group_penetration", "expected_cap", "capacity", "per_sku_capacity"]],
                  on=["outlet_id", "group"], how="left")
    df = df.merge(F["sku_tab"], on=["format", "group", "sku_id"], how="left").merge(F["sku_fb"], on=["group", "sku_id"], how="left")
    df["hist_share_norm"] = df["hist_share_norm"].fillna(df["fb_share"]).fillna(1.0)
    df["hist_rate"] = df["hist_rate"].fillna(np.expm1(df["fb_lrate"])).fillna(0)
    df["hist_n"] = df["hist_n"].fillna(0)
    df["sku_penetration"] = df["sku_penetration"].fillna(0)
    # history-only model 1: capacity per SKU slot × SKU relative share in this format
    df["m1_hist"] = df["per_sku_capacity"] * df["hist_share_norm"]
    # history-only analogue: typical SKU rate in format × outlet strength in the group
    df["m_index"] = df["hist_rate"] * np.exp(df["strength_group"]) * df["size_index"]
    return df


CAPACITY_FEATURES = ["l_m1_hist", "l_m_index", "l_per_sku_capacity", "l_raw_cap", "l_total_cap", "l_share", "strength",
                     "strength_group", "assort_cov", "orders_per_month", "n_sku_total", "return_rate",
                     "group_penetration", "l_fmt_group_med"]
BASE_FEATURES = ["l_hist_rate", "l_area", "checkouts_imp", "l_price", "l_pack", "sku_penetration", "active_months",
                 "l_size", "is_new"]
MF_FEATURES = ["l_mf"]  # outlet × SKU factorisation of the history (factorization.py)
ALL_FEATURES = CAPACITY_FEATURES + BASE_FEATURES + MF_FEATURES
ABLATION_FEATURES = BASE_FEATURES + MF_FEATURES  # same model without capacity/share features
NO_MF_FEATURES = CAPACITY_FEATURES + BASE_FEATURES  # previous version (before the factorisation)
CATEGORICAL = ["format", "group", "locality"]


def add_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in ["m1_hist", "m_index", "per_sku_capacity", "hist_rate", "raw_cap", "total_cap", "fmt_group_med"]:
        d["l_" + c] = np.log1p(d[c].astype(float))
    d["l_share"] = np.log(d["hist_share_norm"].clip(lower=1e-3))
    d["l_area"] = np.log1p(d["area_m2_imp"])
    d["l_price"] = np.log(d["price_kzt"])
    d["l_pack"] = np.log(d["min_pack"])
    d["l_size"] = np.log(d["size_index"])
    d["is_new"] = d["is_new_outlet"].astype(float)
    # risk-specific: history-based two-month volume relative to the minimum pack
    d["l_m1_vs_pack"] = np.log1p(2 * d["m1_hist"]) - np.log(d["min_pack"])
    d["l_idx_vs_pack"] = np.log1p(2 * d["m_index"]) - np.log(d["min_pack"])
    return d
