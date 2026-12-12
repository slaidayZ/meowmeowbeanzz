"""Team A: store capacity, assortment share, and placement economics.

Builds leakage-safe OOF predictions on the shared five outlet folds, then fits
the same two models on all val labels for test_pairs. Source data is read-only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "team" / "common"))
from base_clean import load_clean  # noqa: E402
from folds import N_FOLDS, add_folds  # noqa: E402

PRICE_REALIZATION = 0.965  # typical shipment amount is ~96.5% of catalogue price

def prepare(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return pair features, labels, full capacity grid, and cleaned reference tables."""
    shipments, outlets = load_clean(data_dir)
    skus = pd.read_csv(data_dir / "skus.csv", encoding="utf-8-sig")
    val = add_folds(pd.read_csv(data_dir / "val_pairs.csv", encoding="utf-8-sig"))
    test = pd.read_csv(data_dir / "test_pairs.csv", encoding="utf-8-sig")

    sku_info = skus[["sku_id", "group", "price_kzt", "min_pack", "weight_kg"]].copy()
    outlet_info = outlets[["outlet_id", "type", "area_m2_imp", "checkouts_imp", "is_key_account", "is_new_outlet", "rep_id"]].copy()
    fmt = np.where(outlet_info["is_key_account"].fillna(0).astype(int) == 1, "KA", outlet_info["type"].astype(str))
    outlet_info["format"] = fmt

    # Shipment quantities are repaired row by row by the shared cleaner before aggregation.
    sales = shipments.loc[shipments["is_sale"], ["outlet_id", "sku_id", "units", "amount_kzt"]].copy()
    sales = sales.merge(sku_info[["sku_id", "group"]], on="sku_id", how="left", validate="many_to_one")
    sku_month = sales.groupby(["outlet_id", "sku_id", "group"], as_index=False).agg(
        units_year=("units", "sum"), value_year=("amount_kzt", "sum")
    )
    sku_month["units_month"] = sku_month["units_year"] / 12.0
    sku_month["value_month"] = sku_month["value_year"] / 12.0

    group_capacity = sku_month.groupby(["outlet_id", "group"], as_index=False).agg(
        raw_group_capacity=("units_month", "sum"),
        raw_group_value=("value_month", "sum"),
        group_sku_count=("sku_id", "nunique"),
    )
    all_capacity = group_capacity.groupby("outlet_id", as_index=False).agg(
        raw_total_capacity=("raw_group_capacity", "sum"),
        raw_total_value=("raw_group_value", "sum"),
    )
    outlets_full = outlet_info.merge(all_capacity, on="outlet_id", how="left")
    outlets_full[["raw_total_capacity", "raw_total_value"]] = outlets_full[["raw_total_capacity", "raw_total_value"]].fillna(0)

    # Complete outlet × product-group grid lets us estimate true zero capacity
    # as well as observed demand, instead of taking medians only over buyers.
    groups = sorted(sku_info["group"].dropna().astype(str).unique())
    capacity_profile = outlets_full.assign(_key=1).merge(
        pd.DataFrame({"group": groups, "_key": 1}), on="_key", how="inner"
    ).drop(columns="_key")
    capacity_profile = capacity_profile.merge(group_capacity, on=["outlet_id", "group"], how="left", validate="one_to_one")
    capacity_profile["raw_group_capacity"] = capacity_profile["raw_group_capacity"].fillna(0.0)
    capacity_profile["raw_group_value"] = capacity_profile["raw_group_value"].fillna(0.0)
    capacity_profile["group_sku_count"] = capacity_profile["group_sku_count"].fillna(0).astype(int)

    fmt_refs = outlets_full.groupby("format").agg(
        area_ref=("area_m2_imp", "median"), checkout_ref=("checkouts_imp", "median"), total_ref=("raw_total_capacity", "median")
    )
    type_refs = outlets_full.groupby("type").agg(
        area_ref_type=("area_m2_imp", "median"), checkout_ref_type=("checkouts_imp", "median"), total_ref_type=("raw_total_capacity", "median")
    )
    capacity_profile = capacity_profile.join(fmt_refs, on="format").join(type_refs, on="type")
    format_group = capacity_profile.groupby(["format", "group"])["raw_group_capacity"].median().to_dict()
    format_positive = capacity_profile.loc[capacity_profile["raw_group_capacity"] > 0].groupby(["format", "group"])["raw_group_capacity"].median().to_dict()
    format_penetration = capacity_profile.groupby(["format", "group"])["raw_group_capacity"].apply(lambda s: float((s > 0).mean())).to_dict()
    global_positive = capacity_profile.loc[capacity_profile["raw_group_capacity"] > 0].groupby("group")["raw_group_capacity"].median().to_dict()
    global_group = capacity_profile.groupby("group")["raw_group_capacity"].median().to_dict()

    refs = []
    for r in capacity_profile[["format", "group"]].itertuples(index=False, name=None):
        fmt, group = r
        ref = float(format_group.get((fmt, group), 0.0))
        if ref <= 0:
            ref = float(format_positive.get((fmt, group), global_positive.get(group, global_group.get(group, 0.0)))) * float(format_penetration.get((fmt, group), 1.0))
        refs.append(ref)
    capacity_profile["format_group_ref"] = refs

    area_ratio = (capacity_profile["area_m2_imp"] / capacity_profile["area_ref"].replace(0, np.nan)).fillna(
        capacity_profile["area_m2_imp"] / capacity_profile["area_ref_type"].replace(0, np.nan)
    ).fillna(1).clip(0.25, 4)
    checkout_ratio = (capacity_profile["checkouts_imp"] / capacity_profile["checkout_ref"].replace(0, np.nan)).fillna(
        capacity_profile["checkouts_imp"] / capacity_profile["checkout_ref_type"].replace(0, np.nan)
    ).fillna(1).clip(0.25, 4)
    capacity_profile["size_index"] = np.sqrt(area_ratio * checkout_ratio).clip(0.5, 2.0)
    expected_total = capacity_profile["total_ref"].fillna(capacity_profile["total_ref_type"]).replace(0, np.nan)
    total_scale = (capacity_profile["raw_total_capacity"] / expected_total).where(
        capacity_profile["raw_total_capacity"] > 0, capacity_profile["size_index"]
    ).fillna(capacity_profile["size_index"]).clip(0.25, 4)
    capacity_profile["capacity_scale"] = (0.65 * total_scale + 0.35 * capacity_profile["size_index"]).clip(0.35, 3.0)
    capacity_profile["expected_group_capacity"] = capacity_profile["format_group_ref"] * capacity_profile["capacity_scale"]
    observed_weight = capacity_profile["group_sku_count"] / (capacity_profile["group_sku_count"] + 3.0)
    capacity_profile["capacity"] = (
        observed_weight * capacity_profile["raw_group_capacity"]
        + (1.0 - observed_weight) * capacity_profile["expected_group_capacity"]
    ).clip(lower=0)

    pairs = pd.concat([
        val[["outlet_id", "sku_id", "fold"]].assign(split="val"),
        test[["outlet_id", "sku_id"]].assign(split="test"),
    ], ignore_index=True)
    pairs = pairs.merge(outlet_info, on="outlet_id", how="left", validate="many_to_one")
    pairs = pairs.merge(sku_info, on="sku_id", how="left", validate="many_to_one")
    pairs = pairs.merge(
        capacity_profile[["outlet_id", "group", "raw_group_capacity", "raw_group_value", "group_sku_count", "raw_total_capacity", "raw_total_value", "expected_group_capacity", "capacity", "size_index", "capacity_scale"]],
        on=["outlet_id", "group"], how="left", validate="many_to_one",
    )

    pairs["format"] = pairs["format"].fillna("unknown").astype(str)
    pairs["group"] = pairs["group"].fillna("unknown").astype(str)
    pairs["sku_id"] = pairs["sku_id"].astype(str)
    pairs["area_m2_imp"] = pd.to_numeric(pairs["area_m2_imp"], errors="coerce").fillna(0)
    pairs["checkouts_imp"] = pd.to_numeric(pairs["checkouts_imp"], errors="coerce").fillna(0)
    return pairs, val, test, shipments, capacity_profile, outlets, skus


def _shrunk_rate(train: pd.DataFrame, value: str, group_cols: list[str], base_cols: list[str], prior_n: float, fallback: float) -> dict[tuple, float]:
    """Smoothed conditional mean; low-count SKU/format cells shrink to format/group."""
    base = train.groupby(base_cols, dropna=False)[value].mean().to_dict()
    stats = train.groupby(group_cols, dropna=False)[value].agg(["sum", "count"])
    result = {}
    for key, row in stats.iterrows():
        key_tuple = key if isinstance(key, tuple) else (key,)
        base_key = tuple(key_tuple[group_cols.index(c)] for c in base_cols)
        prior = float(base.get(base_key, fallback))
        result[key_tuple] = (float(row["sum"]) + prior_n * prior) / (float(row["count"]) + prior_n)
    return result


def _get(mapping: dict[tuple, float], keys: tuple, default: float) -> float:
    return float(mapping.get(keys, default))


def fit_predict(train: pd.DataFrame, query: pd.DataFrame, y: np.ndarray) -> dict[str, np.ndarray]:
    """Two requested models plus simple baselines, fitted only on train labels."""
    train = train.copy()
    train["target"] = np.asarray(y, dtype=float)
    train["share"] = train["target"] / (train["capacity"] + train["target"] + 1e-9)
    train["positive"] = (train["target"] > 0).astype(float)
    train["positive_share"] = np.where(train["positive"] > 0, train["share"], np.nan)

    group_format_share = train.groupby(["group", "format"])["share"].median().to_dict()
    sku_format_share = _shrunk_rate(train, "share", ["sku_id", "group", "format"], ["group", "format"], 12.0, 0.1)
    group_format_p = train.groupby(["group", "format"])["positive"].mean().to_dict()
    sku_format_p = _shrunk_rate(train, "positive", ["sku_id", "group", "format"], ["group", "format"], 10.0, 0.5)
    positive = train.loc[train["target"] > 0].copy()
    if positive.empty:
        group_positive_share = {}
        sku_positive_share = {}
    else:
        group_positive_share = positive.groupby(["group", "format"])["positive_share"].median().to_dict()
        sku_positive_share = _shrunk_rate(positive, "positive_share", ["sku_id", "group", "format"], ["group", "format"], 8.0, 0.2)

    cap_pred, hurdle_pred, median_pred, risk_pred, probability_pred = [], [], [], [], []
    risk_tables: dict[str, tuple[dict, dict]] = {}
    for sku, min_pack in query[["sku_id", "min_pack"]].drop_duplicates().itertuples(index=False, name=None):
        risk_frame = train.copy()
        risk_frame["_fail"] = (2.0 * risk_frame["target"] < float(min_pack)).astype(float)
        risk_base = risk_frame.groupby(["group", "format"])["_fail"].mean().to_dict()
        risk_cell = _shrunk_rate(risk_frame, "_fail", ["sku_id", "group", "format"], ["group", "format"], 12.0, 0.5)
        risk_tables[str(sku)] = (risk_base, risk_cell)
    for r in query.itertuples(index=False):
        cap = max(0.0, float(r.capacity))
        gf = (str(r.group), str(r.format))
        sgf = (str(r.sku_id), str(r.group), str(r.format))
        fallback_share = float(group_format_share.get(gf, 0.05))
        share = np.clip(_get(sku_format_share, sgf, fallback_share), 0.001, 0.85)
        cap_pred.append(cap * share / (1.0 - share))

        p = np.clip(_get(sku_format_p, sgf, float(group_format_p.get(gf, 0.5))), 0.01, 0.99)
        probability_pred.append(p)
        pos_share = np.clip(_get(sku_positive_share, sgf, float(group_positive_share.get(gf, share))), 0.001, 0.85)
        positive_units = cap * pos_share / (1.0 - pos_share)
        hurdle_pred.append(p * positive_units)

        cell = train[(train["sku_id"] == str(r.sku_id)) & (train["format"] == str(r.format))]["target"]
        if len(cell) < 5:
            cell = train[(train["sku_id"] == str(r.sku_id))]["target"]
        median_pred.append(float(cell.median()) if len(cell) else float(train["target"].median()))

        # Probability that two months' demand is below the minimum order pack.
        base_risk, cell_risk = risk_tables[str(r.sku_id)]
        risk_pred.append(np.clip(_get(cell_risk, sgf, float(base_risk.get(gf, 0.5))), 0.0, 1.0))

    return {
        "capacity_share": np.maximum(0, np.asarray(cap_pred)),
        "hurdle": np.maximum(0, np.asarray(hurdle_pred)),
        "median_format": np.maximum(0, np.asarray(median_pred)),
        "prob_regular": np.asarray(probability_pred),
        "risk_2m": np.asarray(risk_pred),
    }


def make_category_table(outlets: pd.DataFrame, skus: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Three to six size/capacity bands per SKU and a separate key-account class."""
    rows = []
    for sku in skus.itertuples(index=False):
        subset = profile.loc[profile["sku_id"].eq(str(sku.sku_id))].copy()
        regular = subset.loc[~subset["format"].eq("KA")]
        if len(regular):
            bins = min(6, max(3, int(round(np.sqrt(len(regular) / 3)))))
            try:
                regular["band"] = pd.qcut(regular["capacity"].rank(method="first"), q=min(bins, len(regular)), labels=False, duplicates="drop")
            except ValueError:
                regular["band"] = 0
            regular["category"] = "обычный формат · ёмкость " + (regular["band"].astype(int) + 1).astype(str)
            rows.append(regular[["outlet_id", "sku_id", "category"]])
        key = subset.loc[subset["format"].eq("KA")].copy()
        if len(key):
            key["category"] = "ключевой клиент"
            rows.append(key[["outlet_id", "sku_id", "category"]])
    if not rows:
        return pd.DataFrame(columns=["outlet_id", "sku_id", "category"])
    return pd.concat(rows, ignore_index=True)


def run(data_dir: Path, review_dir: Path, submission_dir: Path, selected: str) -> None:
    pairs, val, test, shipments, capacity_profile, outlets, skus = prepare(data_dir)
    val_rows = pairs.loc[pairs["split"].eq("val")].reset_index(drop=True)
    test_rows = pairs.loc[pairs["split"].eq("test")].reset_index(drop=True)
    y = pd.to_numeric(val["units_per_month"], errors="raise").to_numpy(float)

    oof = {name: np.zeros(len(val_rows), dtype=float) for name in ("capacity_share", "hurdle", "blend")}
    oof_risk = np.zeros(len(val_rows), dtype=float)
    fold_ids = val_rows["fold"].to_numpy(dtype=int)
    for fold in range(N_FOLDS):
        hold = fold_ids == fold
        train = ~hold
        pred = fit_predict(val_rows.loc[train].reset_index(drop=True), val_rows.loc[hold].reset_index(drop=True), y[train])
        oof["capacity_share"][hold] = pred["capacity_share"]
        oof["hurdle"][hold] = pred["hurdle"]
        oof["blend"][hold] = 0.5 * pred["capacity_share"] + 0.5 * pred["hurdle"]
        oof_risk[hold] = pred["risk_2m"]
        print(f"fold={fold} train={int(train.sum())} holdout={int(hold.sum())}", flush=True)

    review_dir.mkdir(parents=True, exist_ok=True)
    submission_dir.mkdir(parents=True, exist_ok=True)
    for name in ("capacity_share", "hurdle", "blend"):
        pd.DataFrame({"outlet_id": val["outlet_id"], "sku_id": val["sku_id"], "pred": oof[name]}).to_csv(review_dir / f"oof_{name}.csv", index=False)

    # Selection is explicit so the canonical file can be set from the shared evaluator's output.
    chosen = selected
    pd.DataFrame({"outlet_id": val["outlet_id"], "sku_id": val["sku_id"], "pred": oof[chosen]}).to_csv(review_dir / "oof.csv", index=False)
    pd.DataFrame({"outlet_id": val["outlet_id"], "sku_id": val["sku_id"], "risk_2m": oof_risk}).to_csv(review_dir / "oof_risk.csv", index=False)
    misses = val[["outlet_id", "sku_id", "units_per_month"]].merge(
        pd.DataFrame({"outlet_id": val["outlet_id"], "sku_id": val["sku_id"], "pred": oof[chosen]}),
        on=["outlet_id", "sku_id"], validate="one_to_one",
    ).merge(outlets[["outlet_id", "type", "is_key_account"]], on="outlet_id", how="left").merge(
        skus[["sku_id", "name", "group", "min_pack"]], on="sku_id", how="left"
    )
    misses["abs_log1p_error"] = np.abs(np.log1p(misses["pred"]) - np.log1p(misses["units_per_month"]))
    misses.sort_values("abs_log1p_error", ascending=False).head(3).to_csv(review_dir / "top_misses.csv", index=False)

    # Fit on all 2,000 disclosed val outcomes for the 4,000 hidden pairs.
    final = fit_predict(val_rows, test_rows, y)
    pred = final[chosen]
    forecast = pd.DataFrame({"outlet_id": test["outlet_id"], "sku_id": test["sku_id"], "units_per_month": pred})
    forecast.to_csv(submission_dir / "forecast.csv", index=False)

    test_economics = test_rows[["outlet_id", "sku_id", "rep_id", "type", "format", "group", "capacity", "raw_group_capacity", "expected_group_capacity", "price_kzt", "min_pack", "weight_kg"]].copy()
    test_economics["pred_capacity_share"] = final["capacity_share"]
    test_economics["prob_regular"] = final["prob_regular"]
    test_economics["pred_hurdle"] = final["hurdle"]
    test_economics["pred_selected"] = pred
    test_economics["risk_2m"] = final["risk_2m"]
    test_economics["expected_2m_units"] = 2.0 * pred
    test_economics["min_pack_gap"] = np.maximum(0.0, test_economics["min_pack"] - test_economics["expected_2m_units"])
    test_economics["expected_amount_kzt_month"] = pred * test_economics["price_kzt"] * PRICE_REALIZATION
    test_economics["expected_kg_month"] = pred * test_economics["weight_kg"]
    test_economics.to_csv(submission_dir / "pair_economics.csv", index=False)
    test_issues = test[["outlet_id", "sku_id"]].merge(
        shipments[["doc_id", "date", "outlet_id", "sku_id", "doc_type", "units_raw", "units", "amount_kzt", "qty_suspect", "is_sale"]],
        on=["outlet_id", "sku_id"], how="inner",
    )
    test_issues.to_csv(review_dir / "test_pair_data_issues.csv", index=False)

    # Build the case plan: current assortment plus up to 15 risk-adjusted
    # placements per rep; all other test candidates are explicitly no-sell.
    sales = shipments.loc[shipments["is_sale"]].groupby(["outlet_id", "sku_id"], as_index=False).agg(
        annual_units=("units", "sum"), annual_amount=("amount_kzt", "sum")
    )
    sales["units"] = sales["annual_units"] / 12.0
    sales["amount_kzt"] = sales["annual_amount"] / 12.0
    current = sales.merge(outlets[["outlet_id", "rep_id"]], on="outlet_id", how="left").merge(
        skus[["sku_id", "weight_kg"]], on="sku_id", how="left"
    )
    current["action"] = "current"
    current["kg"] = current["units"] * current["weight_kg"]
    current["reason"] = "уже есть отгрузки в истории"
    current = current[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]]

    economics = test_economics.copy()
    economics["risk_adjusted_value"] = (
        2.0 * economics["expected_amount_kzt_month"]
        - economics["risk_2m"] * economics["min_pack"] * economics["price_kzt"] * PRICE_REALIZATION
    )
    eligible = economics.loc[economics["risk_2m"] < 0.54].sort_values(
        ["rep_id", "risk_adjusted_value", "pred_selected"], ascending=[True, False, False]
    )
    chosen_keys: set[tuple[str, str]] = set()
    for _rep, group in eligible.groupby("rep_id", sort=True):
        chosen_keys.update((str(r.outlet_id), str(r.sku_id)) for r in group.head(15).itertuples(index=False))
    econ_keys = list(zip(economics["outlet_id"].astype(str), economics["sku_id"].astype(str)))
    economics["action"] = ["new" if k in chosen_keys else "do_not_sell" for k in econ_keys]
    economics["units"] = economics["pred_selected"]
    economics["amount_kzt"] = economics["expected_amount_kzt_month"]
    economics["kg"] = economics["expected_kg_month"]
    economics["reason"] = np.where(
        economics["action"].eq("new"),
        "низкий риск партии и высокая ожидаемая ценность",
        np.where(economics["risk_2m"] >= 0.54, "высокий риск не продать min_pack за 2 месяца", "не вошла в топ-15 постановок своего ТП"),
    )
    new_plan = economics[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]]
    pd.concat([current, new_plan], ignore_index=True).to_csv(submission_dir / "plan.csv", index=False)

    # Keep all 3,000 outlets × 5 groups in a corrected monthly capacity table.
    capacity_columns = ["outlet_id", "type", "format", "group", "area_m2_imp", "checkouts_imp", "raw_group_capacity", "expected_group_capacity", "capacity_scale", "capacity"]
    capacity_profile[capacity_columns].to_csv(review_dir / "capacity_by_outlet_group.csv", index=False)
    # Derive one 3–6 band category per outlet/SKU; key accounts get their own class.
    category_profile = capacity_profile[["outlet_id", "format", "group", "capacity"]].merge(
        skus[["sku_id", "group"]], on="group", how="inner", validate="many_to_many"
    )
    categories = make_category_table(outlets, skus, category_profile)
    categories.to_csv(submission_dir / "categories.csv", index=False)

    # Lightweight audit report; original case CSVs are never rewritten.
    print(f"cleaned rows={len(shipments):,}; x10 fixes={int(shipments['fix_method'].eq('x10').sum()):,}; duplicates={int(shipments['is_dup'].sum()):,}; suspects={int(shipments['qty_suspect'].sum()):,}")
    print(f"chosen={chosen}; capacity_share, hurdle, and blend OOF candidates are ready for the shared evaluator")
    print(f"plan: {int(economics['action'].eq('new').sum())} new placements; max 15 per rep; {int(economics['action'].eq('do_not_sell').sum())} no-sell candidates")
    print(f"test pairs overlapping raw shipment history: {len(test_issues)}")
    print(f"wrote {len(val)} OOF rows and {len(test)} forecasts under {review_dir} and {submission_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--review", type=Path, default=ROOT / "team" / "a" / "review")
    parser.add_argument("--submission", type=Path, default=ROOT / "team" / "a" / "submission")
    parser.add_argument("--selected", choices=("capacity_share", "hurdle", "blend"), default="hurdle", help="model selected after reviewing team/common/evaluate.py results")
    args = parser.parse_args()
    run(args.data, args.review, args.submission, args.selected)


if __name__ == "__main__":
    main()
