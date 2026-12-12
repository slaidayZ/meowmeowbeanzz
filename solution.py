"""Build the XCELERATE Metrix submission from the supplied case CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HIST_END = pd.Timestamp("2026-11-29")
CAT_FEATURES = ["sku_id", "group", "type", "district", "locality", "is_key_account"]


def read_case(data_dir: Path) -> dict[str, pd.DataFrame]:
    names = ("outlets", "skus", "reps", "shipments", "val_pairs", "test_pairs")
    frames = {name: pd.read_csv(data_dir / f"{name}.csv", encoding="utf-8-sig") for name in names}
    required = {
        "outlets": {"outlet_id", "type", "area_m2", "checkouts", "district", "locality", "is_key_account", "opened_at", "rep_id"},
        "skus": {"sku_id", "name", "group", "price_kzt", "weight_kg", "min_pack"},
        "reps": {"rep_id", "rep_name", "supervisor_id"},
        "shipments": {"doc_id", "date", "outlet_id", "sku_id", "doc_type", "units", "amount_kzt"},
        "val_pairs": {"outlet_id", "sku_id", "units_per_month"},
        "test_pairs": {"outlet_id", "sku_id"},
    }
    for name, columns in required.items():
        missing = columns - set(frames[name].columns)
        if missing:
            raise ValueError(f"{name}.csv missing columns: {', '.join(sorted(missing))}")
        if frames[name].empty:
            raise ValueError(f"{name}.csv is empty")
    return frames


def clean_history(shipments: pd.DataFrame, skus: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    ship = shipments.copy()
    initial_rows = len(ship)
    ship = ship.drop_duplicates().copy()
    removed_duplicates = initial_rows - len(ship)
    ship["date"] = pd.to_datetime(ship["date"], errors="coerce")
    ship["units"] = pd.to_numeric(ship["units"], errors="coerce")
    ship["amount_kzt"] = pd.to_numeric(ship["amount_kzt"], errors="coerce")
    ship["doc_type"] = ship["doc_type"].astype(str).str.strip()
    ship = ship.dropna(subset=["date", "outlet_id", "sku_id", "units"])
    ship = ship[ship["date"] <= HIST_END].copy()
    unknown_types = set(ship["doc_type"].unique()) - {"отгрузка", "возврат"}
    if unknown_types:
        raise ValueError(f"Unknown shipment document types: {sorted(unknown_types)}")

    # Keep returns as negative units in monthly net supply. Returns do not count
    # as a new order or move the pair's last-activity date.
    delivery = ship[(ship["doc_type"] == "отгрузка") & (ship["units"] > 0)].copy()
    returns = ship[(ship["doc_type"] == "возврат") & (ship["units"] < 0)].copy()
    delivery["month"] = delivery["date"].dt.to_period("M").astype(str)
    returns["month"] = returns["date"].dt.to_period("M").astype(str)
    gross = delivery.groupby(["outlet_id", "sku_id", "month"], as_index=False).agg(gross_units=("units", "sum"))
    returned = returns.groupby(["outlet_id", "sku_id", "month"], as_index=False).agg(return_units=("units", "sum"))
    monthly = gross.merge(returned, on=["outlet_id", "sku_id", "month"], how="outer")
    monthly[["gross_units", "return_units"]] = monthly[["gross_units", "return_units"]].fillna(0.0)
    caps = gross.groupby("sku_id")["gross_units"].quantile(0.995).rename("sku_cap")
    monthly = monthly.merge(caps, on="sku_id", how="left")
    monthly["units"] = (monthly["gross_units"] + monthly["return_units"]).clip(lower=0)
    monthly["units"] = np.minimum(monthly["units"], monthly["sku_cap"].fillna(monthly["units"]))

    pair_deliveries = delivery.groupby(["outlet_id", "sku_id"], as_index=False).agg(
        first_date=("date", "min"), last_date=("date", "max"),
        document_count=("doc_id", "nunique"), positive_rows=("units", "size"),
    )
    monthly_units = monthly.groupby(["outlet_id", "sku_id"], as_index=False).agg(net_units=("units", "sum"))
    pair = pair_deliveries.merge(monthly_units, on=["outlet_id", "sku_id"], how="left")
    first_period = pair["first_date"].dt.to_period("M")
    end_period = HIST_END.to_period("M")
    pair["months_since_first"] = (end_period.year - first_period.dt.year) * 12 + (end_period.month - first_period.dt.month) + 1
    pair["units_per_month"] = pair["net_units"].fillna(0).div(pair["months_since_first"].clip(lower=1))
    pair["days_since_last"] = (HIST_END - pair["last_date"]).dt.days.clip(lower=0)
    pair = pair.merge(skus[["sku_id", "group"]], on="sku_id", how="left")
    return delivery, pair, removed_duplicates


def make_outlet_features(outlets: pd.DataFrame, skus: pd.DataFrame, pair: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    outlet = outlets.copy()
    outlet["area_m2"] = pd.to_numeric(outlet["area_m2"], errors="coerce")
    outlet["checkouts"] = pd.to_numeric(outlet["checkouts"], errors="coerce")
    outlet["area_missing"] = outlet["area_m2"].isna().astype(int)
    outlet["checkouts_missing"] = outlet["checkouts"].isna().astype(int)
    opened = pd.to_datetime(outlet["opened_at"], errors="coerce")
    outlet["outlet_age_months"] = ((HIST_END - opened).dt.days / 30.4375).clip(lower=0).fillna(120.0)
    outlet["is_key_account"] = outlet["is_key_account"].fillna(0).astype(int).map({0: "regular", 1: "key_account"}).fillna("regular")
    for col in ("type", "district", "locality", "rep_id"):
        outlet[col] = outlet[col].fillna("unknown").astype(str).str.strip().replace("", "unknown")

    # The 40-SKU shipment profile captures what each location actually orders.
    # Its target SKU is absent for a new-placement pair, so it cannot leak the label.
    profile = pair.pivot(index="outlet_id", columns="sku_id", values="units_per_month").fillna(0.0)
    profile.columns = [f"profile_sku_{sku_id}" for sku_id in profile.columns]
    outlet = outlet.merge(profile, left_on="outlet_id", right_index=True, how="left")
    profile_cols = sorted(c for c in outlet.columns if c.startswith("profile_sku_"))
    outlet[profile_cols] = outlet[profile_cols].fillna(0.0)

    grouped = pair.merge(skus[["sku_id", "group"]], on="sku_id", how="left", suffixes=("", "_sku"))
    group_rates = grouped.groupby(["outlet_id", "group"], as_index=False)["units_per_month"].sum().pivot(
        index="outlet_id", columns="group", values="units_per_month"
    ).fillna(0.0)
    group_rates.columns = [f"profile_group_{i}" for i in range(len(group_rates.columns))]
    outlet = outlet.merge(group_rates, left_on="outlet_id", right_index=True, how="left")
    group_cols = sorted(c for c in outlet.columns if c.startswith("profile_group_"))
    outlet[group_cols] = outlet[group_cols].fillna(0.0)
    outlet["outlet_total_rate"] = outlet[profile_cols].sum(axis=1)
    return outlet, profile_cols


def make_item_priors(pair: pd.DataFrame, outlets: pd.DataFrame) -> dict[str, pd.Series]:
    base = pair[pair["document_count"] >= 2].merge(
        outlets[["outlet_id", "type", "district", "locality", "is_key_account"]],
        on="outlet_id", how="left",
    )
    priors: dict[str, pd.Series] = {}
    for suffix, keys in (
        ("global", ["sku_id"]),
        ("type", ["sku_id", "type"]),
        ("district", ["sku_id", "district"]),
        ("locality", ["sku_id", "locality"]),
        ("key", ["sku_id", "is_key_account"]),
    ):
        if len(base):
            priors[suffix] = base.groupby(keys)["units_per_month"].median()
        else:
            priors[suffix] = pd.Series(dtype=float)
    return priors


def make_features(
    pairs: pd.DataFrame,
    outlet_features: pd.DataFrame,
    skus: pd.DataFrame,
    priors: dict[str, pd.Series],
) -> pd.DataFrame:
    features = pairs[["outlet_id", "sku_id"]].merge(outlet_features, on="outlet_id", how="left", sort=False)
    item_cols = ["sku_id", "group", "price_kzt", "weight_kg", "min_pack"]
    features = features.merge(skus[item_cols], on="sku_id", how="left", sort=False)
    features = features.rename(columns={"price_kzt": "sku_price_kzt", "weight_kg": "sku_weight_kg", "min_pack": "sku_min_pack"})
    for name, keys in (
        ("global", ["sku_id"]), ("type", ["sku_id", "type"]),
        ("district", ["sku_id", "district"]), ("locality", ["sku_id", "locality"]),
        ("key", ["sku_id", "is_key_account"]),
    ):
        stat = priors[name].rename(f"sku_{name}_rate").reset_index()
        features = features.merge(stat, on=keys, how="left", sort=False)
    for col in CAT_FEATURES:
        features[col] = features[col].fillna("unknown").astype(str)
    return features


def outlet_distance(outlets: pd.DataFrame, profile_cols: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    """Pairwise outlet distance from metadata and historical assortment profile."""
    ordered = outlets.reset_index(drop=True).copy()
    n = len(ordered)
    category_weights = {"type": 0.35, "district": 0.15, "locality": 0.15, "is_key_account": 0.35}
    category_distance = np.zeros((n, n), dtype=np.float32)
    for column, weight in category_weights.items():
        codes, _ = pd.factorize(ordered[column].fillna("unknown").astype(str), sort=True)
        category_distance += weight * (codes[:, None] != codes[None, :])

    demographic = ordered[["area_m2", "checkouts", "outlet_age_months"]].apply(pd.to_numeric, errors="coerce")
    demographic["area_m2"] = np.log1p(demographic["area_m2"].clip(lower=0))
    demographic["checkouts"] = np.log1p(demographic["checkouts"].clip(lower=0))
    demographic["outlet_age_months"] = np.log1p(demographic["outlet_age_months"].clip(lower=0))
    demo = standardize(demographic.to_numpy(dtype=float))
    demo_distance = pairwise_rmse(demo)

    profile = ordered[profile_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0)
    profile_values = np.log1p(profile.to_numpy(dtype=float))
    profile_values = standardize(profile_values)
    profile_distance = pairwise_rmse(profile_values)
    distance = 0.45 * category_distance + 0.25 * demo_distance + 0.30 * profile_distance
    np.fill_diagonal(distance, 0.0)
    index = {outlet_id: row for row, outlet_id in enumerate(ordered["outlet_id"].astype(str))}
    return distance.astype(np.float32, copy=False), index


def standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    medians = np.nanmedian(values, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    values = np.where(np.isfinite(values), values, medians)
    means = values.mean(axis=0)
    scales = values.std(axis=0)
    scales = np.where(scales > 1e-8, scales, 1.0)
    return np.clip((values - means) / scales, -4.0, 4.0).astype(np.float32)


def pairwise_rmse(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.einsum("ij,ij->i", values, values)
    squared = norms[:, None] + norms[None, :] - 2.0 * (values @ values.T)
    np.maximum(squared, 0.0, out=squared)
    squared /= max(1, values.shape[1])
    np.sqrt(squared, out=squared)
    return squared


def knn_log_prediction(
    train_pairs: pd.DataFrame,
    train_y: np.ndarray,
    query_pairs: pd.DataFrame,
    distance: np.ndarray,
    outlet_index: dict[str, int],
    fallback_log: np.ndarray,
    k: int,
    temperature: float,
) -> np.ndarray:
    prediction = np.asarray(fallback_log, dtype=float).copy()
    train = train_pairs[["outlet_id", "sku_id"]].copy().reset_index(drop=True)
    query = query_pairs[["outlet_id", "sku_id"]].copy().reset_index(drop=True)
    train["target_log"] = np.log1p(np.maximum(0.0, train_y))
    for sku_id, query_index in query.groupby("sku_id", sort=True).groups.items():
        train_index = np.flatnonzero(train["sku_id"].to_numpy() == sku_id)
        if not len(train_index):
            continue
        q_rows = np.asarray(list(query_index), dtype=int)
        train_outlets = [outlet_index[x] for x in train.iloc[train_index]["outlet_id"].astype(str)]
        query_outlets = [outlet_index[x] for x in query.iloc[q_rows]["outlet_id"].astype(str)]
        distances = distance[np.ix_(query_outlets, train_outlets)]
        order = np.argsort(distances, axis=1, kind="stable")[:, : min(k, len(train_index))]
        chosen_dist = np.take_along_axis(distances, order, axis=1)
        labels = train.iloc[train_index]["target_log"].to_numpy(dtype=float)[order]
        centered = chosen_dist - chosen_dist[:, :1]
        weights = np.exp(-centered / max(temperature, 1e-6))
        pred = (weights * labels).sum(axis=1) / weights.sum(axis=1)
        prediction[q_rows] = pred
    return prediction


def stable_folds(outlet_ids: pd.Series, folds: int) -> np.ndarray:
    def bucket(value: str) -> int:
        digits = "".join(ch for ch in str(value) if ch.isdigit())
        if digits:
            return int(digits) % folds
        return sum((i + 1) * ord(ch) for i, ch in enumerate(str(value))) % folds
    return outlet_ids.astype(str).map(bucket).to_numpy(dtype=int)


def cross_validate_knn(
    val_pairs: pd.DataFrame,
    y: np.ndarray,
    outlet_features: pd.DataFrame,
    skus: pd.DataFrame,
    priors: dict[str, pd.Series],
    distance: np.ndarray,
    outlet_index: dict[str, int],
    folds: int,
) -> tuple[np.ndarray, np.ndarray, float, int, float]:
    fold_ids = stable_folds(val_pairs["outlet_id"], folds)
    oof_baseline_log = np.zeros(len(val_pairs), dtype=float)
    configs = [(k, t) for k in (3, 5, 10, 15, 25) for t in (0.08, 0.16, 0.32, 0.64)]
    oof_knn = {config: np.zeros(len(val_pairs), dtype=float) for config in configs}
    for fold in range(folds):
        valid_idx = np.flatnonzero(fold_ids == fold)
        train_idx = np.flatnonzero(fold_ids != fold)
        train_pairs, valid_pairs = val_pairs.iloc[train_idx], val_pairs.iloc[valid_idx]
        train_features = make_features(train_pairs, outlet_features, skus, priors)
        valid_features = make_features(valid_pairs, outlet_features, skus, priors)
        baseline = supervised_baseline(train_features, y[train_idx], valid_features)
        fallback_log = np.log1p(np.maximum(0.0, baseline))
        oof_baseline_log[valid_idx] = fallback_log
        for k, temperature in configs:
            oof_knn[(k, temperature)][valid_idx] = knn_log_prediction(
                train_pairs, y[train_idx], valid_pairs, distance, outlet_index,
                fallback_log, k, temperature,
            )
    target_log = np.log1p(np.maximum(0.0, y))
    options = []
    for (k, temperature), knn_log in oof_knn.items():
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            pred_log = alpha * knn_log + (1.0 - alpha) * oof_baseline_log
            error = float(np.abs(pred_log - target_log).mean())
            options.append((error, alpha, k, temperature, pred_log))
    best = min(options, key=lambda item: (item[0], item[1], -item[2], item[3]))
    _, alpha, k, temperature, pred_log = best
    oof_prediction = np.maximum(0.0, np.expm1(pred_log))
    baseline_prediction = np.maximum(0.0, np.expm1(oof_baseline_log))
    return oof_prediction, baseline_prediction, alpha, k, temperature


def supervised_baseline(train: pd.DataFrame, y: np.ndarray, query: pd.DataFrame) -> np.ndarray:
    labels = train[["sku_id", "type", "group"]].copy()
    labels["target"] = y
    by_sku_type = labels.groupby(["sku_id", "type"])["target"].median().rename("baseline_type").reset_index()
    by_sku = labels.groupby("sku_id")["target"].median().rename("baseline_sku").reset_index()
    by_group = labels.groupby("group")["target"].median().rename("baseline_group").reset_index()
    global_median = float(np.median(y)) if len(y) else 0.0
    result = query[["sku_id", "type", "group"]].merge(by_sku_type, on=["sku_id", "type"], how="left")
    result = result.merge(by_sku, on="sku_id", how="left").merge(by_group, on="group", how="left")
    return result["baseline_type"].fillna(result["baseline_sku"]).fillna(result["baseline_group"]).fillna(global_median).to_numpy(dtype=float)


def metric_values(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pred = np.maximum(np.asarray(pred, dtype=float), 0.0)
    y = np.maximum(np.asarray(y, dtype=float), 0.0)
    log_error = np.abs(np.log1p(pred) - np.log1p(y))
    wape = float(np.abs(pred - y).sum() / y.sum()) if y.sum() else 0.0
    positive = y > 0
    within = float((np.abs(pred[positive] - y[positive]) <= 0.3 * y[positive]).mean()) if positive.any() else 0.0
    return {
        "n": int(len(y)),
        "error_multiplier": float(np.exp(log_error.mean())) if len(y) else 1.0,
        "mean_abs_log_error": float(log_error.mean()) if len(y) else 0.0,
        "wape": wape,
        "within_30pct": within,
        "forecast_to_actual": float(pred.sum() / y.sum()) if y.sum() else 0.0,
    }


def create_categories(all_pairs: pd.DataFrame, scores: np.ndarray, outlets: pd.DataFrame) -> pd.DataFrame:
    scored = all_pairs[["outlet_id", "sku_id"]].copy()
    scored["score"] = scores
    scored = scored.merge(outlets[["outlet_id", "is_key_account"]], on="outlet_id", how="left")
    scored["category"] = ""
    regular = scored[scored["is_key_account"] != "key_account"]
    for sku_id, group in regular.groupby("sku_id", sort=True):
        ordered = group.sort_values(["score", "outlet_id"], kind="mergesort").index.to_numpy()
        bins = np.minimum(3, (np.arange(len(ordered)) * 4 // max(1, len(ordered))))
        scored.loc[ordered, "category"] = [f"{sku_id}_C{int(b)+1}" for b in bins]
    key_mask = scored["is_key_account"] == "key_account"
    scored.loc[key_mask, "category"] = scored.loc[key_mask, "sku_id"].astype(str) + "_KEY"
    return scored[["outlet_id", "sku_id", "category"]].sort_values(["outlet_id", "sku_id"], kind="mergesort").reset_index(drop=True)


def make_plan(
    all_pairs: pd.DataFrame,
    predictions: np.ndarray,
    pair_summary: pd.DataFrame,
    outlets: pd.DataFrame,
    skus: pd.DataFrame,
    val_pairs: pd.DataFrame,
    max_new_per_rep: int,
) -> pd.DataFrame:
    result = all_pairs[["outlet_id", "sku_id"]].copy()
    result["units_per_month"] = predictions
    result = result.merge(outlets[["outlet_id", "rep_id"]], on="outlet_id", how="left")
    result = result.merge(skus[["sku_id", "name", "price_kzt", "weight_kg", "min_pack"]], on="sku_id", how="left")
    result = result.merge(pair_summary[["outlet_id", "sku_id", "first_date", "last_date", "document_count", "units_per_month"]].rename(
        columns={"units_per_month": "current_rate"}
    ), on=["outlet_id", "sku_id"], how="left")
    result["stocked"] = result["last_date"].notna()
    result["days_since_last"] = (HIST_END - result["last_date"]).dt.days
    result["stale"] = result["stocked"] & (result["days_since_last"] > 70)
    result["current"] = result["stocked"] & ~result["stale"] & (result["current_rate"].fillna(0) > 0)
    val_keys = set(zip(val_pairs["outlet_id"].astype(str), val_pairs["sku_id"].astype(str)))
    result["is_validation"] = [(o, s) in val_keys for o, s in zip(result["outlet_id"].astype(str), result["sku_id"].astype(str))]
    result["potential_2m"] = result["units_per_month"] * 2.0
    result["new_eligible"] = (
        ~result["stocked"] & ~result["is_validation"] & (result["potential_2m"] >= result["min_pack"])
    )

    # At most 15 new SKU placements for each representative, ranked by expected
    # monthly sales value. Stable string keys break every tie deterministically.
    result["expected_value"] = result["units_per_month"] * result["price_kzt"]
    result["action"] = ""
    result.loc[result["current"], "action"] = "current"
    result.loc[result["stocked"] & ~result["current"], "action"] = "do_not_sell"
    unstocked_no_go = ~result["stocked"] & ~result["is_validation"] & ~result["new_eligible"]
    result.loc[unstocked_no_go, "action"] = "do_not_sell"
    result.loc[result["new_eligible"], "action"] = "candidate"
    picked = []
    candidates = result[result["new_eligible"]].sort_values(
        ["rep_id", "expected_value", "outlet_id", "sku_id"],
        ascending=[True, False, True, True], kind="mergesort",
    )
    for _, rep_group in candidates.groupby("rep_id", sort=True):
        picked.extend(rep_group.head(max_new_per_rep).index.tolist())
    result.loc[picked, "action"] = "new"
    result.loc[result["action"] == "candidate", "action"] = ""

    plan = result[result["action"].isin(["current", "new", "do_not_sell"])].copy()
    plan["units"] = np.where(plan["action"] == "current", plan["current_rate"].fillna(0), np.where(plan["action"] == "new", plan["units_per_month"], 0.0))
    plan["amount_kzt"] = np.rint(plan["units"] * plan["price_kzt"]).astype("int64")
    plan["kg"] = (plan["units"] * plan["weight_kg"]).round(2)
    plan["units"] = plan["units"].round(1)
    plan["reason"] = ""
    current_mask = plan["action"] == "current"
    plan.loc[current_mask, "reason"] = "Недавние отгрузки; объём — средний ориентир в месяц."
    new_mask = plan["action"] == "new"
    plan.loc[new_mask, "reason"] = plan.loc[new_mask].apply(
        lambda r: f"Потенциал {r['units_per_month']:.1f} шт./мес.; минимум за 2 мес. {r['min_pack']:.0f} шт.", axis=1
    )
    old_mask = (plan["action"] == "do_not_sell") & plan["stocked"] & (plan["days_since_last"] > 70)
    plan.loc[old_mask, "reason"] = "Нет отгрузок более 10 недель; сначала проверьте остаток."
    zero_net_mask = (plan["action"] == "do_not_sell") & plan["stocked"] & ~old_mask
    plan.loc[zero_net_mask, "reason"] = "Возвраты обнулили нетто-отгрузку; проверьте остаток и спрос."
    low_mask = (plan["action"] == "do_not_sell") & ~plan["stocked"]
    plan.loc[low_mask, "reason"] = plan.loc[low_mask].apply(
        lambda r: f"Прогноз за 2 мес. ниже минимальной партии {r['min_pack']:.0f} шт.", axis=1
    )
    plan = plan[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]]
    action_order = pd.Categorical(plan["action"], categories=["current", "new", "do_not_sell"], ordered=True)
    plan = plan.assign(_action_order=action_order).sort_values(
        ["rep_id", "_action_order", "outlet_id", "sku_id"], kind="mergesort"
    ).drop(columns="_action_order").reset_index(drop=True)
    return plan


def run(data_dir: Path, output_dir: Path, max_new_per_rep: int = 15, folds: int = 5) -> dict[str, object]:
    data = read_case(data_dir)
    outlets, skus, reps = data["outlets"].copy(), data["skus"].copy(), data["reps"].copy()
    outlets["outlet_id"] = outlets["outlet_id"].astype(str)
    skus["sku_id"] = skus["sku_id"].astype(str)
    for name in ("val_pairs", "test_pairs"):
        data[name]["outlet_id"] = data[name]["outlet_id"].astype(str)
        data[name]["sku_id"] = data[name]["sku_id"].astype(str)
    skus["price_kzt"] = pd.to_numeric(skus["price_kzt"], errors="coerce").fillna(0)
    skus["weight_kg"] = pd.to_numeric(skus["weight_kg"], errors="coerce").fillna(0)
    skus["min_pack"] = pd.to_numeric(skus["min_pack"], errors="coerce").fillna(0)

    delivery, pair_summary, removed_duplicates = clean_history(data["shipments"], skus)
    existing = set(zip(pair_summary["outlet_id"].astype(str), pair_summary["sku_id"].astype(str)))
    for name in ("val_pairs", "test_pairs"):
        overlap = set(zip(data[name]["outlet_id"], data[name]["sku_id"])) & existing
        if overlap:
            raise ValueError(f"{name} contains {len(overlap)} pairs already present in shipment history")
    if data["val_pairs"].duplicated(["outlet_id", "sku_id"]).any() or data["test_pairs"].duplicated(["outlet_id", "sku_id"]).any():
        raise ValueError("validation/test pairs must be unique")
    unknown_outlets = set(data["val_pairs"]["outlet_id"]) | set(data["test_pairs"]["outlet_id"])
    unknown_outlets -= set(outlets["outlet_id"])
    if unknown_outlets:
        raise ValueError(f"Pairs reference unknown outlets: {sorted(unknown_outlets)[:5]}")

    outlet_features, profile_numeric = make_outlet_features(outlets, skus, pair_summary)
    priors = make_item_priors(pair_summary, outlet_features)
    all_pairs = outlets[["outlet_id"]].merge(skus[["sku_id"]], how="cross").sort_values(
        ["outlet_id", "sku_id"], kind="mergesort"
    ).reset_index(drop=True)
    val_pairs = data["val_pairs"].copy()
    val_features = make_features(val_pairs, outlet_features, skus, priors)
    y = pd.to_numeric(val_pairs["units_per_month"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("val_pairs.units_per_month must contain finite, nonnegative values")

    distance, outlet_index = outlet_distance(outlet_features, profile_numeric)
    oof_prediction, oof_baseline, alpha, neighbor_count, temperature = cross_validate_knn(
        val_pairs, y, outlet_features, skus, priors, distance, outlet_index, folds
    )
    # Empirical uncertainty bands use absolute log errors from the same
    # outlet-separated out-of-fold predictions used for model selection.
    val_scored = val_pairs[["outlet_id", "sku_id"]].copy()
    val_scored["actual"] = y
    val_scored["oof_prediction"] = oof_prediction
    val_scored = val_scored.merge(outlets[["outlet_id", "type"]], on="outlet_id", how="left")
    val_scored["abs_log_error"] = np.abs(np.log1p(val_scored["actual"]) - np.log1p(val_scored["oof_prediction"]))
    global_q80 = float(val_scored["abs_log_error"].quantile(0.80))
    type_calibration = {}
    for outlet_type, group in val_scored.groupby("type", dropna=False, sort=True):
        if len(group) >= 25:
            type_calibration[str(outlet_type)] = (float(group["abs_log_error"].quantile(0.80)), int(len(group)))
    starter_prediction = starter_baseline(val_pairs, outlets, skus, pair_summary)
    report = make_validation_report(val_pairs, y, oof_prediction, starter_prediction, outlets, skus)

    all_features = make_features(all_pairs, outlet_features, skus, priors)
    all_baseline = supervised_baseline(val_features, y, all_features)
    all_fallback_log = np.log1p(np.maximum(0.0, all_baseline))
    all_knn_log = knn_log_prediction(
        val_pairs, y, all_pairs, distance, outlet_index, all_fallback_log,
        neighbor_count, temperature,
    )
    all_prediction = np.maximum(0.0, np.expm1(alpha * all_knn_log + (1.0 - alpha) * all_fallback_log))
    # Cross-fitted scores prevent training labels from defining their own
    # category membership in the outputs.
    pair_positions = {(o, s): i for i, (o, s) in enumerate(zip(all_pairs["outlet_id"], all_pairs["sku_id"]))}
    for i, row in val_pairs.reset_index(drop=True).iterrows():
        all_prediction[pair_positions[(row["outlet_id"], row["sku_id"])]] = oof_prediction[i]

    test_features = make_features(data["test_pairs"], outlet_features, skus, priors)
    test_baseline = supervised_baseline(val_features, y, test_features)
    test_fallback_log = np.log1p(np.maximum(0.0, test_baseline))
    test_knn_log = knn_log_prediction(
        val_pairs, y, data["test_pairs"], distance, outlet_index, test_fallback_log,
        neighbor_count, temperature,
    )
    test_prediction = np.maximum(0.0, np.expm1(alpha * test_knn_log + (1.0 - alpha) * test_fallback_log))

    categories = create_categories(all_pairs, all_prediction, outlet_features)
    pair_forecasts = all_pairs.copy()
    pair_forecasts["units_per_month"] = all_prediction
    pair_forecasts = pair_forecasts.merge(outlets[["outlet_id", "type", "rep_id"]], on="outlet_id", how="left")
    pair_forecasts = pair_forecasts.merge(skus[["sku_id", "group"]], on="sku_id", how="left")
    pair_forecasts["calibration_log_error_p80"] = pair_forecasts["type"].map(
        lambda value: type_calibration.get(str(value), (global_q80, int(len(val_scored))))[0]
    )
    pair_forecasts["calibration_n"] = pair_forecasts["type"].map(
        lambda value: type_calibration.get(str(value), (global_q80, int(len(val_scored))))[1]
    )
    pair_forecasts["calibration_scope"] = pair_forecasts["type"].map(
        lambda value: "тип точки" if str(value) in type_calibration else "все проверочные пары"
    )
    log_center = np.log1p(np.maximum(0.0, pair_forecasts["units_per_month"].to_numpy(dtype=float)))
    band = pair_forecasts["calibration_log_error_p80"].to_numpy(dtype=float)
    pair_forecasts["lower_80"] = np.maximum(0.0, np.expm1(log_center - band))
    pair_forecasts["upper_80"] = np.maximum(0.0, np.expm1(log_center + band))
    pair_forecasts["units_per_month"] = pair_forecasts["units_per_month"].round(2)
    pair_forecasts[["lower_80", "upper_80", "calibration_log_error_p80"]] = pair_forecasts[["lower_80", "upper_80", "calibration_log_error_p80"]].round(2)
    pair_forecasts = pair_forecasts.merge(categories, on=["outlet_id", "sku_id"], how="left")
    forecast = data["test_pairs"][["outlet_id", "sku_id"]].copy()
    forecast["units_per_month"] = np.round(test_prediction, 2)
    plan = make_plan(all_pairs, all_prediction, pair_summary, outlets, skus, val_pairs, max_new_per_rep)

    output_dir.mkdir(parents=True, exist_ok=True)
    categories.to_csv(output_dir / "categories.csv", index=False, encoding="utf-8")
    pair_forecasts[["outlet_id", "sku_id", "rep_id", "type", "group", "category", "units_per_month", "lower_80", "upper_80", "calibration_n", "calibration_scope", "calibration_log_error_p80"]].to_csv(
        output_dir / "pair_forecasts.csv", index=False, encoding="utf-8"
    )
    forecast.to_csv(output_dir / "forecast.csv", index=False, encoding="utf-8")
    plan.to_csv(output_dir / "plan.csv", index=False, encoding="utf-8")
    report.to_csv(output_dir / "validation_report.csv", index=False, encoding="utf-8")
    write_method(output_dir / "method.md", report, removed_duplicates, alpha, neighbor_count, temperature, len(delivery), len(pair_summary))

    new_counts = plan[plan["action"] == "new"].groupby("rep_id").size()
    new_mask = plan["action"] == "new"
    new_pairs = set(zip(plan.loc[new_mask, "outlet_id"], plan.loc[new_mask, "sku_id"]))
    val_pair_keys = set(zip(val_pairs["outlet_id"], val_pairs["sku_id"]))
    assert len(categories) == len(outlets) * len(skus)
    assert len(forecast) == len(data["test_pairs"])
    assert forecast["units_per_month"].ge(0).all()
    assert set(plan["action"]).issubset({"current", "new", "do_not_sell"})
    assert len(new_counts) == 0 or int(new_counts.max()) <= max_new_per_rep
    assert not (new_pairs & existing)
    assert not (new_pairs & val_pair_keys)
    assert not forecast.duplicated(["outlet_id", "sku_id"]).any()

    print(f"outlets={len(outlets)} skus={len(skus)} reps={len(reps)} shipments={len(data['shipments'])}")
    print(f"validation={len(val_pairs)} test={len(forecast)} exact_duplicates_removed={removed_duplicates}")
    print(f"cv_log_error_multiplier={metric_values(y, oof_prediction)['error_multiplier']:.4f} knn_weight={alpha:.2f} k={neighbor_count} temp={temperature:.2f}")
    print(f"category_rows={len(categories)} plan_rows={len(plan)} new_rows={int((plan['action'] == 'new').sum())}")
    return {"metrics": report, "blend_model_weight": alpha, "duplicates_removed": removed_duplicates}


def starter_baseline(
    pairs: pd.DataFrame,
    outlets: pd.DataFrame,
    skus: pd.DataFrame,
    pair_summary: pd.DataFrame,
) -> np.ndarray:
    outlet_category = outlets[["outlet_id", "type", "is_key_account"]].copy()
    outlet_category["category"] = np.where(
        pd.to_numeric(outlet_category["is_key_account"], errors="coerce").fillna(0).astype(int) == 1,
        "KA", outlet_category["type"].fillna("unknown").astype(str),
    )
    stocked = pair_summary[pair_summary["document_count"] >= 2].merge(
        outlet_category[["outlet_id", "category"]], on="outlet_id", how="left"
    )
    if stocked.empty:
        return np.zeros(len(pairs), dtype=float)
    rate = stocked.groupby(["sku_id", "category"])["units_per_month"].median().rename("rate").reset_index()
    sku_median = stocked.groupby("sku_id")["units_per_month"].median().rename("sku_median").reset_index()
    query = pairs[["outlet_id", "sku_id"]].merge(outlet_category, on="outlet_id", how="left")
    query = query.merge(rate, on=["sku_id", "category"], how="left").merge(sku_median, on="sku_id", how="left")
    return query["rate"].fillna(query["sku_median"]).fillna(0).to_numpy(dtype=float)


def make_validation_report(
    pairs: pd.DataFrame,
    y: np.ndarray,
    oof_prediction: np.ndarray,
    starter_prediction: np.ndarray,
    outlets: pd.DataFrame,
    skus: pd.DataFrame,
) -> pd.DataFrame:
    base = pairs[["outlet_id", "sku_id"]].copy()
    base["actual"] = y
    base["model"] = oof_prediction
    base["starter"] = starter_prediction
    base = base.merge(skus[["sku_id", "group"]], on="sku_id", how="left")
    base = base.merge(outlets[["outlet_id", "type", "locality", "opened_at"]], on="outlet_id", how="left")
    opened = pd.to_datetime(base["opened_at"], errors="coerce")
    base["outlet_age_days"] = (HIST_END - opened).dt.days
    base["new_outlet"] = base["outlet_age_days"].between(0, 180, inclusive="both")
    rows = []
    slices = [("all", base)]
    slices += [(f"group:{k}", g) for k, g in base.groupby("group", sort=True)]
    slices += [(f"type:{k}", g) for k, g in base.groupby("type", sort=True)]
    slices += [("outlets:new_180d", base[base["new_outlet"]])]
    slices += [("outlets:established", base[~base["new_outlet"]])]
    for label, frame in slices:
        if frame.empty:
            continue
        metrics = metric_values(frame["actual"].to_numpy(), frame["model"].to_numpy())
        starter = metric_values(frame["actual"].to_numpy(), frame["starter"].to_numpy())
        rows.append({"slice": label, **metrics, "starter_error_multiplier": starter["error_multiplier"], "starter_wape": starter["wape"]})
    return pd.DataFrame(rows)


def write_method(
    path: Path,
    report: pd.DataFrame,
    duplicates_removed: int,
    alpha: float,
    neighbor_count: int,
    temperature: float,
    delivery_rows: int,
    stocked_pairs: int,
) -> None:
    overall = report[report["slice"] == "all"].iloc[0]
    group_rows = report[report["slice"].str.startswith("group:")]
    type_rows = report[report["slice"].str.startswith("type:")]
    details = "; ".join(
        f"{r['slice'].split(':', 1)[1]} {r['error_multiplier']:.2f}×"
        for _, r in group_rows.iterrows()
    )
    type_details = "; ".join(
        f"{r['slice'].split(':', 1)[1]} {r['error_multiplier']:.2f}×"
        for _, r in type_rows.iterrows()
    )
    text = f"""# Метод решения XCELERATE / metrix

1. **Метод.** Взвешенный KNN отдельно по SKU на размеченных новых постановках `val_pairs`, смешанный с медианой SKU × тип точки. Подбираются k={neighbor_count}, температура {temperature:.2f} и вес KNN {alpha:.2f}. История отгрузок — сигнал сходства, а не универсальное правило связки товаров.
2. **Данные.** Использованы характеристики точек/SKU и 12 месяцев отгрузок. Удалены {duplicates_removed} полных дублей; возвраты уменьшают месячный объём; интервалы без заказа не считаются нулевыми продажами. Месячный объём ограничен 99,5-м перцентилем SKU. После очистки: {delivery_rows:,} строк отгрузки, {stocked_pairs:,} пар с отгрузками.
3. **Категории.** По каждому SKU точки ранжируются по прогнозу: четыре квартиля C1–C4 и отдельная категория KEY для ключевых клиентов.
4. **Ошибка на `val_pairs`.** Пять фиксированных фолдов разделяют точки целиком. Основная ошибка `exp(mean(|ln(1+y)-ln(1+ŷ)|))` — **{overall['error_multiplier']:.3f}×**; WAPE {overall['wape']:.3f}; ±30% {overall['within_30pct']:.3f}; прогноз/факт {overall['forecast_to_actual']:.3f}. Стартовая база: {overall['starter_error_multiplier']:.3f}× и WAPE {overall['starter_wape']:.3f}.
5. **Где модель работает.** Множитель ошибки по группам SKU: {details}. По типам точек: {type_details}. Полные срезы и новые точки — в `validation_report.csv`.
6. **Перекос и новые точки.** Обучающие метки `val_pairs` разделены по `outlet_id`; признаки сходства — тип/район/местность, размер и профиль остальных SKU. Для отсутствующего товара его собственный профиль не переносится.
7. **`do_not_sell`.** Пара блокируется, если прогноз за два месяца ниже `min_pack`; уже размещённая позиция попадает в список после 10 недель без отгрузки или при нулевом нетто-объёме.
8. **Ограничения.** В данных нет продаж с полки и остатков, поэтому отгрузка — лишь приближение спроса. У сетей мало размеченных примеров; крупные значения и короткая история отдельных SKU повышают ошибку.
9. **Диапазон разброса.** `pair_forecasts.csv` содержит прогноз для всех 120 000 пар и ориентировочный диапазон по 80-му перцентилю абсолютной лог-ошибки out-of-fold; для сегментов типа с менее чем 25 примерами используется общий срез. Это эмпирический ориентир, не гарантия. Суммы диапазонов по точке, SKU и ТП не являются калиброванными интервалами агрегатов.
10. **Сравнение.** База из стартового ноутбука и срезы ошибок сохранены в `validation_report.csv`; параметры KNN выбраны по out-of-fold логарифмической ошибке.
11. **Ежемесячное использование.** Обновить CSV и выполнить команду из README. Скрипт пересчитает прогнозы для всех пар, категории и план с текущими, невыгодными и максимум 15 новыми постановками на ТП.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data", help="Path to the bundled case data directory")
    parser.add_argument("--output", type=Path, default=Path("submission"), help="Submission output directory")
    parser.add_argument("--max-new-per-rep", type=int, default=15)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if args.max_new_per_rep < 1 or args.folds < 2:
        parser.error("--max-new-per-rep must be positive and --folds at least 2")
    run(args.data, args.output, max_new_per_rep=args.max_new_per_rep, folds=args.folds)


if __name__ == "__main__":
    main()
