"""Team B: histogram-stump boosting and a validation-only model blend.

All validation predictions are generated with the shared outlet-hash folds.
The script depends only on the project's pandas/numpy environment.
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


def make_features(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[tuple[str, str], float]]:
    outlets = pd.read_csv(data_dir / "outlets.csv", encoding="utf-8-sig")
    skus = pd.read_csv(data_dir / "skus.csv", encoding="utf-8-sig")
    reps = pd.read_csv(data_dir / "reps.csv", encoding="utf-8-sig")
    val = add_folds(pd.read_csv(data_dir / "val_pairs.csv", encoding="utf-8-sig"))
    test = pd.read_csv(data_dir / "test_pairs.csv", encoding="utf-8-sig")

    shipments, clean_outlets = load_clean(data_dir)
    shipments = shipments[shipments["is_sale"]].copy().merge(clean_outlets[["outlet_id", "type"]], on="outlet_id", how="left")
    shipments["month"] = pd.to_datetime(shipments["date"], errors="coerce").dt.to_period("M").astype(str)
    sku_group = skus.set_index("sku_id")["group"]
    shipments["group"] = shipments["sku_id"].map(sku_group)
    monthly = shipments.groupby(["outlet_id", "sku_id", "month"], as_index=False)["units"].sum()
    # ARIMA(1,1,0) trend multiplier on monthly segment demand per outlet.
    # It is only a prior adjustment: new pairs have no local time series.
    month_index = pd.period_range("2025-12", "2026-11", freq="M").astype(str).tolist()
    type_counts = clean_outlets.groupby("type")["outlet_id"].nunique().to_dict()
    market_monthly = shipments.groupby(["month", "sku_id", "type"], as_index=False)["units"].sum()
    arima_factors: dict[tuple[str, str], float] = {}
    for sku_id in skus["sku_id"].astype(str):
        for outlet_type in sorted(clean_outlets["type"].dropna().astype(str).unique()):
            segment = market_monthly[(market_monthly["sku_id"].astype(str) == sku_id) & (market_monthly["type"].astype(str) == outlet_type)]
            series = segment.set_index("month")["units"].reindex(month_index, fill_value=0).to_numpy(dtype=float)
            rate = series / max(1, int(type_counts.get(outlet_type, 0)))
            if int((rate > 0).sum()) < 6 or float(rate.mean()) <= 0:
                arima_factors[(sku_id, outlet_type)] = 1.0
                continue
            z = np.log1p(rate)
            delta = np.diff(z)
            phi = float(np.dot(delta[1:], delta[:-1]) / (np.dot(delta[:-1], delta[:-1]) + 1e-6)) if len(delta) > 1 else 0.0
            phi = float(np.clip(phi, -0.7, 0.7))
            one_step = max(0.0, float(np.expm1(z[-1] + phi * delta[-1])))
            raw_ratio = one_step / float(rate.mean())
            arima_factors[(sku_id, outlet_type)] = float(np.clip(1.0 + 0.4 * (raw_ratio - 1.0), 0.7, 1.3))
    sku_rates = monthly.groupby(["outlet_id", "sku_id"], as_index=False)["units"].sum()
    sku_rates["profile_sku_rate"] = sku_rates["units"] / 12.0
    sku_profile = sku_rates.pivot(index="outlet_id", columns="sku_id", values="profile_sku_rate").fillna(0)
    sku_profile.columns = [f"profile_{s}" for s in sku_profile.columns]

    group_rates = (monthly.merge(skus[["sku_id", "group"]], on="sku_id", how="left")
                   .groupby(["outlet_id", "group"], as_index=False)["units"].sum())
    group_rates["profile_group_rate"] = group_rates["units"] / 12.0
    group_profile = group_rates.pivot(index="outlet_id", columns="group", values="profile_group_rate").fillna(0)
    group_profile.columns = [f"profile_group_{i}" for i in range(len(group_profile.columns))]
    group_name_map = dict(zip(sorted(group_rates["group"].dropna().unique()), group_profile.columns))

    outlet_features = clean_outlets.copy()
    outlet_features = outlet_features.merge(sku_profile.reset_index(), on="outlet_id", how="left")
    outlet_features = outlet_features.merge(group_profile.reset_index(), on="outlet_id", how="left")
    profile_sku_cols = [c for c in outlet_features if c.startswith("profile_S")]
    profile_group_cols = [c for c in outlet_features if c.startswith("profile_group_")]
    outlet_features[profile_sku_cols + profile_group_cols] = outlet_features[profile_sku_cols + profile_group_cols].fillna(0)
    outlet_features["profile_total_rate"] = outlet_features[profile_sku_cols].sum(axis=1)
    outlet_features["profile_sku_count"] = (outlet_features[profile_sku_cols] > 0).sum(axis=1)

    sku_features = skus.copy()
    for col in ("price_kzt", "weight_kg", "min_pack"):
        sku_features[col] = pd.to_numeric(sku_features[col], errors="coerce")
    sku_features["log_price"] = np.log1p(sku_features["price_kzt"].clip(lower=0))
    sku_features["log_pack"] = np.log1p(sku_features["min_pack"].clip(lower=0))
    pair_rows = pd.concat([val[["outlet_id", "sku_id"]], test[["outlet_id", "sku_id"]]], ignore_index=True)
    x = pair_rows.merge(outlet_features, on="outlet_id", how="left").merge(sku_features, on="sku_id", how="left")
    x["sku_type"] = x["sku_id"].astype(str) + "|" + x["type"].astype(str)
    x["sku_district"] = x["sku_id"].astype(str) + "|" + x["district"].astype(str)
    x["type_group"] = x["type"].astype(str) + "|" + x["group"].astype(str)
    x["account_type"] = x["type"].astype(str) + "|" + x["is_key_account"].fillna(0).astype(str)
    x["target_group_history"] = 0.0
    for group, col in group_name_map.items():
        mask = x["group"].eq(group)
        if col in x:
            x.loc[mask, "target_group_history"] = x.loc[mask, col]
    profile_target_cols = [f"profile_{s}" for s in skus["sku_id"].astype(str)]
    x["target_sku_history"] = 0.0
    for sku, col in zip(skus["sku_id"].astype(str), profile_target_cols):
        if col in x:
            x.loc[x["sku_id"].astype(str).eq(sku), "target_sku_history"] = x.loc[x["sku_id"].astype(str).eq(sku), col]

    categorical = ["type", "district", "locality", "rep_id", "sku_id", "group", "sku_type", "sku_district", "type_group", "account_type"]
    x["is_key_account"] = pd.to_numeric(x["is_key_account"], errors="coerce").fillna(0)
    numeric = [c for c in ("area_m2_imp", "checkouts_imp", "is_new_outlet", "is_key_account", "price_kzt", "weight_kg", "min_pack", "log_price", "log_pack", "profile_total_rate", "profile_sku_count", "target_group_history", "target_sku_history") if c in x]
    numeric += [c for c in x if c.startswith("profile_S") or c.startswith("profile_group_")]
    numeric = list(dict.fromkeys(numeric))
    encoded = pd.get_dummies(x[categorical].fillna("unknown").astype(str), columns=categorical, dtype=np.float32)
    numeric_frame = x[numeric].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    numeric_frame = numeric_frame.fillna(numeric_frame.median()).fillna(0).astype(np.float32)
    features = pd.concat([numeric_frame, encoded], axis=1)
    return features, val, test, reps, arima_factors


def quantile_bins(features: pd.DataFrame, max_bins: int = 12) -> np.ndarray:
    """Bin numeric columns without labels; dummies stay binary."""
    arr = np.zeros(features.shape, dtype=np.uint8)
    for j, col in enumerate(features.columns):
        values = features[col].to_numpy(dtype=np.float32)
        unique = np.unique(values)
        if len(unique) <= 2:
            arr[:, j] = (values > 0.5).astype(np.uint8)
        else:
            edges = np.unique(np.quantile(values, np.linspace(0.08, 0.92, max_bins - 1)))
            arr[:, j] = np.searchsorted(edges, values, side="right").astype(np.uint8)
    return arr


def fit_boosted_stumps(x: np.ndarray, y: np.ndarray, rounds: int = 80, learning_rate: float = 0.06) -> tuple[float, list[tuple[int, int, float, float, float]]]:
    """Fit additive depth-1 trees to log demand using histogram split search."""
    base = float(np.mean(y))
    pred = np.full(len(y), base, dtype=np.float64)
    trees: list[tuple[int, int, float, float, float]] = []
    n_bins = int(x.max()) + 1
    for _ in range(rounds):
        residual = y - pred
        parent_loss = float(np.dot(residual, residual))
        best_gain, best = 0.0, None
        for j in range(x.shape[1]):
            bins = x[:, j]
            counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
            sums = np.bincount(bins, weights=residual, minlength=n_bins)
            left_n, left_sum = np.cumsum(counts)[:-1], np.cumsum(sums)[:-1]
            total_n, total_sum = len(y), float(residual.sum())
            right_n, right_sum = total_n - left_n, total_sum - left_sum
            valid = (left_n >= 20) & (right_n >= 20)
            gain = np.full(len(left_n), -np.inf)
            gain[valid] = left_sum[valid] ** 2 / left_n[valid] + right_sum[valid] ** 2 / right_n[valid]
            k = int(np.argmax(gain))
            if gain[k] > best_gain:
                best_gain = float(gain[k])
                best = (j, k, float(left_sum[k] / left_n[k]), float(right_sum[k] / right_n[k]), float(gain[k]))
        if best is None or best_gain < 1e-8:
            break
        j, cut, left_value, right_value, gain_value = best
        left = x[:, j] <= cut
        lv, rv = learning_rate * left_value, learning_rate * right_value
        pred[left] += lv
        pred[~left] += rv
        trees.append((j, cut, lv, rv, gain_value))
    return base, trees


def predict_boosted_stumps(x: np.ndarray, model: tuple[float, list[tuple[int, int, float, float, float]]]) -> np.ndarray:
    base, trees = model
    pred = np.full(len(x), base, dtype=np.float64)
    for j, cut, left, right, _gain in trees:
        pred += np.where(x[:, j] <= cut, left, right)
    return np.maximum(0.0, np.expm1(pred))


def distance_features(frame: pd.DataFrame) -> np.ndarray:
    """Robustly scale continuous features while keeping one-hot mismatches binary."""
    x = frame.to_numpy(dtype=np.float32).copy()
    numeric = {"area_m2_imp", "checkouts_imp", "is_new_outlet", "is_key_account", "price_kzt", "weight_kg", "min_pack", "log_price", "log_pack", "profile_total_rate", "profile_sku_count", "target_group_history", "target_sku_history"}
    for j, name in enumerate(frame.columns):
        if name in numeric or name.startswith("profile_"):
            col = x[:, j]
            med = float(np.median(col))
            q25, q75 = np.quantile(col, [0.25, 0.75])
            scale = float(q75 - q25)
            if scale <= 1e-6:
                scale = float(np.std(col)) or 1.0
            x[:, j] = np.clip((col - med) / scale, -4, 4)
    # Remove constant dimensions so a large block of shared zeroes does not
    # dilute distances between stores.
    keep = np.std(x, axis=0) > 1e-6
    return x[:, keep]


def predict_nearest_outlets(train_x: np.ndarray, train_y: np.ndarray, train_sku: pd.Series,
                            query_x: np.ndarray, query_sku: pd.Series, k: int = 10,
                            temperature: float = 0.45) -> np.ndarray:
    """Same-SKU nearest outlet transfer in log-demand space."""
    result = np.zeros(len(query_sku), dtype=float)
    train_sku = train_sku.astype(str).to_numpy()
    query_sku = query_sku.astype(str).to_numpy()
    train_log = np.log1p(np.maximum(train_y, 0))
    for sku in sorted(set(query_sku)):
        qi = np.flatnonzero(query_sku == sku)
        ti = np.flatnonzero(train_sku == sku)
        if not len(ti):
            continue
        delta = query_x[qi, None, :] - train_x[None, ti, :]
        distances = np.sqrt(np.mean(delta * delta, axis=2))
        order = np.argsort(distances, axis=1, kind="stable")[:, :min(k, len(ti))]
        nearest_dist = np.take_along_axis(distances, order, axis=1)
        labels = train_log[ti][order]
        weights = np.exp(-(nearest_dist - nearest_dist[:, :1]) / max(temperature, 1e-6))
        log_pred = (weights * labels).sum(axis=1) / weights.sum(axis=1)
        result[qi] = np.maximum(0.0, np.expm1(log_pred))
    return result


def predict_segment_prior(train: pd.DataFrame, y: np.ndarray, query: pd.DataFrame) -> np.ndarray:
    frame = train[["sku_id", "type", "group"]].copy()
    frame["target"] = y
    frame["target_log"] = np.log1p(np.maximum(y, 0))
    item_type = frame.groupby(["sku_id", "type"])["target_log"].median()
    item = frame.groupby("sku_id")["target_log"].median()
    group = frame.groupby("group")["target_log"].median()
    global_median = float(frame["target_log"].median())
    values = []
    for row in query[["sku_id", "type", "group"]].itertuples(index=False, name=None):
        sku, typ, grp = row
        z = item_type.get((sku, typ), item.get(sku, group.get(grp, global_median)))
        values.append(max(0.0, float(np.expm1(z))))
    return np.asarray(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="локальный OOF CSV")
    parser.add_argument("--test-out", type=Path, default=None, help="путь для 4 000 test-прогнозов")
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    args = parser.parse_args()

    features, val, test, _, arima_factors = make_features(args.data)
    bins = quantile_bins(features)
    neighbor_features = distance_features(features)
    n_val = len(val)
    target = pd.to_numeric(val["units_per_month"], errors="raise").to_numpy(dtype=float)
    val_x, test_x = bins[:n_val], bins[n_val:]
    val_info = val.merge(pd.read_csv(args.data / "outlets.csv", encoding="utf-8-sig")[["outlet_id", "type", "rep_id"]], on="outlet_id")
    val_info = val_info.merge(pd.read_csv(args.data / "skus.csv", encoding="utf-8-sig")[["sku_id", "group"]], on="sku_id")
    val_info["arima_factor"] = [arima_factors.get((str(s), str(t)), 1.0) for s, t in zip(val_info["sku_id"], val_info["type"])]
    models = {name: np.zeros(n_val, dtype=float) for name in ("boost", "prior", "blend", "arima_prior", "arima_blend", "arima_light_mix", "neighbors", "neighbor_blend")}
    importance = np.zeros(features.shape[1], dtype=float)
    for fold in range(N_FOLDS):
        hold = val["fold"].to_numpy() == fold
        train_mask = ~hold
        model = fit_boosted_stumps(val_x[train_mask], np.log1p(target[train_mask]), args.rounds, args.learning_rate)
        boost = predict_boosted_stumps(val_x[hold], model)
        prior = predict_segment_prior(val_info.loc[train_mask], target[train_mask], val_info.loc[hold])
        neighbors = predict_nearest_outlets(
            neighbor_features[:n_val][train_mask], target[train_mask], val["sku_id"].loc[train_mask],
            neighbor_features[:n_val][hold], val["sku_id"].loc[hold],
        )
        factor = val_info.loc[hold, "arima_factor"].to_numpy(dtype=float)
        arima_prior = prior * factor
        models["boost"][hold] = boost
        models["prior"][hold] = prior
        models["blend"][hold] = 0.65 * boost + 0.35 * prior
        models["arima_prior"][hold] = arima_prior
        models["arima_blend"][hold] = 0.65 * boost + 0.35 * arima_prior
        models["arima_light_mix"][hold] = 0.65 * boost + 0.25 * prior + 0.10 * arima_prior
        models["neighbors"][hold] = neighbors
        models["neighbor_blend"][hold] = 0.50 * boost + 0.25 * prior + 0.25 * neighbors
        for j, _cut, _left, _right, gain in model[1]:
            importance[j] += gain
        print(f"fold={fold} train={int(train_mask.sum())} holdout={int(hold.sum())} trees={len(model[1])}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_names = {"blend": "oof_blend.csv", "boost": "oof_boost.csv", "prior": "oof_prior.csv", "arima_prior": "oof_arima.csv", "arima_blend": "oof_arima_blend.csv", "arima_light_mix": "oof_arima_light_mix.csv", "neighbors": "oof_neighbors.csv", "neighbor_blend": args.out.name}
    for name, values in models.items():
        pd.DataFrame({"outlet_id": val["outlet_id"], "sku_id": val["sku_id"], "pred": values}).to_csv(args.out.with_name(out_names[name]), index=False)
    comparison = val_info[["outlet_id", "sku_id", "fold", "type", "group", "rep_id", "units_per_month", "arima_factor"]].copy()
    for name, values in models.items():
        comparison["pred_" + name] = values
    comparison.to_csv(args.out.with_name("oof_comparison.csv"), index=False)
    importance_rows = pd.DataFrame({"feature": features.columns, "gain": importance / N_FOLDS})
    importance_rows = importance_rows.sort_values("gain", ascending=False)
    importance_rows.to_csv(args.out.with_name("feature_importance.csv"), index=False)

    if args.test_out:
        full = pd.concat([val_info, test.merge(pd.read_csv(args.data / "outlets.csv", encoding="utf-8-sig")[["outlet_id", "type"]], on="outlet_id").merge(pd.read_csv(args.data / "skus.csv", encoding="utf-8-sig")[["sku_id", "group"]], on="sku_id")], ignore_index=True)
        full["arima_factor"] = [arima_factors.get((str(s), str(t)), 1.0) for s, t in zip(full["sku_id"], full["type"])]
        final_model = fit_boosted_stumps(val_x, np.log1p(target), args.rounds, args.learning_rate)
        test_pred = predict_boosted_stumps(test_x, final_model)
        test_prior = predict_segment_prior(val_info, target, full.iloc[n_val:])
        test_arima_prior = test_prior * full.iloc[n_val:]["arima_factor"].to_numpy(dtype=float)
        test_neighbors = predict_nearest_outlets(
            neighbor_features[:n_val], target, val["sku_id"], neighbor_features[n_val:], test["sku_id"],
        )
        test_models = {
            "boost": test_pred,
            "prior": test_prior,
            "blend": 0.65 * test_pred + 0.35 * test_prior,
            "arima_prior": test_arima_prior,
            "arima_blend": 0.65 * test_pred + 0.35 * test_arima_prior,
            "arima_light_mix": 0.65 * test_pred + 0.25 * test_prior + 0.10 * test_arima_prior,
            "neighbors": test_neighbors,
            "neighbor_blend": 0.50 * test_pred + 0.25 * test_prior + 0.25 * test_neighbors,
        }
        args.test_out.parent.mkdir(parents=True, exist_ok=True)
        test_compare = test[["outlet_id", "sku_id"]].copy()
        for name, values in test_models.items():
            test_compare["pred_" + name] = values
        test_compare.to_csv(args.test_out.with_name("forecast_comparison.csv"), index=False)
        pd.DataFrame({"outlet_id": test["outlet_id"], "sku_id": test["sku_id"], "pred": test_models["neighbor_blend"]}).to_csv(args.test_out, index=False)
        pd.DataFrame({"outlet_id": test["outlet_id"], "sku_id": test["sku_id"], "pred": test_models["arima_blend"]}).to_csv(args.test_out.with_name("forecast_arima_blend.csv"), index=False)
    print(f"wrote {len(val)} OOF predictions per model to {args.out.parent}; model comparison: {args.out.with_name('oof_comparison.csv')}")


if __name__ == "__main__":
    main()
