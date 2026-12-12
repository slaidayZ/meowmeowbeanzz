"""Build a standalone before/after dashboard from the Xcelerate case and outputs."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
from pathlib import Path

import pandas as pd
import numpy as np


def read_case_tables(data_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Read untouched case files and the separately generated cleaned copies."""
    names = ("outlets", "skus", "reps", "shipments", "shipments_monthly", "val_pairs", "test_pairs")
    missing = [f"{name}.csv" for name in names if not (data_dir / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing bundled case data in {data_dir}: {', '.join(missing)}")
    raw = {name: pd.read_csv(data_dir / f"{name}.csv", encoding="utf-8-sig") for name in names}

    clean_dir = data_dir / "cleaned"
    cleaned = {}
    for name, frame in raw.items():
        clean_path = clean_dir / f"{name}.csv"
        if clean_path.is_file():
            cleaned[name] = pd.read_csv(clean_path, encoding="utf-8-sig")
        else:
            cleaned[name] = frame.drop_duplicates().copy()
            for column in cleaned[name].select_dtypes(include="object").columns:
                cleaned[name][column] = cleaned[name][column].map(lambda value: value.strip() if isinstance(value, str) else value)
    return raw, cleaned


def build_data_audit(raw: dict[str, pd.DataFrame], cleaned: dict[str, pd.DataFrame]) -> dict:
    file_rows = []
    missing_rows = []
    for name, frame in raw.items():
        after = cleaned[name]
        file_rows.append({
            "file": f"{name}.csv", "rows_before": int(len(frame)),
            "duplicates_removed": int(len(frame) - len(after)), "rows_after": int(len(after)),
            "missing_before": int(frame.isna().sum().sum()), "missing_after": int(after.isna().sum().sum()),
            "columns": int(len(frame.columns)),
        })
        for column, count in frame.isna().sum().items():
            if count:
                missing_rows.append({"file": f"{name}.csv", "column": str(column), "missing": int(count), "percent": round(float(count / len(frame) * 100), 2) if len(frame) else 0})

    raw_ship = raw["shipments"].copy()
    clean_ship = cleaned["shipments"].copy()
    for frame in (raw_ship, clean_ship):
        frame["units"] = pd.to_numeric(frame["units"], errors="coerce")
        frame["amount_kzt"] = pd.to_numeric(frame["amount_kzt"], errors="coerce")
    def shipment_summary(frame: pd.DataFrame) -> dict:
        deliveries = frame[(frame.doc_type == "отгрузка") & (frame.units > 0)]
        returns = frame[(frame.doc_type == "возврат") & (frame.units < 0)]
        return {
            "rows": int(len(frame)), "deliveries": int(len(deliveries)),
            "delivery_units": float(deliveries.units.sum()), "delivery_amount_kzt": float(deliveries.amount_kzt.sum()),
            "return_rows": int(len(returns)), "return_units": float(returns.units.sum()),
            "zero_unit_rows": int(frame.units.eq(0).sum()),
            "outlet_sku_pairs": int(frame[["outlet_id", "sku_id"]].drop_duplicates().shape[0]),
        }
    original_ids = set(raw["outlets"]["outlet_id"].dropna())
    original_skus = set(raw["skus"]["sku_id"].dropna())
    refs = {
        "unknown_outlets": int((~clean_ship.outlet_id.isin(original_ids)).sum()),
        "unknown_skus": int((~clean_ship.sku_id.isin(original_skus)).sum()),
        "duplicate_outlet_keys": int(raw["outlets"].duplicated(["outlet_id"]).sum()),
        "duplicate_sku_keys": int(raw["skus"].duplicated(["sku_id"]).sum()),
        "duplicate_rep_keys": int(raw["reps"].duplicated(["rep_id"]).sum()),
    }
    duplicate_mask = raw_ship.duplicated(keep="first")
    duplicate_rows = raw_ship.loc[duplicate_mask].head(3000).fillna("").to_dict(orient="records")
    return {
        "files": file_rows, "missing": sorted(missing_rows, key=lambda r: (-r["missing"], r["file"], r["column"])),
        "shipment_before": shipment_summary(raw_ship), "shipment_after": shipment_summary(clean_ship),
        "references": refs, "duplicate_rows": duplicate_rows,
        "duplicate_rows_total": int(duplicate_mask.sum()),
    }


def build_data(data_dir: Path, submission: Path) -> dict:
    raw_tables, clean_tables = read_case_tables(data_dir)
    audit = build_data_audit(raw_tables, clean_tables)
    outlets = clean_tables["outlets"].copy()
    skus = clean_tables["skus"].copy()
    reps = clean_tables["reps"].copy()
    shipments = clean_tables["shipments"].copy()
    val = clean_tables["val_pairs"].copy()
    test = clean_tables["test_pairs"].copy()

    categories = pd.read_csv(submission / "categories.csv", encoding="utf-8-sig")
    forecast = pd.read_csv(submission / "forecast.csv", encoding="utf-8-sig")
    report = pd.read_csv(submission / "validation_report.csv", encoding="utf-8-sig")
    all_forecasts = pd.read_csv(submission / "pair_forecasts.csv", encoding="utf-8-sig")
    all_forecasts = all_forecasts.merge(skus[["sku_id", "name"]], on="sku_id", how="left")
    all_forecasts = all_forecasts.merge(reps[["rep_id", "rep_name"]], on="rep_id", how="left")
    type_validation_for_confidence = report[report.slice.astype(str).str.startswith("type:")].copy()
    type_validation_for_confidence["type"] = type_validation_for_confidence.slice.str.replace("^type:", "", regex=True)
    all_forecasts = all_forecasts.merge(
        type_validation_for_confidence[["type", "n", "error_multiplier", "wape"]].rename(
            columns={"n": "validation_n", "error_multiplier": "validation_error_multiplier", "wape": "validation_wape"}
        ), on="type", how="left"
    )
    plan = pd.read_csv(submission / "plan.csv", encoding="utf-8-sig")

    raw_shipment_row_count = len(raw_tables["shipments"])
    shipments["date"] = pd.to_datetime(shipments["date"], errors="coerce")
    shipments["units"] = pd.to_numeric(shipments["units"], errors="coerce").fillna(0)
    shipments["amount_kzt"] = pd.to_numeric(shipments["amount_kzt"], errors="coerce").fillna(0)
    deliveries = shipments[(shipments.doc_type == "отгрузка") & (shipments.units > 0)].copy()
    returns = shipments[(shipments.doc_type == "возврат") & (shipments.units < 0)].copy()
    deliveries["month"] = deliveries.date.dt.to_period("M").astype(str)
    returns["month"] = returns.date.dt.to_period("M").astype(str)

    # Cleaned history rates match the solution's logic, including its per-SKU cap.
    gross_month = deliveries.groupby(["outlet_id", "sku_id", "month"], as_index=False).agg(gross=("units", "sum"))
    return_month = returns.groupby(["outlet_id", "sku_id", "month"], as_index=False).agg(return_units=("units", "sum"))
    monthly = gross_month.merge(return_month, on=["outlet_id", "sku_id", "month"], how="outer").fillna({"gross": 0, "return_units": 0})
    sku_cap = gross_month.groupby("sku_id").gross.quantile(0.995)
    monthly["net"] = (monthly.gross + monthly.return_units).clip(lower=0)
    monthly["net"] = monthly.net.clip(upper=monthly.sku_id.map(sku_cap).fillna(monthly.net))
    pair_monthly = monthly.groupby(["outlet_id", "sku_id"], as_index=False).agg(
        cleaned_net_units=("net", "sum"), gross_units=("gross", "sum"), return_units=("return_units", "sum")
    )
    pair_dates = deliveries.groupby(["outlet_id", "sku_id"], as_index=False).agg(
        first_date=("date", "min"), last_date=("date", "max"),
    )
    history = pair_monthly.merge(pair_dates, on=["outlet_id", "sku_id"], how="left")
    end = pd.Timestamp("2026-11-29")
    start_month = history.first_date.dt.to_period("M")
    history["months_observed"] = ((end.year - start_month.dt.year) * 12 + (end.month - start_month.dt.month) + 1).clip(lower=1)
    history["historical_monthly_units"] = history.cleaned_net_units / history.months_observed
    history["last_date"] = history.last_date.dt.strftime("%Y-%m-%d")

    shipment_by_outlet = deliveries.groupby("outlet_id", as_index=False).agg(
        delivered_units_12m=("units", "sum"), delivered_amount_12m=("amount_kzt", "sum"),
    ).merge(returns.groupby("outlet_id", as_index=False).agg(
        returned_units_12m=("units", "sum"), returned_amount_12m=("amount_kzt", "sum"),
    ), on="outlet_id", how="outer")
    shipment_by_outlet[["delivered_units_12m", "delivered_amount_12m", "returned_units_12m", "returned_amount_12m"]] = shipment_by_outlet[["delivered_units_12m", "delivered_amount_12m", "returned_units_12m", "returned_amount_12m"]].fillna(0)
    outlet_history = history.groupby("outlet_id", as_index=False).agg(
        stocked_skus=("sku_id", "nunique"), historical_monthly_units=("historical_monthly_units", "sum"),
    )
    outlet_plan = plan[plan.action == "new"].groupby("outlet_id", as_index=False).agg(
        recommended_new_skus=("sku_id", "nunique"), planned_new_units_month=("units", "sum"), planned_new_amount_month=("amount_kzt", "sum"),
    )
    outlet_forecast = forecast.groupby("outlet_id", as_index=False).agg(
        test_forecast_pairs=("sku_id", "nunique"), test_forecast_units_month=("units_per_month", "sum"),
    )
    outlet_status = plan.pivot_table(index="outlet_id", columns="action", values="sku_id", aggfunc="count", fill_value=0).reset_index()
    outlets = (outlets.merge(shipment_by_outlet, on="outlet_id", how="left")
               .merge(outlet_history, on="outlet_id", how="left")
               .merge(outlet_plan, on="outlet_id", how="left")
               .merge(outlet_forecast, on="outlet_id", how="left")
               .merge(outlet_status, on="outlet_id", how="left"))
    numeric_defaults = ["delivered_units_12m", "delivered_amount_12m", "returned_units_12m", "returned_amount_12m", "stocked_skus", "historical_monthly_units", "recommended_new_skus", "planned_new_units_month", "planned_new_amount_month", "test_forecast_pairs", "test_forecast_units_month", "current", "new", "do_not_sell"]
    for c in numeric_defaults:
        if c not in outlets:
            outlets[c] = 0
        outlets[c] = pd.to_numeric(outlets[c], errors="coerce").fillna(0)
    outlets["projected_monthly_reference"] = outlets.historical_monthly_units + outlets.planned_new_units_month
    outlets["net_delivered_units_12m"] = outlets.delivered_units_12m + outlets.returned_units_12m
    outlets["has_coordinates"] = False

    shipment_by_sku = deliveries.groupby("sku_id", as_index=False).agg(
        delivered_units_12m=("units", "sum"), delivered_amount_12m=("amount_kzt", "sum"), outlets_with_delivery=("outlet_id", "nunique"),
    ).merge(returns.groupby("sku_id", as_index=False).agg(
        returned_units_12m=("units", "sum"), returned_amount_12m=("amount_kzt", "sum"),
    ), on="sku_id", how="outer")
    sku_history = history.groupby("sku_id", as_index=False).historical_monthly_units.sum()
    sku_plan = plan[plan.action == "new"].groupby("sku_id", as_index=False).agg(
        recommended_new_outlets=("outlet_id", "nunique"), planned_new_units_month=("units", "sum"), planned_new_amount_month=("amount_kzt", "sum"),
    )
    sku_forecast = forecast.groupby("sku_id", as_index=False).agg(
        test_forecast_pairs=("outlet_id", "nunique"), test_forecast_units_month=("units_per_month", "sum"),
    )
    skus = (skus.merge(shipment_by_sku, on="sku_id", how="left")
            .merge(sku_history, on="sku_id", how="left")
            .merge(sku_plan, on="sku_id", how="left")
            .merge(sku_forecast, on="sku_id", how="left"))
    sku_numeric = ["delivered_units_12m", "delivered_amount_12m", "outlets_with_delivery", "returned_units_12m", "returned_amount_12m", "historical_monthly_units", "recommended_new_outlets", "planned_new_units_month", "planned_new_amount_month", "test_forecast_pairs", "test_forecast_units_month"]
    for c in sku_numeric:
        if c not in skus:
            skus[c] = 0
        skus[c] = pd.to_numeric(skus[c], errors="coerce").fillna(0)
    skus["projected_monthly_reference"] = skus.historical_monthly_units + skus.planned_new_units_month
    skus["net_delivered_units_12m"] = skus.delivered_units_12m + skus.returned_units_12m

    # Every outlet × SKU pair is listed. Forecast values are present only for test_pairs.
    pairs = outlets[["outlet_id", "type", "district", "locality", "rep_id"]].merge(
        skus[["sku_id", "name", "group"]], how="cross"
    )
    pairs = pairs.merge(history[["outlet_id", "sku_id", "gross_units", "return_units", "historical_monthly_units", "last_date"]], on=["outlet_id", "sku_id"], how="left")
    pairs = pairs.merge(categories, on=["outlet_id", "sku_id"], how="left")
    pairs = pairs.merge(forecast, on=["outlet_id", "sku_id"], how="left")
    pairs = pairs.merge(plan[["outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]], on=["outlet_id", "sku_id"], how="left")
    pairs["action"] = pairs.action.fillna("")
    pairs["gross_units"] = pairs.gross_units.fillna(0)
    pairs["return_units"] = pairs.return_units.fillna(0)
    pairs["historical_monthly_units"] = pairs.historical_monthly_units.fillna(0)
    for col in ("units_per_month", "units", "amount_kzt", "kg"):
        pairs[col] = pairs[col].map(lambda value: None if pd.isna(value) else float(value))
    pairs["last_date"] = pairs.last_date.fillna("")
    pairs["reason"] = pairs.reason.fillna("")

    months = deliveries.groupby("month", as_index=False).agg(
        units=("units", "sum"), amount_kzt=("amount_kzt", "sum")
    ).sort_values("month")
    group_stats = (deliveries.merge(skus[["sku_id", "group"]], on="sku_id", how="left")
                   .groupby("group", as_index=False).amount_kzt.sum().sort_values("amount_kzt", ascending=False))
    top_skus = (deliveries.groupby("sku_id", as_index=False).amount_kzt.sum()
                .merge(skus[["sku_id", "name"]], on="sku_id", how="left")
                .sort_values("amount_kzt", ascending=False).head(10))
    outlet_type_counts = outlets.groupby("type").size().sort_values(ascending=False)
    penetration_src = history[["outlet_id", "sku_id"]].drop_duplicates().merge(outlets[["outlet_id", "type"]], on="outlet_id").merge(skus[["sku_id", "group"]], on="sku_id")
    penetration_n = penetration_src.groupby(["type", "group"]).outlet_id.nunique().unstack(fill_value=0)
    type_n = outlets.groupby("type").outlet_id.nunique()
    penetration = penetration_n.div(type_n, axis=0).fillna(0).mul(100)

    type_history = outlets.groupby("type", as_index=False).agg(
        outlets_count=("outlet_id", "nunique"),
        historical_monthly_units_sum=("historical_monthly_units", "sum"),
        new_plan_units_month=("planned_new_units_month", "sum"),
        new_plan_amount_month=("planned_new_amount_month", "sum"),
        new_plan_count=("recommended_new_skus", "sum"),
        forecast_pairs=("test_forecast_pairs", "sum"),
        test_forecast_units_month=("test_forecast_units_month", "sum"),
    )
    type_history["historical_avg_units_month_per_outlet"] = type_history.historical_monthly_units_sum / type_history.outlets_count.clip(lower=1)
    type_history["scenario_units_month"] = type_history.historical_monthly_units_sum + type_history.new_plan_units_month
    type_history["scenario_amount_month"] = type_history.new_plan_amount_month
    type_validation = report[report.slice.astype(str).str.startswith("type:")].copy()
    type_validation["type"] = type_validation.slice.str.replace("^type:", "", regex=True)
    type_stats = type_history.merge(type_validation, on="type", how="left")
    type_stats = type_stats.sort_values(["error_multiplier", "type"], na_position="last")

    validation_row = report[report.slice == "all"].iloc[0].to_dict() if (report.slice == "all").any() else {}
    action_counts = plan.action.value_counts().to_dict()
    test_details = (forecast.merge(outlets[["outlet_id", "type", "district", "rep_id"]], on="outlet_id", how="left")
                    .merge(skus[["sku_id", "name", "group", "price_kzt", "min_pack"]], on="sku_id", how="left")
                    .merge(plan[["outlet_id", "sku_id", "action", "reason"]], on=["outlet_id", "sku_id"], how="left")
                    .merge(history[["outlet_id", "sku_id", "historical_monthly_units", "last_date"]], on=["outlet_id", "sku_id"], how="left")
                    .merge(sku_history.rename(columns={"historical_monthly_units": "sku_historical_monthly_units"}), on="sku_id", how="left")
                    .merge(categories[["outlet_id", "sku_id", "category"]], on=["outlet_id", "sku_id"], how="left")
                    .merge(type_validation[["type", "n", "error_multiplier", "wape"]].rename(columns={"n": "validation_n", "error_multiplier": "type_error_multiplier", "wape": "type_wape"}), on="type", how="left"))
    test_details["last_date"] = test_details.last_date.fillna("")
    test_details["category"] = test_details.category.fillna("")
    test_details["forecast_amount_kzt_month"] = test_details.units_per_month * test_details.price_kzt
    test_details["units_2_months"] = test_details.units_per_month * 2
    test_details["pack_ratio"] = test_details.units_2_months / test_details.min_pack.replace(0, pd.NA)
    test_details["units_month_to_pack"] = ((test_details.min_pack - test_details.units_2_months).clip(lower=0) / 2)
    test_details["units_shortfall_2m"] = (test_details.min_pack - test_details.units_2_months).clip(lower=0)
    test_details["pack_status"] = (test_details.units_2_months >= test_details.min_pack).map({True: "Партия покрывается", False: "Ниже min_pack"})
    test_details["plan_action"] = test_details.action.fillna("без действия")
    test_details["plan_reason"] = test_details.reason.fillna("")
    type_forecast = test_details.groupby("type", as_index=False).agg(
        pairs=("sku_id", "size"), forecast_mean=("units_per_month", "mean"), forecast_median=("units_per_month", "median"),
        forecast_p90=("units_per_month", lambda values: values.quantile(.9)),
        total_forecast=("units_per_month", "sum"), pack_pass=("pack_ratio", lambda values: int((values >= 1).sum())),
        new_recommendations=("action", lambda values: int((values == "new").sum())),
    )
    type_forecast["pack_pass_pct"] = type_forecast.pack_pass / type_forecast.pairs.clip(lower=1) * 100
    bins = [-float("inf"), 3, 6, 10, 20, 50, 100, float("inf")]
    bin_labels = ["до 3", "3–6", "6–10", "10–20", "20–50", "50–100", "100 и больше"]
    forecast_distribution = pd.cut(forecast.units_per_month, bins=bins, labels=bin_labels, right=False).value_counts(sort=False)
    action_status = test_details.plan_action.value_counts().to_dict()
    forecast_summary = {
        "n": int(len(test_details)), "mean": float(forecast.units_per_month.mean()),
        "median": float(forecast.units_per_month.median()), "p90": float(forecast.units_per_month.quantile(.9)),
        "max": float(forecast.units_per_month.max()), "pack_pass": int(test_details.pack_status.eq("Партия покрывается").sum()),
        "pack_pass_pct": float(test_details.pack_status.eq("Партия покрывается").mean() * 100),
        "plan_new": int(action_status.get("new", 0)), "plan_do_not_sell": int(action_status.get("do_not_sell", 0)),
        "plan_no_action": int(action_status.get("без действия", 0)),
        "mismatch_do_not_sell": int((test_details.pack_status.eq("Партия покрывается") & test_details.plan_action.eq("do_not_sell")).sum()),
        "mismatch_low_but_new": int((test_details.pack_status.eq("Ниже min_pack") & test_details.plan_action.eq("new")).sum()),
    }
    test_details["plan_reason"] = test_details.plan_reason.fillna("")
    return {
        "kpis": {
            "outlets": int(outlets.outlet_id.nunique()), "skus": int(skus.sku_id.nunique()), "reps": int(reps.rep_id.nunique()),
            "shipment_rows_raw": int(raw_shipment_row_count),
            "shipment_rows_clean": int(len(shipments)), "val_pairs": int(len(val)), "test_pairs": int(len(test)),
            "first_month": str(months.month.iloc[0]), "last_month": str(months.month.iloc[-1]),
            "recommendations_new": int(action_counts.get("new", 0)), "recommendations_current": int(action_counts.get("current", 0)),
            "recommendations_blocked": int(action_counts.get("do_not_sell", 0)),
            "monthly_history_units": float(outlets.historical_monthly_units.sum()),
            "planned_new_units_month": float(plan.loc[plan.action == "new", "units"].sum()),
            "projected_monthly_reference": float(outlets.projected_monthly_reference.sum()),
            "validation_error": float(validation_row.get("error_multiplier", 0)),
            "baseline_error": float(validation_row.get("starter_error_multiplier", 0)),
            "validation_wape": float(validation_row.get("wape", 0)),
        },
        "outlet_types": [[str(k), int(v)] for k, v in outlet_type_counts.items()],
        "monthly": months.to_dict(orient="records"),
        "groups": group_stats.to_dict(orient="records"),
        "top_skus": [{"label": f"{r.sku_id} · {r['name']}", "amount_kzt": float(r.amount_kzt)} for _, r in top_skus.iterrows()],
        "penetration": {"types": [str(x) for x in penetration.index], "groups": [str(x) for x in penetration.columns], "values": [[round(float(x), 1) for x in row] for row in penetration.to_numpy()]},
        "type_stats": type_stats.fillna("").to_dict(orient="records"),
        "type_forecast": type_forecast.to_dict(orient="records"),
        "forecast_summary": forecast_summary,
        "forecast_distribution": [{"label": str(index), "value": int(value)} for index, value in forecast_distribution.items()],
        "audit": audit,
        "test_forecasts": test_details[["outlet_id", "type", "district", "rep_id", "sku_id", "name", "group", "category", "units_per_month", "forecast_amount_kzt_month", "units_2_months", "min_pack", "pack_ratio", "units_month_to_pack", "units_shortfall_2m", "pack_status", "historical_monthly_units", "sku_historical_monthly_units", "last_date", "validation_n", "type_error_multiplier", "type_wape", "plan_action", "plan_reason"]].to_dict(orient="records"),
        "all_forecasts": all_forecasts.fillna("").to_dict(orient="records"),
        "outlet_rows": outlets.astype(object).where(pd.notna(outlets), "").to_dict(orient="records"),
        "sku_rows": skus.astype(object).where(pd.notna(skus), "").to_dict(orient="records"),
        "pair_rows": pairs[["outlet_id", "sku_id", "name", "group", "type", "district", "locality", "rep_id", "gross_units", "return_units", "historical_monthly_units", "last_date", "category", "units_per_month", "action", "units", "amount_kzt", "kg", "reason"]].values.tolist(),
        "validation": report.fillna("").to_dict(orient="records"),
        "column_help": {
            "historical": "История отгрузок из архива (после удаления точных дублей). Это поставки магазину, не продажи покупателям.",
            "forecast": "Прогноз units_per_month есть только для 4 000 пар из test_pairs.csv. Пусто означает, что кейс не просил прогноз для этой пары.",
            "after": "Оценка после: исторический среднемесячный темп плюс новые постановки из plan.csv. Это сценарий плана, а не фактические продажи.",
            "coordinates": "В исходных данных нет широты, долготы и адресов. Есть только код района и тип местности.",
        },
    }


PAGE = r'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Xcelerate · данные и прогноз</title><style>
:root{--ink:#14251f;--muted:#66746d;--line:#e1e9e3;--paper:#f3f7f3;--green:#176b50;--deep:#123c30;--lime:#b5e66a;--orange:#dc8740;--blue:#537dae;--red:#ad4b45}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.45 "Segoe UI",Arial,sans-serif}main{max-width:1440px;margin:auto;padding:24px}.hero{background:var(--deep);border-radius:22px;color:white;padding:28px 32px;position:relative;overflow:hidden}.eyebrow{color:#c6e998;text-transform:uppercase;letter-spacing:.13em;font-weight:700;font-size:11px}.hero h1{font-size:clamp(27px,4vw,41px);line-height:1.05;margin:10px 0}.hero p{max-width:850px;color:#d7e8df;margin:8px 0 0}.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:17px 0}.tab{border:1px solid var(--line);background:#fff;color:var(--ink);padding:10px 15px;border-radius:11px;cursor:pointer;font-weight:650;text-decoration:none;display:inline-block}.tab.active{background:var(--green);border-color:var(--green);color:#fff}.pane{display:none}.pane.active{display:block}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:11px;margin:12px 0 18px}.card,.kpi,.note{background:#fff;border:1px solid var(--line);border-radius:15px}.kpi{padding:14px}.kpi strong{display:block;font-size:24px;color:var(--green);line-height:1.2}.kpi span{font-size:11px;color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.card{padding:17px 19px;min-width:0}.card h2{font-size:17px;margin:0 0 3px}.sub{font-size:11px;color:var(--muted);margin:0 0 12px}.wide{grid-column:1/-1}.canvas{height:260px}.canvas.tall{height:330px}canvas{width:100%;height:100%;display:block}.table-card{padding:0;overflow:hidden}.table-head{padding:17px 18px 11px}.controls{display:flex;gap:8px;flex-wrap:wrap;padding:0 18px 13px}.controls input,.controls select{border:1px solid #d6e0d8;background:#fff;border-radius:9px;padding:9px 10px;font:inherit;min-width:140px}.controls input{flex:1}.controls button,.download{border:1px solid #c9d8cc;background:#f7faf7;border-radius:9px;padding:9px 12px;cursor:pointer;font-weight:600;color:var(--green)}.table-wrap{overflow:auto;max-height:66vh;border-top:1px solid var(--line)}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:12px}th,td{padding:9px 10px;border-bottom:1px solid #edf1ed;text-align:right}th{position:sticky;top:0;background:#edf4ee;color:#45574d;z-index:1;font-size:11px}th:first-child,td:first-child{text-align:left}td.left{text-align:left}tbody tr:hover{background:#f4f9f3}td.link{color:var(--green);font-weight:700;cursor:pointer;text-decoration:underline}.tag{display:inline-block;border-radius:100px;background:#edf3ee;padding:3px 8px;font-size:10px}.tag.new{background:#e4f4d2;color:#295b23}.tag.current{background:#deeee8;color:#16573e}.tag.do_not_sell{background:#fae8e5;color:#903d37}.paging{display:flex;gap:9px;align-items:center;justify-content:flex-end;padding:11px 18px;color:var(--muted);font-size:12px}.paging button{border:1px solid var(--line);background:#fff;padding:6px 11px;border-radius:7px;cursor:pointer}.note{padding:15px 18px;margin:14px 0;border-left:4px solid var(--orange);color:var(--muted)}.note b{display:block;color:var(--ink);margin-bottom:4px}.matrix{overflow:auto}.matrix table{min-width:580px}.matrix td{text-align:center;border-radius:6px;font-weight:700}.source{font-size:10px;color:var(--muted);margin-top:16px}.legend{color:var(--muted);font-size:10px;margin-top:7px}.quality{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.quality .kpi{padding:12px}.quality .kpi strong{font-size:21px}@media(max-width:850px){.cards{grid-template-columns:repeat(2,1fr)}}@media(max-width:680px){main{padding:13px}.hero{padding:22px}.grid{grid-template-columns:1fr}.wide{grid-column:auto}.cards{grid-template-columns:repeat(2,1fr)}.quality{grid-template-columns:1fr}}
</style></head><body><main><header class="hero"><div class="eyebrow">Xcelerate · Metrix · данные до и после прогноза</div><h1>Планирование поставок по точкам и товарам</h1><p>Сводный сайт по исходному архиву и сохранённым результатам модели. Ищи торговую точку или SKU, сравнивай фактическую историю отгрузок с прогнозом и новыми рекомендациями.</p></header>
<nav class="tabs"><button class="tab active" data-pane="overview">Обзор</button><button class="tab" data-pane="outlets">Точки</button><button class="tab" data-pane="skus">Товары</button><button class="tab" data-pane="types">По типам точек</button><button class="tab" data-pane="model_forecasts">Прогнозы</button><button class="tab" data-pane="forecast">Что означает прогноз</button><button class="tab" data-pane="pairs">Точка × товар</button><button class="tab" data-pane="audit">Аудит данных</button><button class="tab" data-pane="quality">Качество и метод</button><a class="tab" href="raw_data.html">Поиск по CSV</a></nav>
<section class="pane active" id="overview"><div class="cards" id="kpis"></div><div class="grid"><article class="card"><h2>Точки по типам</h2><p class="sub">Распределение 3 000 точек</p><div class="canvas"><canvas id="outletChart"></canvas></div></article><article class="card"><h2>Отгрузки по месяцам</h2><p class="sub">Штуки — зелёная линия; сумма документов — оранжевая, ₸</p><div class="canvas"><canvas id="monthChart"></canvas></div></article><article class="card"><h2>Отгрузки по товарным группам</h2><p class="sub">Сумма документов типа «отгрузка», тенге</p><div class="canvas"><canvas id="groupChart"></canvas></div></article><article class="card"><h2>Топ SKU по сумме отгрузок</h2><p class="sub">История за период кейса</p><div class="canvas tall"><canvas id="skuChart"></canvas></div></article><article class="card wide"><h2>Проникновение товарных групп по типам точек</h2><p class="sub">Доля точек типа, где за год встречалась отгрузка товара из группы</p><div id="heatmap" class="matrix"></div></article></div><aside class="note"><b>«До» и «после» — это сравнение истории с плановым сценарием</b><span id="scenarioNote"></span></aside></section>
<section class="pane" id="outlets"><div class="card table-card"><div class="table-head"><h2>Торговые точки</h2><p class="sub">История отгрузок за год рядом с оценкой месячного плана после добавления рекомендованных новых товаров. Геокоординат в кейсе нет.</p></div><div class="controls"><input id="outletSearch" placeholder="Поиск: код, район, тип, ТП…"><select id="outletType"><option value="">Все типы</option></select><button class="download" onclick="downloadFiltered('outlets')">Скачать CSV</button></div><div class="table-wrap"><table><thead id="outletHead"></thead><tbody id="outletBody"></tbody></table></div><div class="paging" id="outletPaging"></div></div></section>
<section class="pane" id="skus"><div class="card table-card"><div class="table-head"><h2>Товары (SKU)</h2><p class="sub">По каждому товару: история отгрузок до прогноза, проверочные прогнозы и новые рекомендации.</p></div><div class="controls"><input id="skuSearch" placeholder="Поиск по SKU, названию или группе…"><select id="skuGroup"><option value="">Все группы</option></select><button class="download" onclick="downloadFiltered('skus')">Скачать CSV</button></div><div class="table-wrap"><table><thead id="skuHead"></thead><tbody id="skuBody"></tbody></table></div><div class="paging" id="skuPaging"></div></div></section>
<section class="pane" id="types"><div class="cards" id="typeKpis"></div><div class="grid"><article class="card"><h2>Точность прогноза по типу точки</h2><p class="sub">Множитель логарифмической ошибки на val_pairs; меньше — точнее</p><div class="canvas"><canvas id="typeErrorChart"></canvas></div></article><article class="card"><h2>Новые постановки по типу точки</h2><p class="sub">Число выбранных строк new и их расчётный объём в штуках/месяц</p><div class="canvas"><canvas id="typePlanChart"></canvas></div></article><article class="card wide table-card"><div class="table-head"><h2>Сводка по типам точек</h2><p class="sub">Точность измерена на проверочных парах. Плановые объёмы — расчётные отгрузки, не подтверждённые продажи.</p></div><div class="table-wrap"><table><thead id="typeHead"></thead><tbody id="typeBody"></tbody></table></div></article></div><aside class="note"><b>Как понять, какие типы прогнозируются лучше</b><span id="typeInterpretation"></span> Сравнивай множитель ошибки и WAPE. Число пар «n» показывает размер проверки: малый n делает оценку менее устойчивой. Хорошая средняя точность типа не гарантирует точность для конкретной точки.</aside></section>
<section class="pane" id="forecast"><div class="cards" id="forecastKpis"></div><div class="grid"><article class="card"><h2>Распределение прогноза</h2><p class="sub">Сколько из 4 000 проверяемых пар попало в каждый диапазон, штук в месяц</p><div class="canvas tall"><canvas id="forecastHistogram"></canvas></div></article><article class="card"><h2>Типичный пример: что означает число</h2><div id="forecastExample"></div></article><article class="card wide"><h2>Прогноз по типам точек</h2><p class="sub">Медиана лучше показывает типичный прогноз; среднее может сильно вырасти из-за нескольких очень больших оценок.</p><div class="table-wrap"><table><thead id="forecastTypeHead"></thead><tbody id="forecastTypeBody"></tbody></table></div></article><article class="card wide table-card"><div class="table-head"><h2>Каждый прогноз из test_pairs.csv</h2><p class="sub">Прогноз в месяц → пример за два месяца → минимальная партия. Это оценка модели, а не фактические продажи.</p></div><div class="controls"><input id="forecastSearch" placeholder="Поиск по коду точки, товару, типу…"><select id="forecastGate"><option value="">Все прогнозы</option><option value="Партия покрывается">За 2 месяца набирается min_pack</option><option value="Ниже min_pack">За 2 месяца ниже min_pack</option></select><button class="download" onclick="downloadFiltered('forecasts')">Скачать CSV</button></div><div class="table-wrap"><table><thead id="forecastsHead"></thead><tbody id="forecastsBody"></tbody></table></div><div class="paging" id="forecastsPaging"></div></div></article></div><aside class="note"><b>Важно: порог партии и статус плана — разные колонки</b><span id="forecastCaveat"></span></aside></section>
<section class="pane" id="pairs"><div class="card table-card"><div class="table-head"><h2>Все пары «точка × товар»</h2><p class="sub">Строка на каждую из 120 000 пар. Значение прогноза показано только для пар из test_pairs.csv (4 000 строк).</p></div><div class="controls"><input id="pairSearch" placeholder="Код точки, SKU, район, название…"><select id="pairAction"><option value="">Все статусы</option><option value="current">Уже поставляется</option><option value="new">Новая рекомендация</option><option value="do_not_sell">Не продавать</option><option value="__blank__">Без действия в плане</option></select><button class="download" onclick="downloadFiltered('pairs')">Скачать CSV</button></div><div class="table-wrap"><table><thead id="pairHead"></thead><tbody id="pairBody"></tbody></table></div><div class="paging" id="pairPaging"></div></div></section>
<section class="pane" id="quality"><div class="grid"><article class="card wide"><h2>Проверка прогноза</h2><p class="sub">Сохранённая перекрёстная проверка по 2 000 размеченным парам; точки разделялись между пятью фолдами.</p><div id="qualityCards" class="quality"></div></article><article class="card wide"><h2>Метрики по сегментам</h2><p class="sub">Множитель ошибки ниже — лучше. Это метрика на проверочной выборке, не гарантия точности будущих прогнозов.</p><div class="table-wrap"><table><thead id="qualityHead"></thead><tbody id="qualityBody"></tbody></table></div></article><article class="card wide"><h2>Что означает прогноз</h2><p>Используется взвешенный KNN по каждому SKU: похожесть магазина учитывает тип точки, условный район и местность, площадь/кассы/возраст и профиль других SKU. Прогноз соседей смешивается с медианой по SKU × типу точки. Это небольшой обучаемый ML-прототип, а не нейросеть.</p><p>Валидационные метки из <code>val_pairs.csv</code> обучают прогноз и подбирают параметры. Категории C1–C4 сортируют точки по оценённому потенциалу данного товара; KEY выделяется отдельно. Новые рекомендации отбираются по порогу минимальной партии за 2 месяца и ожидаемой выручке, с лимитом 15 на ТП.</p><p><b>Главное ограничение:</b> кейс содержит отгрузки дистрибьютора, а не кассовые продажи покупателям и остатки. Поэтому «после» — расчётный ориентир для планирования, не факт продаж. Месяцы без отгрузки напрямую не измеряют спрос.</p><p><b>География:</b> исходник содержит код района и тип местности, но не адреса, широту или долготу. На карте реальные магазины разместить нельзя.</p></article></div></section>
<p class="source">Сводка сформирована из исходного ZIP и сохранённых CSV в папке submission. Страница автономная, не отправляет данные в сеть. «Отгрузки» не тождественны продажам с полки.</p></main>
<script>const D=__DATA__;const fmt=(x,n=1)=>new Intl.NumberFormat('ru-RU',{maximumFractionDigits:n}).format(Number(x)||0);const money=x=>fmt(x,0)+' ₸';const safe=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
document.querySelectorAll('.tab[data-pane]').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tab[data-pane],.pane').forEach(x=>x.classList.remove('active'));b.classList.add('active');document.getElementById(b.dataset.pane).classList.add('active');requestAnimationFrame(()=>redrawPane(b.dataset.pane))});
const kpis=[['Точек',D.kpis.outlets],['Товаров',D.kpis.skus],['ТП',D.kpis.reps],['Строк отгрузок после удаления точных дублей',D.kpis.shipment_rows_clean],['Пары на прогноз',D.kpis.test_pairs],['Новые рекомендации',D.kpis.recommendations_new],['Новые штуки/мес по плану',fmt(D.kpis.planned_new_units_month)],['История → плановый сценарий, шт./мес.',fmt(D.kpis.monthly_history_units)+' → '+fmt(D.kpis.projected_monthly_reference)]];
document.querySelector('#kpis').innerHTML=kpis.map(([a,b])=>`<div class="kpi"><strong>${b}</strong><span>${a}</span></div>`).join('');document.querySelector('#scenarioNote').textContent=` За историческую основу берётся сумма среднемесячных отгрузок уже поставленных SKU (${fmt(D.kpis.monthly_history_units)} шт./мес.). К ней добавлены выбранные новые постановки (${fmt(D.kpis.planned_new_units_month)} шт./мес.). Итог ${fmt(D.kpis.projected_monthly_reference)} — плановый ориентир отгрузок по точкам; проверочные test-прогнозы показаны отдельно и в этот сценарий повторно не добавляются.`;
function setup(id){let c=document.getElementById(id),r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=r.width*d;c.height=r.height*d;let x=c.getContext('2d');x.scale(d,d);return[x,r.width,r.height]}
function barChart(id,arr,horizontal=true,color='#176b50',val=v=>fmt(v,0)){let[x,w,h]=setup(id),l=horizontal?Math.min(w*.45,155):42,r=12,t=8,b=horizontal?14:35,iw=w-l-r,ih=h-t-b;x.font='10px Segoe UI,Arial';let mx=Math.max(...arr.map(a=>a.v),1);if(horizontal){let rh=ih/arr.length;arr.forEach((a,i)=>{let y=t+i*rh+rh*.18,bh=rh*.62;x.textAlign='right';x.textBaseline='middle';x.fillStyle='#64746a';x.fillText(a.label.length>25?a.label.slice(0,24)+'…':a.label,l-7,y+bh/2);x.fillStyle=color;x.beginPath();x.roundRect(l,y,iw*a.v/mx,bh,4);x.fill();x.fillStyle='#34463d';x.textAlign='left';x.fillText(val(a.v),Math.min(l+iw*a.v/mx+4,w-36),y+bh/2)})}else{let step=iw/arr.length,bw=Math.min(35,step*.6);arr.forEach((a,i)=>{let bh=ih*a.v/mx,xx=l+i*step+(step-bw)/2;x.fillStyle=color;x.fillRect(xx,t+ih-bh,bw,bh);x.save();x.translate(xx+bw/2,h-4);x.rotate(-.6);x.textAlign='right';x.fillStyle='#64746a';x.fillText(a.label,this===x?'':a.label);x.restore()})}}
function redrawPane(id){if(id==='overview'){barChart('outletChart',D.outlet_types.map(([label,v])=>({label,v})));barChart('groupChart',D.groups.map(a=>({label:a.group,v:a.amount_kzt})),true,'#dc8740',v=>v>=1e6?(v/1e6).toFixed(1)+' млн':fmt(v,0));barChart('skuChart',D.top_skus.map(a=>({label:a.label,v:a.amount_kzt})),true,'#537dae',v=>v>=1e6?(v/1e6).toFixed(1)+' млн':fmt(v,0));monthChart()}if(id==='types'){barChart('typeErrorChart',TS.filter(r=>Number(r.error_multiplier)>0).map(r=>({label:r.type,v:Number(r.error_multiplier)})),true,'#176b50',v=>fmt(v,2)+'×');barChart('typePlanChart',TS.map(r=>({label:r.type,v:Number(r.new_plan_count||0)})),true,'#dc8740',v=>fmt(v,0))}if(id==='forecast'){barChart('forecastHistogram',D.forecast_distribution.map(a=>({label:a.label,v:a.value})),true,'#537dae',v=>fmt(v,0)+' пар')}}
barChart('outletChart',D.outlet_types.map(([label,v])=>({label,v})));barChart('groupChart',D.groups.map(a=>({label:a.group,v:a.amount_kzt})),true,'#dc8740',v=>v>=1e6?(v/1e6).toFixed(1)+' млн':fmt(v,0));barChart('skuChart',D.top_skus.map(a=>({label:a.label,v:a.amount_kzt})),true,'#537dae',v=>v>=1e6?(v/1e6).toFixed(1)+' млн':fmt(v,0));
function monthChart(){let[x,w,h]=setup('monthChart'),a=D.monthly,l=48,r=48,t=18,b=35,iw=w-l-r,ih=h-t-b,mx=Math.max(...a.map(v=>v.units),1),my=Math.max(...a.map(v=>v.amount_kzt),1);x.font='9px Segoe UI,Arial';[0,.5,1].forEach(f=>{let y=t+ih*(1-f);x.strokeStyle='#e5ece6';x.beginPath();x.moveTo(l,y);x.lineTo(w-r,y);x.stroke();x.fillStyle='#68766e';x.textAlign='right';x.fillText(fmt(mx*f,0),l-4,y+3);x.textAlign='left';x.fillText((my*f/1e6).toFixed(1)+'м',w-r+4,y+3)});[["units",mx,'#176b50'],["amount_kzt",my,'#dc8740']].forEach(([key,max,c])=>{x.strokeStyle=c;x.lineWidth=2.4;x.beginPath();a.forEach((v,i)=>{let xx=l+iw*i/(a.length-1),yy=t+ih*(1-v[key]/max);i?x.lineTo(xx,yy):x.moveTo(xx,yy)});x.stroke()});a.forEach((v,i)=>{if(i%2===0||i===a.length-1){let xx=l+iw*i/(a.length-1);x.fillStyle='#68766e';x.textAlign='center';x.fillText(v.month.slice(2),xx,h-8)}})}monthChart();
function heat(){let p=D.penetration,colors=['#f1f6f0','#dcebdc','#badbbd','#84bd96','#4d936b','#176b50'],html=`<table><thead><tr><th>Тип точки</th>${p.groups.map(g=>`<th>${safe(g)}</th>`).join('')}</tr></thead><tbody>`;p.types.forEach((t,i)=>{html+=`<tr><th>${safe(t)}</th>`;p.groups.forEach((g,j)=>{let v=p.values[i][j],c=colors[Math.min(5,Math.floor(v/100*6))];html+=`<td style="background:${c};color:${v>58?'white':'#244237'}">${v}%</td>`});html+='</tr>'});document.querySelector('#heatmap').innerHTML=html+'</tbody></table><div class="legend">Чем насыщеннее зелёный, тем больше доля точек этого типа, где встречалась отгрузка группы.</div>'}heat();
const TS=D.type_stats;const reliable=TS.filter(r=>Number(r.n)>=30&&Number(r.error_multiplier)>0);const bestType=reliable.reduce((a,b)=>Number(a.error_multiplier)<Number(b.error_multiplier)?a:b,reliable[0]||TS[0]);const worstType=TS.reduce((a,b)=>Number(a.error_multiplier||0)>Number(b.error_multiplier||0)?a:b,TS[0]);const largestPlan=TS.reduce((a,b)=>Number(a.new_plan_count||0)>Number(b.new_plan_count||0)?a:b,TS[0]);document.getElementById('typeKpis').innerHTML=`<div class="kpi"><strong>${safe(bestType.type)}</strong><span>самая низкая ошибка среди типов с n ≥ 30 · ${fmt(bestType.error_multiplier,2)}×, n=${fmt(bestType.n,0)}</span></div><div class="kpi"><strong>${safe(worstType.type)}</strong><span>самая высокая ошибка · ${fmt(worstType.error_multiplier,2)}×, n=${fmt(worstType.n,0)}</span></div><div class="kpi"><strong>${safe(largestPlan.type)}</strong><span>больше всего новых рекомендаций · ${fmt(largestPlan.new_plan_count,0)}</span></div><div class="kpi"><strong>${fmt(TS.reduce((s,r)=>s+Number(r.new_plan_count||0),0),0)}</strong><span>всего выбранных новых постановок</span></div>`;
barChart('typeErrorChart',TS.filter(r=>Number(r.error_multiplier)>0).map(r=>({label:r.type,v:Number(r.error_multiplier)})),true,'#176b50',v=>fmt(v,2)+'×');barChart('typePlanChart',TS.map(r=>({label:r.type,v:Number(r.new_plan_count||0)})),true,'#dc8740',v=>fmt(v,0));
const typeCols=[['Тип точки','type'],['Точек','outlets_count'],['История, среднее шт./мес. на точку','historical_avg_units_month_per_outlet'],['Проверочных пар n','n'],['Ошибка модели ×','error_multiplier'],['WAPE','wape'],['Попадание ±30%','within_30pct'],['Ошибка базы ×','starter_error_multiplier'],['Тест-пар','forecast_pairs'],['Тест-прогноз, шт./мес.','test_forecast_units_month'],['Новые рекомендации','new_plan_count'],['Новые шт./мес.','new_plan_units_month'],['Новая сумма/мес. ₸','new_plan_amount_month']];document.getElementById('typeHead').innerHTML='<tr>'+typeCols.map(c=>`<th>${safe(c[0])}</th>`).join('')+'</tr>';document.getElementById('typeBody').innerHTML=TS.map(r=>'<tr>'+typeCols.map(c=>{let v=r[c[1]];return `<td>${c[1]==='type'?safe(v):c[1]==='new_plan_amount_month'?money(v):c[1]==='within_30pct'?fmt(Number(v)*100,1)+'%':fmt(v,c[1]==='error_multiplier'||c[1]==='starter_error_multiplier'||c[1]==='wape'?3:1)}</td>`}).join('')+'</tr>').join('');document.getElementById('typeInterpretation').textContent=` На сохранённой проверке лучше всего отработал тип «${bestType.type}» (${fmt(bestType.error_multiplier,2)}×, ${fmt(bestType.n,0)} пар); хуже — «${worstType.type}» (${fmt(worstType.error_multiplier,2)}×, ${fmt(worstType.n,0)} пар). Это усреднение: качество конкретного прогноза зависит от точки и SKU.`;
const FS=D.forecast_summary,FR=D.test_forecasts;document.getElementById('forecastKpis').innerHTML=`<div class="kpi"><strong>${fmt(FS.n,0)}</strong><span>пар с прогнозом</span></div><div class="kpi"><strong>${fmt(FS.median,2)} шт./мес.</strong><span>медианный прогноз на пару</span></div><div class="kpi"><strong>${fmt(FS.median*2,1)} шт.</strong><span>медианный ориентир за 2 месяца</span></div><div class="kpi"><strong>${fmt(FS.p90,2)} шт./мес.</strong><span>90% прогнозов не выше этого</span></div><div class="kpi"><strong>${fmt(FS.pack_pass,0)} (${fmt(FS.pack_pass_pct,1)}%)</strong><span>двухмесячный прогноз достигает min_pack</span></div><div class="kpi"><strong>${fmt(FS.plan_new,0)}</strong><span>строк new в текущем плане для test пар</span></div>`;
barChart('forecastHistogram',D.forecast_distribution.map(a=>({label:a.label,v:a.value})),true,'#537dae',v=>fmt(v,0)+' пар');const medExample=FR.reduce((a,b)=>Math.abs(Number(b.units_per_month)-FS.median)<Math.abs(Number(a.units_per_month)-FS.median)?b:a,FR[0]);document.getElementById('forecastExample').innerHTML=`<p><b>${safe(medExample.outlet_id)}</b> · ${safe(medExample.type)} · ${safe(medExample.sku_id)} — ${safe(medExample.name)}</p><p>Модель оценивает около <b>${fmt(medExample.units_per_month,2)} шт. в месяц</b>. За два месяца это примерно <b>${fmt(medExample.units_2_months,1)} шт.</b>; минимальная партия — <b>${fmt(medExample.min_pack,0)} шт.</b></p><p>Здесь двухмесячный прогноз равен ${fmt(Number(medExample.pack_ratio)*100,0)}% минимальной партии: по этому прогнозу партия за два месяца полностью не покрывается.</p><p class="sub">Речь о прогнозе поставок/спроса из кейса, а не о гарантированных кассовых продажах.</p>`;
const ftCols=[['Тип точки','type'],['Пар','pairs'],['Медиана, шт./мес.','forecast_median'],['Среднее, шт./мес.','forecast_mean'],['90-й перцентиль','forecast_p90'],['Сумма прогнозов, шт./мес.','total_forecast'],['Покрывают min_pack','pack_pass'],['Доля таких пар','pack_pass_pct'],['Новые в плане','new_recommendations']];document.getElementById('forecastTypeHead').innerHTML='<tr>'+ftCols.map(c=>`<th>${safe(c[0])}</th>`).join('')+'</tr>';document.getElementById('forecastTypeBody').innerHTML=D.type_forecast.map(r=>'<tr>'+ftCols.map(c=>{let v=r[c[1]];return `<td>${c[1]==='type'?safe(v):c[1]==='pack_pass_pct'?fmt(v,1)+'%':fmt(v,c[1]==='forecast_median'||c[1]==='forecast_mean'||c[1]==='forecast_p90'?2:1)}</td>`}).join('')+'</tr>').join('');document.getElementById('forecastCaveat').textContent=` При чтении статуса сверяй сам прогноз и отдельное действие из plan.csv: сейчас в ${fmt(FS.mismatch_do_not_sell,0)} строках test-пар прогноз за 2 месяца достигает min_pack, но действие плана — do_not_sell. Это расхождение появилось потому, что forecast.csv и plan.csv рассчитаны разными массивами оценок; перед сдачей стоит согласовать эти выходы. ${fmt(FS.plan_no_action,0)} прогнозов не имеют отдельной строки действия в плане, то есть это не выбранные рекомендации.`;
const O=D.outlet_rows,S=D.sku_rows,F=D.test_forecasts;const pageSize=50;let pages={outlets:0,skus:0,pairs:0,forecasts:0};let filtered={outlets:O,skus:S,pairs:[],forecasts:F};
function tableSetup(kind,cols,rows,filterFn,searchId,selectId,selectProp){let data=rows.map(r=>({row:r,text:JSON.stringify(r).toLowerCase()}));const render=()=>{let q=(document.getElementById(searchId).value||'').toLowerCase(),sel=selectId?document.getElementById(selectId).value:'';filtered[kind]=data.filter(x=>(!q||x.text.includes(q))&&(!sel||(sel==='__blank__'?String(x.row[selectProp]||'')==='':String(x.row[selectProp])===sel))).map(x=>x.row);let list=filtered[kind],max=Math.max(0,Math.ceil(list.length/pageSize)-1);pages[kind]=Math.min(pages[kind],max);let start=pages[kind]*pageSize,visible=list.slice(start,start+pageSize);document.getElementById(kind+'Head').innerHTML='<tr>'+cols.map(c=>`<th>${safe(c[0])}</th>`).join('')+'</tr>';document.getElementById(kind+'Body').innerHTML=visible.map(r=>'<tr>'+cols.map(c=>{let v=r[c[1]],cls=c[2]||'',html=cls==='money'?money(v):cls==='num'?fmt(v):cls==='status'?`<span class="tag ${safe(v)}">${safe(v||'без действия')}</span>`:safe(v??'');if(c[3]==='outlet')html=`<td class="link" onclick="openPairs('outlet','${safe(v)}')">${safe(v)}</td>`;else if(c[3]==='sku')html=`<td class="link" onclick="openPairs('sku','${safe(v)}')">${safe(v)}</td>`;else return `<td class="${c[4]||''}">${html}</td>`;return html}).join('')+'</tr>').join('');document.getElementById(kind+'Paging').innerHTML=`${fmt(list.length,0)} строк · ${list.length?start+1:0}–${Math.min(start+pageSize,list.length)} <button onclick="page('${kind}',-1)">Назад</button><button onclick="page('${kind}',1)">Дальше</button>`};window['render_'+kind]=render;document.getElementById(searchId).addEventListener('input',()=>{pages[kind]=0;render()});if(selectId)document.getElementById(selectId).addEventListener('change',()=>{pages[kind]=0;render()});render()}
const outletCols=[['Код','outlet_id','','outlet'],['Тип','type'],['Район','district'],['Местность','locality'],['Площадь, м²','area_m2','num'],['Кассы','checkouts','num'],['ТП','rep_id'],['Координаты','has_coordinates'],['SKU с историей','stocked_skus','num'],['Отгрузки, шт. за 12 мес.','delivered_units_12m','num'],['Возвраты, шт.','returned_units_12m','num'],['Средняя история, шт./мес.','historical_monthly_units','num'],['Тест-прогноз, шт./мес.','test_forecast_units_month','num'],['Новые рекомендации','recommended_new_skus','num'],['Новые шт./мес.','planned_new_units_month','num'],['После плана, шт./мес.','projected_monthly_reference','num']];
const skuCols=[['SKU','sku_id','','sku'],['Название','name','','','left'],['Группа','group','','','left'],['Цена, ₸','price_kzt','money'],['Мин. партия, шт.','min_pack','num'],['Вес, кг','weight_kg','num'],['Точек с отгрузкой','outlets_with_delivery','num'],['Отгружено, шт. за 12 мес.','delivered_units_12m','num'],['Возвраты, шт.','returned_units_12m','num'],['Средняя история, шт./мес.','historical_monthly_units','num'],['Тест-прогноз, шт./мес.','test_forecast_units_month','num'],['Тест-пар','test_forecast_pairs','num'],['Новые точки в плане','recommended_new_outlets','num'],['Новые шт./мес.','planned_new_units_month','num'],['После плана, шт./мес.','projected_monthly_reference','num']];
const pairCols=[['Точка','outlet_id','','outlet'],['SKU','sku_id','','sku'],['Название','name','','','left'],['Группа','group'],['Тип точки','type'],['Район','district'],['ТП','rep_id'],['Отгрузки, шт. за год','gross_units','num'],['Возвраты, шт.','return_units','num'],['История, шт./мес.','historical_monthly_units','num'],['Последняя отгрузка','last_date'],['Категория','category'],['Прогноз, шт./мес.','units_per_month','num'],['Действие','action','status'],['План шт./мес.','units','num'],['Причина','reason','','','left']];
const forecastCols=[['Точка','outlet_id','','outlet'],['Тип точки','type'],['SKU','sku_id','','sku'],['Название','name','','','left'],['Группа','group'],['Прогноз, шт./мес.','units_per_month','num'],['Оценка за 2 мес.','units_2_months','num'],['Минимальная партия','min_pack','num'],['Часть min_pack','pack_ratio','num'],['Порог по прогнозу','pack_status','status'],['Действие в plan.csv','plan_action','status']];
const pairKeys=['outlet_id','sku_id','name','group','type','district','locality','rep_id','gross_units','return_units','historical_monthly_units','last_date','category','units_per_month','action','units','amount_kzt','kg','reason'];const P=D.pair_rows.map(a=>Object.fromEntries(pairKeys.map((k,i)=>[k,a[i]])));
tableSetup('outlets',outletCols,O,r=>r,'outletSearch','outletType','type');tableSetup('skus',skuCols,S,r=>r,'skuSearch','skuGroup','group');tableSetup('pairs',pairCols,P,r=>r,'pairSearch','pairAction','action');tableSetup('forecasts',forecastCols,F,r=>r,'forecastSearch','forecastGate','pack_status');
function page(k,d){pages[k]=Math.max(0,pages[k]+d);window['render_'+k]()};function openPairs(by,val){document.querySelector('[data-pane="pairs"]').click();let el=document.getElementById('pairSearch');el.value=val;pages.pairs=0;render_pairs()};
function downloadFiltered(kind){let arr=filtered[kind]||[],cols=kind==='outlets'?outletCols:kind==='skus'?skuCols:pairCols,keys=cols.map(c=>c[1]),quote=x=>'"'+String(x??'').replaceAll('"','""')+'"';let csv=[keys.join(','),...arr.map(r=>keys.map(k=>quote(r[k])).join(','))].join('\r\n');let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}));a.download=kind+'_filtered.csv';a.click();URL.revokeObjectURL(a.href)}
const repTypes=[...new Set(O.map(r=>r.type))].sort(),groups=[...new Set(S.map(r=>r.group))].sort();document.getElementById('outletType').innerHTML+=[...new Set(repTypes)].map(x=>`<option>${safe(x)}</option>`).join('');document.getElementById('skuGroup').innerHTML+=[...new Set(groups)].map(x=>`<option>${safe(x)}</option>`).join('');
const qcols=[['Срез','slice'],['Пар','n'],['Ошибка модели, ×','error_multiplier'],['WAPE модели','wape'],['В пределах ±30%','within_30pct'],['Прогноз/факт','forecast_to_actual'],['Ошибка базы, ×','starter_error_multiplier'],['WAPE базы','starter_wape']];document.getElementById('qualityHead').innerHTML='<tr>'+qcols.map(c=>`<th>${safe(c[0])}</th>`).join('')+'</tr>';document.getElementById('qualityBody').innerHTML=D.validation.map(r=>'<tr>'+qcols.map(c=>`<td>${c[1]==='slice'?safe(r[c[1]]):c[1]==='n'?fmt(r[c[1]],0):fmt(r[c[1]],3)}</td>`).join('')+'</tr>').join('');document.getElementById('qualityCards').innerHTML=`<div class="kpi"><strong>${fmt(D.kpis.validation_error,3)}×</strong><span>ошибка ML-модели</span></div><div class="kpi"><strong>${fmt(D.kpis.baseline_error,3)}×</strong><span>ошибка стартовой базы</span></div><div class="kpi"><strong>${fmt(D.kpis.validation_wape*100,1)}%</strong><span>WAPE модели</span></div>`;
</script></body></html>'''


# Extend the compact page template with an integrated data-quality report and
# make every dashboard table search support multiple terms across all columns.
PAGE = PAGE.replace(
    '<section class="pane" id="pairs">',
    '''<section class="pane" id="model_forecasts"><div class="cards" id="modelForecastKpis"></div>
<div class="note"><b>Как читать прогноз и диапазон</b>Модель оценивает полный grid из 120 000 пар «точка × товар». Для каждой пары показан прогноз в штуках за месяц и ориентировочный диапазон по 80-му перцентилю абсолютной log-ошибки на проверочных точках (out-of-fold, OOF). Это эмпирическая оценка разброса, не вероятность и не гарантия. Если по типу точки мало проверочных примеров, используется общий OOF-срез; источник калибровки виден в таблице. Для сводок по точке, товару и ТП нижние и верхние границы пар просто суммируются и не являются отдельно калиброванным диапазоном агрегата. Для ТП индивидуальная ошибка не измерялась: качество показано по типам точек его маршрута. В данных отгрузки, а не продажи с кассы.</div>
<div class="card table-card"><div class="table-head"><h2>Прогноз по точкам, товарам и ТП</h2><p class="sub">Переключи уровень сводки, найди точку / SKU / торгового представителя. Сортировка по ожидаемому объёму.</p></div><div class="controls"><select id="modelForecastMode"><option value="outlet">По точкам</option><option value="sku">По товарам</option><option value="rep">По ТП</option><option value="pair">Точка × товар</option></select><input id="modelForecastSearch" placeholder="Поиск: код точки, название товара, ТП, район…"><button class="download" id="modelForecastClear">Очистить</button></div><div class="keyword-hints" id="modelForecastHints"></div><div class="table-wrap"><table><thead id="modelForecastHead"></thead><tbody id="modelForecastBody"></tbody></table></div><div class="paging" id="modelForecastPaging"></div></div>
<article class="card wide"><h2>Что показывает уверенность</h2><p>Мы не выдаём один процент «уверенности» за вероятность того, что прогноз сбудется. В таблице вместо этого две проверяемые вещи: ориентировочные нижняя и верхняя границы прогноза (по ошибкам out-of-fold) и число OOF-примеров в сегменте, на которых измерена ошибка. Ошибка × и WAPE для типа точки доступны во вкладке «По типам точек» и в «Качество и метод»; у ТП индивидуальная ошибка отдельно не измерялась, поэтому оценка для ТП основана на типах точек его маршрута.</p></article></section>
<section class="pane" id="pairs">''',
)
PAGE = PAGE.replace(
    '<section class="pane" id="quality">',
    '''<section class="pane" id="audit"><div class="cards" id="auditKpis"></div><div class="grid">
<article class="card wide"><h2>Сводка по файлам: исходник → очищенная копия</h2><p class="sub">Исходные CSV не меняются. В data/cleaned лежат отдельные копии: удалены только полные дубли строк, пробелы по краям убраны, типы чисел/дат приведены к одному формату. Пропуски сохранены.</p><div class="table-wrap"><table><thead id="auditFilesHead"></thead><tbody id="auditFilesBody"></tbody></table></div></article>
<article class="card"><h2>Строки файлов: до / после</h2><p class="sub">Зелёный — очищенная копия; серый — исходный CSV.</p><div class="canvas"><canvas id="auditRowsChart"></canvas></div></article>
<article class="card"><h2>Пропуски по столбцам</h2><p class="sub">Показывает поля, где чаще всего нет значения.</p><div class="canvas"><canvas id="auditMissingChart"></canvas></div></article>
<article class="card wide"><h2>Отгрузки: сравнение до и после</h2><p class="sub">Возвраты и нулевые строки оставлены: они не являются точными дублями и могут быть важны для сверки.</p><div class="table-wrap"><table><thead id="auditShipHead"></thead><tbody id="auditShipBody"></tbody></table></div></article>
<article class="card wide"><h2>Объём отгрузок до / после</h2><p class="sub">Штуки и сумма отгрузок показаны отдельно, чтобы сохранить читаемый масштаб графиков.</p><div class="grid"><div class="canvas"><canvas id="auditUnitsChart"></canvas></div><div class="canvas"><canvas id="auditAmountChart"></canvas></div></div></article>
<article class="card"><h2>Проверки связей и ключей</h2><div id="auditChecks"></div></article>
<article class="card"><h2>Пропуски по исходным столбцам</h2><p class="sub">Пропуск не всегда ошибка: например, дата открытия точки могла не передаваться.</p><div class="table-wrap"><table><thead id="missingHead"></thead><tbody id="missingBody"></tbody></table></div></article>
<article class="card wide"><h2>Точные строки, удалённые из очищенной копии</h2><p class="sub">Список совпадающих строк из первоначального shipments.csv. Он помогает проверить, что именно убралось; исходник сохранён без изменений.</p><div class="controls"><input id="duplicateSearch" placeholder="Поиск по документу, точке, SKU, дате…"><button onclick="clearAuditSearch()">Очистить</button></div><div class="table-wrap"><table><thead id="duplicateHead"></thead><tbody id="duplicateBody"></tbody></table></div><div class="paging" id="duplicatePaging"></div></article>
</div></section><section class="pane" id="quality">'''
)
PAGE = PAGE.replace(
    'let data=rows.map(r=>({row:r,text:JSON.stringify(r).toLowerCase()}));const render=()=>{let q=(document.getElementById(searchId).value||\'\').toLowerCase(),sel=selectId?document.getElementById(selectId).value:\'\';filtered[kind]=data.filter(x=>(!q||x.text.includes(q))&&',
    'let data=rows.map(r=>({row:r,text:normalizeSearch(Object.values(r).join(\' \'))}));const render=()=>{let q=normalizeSearch(document.getElementById(searchId).value).trim().split(/\\s+/).filter(Boolean),sel=selectId?document.getElementById(selectId).value:\'\';filtered[kind]=data.filter(x=>(!q.length||q.every(term=>x.text.includes(term)))&&',
)
PAGE = PAGE.replace(
    'const O=D.outlet_rows,S=D.sku_rows,F=D.test_forecasts;const pageSize=50;',
    'const O=D.outlet_rows,S=D.sku_rows,F=D.test_forecasts;const normalizeSearch=s=>String(s??\'\').normalize(\'NFKC\').toLocaleLowerCase(\'ru\');const searchAliases={батончики:\'батончик\',батончиков:\'батончик\',батончика:\'батончик\',сети:\'сеть\',конфеты:\'конфет\',снеки:\'снек\',напитки:\'напит\',шоколадки:\'шоколад\'};const matchesSearchTerm=(text,word)=>{const w=normalizeSearch(word),stem=w.replace(/(иями|ями|ами|ого|ему|ыми|ими|иях|ах|ях|ов|ев|ей|ам|ям|ы|и|а|я|у|ю|е|ом|ем|ь)$/u,\'\');return [w,searchAliases[w],stem].filter(x=>x&&x.length>=3).some(x=>text.includes(x))};const pageSize=50;',
)
PAGE = PAGE.replace('x.text.includes(term)', 'matchesSearchTerm(x.text,term)')
PAGE = PAGE.replace('terms.every(term=>t.includes(term))', 'terms.every(term=>matchesSearchTerm(t,term))')
PAGE = PAGE.replace(
    'function tableSetup(kind,cols,rows,filterFn,searchId,selectId,selectProp){',
    "function tableSetup(kind,cols,rows,filterFn,searchId,selectId,selectProp){const domPrefix={outlets:'outlet',skus:'sku',pairs:'pair',forecasts:'forecasts'}[kind]||kind;",
)
PAGE = PAGE.replace("kind+'Head'", "domPrefix+'Head'")
PAGE = PAGE.replace("kind+'Body'", "domPrefix+'Body'")
PAGE = PAGE.replace("kind+'Paging'", "domPrefix+'Paging'")
PAGE = PAGE.replace(
    "if(selectId)document.getElementById(selectId).addEventListener('change',()=>{pages[kind]=0;render()});render()",
    "if(selectId)document.getElementById(selectId).addEventListener('change',()=>{pages[kind]=0;render()});if(kind==='outlets')for(const id of ['outletDistrict','outletRep'])document.getElementById(id).addEventListener('change',()=>{pages[kind]=0;render()});render()",
)
PAGE = PAGE.replace(
    "['Прогноз, шт./мес.','units_per_month','num'],['Оценка за 2 мес.','units_2_months','num'],['Минимальная партия','min_pack','num'],['Часть min_pack','pack_ratio','num'],['Порог по прогнозу','pack_status','status'],['Действие в plan.csv','plan_action','status']",
    "['Прогноз, шт./мес.','units_per_month','num'],['Выручка-ориентир/мес., ₸','forecast_amount_kzt_month','money'],['За 2 мес.','units_2_months','num'],['min_pack','min_pack','num'],['Покрытие партии','pack_ratio','pct'],['Не хватает за 2 мес.','units_shortfall_2m','num'],['Нужно/мес. для min_pack','units_month_to_pack','num'],['История пары/мес.','historical_monthly_units','num'],['История SKU/мес.','sku_historical_monthly_units','num'],['Последняя отгрузка','last_date'],['Категория','category'],['Ошибка типа ×','type_error_multiplier','num'],['Проверочных пар типа','validation_n','num'],['Порог по прогнозу','pack_status','status'],['Действие плана','plan_action','status'],['Причина действия','plan_reason']",
)
PAGE = PAGE.replace(
    "function downloadFiltered(kind){",
    "function clearSearch(id,kind){document.getElementById(id).value='';pages[kind]=0;window['render_'+kind]()}\nfunction downloadFiltered(kind){",
)
PAGE = PAGE.replace(
    "function downloadFiltered(kind){",
    "for(const [id,kind] of [['outletSearch','outlets'],['skuSearch','skus'],['pairSearch','pairs'],['forecastSearch','forecasts']]){const input=document.getElementById(id);if(input){const b=document.createElement('button');b.type='button';b.textContent='Очистить';b.onclick=()=>clearSearch(id,kind);input.insertAdjacentElement('afterend',b)}}\nfunction downloadFiltered(kind){",
)
PAGE = PAGE.replace(
    "if(id==='forecast'){barChart('forecastHistogram',D.forecast_distribution.map(a=>({label:a.label,v:a.value})),true,'#537dae',v=>fmt(v,0)+' пар')}",
    "if(id==='forecast'){barChart('forecastHistogram',D.forecast_distribution.map(a=>({label:a.label,v:a.value})),true,'#537dae',v=>fmt(v,0)+' пар')}if(id==='audit'){drawAuditCharts()}",
)
PAGE = PAGE.replace("cls==='money'?money(v):cls==='num'?fmt(v):cls==='status'?", "cls==='money'?money(v):cls==='num'?fmt(v):cls==='pct'?fmt(Number(v)*100,1)+'%':cls==='status'?")
PAGE = PAGE.replace('placeholder="Поиск: код, район, тип, ТП…"', 'placeholder="Несколько слов: код, район, тип, ТП…"')
PAGE = PAGE.replace('placeholder="Поиск по SKU, названию или группе…"', 'placeholder="Несколько слов: SKU, название, группа…"')
PAGE = PAGE.replace('placeholder="Код точки, SKU, район, название…"', 'placeholder="Несколько слов: точка, SKU, район…"')
PAGE = PAGE.replace('placeholder="Поиск по коду точки, товару, типу…"', 'placeholder="Несколько слов: O0001 S01 город…"')
PAGE = PAGE.replace('</style>', '.keyword-hints{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 18px 12px;font-size:11px;color:var(--muted)}.keyword-hints button{border:1px solid #d6e0d8;background:#f6faf6;border-radius:20px;padding:5px 9px;cursor:pointer;color:var(--green)}.keyword-hints button:hover{background:#e5f2e6}.keyword-title{width:100%;font-weight:650;color:var(--ink)}.keyword-list{display:flex;flex-wrap:wrap;gap:5px;max-height:110px;overflow:auto}</style>')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="outletHead"', '</button></div><div class="keyword-hints" id="outletKeywords"></div><div class="table-wrap"><table><thead id="outletHead"')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="skuHead"', '</button></div><div class="keyword-hints" id="skuKeywords"></div><div class="table-wrap"><table><thead id="skuHead"')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="forecastsHead"', '</button></div><div class="keyword-hints" id="forecastKeywords"></div><div class="table-wrap"><table><thead id="forecastsHead"')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="pairHead"', '</button></div><div class="keyword-hints" id="pairKeywords"></div><div class="table-wrap"><table><thead id="pairHead"')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="duplicateHead"', '</button></div><div class="keyword-hints" id="duplicateKeywords"></div><div class="table-wrap"><table><thead id="duplicateHead"')
PAGE = PAGE.replace('</style>', '.keyword-hints{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 18px 12px;font-size:11px;color:var(--muted)}.keyword-hints button{border:1px solid #d6e0d8;background:#f6faf6;border-radius:20px;padding:5px 9px;cursor:pointer;color:var(--green)}.keyword-hints button:hover{background:#e5f2e6}.keyword-title{width:100%;font-weight:650;color:var(--ink)}.keyword-list{display:flex;flex-wrap:wrap;gap:5px;max-height:110px;overflow:auto}</style>')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="outletHead"', '</button></div><div class="keyword-hints" id="outletKeywords"></div><div class="table-wrap"><table><thead id="outletHead"')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="skuHead"', '</button></div><div class="keyword-hints" id="skuKeywords"></div><div class="table-wrap"><table><thead id="skuHead"')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="forecastsHead"', '</button></div><div class="keyword-hints" id="forecastKeywords"></div><div class="table-wrap"><table><thead id="forecastsHead"')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="pairHead"', '</button></div><div class="keyword-hints" id="pairKeywords"></div><div class="table-wrap"><table><thead id="pairHead"')
PAGE = PAGE.replace('</button></div><div class="table-wrap"><table><thead id="duplicateHead"', '</button></div><div class="keyword-hints" id="duplicateKeywords"></div><div class="table-wrap"><table><thead id="duplicateHead"')
PAGE = PAGE.replace(
    '<section class="pane" id="outlets"><div class="card table-card">',
    '<section class="pane" id="outlets"><article class="card wide" id="outletProfile"><h2>Профиль точки</h2><p class="sub">Нажми на код точки в таблице, чтобы увидеть её историю, план и прогнозы.</p></article><div class="card table-card">',
)
PAGE = PAGE.replace(
    '<select id="outletType"><option value="">Все типы</option></select>',
    '<select id="outletType"><option value="">Все типы</option></select><select id="outletDistrict"><option value="">Все районы</option></select><select id="outletRep"><option value="">Все ТП</option></select>',
)
PAGE = PAGE.replace('id="outletSearch" placeholder="Поиск: код, район, тип, ТП…"', 'id="outletSearch" placeholder="Несколько слов: O0001, район, тип, ТП…"')
PAGE = PAGE.replace(
    'const O=D.outlet_rows,S=D.sku_rows,F=D.test_forecasts;const normalizeSearch=',
    'const O=D.outlet_rows,S=D.sku_rows,F=D.test_forecasts;const normalizeSearch=',
)
PAGE = PAGE.replace(
    "sel=selectId?document.getElementById(selectId).value:'';filtered[kind]=data.filter(x=>(!q.length||q.every(term=>x.text.includes(term)))&&(!sel||(sel==='__blank__'?String(x.row[selectProp]||'')==='':String(x.row[selectProp])===sel))).map(x=>x.row);",
    "sel=selectId?document.getElementById(selectId).value:'';const more=kind==='outlets'?[['outletDistrict','district'],['outletRep','rep_id']]:[];filtered[kind]=data.filter(x=>(!q.length||q.every(term=>x.text.includes(term)))&&(!sel||(sel==='__blank__'?String(x.row[selectProp]||'')==='':String(x.row[selectProp])===sel))&&more.every(([id,key])=>!document.getElementById(id).value||String(x.row[key])===document.getElementById(id).value)).map(x=>x.row);",
)
PAGE = PAGE.replace(
    "document.getElementById(kind+'Paging').innerHTML=`${fmt(list.length,0)} строк · ${list.length?start+1:0}–${Math.min(start+pageSize,list.length)}",
    "document.getElementById(kind+'Paging').innerHTML=`Найдено ${fmt(list.length,0)} строк · ${list.length?start+1:0}–${Math.min(start+pageSize,list.length)}",
)
PAGE = PAGE.replace(
    "if(c[3]==='outlet')html=`<td class=\"link\" onclick=\"openPairs('outlet','${safe(v)}')\">${safe(v)}</td>`;",
    "if(c[3]==='outlet')html=kind==='outlets'?`<td class=\"link\" onclick=\"showOutlet('${safe(v)}')\">${safe(v)}</td>`:`<td class=\"link\" onclick=\"openPairs('outlet','${safe(v)}')\">${safe(v)}</td>`;",
)
PAGE = PAGE.replace(
    "function clearSearch(id,kind){",
    "function showOutlet(id){const o=O.find(r=>String(r.outlet_id)===String(id));if(!o)return;const detail=document.getElementById('outletProfile'),recommendations=P.filter(r=>String(r.outlet_id)===String(id)&&r.action==='new').sort((a,b)=>Number(b.units||0)-Number(a.units||0)).slice(0,8),forecasts=F.filter(r=>String(r.outlet_id)===String(id));detail.innerHTML=`<h2>Точка ${safe(o.outlet_id)} · профиль</h2><p class=\"sub\">${safe(o.type)} · ${safe(o.district)} · ${safe(o.locality)} · торговый представитель ${safe(o.rep_id)}</p><div class=\"cards\"><div class=\"kpi\"><strong>${fmt(o.historical_monthly_units,1)}</strong><span>исторический ориентир, шт./мес.</span></div><div class=\"kpi\"><strong>${fmt(o.test_forecast_units_month,1)}</strong><span>прогноз по проверочным SKU, шт./мес.</span></div><div class=\"kpi\"><strong>${fmt(o.current,0)} / ${fmt(o.new,0)} / ${fmt(o.do_not_sell,0)}</strong><span>текущие / новые / не продавать</span></div><div class=\"kpi\"><strong>${fmt(o.projected_monthly_reference,1)}</strong><span>история + план новых SKU, шт./мес.</span></div></div><p>Площадь: ${fmt(o.area_m2,0)} м² · кассы: ${fmt(o.checkouts,0)} · SKU с отгрузками: ${fmt(o.stocked_skus,0)} · отгружено: ${fmt(o.delivered_units_12m,0)} шт. · возвраты: ${fmt(o.returned_units_12m,0)} шт. · новых рекомендаций: ${fmt(o.recommended_new_skus,0)}.</p><h3>Первые новые рекомендации</h3><div class=\"table-wrap\"><table><thead><tr><th>SKU</th><th>Товар</th><th>Прогноз/мес.</th><th>План/мес.</th><th>Причина</th></tr></thead><tbody>${recommendations.map(r=>`<tr><td>${safe(r.sku_id)}</td><td>${safe(r.name)}</td><td>${fmt(r.units_per_month,1)}</td><td>${fmt(r.units,1)}</td><td>${safe(r.reason)}</td></tr>`).join('')||'<tr><td colspan=\"5\">Новых рекомендаций нет</td></tr>'}</tbody></table></div><p class=\"sub\">Проверочных прогнозов для этой точки: ${fmt(forecasts.length,0)}. Нажми поиск по SKU ниже или открой строку точки, чтобы увидеть все 40 товаров.</p>`;detail.scrollIntoView({behavior:'smooth',block:'start'})}\nfunction clearSearch(id,kind){",
)
PAGE = PAGE.replace(
    "const repTypes=[...new Set(O.map(r=>r.type))].sort(),groups=[...new Set(S.map(r=>r.group))].sort();document.getElementById('outletType').innerHTML+=[...new Set(repTypes)].map(x=>`<option>${safe(x)}</option>`).join('');",
    "const repTypes=[...new Set(O.map(r=>r.type))].sort(),districts=[...new Set(O.map(r=>r.district).filter(Boolean))].sort(),reps=[...new Set(O.map(r=>r.rep_id).filter(Boolean))].sort(),groups=[...new Set(S.map(r=>r.group))].sort();document.getElementById('outletType').innerHTML+=[...new Set(repTypes)].map(x=>`<option>${safe(x)}</option>`).join('');document.getElementById('outletDistrict').innerHTML+=[...districts].map(x=>`<option>${safe(x)}</option>`).join('');document.getElementById('outletRep').innerHTML+=[...reps].map(x=>`<option>${safe(x)}</option>`).join('');",
)
PAGE = PAGE.replace(
    "window.page=page;window.openPairs=openPairs;window.downloadFiltered=downloadFiltered;",
    "window.page=page;window.openPairs=openPairs;window.showOutlet=showOutlet;window.downloadFiltered=downloadFiltered;",
)
PAGE = PAGE.replace(
    '<script>const D=__DATA__;',
    '<script>const DATA_GZIP_BASE64="__DATA__";(async()=>{const packed=Uint8Array.from(atob(DATA_GZIP_BASE64),c=>c.charCodeAt(0));const decompressed=new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip")));const D=JSON.parse(await decompressed.text());window.page=page;window.openPairs=openPairs;window.showOutlet=showOutlet;window.downloadFiltered=downloadFiltered;window.clearAuditSearch=clearAuditSearch;window.duplicatePage=duplicatePage;',
)
PAGE = PAGE.replace(
    '</script></body></html>',
    r'''// Data audit: changes, missing values, relationships, and searchable exact duplicates.
const A=D.audit, auditFmt=v=>Number(v||0).toLocaleString('ru-RU',{maximumFractionDigits:1}), auditMoney=v=>auditFmt(v)+' ₸';
document.getElementById('auditKpis').innerHTML=`<div class="kpi"><strong>${auditFmt(A.files.length)}</strong><span>исходных CSV проверено</span></div><div class="kpi"><strong>${auditFmt(A.shipment_before.rows)} → ${auditFmt(A.shipment_after.rows)}</strong><span>строк отгрузок до и после</span></div><div class="kpi"><strong>${auditFmt(A.duplicate_rows_total)}</strong><span>точных дублей исключено из копии</span></div><div class="kpi"><strong>${auditFmt(A.references.unknown_outlets+A.references.unknown_skus)}</strong><span>отгрузок с неизвестной точкой или SKU</span></div>`;
const af=[['CSV','file'],['Строк до','rows_before'],['Удалено полных дублей','duplicates_removed'],['Строк после','rows_after'],['Пропусков до','missing_before'],['Пропусков после','missing_after'],['Столбцов','columns']];document.getElementById('auditFilesHead').innerHTML='<tr>'+af.map(x=>`<th>${safe(x[0])}</th>`).join('')+'</tr>';document.getElementById('auditFilesBody').innerHTML=A.files.map(r=>'<tr>'+af.map((c,i)=>`<td>${i?auditFmt(r[c[1]]):safe(r[c[1]])}</td>`).join('')+'</tr>').join('');
const sb=A.shipment_before,sa=A.shipment_after,sm=[['Всего строк','rows'],['Положительные строки отгрузки','deliveries'],['Штук в отгрузках','delivery_units'],['Сумма документов отгрузки','delivery_amount_kzt'],['Строк возвратов','return_rows'],['Штук возвратов (отрицательное значение)','return_units'],['Строк с нулевым количеством','zero_unit_rows'],['Уникальных точек × SKU','outlet_sku_pairs']];document.getElementById('auditShipHead').innerHTML='<tr><th>Показатель</th><th>До</th><th>После</th><th>Изменение</th></tr>';document.getElementById('auditShipBody').innerHTML=sm.map(([label,k])=>{let a=Number(sb[k]||0),b=Number(sa[k]||0),money=k.includes('amount');return `<tr><td>${safe(label)}</td><td>${money?auditMoney(a):auditFmt(a)}</td><td>${money?auditMoney(b):auditFmt(b)}</td><td>${money?auditMoney(b-a):auditFmt(b-a)}</td></tr>`}).join('');
document.getElementById('auditChecks').innerHTML=`<p>Неизвестных кодов точки в отгрузках: <b>${auditFmt(A.references.unknown_outlets)}</b></p><p>Неизвестных SKU в отгрузках: <b>${auditFmt(A.references.unknown_skus)}</b></p><p>Дубли ID точки / SKU / ТП: <b>${auditFmt(A.references.duplicate_outlet_keys)} / ${auditFmt(A.references.duplicate_sku_keys)} / ${auditFmt(A.references.duplicate_rep_keys)}</b></p><p>Повторная пара точки и SKU — не считается ошибкой: у неё могут быть разные накладные и даты. Совпадающие doc_id тоже допустимы для нескольких товаров одного документа.</p><p>Оригинальные файлы хранятся отдельно; очистка выполняется в data/cleaned.</p>`;
const mh=['Файл','Столбец','Пропусков','Доля'];document.getElementById('missingHead').innerHTML='<tr>'+mh.map(x=>`<th>${x}</th>`).join('')+'</tr>';document.getElementById('missingBody').innerHTML=A.missing.map(r=>`<tr><td>${safe(r.file)}</td><td>${safe(r.column)}</td><td>${auditFmt(r.missing)}</td><td>${auditFmt(r.percent)}%</td></tr>`).join('')||'<tr><td colspan="4">Пропусков нет</td></tr>';
const DR=A.duplicate_rows, dheads=['doc_id','date','outlet_id','sku_id','doc_type','units','amount_kzt'], dpage=50;let dpageIndex=0,drows=DR;function renderDuplicates(){let terms=normalizeSearch(document.getElementById('duplicateSearch').value).trim().split(/\s+/).filter(Boolean),filteredRows=DR.filter(r=>{let t=normalizeSearch(dheads.map(k=>r[k]??'').join(' '));return !terms.length||terms.every(term=>t.includes(term))});let max=Math.max(0,Math.ceil(filteredRows.length/dpage)-1);dpageIndex=Math.min(dpageIndex,max);let start=dpageIndex*dpage;document.getElementById('duplicateHead').innerHTML='<tr>'+dheads.map(k=>`<th>${safe(k)}</th>`).join('')+'</tr>';document.getElementById('duplicateBody').innerHTML=filteredRows.slice(start,start+dpage).map(r=>'<tr>'+dheads.map(k=>`<td>${safe(r[k]??'')}</td>`).join('')+'</tr>').join('');document.getElementById('duplicatePaging').innerHTML=`${auditFmt(filteredRows.length)} совпадений из ${auditFmt(A.duplicate_rows_total)} · ${filteredRows.length?start+1:0}–${Math.min(start+dpage,filteredRows.length)} <button onclick="duplicatePage(-1)">Назад</button><button onclick="duplicatePage(1)">Дальше</button>`}function duplicatePage(d){let terms=normalizeSearch(document.getElementById('duplicateSearch').value).trim().split(/\s+/).filter(Boolean),n=DR.filter(r=>{let t=normalizeSearch(dheads.map(k=>r[k]??'').join(' '));return !terms.length||terms.every(term=>t.includes(term))}).length;dpageIndex=Math.max(0,Math.min(Math.ceil(n/dpage)-1,dpageIndex+d));renderDuplicates()}function clearAuditSearch(){document.getElementById('duplicateSearch').value='';dpageIndex=0;renderDuplicates()}document.getElementById('duplicateSearch').addEventListener('input',()=>{dpageIndex=0;renderDuplicates()});renderDuplicates();
const MF=D.all_forecasts, mfPageSize=50;let mfPage=0,mfRows=[];const mfMode=document.getElementById('modelForecastMode'),mfInput=document.getElementById('modelForecastSearch');
document.getElementById('modelForecastKpis').innerHTML=`<div class="kpi"><strong>${fmt(MF.length,0)}</strong><span>прогнозов «точка × товар»</span></div><div class="kpi"><strong>${fmt(new Set(MF.map(r=>r.outlet_id)).size,0)}</strong><span>точек</span></div><div class="kpi"><strong>${fmt(new Set(MF.map(r=>r.sku_id)).size,0)}</strong><span>товаров</span></div><div class="kpi"><strong>${fmt(new Set(MF.map(r=>r.rep_id)).size,0)}</strong><span>ТП</span></div><div class="kpi"><strong>${fmt(D.validation.find(r=>r.slice==='all')?.error_multiplier,2)}×</strong><span>средняя ошибка на OOF проверке (меньше — лучше)</span></div>`;
function renderModelForecasts(){const terms=normalizeSearch(mfInput.value).trim().split(/\s+/).filter(Boolean),matched=MF.filter(r=>{const t=normalizeSearch([r.outlet_id,r.sku_id,r.name,r.group,r.type,r.rep_id,r.rep_name,r.category].join(' '));return !terms.length||terms.every(x=>t.includes(x))});const mode=mfMode.value;let rows;if(mode==='pair'){rows=matched.map(r=>({key:r.outlet_id+' / '+r.sku_id,label:r.outlet_id,detail:r.sku_id+' · '+r.name,forecast:+r.units_per_month,low:+r.lower_80,high:+r.upper_80,pairs:1,n:+r.validation_n,error:+r.validation_error_multiplier,scope:r.calibration_scope}))}else{const keyOf=r=>mode==='outlet'?r.outlet_id:mode==='sku'?r.sku_id:r.rep_id,groups=new Map();for(const r of matched){const k=keyOf(r);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r)}rows=[...groups.entries()].map(([key,g])=>{const first=g[0],types=new Map();g.forEach(r=>types.set(r.type,{n:+r.validation_n||0,e:+r.validation_error_multiplier||0}));let n=0,weightedError=0;for(const v of types.values()){n+=v.n;weightedError+=v.n*v.e}return {key,label:mode==='outlet'?key:mode==='sku'?key+' · '+first.name:key+' · '+first.rep_name,detail:mode==='outlet'?first.type+' · '+first.district+' · '+first.locality+' · ТП '+first.rep_id:mode==='sku'?first.group+' · '+new Set(g.map(r=>r.outlet_id)).size+' точек':new Set(g.map(r=>r.outlet_id)).size+' точек · '+new Set(g.map(r=>r.type)).size+' типов',forecast:g.reduce((s,r)=>s+(+r.units_per_month||0),0),low:g.reduce((s,r)=>s+(+r.lower_80||0),0),high:g.reduce((s,r)=>s+(+r.upper_80||0),0),pairs:g.length,n,error:n?weightedError/n:0,scope:[...new Set(g.map(r=>r.calibration_scope))].join(', ')}})}rows.sort((a,b)=>b.forecast-a.forecast||String(a.key).localeCompare(String(b.key),'ru',{numeric:true}));mfRows=rows;const headers=['Точка / товар / ТП','Разрез','Пар','Прогноз, шт./мес.','Ориентир нижний','Ориентир верхний','Ширина диапазона / прогноз','Проверочных примеров','Ошибка ×','Калибровка'];document.getElementById('modelForecastHead').innerHTML='<tr>'+headers.map(x=>`<th>${safe(x)}</th>`).join('')+'</tr>';const max=Math.max(0,Math.ceil(rows.length/mfPageSize)-1);mfPage=Math.min(mfPage,max);const start=mfPage*mfPageSize;document.getElementById('modelForecastBody').innerHTML=rows.slice(start,start+mfPageSize).map(r=>{const width=100*(r.high-r.low)/(2*Math.max(r.forecast,.5));return `<tr><td class="left">${safe(r.label)}</td><td class="left">${safe(r.detail)}</td><td>${fmt(r.pairs,0)}</td><td>${fmt(r.forecast,2)}</td><td>${fmt(r.low,2)}</td><td>${fmt(r.high,2)}</td><td>${fmt(width,0)}%</td><td>${fmt(r.n,0)}</td><td>${fmt(r.error,2)}×</td><td class="left">${safe(r.scope)}</td></tr>`}).join('')||'<tr><td colspan="10">Ничего не найдено</td></tr>';document.getElementById('modelForecastPaging').innerHTML=`Найдено ${fmt(rows.length,0)} · ${rows.length?start+1:0}–${Math.min(start+mfPageSize,rows.length)} <button id="mfPrev">Назад</button><button id="mfNext">Дальше</button>`;document.getElementById('mfPrev').onclick=()=>{mfPage=Math.max(0,mfPage-1);renderModelForecasts()};document.getElementById('mfNext').onclick=()=>{mfPage=Math.min(max,mfPage+1);renderModelForecasts()}}
mfInput.addEventListener('input',()=>{mfPage=0;renderModelForecasts()});mfMode.addEventListener('change',()=>{mfPage=0;renderModelForecasts()});document.getElementById('modelForecastClear').onclick=()=>{mfInput.value='';mfPage=0;renderModelForecasts()};renderModelForecasts();
document.getElementById('duplicatePaging').insertAdjacentHTML('beforeend',`<span>Показаны строки, полностью удалённые из копии.</span>`);
function drawCompare(id,items){const [c,w,h]=setup(id);if(w<10||h<10||!items.length)return;const max=Math.max(1,...items.flatMap(r=>[r.before,r.after])),left=Math.min(145,w*.42),right=54,top=31,rowH=(h-top-8)/items.length,track=w-left-right;c.font='10px Segoe UI,Arial';c.fillStyle='#87958d';c.fillRect(left,8,10,8);c.fillStyle='#59675f';c.fillText('До',left+14,16);c.fillStyle='#176b50';c.fillRect(left+48,8,10,8);c.fillStyle='#59675f';c.fillText('После',left+62,16);items.forEach((r,i)=>{const y=top+i*rowH;c.textAlign='right';c.textBaseline='middle';c.fillStyle='#59675f';let label=r.label.length>22?r.label.slice(0,21)+'…':r.label;c.fillText(label,left-7,y+rowH*.48);c.fillStyle='#aebbb3';c.fillRect(left,y+rowH*.14,track*r.before/max,Math.max(3,rowH*.24));c.fillStyle='#176b50';c.fillRect(left,y+rowH*.55,track*r.after/max,Math.max(3,rowH*.24));c.textAlign='left';c.fillStyle='#4c5c53';c.fillText(auditFmt(r.before),Math.min(w-46,left+track*r.before/max+3),y+rowH*.26);c.fillText(auditFmt(r.after),Math.min(w-46,left+track*r.after/max+3),y+rowH*.68)})}
function drawAuditCharts(){drawCompare('auditRowsChart',A.files.map(r=>({label:r.file,before:r.rows_before,after:r.rows_after})));drawCompare('auditUnitsChart',[{label:'Отгруженные штуки',before:A.shipment_before.delivery_units,after:A.shipment_after.delivery_units}]);drawCompare('auditAmountChart',[{label:'Сумма документов, ₸',before:A.shipment_before.delivery_amount_kzt,after:A.shipment_after.delivery_amount_kzt}]);barChart('auditMissingChart',A.missing.slice(0,9).map(r=>({label:r.file.replace('.csv','')+' · '+r.column,v:r.missing})),true,'#dc8740',v=>auditFmt(v))}
function renderKeywordHints(id,title,values,searchId,kind){const host=document.getElementById(id);if(!host)return;const terms=[...new Set(values.map(v=>String(v??'').trim()).filter(Boolean))].sort((a,b)=>a.localeCompare(b,'ru',{numeric:true}));host.innerHTML=`<span class="keyword-title">${safe(title)} · нажми слово, чтобы показать совпадения:</span><div class="keyword-list"></div>`;const list=host.querySelector('.keyword-list');for(const term of terms){const button=document.createElement('button');button.type='button';button.textContent=term;button.title='Показать строки с этим словом';button.onclick=()=>{const input=document.getElementById(searchId);input.value=term;pages[kind]=0;window['render_'+kind]();input.focus()};list.appendChild(button)}}
const pointTerms=O.flatMap(r=>[r.type,r.district,r.locality,r.rep_id]).concat(['O0001']);renderKeywordHints('outletKeywords','Точки: типы, районы, местность, ТП и пример кода',pointTerms,'outletSearch','outlets');
renderKeywordHints('skuKeywords','Товары: группы, все названия и SKU',S.flatMap(r=>[r.group,r.name,r.sku_id]).concat(['батончики','шоколадки']),'skuSearch','skus');
renderKeywordHints('forecastKeywords','Прогнозы: типы, районы, товары, категории и действия',F.flatMap(r=>[r.type,r.district,r.group,r.name,r.sku_id,r.category,r.pack_status,r.plan_action]).concat(['батончики','сети']),'forecastSearch','forecasts');
renderKeywordHints('pairKeywords','Точка × товар: типы, районы, группы, товары и действия',O.flatMap(r=>[r.type,r.district,r.locality,r.rep_id]).concat(S.flatMap(r=>[r.group,r.name,r.sku_id]),['C1','C2','C3','C4','KEY','current','new','do_not_sell','батончики','кафе','сеть']),'pairSearch','pairs');
renderKeywordHints('duplicateKeywords','Дубли: тип документа и примеры точек / SKU',DR.slice(0,60).flatMap(r=>[r.doc_type,r.outlet_id,r.sku_id]).concat(['отгрузка','возврат']),'duplicateSearch','audit');
})();</script></body></html>''',
)
PAGE = PAGE.replace("'Проверочных примеров'", "'OOF-примеров сегментов'")
PAGE = PAGE.replace("error:+r.validation_error_multiplier", "error:Number(r.validation_error_multiplier)||NaN")
PAGE = PAGE.replace("error:n?weightedError/n:0", "error:n?weightedError/n:NaN")
PAGE = PAGE.replace("fmt(r.error,2)}×", "Number.isFinite(r.error)&&r.error>0?fmt(r.error,2):'нет данных'}×")


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data", help="Папка с исходными и очищенными CSV кейса")
    parser.add_argument("--submission", type=Path, default=Path(__file__).resolve().parents[1] / "submission", help="Папка с выходными CSV модели")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("index.html"), help="Куда сохранить сайт")
    args = parser.parse_args()
    data = build_data(args.data, args.submission)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(json_safe(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    packed = base64.b64encode(gzip.compress(payload, compresslevel=9, mtime=0)).decode("ascii")
    args.output.write_text(PAGE.replace("__DATA__", packed), encoding="utf-8")
    print(f"Dashboard written: {args.output} ({args.output.stat().st_size:,} bytes)")
    print(f"Rows: {len(data['outlet_rows']):,} outlets, {len(data['sku_rows']):,} SKUs, {len(data['pair_rows']):,} outlet-SKU pairs")


if __name__ == "__main__":
    main()
