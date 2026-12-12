"""Build a standalone before/after dashboard from the Xcelerate case and outputs."""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path

import pandas as pd
import numpy as np


DEFAULT_ZIP = Path(r"C:\Users\slaid\Downloads\xcelerate-metrix-case.zip")
PREFIX = "xcelerate-metrix-case/data/"


def read_case_csv(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    return pd.read_csv(archive.open(PREFIX + name + ".csv"), encoding="utf-8-sig")


def build_data(zip_path: Path, submission: Path) -> dict:
    with zipfile.ZipFile(zip_path) as archive:
        outlets = read_case_csv(archive, "outlets")
        skus = read_case_csv(archive, "skus")
        reps = read_case_csv(archive, "reps")
        shipments = read_case_csv(archive, "shipments")
        val = read_case_csv(archive, "val_pairs")
        test = read_case_csv(archive, "test_pairs")

    categories = pd.read_csv(submission / "categories.csv", encoding="utf-8-sig")
    forecast = pd.read_csv(submission / "forecast.csv", encoding="utf-8-sig")
    plan = pd.read_csv(submission / "plan.csv", encoding="utf-8-sig")
    report = pd.read_csv(submission / "validation_report.csv", encoding="utf-8-sig")

    raw_shipment_row_count = len(shipments)
    shipments = shipments.drop_duplicates().copy()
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
        "outlet_rows": outlets.fillna("").to_dict(orient="records"),
        "sku_rows": skus.fillna("").to_dict(orient="records"),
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
<nav class="tabs"><button class="tab active" data-pane="overview">Обзор</button><button class="tab" data-pane="outlets">Точки</button><button class="tab" data-pane="skus">Товары</button><button class="tab" data-pane="types">По типам точек</button><button class="tab" data-pane="pairs">Точка × товар</button><button class="tab" data-pane="quality">Качество и метод</button><a class="tab" href="raw_data.html">Сырые данные</a></nav>
<section class="pane active" id="overview"><div class="cards" id="kpis"></div><div class="grid"><article class="card"><h2>Точки по типам</h2><p class="sub">Распределение 3 000 точек</p><div class="canvas"><canvas id="outletChart"></canvas></div></article><article class="card"><h2>Отгрузки по месяцам</h2><p class="sub">Штуки — зелёная линия; сумма документов — оранжевая, ₸</p><div class="canvas"><canvas id="monthChart"></canvas></div></article><article class="card"><h2>Отгрузки по товарным группам</h2><p class="sub">Сумма документов типа «отгрузка», тенге</p><div class="canvas"><canvas id="groupChart"></canvas></div></article><article class="card"><h2>Топ SKU по сумме отгрузок</h2><p class="sub">История за период кейса</p><div class="canvas tall"><canvas id="skuChart"></canvas></div></article><article class="card wide"><h2>Проникновение товарных групп по типам точек</h2><p class="sub">Доля точек типа, где за год встречалась отгрузка товара из группы</p><div id="heatmap" class="matrix"></div></article></div><aside class="note"><b>«До» и «после» — это сравнение истории с плановым сценарием</b><span id="scenarioNote"></span></aside></section>
<section class="pane" id="outlets"><div class="card table-card"><div class="table-head"><h2>Торговые точки</h2><p class="sub">История отгрузок за год рядом с оценкой месячного плана после добавления рекомендованных новых товаров. Геокоординат в кейсе нет.</p></div><div class="controls"><input id="outletSearch" placeholder="Поиск: код, район, тип, ТП…"><select id="outletType"><option value="">Все типы</option></select><button class="download" onclick="downloadFiltered('outlets')">Скачать CSV</button></div><div class="table-wrap"><table><thead id="outletHead"></thead><tbody id="outletBody"></tbody></table></div><div class="paging" id="outletPaging"></div></div></section>
<section class="pane" id="skus"><div class="card table-card"><div class="table-head"><h2>Товары (SKU)</h2><p class="sub">По каждому товару: история отгрузок до прогноза, проверочные прогнозы и новые рекомендации.</p></div><div class="controls"><input id="skuSearch" placeholder="Поиск по SKU, названию или группе…"><select id="skuGroup"><option value="">Все группы</option></select><button class="download" onclick="downloadFiltered('skus')">Скачать CSV</button></div><div class="table-wrap"><table><thead id="skuHead"></thead><tbody id="skuBody"></tbody></table></div><div class="paging" id="skuPaging"></div></div></section>
<section class="pane" id="types"><div class="cards" id="typeKpis"></div><div class="grid"><article class="card"><h2>Точность прогноза по типу точки</h2><p class="sub">Множитель логарифмической ошибки на val_pairs; меньше — точнее</p><div class="canvas"><canvas id="typeErrorChart"></canvas></div></article><article class="card"><h2>Новые постановки по типу точки</h2><p class="sub">Число выбранных строк new и их расчётный объём в штуках/месяц</p><div class="canvas"><canvas id="typePlanChart"></canvas></div></article><article class="card wide table-card"><div class="table-head"><h2>Сводка по типам точек</h2><p class="sub">Точность измерена на проверочных парах. Плановые объёмы — расчётные отгрузки, не подтверждённые продажи.</p></div><div class="table-wrap"><table><thead id="typeHead"></thead><tbody id="typeBody"></tbody></table></div></article></div><aside class="note"><b>Как понять, какие типы прогнозируются лучше</b><span id="typeInterpretation"></span> Сравнивай множитель ошибки и WAPE. Число пар «n» показывает размер проверки: малый n делает оценку менее устойчивой. Хорошая средняя точность типа не гарантирует точность для конкретной точки.</aside></section>
<section class="pane" id="pairs"><div class="card table-card"><div class="table-head"><h2>Все пары «точка × товар»</h2><p class="sub">Строка на каждую из 120 000 пар. Значение прогноза показано только для пар из test_pairs.csv (4 000 строк).</p></div><div class="controls"><input id="pairSearch" placeholder="Код точки, SKU, район, название…"><select id="pairAction"><option value="">Все статусы</option><option value="current">Уже поставляется</option><option value="new">Новая рекомендация</option><option value="do_not_sell">Не продавать</option><option value="__blank__">Без действия в плане</option></select><button class="download" onclick="downloadFiltered('pairs')">Скачать CSV</button></div><div class="table-wrap"><table><thead id="pairHead"></thead><tbody id="pairBody"></tbody></table></div><div class="paging" id="pairPaging"></div></div></section>
<section class="pane" id="quality"><div class="grid"><article class="card wide"><h2>Проверка прогноза</h2><p class="sub">Сохранённая перекрёстная проверка по 2 000 размеченным парам; точки разделялись между пятью фолдами.</p><div id="qualityCards" class="quality"></div></article><article class="card wide"><h2>Метрики по сегментам</h2><p class="sub">Множитель ошибки ниже — лучше. Это метрика на проверочной выборке, не гарантия точности будущих прогнозов.</p><div class="table-wrap"><table><thead id="qualityHead"></thead><tbody id="qualityBody"></tbody></table></div></article><article class="card wide"><h2>Что означает прогноз</h2><p>Используется взвешенный KNN по каждому SKU: похожесть магазина учитывает тип точки, условный район и местность, площадь/кассы/возраст и профиль других SKU. Прогноз соседей смешивается с медианой по SKU × типу точки. Это небольшой обучаемый ML-прототип, а не нейросеть.</p><p>Валидационные метки из <code>val_pairs.csv</code> обучают прогноз и подбирают параметры. Категории C1–C4 сортируют точки по оценённому потенциалу данного товара; KEY выделяется отдельно. Новые рекомендации отбираются по порогу минимальной партии за 2 месяца и ожидаемой выручке, с лимитом 15 на ТП.</p><p><b>Главное ограничение:</b> кейс содержит отгрузки дистрибьютора, а не кассовые продажи покупателям и остатки. Поэтому «после» — расчётный ориентир для планирования, не факт продаж. Месяцы без отгрузки напрямую не измеряют спрос.</p><p><b>География:</b> исходник содержит код района и тип местности, но не адреса, широту или долготу. На карте реальные магазины разместить нельзя.</p></article></div></section>
<p class="source">Сводка сформирована из исходного ZIP и сохранённых CSV в папке submission. Страница автономная, не отправляет данные в сеть. «Отгрузки» не тождественны продажам с полки.</p></main>
<script>const D=__DATA__;const fmt=(x,n=1)=>new Intl.NumberFormat('ru-RU',{maximumFractionDigits:n}).format(Number(x)||0);const money=x=>fmt(x,0)+' ₸';const safe=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tab,.pane').forEach(x=>x.classList.remove('active'));b.classList.add('active');document.getElementById(b.dataset.pane).classList.add('active')});
const kpis=[['Точек',D.kpis.outlets],['Товаров',D.kpis.skus],['ТП',D.kpis.reps],['Строк отгрузок после удаления точных дублей',D.kpis.shipment_rows_clean],['Пары на прогноз',D.kpis.test_pairs],['Новые рекомендации',D.kpis.recommendations_new],['Новые штуки/мес по плану',fmt(D.kpis.planned_new_units_month)],['История → плановый сценарий, шт./мес.',fmt(D.kpis.monthly_history_units)+' → '+fmt(D.kpis.projected_monthly_reference)]];
document.querySelector('#kpis').innerHTML=kpis.map(([a,b])=>`<div class="kpi"><strong>${b}</strong><span>${a}</span></div>`).join('');document.querySelector('#scenarioNote').textContent=` За историческую основу берётся сумма среднемесячных отгрузок уже поставленных SKU (${fmt(D.kpis.monthly_history_units)} шт./мес.). К ней добавлены выбранные новые постановки (${fmt(D.kpis.planned_new_units_month)} шт./мес.). Итог ${fmt(D.kpis.projected_monthly_reference)} — плановый ориентир отгрузок по точкам; проверочные test-прогнозы показаны отдельно и в этот сценарий повторно не добавляются.`;
function setup(id){let c=document.getElementById(id),r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=r.width*d;c.height=r.height*d;let x=c.getContext('2d');x.scale(d,d);return[x,r.width,r.height]}
function barChart(id,arr,horizontal=true,color='#176b50',val=v=>fmt(v,0)){let[x,w,h]=setup(id),l=horizontal?Math.min(w*.45,155):42,r=12,t=8,b=horizontal?14:35,iw=w-l-r,ih=h-t-b;x.font='10px Segoe UI,Arial';let mx=Math.max(...arr.map(a=>a.v),1);if(horizontal){let rh=ih/arr.length;arr.forEach((a,i)=>{let y=t+i*rh+rh*.18,bh=rh*.62;x.textAlign='right';x.textBaseline='middle';x.fillStyle='#64746a';x.fillText(a.label.length>25?a.label.slice(0,24)+'…':a.label,l-7,y+bh/2);x.fillStyle=color;x.beginPath();x.roundRect(l,y,iw*a.v/mx,bh,4);x.fill();x.fillStyle='#34463d';x.textAlign='left';x.fillText(val(a.v),Math.min(l+iw*a.v/mx+4,w-36),y+bh/2)})}else{let step=iw/arr.length,bw=Math.min(35,step*.6);arr.forEach((a,i)=>{let bh=ih*a.v/mx,xx=l+i*step+(step-bw)/2;x.fillStyle=color;x.fillRect(xx,t+ih-bh,bw,bh);x.save();x.translate(xx+bw/2,h-4);x.rotate(-.6);x.textAlign='right';x.fillStyle='#64746a';x.fillText(a.label,this===x?'':a.label);x.restore()})}}
barChart('outletChart',D.outlet_types.map(([label,v])=>({label,v})));barChart('groupChart',D.groups.map(a=>({label:a.group,v:a.amount_kzt})),true,'#dc8740',v=>v>=1e6?(v/1e6).toFixed(1)+' млн':fmt(v,0));barChart('skuChart',D.top_skus.map(a=>({label:a.label,v:a.amount_kzt})),true,'#537dae',v=>v>=1e6?(v/1e6).toFixed(1)+' млн':fmt(v,0));
function monthChart(){let[x,w,h]=setup('monthChart'),a=D.monthly,l=48,r=48,t=18,b=35,iw=w-l-r,ih=h-t-b,mx=Math.max(...a.map(v=>v.units),1),my=Math.max(...a.map(v=>v.amount_kzt),1);x.font='9px Segoe UI,Arial';[0,.5,1].forEach(f=>{let y=t+ih*(1-f);x.strokeStyle='#e5ece6';x.beginPath();x.moveTo(l,y);x.lineTo(w-r,y);x.stroke();x.fillStyle='#68766e';x.textAlign='right';x.fillText(fmt(mx*f,0),l-4,y+3);x.textAlign='left';x.fillText((my*f/1e6).toFixed(1)+'м',w-r+4,y+3)});[["units",mx,'#176b50'],["amount_kzt",my,'#dc8740']].forEach(([key,max,c])=>{x.strokeStyle=c;x.lineWidth=2.4;x.beginPath();a.forEach((v,i)=>{let xx=l+iw*i/(a.length-1),yy=t+ih*(1-v[key]/max);i?x.lineTo(xx,yy):x.moveTo(xx,yy)});x.stroke()});a.forEach((v,i)=>{if(i%2===0||i===a.length-1){let xx=l+iw*i/(a.length-1);x.fillStyle='#68766e';x.textAlign='center';x.fillText(v.month.slice(2),xx,h-8)}})}monthChart();
function heat(){let p=D.penetration,colors=['#f1f6f0','#dcebdc','#badbbd','#84bd96','#4d936b','#176b50'],html=`<table><thead><tr><th>Тип точки</th>${p.groups.map(g=>`<th>${safe(g)}</th>`).join('')}</tr></thead><tbody>`;p.types.forEach((t,i)=>{html+=`<tr><th>${safe(t)}</th>`;p.groups.forEach((g,j)=>{let v=p.values[i][j],c=colors[Math.min(5,Math.floor(v/100*6))];html+=`<td style="background:${c};color:${v>58?'white':'#244237'}">${v}%</td>`});html+='</tr>'});document.querySelector('#heatmap').innerHTML=html+'</tbody></table><div class="legend">Чем насыщеннее зелёный, тем больше доля точек этого типа, где встречалась отгрузка группы.</div>'}heat();
const TS=D.type_stats;const reliable=TS.filter(r=>Number(r.n)>=30&&Number(r.error_multiplier)>0);const bestType=reliable.reduce((a,b)=>Number(a.error_multiplier)<Number(b.error_multiplier)?a:b,reliable[0]||TS[0]);const worstType=TS.reduce((a,b)=>Number(a.error_multiplier||0)>Number(b.error_multiplier||0)?a:b,TS[0]);const largestPlan=TS.reduce((a,b)=>Number(a.new_plan_count||0)>Number(b.new_plan_count||0)?a:b,TS[0]);document.getElementById('typeKpis').innerHTML=`<div class="kpi"><strong>${safe(bestType.type)}</strong><span>самая низкая ошибка среди типов с n ≥ 30 · ${fmt(bestType.error_multiplier,2)}×, n=${fmt(bestType.n,0)}</span></div><div class="kpi"><strong>${safe(worstType.type)}</strong><span>самая высокая ошибка · ${fmt(worstType.error_multiplier,2)}×, n=${fmt(worstType.n,0)}</span></div><div class="kpi"><strong>${safe(largestPlan.type)}</strong><span>больше всего новых рекомендаций · ${fmt(largestPlan.new_plan_count,0)}</span></div><div class="kpi"><strong>${fmt(TS.reduce((s,r)=>s+Number(r.new_plan_count||0),0),0)}</strong><span>всего выбранных новых постановок</span></div>`;
barChart('typeErrorChart',TS.filter(r=>Number(r.error_multiplier)>0).map(r=>({label:r.type,v:Number(r.error_multiplier)})),true,'#176b50',v=>fmt(v,2)+'×');barChart('typePlanChart',TS.map(r=>({label:r.type,v:Number(r.new_plan_count||0)})),true,'#dc8740',v=>fmt(v,0));
const typeCols=[['Тип точки','type'],['Точек','outlets_count'],['История, среднее шт./мес. на точку','historical_avg_units_month_per_outlet'],['Проверочных пар n','n'],['Ошибка модели ×','error_multiplier'],['WAPE','wape'],['Попадание ±30%','within_30pct'],['Ошибка базы ×','starter_error_multiplier'],['Тест-пар','forecast_pairs'],['Тест-прогноз, шт./мес.','test_forecast_units_month'],['Новые рекомендации','new_plan_count'],['Новые шт./мес.','new_plan_units_month'],['Новая сумма/мес. ₸','new_plan_amount_month']];document.getElementById('typeHead').innerHTML='<tr>'+typeCols.map(c=>`<th>${safe(c[0])}</th>`).join('')+'</tr>';document.getElementById('typeBody').innerHTML=TS.map(r=>'<tr>'+typeCols.map(c=>{let v=r[c[1]];return `<td>${c[1]==='type'?safe(v):c[1]==='new_plan_amount_month'?money(v):c[1]==='within_30pct'?fmt(Number(v)*100,1)+'%':fmt(v,c[1]==='error_multiplier'||c[1]==='starter_error_multiplier'||c[1]==='wape'?3:1)}</td>`}).join('')+'</tr>').join('');document.getElementById('typeInterpretation').textContent=` На сохранённой проверке лучше всего отработал тип «${bestType.type}» (${fmt(bestType.error_multiplier,2)}×, ${fmt(bestType.n,0)} пар); хуже — «${worstType.type}» (${fmt(worstType.error_multiplier,2)}×, ${fmt(worstType.n,0)} пар). Это усреднение: качество конкретного прогноза зависит от точки и SKU.`;
const O=D.outlet_rows,S=D.sku_rows;const pageSize=50;let pages={outlets:0,skus:0,pairs:0};let filtered={outlets:O,skus:S,pairs:[]};
function tableSetup(kind,cols,rows,filterFn,searchId,selectId,selectProp){let data=rows.map(r=>({row:r,text:JSON.stringify(r).toLowerCase()}));const render=()=>{let q=(document.getElementById(searchId).value||'').toLowerCase(),sel=selectId?document.getElementById(selectId).value:'';filtered[kind]=data.filter(x=>(!q||x.text.includes(q))&&(!sel||(sel==='__blank__'?String(x.row[selectProp]||'')==='':String(x.row[selectProp])===sel))).map(x=>x.row);let list=filtered[kind],max=Math.max(0,Math.ceil(list.length/pageSize)-1);pages[kind]=Math.min(pages[kind],max);let start=pages[kind]*pageSize,visible=list.slice(start,start+pageSize);document.getElementById(kind+'Head').innerHTML='<tr>'+cols.map(c=>`<th>${safe(c[0])}</th>`).join('')+'</tr>';document.getElementById(kind+'Body').innerHTML=visible.map(r=>'<tr>'+cols.map(c=>{let v=r[c[1]],cls=c[2]||'',html=cls==='money'?money(v):cls==='num'?fmt(v):cls==='status'?`<span class="tag ${safe(v)}">${safe(v||'без действия')}</span>`:safe(v??'');if(c[3]==='outlet')html=`<td class="link" onclick="openPairs('outlet','${safe(v)}')">${safe(v)}</td>`;else if(c[3]==='sku')html=`<td class="link" onclick="openPairs('sku','${safe(v)}')">${safe(v)}</td>`;else return `<td class="${c[4]||''}">${html}</td>`;return html}).join('')+'</tr>').join('');document.getElementById(kind+'Paging').innerHTML=`${fmt(list.length,0)} строк · ${list.length?start+1:0}–${Math.min(start+pageSize,list.length)} <button onclick="page('${kind}',-1)">Назад</button><button onclick="page('${kind}',1)">Дальше</button>`};window['render_'+kind]=render;document.getElementById(searchId).addEventListener('input',()=>{pages[kind]=0;render()});if(selectId)document.getElementById(selectId).addEventListener('change',()=>{pages[kind]=0;render()});render()}
const outletCols=[['Код','outlet_id','','outlet'],['Тип','type'],['Район','district'],['Местность','locality'],['Площадь, м²','area_m2','num'],['Кассы','checkouts','num'],['ТП','rep_id'],['Координаты','has_coordinates'],['SKU с историей','stocked_skus','num'],['Отгрузки, шт. за 12 мес.','delivered_units_12m','num'],['Возвраты, шт.','returned_units_12m','num'],['Средняя история, шт./мес.','historical_monthly_units','num'],['Тест-прогноз, шт./мес.','test_forecast_units_month','num'],['Новые рекомендации','recommended_new_skus','num'],['Новые шт./мес.','planned_new_units_month','num'],['После плана, шт./мес.','projected_monthly_reference','num']];
const skuCols=[['SKU','sku_id','','sku'],['Название','name','','','left'],['Группа','group','','','left'],['Цена, ₸','price_kzt','money'],['Мин. партия, шт.','min_pack','num'],['Вес, кг','weight_kg','num'],['Точек с отгрузкой','outlets_with_delivery','num'],['Отгружено, шт. за 12 мес.','delivered_units_12m','num'],['Возвраты, шт.','returned_units_12m','num'],['Средняя история, шт./мес.','historical_monthly_units','num'],['Тест-прогноз, шт./мес.','test_forecast_units_month','num'],['Тест-пар','test_forecast_pairs','num'],['Новые точки в плане','recommended_new_outlets','num'],['Новые шт./мес.','planned_new_units_month','num'],['После плана, шт./мес.','projected_monthly_reference','num']];
const pairCols=[['Точка','outlet_id','','outlet'],['SKU','sku_id','','sku'],['Название','name','','','left'],['Группа','group'],['Тип точки','type'],['Район','district'],['ТП','rep_id'],['Отгрузки, шт. за год','gross_units','num'],['Возвраты, шт.','return_units','num'],['История, шт./мес.','historical_monthly_units','num'],['Последняя отгрузка','last_date'],['Категория','category'],['Прогноз, шт./мес.','units_per_month','num'],['Действие','action','status'],['План шт./мес.','units','num'],['Причина','reason','','','left']];
const pairKeys=['outlet_id','sku_id','name','group','type','district','locality','rep_id','gross_units','return_units','historical_monthly_units','last_date','category','units_per_month','action','units','amount_kzt','kg','reason'];const P=D.pair_rows.map(a=>Object.fromEntries(pairKeys.map((k,i)=>[k,a[i]])));
tableSetup('outlets',outletCols,O,r=>r,'outletSearch','outletType','type');tableSetup('skus',skuCols,S,r=>r,'skuSearch','skuGroup','group');tableSetup('pairs',pairCols,P,r=>r,'pairSearch','pairAction','action');
function page(k,d){pages[k]=Math.max(0,pages[k]+d);window['render_'+k]()};function openPairs(by,val){document.querySelector('[data-pane="pairs"]').click();let el=document.getElementById('pairSearch');el.value=val;pages.pairs=0;render_pairs()};
function downloadFiltered(kind){let arr=filtered[kind]||[],cols=kind==='outlets'?outletCols:kind==='skus'?skuCols:pairCols,keys=cols.map(c=>c[1]),quote=x=>'"'+String(x??'').replaceAll('"','""')+'"';let csv=[keys.join(','),...arr.map(r=>keys.map(k=>quote(r[k])).join(','))].join('\r\n');let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}));a.download=kind+'_filtered.csv';a.click();URL.revokeObjectURL(a.href)}
const repTypes=[...new Set(O.map(r=>r.type))].sort(),groups=[...new Set(S.map(r=>r.group))].sort();document.getElementById('outletType').innerHTML+=[...new Set(repTypes)].map(x=>`<option>${safe(x)}</option>`).join('');document.getElementById('skuGroup').innerHTML+=[...new Set(groups)].map(x=>`<option>${safe(x)}</option>`).join('');
const qcols=[['Срез','slice'],['Пар','n'],['Ошибка модели, ×','error_multiplier'],['WAPE модели','wape'],['В пределах ±30%','within_30pct'],['Прогноз/факт','forecast_to_actual'],['Ошибка базы, ×','starter_error_multiplier'],['WAPE базы','starter_wape']];document.getElementById('qualityHead').innerHTML='<tr>'+qcols.map(c=>`<th>${safe(c[0])}</th>`).join('')+'</tr>';document.getElementById('qualityBody').innerHTML=D.validation.map(r=>'<tr>'+qcols.map(c=>`<td>${c[1]==='slice'?safe(r[c[1]]):c[1]==='n'?fmt(r[c[1]],0):fmt(r[c[1]],3)}</td>`).join('')+'</tr>').join('');document.getElementById('qualityCards').innerHTML=`<div class="kpi"><strong>${fmt(D.kpis.validation_error,3)}×</strong><span>ошибка ML-модели</span></div><div class="kpi"><strong>${fmt(D.kpis.baseline_error,3)}×</strong><span>ошибка стартовой базы</span></div><div class="kpi"><strong>${fmt(D.kpis.validation_wape*100,1)}%</strong><span>WAPE модели</span></div>`;
</script></body></html>'''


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
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="Исходный ZIP кейса")
    parser.add_argument("--submission", type=Path, default=Path("submission"), help="Папка с выходными CSV модели")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("index.html"), help="Куда сохранить сайт")
    args = parser.parse_args()
    data = build_data(args.zip, args.submission)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(PAGE.replace("__DATA__", json.dumps(json_safe(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False)), encoding="utf-8")
    print(f"Dashboard written: {args.output} ({args.output.stat().st_size:,} bytes)")
    print(f"Rows: {len(data['outlet_rows']):,} outlets, {len(data['sku_rows']):,} SKUs, {len(data['pair_rows']):,} outlet-SKU pairs")


if __name__ == "__main__":
    main()
