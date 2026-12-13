"""Категории, рекомендации и четыре файла сдачи; без дополнительного обучения."""

import json
import numpy as np
import pandas as pd

from metrix.evaluation import regression_metrics


def categories(frame, count):
    result = frame[["outlet_id", "sku_id"]].copy()
    result["category"] = "KA"
    rules = []
    for sku, subset in frame[frame.is_key_account == 0].groupby("sku_id", sort=True):
        edges = np.unique(np.quantile(subset.units_per_month, np.arange(1, count) / count))
        bins = np.searchsorted(edges, subset.units_per_month, side="right") + 1
        result.loc[subset.index, "category"] = [f"P{b}" for b in bins]
        rules.append({"sku_id": sku, "thresholds_units_per_month": edges.tolist(), "count": int(len(edges) + 1)})
    return result, rules


def run_delivery(config):
    paths = config["paths"]
    output = paths["submission_dir"]
    reports = paths["reports_dir"] / "delivery"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    outlets = pd.read_csv(paths["data_dir"] / "outlets.csv")
    skus = pd.read_csv(paths["data_dir"] / "skus.csv")
    reps = pd.read_csv(paths["data_dir"] / "reps.csv")
    all_pred = pd.read_csv(paths["reports_dir"] / "models/all_pair_predictions.csv.gz")
    frame = all_pred.merge(outlets, on="outlet_id", validate="many_to_one").merge(skus, on="sku_id", validate="many_to_one")
    oof = pd.read_csv(paths["reports_dir"] / "models/validation_predictions.csv")
    category_table, rules = categories(frame, 4)
    counts = category_table[category_table.category != "KA"].groupby("sku_id").category.nunique()
    if not counts.between(3, 6).all():
        raise ValueError("Не выполнено требование 3–6 категорий на товар.")
    category_table.to_csv(output / "categories.csv", index=False)
    (reports / "category_rules.json").write_text(json.dumps(rules, ensure_ascii=False, indent=2) + "\n")
    # Oracle-style within-category dispersion proxy, NOT the organizer's full S2.
    proxy = []
    for count in [3, 4, 5]:
        validation_frame = oof.rename(columns={"prediction": "units_per_month_pred"}).copy()
        validation_frame["units_per_month"] = validation_frame.units_per_month_pred
        cats, _ = categories(validation_frame, count)
        joined = validation_frame[["outlet_id", "sku_id", "actual"]].merge(cats, on=["outlet_id", "sku_id"], validate="one_to_one")
        oracle = joined.groupby(["sku_id", "category"]).actual.transform("median")
        proxy.append({"n_categories": count, **regression_metrics(joined.actual, oracle)})
    pd.DataFrame(proxy).to_csv(reports / "category_proxy.csv", index=False)
    # Explain one SKU with a range, typical outlet type and an example per category.
    example = frame.merge(category_table, on=["outlet_id", "sku_id"], validate="one_to_one")
    example = example[example.sku_id == skus.iloc[0].sku_id]
    portraits = example.groupby("category").agg(
        n_outlets=("outlet_id", "size"), min_forecast=("units_per_month", "min"),
        max_forecast=("units_per_month", "max"), example_outlet=("outlet_id", "first"),
        typical_type=("type", lambda x: x.mode().iloc[0]))
    portraits.to_csv(reports / "category_examples.csv")

    test = pd.read_csv(paths["data_dir"] / "test_pairs.csv")
    forecast = test.merge(all_pred, on=["outlet_id", "sku_id"], validate="one_to_one")
    forecast["units_per_month"] = forecast.units_per_month.round(2)
    forecast.to_csv(output / "forecast.csv", index=False)

    history = pd.read_csv(paths["processed_dir"] / "history_pairs.csv")
    candidate = frame.merge(history[["outlet_id", "sku_id", "has_any_document"]], on=["outlet_id", "sku_id"], how="left", validate="one_to_one")
    val_index = pd.read_csv(paths["features_dir"] / "validation_index.csv")
    val_keys = pd.MultiIndex.from_frame(val_index[["outlet_id", "sku_id"]])
    candidate = candidate[candidate.has_any_document.isna() & ~pd.MultiIndex.from_frame(candidate[["outlet_id", "sku_id"]]).isin(val_keys)].copy()
    candidate["risk_bad_pack"] = np.nan
    candidate["expected_units"] = np.nan
    candidate["expected_utility_kzt"] = np.nan
    residual = np.log1p(oof.actual) - np.log1p(oof.prediction)
    for group, subset in candidate.groupby("group", sort=True):
        errors = residual[oof.group == group].to_numpy()
        # Empirical residual resampling: a practical assumption, not a calibrated guarantee.
        for offset in range(0, len(subset), 3000):
            part = subset.iloc[offset:offset + 3000]
            quantities = np.maximum(0, np.expm1(np.log1p(part.units_per_month.to_numpy())[:, None] + errors[None, :]))
            bad = 2 * quantities < part.min_pack.to_numpy()[:, None]
            price = part.price_kzt.to_numpy()[:, None]
            utility = np.where(bad, -part.min_pack.to_numpy()[:, None] * price, quantities * price)
            candidate.loc[part.index, "risk_bad_pack"] = bad.mean(axis=1)
            candidate.loc[part.index, "expected_units"] = quantities.mean(axis=1)
            candidate.loc[part.index, "expected_utility_kzt"] = utility.mean(axis=1)
    candidate.to_csv(reports / "new_candidates.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    candidate[["rep_id","outlet_id","sku_id","units_per_month","expected_units","risk_bad_pack","expected_utility_kzt"]].to_csv(reports / "all_new_pair_forecasts.csv",index=False,float_format="%.12g")
    safe = candidate[(candidate.risk_bad_pack <= .25) & (candidate.expected_utility_kzt > 0)]
    new = (safe.sort_values(["expected_utility_kzt", "outlet_id", "sku_id"], ascending=[False, True, True])
           .groupby("rep_id", sort=False).head(config["max_new_per_rep"])).copy()
    new["units"] = new.expected_units
    new["action"] = "new"
    context = pd.read_csv(paths["features_dir"] / "pair_features.csv.gz",
                          usecols=["outlet_id", "sku_id", "target_group_other_n_skus"])
    new = new.merge(context, on=["outlet_id", "sku_id"], validate="one_to_one")
    samples = oof.groupby("group").size().to_dict()
    new["reason"] = [f"Других товаров группы: {r.target_group_other_n_skus:g}; медиана {r.units_per_month:.1f} шт./мес.; минимальная партия {r.min_pack:g} шт.; слабая партия в {round(r.risk_bad_pack*samples[r.group])}/{samples[r.group]} исторических вариантах"
                     for r in new.itertuples()]

    ship = pd.read_csv(paths["processed_dir"] / "shipments_clean.csv", parse_dates=["date"])
    from metrix.plan_rules import existing_item_status
    stats = existing_item_status(ship, config["history_end"])
    current = stats.reset_index().merge(outlets[["outlet_id", "rep_id"]], on="outlet_id", validate="many_to_one").merge(skus, on="sku_id", validate="many_to_one")
    # A short list of especially risky unstocked pairs, alongside stale existing items.
    rejected = (candidate[candidate.risk_bad_pack >= .7]
                .sort_values(["risk_bad_pack", "outlet_id", "sku_id"], ascending=[False, True, True])
                .groupby("rep_id", sort=False).head(5)).copy()
    rejected["action"] = "do_not_sell"
    rejected["units"] = 0.
    rejected["reason"] = [f"Новая постановка рискованна: оценка риска минимальной партии {risk:.0%}" for risk in rejected.risk_bad_pack]
    columns = ["rep_id", "outlet_id", "sku_id", "action", "units", "price_kzt", "weight_kg", "reason"]
    plan = pd.concat([current[columns], new[columns], rejected[columns]], ignore_index=True)
    plan["units"] = plan.units.round(1)
    plan["amount_kzt"] = (plan.units * plan.price_kzt).round()
    plan["kg"] = (plan.units * plan.weight_kg).round(2)
    plan = plan[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]]
    plan = plan.sort_values(["rep_id", "action", "outlet_id", "sku_id"]).reset_index(drop=True)
    if plan.duplicated(["outlet_id", "sku_id"]).any():
        raise ValueError("Противоречащие действия для одной пары.")
    if (plan[plan.action == "new"].groupby("rep_id").size() > config["max_new_per_rep"]).any():
        raise ValueError("Превышен лимит новых постановок.")
    if not (plan.rep_id == plan.outlet_id.map(outlets.set_index("outlet_id").rep_id)).all():
        raise ValueError("Постановка чужому ТП.")
    if not np.isfinite(plan[["units", "amount_kzt", "kg"]]).all().all() or not plan.units.ge(0).all():
        raise ValueError("Некорректные числовые значения плана.")
    new_keys = pd.MultiIndex.from_frame(plan.loc[plan.action == "new", ["outlet_id", "sku_id"]])
    if new_keys.isin(val_keys).any() or new_keys.isin(pd.MultiIndex.from_frame(history[["outlet_id", "sku_id"]])).any():
        raise ValueError("Недопустимая новая постановка.")
    plan.to_csv(output / "plan.csv", index=False)
    plan.merge(reps, on="rep_id", validate="many_to_one").groupby(["supervisor_id", "rep_id", "action"]).agg(
        rows=("sku_id", "size"), units=("units", "sum"), amount_kzt=("amount_kzt", "sum")).to_csv(reports / "supervisor_summary.csv")
    new[["rep_id", "outlet_id", "sku_id", "units_per_month", "expected_units", "risk_bad_pack", "expected_utility_kzt"]].to_csv(reports / "new_placement_risk.csv", index=False)

    from metrix.case_reports import write_method
    write_method(config)
    summary = {"forecast_pairs": len(forecast), "category_pairs": len(category_table), "all_pairs_scored":len(all_pred), "eligible_new_pairs_scored":len(candidate), "safe_candidates":len(safe), "selection_universe":"all outlet x SKU pairs excluding any raw history and validation; not restricted to test",
               "actions": plan.action.value_counts().to_dict(), "new_per_rep": plan[plan.action == "new"].groupby("rep_id").size().to_dict(),
               "new_predicted_revenue_kzt": float(plan.loc[plan.action == "new", "amount_kzt"].sum()),
               "risk_policy": "Empirical OOF log residuals by product group; probability bad pack <= 25%; utility per brief is a proxy, not official S3.",
               "checks": "No duplicate actions; owner, cap, history/val exclusions, nonnegative finite values verified."}
    (reports / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (reports / "README.md").write_text(
        "# Категории и план\n\nЧетыре файла результата находятся в submission/.\n\n"
        "Категории: четыре уровня потенциала отдельно для каждого SKU, сети — KA. Диапазоны и пример — category_rules.json и category_examples.csv.\n\n"
        "Новые постановки ранжированы по средней выручке со штрафом за слабую партию и риском ≤25%. Распределение получено из OOF-ошибок группы; это предположение о переносимости ошибок, не гарантия.\n\n"
        "В forecast — медианный прогноз для основной метрики, в plan — ожидаемый объём для выручки. Они различаются по назначению. Для current используется история, для do_not_sell объём равен нулю.\n\n"
        "Категорийный proxy использует медианы истинных ответов внутри локальных категорий и оптимистичен в малых группах; он не воспроизводит официальный S2. S3 без скрытых потенциалов не посчитан.\n\n"
        "План не учитывает неизвестные маржу, остатки, маршруты и каннибализацию. Суммы — ожидаемая выручка, не фактический эффект или прибыль.\n", encoding="utf-8")
    print(f"Сдача: {len(forecast)} прогнозов, {len(category_table)} категорий, {len(new)} новых постановок. Файлы: {output}", flush=True)
    return 0
