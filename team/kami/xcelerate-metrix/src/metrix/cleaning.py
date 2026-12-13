"""Первичная очистка с сохранением всех исключений и неоднозначных строк."""

import json

import numpy as np
import pandas as pd

from metrix.evaluation import regression_metrics
from metrix.forecasting import StarterBaseline


def run_cleaning(config: dict) -> int:
    paths = config["paths"]
    raw = paths["data_dir"]
    processed = paths["processed_dir"]
    reports = paths["reports_dir"] / "cleaning"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    shipments = pd.read_csv(raw / "shipments.csv")
    outlets = pd.read_csv(raw / "outlets.csv")
    skus = pd.read_csv(raw / "skus.csv")
    original_columns = list(shipments.columns)
    duplicates = shipments.duplicated(original_columns, keep="first")
    shipments.insert(0, "source_record", np.arange(1, len(shipments) + 1))
    duplicate_rows = shipments.loc[duplicates].copy()
    duplicate_rows["issue"] = "exact_duplicate"
    unique = shipments.loc[~duplicates].copy()
    unique["issue"] = ""

    def flag(mask, reason):
        unique.loc[mask, "issue"] = unique.loc[mask, "issue"].map(
            lambda value: f"{value}|{reason}".strip("|"))

    flag(unique[["doc_id", "date", "outlet_id", "sku_id", "doc_type", "units", "amount_kzt"]].isna().any(axis=1), "missing_required_value")
    flag(~unique["outlet_id"].isin(outlets["outlet_id"]), "unknown_outlet")
    flag(~unique["sku_id"].isin(skus["sku_id"]), "unknown_sku")
    date = pd.to_datetime(unique["date"], errors="coerce")
    flag(date.isna() | (date < pd.Timestamp(config["history_start"])) | (date > pd.Timestamp(config["history_end"])), "invalid_history_date")
    for column in ["units", "amount_kzt"]:
        flag(~np.isfinite(unique[column]), f"invalid_{column}")
    flag(~unique["doc_type"].isin(["отгрузка", "возврат"]), "unknown_document_type")
    flag(unique["units"] == 0, "zero_quantity")
    flag((unique["doc_type"] == "отгрузка") & ((unique["units"] < 0) | (unique["amount_kzt"] <= 0)), "shipment_sign_mismatch")
    flag((unique["doc_type"] == "возврат") & ((unique["units"] > 0) | (unique["amount_kzt"] > 0)), "return_sign_mismatch")
    flag((unique["units"] % 1) != 0, "noninteger_units")
    quarantine = unique.loc[unique["issue"] != ""].copy()
    clean = unique.loc[unique["issue"] == ""].drop(columns="issue").copy()

    clean = clean.merge(skus[["sku_id", "price_kzt"]], on="sku_id", how="left", validate="many_to_one")
    clean["price_ratio"] = clean["amount_kzt"] / (clean["units"] * clean["price_kzt"])
    settings = config["cleaning"]
    clean["quantity_price_flag"] = (clean["doc_type"] == "отгрузка") & (
        (clean["price_ratio"] < settings["price_ratio_flag_lower"]) |
        (clean["price_ratio"] > settings["price_ratio_flag_upper"]))
    # This is a diagnostic flag, not evidence of which numeric field is wrong.
    suspicious = clean.loc[clean["quantity_price_flag"]].copy()
    suspicious["issue"] = "price_quantity_mismatch_retained"
    clean = clean.sort_values(["date", "doc_id", "sku_id", "source_record"]).reset_index(drop=True)
    clean.drop(columns="price_kzt").to_csv(processed / "shipments_clean.csv", index=False)

    monthly = (clean.assign(month=clean["date"].str[:7])
               .groupby(["month", "outlet_id", "sku_id"], as_index=False)
               .agg(units=("units", "sum"), amount_kzt=("amount_kzt", "sum"),
                    n_rows=("source_record", "size"), quantity_price_flag=("quantity_price_flag", "max")))
    # Negative net months are possible because returns relate to prior deliveries.
    monthly.to_csv(processed / "shipments_monthly_clean.csv", index=False)

    # Keep the fact of ANY historical document, including quarantined zero rows.
    # Otherwise a damaged document could incorrectly turn a pair into a new placement.
    exposure = (unique.assign(positive_shipment=(unique["doc_type"] == "отгрузка") & (unique["units"] > 0))
                .groupby(["outlet_id", "sku_id"], as_index=False)
                .agg(first_document=("date", "min"), last_document=("date", "max"),
                     n_document_rows=("source_record", "size"),
                     has_positive_shipment=("positive_shipment", "max")))
    exposure["has_any_document"] = True
    exposure.to_csv(processed / "history_pairs.csv", index=False)
    outlet_features = outlets.copy()
    for column in ["area_m2", "checkouts"]:
        outlet_features[f"{column}_missing"] = outlet_features[column].isna()
    outlet_features["has_known_opening_date"] = outlet_features["opened_at"].notna()
    outlet_features.to_csv(processed / "outlets_clean.csv", index=False)

    duplicate_rows.to_csv(reports / "duplicates.csv", index=False)
    quarantine.to_csv(reports / "quarantine.csv", index=False)
    suspicious.to_csv(reports / "flagged_retained.csv", index=False)
    ledger = pd.concat([
        duplicate_rows[["source_record", "issue"]].assign(disposition="duplicate_removed"),
        quarantine[["source_record", "issue"]].assign(disposition="quarantined"),
        suspicious[["source_record", "issue"]].assign(disposition="retained_flagged"),
    ], ignore_index=True).sort_values("source_record")
    ledger.to_csv(reports / "change_log.csv", index=False)

    validation = pd.read_csv(raw / "val_pairs.csv")
    cleaned_model = StarterBaseline().fit(clean, outlets, config["history_end"])
    cleaned_predictions = validation.rename(columns={"units_per_month": "actual"}).copy()
    cleaned_predictions["prediction"] = cleaned_model.predict(validation)
    cleaned_predictions.to_csv(reports / "validation_predictions.csv", index=False, float_format="%.12g")
    cleaned_metrics = regression_metrics(cleaned_predictions["actual"], cleaned_predictions["prediction"])
    baseline_summary = json.loads((paths["reports_dir"] / "baseline/metrics.json").read_text(encoding="utf-8"))
    comparison = pd.DataFrame([
        {"method": "organizer_starter", **baseline_summary["metrics"]},
        {"method": "same_method_after_primary_cleaning", **cleaned_metrics},
    ])
    comparison.to_csv(reports / "baseline_comparison.csv", index=False, float_format="%.12g")

    if len(shipments) != len(duplicate_rows) + len(quarantine) + len(clean):
        raise ValueError("Нарушен баланс строк очистки.")
    if not np.isclose(unique["units"].sum(), clean["units"].sum() + quarantine["units"].sum()):
        raise ValueError("Нарушен баланс количества.")
    if not np.isclose(unique["amount_kzt"].sum(), clean["amount_kzt"].sum() + quarantine["amount_kzt"].sum()):
        raise ValueError("Нарушен баланс сумм.")
    if not np.isclose(monthly["units"].sum(), clean["units"].sum()) or not np.isclose(monthly["amount_kzt"].sum(), clean["amount_kzt"].sum()):
        raise ValueError("Месячные итоги не совпадают с очищенными документами.")
    if clean["units"].eq(0).any() or clean.duplicated(original_columns).any():
        raise ValueError("В очищенных документах остались нулевые количества или точные дубли.")
    if int((clean["doc_type"] == "возврат").sum()) != int(((unique["doc_type"] == "возврат") & (unique["issue"] == "")).sum()):
        raise ValueError("Потеряны допустимые возвраты.")

    test_pairs = pd.read_csv(raw / "test_pairs.csv")
    test_history = test_pairs.merge(exposure, on=["outlet_id", "sku_id"], how="inner", validate="one_to_one")
    test_history.to_csv(reports / "test_pairs_with_documents.csv", index=False)
    summary = {
        "stage": "primary_cleaning",
        "policy": "Exact duplicates removed; unusable records quarantined; ambiguous quantities retained with flags.",
        "row_counts": {"raw": len(shipments), "duplicates_removed": len(duplicate_rows),
                       "quarantined": len(quarantine), "retained": len(clean),
                       "retained_flagged": len(suspicious), "monthly_rows": len(monthly),
                       "historical_pairs_any_document": len(exposure)},
        "quarantine_reasons": {str(key): int(value) for key, value in quarantine["issue"].value_counts().items()},
        "retained_return_rows": int((clean["doc_type"] == "возврат").sum()),
        "negative_net_months_retained": int((monthly["units"] < 0).sum()),
        "reconciliation": {
            "rows_balanced": True,
            "units_after_dedup": float(unique["units"].sum()),
            "units_retained": float(clean["units"].sum()),
            "units_quarantined": float(quarantine["units"].sum()),
            "amount_after_dedup": float(unique["amount_kzt"].sum()),
            "amount_retained": float(clean["amount_kzt"].sum()),
            "amount_quarantined": float(quarantine["amount_kzt"].sum()),
            "monthly_totals_match": True,
        },
        "missing_outlet_fields_preserved": {col: int(outlets[col].isna().sum()) for col in ["area_m2", "checkouts"]},
        "test_pairs_with_any_document": len(test_history),
        "price_ratio_flag_thresholds": settings,
        "metrics_after_cleaning": cleaned_metrics,
        "log_mae_change_vs_starter": cleaned_metrics["log_mae"] - baseline_summary["metrics"]["log_mae"],
    }
    (reports / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Первичная очистка отгрузок", "",
        "Исходные CSV не изменены. Каждая строка результата связана с номером записи исходного shipments.csv (`source_record`, начиная с 1 без заголовка).", "",
        "| Действие | Строк |", "|---|---:|",
        f"| Исходные документы | {len(shipments)} |",
        f"| Удалены точные дубли | {len(duplicate_rows)} |",
        f"| Отложены в карантин | {len(quarantine)} |",
        f"| Сохранены в очищенной истории | {len(clean)} |",
        f"| Из сохранённых помечены как подозрительные | {len(suspicious)} |", "",
        "Карантин хранится отдельно: его строки не участвуют в расчёте объёмов и сумм, но не удалены из проекта.",
        "Нулевое количество при положительной сумме не позволяет надёжно восстановить штуки. Нулевые возвраты также исключены из количественной истории.",
        f"Сохранены {summary['retained_return_rows']} ненулевых возвратов и {summary['negative_net_months_retained']} месяцев с отрицательным нетто-количеством.", "",
        "## Подозрительные количества", "",
        "Для положительных отгрузок рассчитано отношение суммы документа к количеству × справочной цене SKU.",
        f"Строки с отношением ниже {settings['price_ratio_flag_lower']} или выше {settings['price_ratio_flag_upper']} помечены, но их исходные числа сохранены.",
        "Расхождение может быть связано с количеством, ценой или суммой. Порог — диагностическое правило, не доказательство ошибки.",
        "Автоматическое восстановление количества по цене и отсечение крупных отгрузок не применялись.", "",
        "## Результат проверки", "",
        "Баланс количества и суммы сверён между уникальными, сохранёнными и карантинными строками. Месячные итоги сверены с очищенными документами.",
        f"MAE по ln(1 + штуки) после очистки: {cleaned_metrics['log_mae']:.6f}; изменение относительно стартового метода: {summary['log_mae_change_vs_starter']:+.6f}.",
        "Удаление дублей уже было частью стартового метода, а строки с нулевым количеством не меняли его количественные суммы. Поэтому улучшение прогноза от этой первичной очистки не следует ожидать автоматически.", "",
        "## Сохранённые особенности", "",
        "Пропуски площади и касс сохранены с отдельными индикаторами. Заполнение значений будет выполняться на этапе признаков с учётом проверки модели.",
        "Месячная таблица содержит наблюдаемые записи; отсутствие строки не считается автоматически нулевым спросом.",
        "В history_pairs.csv сохранён факт любого документа, в том числе карантинного: такие пары нельзя автоматически считать новыми.",
        f"Для {len(test_history)} тестовых пар найдены исторические документы. Они сохранены в отдельном диагностическом файле; все тестовые пары по-прежнему требуют прогноза.", "",
        "## Файлы", "",
        "- `data/processed/shipments_clean.csv`: документы с диагностическими признаками.",
        "- `data/processed/shipments_monthly_clean.csv`: заново собранные месяцы с учётом возвратов.",
        "- `data/processed/history_pairs.csv`: история наличия документов для проверки допустимости новых постановок.",
        "- `data/processed/outlets_clean.csv`: точки с индикаторами пропусков.",
        "- В этой папке: `change_log.csv`, `duplicates.csv`, `quarantine.csv`, `flagged_retained.csv`, `baseline_comparison.csv`, `validation_predictions.csv`, `test_pairs_with_documents.csv`, `summary.json`.",
    ]
    (reports / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Первичная очистка: {len(duplicate_rows)} дублей, {len(quarantine)} карантинных строк, {len(suspicious)} сохранённых с флагом.")
    print(f"Очищенные данные: {processed}; отчёт: {reports}")
    print(f"MAE(log1p) после первичной очистки: {cleaned_metrics['log_mae']:.6f}.")
    return 0
