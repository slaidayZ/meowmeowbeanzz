"""Воспроизведение стартового прогноза и сохранение точки сравнения."""

import json
import platform

import numpy as np
import pandas as pd

from metrix.evaluation import metric_breakdowns, regression_metrics
from metrix.forecasting import StarterBaseline


def run_baseline(config: dict) -> int:
    data = config["paths"]["data_dir"]
    outlets = pd.read_csv(data / "outlets.csv")
    skus = pd.read_csv(data / "skus.csv")
    shipments = pd.read_csv(data / "shipments.csv")
    validation = pd.read_csv(data / "val_pairs.csv")
    test = pd.read_csv(data / "test_pairs.csv")
    for table, keys in [(outlets, ["outlet_id"]), (skus, ["sku_id"]),
                        (validation, ["outlet_id", "sku_id"]), (test, ["outlet_id", "sku_id"])]:
        if table[keys].isna().any().any() or table.duplicated(keys).any():
            raise ValueError(f"Пустые или повторяющиеся ключи: {keys}")
    for pairs in [validation, test]:
        if not pairs["outlet_id"].isin(outlets["outlet_id"]).all() or not pairs["sku_id"].isin(skus["sku_id"]).all():
            raise ValueError("В проверочных или тестовых парах есть неизвестные точки или SKU.")
    if pd.to_datetime(shipments["date"]).max() > pd.Timestamp(config["history_end"]):
        raise ValueError("В отгрузках есть даты позже конца истории из config.json.")

    model = StarterBaseline().fit(shipments, outlets, config["history_end"])
    val_predictions = validation.rename(columns={"units_per_month": "actual"}).copy()
    val_predictions["prediction"] = model.predict(validation)
    val_predictions = (val_predictions
                       .merge(outlets[["outlet_id", "type", "opened_at"]], on="outlet_id", validate="many_to_one")
                       .merge(skus[["sku_id", "group"]], on="sku_id", validate="many_to_one"))
    val_predictions["outlet_age_group"] = np.where(
        val_predictions["opened_at"].notna(), "recently_opened", "established")
    test_predictions = test.copy()
    test_predictions["units_per_month"] = model.predict(test)
    if not np.isfinite(test_predictions["units_per_month"]).all() or not test_predictions["units_per_month"].ge(0).all():
        raise ValueError("Некорректные тестовые прогнозы.")
    metrics = regression_metrics(val_predictions["actual"], val_predictions["prediction"])
    breakdowns = metric_breakdowns(val_predictions)
    output = config["paths"]["reports_dir"] / "baseline"
    output.mkdir(parents=True, exist_ok=True)
    val_predictions.to_csv(output / "validation_predictions.csv", index=False, float_format="%.12g")
    test_predictions.to_csv(output / "test_predictions.csv", index=False, float_format="%.12g")
    breakdowns.to_csv(output / "metrics_by_segment.csv", index=False, float_format="%.12g")
    model.rates.to_csv(output / "category_rates.csv", index=False, float_format="%.12g")
    summary = {
        "method": "organizer_starter_baseline",
        "reference": "references/original/starter.ipynb, cells 7/9/11/13",
        "history_end": config["history_end"],
        "target_months": config["target_months"],
        "uses_validation_labels_for_fit": False,
        "cleaning": "Only the organizer's duplicate removal; extended cleaning not applied.",
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "data": {**model.fit_info, "validation_pairs": int(len(validation)), "test_pairs": int(len(test)),
                 "validation_unique_outlets": int(validation["outlet_id"].nunique()),
                 "test_unique_outlets": int(test["outlet_id"].nunique()),
                 "validation_test_outlet_overlap": len(set(validation["outlet_id"]) & set(test["outlet_id"]))},
        "metrics": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Стартовый прогноз: точка сравнения", "",
        "Воспроизведён метод организаторов: медиана месячных отгрузок SKU по типу точки, ключевые клиенты отдельно.",
        "При расчёте средней истории учитываются возвраты и месяцы с первой положительной отгрузки.",
        "Как в исходном ноутбуке, удалены только дубли. Ошибки количества пока не исправлены.",
        "Ответы val_pairs не использованы при построении прогноза.", "",
        "| Показатель | Значение |", "|---|---:|",
        f"| Проверочных пар | {metrics['n_pairs']} |",
        f"| MAE по ln(1 + штуки), меньше лучше | {metrics['log_mae']:.6f} |",
        f"| Ошибка в разах по формуле ноутбука, меньше лучше | {metrics['error_factor']:.3f} |",
        f"| WAPE, меньше лучше | {metrics['wape']:.1%} |",
        f"| Попадание в ±30%, больше лучше | {metrics['within_30pct']:.1%} |",
        f"| Суммарный прогноз / факт | {metrics['prediction_to_actual']:.3f} |", "",
        "Попадание в ±30% рассчитано только для положительных ответов, как в ноутбуке организаторов.",
        "Ошибка в разах — exp(MAE по ln(1 + штуки)); это не обычная относительная ошибка.",
        "WAPE и отношение сумм используют все пары, включая нулевые ответы.", "",
        "## Ошибки по товарным группам", "",
        "| Группа | Пар | MAE по ln(1 + штуки) | WAPE | Прогноз / факт |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in breakdowns[breakdowns["dimension"] == "group"].itertuples():
        lines.append(f"| {row.segment} | {row.n_pairs} | {row.log_mae:.4f} | {row.wape:.1%} | {row.prediction_to_actual:.3f} |")
    lines += ["", "## Файлы", "",
              "- `metrics.json`: точные метрики, параметры и версии библиотек.",
              "- `metrics_by_segment.csv`: ошибки по группам товаров, типам точек и недавно открывшимся точкам.",
              "- `validation_predictions.csv`: ответы и прогнозы для разбора ошибок.",
              "- `test_predictions.csv`: стартовый прогноз всех тестовых пар; это ещё не финальная сдача.",
              "- `category_rates.csv`: медианы по SKU и категориям стартового метода.", "",
              "## Ограничения", "",
              "Это локальные метрики прогноза S1, без перевода в баллы лидерборда. S2 и S3 здесь не оцениваются.",
              "В val и test разные точки: будущие модели проверяем с разделением по outlet_id.",
              "Следующий этап — очистка документов с журналом изменений и сравнение с этой точкой отсчёта."]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Стартовый прогноз сохранён: {output}")
    print(f"MAE(log1p): {metrics['log_mae']:.6f}; WAPE: {metrics['wape']:.1%}; попадание в ±30%: {metrics['within_30pct']:.1%}.")
    print(f"Проверочных пар: {len(validation)}; тестовых прогнозов: {len(test_predictions)}.")
    return 0
