"""Один ARIMA(1,1,0) на группу: диагностическая временная поправка, не замена cold-start модели."""

import json
import warnings
import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.arima.model import ARIMA
from metrix.evaluation import regression_metrics


def run_arima(config):
    paths = config["paths"]
    output = paths["reports_dir"] / "arima"
    output.mkdir(parents=True, exist_ok=True)
    ship = pd.read_csv(paths["processed_dir"] / "shipments_clean.csv", parse_dates=["date"])
    outlets = pd.read_csv(paths["data_dir"] / "outlets.csv")
    skus = pd.read_csv(paths["data_dir"] / "skus.csv")
    # Fixed cohort avoids growth caused merely by newly opened outlets.
    cohort = outlets.loc[outlets.opened_at.isna(), "outlet_id"]
    ship = ship[ship.outlet_id.isin(cohort)].merge(skus[["sku_id", "group"]], on="sku_id", validate="many_to_one")
    ship["month"] = ship.date.dt.to_period("M")
    months = pd.period_range(pd.Timestamp(config["history_start"]), pd.Timestamp(config["history_end"]), freq="M")
    end = pd.Timestamp(config["history_end"])
    observed_days = np.array([min(end, month.end_time.normalize()).day for month in months])
    series = []
    factors = []
    for group, part in ship.groupby("group", sort=True):
        # Money is less sensitive to corrupted quantities; normalize November's 29 days.
        monthly = part.groupby("month").amount_kzt.sum().reindex(months, fill_value=0).clip(lower=0)
        rate = monthly.to_numpy() / observed_days * 30 / len(cohort)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = ARIMA(np.log1p(rate), order=(1, 1, 0), trend="t").fit(method_kwargs={"maxiter": 300})
        converged = bool(fit.mle_retvals.get("converged", False))
        predicted = np.maximum(0, np.expm1(fit.forecast(3))) if converged else np.full(3, rate[-1])
        ratio = float(predicted[1:3].mean() / rate[-3:].mean())
        factor = float(np.clip(1 + .5 * (ratio - 1), .75, 1.25)) if converged else 1.0
        factors.append({"group": group, "raw_ratio": ratio, "damped_factor": factor,
                        "converged": converged,
                        "warnings": sorted(set(str(w.message) for w in caught))})
        for month, value in zip(months, rate):
            series.append({"group": group, "month": str(month), "kind": "history", "value": float(value)})
        for month, value in zip(pd.period_range(months[-1]+1, periods=3, freq="M"), predicted):
            series.append({"group": group, "month": str(month), "kind": "arima" if converged else "fallback", "value": float(value)})
    oof = pd.read_csv(paths["reports_dir"] / "models/validation_predictions.csv")
    factor_map = {row["group"]: row["damped_factor"] for row in factors}
    adjusted = oof.prediction * oof.group.map(factor_map)
    comparison = pd.DataFrame([
        {"method": json.loads((paths["reports_dir"] / "models/summary.json").read_text())["selected_method"], **regression_metrics(oof.actual, oof.prediction)},
        {"method": "catboost_arima_group", **regression_metrics(oof.actual, adjusted)},
    ])
    folds = []
    for fold, subset in oof.groupby("fold"):
        base = regression_metrics(subset.actual, subset.prediction)["log_mae"]
        trial = regression_metrics(subset.actual, adjusted.loc[subset.index])["log_mae"]
        folds.append({"fold": int(fold), "catboost_log_mae": base, "arima_log_mae": trial, "difference": trial-base})
    comparison.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(series).to_csv(output / "group_series.csv", index=False)
    pd.DataFrame(folds).to_csv(output / "fold_comparison.csv", index=False)
    (output / "summary.json").write_text(json.dumps({
        "statsmodels_version": statsmodels.__version__, "order": [1,1,0], "trend": "t",
        "formula": "Δz_t = c + φ Δz_(t-1) + ε_t; z_t = log(1 + monthly flow per established outlet)",
        "factors": factors, "comparison": comparison.to_dict("records"),
        "folds_improved": sum(row["difference"] < 0 for row in folds),
        "adopted": False,
        "note": "Diagnostic only: group revenue trends need not transfer to new SKU units. CatBoost already learns from future-placement labels. Main submission stays unchanged; a better proxy alone does not establish transferability.",
    }, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Проверка ARIMA\n\nПять моделей ARIMA(1,1,0), по одной на товарную группу. "
        "Ряд — месячный нетто-оборот на давно работающую точку, приведённый к 30 дням; "
        "ноябрь учтён только до 29-го. Прогноз — декабрь, январь, февраль. "
        "Формула: Δz_t = c + φΔz_(t−1) + ε_t, где z = log(1 + оборот).\n\n"
        "Для проверки прогноз CatBoost умножен на сглаженную групповую поправку: "
        "1 + 0,5 × (прогноз января–февраля / среднее последних трёх месяцев − 1), "
        "с границами 0,75–1,25. Ответы val при обучении ARIMA не использовались.\n\n"
        "Это эксперимент с переносом временной динамики группы на новые постановки. "
        "У новых пар собственного ряда нет. По 12 месяцам не подбиралась годовая сезонность. "
        "Если оптимизатор не сошёлся, поправка группы равна 1; график повторяет последний наблюдаемый уровень вместо ненадёжного ARIMA-прогноза. "
        "Основная сдача не изменена; сравнение и сходимость моделей сохранены рядом.\n",
        encoding="utf-8")
    print(comparison[["method", "log_mae", "wape"]].to_string(index=False), flush=True)
    return 0
