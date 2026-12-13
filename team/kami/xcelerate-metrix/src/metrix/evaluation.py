"""Метрики стартового ноутбука без округления перед расчётом."""

import numpy as np
import pandas as pd


def regression_metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Нужны непустые одномерные массивы ответов и прогнозов одинаковой длины.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("В ответах и прогнозах не должно быть пропусков или бесконечностей.")
    if (actual < 0).any():
        raise ValueError("Ответы units_per_month не могут быть отрицательными.")
    predicted = np.clip(predicted, 0, None)
    log_mae = float(np.abs(np.log1p(predicted) - np.log1p(actual)).mean())
    positive = actual > 0
    total_actual = float(actual.sum())
    return {
        "n_pairs": int(len(actual)),
        "n_positive_actual": int(positive.sum()),
        "log_mae": log_mae,
        "error_factor": float(np.exp(log_mae)),
        "wape": float(np.abs(predicted - actual).sum() / total_actual) if total_actual else None,
        "within_30pct": float((np.abs(predicted[positive] - actual[positive]) <= .3 * actual[positive]).mean()) if positive.any() else None,
        "prediction_to_actual": float(predicted.sum() / total_actual) if total_actual else None,
        "actual_total": total_actual,
        "predicted_total": float(predicted.sum()),
    }


def metric_breakdowns(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = [{"dimension": "overall", "segment": "all", **regression_metrics(
        predictions["actual"], predictions["prediction"])}]
    for dimension in ["group", "type", "outlet_age_group"]:
        for segment, subset in predictions.groupby(dimension, sort=True):
            rows.append({"dimension": dimension, "segment": segment, **regression_metrics(
                subset["actual"], subset["prediction"])})
    return pd.DataFrame(rows)
