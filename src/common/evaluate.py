"""Общая оценка прогноза на 2 000 val-пар. Одинаковая у всех.

Вход: CSV с колонками outlet_id, sku_id, pred — прогноз штук в месяц для всех пар
из val_pairs.csv. Прогноз для части k должен быть получен моделью, которая не видела
ответов val этой части (ответы других частей использовать можно).

Метрики те же, что в starter.ipynb и в оценке кейса:
  ошибка× = exp(mean |ln(1+pred) - ln(1+y)|)  — главная, по ней 20% баллов
  WAPE, доля пар в ±30%, прогноз/факт (сумма), риск партии.

Запуск:
  python team/common/evaluate.py --data data --pred team/a/review/oof.csv
  python team/common/evaluate.py --data data --pred a.csv b.csv c.csv   # сравнение
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from folds import add_folds  # noqa: E402

KEY = ["outlet_id", "sku_id"]


def metrics(pred, y) -> dict:
    y = np.asarray(y, float)
    pred = np.clip(np.asarray(pred, float), 0, None)
    m = y > 0
    return {
        "n": len(y),
        "ошибка×": float(np.exp(np.mean(np.abs(np.log1p(pred) - np.log1p(y))))),
        "WAPE,%": float(100 * np.abs(pred - y).sum() / y.sum()),
        "в±30%,%": float(100 * (np.abs(pred[m] - y[m]) <= 0.3 * y[m]).mean()),
        "прогноз/факт": float(pred.sum() / y.sum()),
    }


def load(data: Path, pred_path: Path) -> pd.DataFrame:
    val = add_folds(pd.read_csv(data / "val_pairs.csv", encoding="utf-8-sig"))
    p = pd.read_csv(pred_path, encoding="utf-8-sig")
    miss = {"outlet_id", "sku_id", "pred"} - set(p.columns)
    if miss:
        raise SystemExit(f"{pred_path}: нет колонок {sorted(miss)}")
    if p.duplicated(KEY).any():
        raise SystemExit(f"{pred_path}: дубли пар ({int(p.duplicated(KEY).sum())})")
    if not np.isfinite(p["pred"]).all() or (p["pred"] < 0).any():
        raise SystemExit(f"{pred_path}: есть пустые, бесконечные или отрицательные прогнозы")
    df = val.merge(p[KEY + ["pred"]], on=KEY, how="left")
    if df["pred"].isna().any():
        raise SystemExit(f"{pred_path}: нет прогноза для {int(df['pred'].isna().sum())} из {len(df)} val-пар")
    outlets = pd.read_csv(data / "outlets.csv", encoding="utf-8-sig")
    skus = pd.read_csv(data / "skus.csv", encoding="utf-8-sig")
    df = df.merge(outlets[["outlet_id", "type", "is_key_account"]], on="outlet_id").merge(
        skus[["sku_id", "group", "min_pack"]], on="sku_id")
    df["сегмент_KA"] = np.where(df["is_key_account"] == 1, "сеть (KA)", "не сеть")
    return df


def batch_risk(df: pd.DataFrame) -> dict:
    # Пара «прошла бы» в план, если за 2 месяца прогноз >= минимальной партии.
    picked = 2 * df["pred"] >= df["min_pack"]
    fail = picked & (2 * df["units_per_month"] < df["min_pack"])
    return {"прошли бы в план": int(picked.sum()), "из них провал партии": int(fail.sum()),
            "доля провалов,%": float(100 * fail.sum() / max(picked.sum(), 1))}


def report(name: str, df: pd.DataFrame) -> pd.Series:
    print(f"\n=== {name} ===")
    total = metrics(df["pred"], df["units_per_month"])
    print(pd.DataFrame([total], index=["всего"]).round(3).to_string())
    for col, title in [("fold", "по частям"), ("type", "по типу точки"),
                       ("сегмент_KA", "сети / не сети"), ("group", "по группе товаров")]:
        t = pd.DataFrame({k: metrics(d["pred"], d["units_per_month"]) for k, d in df.groupby(col)}).T
        print(f"\n-- {title}\n" + t.round(3).to_string())
    print("\n-- риск минимальной партии (на val)")
    print(pd.Series(batch_risk(df)).round(1).to_string())
    return pd.Series({**total, **batch_risk(df)}, name=name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="папка с CSV кейса")
    p.add_argument("--pred", type=Path, nargs="+", required=True, help="один или несколько oof.csv")
    a = p.parse_args()
    rows = [report(str(path), load(a.data, path)) for path in a.pred]
    if len(rows) > 1:
        print("\n=== сравнение ===")
        print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
