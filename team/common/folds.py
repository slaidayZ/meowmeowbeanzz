"""Общая разбивка val_pairs на 5 частей по магазинам (одинаковая у всех).

Часть магазина = первые 8 hex-символов sha256(outlet_id) по модулю 5.
На val_pairs.csv это даёт 341, 446, 464, 374, 375 строк в частях 0..4.

Импорт:  from folds import fold_of, add_folds
Запуск:  python team/common/folds.py --data data --out val_folds.csv
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

N_FOLDS = 5
EXPECTED_SIZES = [341, 446, 464, 374, 375]


def fold_of(outlet_id: str) -> int:
    return int(hashlib.sha256(str(outlet_id).encode("utf-8")).hexdigest()[:8], 16) % N_FOLDS


def add_folds(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["fold"] = out["outlet_id"].map(fold_of)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="папка с CSV кейса")
    p.add_argument("--out", type=Path, required=True, help="куда записать val с колонкой fold")
    a = p.parse_args()
    val = add_folds(pd.read_csv(a.data / "val_pairs.csv", encoding="utf-8-sig"))
    sizes = val["fold"].value_counts().sort_index().tolist()
    assert sizes == EXPECTED_SIZES, f"части не совпали: {sizes}"
    val.to_csv(a.out, index=False)
    print("части:", sizes, "->", a.out)


if __name__ == "__main__":
    main()
