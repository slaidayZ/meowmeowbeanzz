"""Решение metrix одной командой: прогноз = смесь моделей А и В (45/55 в ln(1+y)); категории и план — модель В.

Запуск из корня репозитория:
    python run.py --data data --out submission
Шаги: 1) модель А (src/model_a/solution.py, ~5,5 мин); 2) модель В (src/model_v/run_c.py, ~40 с);
3) смесь прогнозов для 4 000 test-пар; категории, план и сводка — из В. Seed фиксирован в обеих моделях.
"""
import argparse, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE
W_A = 0.45  # вес А, выбран на разработке и проверен на 5 разбиениях × 5 частей (docs/REPORT.md)
KEY = ["outlet_id", "sku_id"]


def run(cmd):
    t = time.time()
    print(">", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    return round(time.time() - t, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="папка с CSV кейса (единственное место, где задаются данные)")
    ap.add_argument("--out", type=Path, default=ROOT / "submission")
    a = ap.parse_args()
    data = a.data.resolve()
    need = ["outlets.csv", "skus.csv", "reps.csv", "shipments.csv", "val_pairs.csv", "test_pairs.csv"]
    miss = [f for f in need if not (data / f).exists()]
    if miss:
        sys.exit("ОШИБКА ВХОДНЫХ ДАННЫХ: нет файлов " + ", ".join(miss))
    t = {}
    t["А"] = run([sys.executable, "src/model_a/solution.py", "--data", str(data)])
    t["В"] = run([sys.executable, "src/model_v/run_c.py", "--data", str(data)])
    keys = pd.read_csv(data / "test_pairs.csv", usecols=KEY, encoding="utf-8-sig")
    fa = pd.read_csv(ROOT / "src/model_a/submission/forecast.csv")
    fv = pd.read_csv(ROOT / "src/model_v/submission/forecast.csv")
    m = keys.merge(fa.rename(columns={"units_per_month": "a"}), on=KEY, how="left", validate="1:1") \
            .merge(fv.rename(columns={"units_per_month": "v"}), on=KEY, how="left", validate="1:1")
    if m[["a", "v"]].isna().any().any() or (m[["a", "v"]] < 0).any().any():
        sys.exit("ОШИБКА: прогнозы А или В покрывают не все 4 000 test-пар")
    m["units_per_month"] = np.expm1(W_A * np.log1p(m.a) + (1 - W_A) * np.log1p(m.v))
    out = a.out; out.mkdir(parents=True, exist_ok=True)
    m[KEY + ["units_per_month"]].to_csv(out / "forecast.csv", index=False)
    for f in ["categories.csv", "categories_desc.csv", "plan.csv", "supervisor_summary.csv"]:
        shutil.copy(ROOT / "src/model_v/submission" / f, out / f)
    shutil.copy(ROOT / "docs/method.md", out / "method.md")
    print(f"готово: {out} · время {t} · прогноз: А {W_A:.0%} + В {1 - W_A:.0%}")


if __name__ == "__main__":
    main()
