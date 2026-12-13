"""Проверка исходников, стартовый прогноз, очистка и признаки."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from metrix.config import load_config

REQUIRED_DATA_FILES = {
    "outlets.csv", "reps.csv", "shipments.csv", "shipments_monthly.csv",
    "skus.csv", "val_pairs.csv", "test_pairs.csv",
}
REQUIRED_REFERENCE_FILES = {"README.md", "case.md", "starter.ipynb"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_sources(config: dict) -> int:
    paths = config["paths"]
    manifest = json.loads(paths["source_manifest"].read_text(encoding="utf-8"))
    expected = {
        ("data_dir", name) for name in REQUIRED_DATA_FILES
    } | {
        ("references_dir", name) for name in REQUIRED_REFERENCE_FILES
    }
    records = manifest["files"]
    actual = {(item["location"], item["name"]) for item in records}
    if actual != expected or len(records) != len(expected):
        raise ValueError("Манифест должен содержать семь CSV и три справочных файла.")
    errors = []
    total_bytes = 0
    for item in records:
        path = paths[item["location"]] / item["name"]
        if not path.is_file():
            errors.append(f"Не найден файл: {path}")
        elif path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            errors.append(f"Файл отличается от исходника: {path}")
        else:
            total_bytes += item["bytes"]
    if errors:
        raise ValueError("\n".join(errors))
    print("Проверка пройдена: 7 исходных CSV и 3 справочных файла без изменений.")
    print(f"Общий размер проверенных файлов: {total_bytes:,} байт.")
    print(f"Исходные данные: {paths['data_dir']}")
    print(f"Конец истории: {config['history_end']}; seed: {config['seed']}.")
    return 0


def main(project_root: Path) -> int:
    parser = argparse.ArgumentParser(description="Проект metrix: проверка, стартовый прогноз, очистка и признаки.")
    parser.add_argument("--config", type=Path, default=project_root / "config.json")
    parser.add_argument("--stage", choices=["check", "baseline", "clean", "features", "train", "arima", "stress", "review", "case", "reports", "all"], default="check")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        check_sources(config)
        if args.stage in {"baseline", "clean", "features", "train", "all"}:
            from metrix.baseline import run_baseline
            run_baseline(config)
        if args.stage in {"clean", "features", "train", "all"}:
            from metrix.cleaning import run_cleaning
            run_cleaning(config)
        if args.stage in {"features", "train", "all"}:
            from metrix.features import run_features
            run_features(config)
        if args.stage in {"train", "all"}:
            from metrix.training import run_training
            run_training(config)
        if args.stage in {"arima", "all"}:
            from metrix.arima_check import run_arima
            run_arima(config)
        if args.stage in {"case", "all"}:
            from metrix.case_validation import run_case_validation
            run_case_validation(config)
        if args.stage == "all":
            from metrix.delivery import run_delivery
            run_delivery(config)
        if args.stage in {"stress", "all"}:
            from metrix.stress_test import run_stress_test
            run_stress_test(config)
        if args.stage in {"review", "all"}:
            from metrix.review_pairs import run_pair_review
            run_pair_review(config)
        if args.stage in {"reports", "all"}:
            from metrix.case_reports import run_case_reports
            return run_case_reports(config)
        return 0
    except ImportError as error:
        print(f"Не хватает библиотеки: {error}. Установите зависимости из requirements.txt.", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Ошибка проверки: {error}", file=sys.stderr)
        return 1
