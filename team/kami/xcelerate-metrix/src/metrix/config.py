"""Настройки проекта: все пути отсчитываются от папки конфигурации."""

import json
from pathlib import Path


def load_config(config_path: Path) -> dict:
    config_path = config_path.resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    config["paths"] = {
        name: (config_path.parent / value).resolve()
        for name, value in config["paths"].items()
    }
    return config
