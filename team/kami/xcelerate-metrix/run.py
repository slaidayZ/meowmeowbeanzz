"""Единая точка входа для проекта metrix."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from metrix.native_runtime import ensure_native_runtime
ensure_native_runtime()

from metrix.pipeline import main


if __name__ == "__main__":
    raise SystemExit(main(PROJECT_ROOT))
