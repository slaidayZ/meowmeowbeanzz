"""Start a macOS child with the trusted wheel's OpenMP runtime before native imports."""
import importlib.util
import os
from pathlib import Path
import sys


def ensure_native_runtime():
    if sys.platform != 'darwin' or os.environ.get('METRIX_NATIVE_RUNTIME_READY') == '1':
        return
    spec = importlib.util.find_spec('sklearn')
    if spec is None:
        raise RuntimeError('Установите зависимости: python -m pip install -r requirements.txt')
    runtime = Path(spec.origin).parent / '.dylibs'
    if not (runtime / 'libomp.dylib').is_file():
        raise RuntimeError('Не найден OpenMP в wheel scikit-learn; переустановите requirements.txt в Python 3.12.')
    environment = {**os.environ, 'DYLD_LIBRARY_PATH': str(runtime), 'METRIX_NATIVE_RUNTIME_READY': '1',
                   'LOKY_MAX_CPU_COUNT': '4'}
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], environment)
