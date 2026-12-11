"""Optional C++17 kernels for the subsea inspection SITL."""

from importlib import import_module


try:
    native = import_module(f'{__name__}._native')
except ModuleNotFoundError as exc:
    if exc.name != f'{__name__}._native':
        raise
    native = None
