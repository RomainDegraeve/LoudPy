"""
Code a lower layer calls by name, registered by the layer above it — so dependencies point down (tests/test_layers):
loudpy.exports registers how results and kept plots are written, and Results.export, lp.plot.export_spec and
lp.plot.save_plots find it here.

    register("whole_export", fn)      the layer above: what to call
    call("whole_export", *args)       the layer below: calls it (the layer above imported on first use)
"""
from __future__ import annotations

import importlib
from typing import Any, Callable

_HOOKS: dict[str, Callable] = {}
_PROVIDERS = {"whole_export": "loudpy.exports", "export_spec": "loudpy.exports"}   # where each one is registered


def register(name: str, fn: Callable) -> Callable:
    """Register what `name` calls (the layer above). Returns fn."""
    _HOOKS[name] = fn
    return fn


def call(name: str, *args, **kwargs) -> Any:
    """Call what is registered as `name` (its providing module imported first when it was not yet)."""
    if name not in _HOOKS and name in _PROVIDERS:
        importlib.import_module(_PROVIDERS[name])
    if name not in _HOOKS:
        raise LookupError(f"nothing registered as {name!r}")
    return _HOOKS[name](*args, **kwargs)


__all__ = ["register", "call"]
