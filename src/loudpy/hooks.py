"""
Code a lower layer calls by name, registered by the layer above it — so dependencies point down (tests/test_layers):
loudpy.exports registers how results and kept plots are written (Results.export, lp.plot.export_spec), loudpy.plot
what results draw (res.plot(), field.view() …), loudpy.results how a result file is read (lp.Driver.from_modes) and
lp.Data (a circuit's response), loudpy.scene the 3D model (lp.Model(…, dim=3)), loudpy.scripts a model or a
scene written as code (to_script), loudpy.physics.parts a model's physics parts (Model.mesh).

    register("whole_export", fn)      the layer above: what to call
    call("whole_export", *args)       the layer below: calls it (the layer above imported on first use)
"""
from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

_HOOKS: dict[str, Callable] = {}
_PROVIDERS = {"whole_export": "loudpy.exports", "export_spec": "loudpy.exports",   # where each one is registered
              "load_results": "loudpy.results", "result_file": "loudpy.results", "parts_nodes": "loudpy.results",
              "data": "loudpy.results", "scene": "loudpy.scene", "model_script": "loudpy.scripts",
              "scene_script": "loudpy.scripts", "region_part": "loudpy.physics.parts",
              "boundary_part": "loudpy.physics.parts", "orient_couplings": "loudpy.physics.parts",
              "folder_document": "loudpy.document"}
_PREFIXES = {"plot.": "loudpy.plot"}                                  # (lp.plot's drawing: plot.data, plot.field …)


def register(name: str, fn: Callable) -> Callable:
    """Register what `name` calls (the layer above). Returns fn."""
    _HOOKS[name] = fn
    return fn


def call(name: str, *args, **kwargs) -> Any:
    """Call what is registered as `name` (its providing module imported first when it was not yet)."""
    if name not in _HOOKS:
        provider = _PROVIDERS.get(name) or next((m for p, m in _PREFIXES.items() if name.startswith(p)), None)
        if provider is not None:
            importlib.import_module(provider)
    if name not in _HOOKS:
        raise LookupError(f"nothing registered as {name!r}")
    return _HOOKS[name](*args, **kwargs)


__all__ = ["register", "call"]
