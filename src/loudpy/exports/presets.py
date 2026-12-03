"""
Ready-made exports: ExportSpecs with a name, offered when they apply to the results — nothing more (change any of
their settings as any export's).

    presets(res)                  {name: ExportSpec} of these results
    whole(res, format, fields)    every field at every entry (Results.export(path) by its suffix)

    "Frequency response (FRD)"          the SPL at a point on the axis, f / dB / phase for crossover tools
    "Impedance (ZMA)"                   the electrical impedance, f / |Z| / phase
    "Directivity (angle × frequency)"   the SPL on an arc: a row per frequency, a column per angle
    "Mode table"                        each mode's number, frequency, damping ratio, Q, azimuthal order
    "Every mode shape (ParaView)"       the modes' fields as a series (a step per mode)
    "Whole result (HDF5)"               every field at every entry, on its meshes
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from loudpy.exports.spec import ExportSpec

if TYPE_CHECKING:
    from loudpy.results.results import Results
    from loudpy.results.sweep import SweepResults


def _run(res):
    return res.results[0] if getattr(res, "is_sweep", False) and len(res) else res


def whole(res: Results | SweepResults, format: str = "HDF5", fields: Sequence[str] | None = None,
          name: str = "result") -> ExportSpec:
    """Every field of results (or those named) at every entry, in a format of loudpy.results.formats (several meshes:
    a place each — VTKHDF a file each)."""
    from loudpy.plot.catalog import COUPLED
    from loudpy.plot.catalog import fields as fields_of
    from loudpy.results.formats import FORMATS
    names = [f for f in fields_of(_run(res)) if f != COUPLED and (fields is None or f in fields)]   # (p and u apart)
    fmt = FORMATS[format]
    return ExportSpec(name=name, items=[{"quantity": "field", "field": f} for f in names], format=format,
                      values="complex" if fmt.complex else "re/im", split=["place"] if not fmt.sheets else [])


def write_whole(res, path, fields=None):
    """Every field (or those named) at every entry to `path`, its format by the suffix (Results.export). The path
    (several files: their list)."""
    from pathlib import Path

    from loudpy.results.formats import by_suffix
    path = Path(path)
    spec = whole(res, by_suffix(path).name, fields, name=path.stem)
    spec.file = path.stem
    out = spec.write(res, path.parent)
    return out[0] if len(out) == 1 else out


def presets(res: Results | SweepResults) -> dict:
    """The ready-made exports that apply to these results (module docstring): {name: ExportSpec}."""
    from loudpy.plot.catalog import fields, quantities
    from loudpy.plot.where import default as default_where
    from loudpy.plot.where import kinds, places
    run = _run(res)
    names = quantities(run)
    kind = getattr(run, "kind", "")
    out: dict = {}
    if kind == "frequency" and "spl" in names:
        where = kinds(run, "p")
        if "point" in where:
            out["Frequency response (FRD)"] = ExportSpec(
                name="frequency_response", items=[{"quantity": "spl"}], places=[default_where(run, "point", "p")],
                values="db/phase", layout="by entry", format="FRD")
        if "arc" in where:
            out["Directivity (angle × frequency)"] = ExportSpec(
                name="directivity", items=[{"quantity": "spl"}], places=[default_where(run, "arc", "p")],
                values="as shown", layout="by entry", format="CSV")
    if "impedance" in names:
        drivers = places(run, "driver")
        out["Impedance (ZMA)"] = ExportSpec(
            name="impedance", items=[{"quantity": "impedance"}],
            places=[{"kind": "on", "name": drivers[0]}] if drivers else [], values="abs/phase", layout="by entry",
            format="ZMA")
    if kind == "modes":
        out["Mode table"] = ExportSpec(name="mode_table", items=[{"quantity": "entries"}], layout="by entry",
                                       format="CSV")
        if fields(run):
            out["Every mode shape (ParaView)"] = whole(res, "PVD", name="mode_shapes")
    if fields(run):
        out["Whole result (HDF5)"] = whole(res, "HDF5")
    return out


__all__ = ["presets", "whole", "write_whole"]
