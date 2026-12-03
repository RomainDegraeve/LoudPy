"""
The choices an export offers on results, read from them and from the formats (never a fixed list), and every
export they offer (what the tests write and read back).

    options(res, spec)    {setting: its choices that work with the others}, why the others do not, the size,
                          what is left out — what a form shows
    preview(res, spec)    (column names, the first rows) as written
    every_export(res)     an ExportSpec of each kind these results offer
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from loudpy.errors import ResultsError
from loudpy.exports.gather import gather, item_label
from loudpy.exports.spec import EXPORT_VALUES, SPLITS, ExportSpec
from loudpy.results.formats import FORMATS
from loudpy.results.sweep import SweepResults
from loudpy.results.table import INCLUDE, LAYOUTS, VALUES, Shape, entries_of

if TYPE_CHECKING:
    from loudpy.results.results import Results


def _spec(spec) -> ExportSpec:
    return spec if isinstance(spec, ExportSpec) else ExportSpec.from_dict(spec)


def options(res: Results | SweepResults, spec: ExportSpec | dict) -> dict:
    """
    For every setting of an export, the choices that work with the others on these results:
        quantity      what an item can be (the plots' quantities, and "field")
        items         per item, its own choices (field, component, transform, show: loudpy.plot.spec.options)
        where         the kinds of place of the first item; places: the named parts there (lp.On)
        entries       the entry keys and their values; orders (modes of several azimuthal orders)
        values, layout, include, split      the ways of writing it (layouts: those the format writes)
        format        {format: None, or why it cannot write this export this way}
        size          the number of values written; skipped: what is left out and why; problem: why nothing
    """
    from loudpy.plot.catalog import QUANTITIES, quantities
    from loudpy.plot.spec import options as plot_options
    from loudpy.plot.spec import orders_of
    from loudpy.plot.where import kinds, places
    s = _spec(spec)
    run = res.results[0] if isinstance(res, SweepResults) and len(res) else res
    out: dict = {"quantity": quantities(run) + ["entries"], "values": list(EXPORT_VALUES), "include": list(INCLUDE),
                 "split": list(SPLITS)}
    out["items"] = []
    for item in s.items:
        what = {k: v for k, v in item.items() if k in ("quantity", "field", "component", "transform")}
        # its choices where it is evaluated: the export's first place that holds it (without a place a displacement
        # has no values, so no components were offered); plot options set "show" once the item was evaluated
        wheres = [{}] if item.get("quantity") in ("field", "entries") else [*s.places, {}]
        for where in wheres:
            o = plot_options(run, {**what, "where": where})
            if "show" in o:
                break
        if item.get("quantity") == "field" and o.get("component"):   # (a field is written by component: gather
            o["component"] = [c for c in o["component"] if c != "magnitude"]   # writes no magnitude of it)
        out["items"].append({k: o[k] for k in ("field", "component", "transform", "show") if k in o})
    first = s.items[0] if s.items else {}
    q = QUANTITIES.get(first.get("quantity", ""))
    if q is not None and first.get("quantity") != "field" and q.where:
        out["where"] = kinds(run, q.reads)
        if "on" in out["where"]:
            out["places"] = places(run, q.reads)
    e = entries_of(run)
    out["entries"] = {k: np.asarray(v).tolist() for k, v in e.keys.items()}
    if isinstance(res, SweepResults):
        out["entries"]["run"] = list(range(len(res)))
    if len(orders_of(run)) > 1:
        out["orders"] = orders_of(run)
    try:
        tables = gather(res, s)
    except (ResultsError, ValueError, KeyError) as err:
        out["problem"] = str(err)
        out["format"] = dict.fromkeys(FORMATS)
        out["layout"] = list(LAYOUTS)
        return out
    shape = s.shape()
    asked = Shape("re/im" if s.values == "as shown" else s.values, s.layout, tuple(s.include))
    out["format"] = {name: _why(f, tables, f.fit(asked)) for name, f in FORMATS.items()}
    fmt = FORMATS.get(s.format)
    out["layout"] = [x for x in LAYOUTS if fmt is None or fmt.family != "table" or
                     not any(fmt.why_not(t, fmt.fit(Shape(shape.values if shape.values != "complex" else "re/im", x,
                                                          shape.include))) for t in tables)]
    if fmt is not None and fmt.family == "table" and len(fmt.layouts) == 1:
        out["layout"] = list(fmt.layouts)                             # (FRD, ZMA: theirs)
    complex_ = any(c.complex for t in tables for sh in t.sheets for c in sh.columns)
    if not complex_:
        out["values"] = ["as shown", "re/im"]                         # (real values: written as they are)
    elif fmt is not None and fmt.values:
        out["values"] = list(fmt.values)                              # (FRD: dB and phase, ZMA: |Z| and phase)
    elif fmt is not None and not fmt.complex:
        out["values"] = [v for v in out["values"] if v != "complex"]
    out["size"] = sum(t.size(shape) for t in tables)
    out["skipped"] = sorted({x for t in tables for x in t.skipped})
    out["tables"] = len(tables)
    return out


def _why(fmt, tables, shape):
    for t in tables:
        why = fmt.why_not(t, shape)
        if why:
            return why
    return None


def preview(res: Results | SweepResults, spec: ExportSpec | dict, rows: int = 20) -> tuple:
    """(column names, the first rows as text) of an export as a table format writes it (its first table)."""
    from loudpy.results.formats.text import layout, number_text
    s = _spec(spec)
    t = gather(res, s)[0]
    shape = s.shape()
    if shape.values == "complex" or (shape.layout == "by point" and (len(t.sheets) > 1 or
                                                                     any(x.only is not None for x in t.sheets))):
        shape = Shape("re/im" if shape.values == "complex" else shape.values, "long", shape.include)
    if shape.layout == "long" and len(t) > rows:
        t = t.take(range(rows))
    _, names, blocks = layout(t, shape)
    out: list = []
    for b in blocks:
        cols = [np.asarray(c) for c in b]
        for i in range(len(cols[0]) if cols else 0):
            out.append([number_text(c[i]) for c in cols])
            if len(out) >= rows:
                return names, out
    return names, out


def every_export(res: Results | SweepResults, places_per_kind: int = 1) -> list:
    """An ExportSpec of each kind these results offer: each quantity at each kind of place (the plots' own:
    loudpy.plot.spec.every_spec) written in turn in each format, layout and way of writing complex values; every
    field at every entry; two items on two places; a split export."""
    from loudpy.plot.spec import every_spec
    seen: set = set()
    specs: list[dict] = []
    for p in every_spec(res, places_per_kind):
        if p.get("quantity") in (None, "field") or p.get("transform"):
            continue
        key = (p["quantity"], p.get("component", ""), (p.get("where") or {}).get("kind"))
        if key in seen:
            continue
        seen.add(key)
        item = {k: p[k] for k in ("quantity", "component") if p.get(k)}
        specs.append({"items": [item], "places": [p["where"]] if p.get("where") else []})
    from loudpy.plot.catalog import fields
    run = res.results[0] if isinstance(res, SweepResults) and len(res) else res
    for f in fields(run):
        specs.append({"items": [{"quantity": "field", "field": f}]})
    specs.append({"items": [{"quantity": "entries"}]})                 # (a mode table, the frequencies, the runs)
    on = [s for s in specs if s.get("places") and s["places"][0].get("kind") == "on"]
    if len(specs) >= 2:
        two: dict = {"items": specs[0]["items"] + specs[1]["items"], "places": specs[0].get("places", []) +
               specs[1].get("places", [])}
        specs.append(two)
    if on:
        specs.append({**on[0], "split": ["entry"], "entries": {"index": [0, len(res) - 1] if len(res) > 1 else [0]}})
    formats = list(FORMATS)
    values = [*VALUES, "as shown"]
    out: list = []
    gathered: list = []
    for i, s in enumerate(specs):
        try:
            tables = gather(res, ExportSpec(**s))
        except (ResultsError, ValueError, KeyError):                   # (offered, not exported: the test says why)
            out.append(ExportSpec(name=f"export {i}", **s))
            continue
        gathered.append((s, tables))
        out.append(_fitting(i, s, tables, formats, values))
    for name in ("FRD", "ZMA"):                                       # (crossover tools' curves, when one fits)
        if name in FORMATS and not any(e.format == name for e in out):
            fit = next((s for s, tables in gathered
                        if all(FORMATS[name].why_not(t, ExportSpec(format=name, **s).shape()) is None
                               for t in tables)), None)
            if fit is not None:
                out.append(ExportSpec(name=f"export {name}", format=name, **fit))
    return out


def _fitting(i: int, s: dict, tables: list, formats: list, values: list) -> ExportSpec:
    """Export i of every_export: the format, layout and values its turn gives (each in rotation), or the next ones
    that can write its tables (a field on several band meshes: no row per point, no netCDF)."""
    first = None
    for j in range(len(formats)):
        fmt = FORMATS[formats[(i + j) % len(formats)]]
        layouts = [LAYOUTS[i % len(LAYOUTS)]] + list(LAYOUTS) if fmt.family == "table" else ["long"]
        for lay in layouts:
            for v in (values[i % len(values)], "re/im"):
                e = ExportSpec(name=f"export {i}", values=v, layout=lay, format=fmt.name, **s)
                first = first or e
                if all(fmt.why_not(t, e.shape()) is None for t in tables):
                    return e
    assert first is not None
    return first

__all__ = ["options", "preview", "every_export", "item_label"]
