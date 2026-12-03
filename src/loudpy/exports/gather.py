"""
What an export holds: each item on each place, evaluated by the plot pipeline (loudpy.plot.spec.whole: the same
values a plot shows), a field at every entry on its mesh (loudpy.results.table.field_series), a sweep's runs one
after the other (each run's parameters with its entries), the entries chosen, the items over the same entries in
one table (a sheet per place and point set).
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from loudpy.errors import ResultsError
from loudpy.results.sweep import SweepResults
from loudpy.results.table import Column, Entries, Sheet, Table, entries_of, field_series

if TYPE_CHECKING:
    from loudpy.exports.spec import ExportSpec
    from loudpy.results.results import Results

ENTRY_SELECTORS = ("index", "every", "order")


def item_label(item: dict) -> str:
    """An item as said: "displacement z", "field u", "spl"."""
    q = item.get("quantity", "")
    what = f"field {item.get('field') or ''}".strip() if q == "field" else q
    return " ".join(x for x in (what, item.get("component", ""), item.get("transform", "")) if x)


def place_label(place: Mapping[str, Any] | None) -> str:
    """A place as said: "cone + dustcap (mean)", "point (0, 0.5)", "arc r=1" — "" for an item's own."""
    w = dict(place or {})
    kind = w.get("kind")
    if not kind:
        return ""
    if kind == "on":
        n = w.get("name")
        name = " + ".join(map(str, n)) if isinstance(n, (list, tuple)) else str(n)
        return name + (f" ({w['reduce']})" if w.get("reduce") else "")
    if kind == "point":
        return "point (" + ", ".join(f"{float(x):g}" for x in w.get("point", ())) + ")"
    if kind == "arc":
        return f"arc r={float(w.get('radius', 0)):g}"
    if kind == "line":
        return "line (" + ", ".join(f"{float(x):g}" for x in w.get("start", ())) + ") → (" + \
            ", ".join(f"{float(x):g}" for x in w.get("end", ())) + ")"
    return str(kind)


def _one(run, item: dict, place, values: str) -> Table:
    """One item on one place of one result, as a Table."""
    from loudpy.plot.catalog import field_at, fields
    from loudpy.plot.spec import whole
    if item.get("quantity") == "entries":                             # (each entry's keys alone: a mode table …)
        if place:
            raise ResultsError("the entries (a mode table, the frequencies) have no place")
        return Table(entries_of(run), [], {"quantity": "entries"})
    if item.get("quantity") == "field":
        if place:
            raise ResultsError("a field is written on its whole mesh; on a part, write its quantity "
                               "(displacement, velocity, pressure …) there")
        names = fields(run)
        name = item.get("field") or (names[0] if names else "")
        if name not in names:
            raise ResultsError(f"no field {name!r} (fields: {names})")
        t = field_series(run, name, lambda k: field_at(run, name, k))
        c = item.get("component")
        if c and c not in ("vector", "magnitude"):
            t = t.select(columns=[x for x in t.columns if x.split(" [")[0].endswith(f"_{c}")])
            if not t.sheets:
                raise ResultsError(f"field {name!r} has no component {c!r}")
        return t
    quantity = item.get("quantity", "")
    if quantity == "spl" and values != "as shown":                    # (an SPL's complex values: its pressure,
        quantity = "pressure"                                         #  written as SPL and phase, re/im …)
    plot = {"quantity": quantity, "where": dict(place or {})}
    for k in ("component", "transform"):
        if item.get(k):
            plot[k] = item[k]
    if values == "as shown" and item.get("show"):
        plot["style"] = {"show": item["show"]}
    d = whole(run, plot)
    t = Table.of(d)
    label = place_label(place)
    if label:
        for s in t.sheets:
            s.name = label
    return t


def _same_points(a, b) -> bool:
    if len(a) != len(b) or list(a.ids) != list(b.ids):
        return False
    if any(not np.array_equal(np.asarray(a.ids[k]), np.asarray(b.ids[k])) for k in a.ids):
        return False
    if (a.positions is None) != (b.positions is None):
        return False
    return a.positions is None or bool(np.allclose(a.positions, b.positions, rtol=0, atol=1e-12))


def _same_entries(a: Entries, b: Entries) -> bool:
    if list(a.keys) != list(b.keys) or len(a) != len(b):
        return False
    for k in a.keys:
        x, y = np.asarray(a.keys[k]), np.asarray(b.keys[k])
        if x.dtype.kind in "fiu" and y.dtype.kind in "fiu":
            if not np.allclose(x, y, rtol=1e-12, atol=0, equal_nan=True):
                return False
        elif [str(v) for v in x] != [str(v) for v in y]:
            return False
    return True


def merge(tables: list) -> list:
    """Tables over the same entries made one: a sheet per place and point set, the columns of each item there
    (a column already there kept once)."""
    out: list = []
    for t in tables:
        home = next((o for o in out if _same_entries(o.entries, t.entries)), None)
        if home is None:
            out.append(Table(t.entries, [Sheet(s.name, s.points, list(s.columns), s.only) for s in t.sheets],
                             dict(t.meta), list(t.skipped)))
            continue
        for s in t.sheets:
            same = next((h for h in home.sheets if h.name == s.name and _same_points(h.points, s.points)
                         and (h.only is None) == (s.only is None)
                         and (h.only is None or np.array_equal(h.only, s.only))), None)
            if same is None:
                home.sheets.append(Sheet(s.name, s.points, list(s.columns), s.only))
            else:
                same.columns += [c for c in s.columns if c.name not in [x.name for x in same.columns]]
        if t.meta.get("quantity") and t.meta.get("quantity") != home.meta.get("quantity"):
            home.meta["quantity"] = f"{home.meta.get('quantity')}, {t.meta['quantity']}"
            home.meta.pop("label", None)
            home.meta.pop("unit", None)
    return out


def runs(tables: list, params: list) -> Table:
    """The tables of a sweep's runs as one: entries run, its parameters, then each run's own; a sheet per place and
    point set (a run whose mesh differs: a sheet of its own, holding its entries)."""
    keys0 = list(tables[0].entries.keys)
    names = list(dict.fromkeys(k for p in params for k in p))
    keys: dict = {"run": [], **{k: [] for k in names}, **{k: [] for k in keys0}}
    homes: list = []                                                  # [{name, points, entries, columns}]
    k0 = 0
    for i, (t, p) in enumerate(zip(tables, params)):
        n = len(t)
        keys["run"] += [i] * n
        for k in names:
            keys[k] += [p.get(k, np.nan)] * n
        for k in keys0:
            keys[k] += list(t.entries.keys.get(k, np.full(n, np.nan)))
        for s in t.sheets:
            here = [k for k in range(n) if s.has(k)]
            home = next((h for h in homes if h["name"] == s.name and _same_points(h["points"], s.points)), None)
            if home is None:
                home = {"name": s.name, "points": s.points, "entries": [], "columns": {}}
                homes.append(home)
            for c in s.columns:
                home["columns"].setdefault(c.name, (c, {}))[1].update({k0 + k: (s, c, k) for k in here})
            home["entries"] += [k0 + k for k in here]
        k0 += n
    total = k0
    sheets = []
    for h in homes:
        only = sorted(set(h["entries"]))
        cols = []
        for (c, where) in h["columns"].values():
            m = len(h["points"])

            def src(k, where=where, m=m, cx=c.complex):                # (k: the entry itself — Sheet.at)
                if k not in where:
                    return np.full(m, np.nan, complex if cx else float)
                s, col, local = where[k]
                return s.at(col, local)
            cols.append(Column(c.quantity, source=src, complex=c.complex))
        sheets.append(Sheet(h["name"], h["points"], cols, None if len(only) == total else only))
    dims = ("run",) + tuple(tables[0].entries.dims)
    entries = Entries({k: np.asarray(v) for k, v in keys.items()}, dims)
    return Table(entries, sheets, dict(tables[0].meta), [x for t in tables for x in t.skipped])


def choose(table: Table, entries: dict) -> Table:
    """The entries an export asks for (ExportSpec.entries): values of a key (computed ones only — never
    interpolated), a range of them, indices, every n-th, the modes of one azimuthal order."""
    if not entries:
        return table
    e = table.entries
    idx = np.arange(len(table))
    for key, sel in entries.items():
        if key == "index":
            want = [int(i) for i in np.atleast_1d(sel)]
            bad = [i for i in want if not 0 <= i < len(table)]
            if bad:
                raise ResultsError(f"entries index {bad}: there are {len(table)} entries")
            idx = np.array([i for i in want if i in set(idx.tolist())], np.int64)
        elif key == "every":
            idx = idx[::max(1, int(sel))]
        elif key == "order":
            if "m" not in e.keys:
                raise ResultsError("entries order: these results hold no modes of azimuthal orders")
            idx = idx[np.isclose(np.asarray(e.keys["m"], float)[idx], float(sel))]
        elif key in e.keys:
            v = np.asarray(e.keys[key])
            if isinstance(sel, dict):
                lo, hi = float(sel.get("from", -np.inf)), float(sel.get("to", np.inf))
                idx = idx[(v[idx] >= lo - 1e-9 * abs(lo)) & (v[idx] <= hi + 1e-9 * abs(hi))]
            elif isinstance(sel, str) and sel == "all":
                continue
            else:
                keep = []
                for x in np.atleast_1d(sel):
                    hit = np.flatnonzero(np.isclose(v.astype(float), float(x), rtol=1e-9, atol=1e-12))
                    if not len(hit):
                        raise ResultsError(f"entries {key}={float(x):g}: not a computed entry (no interpolation; "
                                           f"computed: {', '.join(f'{y:g}' for y in v.astype(float)[:12])}"
                                           f"{' …' if len(v) > 12 else ''})")
                    keep += [h for h in hit if h in set(idx.tolist())]
                idx = np.array(sorted(set(keep)), np.int64)
        else:
            raise ResultsError(f"entries: {key!r} is not a key of these entries ({list(e.keys)}) nor one of "
                               f"{list(ENTRY_SELECTORS)}")
    if not len(idx):
        raise ResultsError(f"entries {entries}: none of these results' entries")
    return table.take(idx)


PARTNERS = ("every eigenpair of the band (half +1 a mode, -1 its partner, 0 a real s): u(jw) = sum over every row of "
            "phi_k a_k / (jw - s_k), a_k = phi_k^T F (coil force: F = 1 N on the coil)")


def _modes_about(run) -> dict:
    """What a reader of exported modes needs in the header: the normalisation of their shapes (each set's, when the
    sets differ; none said when no set keeps it) and, with the partners, how every row enters the modal sum."""
    said = {b.label: b.meta["normalisation"] for b in run.blocks if "normalisation" in b.meta}
    out = {}
    if len(set(said.values())) == 1:
        out["normalisation"] = next(iter(said.values()))
    elif said:
        out["normalisation"] = "; ".join(f"{label}: {norm}" for label, norm in said.items())
    if any(b.meta.get("partners") for b in run.blocks):
        out["partners"] = PARTNERS
    return out


def gather(res: Results | SweepResults, spec: ExportSpec) -> list[Table]:
    """[Table] of an ExportSpec on results (loudpy.exports.spec)."""
    if not spec.items:
        raise ResultsError("an export of nothing: give it items (a quantity, a field)")
    results = list(res.results) if isinstance(res, SweepResults) else [res]
    places = spec.places or [None]
    tables, skipped = [], []
    for item in spec.items:
        for place in places:
            try:
                per_run = [_one(r, item, place, spec.values) for r in results]
            except (ResultsError, ValueError, KeyError, IndexError) as e:
                where = place_label(place) or "its own place"
                skipped.append(f"{item_label(item)} on {where}: {e}")
                continue
            tables.append(runs(per_run, list(res.runs)) if isinstance(res, SweepResults) else per_run[0])
    if not tables:
        raise ResultsError("nothing to export: " + "; ".join(skipped))
    about = {"result": Path(str(getattr(res, "source", "") or "")).name, "kind": getattr(results[0], "kind", ""),
             "study": str((getattr(results[0], "meta", None) or {}).get("study", ""))}
    if about["kind"] == "modes":
        about.update(_modes_about(results[0]))
    out = []
    for t in merge(tables):
        t = choose(t, spec.entries)
        t.meta = {**{k: v for k, v in about.items() if v}, **t.meta}  # (what the file comes from, in its header)
        t.skipped += skipped
        out.append(t)
    return out
