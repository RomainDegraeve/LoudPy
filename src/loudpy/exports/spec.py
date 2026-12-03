"""
lp.ExportSpec: an export as plain data (JSON) — what (items), where (places), at which entries, written how, to
which file(s). Kept in a document, written in its script, resolved on results by one pipeline:

    spec.gather(res)   [lp.Table]: each item on each place where it is defined (the plot pipeline evaluates it:
                       loudpy.plot.spec.whole), the entries chosen, the items with the same entries together (a
                       sheet per place)
    spec.write(res, folder)        the files written (several: split, or items over different entries)

    lp.ExportSpec(items=[{"quantity": "displacement", "component": "z"}, {"quantity": "velocity", "component": "z"}],
                  places=[{"kind": "on", "name": ["cone", "dustcap"]}, {"kind": "on", "name": "wet front"}],
                  entries={"f": {"from": 100, "to": 2000}}, values="db/phase", layout="long", format="CSV")

    items     [{"quantity", "component", "field", "transform", "show"}]: a PlotSpec's "what" each (quantity
              "field": an FE field on its whole mesh, at every entry; "entries": each entry's keys alone — a mode
              table, the frequencies, a sweep's runs); "show": its display when values is "as shown"
    places    [a PlotSpec's "where"]: a point, points, a line, an arc, a plane, a named part or several
              (lp.On), a clicked curve; [] — each item's own (a field: its mesh)
    entries   {} every entry · {"f": [100, 1000]} those (only computed entries: never interpolated) · {"f":
              {"from": 100, "to": 2000}} a range · {"index": [0, 3]} · {"order": 0} (modes of one azimuthal
              order) · {"every": 5} · {"run": [0, 2]} (a sweep's runs)
    values    "as shown" (each item's display) · "re/im" · "abs/phase" · "db/phase" · "complex" (array formats)
    layout    "long" (a row per entry and point) · "by point" · "by entry" (table formats)
    include   "coordinates", "entry info", "ids", "header"
    format    a name of loudpy.results.formats.FORMATS ("CSV", "TSV", "MAT", "NumPy", "HDF5", "netCDF", "FRD",
              "ZMA": crossover tools' curves, their values fixed: dB / |Z| and phase)
    file      the file's name (no suffix); "{name}", "{result}", and with split "{place}", "{entry}", "{item}"
    split     ["place"] · ["entry"] · ["item"]: a file each (their labels added to the name)
"""
from __future__ import annotations

import copy
import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from loudpy.errors import ResultsError
from loudpy.results.table import INCLUDE, LAYOUTS, VALUES, Entries, Shape, Table

if TYPE_CHECKING:
    from loudpy.results.data import PathLike
    from loudpy.results.results import Results
    from loudpy.results.sweep import SweepResults

EXPORT_VALUES = ("as shown",) + VALUES
SPLITS = ("place", "entry", "item")
ITEM_KEYS = ("quantity", "component", "field", "transform", "show")
OLD_FORMATS = {"text": "CSV", "CSV (one file)": "CSV", "CSV (nodes)": "CSV", "VTU (ParaView)": "PVD",
               "PVD series (ParaView)": "PVD", "HTML viewer": "PVD"}  # (the names of exports saved before ExportSpec)


@dataclass
class ExportSpec:
    """An export (module docstring)."""
    name: str = ""
    items: list = field(default_factory=list)
    places: list = field(default_factory=list)
    entries: dict = field(default_factory=dict)
    values: str = "re/im"
    layout: str = "long"
    include: list = field(default_factory=lambda: list(INCLUDE))
    format: str = "CSV"
    file: str = ""
    split: list = field(default_factory=list)
    version: int = 1

    def __post_init__(self):
        self.items = [dict(i) if isinstance(i, dict) else {"quantity": str(i)} for i in self.items]
        bad = [k for i in self.items for k in i if k not in ITEM_KEYS]
        if bad:
            raise ResultsError(f"ExportSpec items: unknown keys {sorted(set(bad))} (keys: {list(ITEM_KEYS)})")
        if self.values not in EXPORT_VALUES:
            raise ResultsError(f"ExportSpec values: one of {list(EXPORT_VALUES)}, got {self.values!r}")
        if self.layout not in LAYOUTS:
            raise ResultsError(f"ExportSpec layout: one of {list(LAYOUTS)}, got {self.layout!r}")
        if [x for x in self.include if x not in INCLUDE]:
            raise ResultsError(f"ExportSpec include: some of {list(INCLUDE)}, got {self.include}")
        if [x for x in self.split if x not in SPLITS]:
            raise ResultsError(f"ExportSpec split: some of {list(SPLITS)}, got {self.split}")
        self.places = [dict(p) for p in self.places]

    # ── plain data ──────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        """As plain data (JSON): what differs from an empty spec, with its items and version."""
        empty = ExportSpec()
        out: dict = {"items": copy.deepcopy(self.items), "version": self.version}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if f.name not in out and v != getattr(empty, f.name):
                out[f.name] = copy.deepcopy(v)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> ExportSpec:
        """A spec from plain data (unknown keys refused); an export saved before ExportSpec (a PlotSpec with
        "export": {"format", "file", "entries", "layout", "values"}) is read as one."""
        d = copy.deepcopy(dict(d))
        if isinstance(d.get("export"), dict):
            return cls.from_plot(d)
        known = {f.name for f in dataclasses.fields(cls)}
        bad = set(d) - known
        if bad:
            raise ResultsError(f"ExportSpec: unknown keys {sorted(bad)} (keys: {sorted(known)})")
        return cls(**d)

    @classmethod
    def from_plot(cls, plot: dict) -> ExportSpec:
        """The data of a plot (a PlotSpec dict; with "export": a kept export) as an export: its quantity at its
        place over every entry (a field at the entry it shows, or at every entry), as shown."""
        p = dict(plot)
        e = dict(p.get("export") or {})
        item = {k: p[k] for k in ("quantity", "component", "field", "transform") if p.get(k)}
        show = (p.get("style") or {}).get("show")
        if show:
            item["show"] = show
        old = {"as shown": "as shown", "real and imaginary": "re/im", "modulus and phase": "abs/phase",
               "dB and phase": "db/phase"}
        given = str(e.get("values") or "as shown")
        if given not in old and given not in EXPORT_VALUES:
            raise ResultsError(f"export values: one of {list(old)}, got {given!r}")
        values = old.get(given, given)
        entries: dict = {}
        if p.get("quantity") == "field" and e.get("entries") != "every entry":
            at = p.get("at") or {}
            k = next(iter(at.items()), None)
            entries = {"index": [0]} if k is None else ({"index": [int(k[1]["index"])]} if isinstance(k[1], dict)
                                                        else {k[0]: [float(k[1])]})
        field_export = p.get("quantity") == "field"
        layout = "long" if e.get("layout") == "rows" else ("by point" if field_export else "by entry")
        fmt = OLD_FORMATS.get(str(e.get("format") or "CSV"), str(e.get("format") or "CSV"))
        return cls(name=str(p.get("name") or ""), items=[item], places=[p["where"]] if p.get("where") else [],
                   entries=entries, values=values, layout=layout, format=fmt, file=str(e.get("file") or ""))

    # ── resolving ───────────────────────────────────────────────────────────
    def gather(self, res: Results | SweepResults) -> list[Table]:
        """[lp.Table]: the items on the places at the entries chosen (module docstring); an item not defined on a
        place is left out, said in the table (Table.skipped)."""
        from loudpy.exports.gather import gather
        return gather(res, self)

    def write(self, res: Results | SweepResults, folder: PathLike) -> list:
        """Write the export to folder/<file>.<suffix> (split: a file each). The paths."""
        from loudpy.results.formats import format_of
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        fmt = format_of(self.format)
        shape = self.shape()
        out = []
        tables = self.gather(res)
        for ti, table in enumerate(tables):
            pieces = self.pieces(table)
            for labels, piece in pieces:
                if len(pieces) == 1 and len(tables) == 1:
                    labels = {}                                       # (one file: its name as given)
                if len(tables) > 1:
                    labels.setdefault("item", _slug(piece.columns[0] if piece.columns else f"table{ti + 1}"))
                path = folder / (self.file_name(res, labels) + fmt.suffixes[0])
                out.append(piece.write(path, shape, fmt.name))
        return out

    def shape(self) -> Shape:
        """How the tables are written: the values asked ("as shown": the items' displays, complex ones as re/im),
        those a format fixes (FRD: dB and phase) when it fixes them."""
        from loudpy.results.formats import FORMATS
        fmt = FORMATS.get(self.format)
        shape = Shape(values="re/im" if self.values == "as shown" else self.values, layout=self.layout,
                      include=tuple(self.include))
        return fmt.fit(shape) if fmt is not None else shape

    def pieces(self, table: Table) -> list:
        """[(labels, Table)]: the table split as `split` says (a place, an entry, an item each)."""
        out: list = [({}, table)]
        if "place" in self.split:
            out = [({**lab, "place": _slug(s.name)}, t.select(sheets=[i])) for lab, t in out
                   for i, s in enumerate(t.sheets)]
        if "item" in self.split:
            out = [({**lab, "item": _slug(c)}, t.select(columns=[c])) for lab, t in out for c in t.columns]
        if "entry" in self.split:
            out = [({**lab, "entry": _entry_label(t.entries, k)}, t.take([k])) for lab, t in out
                   for k in range(len(t))]
        return out

    def file_name(self, res: Results | SweepResults, labels: dict) -> str:
        """The file's name: `file` (its {name}, {result}, {place}, {entry}, {item} filled), the labels it does
        not hold added."""
        result = Path(str(getattr(res, "source", "") or "")).stem or "result"
        base = self.file or "{name}" if self.name else (self.file or "export")
        fill = {"name": _slug(self.name) or "export", "result": _slug(result), **labels}
        try:
            text = base.format(**{k: fill.get(k, "") for k in ("name", "result", "place", "entry", "item")})
        except (KeyError, IndexError, ValueError):
            raise ResultsError(f"ExportSpec file: {{name}}, {{result}}, {{place}}, {{entry}}, {{item}} — got "
                               f"{self.file!r}") from None
        for k in ("place", "item", "entry"):
            if k in labels and "{" + k + "}" not in base:
                text += f"_{labels[k]}"
        return _slug(text) or "export"


def write_kept(res, spec: dict, folder, name: str | None = None):
    """Write an export kept as a dict (an ExportSpec's, or a plot's with "export") to folder; name: the file's name
    when it gives none (lp.plot.export_spec, save_plots). The path (several: their list)."""
    e = ExportSpec.from_dict({k: v for k, v in dict(spec).items() if k not in ("result", "study", "overlay")})
    if name and not e.file:
        e.file = name
    out = e.write(res, folder)
    return out[0] if len(out) == 1 else out


def _slug(text) -> str:
    return re.sub(r"[^\w\-.]+", "_", str(text)).strip("_.")


def _entry_label(e: Entries, k: int) -> str:
    if not e.keys:
        return "1"
    return "_".join(f"{d}{float(e.keys[d][k]):g}" if np.asarray(e.keys[d]).dtype.kind in "fiu"
                    else f"{d}{e.keys[d][k]}" for d in e.dims) or str(k)


__all__ = ["ExportSpec", "EXPORT_VALUES", "SPLITS"]
