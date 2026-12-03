"""
lp.Table: what an export writes, held apart from any file format (loudpy.results.formats writes it in any of them
and reads it back).

    Table
      entries   Entries: each entry's keys, in order. First the coordinates (f, t, mode, run …: `dims`), then the
                info that goes with each entry (a mode's f [Hz], zeta, Q, m; a sweep run's parameters). No key:
                a single entry.
      sheets    [Sheet], one per place and point set:
        name      the place, as said ("cone + dustcap", "point (0, 0.5)")
        points    Points: ids {dim: (n,)} (node tags, s, angle, a plane's u and v …); positions (n, 2 | 3) on
                  axes r, z | x, y, z; shape (a grid's, C order); cells (a mesh's). No id: one value per entry.
        columns   [Column]: quantity (its component in its name: u_z), values (entries × points), or source(k)
                  giving entry k's values, so that a field at every entry is read one entry at a time
      meta      the header's "key: value" lines (quantity, unit, study …)

    Table.of(data) · Table.of(field) · Table.of([curves]) · Table.of(rows)     what loudpy exports, as a Table
    shape = Shape(values="db/phase", layout="long")                            how it is written (below)
    table.write("u.csv", shape)          lp.read_table("u.csv") → the same Table (values to 10 digits)

Shape: how a Table is written.
    values    complex values as "re/im" (real and imaginary parts), "abs/phase" (modulus, phase [°]), "db/phase"
              (dB — a pressure's SPL re 20 µPa RMS —, phase [°]) or "complex" (kept: array formats only); real
              values as they are
    layout    what one row is (table formats): "long" (an entry and a point: any table), "by point" (a point, a
              column per entry: one place), "by entry" (an entry, a column per point)
    include   "coordinates" (each point's position), "entry info" (f, ζ, Q, m; run parameters), "ids" (node
              tags, s, angle …), "header" (the "#" lines: what the columns are, read back by lp.read_table)
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from loudpy.errors import ResultsError
from loudpy.results.quantities import P_REF, VALUES, Quantity, db, spl
from loudpy.results.quantities import quantity as as_quantity

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import ArrayLike

    from loudpy.results.data import Data, Field, PathLike

ENTRY_DIMS = ("run", "f", "t", "mode")              # coordinates that are entries; any other one runs over points
LAYOUTS = ("long", "by point", "by entry")
INCLUDE = ("coordinates", "entry info", "ids", "header")


@dataclass(frozen=True)
class Shape:
    """How a Table is written (module docstring): values, layout, include."""
    values: str = "re/im"
    layout: str = "long"
    include: tuple = INCLUDE

    def __post_init__(self):
        if self.values not in VALUES:
            raise ValueError(f"values: one of {VALUES}, got {self.values!r}")
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout: one of {LAYOUTS}, got {self.layout!r}")
        bad = [x for x in self.include if x not in INCLUDE]
        if bad:
            raise ValueError(f"include: some of {INCLUDE}, got {bad}")
        object.__setattr__(self, "include", tuple(self.include))

    def has(self, what: str) -> bool:
        """Whether the written file includes this ("coordinates", "entry info", "ids", "header")."""
        return what in self.include


@dataclass
class Entries:
    """Each entry's keys {name: (n,)}: the coordinates first (`dims`: their names, "f", "mode" …), then the info
    columns ("f [Hz]", "zeta" …). No key: one entry."""
    keys: dict = field(default_factory=dict)
    dims: tuple = ()

    def __post_init__(self):
        self.keys = {k: np.asarray(v) for k, v in self.keys.items()}
        self.dims = tuple(self.dims)
        ns = {len(v) for v in self.keys.values()}
        if len(ns) > 1:
            raise ResultsError(f"entries: keys of different lengths {sorted(ns)}")
        if any(d not in self.keys for d in self.dims):
            raise ResultsError(f"entries: coordinates {self.dims} not among the keys {list(self.keys)}")
        self.keys = {k: self.keys[k] for k in list(self.dims) + [k for k in self.keys if k not in self.dims]}

    def __len__(self) -> int:
        return len(next(iter(self.keys.values()))) if self.keys else 1

    @property
    def info(self) -> list:
        """The keys that are not coordinates."""
        return [k for k in self.keys if k not in self.dims]

    def names(self, with_info: bool = True) -> list:
        """The keys written: the coordinates, then (with_info) the info."""
        return list(self.dims) + (self.info if with_info else [])

    def label(self, key: str) -> str:
        """A key as a column is named: a coordinate with its unit ("f [Hz]"), info as it is."""
        return as_quantity(key).column() if key in self.dims else key

    def tail(self, k: int) -> str:
        """Entry k in a column name: " f=200", " run=1 f=200"."""
        return "".join(f" {d}={_text(self.keys[d][k])}" for d in self.dims)


@dataclass
class Points:
    """The points of a sheet: ids {dim: (n,)}, positions (n, 2 | 3) on `axes`, a grid's `shape`, a mesh's
    `cells` (rows of the points). No id and no position: one value per entry."""
    ids: dict = field(default_factory=dict)
    positions: np.ndarray | None = None
    axes: tuple = ()
    shape: tuple = ()
    cells: np.ndarray | None = None
    mesh: Any = field(default=None, compare=False, repr=False)      # (a field's: its cells for VTK files)

    def __post_init__(self):
        self.ids = {k: np.asarray(v) for k, v in self.ids.items()}
        if self.positions is not None:
            self.positions = np.asarray(self.positions, float).reshape(len(self.positions), -1)
            if not self.axes:
                self.axes = ("x", "y", "z") if self.positions.shape[1] == 3 else ("r", "z")
        self.axes = tuple(self.axes)
        n = len(self)
        if self.positions is not None and len(self.positions) != n:
            raise ResultsError(f"points: {len(self.positions)} positions for {n} ids")
        if not self.shape:
            self.shape = (n,) if (self.ids or self.positions is not None) else ()
        self.shape = tuple(int(s) for s in self.shape)

    def __len__(self) -> int:
        if self.ids:
            return len(next(iter(self.ids.values())))
        return len(self.positions) if self.positions is not None else 1

    @property
    def none(self) -> bool:
        """One value per entry (a reduced place, a global quantity)."""
        return not self.ids and self.positions is None

    def tail(self, j: int) -> str:
        """Point j in a column name: " s=0.012", " node=41", " u=0.1 v=0.2"."""
        return "".join(f" {d}={_text(v[j])}" for d, v in self.ids.items())


@dataclass
class Column:
    """One quantity on a sheet's points: values (entries × points) — or source(k), entry k's (points,) values,
    read when written. complex: whether its values are complex (a source's: said, not read)."""
    quantity: Quantity
    values: np.ndarray | None = None
    source: Callable | None = None
    complex: bool | None = None

    def __post_init__(self):
        self.quantity = as_quantity(self.quantity)
        if self.values is None and self.source is None:
            raise ResultsError(f"column {self.quantity.name!r}: values or a source")
        if self.values is not None:
            self.values = np.asarray(self.values)
            if self.complex is None:
                self.complex = bool(np.iscomplexobj(self.values))
        elif self.complex is None:
            self.complex = bool(np.iscomplexobj(np.asarray(self.source(0))))

    @property
    def name(self) -> str:
        """The column's name as written: its quantity and unit ("u_z [m]")."""
        return self.quantity.column()

    def at(self, k: int) -> np.ndarray:
        """Entry k's values (points,)."""
        if self.values is not None:
            return np.asarray(self.values[k]).reshape(-1)
        assert self.source is not None                                # (__post_init__: values or a source)
        return np.asarray(self.source(k)).reshape(-1)

    def every(self, n: int) -> np.ndarray:
        """Every entry's values (n, points)."""
        if self.values is not None:
            return self.values.reshape(n, -1)
        return np.stack([self.at(k) for k in range(n)])


@dataclass
class Sheet:
    """A place's points and the columns on them; only: the entries it holds (indices, sorted: a sweep meshed per
    frequency band holds each band's mesh in a sheet of its own), None for all of them — its columns' values are
    those entries' (len(only) × points; a source is asked for entry k itself)."""
    name: str
    points: Points
    columns: list
    only: np.ndarray | list | None = None

    def __post_init__(self):
        if self.only is not None:
            self.only = np.asarray(self.only, np.int64)

    def has(self, k: int) -> bool:
        """Whether this sheet holds entry k."""
        return self.only is None or bool(np.any(self.only == k))

    def at(self, c: Column, k: int) -> np.ndarray:
        """Column c's values at entry k (points,): NaN when this sheet does not hold entry k."""
        if not self.has(k):
            return np.full(len(self.points), np.nan, complex if c.complex else float)
        if c.source is not None or self.only is None:
            return c.at(k)
        return c.at(int(np.searchsorted(self.only, k)))

    def every(self, c: Column, n: int) -> np.ndarray:
        """Column c at every entry (n, points): NaN where this sheet does not hold it."""
        if self.only is None:
            return c.every(n)
        return np.stack([self.at(c, k) for k in range(n)])


@dataclass
class Table:
    """What an export writes (module docstring): entries, sheets, the header's meta lines, and what was left out
    and why (said in the header)."""
    entries: Entries
    sheets: list
    meta: dict = field(default_factory=dict)
    skipped: list = field(default_factory=list)

    def __post_init__(self):
        n = len(self.entries)
        for s in self.sheets:
            ne = n if s.only is None else len(s.only)
            for c in s.columns:
                if c.values is not None and c.values.size != ne * len(s.points):
                    raise ResultsError(f"{s.name}: column {c.name!r} has {c.values.size} values for {ne} entries × "
                                       f"{len(s.points)} points")

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        sheets = ", ".join(f"{s.name} ({len(s.points)} points: {', '.join(c.name for c in s.columns)})"
                           for s in self.sheets)
        return f"Table({len(self)} entries [{', '.join(self.entries.keys) or '—'}]; {sheets or 'no sheet'})"

    @property
    def columns(self) -> list:
        """The names of every sheet's columns, each once, in order."""
        out: list = []
        for s in self.sheets:
            out += [c.name for c in s.columns if c.name not in out]
        return out

    # ── from what exists ────────────────────────────────────────────────────
    @classmethod
    def of(cls, obj: Table | Data | Field | Sequence[Data] | Sequence[dict]) -> Table:
        """A Table of an lp.Data, an lp.Field, curves (a list of 1D lp.Data over one axis) or rows (a list of
        dicts); a Table as it is."""
        if isinstance(obj, Table):
            return obj
        kinds = {c.__name__ for c in type(obj).__mro__}
        if "Data" in kinds:
            return of_data(obj)
        if "Field" in kinds:
            return of_field(obj)
        if isinstance(obj, (list, tuple)) and obj and all("Data" in {c.__name__ for c in type(d).__mro__}
                                                           for d in obj):
            return of_curves(list(obj))
        if isinstance(obj, (list, tuple)) and all(isinstance(r, dict) for r in obj):
            return of_rows(list(obj))
        raise ResultsError(f"no table of a {type(obj).__name__}")

    # ── parts of it ─────────────────────────────────────────────────────────
    def take(self, index: ArrayLike) -> Table:
        """The entries `index` (in that order) only."""
        idx = np.asarray(index, np.int64).reshape(-1)
        keys = {k: v[idx] for k, v in self.entries.keys.items()}
        sheets = []
        for s in self.sheets:
            if s.only is None:
                cols = [_taken(c, idx, idx) for c in s.columns]
                sheets.append(Sheet(s.name, s.points, cols))
                continue
            mine = [i for i, k in enumerate(idx) if s.has(int(k))]
            if not mine:
                continue
            local = np.searchsorted(s.only, idx[mine])
            cols = [_taken(c, local, idx[mine]) for c in s.columns]
            sheets.append(Sheet(s.name, s.points, cols, None if len(mine) == len(idx) else mine))
        return Table(Entries(keys, self.entries.dims) if self.entries.keys else self.entries, sheets,
                     dict(self.meta), list(self.skipped))

    def select(self, sheets: Collection[int] | None = None, columns: Collection[str] | None = None) -> Table:
        """These sheets (indices) and these columns (names) only."""
        out = []
        for i, s in enumerate(self.sheets):
            if sheets is not None and i not in sheets:
                continue
            cols = [c for c in s.columns if columns is None or c.name in columns]
            if cols:
                out.append(Sheet(s.name, s.points, cols, s.only))
        return Table(self.entries, out, dict(self.meta), list(self.skipped))

    # ── writing, reading back ───────────────────────────────────────────────
    def write(self, path: PathLike, shape: Shape | None = None, format: str | None = None) -> Path:
        """Write to a file, its format by name (loudpy.results.formats.FORMATS) or by the path's suffix. The path."""
        from loudpy.results.formats import write
        return write(self, path, shape, format)

    def size(self, shape: Shape | None = None) -> int:
        """The number of values written (rows × columns of a table; its estimate in bytes: ≈ 13 per value)."""
        shape = shape or Shape()
        per = sum(len(s.points) * len(parts(c.quantity, np.zeros(1, complex if c.complex else float), shape.values))
                  for s in self.sheets for c in s.columns)
        return int(len(self) * max(per, 1))

    def allclose(self, other: Table, rtol: float = 1e-8, atol: float = 0.0) -> bool:
        """The same entries, points and values (to rtol): a written file read back against what was written."""
        a, b = self, Table.of(other)
        if len(a) != len(b) or len(a.sheets) != len(b.sheets) or list(a.entries.keys) != list(b.entries.keys):
            return False
        for k in a.entries.keys:
            if not _close(a.entries.keys[k], b.entries.keys[k], rtol, atol):
                return False
        for s, t in zip(a.sheets, b.sheets):
            if len(s.points) != len(t.points) or [c.name for c in s.columns] != [c.name for c in t.columns]:
                return False
            if any(k not in t.points.ids or not _close(v, t.points.ids[k], rtol, atol)
                   for k, v in s.points.ids.items() if k in t.points.ids or t.points.ids):
                return False
            if s.points.positions is not None and (t.points.positions is None or not np.allclose(
                    s.points.positions, t.points.positions, rtol=rtol, atol=max(atol, 1e-12))):
                return False
            for c, d in zip(s.columns, t.columns):
                if not np.allclose(s.every(c, len(a)), t.every(d, len(b)), rtol=rtol, atol=atol, equal_nan=True):
                    return False
        return True


def _taken(c: Column, rows, entries) -> Column:
    """Column c at some of its entries: rows of its values, or its source asked for those entries."""
    if c.source is not None:
        src = c.source
        return Column(c.quantity, source=lambda k, e=np.asarray(entries): src(int(e[k])), complex=c.complex)
    assert c.values is not None
    return Column(c.quantity, c.values[np.asarray(rows, np.int64)], complex=c.complex)


# ── how values are written ────────────────────────────────────────────────────
def parts(q: Quantity, v, values: str) -> list:
    """[(column base name, suffix, real values)] of values as written (Shape.values): real values as they are;
    complex ones as real and imaginary parts (suffix " re", " im"), modulus and phase, dB and phase (their own
    columns: |u_z| [m], phase u_z [°]; a pressure's dB is its SPL re 20 µPa RMS, an exact zero −inf), or kept
    ("complex")."""
    v = np.asarray(v)
    if not np.iscomplexobj(v) or values == "complex":
        return [(q.column(), "", v)]
    if values == "re/im":
        return [(q.column(), " re", v.real), (q.column(), " im", v.imag)]
    a = np.abs(v)
    if values == "abs/phase":
        first = (q.part("abs").column(), "", a)
    else:
        first = ((as_quantity("spl").column(), "", spl(a, floor=0.0)) if q.unit == "Pa"     # (a zero: −inf)
                 else (q.part("db").column(), "", db(a, floor=0.0)))
    return [first, (q.part("phase_deg").column(), "", np.rad2deg(np.angle(v)))]


def joined(q: Quantity, values: str, pieces: list):
    """The complex values back from their written parts (parts' order), for a column of quantity q."""
    if len(pieces) == 1:
        return np.asarray(pieces[0])
    a, b = (np.asarray(p, float) for p in pieces)
    if values == "re/im":
        return a + 1j * b
    if values == "db/phase":
        a = 10.0 ** (a / 20.0) * (np.sqrt(2.0) * P_REF if q.unit == "Pa" else 1.0)
    return a * np.exp(1j * np.deg2rad(b))


def _text(x) -> str:
    x = x.item() if hasattr(x, "item") else x
    return f"{x:.6g}" if isinstance(x, (int, float, np.integer, np.floating)) else str(x)


def _close(a, b, rtol, atol) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind in "fiuc" and b.dtype.kind in "fiuc":
        return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
    return [str(x) for x in a.ravel()] == [str(x) for x in b.ravel()]


# ── what exists, as a Table ───────────────────────────────────────────────────
def _component_quantity(q: Quantity, c) -> Quantity:
    return dataclasses.replace(q, name=f"{q.name}_{c}", label=f"{q.label} {c}")


def _components(f) -> list:
    """A vector field's component names (r, z, theta on an axisymmetric mesh; x, y, z in 3D; its own)."""
    from loudpy.results.quantities import component_names
    v = np.asarray(f.values)
    return component_names(getattr(f.mesh, "dim", 2), v.shape[1], f.meta.get("components"))


def of_data(d) -> Table:
    """A Table of an lp.Data: its entry coordinates (f, t, mode, run) the entries (a mode's f, ζ, Q, m with them:
    meta["entries"]), its other coordinates the points (their positions: meta["positions"]), a column per
    component."""
    dims = list(d.dims)
    ent = [k for k in dims if k in ENTRY_DIMS]
    comp = "component" if "component" in dims else None
    pts = [k for k in dims if k not in ent and k != comp]
    v = np.asarray(d.values)
    order = [dims.index(k) for k in ent + pts + ([comp] if comp else [])]
    v = np.transpose(v, order) if v.ndim else v
    n_e = int(np.prod([len(d.coords[k]) for k in ent])) if ent else 1
    shape = tuple(len(d.coords[k]) for k in pts)
    n_p = int(np.prod(shape)) if pts else 1
    keys: dict = {}
    if ent:
        grids = np.meshgrid(*[np.arange(len(d.coords[k])) for k in ent], indexing="ij")
        for k, g in zip(ent, grids):
            c = np.asarray(d.coords[k])
            keys[k] = c[g.ravel()] if c.dtype.kind in "fiu" else g.ravel()
        info = d.meta.get("entries") or {}
        if len(ent) == 1 and info.get("dim") == ent[0]:              # (a mode: its frequency, ζ, Q, m)
            for k, x in info.items():
                if k != "dim" and len(np.asarray(x)) == n_e:
                    keys[k] = np.asarray(x)
    ids: dict = {}
    if pts:
        grids = np.meshgrid(*[np.arange(len(d.coords[k])) for k in pts], indexing="ij")
        for k, g in zip(pts, grids):
            c = np.asarray(d.coords[k])
            ids[k] = c[g.ravel()] if c.dtype.kind in "fiu" else c[g.ravel()].astype(str)
    pdims, P = d._positions() if hasattr(d, "_positions") else (None, None)
    positions = P if P is not None and pdims is not None and list(pdims) == pts else None
    q = d.quantity
    if comp:
        names = [str(c) for c in np.asarray(d.coords[comp])]
        v = v.reshape(n_e, n_p, len(names))
        columns = [Column(_component_quantity(q, c), v[:, :, j]) for j, c in enumerate(names)]
    else:
        columns = [Column(q, v.reshape(n_e, n_p))]
    meta = d._header() if hasattr(d, "_header") else {}
    return Table(Entries(keys, tuple(ent)), [Sheet(d.label or q.label or q.name, Points(ids, positions, shape=shape),
                                            columns)], meta)


def of_field(f) -> Table:
    """A Table of an lp.Field: one entry (its coordinate, and its per-entry values: ζ …), its mesh's nodes (tags,
    coordinates, triangles), a column per component."""
    mesh = f.mesh
    keys = {f.coord: np.array([f.coordinate])}
    keys.update({k: np.array([float(np.real(x))]) for k, x in f.extra.items() if np.ndim(x) == 0})
    tri = mesh.triangles(refine=True) if getattr(mesh, "dim", 2) == 2 else None
    points = Points({"node": np.asarray(mesh.node_tags)}, np.asarray(mesh.coords, float), cells=tri, mesh=mesh)
    v = np.asarray(f.values)
    names = [] if v.ndim == 1 else _components(f)
    if names:
        columns = [Column(_component_quantity(f.quantity, c), v[:, j][None, :]) for j, c in enumerate(names)]
    else:
        columns = [Column(f.quantity, v.reshape(1, -1))]
    return Table(Entries(keys, (f.coord,)), [Sheet(f.name, points, columns)], f.header())


def of_curves(datas: list) -> Table:
    """A Table of curves over one axis: the axis the entries, a column each (named by its label)."""
    dim = datas[0].dims[0]
    x = np.asarray(datas[0].coords[dim])
    if any(d.ndim != 1 or d.dims[0] != dim or not np.array_equal(np.asarray(d.coords[dim]), x) for d in datas):
        raise ResultsError(f"curves of one table: 1D over the same {dim!r} values")
    columns = []
    for d in datas:
        q = d.quantity
        if d.label:
            q = dataclasses.replace(q, name=d.label)
        columns.append(Column(q, np.asarray(d.values).reshape(-1, 1)))
    keys = {dim: x}
    return Table(Entries(keys, (dim,)), [Sheet("curves", Points(), columns)], {"curves": str(len(datas))})


def of_rows(rows: list) -> Table:
    """A Table of rows (a list of dicts: a mode table, a sweep's runs): each key an entry key, no sheet."""
    names: list = []
    for r in rows:
        names += [k for k in r if k not in names]
    keys = {k: np.asarray([r.get(k, np.nan) for r in rows]) for k in names}
    return Table(Entries(keys, ()), [])


def mode_orders(res) -> list:
    """The azimuthal order m of each mode of modes results, in the order of res.values (None where unknown; [] for
    other results)."""
    if getattr(res, "kind", "") != "modes":
        return []
    out: list = []
    for b in getattr(res, "blocks", []):
        m = b.meta.get("order", b.meta.get("azimuthal_order"))
        out += [None if m is None else int(m)] * len(b.values)
    return out


def entries_of(res) -> Entries:
    """The entries of results: their frequencies (f) or times (t); modes: each one's number, f [Hz], zeta, Q =
    1/(2ζ) and azimuthal order m (when known); modes with their partners (lp.Modes(…).solve(partners=True)) also s,
    half (+1 a mode, −1 its partner, 0 a real s), partner (its partner's mode number, −1: none) and the coil force
    φᵀF (per newton on the coil) — every row of the exact modal sum, the same in every export."""
    kind = getattr(res, "kind", "")
    v = np.asarray(res.values, float)
    if kind == "modes":
        z = np.real(np.asarray(res.extra("zeta"), complex)) if _has_extra(res, "zeta") else np.full(len(v), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(z > 0, 1.0 / (2.0 * z), np.inf)
        keys = {"mode": np.arange(len(v)), "f [Hz]": v, "zeta": z, "Q": q}
        m = mode_orders(res)
        if len(m) == len(v) and any(x is not None for x in m):
            keys["m"] = np.array([np.nan if x is None else float(x) for x in m])
        keys.update(_partner_keys(res))
        return Entries(keys, ("mode",))
    dim = "t" if kind == "time" else "f"
    return Entries({dim: v}, (dim,))


def _partner_keys(res) -> dict:
    """The keys of modes kept with their partners (every block has them), {} else: s, half, partner (the mode number
    of its partner over the result's blocks: each block's partner_row + its first mode), the coil force."""
    blocks = res.blocks                                               # (modes: a ModeResults)
    if not blocks or not all("partner_row" in b.extra for b in blocks):
        return {}
    s = np.concatenate([np.asarray(b.extra["s"], complex) for b in blocks])
    keys = {"s re [1/s]": s.real, "s im [rad/s]": s.imag,
            "half": np.concatenate([np.asarray(b.extra["half"], int) for b in blocks])}
    partner, first = [], 0
    for b in blocks:
        row = np.asarray(b.extra["partner_row"], int)
        partner.append(np.where(row >= 0, row + first, -1))
        first += len(b)
    keys["partner"] = np.concatenate(partner)
    if all("coil_force" in b.extra for b in blocks):
        a = np.concatenate([np.asarray(b.extra["coil_force"], complex) for b in blocks])
        keys["coil force re"], keys["coil force im"] = a.real, a.imag
    return keys


def _has_extra(res, name) -> bool:
    try:
        res.extra(name)
        return True
    except Exception:                                                # noqa: BLE001  (none kept)
        return False


def mesh_name(res, mesh) -> str:
    """The name results give a mesh (a block's "solid", "air" …), "" when none of theirs."""
    for b in getattr(res, "blocks", None) or []:
        for k, m in getattr(b, "meshes", {}).items():
            if m is mesh:
                return str(k)
    return ""


def field_series(res, name: str, at) -> Table:
    """A field at every entry of results as a Table: at(k) gives entry k's lp.Field (read when written, one at a
    time); a sheet per mesh the entries lie on (a sweep meshed per band: a sheet per band's mesh, holding its
    entries), a column per component."""
    n = len(res)
    starts, k = [], 0
    for b in getattr(res, "blocks", None) or [None]:
        size = len(b) if b is not None else n
        starts.append((k, k + size))
        k += size
    groups: list = []                                                 # [(mesh, [entries])]
    for a, b in starts:
        if a >= b:
            continue
        mesh = at(a).mesh
        same = next((g for g in groups if g[0] is mesh or (len(g[0].node_tags) == len(mesh.node_tags)
                     and np.array_equal(g[0].node_tags, mesh.node_tags))), None)
        if same is None:
            groups.append((mesh, list(range(a, b))))
        else:
            same[1].extend(range(a, b))
    cache: dict = {}

    def field(k):
        if k not in cache:
            cache.clear()
            cache[k] = at(k)
        return cache[k]
    first = field(0)
    sheets = []
    for i, (mesh, ks) in enumerate(groups):
        f0 = field(ks[0])
        v = np.asarray(f0.values)
        comps = [] if v.ndim == 1 else _components(f0)
        cx = bool(np.iscomplexobj(v))
        if comps:
            columns = [Column(_component_quantity(f0.quantity, c), source=lambda k, j=j: np.asarray(field(k).values)[:, j],
                              complex=cx) for j, c in enumerate(comps)]
        else:
            columns = [Column(f0.quantity, source=lambda k: np.asarray(field(k).values), complex=cx)]
        tri = mesh.triangles(refine=True) if getattr(mesh, "dim", 2) == 2 else None
        place = mesh_name(res, mesh) or name                          # (its mesh: fields on one mesh share a sheet)
        label = place if len(groups) == 1 else f"{place}, mesh {i + 1}"
        sheets.append(Sheet(label, Points({"node": np.asarray(mesh.node_tags)}, np.asarray(mesh.coords, float),
                                          cells=tri, mesh=mesh), columns, None if len(groups) == 1 else ks))
    meta = {"quantity": first.quantity.name, "label": first.quantity.label, "unit": first.quantity.unit,
            "entries": f"{n} ({'mode' if getattr(res, 'kind', '') == 'modes' else first.coord})"}
    return Table(entries_of(res), sheets, meta)


__all__ = ["Table", "Sheet", "Points", "Column", "Entries", "Shape", "parts", "joined", "VALUES", "LAYOUTS",
           "INCLUDE", "ENTRY_DIMS"]
