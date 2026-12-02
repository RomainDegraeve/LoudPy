"""
Mesh formats: fields on their meshes for ParaView, VTK and pyvista — every entry a time step (its time, frequency
or mode frequency; the entry's number when those do not increase: a sweep's runs).

    PVD      a .pvd collection and a .vtu file per entry and place in <stem>_files/, written one entry at a time
             (any size); a place per part
    VTKHDF   one HDF5 file (ParaView ≥ 5.12, VTK ≥ 9.3): the mesh once, each array at every step; one place per
             file (split by place)

Each column is point data: real values as they are; complex ones as <name>_re and <name>_im (re/im), or
<name>_abs / _dB / _spl and <name>_phase_deg (abs/phase, db/phase). The cells are the place's mesh's (Points.mesh:
P2 cells as linear sub-cells through every node) — a field's table has them (an item "field"); values on a line or
at a point have none, and these formats say so. The table's structure is kept in the file (a comment of the .pvd,
an attribute of the VTKHDF group): lp.read_table reads it back.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

from loudpy.atomic import write_atomic
from loudpy.errors import ResultsError
from loudpy.results.formats import Format, register
from loudpy.results.formats.arrays import var
from loudpy.results.formats.text import quantity_of, structure
from loudpy.results.table import Column, Entries, Points, Sheet, Table, joined, parts


def _no_mesh(kind: str):
    def why(table: Table, shape) -> str | None:
        bare = [s.name for s in table.sheets if getattr(s.points, "mesh", None) is None]
        if bare or not table.sheets:
            return (f"{kind}: fields on their meshes (an item 'field'); {', '.join(bare) or 'this export'} has no mesh "
                    f"— CSV, MAT, NumPy, HDF5 write values on a line or at a point")
        return None
    return why


def _vtkhdf_check(table: Table, shape) -> str | None:
    why = _no_mesh("VTKHDF")(table, shape)
    if why:
        return why
    return "VTKHDF: one place per file (split by place)" if len(table.sheets) > 1 else None


def point_arrays(c: Column, v, values: str) -> dict:
    """{array name: values (points,)} of a column at one entry, as written (module docstring)."""
    base = var(c.quantity.name)
    v = np.asarray(v)
    if not np.iscomplexobj(v):
        return {base: v}
    if values == "re/im":
        return {f"{base}_re": v.real, f"{base}_im": v.imag}
    first, phase = parts(c.quantity, v, values)
    tag = "abs" if values == "abs/phase" else ("spl" if c.quantity.unit == "Pa" else "dB")
    return {f"{base}_{tag}": first[2], f"{base}_phase_deg": phase[2]}


def _names(c: dict, values: str) -> list:
    """The array names of a column of the structure (point_arrays' order)."""
    base = var(c["quantity"])
    if not c["complex"]:
        return [base]
    if values == "re/im":
        return [f"{base}_re", f"{base}_im"]
    tag = "abs" if values == "abs/phase" else ("spl" if c["unit"] == "Pa" else "dB")
    return [f"{base}_{tag}", f"{base}_phase_deg"]


def steps(e: Entries) -> np.ndarray:
    """Each entry's time step: a mode's frequency, else its coordinate (t, f); the entry's number when these do not
    increase (a sweep's runs, several mode orders)."""
    n = len(e)
    for key in ("f [Hz]", *reversed(e.dims)):
        v = np.asarray(e.keys.get(key, []))
        if len(v) == n and v.dtype.kind in "fiu" and (n < 2 or np.all(np.diff(v.astype(float)) > 0)):
            return v.astype(float)
    return np.arange(n, dtype=float)


def _structure(table: Table, shape) -> dict:
    st = structure(table, shape)
    e = table.entries
    st["entry_values"] = {k: np.asarray(e.keys[k]).tolist() for k in e.names(shape.has("entry info"))}
    return st


def _grid(s: Sheet, shape):
    g = s.points.mesh.grid()
    if shape.has("ids"):
        for key, v in s.points.ids.items():
            v = np.asarray(v)
            if v.dtype.kind in "fiu":
                g.point_data[var(key)] = v
    return g


# ── PVD ───────────────────────────────────────────────────────────────────────
def write_pvd(table: Table, path, shape):
    """A .pvd series and its .vtu files (module docstring), one entry at a time."""
    path = Path(path)
    folder = path.with_name(path.stem + "_files")
    folder.mkdir(parents=True, exist_ok=True)
    when = steps(table.entries)
    rows = []
    for k in range(len(table)):
        for si, s in enumerate(table.sheets):
            if not s.has(k):
                continue
            g = _grid(s, shape)
            for c in s.columns:
                for name, a in point_arrays(c, s.at(c, k), shape.values).items():
                    g.point_data[name] = a
            fn = folder / f"{path.stem}_{k:05d}_{si}.vtu"
            write_atomic(fn, lambda tmp, g=g: g.save(str(tmp)))
            rows.append(f'    <DataSet timestep="{when[k]:.10g}" part="{si}" '
                        f'file={quoteattr(fn.relative_to(path.parent).as_posix())}/>')
    st = json.dumps(_structure(table, shape), separators=(",", ":")).replace("--", "-\\u002d")
    text = "\n".join(['<?xml version="1.0"?>', f"<!-- loudpy table: {st} -->",
                      '<VTKFile type="Collection" version="0.1">', "  <Collection>", *rows, "  </Collection>",
                      "</VTKFile>", ""])
    return write_atomic(path, lambda tmp: Path(tmp).write_text(text))


def read_pvd(path) -> Table:
    """The Table of a .pvd series loudpy wrote (its comment holds the structure)."""
    import pyvista as pv
    path = Path(path)
    text = path.read_text()
    m = re.search(r"<!-- loudpy table: (.*?) -->", text, re.DOTALL)
    if m is None:
        raise ResultsError(f"{path}: not a series loudpy wrote (no table comment)")
    st = json.loads(m.group(1))
    files = re.findall(r'file="([^"]+)"', text)
    by: dict = {}                                                     # (sheet) → {entry: grid}
    for f in files:
        m_ = re.search(r"_(\d+)_(\d+)\.vtu$", f)
        if m_ is None:
            raise ResultsError(f"{path}: {f} is not a file of a series loudpy wrote")
        k, si = (int(x) for x in m_.groups())
        by.setdefault(si, {})[k] = pv.read(str(path.parent / f))
    return _rebuild(st, [by.get(si, {}) for si in range(len(st["sheets"]))])


def _rebuild(st: dict, grids: list) -> Table:
    """A Table from its structure and each sheet's grids by entry ({entry: grid with its point data})."""
    values, n = st["values"], st["n"]
    keys, dims = st["entries"]["keys"], st["entries"]["dims"]
    entries = Entries({k: np.asarray(st["entry_values"][k]) for k in keys}, dims)
    sheets = []
    for s, by_k in zip(st["sheets"], grids):
        ks = sorted(by_k)
        g0 = by_k[ks[0]]
        P = np.asarray(g0.points, float)[:, :len(s["axes"])] if s["axes"] else None
        ids = {k: np.asarray(g0.point_data[var(k)]) for k in s["ids"] if var(k) in g0.point_data}
        columns = []
        for c in s["columns"]:
            q = quantity_of(c)
            pieces = [np.stack([np.asarray(by_k[k].point_data[nm]) for k in ks]) for nm in _names(c, values)]
            columns.append(Column(q, joined(q, values, pieces)))
        sheets.append(Sheet(s["name"], Points(ids, P, tuple(s["axes"]), tuple(s["shape"])), columns,
                            None if len(ks) == n else ks))
    return Table(entries, sheets)


# ── VTKHDF ────────────────────────────────────────────────────────────────────
def write_vtkhdf(table: Table, path, shape):
    """One place's field at every entry as a VTKHDF time series (the mesh once)."""
    import h5py
    s = table.sheets[0]
    ks = [k for k in range(len(table)) if s.has(k)]
    when = steps(table.entries)[ks]
    grid = _grid(s, shape)
    n_pts = grid.n_points
    conn = np.asarray(grid.cell_connectivity, np.int64)
    offsets, types = np.asarray(grid.offset, np.int64), np.asarray(grid.celltypes, np.uint8)
    st = json.dumps(_structure(table, shape), separators=(",", ":"))

    def go(tmp) -> None:
        with h5py.File(tmp, "w") as f:
            root = f.create_group("VTKHDF")
            root.attrs["Version"] = np.array([2, 0], np.int64)
            t = "UnstructuredGrid".encode("ascii")
            root.attrs.create("Type", t, dtype=h5py.string_dtype("ascii", len(t)))
            root.attrs["loudpy_table"] = st
            root["NumberOfPoints"] = np.array([n_pts], np.int64)
            root["NumberOfCells"] = np.array([grid.n_cells], np.int64)
            root["NumberOfConnectivityIds"] = np.array([len(conn)], np.int64)
            root["Points"] = np.asarray(grid.points, float)
            root["Offsets"], root["Connectivity"], root["Types"] = offsets, conn, types
            pd = root.create_group("PointData")
            for name, v in grid.point_data.items():                    # (the ids: the same at every step)
                pd[name] = np.tile(np.asarray(v), len(ks))
            steps_ = root.create_group("Steps")
            steps_.attrs["NSteps"] = len(ks)
            steps_["Values"] = when
            steps_["PartOffsets"] = np.zeros(len(ks), np.int64)
            steps_["NumberOfParts"] = np.ones(len(ks), np.int64)
            steps_["PointOffsets"] = np.zeros(len(ks), np.int64)          # one geometry for every step
            steps_["CellOffsets"] = np.zeros((len(ks), 1), np.int64)
            steps_["ConnectivityIdOffsets"] = np.zeros((len(ks), 1), np.int64)
            po = steps_.create_group("PointDataOffsets")
            for name in grid.point_data:
                po[name] = np.arange(len(ks), dtype=np.int64) * n_pts
            for c in s.columns:
                names = list(point_arrays(c, s.at(c, ks[0]), shape.values))
                ds = {nm: pd.create_dataset(nm, (len(ks) * n_pts,), dtype=float, chunks=(n_pts,)) for nm in names}
                for i, k in enumerate(ks):                            # (one entry at a time)
                    for nm, a in point_arrays(c, s.at(c, k), shape.values).items():
                        ds[nm][i * n_pts:(i + 1) * n_pts] = a
                for nm in names:
                    po[nm] = np.arange(len(ks), dtype=np.int64) * n_pts
    return write_atomic(Path(path), go)


def read_vtkhdf(path) -> Table:
    """The Table of a VTKHDF file loudpy wrote (its loudpy_table attribute)."""
    import h5py
    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        if "loudpy_table" not in root.attrs:
            raise ResultsError(f"{path}: not a series loudpy wrote (no loudpy_table attribute)")
        st = json.loads(root.attrs["loudpy_table"])
        P = np.asarray(root["Points"][()], float)
        n_steps = int(root["Steps"].attrs["NSteps"])
        n_pts = len(P)
        arrays = {k: np.asarray(root["PointData"][k][()]).reshape(n_steps, n_pts) for k in root["PointData"]}
    s = st["sheets"][0]
    ks = s["only"] if s.get("only") is not None else list(range(st["n"]))

    class _G:                                                         # (a grid's points and point data, as pyvista)
        def __init__(self, i) -> None:
            self.points, self.point_data = P, {k: v[i] for k, v in arrays.items()}
    return _rebuild(st, [{k: _G(i) for i, k in enumerate(ks)}])


register(Format("PVD", (".pvd",), "mesh", write_pvd, read_pvd, streams=True, check=_no_mesh("PVD"),
                what="ParaView series: a .vtu per entry and place (fields on their meshes), the .pvd listing them"))
register(Format("VTKHDF", (".vtkhdf", ".hdf"), "mesh", write_vtkhdf, read_vtkhdf, sheets=False, streams=True,
                check=_vtkhdf_check, what="VTKHDF time series (ParaView ≥ 5.12): one place, the mesh once"))
