"""
Array formats: a Table as named arrays — MAT (MATLAB / Octave), NumPy (.npz), HDF5 (.h5, any size: written one
entry at a time), netCDF (.nc: xarray, MATLAB ncread, ParaView).

    each entry key       f, mode, f_Hz, zeta, Q, m …            (n,)
    each point id        node, s, angle, u, v …                 the place's shape (a plane: (nu, nv))
    each coordinate      x, y, z | r, z                         the place's shape
    each column          u_z (complex kept: MAT, NumPy, HDF5), or u_z_abs / u_z_dB / spl and u_z_phase_deg,
                         (netCDF) u_z_real, u_z_imag              (n, *shape)
    several places       MAT: a struct each · NumPy: "<place>/<name>" · HDF5: a group each · netCDF: one per file
    the structure        MAT: info.table · NumPy: header · HDF5 / netCDF: the "table" attribute (JSON) — lp.read_table
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from loudpy.errors import ResultsError
from loudpy.results.formats import Format, register
from loudpy.results.formats.text import quantity_of, structure
from loudpy.results.table import Column, Entries, Points, Sheet, Table, joined, parts


def var(text: str) -> str:
    """A valid variable name (MATLAB, netCDF, VTK arrays) from any text."""
    s = re.sub(r"\W+", "_", str(text)).strip("_") or "x"
    return s if s[0].isalpha() else "x_" + s


def _shape(table: Table, s: Sheet) -> tuple:
    return ((len(table),) if table.entries.keys else ()) + (s.points.shape or ())


def _columns(table: Table, s: Sheet, values: str, keep_complex: bool) -> dict:
    """{variable: array (entries, *shape)} of a sheet's columns as written."""
    out = {}
    n, shp = len(table), _shape(table, s)
    for c in s.columns:
        v = s.every(c, n)
        base = var(c.quantity.name)
        if not c.complex or (keep_complex and values in ("re/im", "complex")):
            out[base] = v.reshape(shp or (1,))
        elif values == "re/im":
            out[base + "_real"], out[base + "_imag"] = v.real.reshape(shp or (1,)), v.imag.reshape(shp or (1,))
        else:
            first, phase = parts(c.quantity, v, values)
            tag = "abs" if values == "abs/phase" else ("spl" if c.quantity.unit == "Pa" else "dB")
            out[f"{base}_{tag}"], out[f"{base}_phase_deg"] = first[2].reshape(shp or (1,)), phase[2].reshape(shp or (1,))
    return out


def _points(s: Sheet, shape) -> dict:
    out = {}
    shp = s.points.shape or (1,)
    if shape.has("ids"):
        for k, v in s.points.ids.items():
            out[var(k)] = v.reshape(shp)
    if shape.has("coordinates") and s.points.positions is not None:
        for i, a in enumerate(s.points.axes):
            out[a] = s.points.positions[:, i].reshape(shp)
    return out


def _entry_arrays(table: Table, shape) -> dict:
    e = table.entries
    return {var(k): np.asarray(e.keys[k]) for k in e.names(shape.has("entry info"))}


def _unique(names: list) -> list:
    out: list = []
    seen: dict = {}
    for n in names:
        k = seen.get(n, 0)
        seen[n] = k + 1
        out.append(n if not k else f"{n}_{k + 1}")
    return out


def _st(table, shape, keep_complex: bool) -> dict:
    st = structure(table, shape)
    st["arrays"] = {"complex": keep_complex}
    return st


def _back(st: dict, entry: dict, sheets: list) -> Table:
    """A Table from arrays read back: entry {variable: array}, sheets [{variable: array}] (as written)."""
    n, values = st["n"], st["values"]
    keep = st["arrays"]["complex"]
    keys, dims = st["entries"]["keys"], st["entries"]["dims"]
    entries = {k: np.asarray(entry[var(k)]).reshape(-1) for k in keys}
    out = []
    for s, d in zip(st["sheets"], sheets):
        m = s["n"]
        ids = {k: np.asarray(d[var(k)]).reshape(-1) for k in s["ids"]}
        P = np.column_stack([np.asarray(d[a], float).reshape(-1) for a in s["axes"]]) if s["axes"] else None
        columns = []
        for c in s["columns"]:
            q = quantity_of(c)
            base = var(c["quantity"])
            if not c["complex"] or (keep and values in ("re/im", "complex")):
                pieces = [d[base]]
            elif values == "re/im":
                pieces = [d[base + "_real"], d[base + "_imag"]]
            else:
                tag = "abs" if values == "abs/phase" else ("spl" if c["unit"] == "Pa" else "dB")
                pieces = [d[f"{base}_{tag}"], d[f"{base}_phase_deg"]]
            pieces = [np.asarray(p).reshape(n, m) for p in pieces]
            v = joined(q, values, pieces) if len(pieces) == 2 else pieces[0]
            columns.append(Column(q, v if s.get("only") is None else v[s["only"]]))
        out.append(Sheet(s["name"], Points(ids, P, tuple(s["axes"]), tuple(s["shape"])), columns, s.get("only")))
    return Table(Entries(entries, dims), out)


# ── MAT ───────────────────────────────────────────────────────────────────────
def write_mat(table: Table, path, shape):
    """A Table as a MATLAB / Octave .mat file (module docstring)."""
    from scipy.io import savemat

    from loudpy.results.data import write_atomic
    d = _entry_arrays(table, shape)
    names = _unique([var(s.name) for s in table.sheets])
    for name, s in zip(names, table.sheets):
        arrays = {**_points(s, shape), **_columns(table, s, shape.values, True)}
        if len(table.sheets) == 1:
            d.update(arrays)
        else:
            d[name] = arrays
    d["info"] = {**{var(k): str(v) for k, v in table.meta.items()},
                 "table": json.dumps(_st(table, shape, True), separators=(",", ":"))}
    return write_atomic(Path(path), lambda tmp: savemat(tmp, d, do_compression=True))


def read_mat(path) -> Table:
    """The Table of a .mat file loudpy wrote (its info.table)."""
    from scipy.io import loadmat
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    info = m.get("info")
    st = json.loads(str(getattr(info, "table", ""))) if info is not None and hasattr(info, "table") else None
    if st is None:
        raise ResultsError(f"{path}: not a table loudpy wrote (no info.table)")
    names = _unique([var(s["name"]) for s in st["sheets"]])
    if len(st["sheets"]) == 1:
        sheets = [m]
    else:
        sheets = [{k: getattr(m[n], k) for k in m[n]._fieldnames} for n in names]
    return _back(st, m, sheets)


# ── NumPy ─────────────────────────────────────────────────────────────────────
def write_npz(table: Table, path, shape):
    """A Table as a NumPy .npz archive (module docstring)."""
    from loudpy.results.data import write_atomic
    d = {f"coord_{k}": v for k, v in _entry_arrays(table, shape).items()}
    names = _unique([var(s.name) for s in table.sheets])
    for name, s in zip(names, table.sheets):
        pre = "" if len(table.sheets) == 1 else f"{name}/"
        for k, v in _points(s, shape).items():
            d[f"{pre}{'coord_' if k in map(var, s.points.ids) else ''}{k}"] = v
        cols = _columns(table, s, shape.values, True)
        if len(table.sheets) == 1 and len(cols) == 1:
            d["values"] = next(iter(cols.values()))                   # (one quantity: "values", as loudpy wrote)
        for k, v in cols.items():
            d[f"{pre}{k}"] = v
    d["header"] = np.array(json.dumps({**{k: str(v) for k, v in table.meta.items()},
                                       "table": _st(table, shape, True)}))
    return write_atomic(Path(path), lambda tmp: np.savez_compressed(tmp, **d))


def read_npz(path) -> Table:
    """The Table of an .npz archive loudpy wrote (its header)."""
    z = np.load(path, allow_pickle=False)
    head = json.loads(str(z["header"]))
    st = head.get("table")
    if st is None:
        raise ResultsError(f"{path}: not a table loudpy wrote (no header table)")
    names = _unique([var(s["name"]) for s in st["sheets"]])
    entry = {k[len("coord_"):]: z[k] for k in z.files if k.startswith("coord_")}
    sheets = []
    for name, _s in zip(names, st["sheets"]):
        pre = "" if len(st["sheets"]) == 1 else f"{name}/"
        d = {k[len(pre):].removeprefix("coord_"): z[k] for k in z.files if k.startswith(pre)}
        sheets.append(d)
    return _back(st, entry, sheets)


# ── HDF5 ──────────────────────────────────────────────────────────────────────
def write_h5(table: Table, path, shape):
    """Every column written one entry at a time (a field at every entry, any size)."""
    import h5py

    from loudpy.results.data import write_atomic
    n = len(table)

    def go(tmp) -> None:
        with h5py.File(tmp, "w") as f:
            f.attrs["table"] = json.dumps(_st(table, shape, True), separators=(",", ":"))
            for k, v in table.meta.items():
                f.attrs[f"meta {k}"] = str(v)
            g = f.create_group("entries")
            for k, v in _entry_arrays(table, shape).items():
                g[k] = v if v.dtype.kind in "fiub" else v.astype("S")
            for i, s in enumerate(table.sheets):
                gs = f.create_group(f"sheet{i}")
                gs.attrs["name"] = s.name
                for k, v in _points(s, shape).items():
                    gs[k] = v if v.dtype.kind in "fiub" else v.astype("S")
                m = len(s.points)
                for c in s.columns:
                    base = var(c.quantity.name)
                    dtype = complex if c.complex else float
                    if not c.complex or shape.values in ("re/im", "complex"):
                        ds = {base: gs.create_dataset(base, (n, m), dtype=dtype, chunks=(1, m) if m else None)}
                    else:
                        tag = "abs" if shape.values == "abs/phase" else ("spl" if c.quantity.unit == "Pa" else "dB")
                        ds = {f"{base}_{tag}": gs.create_dataset(f"{base}_{tag}", (n, m), dtype=float),
                              f"{base}_phase_deg": gs.create_dataset(f"{base}_phase_deg", (n, m), dtype=float)}
                    for k in range(n):
                        v = s.at(c, k)
                        if len(ds) == 1:
                            next(iter(ds.values()))[k] = v
                        else:
                            (a, b) = [p[2] for p in parts(c.quantity, v, shape.values)]
                            d0, d1 = ds.values()
                            d0[k], d1[k] = a, b
    return write_atomic(Path(path), go)


def read_h5(path) -> Table:
    """The Table of an HDF5 file loudpy wrote (its "table" attribute)."""
    import h5py
    with h5py.File(path, "r") as f:
        if "table" not in f.attrs:
            raise ResultsError(f"{path}: not a table loudpy wrote (a result file? lp.load reads it)")
        st = json.loads(f.attrs["table"])
        entry = {k: _plain(f["entries"][k][()]) for k in f["entries"]}
        sheets = [{k: _plain(f[f"sheet{i}"][k][()]) for k in f[f"sheet{i}"]} for i in range(len(st["sheets"]))]
        meta = {k[5:]: v for k, v in f.attrs.items() if k.startswith("meta ")}
    t = _back(st, entry, sheets)
    t.meta = meta
    return t


def _plain(v):
    v = np.asarray(v)
    return v.astype(str) if v.dtype.kind == "S" else v


# ── netCDF ────────────────────────────────────────────────────────────────────
def write_nc(table: Table, path, shape):
    """One place per file (classic netCDF, SciPy): the dimensions "entry" (the coordinate's name when one: f, t,
    mode) and "point"; the entry keys along the first, the ids and coordinates along the second, each column
    (entry, point) — complex values as _real and _imag (or _abs / _dB / _spl and _phase_deg)."""
    from scipy.io import netcdf_file

    import loudpy
    from loudpy.results.data import write_atomic
    from loudpy.results.netcdf import attr
    s = table.sheets[0] if table.sheets else None
    e = table.entries
    edim = var(e.dims[0]) if len(e.dims) == 1 else "entry"

    def go(tmp) -> None:
        f = netcdf_file(str(tmp), "w", version=2)
        try:
            f.Conventions = attr("CF-1.8")
            f.source = attr(f"loudpy {loudpy.__version__}")
            f.loudpy_table = attr(json.dumps(_st(table, shape, False), separators=(",", ":")))
            f.loudpy_meta = attr(json.dumps({k: str(v) for k, v in table.meta.items()}))
            dims = []
            if e.keys:
                f.createDimension(edim, len(table))
                dims.append(edim)
                for k, v in _entry_arrays(table, shape).items():
                    _put(f, k, (edim,), v)
            if s is not None and not s.points.none:
                f.createDimension("point", len(s.points))
                dims.append("point")
                for k, v in _points(s, shape).items():
                    _put(f, k if k not in f.variables else f"{k}_id", ("point",), np.asarray(v).reshape(-1))
            if s is not None:
                for k, v in _columns(table, s, shape.values, False).items():
                    var = f.createVariable(k, "d", tuple(dims))
                    var[...] = np.asarray(v, float).reshape([f.dimensions[d] for d in dims] or ())
        finally:
            f.close()
    return write_atomic(Path(path), go)


def _put(f, name, dims, v) -> None:
    v = np.asarray(v)
    if v.dtype.kind in "fiub":
        var = f.createVariable(name, "d", dims)
        var[...] = v.astype(float)
    else:
        from loudpy.results.netcdf import attr
        var = f.createVariable(name, "i", dims)
        var[...] = np.arange(v.size).reshape(v.shape)
        var.labels = attr([str(x) for x in v.ravel()])


def read_nc(path) -> Table:
    """The Table of a netCDF file loudpy wrote (its loudpy_table attribute; an lp.Data's file: Table.of it)."""
    from scipy.io import netcdf_file
    f = netcdf_file(str(path), "r", mmap=False)
    try:
        raw = getattr(f, "loudpy_table", None)
        if raw is None:
            f.close()
            from loudpy.results.netcdf import read_data
            return Table.of(read_data(path))                          # (an lp.Data's file: Data.to_netcdf)
        st = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        arrays = {}
        for k, var in f.variables.items():
            v = np.array(var[...])
            labels = getattr(var, "labels", None)
            if labels is not None:
                labs = json.loads(labels.decode() if isinstance(labels, bytes) else labels)
                v = np.asarray(labs)[v.astype(int)]
            arrays[k.removesuffix("_id")] = v
    finally:
        if f.fp is not None and not f.fp.closed:
            f.close()
    return _back(st, arrays, [arrays] * len(st["sheets"]))


def _no_more_than_one_place(table, shape) -> str | None:
    return "netCDF: one place per file (split by place)" if len(table.sheets) > 1 else None


register(Format("MAT", (".mat",), "array", write_mat, read_mat, complex=True,
                what="MATLAB / Octave: a variable per key, id, coordinate and quantity (a struct per place)"))
register(Format("NumPy", (".npz",), "array", write_npz, read_npz, complex=True,
                what="NumPy archive: the same arrays (np.load)"))
register(Format("HDF5", (".h5", ".hdf5"), "array", write_h5, read_h5, complex=True, streams=True,
                what="HDF5: a group per place, written one entry at a time (any size; h5py, MATLAB h5read)"))
register(Format("netCDF", (".nc",), "array", write_nc, read_nc, sheets=False, check=_no_more_than_one_place,
                what="netCDF: labelled arrays (xarray, MATLAB ncread, ParaView); one place per file"))
