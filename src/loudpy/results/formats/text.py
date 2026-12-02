"""
Table formats: CSV (comma) and TSV (tab), and .txt / .dat (comma: as loudpy always wrote them). Any Shape, the
long layout streamed one entry at a time.

    # quantity: u                          the Table's meta, then what was left out and why
    # table: {"version": 1, …}             the structure (lp.read_table rebuilds the Table from it)
    # f [Hz] of each column: ,,,200,200 …  a row per point: each column's entry keys
    # r [m] of each column: ,0.012 …       a row per entry: each column's point (its ids, its coordinates)
    # f [Hz],node,r [m],z [m],u_z [m] re,u_z [m] im       the column names (a "#" line: numpy.loadtxt reads on)
    200,41,0.012,0.0031,1.2e-06,-3.4e-07

Read with numpy.loadtxt(path, delimiter=",", comments="#"), pandas.read_csv(path, comment="#", header=None),
MATLAB readmatrix, a spreadsheet — or lp.read_table(path).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from loudpy.errors import ResultsError
from loudpy.results.formats import Format, register
from loudpy.results.quantities import QUANTITIES, Quantity
from loudpy.results.table import Column, Entries, Points, Sheet, Table, joined, parts

NUMBER = "%.10g"


# ── the structure: what the columns are (written in the header, read back) ────────────────────────────────────────
def structure(table: Table, shape) -> dict:
    """What the columns of a written table are (JSON in its header): layout, values, entries, each sheet's points
    and columns — what lp.read_table rebuilds the Table from."""
    e = table.entries
    return {"version": 1, "layout": shape.layout, "values": shape.values, "n": len(table),
            "entries": {"dims": list(e.dims), "keys": e.names(shape.has("entry info"))},
            "sheets": [{"name": s.name, "n": len(s.points), "shape": list(s.points.shape),
                        "only": None if s.only is None else [int(k) for k in s.only],
                        "ids": list(s.points.ids) if shape.has("ids") else [],
                        "axes": list(s.points.axes) if shape.has("coordinates") and s.points.positions is not None
                        else [],
                        "columns": [{"quantity": c.quantity.name, "label": c.quantity.label, "unit": c.quantity.unit,
                                     "complex": bool(c.complex)} for c in s.columns]}
                       for s in table.sheets]}


def quantity_of(c: dict) -> Quantity:
    """The quantity of a column as the structure names it (loudpy's own when its unit matches)."""
    q = QUANTITIES.get(c["quantity"])
    if q is not None and q.unit == c["unit"]:
        return q
    return Quantity(c["quantity"], c.get("label") or c["quantity"], "", c.get("unit") or "")


def n_parts(c: dict, values: str) -> int:
    """How many columns a quantity is written as: 2 for complex values (re/im …), else 1."""
    return 2 if c["complex"] and values != "complex" else 1


def _union(st: dict) -> list:
    """The columns of every sheet, each once (by quantity and unit), in order."""
    out: list = []
    for s in st["sheets"]:
        out += [c for c in s["columns"] if (c["quantity"], c["unit"]) not in [(o["quantity"], o["unit"]) for o in out]]
    return out


def _id_union(st: dict) -> list:
    out: list = []
    for s in st["sheets"]:
        out += [k for k in s["ids"] if k not in out]
    return out


def _axes(st: dict) -> list:
    return next((s["axes"] for s in st["sheets"] if s["axes"]), [])


# ── writing ───────────────────────────────────────────────────────────────────
def _key_label(e: Entries, k: str) -> str:
    return e.label(k)


def _part_names(c: Column, values: str) -> list:
    z = np.zeros(1, complex if c.complex else float)
    return [base + suffix for base, suffix, _ in parts(c.quantity, z, values)]


def _part_values(c: Column, v, values: str) -> list:
    return [a for _, _, a in parts(c.quantity, v, values)]


def _id_name(k: str) -> str:
    from loudpy.results.quantities import quantity as as_quantity
    return as_quantity(k).column()


def layout(table: Table, shape):
    """(header lines, column names, blocks): what a text table holds, the blocks (lists of 1D columns) one
    after the other — the long layout one per entry and place, read when written."""
    st = structure(table, shape)
    e, n = table.entries, len(table)
    head = [f"{k}: {v}" for k, v in table.meta.items()] if shape.has("header") else []
    head += [f"left out: {s}" for s in table.skipped] if shape.has("header") else []
    if shape.has("header"):
        head.append("table: " + json.dumps(st, separators=(",", ":")))
    keys = st["entries"]["keys"]
    if shape.layout == "long":
        ids, axes, cols = _id_union(st), _axes(st), _union(st)
        several = len(table.sheets) > 1
        names = [_key_label(e, k) for k in keys] + (["place"] if several else []) + [_id_name(k) for k in ids] + \
            [f"{a} [m]" for a in axes]
        by_key: dict = {}
        for s in table.sheets:
            for c in s.columns:
                by_key.setdefault((c.quantity.name, c.quantity.unit), c)
        for c in cols:
            names += _part_names(by_key[(c["quantity"], c["unit"])], shape.values)

        def blocks():
            if not table.sheets:                                      # (a table of rows: its entries only)
                yield [np.asarray(e.keys[key]) for key in keys]
                return
            for k in range(n):
                for si, s in enumerate(table.sheets):
                    if not s.has(k):
                        continue
                    m = len(s.points)
                    out = [np.full(m, e.keys[key][k]) for key in keys]
                    if several:
                        out.append(np.full(m, float(si)))
                    for key in ids:
                        out.append(s.points.ids[key] if key in s.points.ids else np.full(m, np.nan))
                    for i, _ in enumerate(axes):
                        P = s.points.positions
                        out.append(P[:, i] if P is not None and shape.has("coordinates") else np.full(m, np.nan))
                    mine = {(c.quantity.name, c.quantity.unit): c for c in s.columns}
                    for c in cols:
                        col = mine.get((c["quantity"], c["unit"]))
                        if col is None:
                            out += [np.full(m, np.nan)] * n_parts(c, shape.values)
                        else:
                            out += _part_values(col, s.at(col, k), shape.values)
                    yield out
        return head, names, blocks()
    if shape.layout == "by point":
        s = table.sheets[0]
        st_s = st["sheets"][0]
        lead = [_id_name(k) for k in st_s["ids"]] + [f"{a} [m]" for a in st_s["axes"]]
        names = list(lead)
        per = 0
        for k in range(n):
            for c in s.columns:
                pn = _part_names(c, shape.values)
                per = per if k else per + len(pn)
                names += [p + (e.tail(k) if n > 1 else "") for p in pn]
        for key in keys:                                              # each column's entry keys
            head.append(f"{_key_label(e, key)} of each column: " + ",".join(
                [""] * len(lead) + [number_text(x) for x in np.repeat(e.keys[key], per)]))

        def blocks():
            out = [s.points.ids[k] for k in st_s["ids"]]
            out += [s.points.positions[:, i] for i in range(len(st_s["axes"]))]
            for k in range(n):
                for c in s.columns:
                    out += _part_values(c, c.at(k), shape.values)
            yield out
        return head, names, blocks()
    # a row per entry
    names = [_key_label(e, k) for k in keys]
    each: list = []                                                   # per value column: {line: its point's value}
    several = len(table.sheets) > 1
    for s, st_s in zip(table.sheets, st["sheets"]):
        for j in range(len(s.points)):
            tail = (f" [{s.name}]" if several else "") + (s.points.tail(j) if s.points.ids else "")
            d = {_id_name(key): number_text(s.points.ids[key][j]) for key in st_s["ids"]}
            d.update({f"{a} [m]": number_text(s.points.positions[j, i]) for i, a in enumerate(st_s["axes"])})
            for c in s.columns:
                pn = _part_names(c, shape.values)
                names += [p + tail for p in pn]
                each += [d] * len(pn)
    for name in dict.fromkeys(k for d in each for k in d):           # each column's point (blank: none there)
        head.append(f"{name} of each column: " + ",".join([""] * len(keys) + [d.get(name, "") for d in each]))

    def by_entry():
        cols = [np.asarray(e.keys[key]) if e.keys else np.zeros(1) for key in keys]
        for s in table.sheets:
            m = len(s.points)
            per_col = [[a.reshape(n, m) for a in _part_values(c, s.every(c, n), shape.values)] for c in s.columns]
            for j in range(m):
                for pc in per_col:
                    cols += [a[:, j] for a in pc]
        yield cols
    return head, names, by_entry()


def number_text(x) -> str:
    """A value as written: numbers to 10 significant digits, anything else as text."""
    x = x.item() if hasattr(x, "item") else x
    if isinstance(x, (float, int, np.floating, np.integer)) and not isinstance(x, bool):
        return NUMBER % x
    return str(x)


def write_block(fh, cols, delimiter) -> None:
    """Rows of columns (1D arrays) written as delimited text: numbers to 10 digits, other values as text."""
    if not cols:
        return
    if all(np.asarray(c).dtype.kind in "fiub" for c in cols):
        np.savetxt(fh, np.column_stack([np.asarray(c, float) for c in cols]), fmt=NUMBER, delimiter=delimiter)
        return
    w = csv.writer(fh, delimiter=delimiter, lineterminator="\n")
    for row in zip(*cols):
        w.writerow([number_text(x) for x in row])


def writer(delimiter: str):
    """The write function of a text table format with this delimiter (header, column names, blocks of rows)."""
    def write(table: Table, path, shape):
        from loudpy.results.data import write_atomic
        head, names, blocks = layout(table, shape)
        sep = "," if delimiter == "," else delimiter

        def go(tmp) -> None:
            with Path(tmp).open("w", newline="") as fh:
                fh.writelines(f"# {ln}\n" for ln in head)
                fh.write("# " + sep.join(names) + "\n")
                for b in blocks:
                    write_block(fh, b, delimiter)
        return write_atomic(Path(path), go)
    return write


# ── reading back ──────────────────────────────────────────────────────────────
def reader(delimiter: str):
    """The read function of a text table format with this delimiter: the Table its header and rows hold."""
    def read(path) -> Table:
        comments, rows = [], []
        with Path(path).open(newline="") as fh:
            for line in fh:
                if line.startswith("#"):
                    comments.append(line[1:].strip("\n").removeprefix(" "))
                elif line.strip():
                    rows.append(line.rstrip("\n"))
        st = next((json.loads(c[len("table: "):]) for c in comments if c.startswith("table: ")), None)
        if st is None:
            raise ResultsError(f"{path}: written without its header (include 'header'): no table to read back")
        data = list(csv.reader(rows, delimiter=delimiter))
        cols = list(zip(*data)) if data else []
        cols = [_column(c) for c in cols]
        meta = {}
        for c in comments:
            if ": " in c and not c.startswith(("table: ", "left out: ")) and " of each column: " not in c:
                k, v = c.split(": ", 1)
                meta[k] = v
        lines = {c.split(" of each column: ")[0]: c.split(" of each column: ", 1)[1].split(",")
                 for c in comments if " of each column: " in c}
        return rebuild(st, cols, lines, meta)
    return read


def _column(c):
    try:
        return np.asarray(c, float)
    except ValueError:
        return np.asarray(c, str)


def _values_of(x) -> np.ndarray:
    return _column(list(x))


def rebuild(st: dict, cols: list, lines: dict, meta: dict) -> Table:
    """The Table of a text table's columns, its structure and its "of each column" lines."""
    n, values, lay = st["n"], st["values"], st["layout"]
    keys, dims = st["entries"]["keys"], st["entries"]["dims"]
    e_label = Entries({k: np.zeros(1) for k in keys}, dims).label
    sheets = []
    if lay == "long":
        ids, axes, union = _id_union(st), _axes(st), _union(st)
        several = len(st["sheets"]) > 1
        i0 = len(keys) + (1 if several else 0)
        pos = {k: i0 + i for i, k in enumerate(ids)}
        a0 = i0 + len(ids)
        v0 = a0 + len(axes)
        at, i = {}, v0
        for c in union:
            at[(c["quantity"], c["unit"])] = i
            i += n_parts(c, values)
        if not st["sheets"]:
            return Table(Entries({k: cols[j] for j, k in enumerate(keys)}, dims), [], meta)
        where: dict = {si: [] for si in range(len(st["sheets"]))}      # each sheet's rows, entry by entry
        first_row, row = [], 0
        for k in range(n):
            first_row.append(row)
            for si, s in enumerate(st["sheets"]):
                if s.get("only") is None or k in s["only"]:
                    where[si].append(np.arange(row, row + s["n"]))
                    row += s["n"]
        entries = {k: cols[j][first_row] for j, k in enumerate(keys)}
        for si, s in enumerate(st["sheets"]):
            ne = n if s.get("only") is None else len(s["only"])
            rows = np.concatenate(where[si]) if where[si] else np.zeros(0, int)
            first = rows[:s["n"]]
            pts = Points({k: cols[pos[k]][first] for k in s["ids"]},
                         np.column_stack([cols[a0 + j][first] for j in range(len(s["axes"]))]) if s["axes"] else None,
                         tuple(s["axes"]), tuple(s["shape"]))
            columns = []
            for c in s["columns"]:
                j = at[(c["quantity"], c["unit"])]
                q = quantity_of(c)
                pieces = [cols[j + p][rows].reshape(ne, s["n"]) for p in range(n_parts(c, values))]
                columns.append(Column(q, joined(q, values, pieces)))
            sheets.append(Sheet(s["name"], pts, columns, s.get("only")))
        return Table(Entries(entries, dims), sheets, meta)
    if lay == "by point":
        s = st["sheets"][0]
        lead = len(s["ids"]) + len(s["axes"])
        pts = Points({k: cols[i] for i, k in enumerate(s["ids"])},
                     np.column_stack([cols[len(s["ids"]) + j] for j in range(len(s["axes"]))]) if s["axes"] else None,
                     tuple(s["axes"]), tuple(s["shape"]))
        per = sum(n_parts(c, values) for c in s["columns"])
        entries = {k: _values_of(lines[e_label(k)][lead::per][:n]) for k in keys}
        columns, off = [], lead
        for c in s["columns"]:
            q = quantity_of(c)
            k = n_parts(c, values)
            pieces = [np.stack([cols[off + e * per + p] for e in range(n)]) for p in range(k)]
            columns.append(Column(q, joined(q, values, pieces)))
            off += k
        return Table(Entries(entries, dims), [Sheet(s["name"], pts, columns)], meta)
    # a row per entry
    entries = {k: cols[j] for j, k in enumerate(keys)}
    off = len(keys)
    for s in st["sheets"]:
        m = s["n"]
        per = sum(n_parts(c, values) for c in s["columns"])
        pid = {k: _values_of([lines[_id_name(k)][off + j * per] for j in range(m)]) for k in s["ids"]}
        P = np.column_stack([np.asarray([lines[f"{a} [m]"][off + j * per] for j in range(m)], float)
                             for a in s["axes"]]) if s["axes"] else None
        columns, c_off = [], 0
        for c in s["columns"]:
            q = quantity_of(c)
            k = n_parts(c, values)
            pieces = [np.column_stack([cols[off + j * per + c_off + p] for j in range(m)]) if m else np.zeros((n, 0))
                      for p in range(k)]
            v = joined(q, values, pieces)
            columns.append(Column(q, v if s.get("only") is None else v[s["only"]]))
            c_off += k
        sheets.append(Sheet(s["name"], Points(pid, P, tuple(s["axes"]), tuple(s["shape"])), columns, s.get("only")))
        off += m * per
    return Table(Entries(entries, dims), sheets, meta)


LAYOUTS = ("long", "by point", "by entry")
register(Format("CSV", (".csv", ".txt", ".dat"), "table", writer(","), reader(","), layouts=LAYOUTS, streams=True,
                what="text table, comma-separated (spreadsheets, numpy.loadtxt, MATLAB readmatrix)"))
register(Format("TSV", (".tsv",), "table", writer("\t"), reader("\t"), layouts=LAYOUTS, streams=True,
                what="text table, tab-separated"))
