"""
Loudspeaker formats: FRD (frequency [Hz], level [dB], phase [°]) and ZMA (frequency [Hz], impedance [Ω], phase [°]),
the text files crossover and box design tools read. One curve over frequency per file: one quantity at one point
(a point, a part reduced, or none: an impedance), complex values.

    * quantity: spl                        "*" lines are comments (the tools skip them): what the curve is, and
    * table: {"version": 1, …}             the table's structure (lp.read_table reads the file back)
    * f [Hz] SPL [dB] phase p [°]
    100 85.31 -12.4

A pressure's level is its SPL re 20 µPa RMS; any other quantity's 20 log10 |x| (FRD). Several places or items: split
the export by place or item (a file each).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from loudpy.errors import ResultsError
from loudpy.results.formats import Format, register
from loudpy.results.formats.text import layout, rebuild, write_block
from loudpy.results.table import Shape, Table

COMMENT = "*"


def check(kind: str):
    """Why a table is not one FRD / ZMA curve, or None."""
    def why(table: Table, shape) -> str | None:
        dims = tuple(table.entries.dims)
        if dims != ("f",):
            return f"{kind}: a curve over frequency (these entries: {', '.join(dims) or 'a single one'})"
        cols = [(s, c) for s in table.sheets for c in s.columns]
        if len(cols) != 1 or len(table.sheets[0].points) != 1:
            return f"{kind}: one quantity at one point per file (a point, or a part reduced; split by place or item)"
        _, c = cols[0]
        if not c.complex:
            return f"{kind}: complex values (a level and a phase)"
        if kind == "ZMA" and c.quantity.unit != "Ω":
            return "ZMA: an electrical impedance [Ω] (FRD for any other quantity)"
        return None
    return why


def writer(values: str):
    """The write function of FRD / ZMA: their values (dB / modulus and phase) and a row per frequency."""
    def write(table: Table, path, shape):
        from loudpy.results.data import write_atomic
        shape = Shape(values=values, layout="by entry", include=shape.include)
        head, names, blocks = layout(table, shape)

        def go(tmp) -> None:
            with Path(tmp).open("w", newline="") as fh:
                fh.writelines(f"{COMMENT} {ln}\n" for ln in head)
                fh.write(f"{COMMENT} " + " ".join(names) + "\n")
                for b in blocks:
                    write_block(fh, b, " ")
        return write_atomic(Path(path), go)
    return write


def read(path) -> Table:
    """The Table an FRD / ZMA file loudpy wrote holds (its "*" header lines)."""
    comments, rows = [], []
    with Path(path).open() as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s[0] in "*;#":
                comments.append(s[1:].removeprefix(" "))
            else:
                rows.append(s.replace(",", " ").split())
    st = next((json.loads(c[len("table: "):]) for c in comments if c.startswith("table: ")), None)
    if st is None:
        raise ResultsError(f"{path}: written without its header (include 'header'): no table to read back")
    cols = [np.asarray(c, float) for c in zip(*rows)] if rows else []
    meta = {c.split(": ", 1)[0]: c.split(": ", 1)[1] for c in comments
            if ": " in c and not c.startswith(("table: ", "left out: ")) and " of each column: " not in c}
    lines = {c.split(" of each column: ")[0]: c.split(" of each column: ", 1)[1].split(",")
             for c in comments if " of each column: " in c}
    return rebuild(st, cols, lines, meta)


register(Format("FRD", (".frd",), "table", writer("db/phase"), read, layouts=("by entry",), sheets=False,
                values=("db/phase",), check=check("FRD"),
                what="frequency response for crossover tools: f [Hz], level [dB] (a pressure: SPL), phase [°]"))
register(Format("ZMA", (".zma",), "table", writer("abs/phase"), read, layouts=("by entry",), sheets=False,
                values=("abs/phase",), check=check("ZMA"),
                what="impedance for crossover tools: f [Hz], |Z| [Ω], phase [°]"))
