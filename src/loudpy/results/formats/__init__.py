"""
The file formats a Table is written in (lp.Table.write, lp.ExportSpec) and read back from (lp.read_table). Each
one declares what it can take, so the choices offered are read from here and never listed elsewhere:

    family    "table" (rows and columns: CSV, TSV, FRD, ZMA) · "array" (named arrays: MAT, NumPy, netCDF, HDF5) ·
              "mesh" (fields on their meshes: PVD, VTKHDF for ParaView)
    complex   it keeps complex numbers (the "complex" values offered)
    sheets    several places in one file (a struct, group or key prefix each; tables: the long layout)
    layouts   the table layouts it writes (Shape.layout)
    streams   written one entry at a time (any size)
    values    the ways of writing complex values it allows ((): any; FRD: dB and phase only)
    check     its own limits: why not, or None

    register(Format(...))                    a new format: one module, one call
    FORMATS                                  {name: Format}
    why_not(table, shape, name)              None, or what stops this format writing this table this way
    write(table, path, shape, name=None)     the path (the format by name, else by the path's suffix)
    read(path)                               the Table written there (files loudpy wrote: their header says how)
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from loudpy.errors import ResultsError

if TYPE_CHECKING:
    from loudpy.results.data import PathLike
    from loudpy.results.table import Table


@dataclass(frozen=True)
class Format:
    """One file format (module docstring)."""
    name: str
    suffixes: tuple
    family: str
    write: Callable
    read: Callable | None = None
    complex: bool = False
    sheets: bool = True
    layouts: tuple = ()
    streams: bool = False
    values: tuple = ()
    check: Callable | None = None
    what: str = ""

    def fit(self, shape):
        """The shape as this format writes it: the values it fixes (FRD: dB and phase), its one layout."""
        from loudpy.results.table import Shape
        values = shape.values if not self.values or shape.values in self.values else self.values[0]
        layout = self.layouts[0] if self.family == "table" and len(self.layouts) == 1 else shape.layout
        return Shape(values, layout, shape.include)

    def why_not(self, table, shape) -> str | None:
        """None if this format writes this table this way, else why not (said where the choice is offered)."""
        if self.values and shape.values not in self.values:
            return f"{self.name} writes its values as {' or '.join(self.values)}"
        if shape.values == "complex" and not self.complex:
            return f"{self.name} keeps no complex numbers: write them as re/im, abs/phase or db/phase"
        if self.family == "table":
            if shape.layout not in self.layouts:
                return f"{self.name}: layouts {', '.join(self.layouts)}"
            if shape.layout == "by point" and not table.sheets:
                return "a row per point: there are no points, only the entries (a row per entry)"
            if shape.layout == "by point" and any(s.only is not None for s in table.sheets):
                return "a row per point: the entries lie on different meshes (a row per entry and point)"
            if shape.layout == "by point" and len(table.sheets) > 1:
                return "a row per point: one place per file (split by place, or a row per entry and point)"
        if not self.sheets and len(table.sheets) > 1:
            return f"{self.name}: one place per file (split by place)"
        return self.check(table, shape) if self.check is not None else None


FORMATS: dict = {}


def register(fmt: Format) -> Format:
    """Add a format (by its name: a format of the same name is replaced)."""
    FORMATS[fmt.name] = fmt
    return fmt


def by_suffix(path) -> Format:
    """The format a path's suffix names (refused, with the suffixes there are, when none)."""
    s = Path(path).suffix.lower()
    for f in FORMATS.values():
        if s in f.suffixes:
            return f
    raise ResultsError(f"no table format for {s or 'a file without suffix'!r}: "
                       f"{', '.join(x for f in FORMATS.values() for x in f.suffixes)}")


def format_of(name_or_path) -> Format:
    """A format by its name ("CSV") or a path's suffix."""
    if name_or_path in FORMATS:
        return FORMATS[name_or_path]
    return by_suffix(name_or_path)


def why_not(table, shape, name: str) -> str | None:
    """None if the format of this name (or a path's suffix) writes this table this way, else why not."""
    return format_of(name).why_not(table, shape)


def write(table, path, shape=None, name: str | None = None):
    """Write a Table: the format by name, else by the path's suffix (the suffix added when the path has none).
    Refused, with the reason, when the format cannot write it this way. The path."""
    from loudpy.results.table import Shape, Table
    table = Table.of(table)
    shape = shape or Shape()
    fmt = format_of(name) if name else by_suffix(path)
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(fmt.suffixes[0])
    why = fmt.why_not(table, shape)
    if why:
        raise ResultsError(why)
    return fmt.write(table, path, shape)


def read(path: PathLike) -> Table:
    """The Table a file holds (one loudpy wrote: its header says what the columns are)."""
    fmt = by_suffix(path)
    if fmt.read is None:
        raise ResultsError(f"{fmt.name} files are not read back")
    return fmt.read(Path(path))


from loudpy.results.formats import arrays, loudspeaker, mesh, text  # noqa: E402,F401  (they register their formats)

__all__ = ["Format", "FORMATS", "register", "format_of", "why_not", "write", "read"]
