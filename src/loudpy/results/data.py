"""
Evaluated results: labelled arrays that know their quantity and units, plot themselves in the
loudpy style and export to NumPy, pandas and files read outside Python.

    spl = res.spl(at=lp.Arc(0.3, range(0, 91, 5)))     Data: spl [dB re 20 µPa] over (f, angle)
    np.asarray(spl), spl.values, spl.coords["f"]        plain NumPy arrays (no copy)
    spl.sel(angle=30)                                   one angle → Data over f
    spl.normalize(angle=0)                              dB re on axis
    spl.plot()                                          frequency × angle map (lines for few columns)
    spl.to_pandas()                                     DataFrame (index f, one column per angle)
    spl.export("spl.csv")                               .csv (Excel, MATLAB, Origin…), .mat, .npz

    u = res.field("u", f=1000)                          Field: values on the mesh at one entry
    u.component("z").plot(), u.plot(deformed=True)
    u.export("u_1kHz.vtu")                              ParaView (.vtu), .csv (node table), .mat, .npz

Data are harmonic amplitudes when complex: abs(), phase(), real, imag, db(), spl() give the parts;
plotting a complex Data shows its modulus.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from loudpy.results.quantities import Quantity, quantity as as_quantity
from loudpy.errors import ResultsError, SelectionError

P_REF = 20e-6


PARTS = ("re/im", "abs/phase", "db/phase")        # how complex values are written: real and imaginary parts,
#                                                   modulus and phase [°], dB (a pressure: its SPL) and phase [°]


def spl(p, rms: bool = True) -> np.ndarray:
    """Sound pressure level [dB re 20 µPa] of complex amplitudes (RMS: |p|/√2; rms=False: |p|)."""
    a = np.abs(np.asarray(p)) / (np.sqrt(2.0) if rms else 1.0)
    return 20.0 * np.log10(np.maximum(a, 1e-300) / P_REF)


def mat_name(s: str) -> str:
    """A valid MATLAB variable name from any text."""
    s = re.sub(r"\W+", "_", s).strip("_") or "x"
    return s if s[0].isalpha() else "x_" + s


def write_atomic(path: Path, write):
    """Write a file through a temporary file renamed at the end (safe on synced folders); `write(tmp)`
    writes the temporary file. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    write(tmp)
    tmp.replace(path)
    return path


# ════════════════════════════════════════════════════════════════════════════
#  Data: values over named coordinates
# ════════════════════════════════════════════════════════════════════════════
class Data:
    """
    A labelled array: `values` with one named coordinate per axis (`coords`, in axis order), the
    physical `quantity` of the values, a `label` (legend) and `meta` (source, point, drive …).
    """
    __array_priority__ = 1000

    def __init__(self, values, coords: dict, quantity, label: str = "", meta: dict | None = None):
        self.values = np.asarray(values)
        self.coords = {k: np.asarray(v) for k, v in coords.items()}
        self.quantity: Quantity = as_quantity(quantity)
        self.label = label
        self.meta = dict(meta or {})
        if self.values.ndim != len(self.coords):
            raise ValueError(f"values have {self.values.ndim} axes, coords {list(self.coords)}")
        for (k, c), n in zip(self.coords.items(), self.values.shape):
            if len(c) != n:
                raise ValueError(f"coordinate {k!r} has {len(c)} values, axis has {n}")

    # ── NumPy ──────────────────────────────────────────────────────────────
    @property
    def dims(self) -> tuple[str, ...]:
        """Names of the coordinates, in the order of the value axes."""
        return tuple(self.coords)

    @property
    def x(self) -> np.ndarray:
        """The first coordinate (e.g. the frequencies)."""
        return next(iter(self.coords.values()))

    @property
    def shape(self):
        """Shape of the values."""
        return self.values.shape

    @property
    def ndim(self):
        """Number of coordinates."""
        return self.values.ndim

    def __len__(self):
        return len(self.values)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)

    def __getitem__(self, idx):
        return self.values[idx]

    def to_numpy(self) -> np.ndarray:
        """The values as a NumPy array."""
        return self.values

    def __repr__(self):
        def rng(k, c):
            if c.dtype.kind in "fiu" and len(c):
                unit = as_quantity(k).unit
                return f"{k}: {len(c)} ({c.min():.4g}–{c.max():.4g}{' ' + unit if unit else ''})"
            return f"{k}: {len(c)}"
        dims = " × ".join(rng(k, c) for k, c in self.coords.items()) or "scalar"
        kind = "complex " if np.iscomplexobj(self.values) else ""
        lab = f" {self.label!r}" if self.label else ""
        return f"Data({kind}{self.quantity.column()}{lab}, {dims})"

    # ── selection ──────────────────────────────────────────────────────────
    def _axis(self, dim):
        if dim not in self.coords:
            raise ResultsError(f"no dimension {dim!r} (dimensions: {list(self.coords)})")
        return list(self.coords).index(dim)

    def isel(self, **index) -> "Data":
        """Select by position along dimensions: d.isel(angle=0), d.isel(f=slice(0, 10))."""
        values, coords = self.values, dict(self.coords)
        for dim, i in index.items():
            ax = list(coords).index(dim) if dim in coords else self._axis(dim)
            values = np.take(values, np.atleast_1d(np.arange(values.shape[ax])[i]), axis=ax)
            c = coords[dim][i]
            if np.ndim(c) == 0:
                values = values.squeeze(axis=ax)
                coords.pop(dim)
            else:
                coords[dim] = c
        return Data(values, coords, self.quantity, self.label, self.meta)

    def sel(self, **value) -> "Data":
        """
        Select by coordinate value: the nearest one (d.sel(f=1000)), several (d.sel(angle=[0, 30, 60]))
        or a range (d.sel(t=slice(0, 0.05)), d.sel(f=slice(100, None))).
        """
        index: dict = {}
        for dim, v in value.items():
            c = self.coords[dim] if dim in self.coords else self.coords[list(self.coords)[self._axis(dim)]]
            if isinstance(v, slice):
                lo = -np.inf if v.start is None else v.start
                hi = np.inf if v.stop is None else v.stop
                index[dim] = list(np.flatnonzero((c >= lo) & (c <= hi)))
                continue
            if c.dtype.kind in "fiu":
                near = [int(np.argmin(np.abs(c - x))) for x in np.atleast_1d(v)]
            else:
                near = [int(np.flatnonzero(c == x)[0]) for x in np.atleast_1d(v)]
            index[dim] = near[0] if np.ndim(v) == 0 else near
        return self.isel(**index)

    def _new(self, values, quantity=None, label=None, **meta):
        return Data(values, self.coords, quantity or self.quantity, self.label if label is None else label,
                    {**self.meta, **meta})

    # ── parts of complex amplitudes ────────────────────────────────────────
    def abs(self) -> "Data":
        """Modulus |values|."""
        return self._new(np.abs(self.values), self.quantity.part("abs") if np.iscomplexobj(self.values)
                         else self.quantity)

    @property
    def real(self) -> "Data":
        """Real part."""
        return self._new(self.values.real, self.quantity.part("real"))

    @property
    def imag(self) -> "Data":
        """Imaginary part."""
        return self._new(self.values.imag, self.quantity.part("imag"))

    def phase(self, deg: bool = False, unwrap: bool = True) -> "Data":
        """Phase angle (unwrapped along the first dimension) [rad], or [°] with deg=True."""
        ph = np.angle(self.values)
        if unwrap and ph.ndim:
            ph = np.unwrap(ph, axis=0)
        return self._new(np.rad2deg(ph) if deg else ph, self.quantity.part("phase_deg" if deg else "phase"))

    def db(self, ref: float = 1.0) -> "Data":
        """20 log10(|values| / ref)."""
        return self._new(20 * np.log10(np.maximum(np.abs(self.values), 1e-300) / ref), self.quantity.part("db"))

    def spl(self, rms: bool = True) -> "Data":
        """Sound pressure level [dB re 20 µPa] of a pressure (RMS by default)."""
        return self._new(spl(self.values, rms), "spl" if rms else
                         Quantity("spl_peak", "Sound pressure level (peak)", "L_p", "dB re 20 µPa", "spl"))

    # ── operations ─────────────────────────────────────────────────────────
    def normalize(self, **at) -> "Data":
        """
        Relative to the values at a coordinate (e.g. normalize(angle=0): re on axis) or, with no
        argument, to the maximum modulus. dB quantities are subtracted, others divided.
        """
        if at:
            (dim, v), = at.items()
            ref = np.expand_dims(self.sel(**{dim: v}).values, self._axis(dim))
        else:
            ref = np.max(np.abs(self.values)) if not self.quantity.unit.startswith("dB") else np.max(self.values)
        out = self.values - ref if self.quantity.unit.startswith("dB") else self.values / ref
        return self._new(out, self.quantity.relative(), reference=str(at or "max"))

    def mirror(self, dim: str = "angle") -> "Data":
        """The data mirrored about 0 along `dim` (≥ 0): the values at −x are those at x, e.g. the directivity of an
        axisymmetric result on both sides of the axis (−θ … θ)."""
        a = np.asarray(self.coords[dim], float)
        if a.min() < 0:
            raise ValueError(f"{dim!r} has negative values already: nothing to mirror")
        ax = self._axis(dim)
        side = np.flip(np.compress(a > 0, self.values, axis=ax), axis=ax)
        coords = {**self.coords, dim: np.concatenate([-a[a > 0][::-1], a])}
        return Data(np.concatenate([side, self.values], axis=ax), coords, self.quantity, self.label,
                    {**self.meta, "mirrored": f"{dim} → −{dim} (axisymmetric)"})

    def _jw(self):
        if "f" not in self.coords:
            raise ValueError("velocity() / acceleration() of harmonic data need a frequency dimension 'f'")
        shape = [1] * self.ndim
        shape[self._axis("f")] = -1
        return (2j * np.pi * self.coords["f"]).reshape(shape)

    def _vector_quantity(self, letter):
        n = self.quantity.name
        if n[:1] in "uva" and (len(n) == 1 or n[1] == "_"):
            return as_quantity(letter + n[1:])
        return self.quantity

    def _dt(self, values):
        """The time derivative along "t" (second-order differences)."""
        return np.gradient(values, np.asarray(self.coords["t"], float), axis=self._axis("t"))

    def velocity(self) -> "Data":
        """The velocity of a displacement: jω u (harmonic, over "f"), or du/dt (a transient, over "t")."""
        if "f" not in self.coords and "t" in self.coords:
            return self._new(self._dt(self.values), self._vector_quantity("v"))
        return self._new(self._jw() * self.values, self._vector_quantity("v"))

    def acceleration(self) -> "Data":
        """The acceleration of a displacement: −ω² u (harmonic, over "f"), or d²u/dt² (a transient, over "t")."""
        if "f" not in self.coords and "t" in self.coords:
            return self._new(self._dt(self._dt(self.values)), self._vector_quantity("a"))
        return self._new(self._jw() ** 2 * self.values, self._vector_quantity("a"))

    def __neg__(self):
        return self._new(-self.values)

    def _binary(self, other, op, quantity=None):
        o = other.values if isinstance(other, Data) else np.asarray(other)
        return self._new(op(self.values, o), quantity)

    def __mul__(self, o):
        return self._binary(o, np.multiply)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self._binary(o, np.divide)

    def __rtruediv__(self, o):
        return self._new(np.asarray(o) / self.values)

    def __add__(self, o):
        return self._binary(o, np.add)

    __radd__ = __add__

    def __sub__(self, o):
        return self._binary(o, np.subtract)

    def __rsub__(self, o):
        return self._new(np.asarray(o) - self.values)

    def rename(self, quantity=None, label=None) -> "Data":
        """The same values with another quantity (name or Quantity) and / or legend label."""
        return Data(self.values, self.coords, self.quantity if quantity is None else quantity,
                    self.label if label is None else label, self.meta)

    # ── signal processing ──────────────────────────────────────────────────
    def spectrum(self, start: float | None = None, window: str | None = "hann") -> "Data":
        """
        Single-sided amplitude spectrum of time data (dimension "t"), from t ≥ start (default: the
        last three quarters). window="hann" (amplitude-corrected) or None (rectangular: exact
        amplitudes at frequencies on the FFT grid). Complex amplitudes over "f".
        """
        if self.dims[0] != "t":
            raise ValueError("spectrum() needs time data (first dimension 't')")
        t = self.coords["t"]
        i0 = int(np.searchsorted(t, start)) if start is not None else len(t) // 4
        x = np.real(self.values[i0:])
        n = len(x)
        w = np.hanning(n) if window == "hann" else np.ones(n)
        X = np.fft.rfft(x * (w[:, None] if x.ndim > 1 else w), axis=0) * 2.0 / (n * w.mean())
        f = np.fft.rfftfreq(n, d=float(t[1] - t[0]))
        coords = {"f": f, **{k: v for k, v in self.coords.items() if k != "t"}}
        return Data(X, coords, self.quantity, self.label, {**self.meta, "window": window or "rectangular"})

    def impulse_response(self, fs: float | None = None, df: float | None = None, taper: bool = True) -> "Data":
        """
        Impulse response (dimension "t") of a one-sided frequency response (dimension "f"; other dimensions: one
        response each): modulus and unwrapped phase interpolated on a uniform grid 0…fs/2 (fs: twice the highest
        frequency; resolution df: the lowest computed frequency, i.e. a window 1/df), zero outside the computed band,
        raised-cosine tapers at the band edges, inverse real FFT.
        """
        from scipy.interpolate import interp1d
        if "f" not in self.dims:
            raise ValueError("impulse_response() needs frequency data (a dimension 'f')")
        ax = self._axis("f")
        H = np.moveaxis(np.asarray(self.values, complex), ax, 0)
        rest = H.shape[1:]
        H = H.reshape(len(H), -1)
        f = np.asarray(self.coords["f"], float)
        order = np.argsort(f)
        f, H = f[order], H[order]
        fs = 2.0 * f[-1] if fs is None else float(fs)
        if df is None:
            df = f[0] if f[0] > 0 else (f[-1] - f[0]) / max(len(f) - 1, 1)
        n_fft = int(2 ** np.ceil(np.log2(max(fs / max(float(df), 1e-12), 256))))
        fu = np.fft.rfftfreq(n_fft, d=1.0 / fs)
        band = (fu >= f[0]) & (fu <= f[-1])
        mag = interp1d(f, np.abs(H), axis=0, bounds_error=False, fill_value=0.0)(fu[band])
        ph = interp1d(f, np.unwrap(np.angle(H), axis=0), axis=0, bounds_error=False,
                      fill_value="extrapolate")(fu[band])
        Hu = np.zeros((len(fu), H.shape[1]), complex)
        Hu[band] = mag * np.exp(1j * ph)
        if taper and band.any():
            idx = np.flatnonzero(band)
            e = max(1, idx.size // 20)
            edge = 0.5 * (1.0 - np.cos(np.pi * np.arange(e) / e))
            Hu[idx[:e]] *= edge[:, None]
            Hu[idx[-e:]] *= edge[::-1][:, None]
        h = np.fft.irfft(Hu, n=n_fft, axis=0).reshape((n_fft,) + rest)
        q = Quantity(f"h_{self.quantity.name}", f"Impulse response ({self.quantity.label.lower()})", "h",
                     f"{self.quantity.unit}/s" if self.quantity.unit else "")
        coords = {"t": np.arange(n_fft) / fs, **{k: v for k, v in self.coords.items() if k != "f"}}
        return Data(h, coords, q, self.label, {**self.meta, "fs": fs, "df": float(df)})

    # ── export ─────────────────────────────────────────────────────────────
    def _columns(self, parts: str = "re/im"):
        """(names, 2D array) of a table: first coordinate, then the values (complex: as `parts` says)."""
        x = self.x
        vals = self.values.reshape(len(x), -1) if self.ndim else self.values.reshape(1, 1)
        if self.ndim > 1:
            other = list(self.coords)[1]
            tails = [f" {other}={c:.6g}" if np.asarray(c).dtype.kind in "fiu" else f" {other}={c}"
                     for c in self.coords[other]]
        else:
            tails = [""]
        split = self._split(vals, parts)
        names = [f"{self.quantity.column()}{t}{suffix}" if column is None else f"{column}{t}"
                 for t in tails for suffix, column, _ in split]
        vals = np.stack([a for _, _, a in split], axis=2).reshape(len(x), -1) if len(split) > 1 else split[0][2]
        extra = self._entries(list(self.coords)[0]) if self.ndim else {}
        if extra:                                                     # (a mode: its frequency, ζ, Q first)
            names = list(extra) + names
            vals = np.column_stack([*extra.values(), vals])
        return [as_quantity(list(self.coords)[0]).column()] + names, x, vals

    def to_pandas(self):
        """pandas object: Series (1D, indexed by the coordinate) or DataFrame (2D: one column per value of the second coordinate)."""
        import pandas as pd
        dims = list(self.coords)
        idx = pd.Index(self.coords[dims[0]], name=as_quantity(dims[0]).column())
        if self.ndim == 1:
            return pd.Series(self.values, index=idx, name=self.quantity.column())
        if self.ndim == 2:
            cols = pd.Index(self.coords[dims[1]], name=as_quantity(dims[1]).column())
            return pd.DataFrame(self.values, index=idx, columns=cols)
        raise ValueError("to_pandas() takes 1D or 2D data (use .sel() first)")

    def to_xarray(self):
        """xarray.DataArray (needs xarray)."""
        import xarray as xr
        return xr.DataArray(self.values, coords=self.coords, dims=self.dims, name=self.quantity.name,
                            attrs=dict(units=self.quantity.unit, long_name=self.quantity.label, **self._header()))

    def _header(self) -> dict:
        return {"quantity": self.quantity.name, "label": self.quantity.label, "unit": self.quantity.unit,
                **{k: str(v) for k, v in self.meta.items() if k not in ("positions", "positions_dims", "entries")}}

    def _split(self, v, parts: str = "re/im"):
        """[(column suffix or None, column name or None, real values)] of values as written: real ones as they are;
        complex ones as PARTS says — re/im (" re", " im" after the column), abs/phase or db/phase (their own
        columns: |u| [m], phase u [°]; the dB of a pressure is its SPL, re 20 µPa RMS)."""
        if parts not in PARTS:
            raise ValueError(f"complex values written as one of {PARTS}, got {parts!r}")
        if not np.iscomplexobj(v):
            return [(None, None, v)]
        if parts == "re/im":
            return [(" re", None, v.real), (" im", None, v.imag)]
        q = self.quantity
        if parts == "abs/phase":
            first = (None, q.part("abs").column(), np.abs(v))
        elif q.unit == "Pa":
            first = (None, as_quantity("spl").column(), spl(v))
        else:
            with np.errstate(divide="ignore"):
                first = (None, q.part("db").column(), 20 * np.log10(np.abs(v)))   # (an exact zero: −inf)
        return [first, (None, q.part("phase_deg").column(), np.rad2deg(np.angle(v)))]

    def _positions(self):
        """(the place's dimensions, their points (n, 2 | 3)) when meta["positions"] gives the coordinates of the
        points of the place (one per value of those dimensions, in C order), else (None, None)."""
        pos = self.meta.get("positions")
        if pos is None:
            return None, None
        dims = list(self.meta.get("positions_dims") or [d for d in self.coords if d in ("node", "s", "point")][:1])
        if not dims or any(d not in self.coords for d in dims) or \
                int(np.prod([len(self.coords[d]) for d in dims])) != len(pos):
            return None, None
        return dims, np.asarray(pos, float)

    def _entries(self, dim: str) -> dict:
        """The columns that go with each value of a coordinate (meta["entries"] = {"dim": …, columns}: a mode's
        frequency, damping ratio and Q), when they match it."""
        e = self.meta.get("entries") or {}
        if e.get("dim") != dim:
            return {}
        cols = {k: np.asarray(v) for k, v in e.items() if k != "dim"}
        return cols if all(len(v) == len(self.coords[dim]) for v in cols.values()) else {}

    def to_csv(self, path, layout: str = "columns", parts: str = "re/im"):
        """
        Text table: '#' header lines (quantity, unit, source…), a line of column names, then one
        row per value of the first coordinate (2D data: one column per value of the second;
        complex values: re and im columns). Read with numpy.loadtxt, pandas.read_csv(comment="#"),
        MATLAB readmatrix / readtable, Excel. layout="rows": one row per value of every coordinate (an entry and a
        node: f, node, x, y, z, value — the places' coordinates when meta["positions"] has them; "columns": the
        coordinates of each column's point in header lines, "x [m]: …"). parts: complex values as "re/im",
        "abs/phase" (modulus, phase [°]) or "db/phase" (dB — a pressure's SPL —, phase [°]).
        """
        if layout not in ("columns", "rows"):
            raise ValueError(f"to_csv: layout 'columns' or 'rows', got {layout!r}")
        names, x, vals = self._rows(parts) if layout == "rows" else self._columns(parts)
        head = "\n".join(f"{k}: {v}" for k, v in self._header().items())
        pdims, P = self._positions()
        if layout == "columns" and P is not None and self.ndim == 2 and pdims == [list(self.coords)[1]]:
            lead = len(self._entries(list(self.coords)[0]))             # (a mode's f, ζ, Q columns first)
            per = (vals.shape[1] - lead) // len(P)                       # (each point's columns: re, im …)
            for k, axis in enumerate(("x", "y", "z") if P.shape[1] == 3 else ("r", "z")):
                head += f"\n{axis} [m] of each column: " + ",".join([""] * (1 + lead) + [
                    f"{c:.10g}" for c in np.repeat(P[:, k], per)])

        def write(tmp):
            np.savetxt(tmp, np.column_stack([x, vals]), delimiter=",", fmt="%.10g",
                       header=head + "\n" + ",".join(names), comments="# ")
        return write_atomic(path, write)

    def _rows(self, parts: str = "re/im"):
        """(names, first column, other columns) of the "rows" layout: every coordinate a column (after the place's
        dimensions, the coordinates of its point), then the values (complex: as `parts` says)."""
        dims = list(self.coords)
        grids = np.meshgrid(*[np.arange(len(self.coords[d])) for d in dims], indexing="ij")
        idx = [g.ravel() for g in grids]
        names, cols = [], []
        pdims, P = self._positions()
        for d, i in zip(dims, idx):
            c = self.coords[d]
            names.append(as_quantity(d).column())
            cols.append(c[i] if c.dtype.kind in "fiuc" else i)
            for k, v in self._entries(d).items():                     # (a mode: its frequency, ζ, Q)
                names.append(k)
                cols.append(v[i])
            if P is not None and d == pdims[-1]:                      # the point of the place: its coordinates
                at = np.ravel_multi_index([idx[dims.index(e)] for e in pdims], [len(self.coords[e]) for e in pdims])
                for k, axis in enumerate(("x", "y", "z") if P.shape[1] == 3 else ("r", "z")):
                    names.append(f"{axis} [m]")
                    cols.append(P[at, k])
        for suffix, column, a in self._split(self.values.ravel(), parts):
            names.append(column if column is not None else f"{self.quantity.column()}{suffix or ''}")
            cols.append(a)
        return names, cols[0], np.column_stack(cols[1:])

    def to_mat(self, path, parts: str = "re/im"):
        """MATLAB / Octave .mat file: the values (complex kept; parts "abs/phase" or "db/phase": two real variables
        instead, <name>_abs or <name>_dB, and <name>_phase_deg), one variable per coordinate (a place's points:
        "x", "y", "z" or "r", "z"), the units."""
        from scipy.io import savemat
        q = mat_name(self.quantity.name)
        split = self._split(self.values, parts) if parts != "re/im" else [(None, None, self.values)]
        d = {q: self.values} if len(split) == 1 else \
            {f"{q}_{'abs' if parts == 'abs/phase' else 'dB'}": split[0][2], f"{q}_phase_deg": split[1][2]}
        pdims, P = self._positions()
        if P is not None:
            for k, axis in enumerate(("x", "y", "z") if P.shape[1] == 3 else ("r", "z")):
                d[axis] = P[:, k].reshape([len(self.coords[e]) for e in pdims])
        for k, c in self.coords.items():
            d[mat_name(k)] = c if c.dtype.kind in "fiuc" else c.astype(str)
            for name, v in self._entries(k).items():                  # (a mode: its frequency, ζ, Q)
                d[mat_name(name)] = v
        d["info"] = self._header() | {"dims": ",".join(self.dims)}
        return write_atomic(path, lambda tmp: savemat(tmp, d))

    def to_npz(self, path):
        """NumPy .npz: values, one array per coordinate, header (JSON)."""
        arrays = {"values": self.values, **{f"coord_{k}": c for k, c in self.coords.items()}}
        arrays["header"] = np.array(json.dumps(self._header() | {"dims": list(self.dims)}))
        return write_atomic(path, lambda tmp: np.savez(tmp, **arrays))

    def to_netcdf(self, path):
        """netCDF file (read by xarray, MATLAB ncread, ParaView …; loudpy.results.netcdf); lp.load_data reads it back."""
        from loudpy.results.netcdf import write_data
        return write_data(self, path)

    def export(self, path):
        """Write by extension (lp.export): .nc (netCDF), .csv / .txt (text table), .mat (MATLAB), .npz (NumPy)."""
        from loudpy.results.exporters import export
        return export(self, path)

    # ── plot ───────────────────────────────────────────────────────────────
    def plot(self, ax=None, kind: str | None = None, **kwargs):
        """
        Draw in the loudpy style (labels and units from the quantity); returns the axes.
        kind: "line" (default for 1D, and 2D with ≤ 12 columns: one line per column), "map"
        (2D: colour map over both coordinates), "polar" (over "angle"). See loudpy.plot.
        """
        from loudpy import plot
        return plot.data(self, ax=ax, kind=kind, **kwargs)


# ════════════════════════════════════════════════════════════════════════════
#  Field: values on a mesh at one entry
# ════════════════════════════════════════════════════════════════════════════
class Field:
    """
    One field at one entry: `values` (n_nodes,) or (n_nodes, n_components) on `mesh`, at
    `coordinate` (a frequency, a time or a mode frequency; `coord` names it).
    Vector fields (u, v, a) have the components r, z (and theta for azimuthal orders m ≥ 1).
    """

    def __init__(self, name: str, mesh, values, coordinate: float, coord: str = "f", extra: dict | None = None,
                 quantity=None, meta: dict | None = None):
        self.name = name
        self.mesh = mesh
        self.values = np.asarray(values)
        self.coordinate = float(coordinate)
        self.coord = coord
        self.extra = dict(extra or {})
        self.quantity: Quantity = as_quantity(quantity or name)
        self.meta = dict(meta or {})

    def __repr__(self):
        comp = f", {self.values.shape[1]} components" if self.values.ndim > 1 else ""
        unit = as_quantity(self.coord).unit
        return (f"Field({self.quantity.column()} at {self.coord} = {self.coordinate:.5g}{' ' + unit if unit else ''}, "
                f"{self.mesh.n_nodes} nodes{comp})")

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)

    @property
    def is_vector(self) -> bool:
        """True for a vector field (values (n, components))."""
        return self.values.ndim > 1

    def with_values(self, values, quantity, **meta) -> "Field":
        """The same mesh, coordinate and metadata with other nodal values and quantity (a derived scalar or
        component; meta updates the metadata)."""
        return Field(self.name, self.mesh, values, self.coordinate, self.coord, self.extra, quantity,
                     {**self.meta, **meta})

    # ── scalar views ───────────────────────────────────────────────────────
    def component(self, c: str) -> "Field":
        """One component: "r", "z" or "theta" of a vector field ("x", "y", "z" on a 3D mesh); "rr", "zz", "rz", "tt"
        of strain / stress."""
        if not self.is_vector:
            raise ValueError(f"{self.name} is a scalar field")
        names = list(self.meta.get("components") or (("x", "y", "z") if self.mesh.dim == 3 and self.values.shape[1] == 3
                                                     else ("r", "z", "theta")))
        if c not in names or names.index(c) >= self.values.shape[1]:
            raise ValueError(f"{self.name} has no {c!r} component (components: {names[:self.values.shape[1]]})")
        return self.with_values(self.values[:, names.index(c)], f"{self.name}_{c}")

    def magnitude(self) -> "Field":
        """Modulus per node (Euclidean norm of the component moduli for a vector field)."""
        v = np.abs(self.values)
        return self.with_values(v if v.ndim == 1 else np.linalg.norm(v, axis=1), self.quantity.part("abs"))

    def spl(self, rms: bool = True) -> "Field":
        """Sound pressure level [dB re 20 µPa] of a pressure field."""
        return self.with_values(spl(self.values, rms), "spl")

    @property
    def real(self) -> "Field":
        """Real part."""
        return self.with_values(np.real(self.values), self.quantity.part("real"))

    @property
    def imag(self) -> "Field":
        """Imaginary part."""
        return self.with_values(np.imag(self.values), self.quantity.part("imag"))

    def phase(self, deg: bool = False) -> "Field":
        """Phase [rad, or degrees with deg=True]; for a vector field, of its largest component at each node."""
        v = self.values if not self.is_vector else self.values[np.arange(len(self.values)),
                                                                np.argmax(np.abs(self.values), axis=1)]
        ph = np.angle(v)
        return self.with_values(np.rad2deg(ph) if deg else ph, self.quantity.part("phase_deg" if deg else "phase"))

    def at_phase(self, phi: float) -> "Field":
        """Instantaneous real field Re(value · e^{iφ}) of a harmonic amplitude (φ [rad])."""
        return self.with_values(np.real(self.values * np.exp(1j * phi)), self.quantity.part("real"), phase=phi)

    # ── where ──────────────────────────────────────────────────────────────
    def restrict(self, region) -> "Field":
        """The field on the mesh groups selected by `region`: a label ("surround"; naming rules) or a selector
        of domains (lp.Group, lp.Box, lp.Near and their combinations, evaluated on this field's mesh)."""
        from loudpy.geometry.mesh import Mesh
        from loudpy.geometry.naming import matches
        if isinstance(region, str):
            names = [n for n in self.mesh.groups if matches(region, n)]
        else:
            from loudpy.geometry.selectors import Domains, as_selector
            sel = as_selector(region).domains(Domains.from_mesh(self.mesh))
            names = [n for n in self.mesh.groups if n in sel]
            region = repr(as_selector(region))
        if not names:
            raise SelectionError(f"no mesh group selected by {region!r} (groups: {list(self.mesh.groups)})")
        tags = np.unique(np.concatenate([self.mesh.groups[n].cells.ravel() for n in names]))
        rows = self.mesh.rows_of(tags)
        sub = Mesh(tags, self.mesh.coords[rows], {n: self.mesh.groups[n] for n in names}, self.mesh.path)
        return Field(self.name, sub, self.values[rows], self.coordinate, self.coord, self.extra, self.quantity,
                     {**self.meta, "region": region})

    def at_nodes(self, tags) -> tuple[np.ndarray, np.ndarray]:
        """(coords, values) at the node tags present on this field's mesh (e.g. res.boundary(...))."""
        rows = self.mesh.rows_of(np.asarray(tags), missing="ignore")       # a boundary may span other meshes
        rows = rows[rows >= 0]
        return self.mesh.coords[rows], self.values[rows]

    def at(self, at) -> "Data | complex":
        """Values at a point (a number or a vector) or along a selection (lp.Line, lp.Arc, …): Data."""
        from loudpy.results.selection import as_selection
        sel = as_selection(at)
        W = self.mesh.interpolation(sel.points(self.mesh.dim))
        v = W @ self.values
        if sel.dim is None:
            return v[0]
        coords = {sel.dim: sel.coord}
        if v.ndim > 1:
            coords["component"] = np.array(list(self.meta.get("components") or ("r", "z", "theta"))[:v.shape[1]])
        meta = {k: v_ for k, v_ in self.meta.items() if k != "components"}
        return Data(v, coords, self.quantity, meta={**meta, self.coord: self.coordinate, "at": sel.describe()})

    def revolve(self, order: int | None = None, **kwargs):
        """3D surface (pyvista) of an axisymmetric displacement: see loudpy.results.surfaces.revolve.
        order: azimuthal order m (default: the field's own, 0 for axisymmetric results)."""
        from loudpy.results.surfaces import revolve
        m = self.meta.get("order", 0) if order is None else order
        return revolve(self, m, **kwargs)

    def view(self, show: str | None = None, cut=None, camera=None, **kwargs):
        """
        A 3D view (lp.plot.View3D) of the field, to save (.png .pdf .html .glb .gltf .vtm) or turn (.interactive()):
        a 3D field: its domain surface coloured (SPL for a pressure), cut by a plane cut=(normal, origin);
        a 2D axisymmetric displacement: the structure revolved (sweep= [rad], deformation=) and deformed, |u|.
        camera: (position, focus, up[, view angle]). Field.plot() draws the same into matplotlib axes.
        """
        from loudpy.plot.view3d import field_view
        return field_view(self, show=show, cut=cut, camera=camera, **kwargs)

    # ── export ─────────────────────────────────────────────────────────────
    def table(self) -> dict:
        """The field as columns: the node coordinates, then its values (re / im for complex; one column per
        component)."""
        names = ["r", "z"] if self.mesh.dim == 2 else ["x", "y", "z"]
        cols = {n: self.mesh.coords[:, i] for i, n in enumerate(names)}
        v = self.values
        names = list(self.meta.get("components") or ("r", "z", "theta"))
        comps = [""] if v.ndim == 1 else [f"_{c}" for c in names[:v.shape[1]]]
        for j, c in enumerate(comps):
            vj = v if v.ndim == 1 else v[:, j]
            if np.iscomplexobj(vj):
                cols[f"{self.name}{c}_re"], cols[f"{self.name}{c}_im"] = vj.real, vj.imag
            else:
                cols[f"{self.quantity.name}{c}"] = vj
        return cols

    def to_pandas(self):
        """DataFrame: one row per node (node tag index), columns r, z (x, y, z) and the values."""
        import pandas as pd
        return pd.DataFrame(self.table(), index=pd.Index(self.mesh.node_tags, name="node"))

    def to_pyvista(self):
        """pyvista mesh (linear sub-cells through the mid-side nodes) with the values as point data."""
        import pyvista as pv
        mesh = self.mesh
        if mesh.dim == 2:
            tri = mesh.triangles(refine=True)
            pts = np.column_stack([mesh.coords, np.zeros(mesh.n_nodes)])
            grid = pv.PolyData(pts, np.hstack([np.full((len(tri), 1), 3), tri]).ravel())
        else:
            from loudpy.plot.view3d import tet_grid
            grid = tet_grid(mesh)
        for k, v in self.table().items():
            if k not in ("r", "z", "x", "y"):
                grid.point_data[k] = v
        return grid

    def header(self) -> dict:
        """What the field is, for a file's header: its name, quantity, unit, coordinate and metadata."""
        return {"field": self.name, "quantity": self.quantity.label, "unit": self.quantity.unit,
                self.coord: self.coordinate, **{k: str(v) for k, v in self.meta.items()}}

    def export(self, path):
        """Write by extension (lp.export: .vtu / .vtk ParaView, .html viewer, .csv node table, .mat, .npz, and an
        animation .gif / .mp4 for a harmonic field)."""
        from loudpy.results.exporters import export
        return export(self, path)

    # ── plot ───────────────────────────────────────────────────────────────
    def plot(self, show: str | None = None, ax=None, **kwargs):
        """
        Colour map on the mesh (2D: r–z section; 3D: rendered view); returns the axes.
        show: what to colour — "spl" (default for a pressure), "abs" (default otherwise), "real",
        "imag", "phase", or a component "r", "z", "theta". Keywords: see loudpy.plot.field.
        """
        from loudpy import plot
        return plot.field(self, show=show, ax=ax, **kwargs)


def load_data(path) -> Data:
    """An lp.Data back from a file written by Data.export: .nc (netCDF) or .npz."""
    p = Path(path)
    if p.suffix.lower() in (".nc", ".cdf", ".netcdf"):
        from loudpy.results.netcdf import read_data
        return read_data(p)
    if p.suffix.lower() == ".npz":
        z = np.load(p, allow_pickle=False)
        head = json.loads(str(z["header"]))
        coords = {k: z[f"coord_{k}"] for k in head["dims"]}
        return Data(z["values"], coords, head.get("quantity", "value"))
    raise ValueError(f"lp.load_data reads .nc and .npz files, not {p.suffix!r}")
