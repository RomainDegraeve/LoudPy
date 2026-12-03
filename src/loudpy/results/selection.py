"""
Where to evaluate a result (like the cut points and cut lines of commercial FE software): every `at=` argument takes
a point, several points or one of these selections.

    (0.0, 0.3)                          one point (r, z) in 2D, (x, y, z) in 3D
    lp.Points([(0, .3), (.1, .3)])      several points: a "point" dimension
    lp.Polar(0.3, 30)                   at 0.3 m from the origin, 30° from the axis (2D: r = R sin θ, z = R cos θ)
    lp.Arc(0.3, range(0, 91, 2))        the same for several angles: an "angle" dimension [°]
    lp.Line((0, 0.05), (0, 0.5), n=100) points along a segment: an "s" dimension (distance [m])
    lp.On("coil1"), lp.On("cone", reduce="mean")   a named boundary or region (loudpy.results.places)
    lp.Plane(origin, u, v, n=(60, 60))  a grid on a plane: a cut through a 3D scene, a rectangle in 2D (two
                                        dimensions; NaN outside the mesh)

3D: Polar / Arc take center=(x, y, z), the axis (direction of 0°) and the plane of the angles:
    lp.Arc(1.0, range(-180, 181, 5), center=(0.1, 0.3, 0.03), axis="z", toward="x")
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}

type Vector = Sequence[float] | np.ndarray      # a point or a direction: (r, z) in 2D, (x, y, z) in 3D
type Direction = str | Vector                   # an axis by name ("x", "y", "z") or a vector


def _direction(a: Direction) -> np.ndarray:
    """A direction as a vector (an axis name: its unit vector)."""
    return np.asarray(_AXES.get(a, a) if isinstance(a, str) else a, float)


class Selection:
    """Points with an optional dimension: `points` (n, d), `dim` (None for one point), `coord` (n,)."""
    dim: str | None = None

    def points(self, d: int) -> np.ndarray:
        """The evaluation points in d dimensions (n, d)."""
        raise NotImplementedError

    @property
    def coord(self) -> np.ndarray | None:
        """Values of the coordinate along the selection (angles, distances, labels), or None for one point."""
        return None

    def describe(self) -> str:
        """Short text of the selection (for titles and metadata)."""
        return repr(self)

    @property
    def along(self) -> list[str]:
        """The dimensions values at the selection run along: none at one point (or on a part reduced), its one
        dimension (a line's "s", an arc's "angle"), a plane's two."""
        return [self.dim] if self.dim is not None else []


class Point(Selection):
    """One point: (r, z) in 2D, (x, y, z) in 3D."""

    def __init__(self, *xyz: ArrayLike) -> None:
        self.xyz = np.asarray(xyz[0] if len(xyz) == 1 else xyz, float).ravel()

    def points(self, d: int) -> np.ndarray:
        return self.xyz[None, :d] if len(self.xyz) >= d else np.r_[self.xyz, np.zeros(d - len(self.xyz))][None]

    def describe(self) -> str:
        return "(" + ", ".join(f"{v:g}" for v in self.xyz) + ") m"

    def __repr__(self) -> str:
        return f"Point{tuple(float(v) for v in self.xyz)}"


class Points(Selection):
    """Several points; labels name them along the "point" dimension (default: their coordinates). outside: a point
    in no cell of the mesh takes the nearest node's value ("nearest") or NaN ("nan")."""
    dim = "point"
    outside = "nearest"

    def __init__(self, points: Sequence[Vector] | np.ndarray, labels: Sequence[str] | np.ndarray | None = None) -> None:
        self.xyz = np.atleast_2d(np.asarray(points, float))
        self.labels = np.asarray(labels if labels is not None else
                                 ["(" + ", ".join(f"{v:g}" for v in p) + ")" for p in self.xyz])

    def points(self, d: int) -> np.ndarray:
        return self.xyz[:, :d]

    @property
    def coord(self) -> np.ndarray:
        return self.labels

    def describe(self) -> str:
        return f"{len(self.xyz)} points"

    def __repr__(self) -> str:
        return f"Points({len(self.xyz)})"


class Arc(Selection):
    """
    Points at `radius` from `center`, at `angles` [°] from the axis.
    2D (axisymmetric, r–z): the axis is z, θ toward +r:  (r, z) = center + R (sin θ, cos θ).
    3D: `axis` (0°) and `toward` (+90°) set the plane: "x", "y", "z" or vectors.
    """
    dim: str | None = "angle"                                         # (lp.Polar at one angle: None)

    def __init__(self, radius: float, angles: ArrayLike, center: Vector | None = None, axis: Direction = "z",
                 toward: Direction = "x") -> None:
        self.radius = float(radius)
        self.angles = np.atleast_1d(np.asarray(angles, float))
        self.center = None if center is None else np.asarray(center, float)
        self.axis, self.toward = axis, toward

    def points(self, d: int) -> np.ndarray:
        th = np.deg2rad(self.angles)
        if d == 2:
            c = np.zeros(2) if self.center is None else self.center[:2]
            return c + self.radius * np.column_stack([np.sin(th), np.cos(th)])
        e0, e1 = _direction(self.axis), _direction(self.toward)
        e0, e1 = e0 / np.linalg.norm(e0), e1 / np.linalg.norm(e1)
        c = np.zeros(3) if self.center is None else self.center
        return c + self.radius * (np.cos(th)[:, None] * e0 + np.sin(th)[:, None] * e1)

    @property
    def coord(self) -> np.ndarray | None:
        return self.angles

    def describe(self) -> str:
        return f"R = {self.radius:g} m"

    def __repr__(self) -> str:
        return f"Arc(R={self.radius:g}, {len(self.angles)} angles {self.angles.min():g}–{self.angles.max():g}°)"


class Polar(Arc):
    """One point (one angle) or an arc (several angles) at `radius` from the centre; see Arc."""

    def __init__(self, radius: float, angle: ArrayLike, center: Vector | None = None, axis: Direction = "z",
                 toward: Direction = "x") -> None:
        super().__init__(radius, angle, center, axis, toward)
        self.single = np.ndim(angle) == 0
        if self.single:
            self.dim = None

    @property
    def coord(self) -> np.ndarray | None:
        return None if self.single else self.angles

    def describe(self) -> str:
        return f"R = {self.radius:g} m, θ = {self.angles[0]:g}°" if self.single else super().describe()


class Line(Selection):
    """n points from `start` to `end`; dimension "s", the distance from `start` [m]."""
    dim = "s"

    def __init__(self, start: Vector, end: Vector, n: int = 100) -> None:
        self.start, self.end, self.n = np.asarray(start, float), np.asarray(end, float), int(n)

    def points(self, d: int) -> np.ndarray:
        a, b = self.start[:d], self.end[:d]
        return a + np.linspace(0.0, 1.0, self.n)[:, None] * (b - a)

    @property
    def coord(self) -> np.ndarray:
        return np.linspace(0.0, np.linalg.norm(self.end - self.start), self.n)

    def describe(self) -> str:
        return f"line {tuple(self.start)} → {tuple(self.end)}"

    def __repr__(self) -> str:
        return f"Line({tuple(self.start)} → {tuple(self.end)}, n={self.n})"


class Plane(Selection):
    """
    A grid of points on a plane — a cut through a 3D scene, a rectangle of the r–z section in 2D: `origin` (a corner)
    plus i/(nu−1)·u + j/(nv−1)·v. Two dimensions, named after the axes u and v run along ("r", "z" / "x", "y", "z";
    "u", "v" when oblique), their values the distances [m] from the origin. Points outside the mesh give NaN (a
    pressure map stops at the structure), not the nearest node's value.

        lp.Plane((0, 0), (0.2, 0), (0, 0.3), n=(40, 60))                 2D: r 0…0.2 m, z 0…0.3 m
        lp.Plane((0.1, -0.2, -0.3), (0, 0.6, 0), (0, 0, 0.8))            3D: the plane x = 0.1
        lp.Plane.through(center, normal="x", size=(0.6, 0.8), n=60)      3D: centred on a point, across an axis
    """
    outside = "nan"

    def __init__(self, origin: Vector, u: Vector, v: Vector, n: int | Sequence[int] = (60, 60)) -> None:
        self.origin, self.u, self.v = (np.asarray(x, float) for x in (origin, u, v))
        k = np.asarray(n)
        nu, nv = (int(k), int(k)) if k.ndim == 0 else (int(k[0]), int(k[1]))
        if nu < 2 or nv < 2:
            raise ValueError("lp.Plane: n is at least 2 points along each side")
        self.n = (nu, nv)
        self.names = (_axis_name(self.u, "u"), _axis_name(self.v, "v"))
        if self.names[0] == self.names[1]:
            self.names = ("u", "v")
        self.dims = self.names

    @classmethod
    def through(cls, center: Vector, normal: Direction = "x", size: float | Sequence[float] = (1.0, 1.0),
                n: int | Sequence[int] = 60) -> Plane:
        """A plane centred on `center`, across `normal` (an axis name or a vector): its two sides along the
        other axes (the lowest-numbered first), size (along u, along v) [m]."""
        c = np.asarray(center, float)
        nrm = _direction(normal)
        nrm = nrm / np.linalg.norm(nrm)
        others = [np.asarray(_AXES[a]) for a in "xyz" if abs(np.dot(_AXES[a], nrm)) < 0.9]
        e1 = others[0] - np.dot(others[0], nrm) * nrm
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        if np.dot(e2, others[-1]) < 0:
            e2 = -e2
        s = np.asarray(size)
        w, h = (float(s), float(s)) if s.ndim == 0 else (float(s[0]), float(s[1]))
        return cls(c - 0.5 * w * e1 - 0.5 * h * e2, w * e1, h * e2, n)

    def points(self, d: int) -> np.ndarray:
        nu, nv = self.n
        a, b = np.linspace(0.0, 1.0, nu), np.linspace(0.0, 1.0, nv)
        o, u, v = self.origin[:d], self.u[:d], self.v[:d]
        if len(o) < d:
            o, u, v = (np.r_[x, np.zeros(d - len(x))] for x in (o, u, v))
        return (o[None, None, :] + a[:, None, None] * u[None, None, :] + b[None, :, None] * v[None, None, :]
                ).reshape(-1, d)

    @property
    def grid(self) -> dict:
        """The two dimensions and their values (distances from the origin along u and v [m])."""
        return {self.names[0]: np.linspace(0.0, float(np.linalg.norm(self.u)), self.n[0]) + self._start(self.u),
                self.names[1]: np.linspace(0.0, float(np.linalg.norm(self.v)), self.n[1]) + self._start(self.v)}

    def _start(self, e) -> float:
        """Along an axis: the origin's coordinate there (so "z" reads as z); along an oblique side: 0."""
        name = _axis_name(e, "")
        if not name:
            return 0.0
        k = {"r": 0, "x": 0, "y": 1, "z": len(self.origin) - 1}[name]
        return float(self.origin[k]) if np.dot(e, np.eye(len(e))[k]) > 0 else 0.0

    @property
    def coord(self) -> None:
        return None

    @property
    def along(self) -> list[str]:
        return list(self.names)

    def describe(self) -> str:
        return f"plane {self.names[0]}–{self.names[1]} ({self.n[0]} × {self.n[1]} points)"

    def __repr__(self) -> str:
        return f"Plane(origin={tuple(self.origin)}, u={tuple(self.u)}, v={tuple(self.v)}, n={self.n})"


def _axis_name(e, default: str) -> str:
    """The axis a vector runs along (2D: "r", "z"; 3D: "x", "y", "z"), or `default`."""
    e = np.asarray(e, float)
    k = np.flatnonzero(np.abs(e) > 1e-12 * max(np.abs(e).max(), 1e-300))
    if len(k) != 1:
        return default
    return ("r", "z")[k[0]] if len(e) == 2 else "xyz"[k[0]]


def positions(sel, d: int) -> dict:
    """The meta of values at a selection's points: their coordinates (meta "positions", (n, d)) and the dimensions
    they run along ("positions_dims": a line's "s", an arc's "angle", the points', a plane's two) — what an export
    writes beside each value (Data.to_csv layout "rows"; "columns": in its header). {} for one point."""
    grid = getattr(sel, "grid", None)
    dims = list(grid) if grid is not None else ([sel.dim] if sel.dim is not None else [])
    if not dims:
        return {}
    return {"positions": np.asarray(sel.points(d), float), "positions_dims": dims}


def shaped(values: np.ndarray, sel, coords: dict) -> np.ndarray:
    """Values at a selection's points (n, n_points[, …]) as its dimensions: a plane's grid (n, nu, nv[, …]) with its
    two coordinates added to `coords`; other selections as they are (their one dimension, or none)."""
    grid = getattr(sel, "grid", None)
    if grid is None:
        if sel.dim is None:
            return values[:, 0]
        coords[sel.dim] = sel.coord
        return values
    coords.update(grid)
    return values.reshape(values.shape[:1] + tuple(sel.n) + values.shape[2:])


class On(Selection):
    """A named part of the model: a boundary ("coil1") or a region ("cone", or a selector of domains) — results there
    for every entry (loudpy.results.places): along the boundary (an "s" dimension, the distance [m]) or over the
    region's nodes (a "node" dimension), or reduced to one value per entry: reduce "mean" / "integral" (over the
    surface or volume of revolution) or "max" (the largest modulus). For res.probe / pressure / spl / displacement
    / velocity / acceleration (axisymmetric results)."""

    def __init__(self, name: str | Sequence[str], reduce: str | None = None,
                 curves: Mapping[str, ArrayLike] | None = None, groups: Mapping[str, Sequence[str]] | None = None
                 ) -> None:
        """name: a part, or several (a list: their union — curves, or domains). 2D, parts the results do not store
        (a curve clicked in the interface, a selection made after the study): curves {name: its segments (m, 2, 2),
        (r, z) pairs — found on each block's mesh}, groups {name: [mesh groups]} (domains)."""
        from loudpy.results.places import REDUCE
        if reduce not in REDUCE:
            raise ValueError(f"lp.On: reduce is one of {REDUCE}, got {reduce!r}")
        self.name, self.reduce = name, reduce
        self.curves = {str(k): np.asarray(v, float).reshape(-1, 2, 2) for k, v in dict(curves or {}).items()}
        self.groups = {str(k): [str(g) for g in v] for k, v in dict(groups or {}).items()}
        self.dim = None if reduce else "s"

    def points(self, d: int) -> np.ndarray:
        raise ValueError(f"{self!r} is a named part, not points: it is for res.probe / pressure / displacement … "
                         f"(not a field's .at or a far field)")

    def describe(self) -> str:
        name = " + ".join(map(str, self.name)) if isinstance(self.name, (list, tuple)) else f"{self.name}"
        return name + (f" ({self.reduce})" if self.reduce else "")

    def __repr__(self) -> str:
        return f"On({self.name!r}" + (f", reduce={self.reduce!r})" if self.reduce else ")")


type At = Selection | Sequence[float] | Sequence[Sequence[float]] | np.ndarray   # where results are read


def as_selection(at: At) -> Selection:
    """A Selection from a point, an (n, d) array of points, or a Selection."""
    if isinstance(at, Selection):
        return at
    a = np.asarray(at, float)
    if a.ndim == 1:
        return Point(a)
    if a.ndim == 2:
        return Points(a)
    raise ValueError(f"cannot evaluate at {at!r}: give a point, an (n, d) array or an lp.Arc / lp.Line / …")
