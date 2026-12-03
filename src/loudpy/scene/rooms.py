"""
Rooms: the closed air around a cabinet, as modes (lp.Scene.room), with the absorption of its walls.

    room = lp.rooms.Box(5.0, 2.5, 4.0, at=(-2.0, -3.0),                  width (x), height (y), depth (z); its corner
                        walls={"default": lp.Absorption(0.05),              (x, z) of the floor; the floor on y = 0
                               "floor": lp.Absorption({125: 0.02, 250: 0.03, 500: 0.05, 1000: 0.1}),
                               "ceiling": lp.Absorption(0.6)})
    scene = lp.Scene(box, [hp.place("main", at=(0.1, 0.2))]).cavity().room(room, f_max=300)

The room's walls are named "floor", "ceiling", "left" (x min), "right" (x max), "back" (z min) and "front" (z max:
the side the drivers face when they look along +z); "default" covers the walls not named. A wall not covered is
rigid. lp.rooms.Step reads a room of your CAD file (its closed air volume, furniture as obstacles), its faces by
index.

How it is solved (lp.Scene.room): the room's rigid-wall modes ψ_n (P2 FE, computed once, up to modes_to × f_max),
coupled to the drivers' modes like the cavity of a cabinet, and the walls' absorption as their admittance projected
on the modes: (κ_n² − k²) P_n + i k Σ_m A_nm(f) P_m = sources, A_nm = Σ_walls β_w(f) ∫_wall ψ_n ψ_m dS. Good from
the lowest room mode to about 2–3 × the room's Schroeder frequency (2000 √(T60 / V)); above, the room is a
statistical (diffuse) field.

Absorption: α the random-incidence absorption coefficient (a number, or {frequency [Hz]: α} per band, interpolated in
log f), read as a locally reacting wall of real normal impedance (Paris' formula inverted, α ≤ 0.95); or its
normalised impedance z = Z / (ρc) (a number, complex allowed, or {f: z}). β = 1 / z.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from loudpy.errors import ModelError

if TYPE_CHECKING:
    from loudpy.geometry.gmsh_session import Occ

ROOM_WALLS = ("floor", "ceiling", "left", "right", "back", "front")
ALPHA_MAX = 0.95                     # the largest random-incidence α of a locally reacting wall of real impedance


def paris(z: ArrayLike) -> np.ndarray:
    """Random-incidence absorption coefficient of a locally reacting wall of real normalised impedance z (Paris)."""
    z = np.asarray(z, float)
    return 8.0 / z * (1.0 + 1.0 / (1.0 + z) - 2.0 / z * np.log1p(z))


def impedance_of(alpha: float) -> float:
    """The real normalised impedance z ≥ 1.567 (the hard side) whose random-incidence absorption is alpha."""
    a = float(alpha)
    if not 0.0 <= a <= ALPHA_MAX:
        raise ModelError(f"lp.Absorption: alpha is 0 … {ALPHA_MAX} for a locally reacting wall, got {alpha!r}")
    if a == 0.0:
        return np.inf
    lo, hi = 1.5675, 1e9                                          # paris(lo) ≈ 0.951, decreasing beyond
    for _ in range(200):                                          # bisection in log z
        mid = np.sqrt(lo * hi)
        if paris(mid) > a:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def _table(v) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies, values) of a number or a {f: value} table (sorted by frequency)."""
    if isinstance(v, dict):
        if not v:
            raise ModelError("lp.Absorption: an empty table")
        f = np.array(sorted(float(k) for k in v), float)
        vals = np.array([complex(v[k]) for k in sorted(v, key=float)])
        return f, vals
    return np.array([1.0]), np.array([complex(v)])


@dataclass(frozen=True)
class Absorption:
    """How a room's wall absorbs: alpha (random-incidence absorption coefficient: a number, or {f [Hz]: α} per band)
    or impedance (normalised z = Z / ρc: a number, complex allowed, or {f: z}). Module docstring."""
    alpha: object = None
    impedance: object = None

    def __post_init__(self):
        for name in ("alpha", "impedance"):                           # a table's frequencies as numbers
            v = getattr(self, name)
            if isinstance(v, dict):
                object.__setattr__(self, name, {float(k): x for k, x in v.items()})
        if (self.alpha is None) == (self.impedance is None):
            raise ModelError("lp.Absorption: give alpha or impedance (one of them)")
        if self.alpha is not None:
            for a in (self.alpha.values() if isinstance(self.alpha, dict) else [self.alpha]):
                impedance_of(float(a))                            # checks 0 … 0.95
        else:
            for z in (self.impedance.values() if isinstance(self.impedance, dict) else [self.impedance]):
                if not complex(z).real > 0:
                    raise ModelError(f"lp.Absorption: the impedance's real part is > 0 (a passive wall), got {z!r}")

    def beta(self, f: ArrayLike) -> np.ndarray:
        """The wall's normalised admittance β = ρc / Z at the frequencies f [Hz] (interpolated in log f, held beyond
        the table's ends)."""
        f = np.atleast_1d(np.asarray(f, float))
        if self.alpha is not None:
            fa, a = _table(self.alpha)
            alpha = np.interp(np.log(np.maximum(f, 1e-9)), np.log(fa), a.real) if len(fa) > 1 else \
                np.full(len(f), a.real[0])
            return np.array([0.0 if x == 0 else 1.0 / impedance_of(x) for x in alpha], complex)
        fz, z = _table(self.impedance)
        if len(fz) == 1:
            return np.full(len(f), 1.0 / z[0])
        lf = np.log(np.maximum(f, 1e-9))
        zi = np.interp(lf, np.log(fz), z.real) + 1j * np.interp(lf, np.log(fz), z.imag)
        return 1.0 / zi

    def alpha_at(self, f: ArrayLike) -> np.ndarray:
        """The random-incidence absorption coefficient at f (of a real impedance: Paris' formula)."""
        b = self.beta(f)
        return np.array([0.0 if x == 0 else float(paris(1.0 / x.real)) for x in b])

    def describe(self) -> str:
        """In words (the scene tree)."""
        if self.alpha is not None:
            return f"α {self.alpha:g}" if not isinstance(self.alpha, dict) else \
                "α " + ", ".join(f"{float(a):g} @ {float(k):g} Hz" for k, a in sorted(self.alpha.items(),
                                                                                      key=lambda x: float(x[0])))
        return f"z {self.impedance}"


def _walls_check(walls, names, who) -> None:
    for k, v in dict(walls or {}).items():
        if k != "default" and k not in names:
            raise ModelError(f"{who}: no wall {k!r} (walls: {', '.join(map(str, names))}, default)")
        if v is not None and not isinstance(v, Absorption):
            raise ModelError(f"{who}: wall {k!r} takes an lp.Absorption (or None: rigid), got {v!r}")


@dataclass(frozen=True)
class Box:
    """A rectangular room: width (x), height (y), depth (z) [m] inside; `at` (x, z) of its corner at the floor's
    x min, z min (the floor on y = 0, the scene's ground); walls: {wall name or "default": lp.Absorption}."""
    width: float
    height: float
    depth: float
    at: tuple = (0.0, 0.0)
    walls: dict = field(default_factory=dict)

    def __post_init__(self):
        from loudpy.model.parameters import has_references
        object.__setattr__(self, "at", tuple(self.at))
        object.__setattr__(self, "walls", dict(self.walls or {}))
        _walls_check(self.walls, ROOM_WALLS, "lp.rooms.Box")
        if has_references(self):
            return
        for n in ("width", "height", "depth"):
            if not float(getattr(self, n)) > 0:
                raise ModelError(f"lp.rooms.Box: {n} must be > 0 m, got {getattr(self, n)!r}")
        if len(self.at) != 2:
            raise ModelError(f"lp.rooms.Box: at is (x, z) of its corner [m], got {self.at!r}")

    @property
    def lo(self) -> np.ndarray:
        """Its corner of lowest x, y, z [m]."""
        return np.array([float(self.at[0]), 0.0, float(self.at[1])])

    @property
    def hi(self) -> np.ndarray:
        """Its corner of highest x, y, z [m]."""
        return self.lo + np.array([float(self.width), float(self.height), float(self.depth)])

    @property
    def volume(self) -> float:
        """Its air volume [m³]."""
        return float(self.width * self.height * self.depth)

    @property
    def area(self) -> float:
        """Its walls' area [m²]."""
        W, H, D = float(self.width), float(self.height), float(self.depth)
        return 2.0 * (W * H + W * D + H * D)

    def solid(self, occ: Occ) -> tuple[int, list[int], Callable[[int], str | None]]:
        """The room's air in the current gmsh OCC model, its obstacles (none) and wall_of(face tag) → its wall's
        name or None."""
        import gmsh

        def wall_of(tag: int) -> str | None:
            return self.wall_at(np.array(gmsh.model.getBoundingBox(2, tag)).reshape(2, 3))
        return occ.addBox(*self.lo, float(self.width), float(self.height), float(self.depth)), [], wall_of

    def wall_at(self, lo_hi: ArrayLike, tol: float = 1e-6) -> str | None:
        """The wall a face lies on, from its bounding box ((2, 3): lower, upper corner), or None (not a wall)."""
        lo_hi = np.asarray(lo_hi, float)
        for axis, (n_lo, n_hi) in enumerate((("left", "right"), ("floor", "ceiling"), ("back", "front"))):
            if abs(lo_hi[1, axis] - lo_hi[0, axis]) < tol:
                x = lo_hi[0, axis]
                if abs(x - self.lo[axis]) < tol:
                    return n_lo
                if abs(x - self.hi[axis]) < tol:
                    return n_hi
        return None

    def wall_near(self, point: ArrayLike, tol: float | None = None) -> str | None:
        """The wall a point lies on (within tol of it, default 1e-3 of the room's size), or None (a click)."""
        x = np.asarray(point, float)
        tol = tol if tol is not None else 1e-3 * float(np.linalg.norm(self.hi - self.lo))
        d = np.abs(np.r_[x - self.lo, self.hi - x])                    # to x min, y min, z min, x max, y max, z max
        k = int(np.argmin(d))
        names = ("left", "floor", "back", "right", "ceiling", "front")
        return names[k] if d[k] <= tol else None

    def absorption(self, wall: str) -> Absorption | None:
        """A wall's absorption (its own, else "default", else None: rigid)."""
        return self.walls.get(wall, self.walls.get("default"))

    def schroeder(self, t60: float | None = None) -> float:
        """The Schroeder frequency 2000 √(T60 / V) [Hz] (T60: Sabine's at 500 Hz from the walls' α by default)."""
        t = t60 if t60 is not None else self.sabine(500.0)
        return float(2000.0 * np.sqrt(t / self.volume)) if np.isfinite(t) else np.inf

    def sabine(self, f: float) -> float:
        """Sabine's reverberation time 0.161 V / Σ α S at f [s] (inf: rigid walls)."""
        W, H, D = float(self.width), float(self.height), float(self.depth)
        areas = {"floor": W * D, "ceiling": W * D, "left": H * D, "right": H * D, "back": W * H, "front": W * H}
        A = sum(float(a.alpha_at(f)[0]) * s for w, s in areas.items() if (a := self.absorption(w)) is not None)
        return 0.161 * self.volume / A if A > 0 else np.inf

    def modes(self, f_max: float, c: float = 343.0) -> np.ndarray:
        """The rigid-wall modes of the empty room up to f_max [Hz] (exact: c/2 √((l/W)² + (m/H)² + (n/D)²))."""
        W, H, D = float(self.width), float(self.height), float(self.depth)
        nl, nm, nn = (int(2 * f_max * L / c) + 1 for L in (W, H, D))
        l, m, n = np.meshgrid(np.arange(nl + 1), np.arange(nm + 1), np.arange(nn + 1), indexing="ij")
        f = c / 2 * np.sqrt((l / W) ** 2 + (m / H) ** 2 + (n / D) ** 2)
        return np.sort(f[f <= f_max].ravel())

    def describe(self) -> str:
        """In words (the scene tree)."""
        absorb = [f"{k} {v.describe()}" for k, v in self.walls.items() if v is not None]
        return (f"Room {self.width:g} × {self.height:g} × {self.depth:g} m ({self.volume:.0f} m³)"
                + (f", {'; '.join(absorb)}" if absorb else ", rigid walls"))

    def signature(self) -> str:
        """What its meshes depend on (not the absorption: the modes are rigid-wall)."""
        return f"lp.rooms.Box/1 {self.width!r} {self.height!r} {self.depth!r} {self.at!r}"


@dataclass(frozen=True)
class Step:
    """A room from your CAD file (STEP / IGES / BREP, read in metres; scale=, rotate= (degrees about x, y, z: a file
    drawn with z up stands up with rotate=(-90, 0, 0)), translate= otherwise, in that order): its largest solid
    is the room's air, any other solid an obstacle (furniture) cut from it. walls: {face index of the room solid or
    "default": lp.Absorption} (the indices of lp.rooms.Step(…).faces())."""
    path: str
    walls: dict = field(default_factory=dict)
    scale: float = 1.0
    translate: tuple = (0.0, 0.0, 0.0)
    rotate: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        from loudpy.scene.cabinets import rotation_angles
        object.__setattr__(self, "translate", tuple(self.translate))
        object.__setattr__(self, "rotate", rotation_angles(self.rotate, "lp.rooms.Step"))
        object.__setattr__(self, "walls", {(int(k) if str(k).isdigit() else k): v
                                           for k, v in dict(self.walls or {}).items()})
        for k, v in self.walls.items():
            if not (k == "default" or isinstance(k, int)):
                raise ModelError(f"lp.rooms.Step: walls are face indices (0, 1, …) or 'default', got {k!r}")
            if v is not None and not isinstance(v, Absorption):
                raise ModelError(f"lp.rooms.Step: wall {k!r} takes an lp.Absorption (or None: rigid)")

    def _import(self, occ) -> tuple[int, list]:
        from loudpy.scene.cabinets import import_solids
        vols = import_solids(occ, Path(self.path), float(self.scale), tuple(self.translate), self.rotate)
        mass = [occ.getMass(3, t) for t in vols]
        room = vols[int(np.argmax(mass))]
        return room, [t for t in vols if t != room]

    def faces(self) -> list[dict]:
        """The faces of the room solid: index (what walls= takes), area [m²], centre [m]."""
        from loudpy.geometry import gmsh_session
        with gmsh_session() as g:
            g.model.add("room")
            occ = g.model.occ
            room, _ = self._import(occ)
            occ.synchronize()
            return [dict(index=i, area=float(occ.getMass(2, t)), centre=[float(x) for x in occ.getCenterOfMass(2, t)])
                    for i, (_, t) in enumerate(g.model.getBoundary([(3, room)], oriented=False))]

    def solid(self, occ: Occ) -> tuple[int, list[int], Callable[[int], str | None]]:
        """The room's air, its obstacles (volume tags) and wall_of(face tag) → "face_<i>" or None (the face of the
        room solid a meshed face lies on: points sampled on the original faces)."""
        import gmsh
        room, obstacles = self._import(occ)
        occ.synchronize()
        refs = [_face_samples(t) for _, t in gmsh.model.getBoundary([(3, room)], oriented=False)]
        allp = np.vstack(refs)
        tol = 1e-3 * float(np.linalg.norm(allp.max(0) - allp.min(0)))

        def wall_of(tag: int) -> str | None:
            x = np.asarray(gmsh.model.occ.getCenterOfMass(2, tag), float)
            d = [float(np.min(np.linalg.norm(pts - x, axis=1))) for pts in refs]
            i = int(np.argmin(d))
            return f"face_{i}" if d[i] < tol else None
        return room, obstacles, wall_of

    def wall_near(self, point: ArrayLike, tol: float | None = None) -> str | None:
        """The face of the room a point lies on ("face_<i>", within tol of it, default 1e-3 of the room's size), or
        None (a click)."""
        from loudpy.geometry import gmsh_session
        x = np.asarray(point, float).tolist()
        with gmsh_session() as g:
            g.model.add("room_wall")
            room, _ = self._import(g.model.occ)
            g.model.occ.synchronize()
            faces = [t for _, t in g.model.getBoundary([(3, room)], oriented=False)]
            lo_hi = np.array(g.model.getBoundingBox(3, room)).reshape(2, 3)
            tol = tol if tol is not None else 1e-3 * float(np.linalg.norm(lo_hi[1] - lo_hi[0]))
            d = [float(np.linalg.norm(np.asarray(g.model.getClosestPoint(2, t, x)[0]) - x)) for t in faces]
        i = int(np.argmin(d))
        return f"face_{i}" if d[i] <= tol else None

    def absorption(self, wall: str) -> Absorption | None:
        """A face's absorption ("face_<i>": its own, else "default", else None: rigid)."""
        key = int(str(wall)[5:]) if str(wall).startswith("face_") else wall
        return self.walls.get(key, self.walls.get("default"))

    def describe(self) -> str:
        """In words (the scene tree)."""
        return f"Room from {Path(self.path).name}" + (f" ({len(self.walls)} wall setting(s))" if self.walls else "")

    def signature(self) -> str:
        """What its meshes depend on: the file's content, scale and placement (not the absorption)."""
        import hashlib
        p = Path(self.path)
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "missing"
        return f"lp.rooms.Step/1 {digest} {self.scale!r} {self.translate!r}" + \
            (f" rotate={self.rotate!r}" if any(self.rotate) else "")


def _face_samples(tag: int, n: int = 12) -> np.ndarray:
    """Points of a face (its parametric grid, kept on the face, and its centre) in the current gmsh model."""
    import gmsh
    lo, hi = gmsh.model.getParametrizationBounds(2, tag)
    uv = np.array([[a, b] for a in np.linspace(lo[0], hi[0], n) for b in np.linspace(lo[1], hi[1], n)]).ravel()
    pts = np.asarray(gmsh.model.getValue(2, tag, uv), float).reshape(-1, 3)
    keep = np.array([gmsh.model.isInside(2, tag, list(p)) > 0 for p in pts], bool)
    centre = np.asarray(gmsh.model.occ.getCenterOfMass(2, tag), float)[None]
    return np.vstack([pts[keep], centre])


__all__ = ["Absorption", "Box", "Step", "ROOM_WALLS", "paris", "impedance_of"]
