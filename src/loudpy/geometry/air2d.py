"""
loudpy.geometry.air2d — the air around a driver's axisymmetric section, drawn by loudpy: in an infinite baffle, or in
free space; closed by exact radiation arcs or by the straight edges a PML grows from.

    geometry = lp.InBaffle("HPNEW-driver.geo", at=0.032, inner_radius=0.05435, truncation="dtn", radius=0.2)
    geometry = lp.FreeAir("HPNEW-driver.geo", center=0.02, truncation="pml", radius=0.25)
    model = lp.Model(geometry)            # the driver's parts and groups, plus the air (a geometry builder)

The driver's file holds the driver alone (its parts, their curves): no baffle, no air.

lp.InBaffle: the baffle is a rigid plate of `thickness` whose front face is the plane z = `at`, from r =
`inner_radius` (where the driver's rim meets it) outwards; the air is everything within `radius` of the baffle's faces
that is not the driver or the baffle, split by them into the front air and the rear air (each a domain; an enclosed
pocket of air is a third one):

    truncation="dtn"   each half-space closed by a half circle centred on its baffle face (in 3D a hemisphere):
                       give them lp.Radiation (exact non-reflecting condition)
    truncation="pml"   each half-space a rectangle `radius` wide and high: its outer edges take an lp.PML
                       (the layers are grown by the mesher; lp.PerWavelength sizes them per band)

lp.InBaffle.at_rim(driver, …) finds `at` and `inner_radius` in the drawing (rim_seat): the baffle's front face on the
flat lower edge of the part reaching farthest from the axis (a surround's clamped flange), from that edge's inner end —
not at the part's lowest point, which can lie below the flange (the gap left joins the front and rear air).
at_rim(driver, edge=(r, z)) puts it on the flat edge drawn nearest that point instead (one chosen by hand: a curve of
the drawing, the same whatever the mesh size).

Domains: the driver's parts, "air_front", "air_rear" (and "air_pocket_<i>"). Curves: the driver's groups,
"baffle" (the baffle's faces in the air), "dtn_front" / "dtn_rear" or "pml_front_r", "pml_front_z", "pml_rear_r",
"pml_rear_z" (the outer side r = radius and the far end z = at ± radius of each half).

box=(radius, depth): a closed cylindrical box behind the baffle instead of the rear half-space — the driver in a
sealed enclosure on an infinite baffle: "air_rear" is the box's air, "box" its rigid walls (no rear truncation).

lp.FreeAir: no baffle — the air around the whole driver, front and rear joined:

    truncation="dtn"   a half circle of `radius` about (0, `center`) from the axis to the axis (in 3D a whole
                       sphere): lp.Radiation on it ("dtn")
    truncation="pml"   a rectangle r ≤ radius, |z − center| ≤ radius: its outer side ("pml_r") and its ends
                       ("pml_front_z", "pml_rear_z") take an lp.PML

Domains: the driver's parts, "air" (and "air_pocket_<i>"). lp.Air("air"), lp.Radiation("dtn"), lp.PML("pml") select
the air and the edges of either by their labels.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from loudpy.errors import MeshError, ModelError

# The version of the drawing below: bump it when a change moves a line of the air drawn (its meshes are built again).
# A comment, a typing note or a refactor does not change it — tests/test_in_baffle.py fails when the drawing changes
# and DRAWING does not.
DRAWING = 1

TRUNCATIONS = ("dtn", "pml")


@dataclass(frozen=True)
class InBaffle:
    """A driver's section in an infinite baffle with its air (module docstring): a geometry builder for lp.Model."""
    driver: str | Path                  # the driver's 2D geometry (.geo, CAD file): the driver alone
    at: float                           # z of the baffle's front face [m]
    inner_radius: float                 # r where the baffle starts (the driver's rim on it) [m]
    thickness: float = 0.001            # of the baffle [m]
    truncation: str = "dtn"             # "dtn" (half circles) or "pml" (rectangles)
    radius: float = 0.2                 # of the half circles, or the rectangles' width and height [m]
    box: tuple | None = None            # (radius, depth) of a closed cylindrical box behind the baffle [m]

    def __post_init__(self):
        object.__setattr__(self, "driver", Path(self.driver).resolve())
        if not self.driver.exists():
            raise ModelError(f"lp.InBaffle: {self.driver} not found")
        if self.box is not None:
            object.__setattr__(self, "box", tuple(float(x) for x in self.box))
            if len(self.box) != 2 or not (self.inner_radius < self.box[0] < self.radius and self.box[1] > 0):
                raise ModelError(f"lp.InBaffle: box=(radius, depth) with inner_radius < radius < the air's radius "
                                 f"and depth > 0, got {self.box!r}")
        if self.truncation not in TRUNCATIONS:
            raise ModelError(f"lp.InBaffle: truncation is one of {TRUNCATIONS}, got {self.truncation!r}")
        if not self.thickness > 0:
            raise ModelError(f"lp.InBaffle: the baffle's thickness must be > 0 m, got {self.thickness!r}")
        if not 0 < self.inner_radius < self.radius:
            raise ModelError(f"lp.InBaffle: 0 < inner_radius < radius expected, got {self.inner_radius!r} and "
                             f"{self.radius!r}")

    @classmethod
    def at_rim(cls, driver: str | Path, *, edge: tuple[float, float] | None = None, thickness: float = 0.001,
               truncation: str = "dtn", radius: float = 0.2, box: tuple | None = None) -> InBaffle:
        """The baffle on the driver's rim (rim_seat): its front face on the rim's flat lower edge, from that edge's
        inner end — or on the flat edge drawn nearest the point `edge` (r, z) [m], one chosen by hand."""
        at, inner_radius = rim_seat(driver, edge=edge)
        return cls(driver, at=at, inner_radius=inner_radius, thickness=thickness, truncation=truncation,
                   radius=radius, box=box)

    @property
    def __name__(self) -> str:                                        # (how lp.Model names its geometry)
        return f"{Path(self.driver).stem}_in_baffle"

    def signature(self) -> str:
        """What a mesh of it depends on: the driver's files, the settings and the drawing's version (DRAWING)."""
        from loudpy.geometry.sources import GeometrySource
        files = GeometrySource(self.driver).files()
        digest = hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest()[:16]
        return (f"lp.InBaffle/1 drawing {DRAWING} {digest} at={self.at!r} inner_radius={self.inner_radius!r} "
                f"thickness={self.thickness!r} truncation={self.truncation!r} radius={self.radius!r}"
                + (f" box={self.box!r}" if self.box is not None else ""))

    def code(self) -> str:
        """The Python expression that makes it (a script, a document)."""
        return (f"lp.InBaffle({str(self.driver)!r}, at={self.at!r}, inner_radius={self.inner_radius!r}, "
                f"thickness={self.thickness!r}, truncation={self.truncation!r}, radius={self.radius!r}"
                + (f", box={self.box!r}" if self.box is not None else "") + ")")

    def describe(self) -> str:
        """In words (a model's tree)."""
        bound = "half circles (exact radiation)" if self.truncation == "dtn" else "rectangles (PML edges)"
        box = f", a closed box behind it ({self.box[0]:g} m radius, {self.box[1]:g} m deep)" if self.box else ""
        return (f"{Path(self.driver).name} in an infinite baffle (front face z = {self.at:g} m, from r = "
                f"{self.inner_radius:g} m, {self.thickness * 1e3:g} mm thick){box}, air to {self.radius:g} m: "
                f"{bound}")

    # ── the builder ──────────────────────────────────────────────────────────
    def __call__(self, occ) -> dict:
        g, parts, groups = _load(self.driver)                    # (first: opening a .geo starts a new model)
        region, baffle = self._region(occ)
        parts, groups, faces = _cut_out(occ, parts, groups, region, [baffle])
        named = {**parts, **self._name_air(g, faces)}
        curves = {**{n: [(1, t) for t in ts] for n, ts in groups.items()},
                  **{n: [(1, t) for t in ts] for n, ts in self._name_edges(g, named).items() if ts}}
        return {**named, **curves}

    def _region(self, occ) -> tuple[list[int], int]:
        """Both halves and the band between the baffle's faces (the air before the driver and the baffle are taken
        out of it), and the baffle plate."""
        zf, zr, R, t = float(self.at), float(self.at) - float(self.thickness), float(self.radius), float(self.thickness)
        if self.truncation == "dtn":
            def half(z0, up):
                disk = occ.addDisk(0.0, z0, 0.0, R, R)
                box = occ.addRectangle(0.0, z0 if up else z0 - R, 0.0, R, R)
                return occ.intersect([(2, disk)], [(2, box)])[0]
            front = half(zf, True)
        else:
            front = [(2, occ.addRectangle(0.0, zf, 0.0, R, R))]
        if self.box is not None:                                      # a closed box behind the baffle
            rear = [(2, occ.addRectangle(0.0, zr - self.box[1], 0.0, self.box[0], self.box[1]))]
        elif self.truncation == "dtn":
            rear = half(zr, False)
        else:
            rear = [(2, occ.addRectangle(0.0, zr - R, 0.0, R, R))]
        band = [(2, occ.addRectangle(0.0, zr, 0.0, R, t))]
        whole, _ = occ.fuse(front, rear + band)
        baffle = occ.addRectangle(float(self.inner_radius), zr, 0.0, R - float(self.inner_radius), t)
        occ.synchronize()
        return [tag for d, tag in whole if d == 2], baffle

    def _name_air(self, g, faces) -> dict:
        """{"air_front": [face], "air_rear": [face], "air_pocket_<i>": [face]}: the face holding a point far in front
        of the baffle, the one holding a point far behind it, the others."""
        R = float(self.radius)
        far_front = [1e-3 * R, float(self.at) + 0.6 * R, 0.0]
        far_rear = [1e-3 * R, float(self.at) - float(self.thickness) - 0.6 * (self.box[1] if self.box else R), 0.0]
        front = [t for t in faces if g.model.isInside(2, t, far_front)]
        rear = [t for t in faces if g.model.isInside(2, t, far_rear)]
        if len(front) != 1 or len(rear) != 1:
            raise MeshError(f"lp.InBaffle: {len(front)} front and {len(rear)} rear air regions (one each expected)")
        if front == rear:
            raise MeshError(f"lp.InBaffle: the front and rear air are joined — the driver does not meet the baffle "
                            f"(its rim must touch the plane z = {self.at:g} m or the baffle's edge r = "
                            f"{self.inner_radius:g} m); lp.InBaffle.at_rim(driver) puts the baffle on the rim's "
                            f"lower edge")
        out = {"air_front": front, "air_rear": rear}
        for i, t in enumerate(sorted(set(faces) - set(front) - set(rear)), start=1):
            out[f"air_pocket_{i}"] = [t]
        return out

    def _name_edges(self, g, named) -> dict:
        """The outer edges of the air ("dtn_*" or "pml_*") and the baffle's faces in it ("baffle")."""
        zf, zr, R = float(self.at), float(self.at) - float(self.thickness), float(self.radius)
        tol = 1e-7 * R
        out: dict = {"baffle": [], **({"box": []} if self.box else {})}
        for half, faces, z0, s in (("front", named["air_front"], zf, 1.0), ("rear", named["air_rear"], zr, -1.0)):
            if self.box is not None and half == "rear":               # the box's rigid walls, no truncation
                rb, db = self.box
                for _, c in g.model.getBoundary([(2, t) for t in faces], combined=False, oriented=False):
                    p = _samples(g, abs(c))
                    if np.all(np.abs(p[:, 0] - rb) < tol) or np.all(np.abs(p[:, 1] - (zr - db)) < tol) or \
                            (np.all(np.abs(p[:, 1] - zr) < tol) and np.all(p[:, 0] >= float(self.inner_radius) - tol)):
                        out["box"].append(abs(c))
                continue
            if self.truncation == "dtn":
                out[f"dtn_{half}"] = []
            else:
                out[f"pml_{half}_r"], out[f"pml_{half}_z"] = [], []
            for _, c in g.model.getBoundary([(2, t) for t in faces], combined=False, oriented=False):
                c = abs(c)
                p = _samples(g, c)
                r, z = p[:, 0], p[:, 1]
                if self.truncation == "dtn" and np.all(np.abs(np.hypot(r, z - z0) - R) < 1e-6 * R) and \
                        np.ptp(r) > tol:
                    out[f"dtn_{half}"].append(c)
                elif self.truncation == "pml" and np.all(np.abs(r - R) < tol):
                    out[f"pml_{half}_r"].append(c)
                elif self.truncation == "pml" and np.all(np.abs(z - (z0 + s * R)) < tol):
                    out[f"pml_{half}_z"].append(c)
                elif np.all(r >= float(self.inner_radius) - tol) and \
                        (np.all(np.abs(z - zf) < tol) or np.all(np.abs(z - zr) < tol) or
                         (np.all(np.abs(r - float(self.inner_radius)) < tol)
                          and np.all((z >= zr - tol) & (z <= zf + tol)))):
                    out["baffle"].append(c)
        out["baffle"] = sorted(set(out["baffle"]))
        return out


def rim_seat(driver: str | Path, edge: tuple[float, float] | None = None) -> tuple[float, float]:
    """(at, inner_radius) of a baffle that meets a driver's rim: the rim is what reaches farthest from the axis
    (r_max); the baffle's front face is at the lowest z of its outline at r_max (the bottom of its outer side), and
    starts where the flat edges at that z running inward from r_max end (a surround's clamped flange, a frame's
    mounting face). A rim without such an edge meets the baffle at that corner only (inner_radius = r_max).
    edge=(r, z): on the edge drawn nearest that point instead (a curve of the drawing, whatever a mesh would make of
    it): it must be flat (one z); the baffle starts at the inner end of the flat edges joined to it at that z."""
    from loudpy.geometry.sources import GeometryIndex
    index = GeometryIndex(driver)
    edges = [index.curves[c] for n in index.domains for c in index.outline[n]]
    if not edges:
        raise ModelError(f"lp.InBaffle.at_rim: {Path(driver).name} has no parts (surfaces) to rest on a baffle")
    r_max = max(float(p[:, 0].max()) for p in edges)
    tol = 1e-6 * r_max
    if edge is None:
        at = min(float(p[np.abs(p[:, 0] - r_max) < tol, 1].min())
                 for p in edges if np.any(np.abs(p[:, 0] - r_max) < tol))
        inner = r_max
    else:
        picked = min(edges, key=lambda p: _distance(p, edge))
        if np.ptp(picked[:, 1]) > tol:
            raise ModelError(f"lp.InBaffle.at_rim: the edge drawn nearest {tuple(edge)} is not flat (z from "
                             f"{picked[:, 1].min():.6g} to {picked[:, 1].max():.6g} m): a baffle rests on a flat edge")
        at, inner = float(picked[0, 1]), float(picked[:, 0].max())
    flat = sorted(((float(p[:, 0].min()), float(p[:, 0].max())) for p in edges
                   if np.all(np.abs(p[:, 1] - at) < tol) and np.ptp(p[:, 0]) > tol), key=lambda e: -e[1])
    for lo, hi in flat:                                       # (outermost first: the run from r_max inward)
        if hi >= inner - tol:
            inner = min(inner, lo)
    return at, inner


def _distance(polyline: np.ndarray, point: tuple[float, float]) -> float:
    """The distance from a point (r, z) to a curve drawn as a polyline."""
    a, b = polyline[:-1, :2], polyline[1:, :2]
    q = np.asarray(point, dtype=float)[:2]
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", q - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-300), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + t[:, None] * d - q, axis=1)))


@dataclass(frozen=True)
class FreeAir:
    """A driver's section in free space with its air (module docstring): a geometry builder for lp.Model."""
    driver: str | Path                  # the driver's 2D geometry (.geo, CAD file): the driver alone
    center: float                       # z of the circle's centre (the rectangle's middle) [m]
    truncation: str = "dtn"             # "dtn" (a half circle, axis to axis) or "pml" (a rectangle)
    radius: float = 0.2                 # of the half circle, or the rectangle's width and half height [m]

    def __post_init__(self):
        object.__setattr__(self, "driver", Path(self.driver).resolve())
        if not self.driver.exists():
            raise ModelError(f"lp.FreeAir: {self.driver} not found")
        if self.truncation not in TRUNCATIONS:
            raise ModelError(f"lp.FreeAir: truncation is one of {TRUNCATIONS}, got {self.truncation!r}")
        if not self.radius > 0:
            raise ModelError(f"lp.FreeAir: radius must be > 0 m, got {self.radius!r}")

    @property
    def __name__(self) -> str:                                        # (how lp.Model names its geometry)
        return f"{Path(self.driver).stem}_free_air"

    def signature(self) -> str:
        """What a mesh of it depends on: the driver's files, the settings and the drawing's version (DRAWING)."""
        from loudpy.geometry.sources import GeometrySource
        files = GeometrySource(self.driver).files()
        digest = hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest()[:16]
        return f"lp.FreeAir/1 drawing {DRAWING} {digest} center={self.center!r} truncation={self.truncation!r} radius={self.radius!r}"

    def code(self) -> str:
        """The Python expression that makes it (a script, a document)."""
        return (f"lp.FreeAir({str(self.driver)!r}, center={self.center!r}, truncation={self.truncation!r}, "
                f"radius={self.radius!r})")

    def describe(self) -> str:
        """In words (a model's tree)."""
        bound = "a half circle (exact radiation)" if self.truncation == "dtn" else "a rectangle (PML edges)"
        return f"{Path(self.driver).name} in free space, air to {self.radius:g} m about z = {self.center:g} m: {bound}"

    def __call__(self, occ) -> dict:
        from loudpy.geometry.gmsh_session import gmsh_module
        R, zc = float(self.radius), float(self.center)
        g, parts, groups = _load(self.driver)                    # (first: opening a .geo starts a new model)
        box = occ.addRectangle(0.0, zc - R, 0.0, R, 2 * R)
        if self.truncation == "dtn":
            region = [t for d, t in occ.intersect([(2, occ.addDisk(0.0, zc, 0.0, R, R))], [(2, box)])[0] if d == 2]
        else:
            region = [box]
        occ.synchronize()
        parts, groups, faces = _cut_out(occ, parts, groups, region, [])
        inside = gmsh_module().model
        far = [1e-3 * R, zc + 0.9 * R, 0.0]
        air = [t for t in faces if inside.isInside(2, t, far)]
        if len(air) != 1:
            raise MeshError(f"lp.FreeAir: {len(air)} air regions hold the far field (one expected)")
        lo = np.array([inside.getBoundingBox(2, t) for ts in parts.values() for t in ts]).reshape(-1, 2, 3)
        reach = max(float(np.max(lo[:, 1, 0])), float(np.max(np.abs(lo[:, :, 1] - zc))))
        if reach >= R:
            raise ModelError(f"lp.FreeAir: the driver reaches {reach:.4g} m from (0, {zc:g}): radius must be larger")
        named = {**parts, "air": air,
                 **{f"air_pocket_{i}": [t] for i, t in enumerate(sorted(set(faces) - set(air)), start=1)}}
        edges: dict = {"dtn": [], "pml_r": [], "pml_front_z": [], "pml_rear_z": []}
        tol = 1e-7 * R
        for _, c in inside.getBoundary([(2, t) for t in air], combined=False, oriented=False):
            p = _samples(g, abs(c))
            r, z = p[:, 0], p[:, 1]
            if self.truncation == "dtn" and np.all(np.abs(np.hypot(r, z - zc) - R) < 1e-6 * R) and np.ptp(r) > tol:
                edges["dtn"].append(abs(c))
            elif self.truncation == "pml" and np.all(np.abs(r - R) < tol):
                edges["pml_r"].append(abs(c))
            elif self.truncation == "pml" and np.all(np.abs(z - (zc + R)) < tol):
                edges["pml_front_z"].append(abs(c))
            elif self.truncation == "pml" and np.all(np.abs(z - (zc - R)) < tol):
                edges["pml_rear_z"].append(abs(c))
        curves = {**{n: [(1, t) for t in ts] for n, ts in groups.items()},
                  **{n: [(1, t) for t in ts] for n, ts in edges.items() if ts}}
        return {**named, **curves}


def _load(driver) -> tuple:
    """The driver's file in the current gmsh session: (gmsh, {part: faces}, {curve group: curves})."""
    from loudpy.geometry.gmsh_session import gmsh_module
    from loudpy.geometry.sources import GeometrySource
    g = gmsh_module()
    layout = GeometrySource(driver).load(g)
    parts = _driver_surfaces(g, layout)
    return g, parts, {n: list(t) for n, t in layout["groups"].items() if n not in parts}   # (a loop is a part)


def _cut_out(occ, parts, groups, region, tools) -> tuple:
    """The air region fragmented with the driver's parts and curves and with the solid tools (a baffle): ({part:
    faces}, {curve group: curves}, the air's faces); the tools' own pieces are removed. (A fragment, not a cut: a cut
    misses a part that touches a tool, as a surround's flange on a baffle.)"""
    part_dims = [(2, t) for ts in parts.values() for t in ts]
    curve_dims = sorted({(1, t) for ts in groups.values() for t in ts})
    inputs = [(2, t) for t in region] + [(2, t) for t in tools] + part_dims + curve_dims
    _, pieces = occ.fragment(inputs[:1], inputs[1:])
    occ.synchronize()
    after = {dt: [t for _, t in p] for dt, p in zip(inputs, pieces)}
    parts = {n: sorted({p for t in ts for p in after[(2, t)]}) for n, ts in parts.items()}
    groups = {n: sorted({p for t in ts for p in after[(1, t)]}) for n, ts in groups.items()}
    taken = {t for ts in parts.values() for t in ts}
    solid = {p for t in tools for p in after[(2, t)]} - taken
    faces = sorted({p for t in region for p in after[(2, t)]} - taken - solid)
    if solid:
        occ.remove([(2, t) for t in sorted(solid)])
        occ.synchronize()
    return parts, groups, faces


def _samples(g, curve: int, n: int = 7) -> np.ndarray:
    lo, hi = g.model.getParametrizationBounds(1, curve)
    return np.asarray(g.model.getValue(1, curve, list(np.linspace(lo[0], hi[0], n))), float).reshape(-1, 3)


def _driver_surfaces(g, layout) -> dict:
    """{part: [surface tags]} of a loaded 2D geometry: its surfaces, or plane surfaces made from its closed curve
    groups (the curve-loop convention)."""
    from loudpy.geometry.meshing2d import ordered_loop
    occ = g.model.occ
    if layout["kind"] == "surfaces":
        return {n: list(t) for n, t in layout["domains"].items()}
    out = {}
    for name, curves in layout["domains"].items():
        out[name] = [occ.addPlaneSurface([occ.addCurveLoop(ordered_loop(list(curves)))])]
    occ.synchronize()
    return out


__all__ = ["InBaffle", "FreeAir", "TRUNCATIONS"]
