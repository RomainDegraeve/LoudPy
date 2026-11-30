"""
loudpy.geometry.air2d — the air around a driver's axisymmetric section, drawn by loudpy: an infinite baffle, the
air in front of it and behind it, closed by exact radiation arcs or by the straight edges a PML grows from.

    geometry = lp.InBaffle("HPNEW-driver.geo", at=0.032, inner_radius=0.05435, truncation="dtn", radius=0.2)
    model = lp.Model(geometry)            # the driver's parts and groups, plus the air (a geometry builder)

The driver's file holds the driver alone (its parts, their curves): no baffle, no air. The baffle is a rigid plate
of `thickness` whose front face is the plane z = `at`, from r = `inner_radius` (where the driver's rim meets it)
outwards; the air is everything within `radius` of the baffle's faces that is not the driver or the baffle,
split by them into the front air and the rear air (each a domain; an enclosed pocket of air is a third one):

    truncation="dtn"   each half-space closed by a half circle centred on its baffle face (in 3D a hemisphere):
                       give them lp.Radiation (exact non-reflecting condition)
    truncation="pml"   each half-space a rectangle `radius` wide and high: its outer edges take an lp.PML
                       (the layers are grown by the mesher; lp.PerWavelength sizes them per band)

Domains: the driver's parts, "air_front", "air_rear" (and "air_pocket_<i>"). Curves: the driver's groups,
"baffle" (the baffle's faces in the air), "dtn_front" / "dtn_rear" or "pml_front_r", "pml_front_z", "pml_rear_r",
"pml_rear_z" (the outer side r = radius and the far end z = at ± radius of each half). lp.Air("air"),
lp.Radiation("dtn"), lp.PML("pml") select them by their labels.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from loudpy.errors import MeshError, ModelError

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

    def __post_init__(self):
        object.__setattr__(self, "driver", Path(self.driver))
        if not self.driver.exists():
            raise ModelError(f"lp.InBaffle: {self.driver} not found")
        if self.truncation not in TRUNCATIONS:
            raise ModelError(f"lp.InBaffle: truncation is one of {TRUNCATIONS}, got {self.truncation!r}")
        if not self.thickness > 0:
            raise ModelError(f"lp.InBaffle: the baffle's thickness must be > 0 m, got {self.thickness!r}")
        if not 0 < self.inner_radius < self.radius:
            raise ModelError(f"lp.InBaffle: 0 < inner_radius < radius expected, got {self.inner_radius!r} and "
                             f"{self.radius!r}")

    @property
    def __name__(self) -> str:                                        # (how lp.Model names its geometry)
        return f"InBaffle[{Path(self.driver).name}, {self.truncation}]"

    def signature(self) -> str:
        """What a mesh of it depends on: the driver's files, the settings and this drawing code."""
        from loudpy.geometry.sources import GeometrySource
        files = GeometrySource(self.driver).files()
        digest = hashlib.sha256(repr(sorted(files.items())).encode() + Path(__file__).read_bytes()).hexdigest()[:16]
        return (f"lp.InBaffle/1 {digest} at={self.at!r} inner_radius={self.inner_radius!r} "
                f"thickness={self.thickness!r} truncation={self.truncation!r} radius={self.radius!r}")

    def code(self) -> str:
        """The Python expression that makes it (a script, a document)."""
        return (f"lp.InBaffle({str(self.driver)!r}, at={self.at!r}, inner_radius={self.inner_radius!r}, "
                f"thickness={self.thickness!r}, truncation={self.truncation!r}, radius={self.radius!r})")

    def describe(self) -> str:
        """In words (a model's tree)."""
        bound = "half circles (exact radiation)" if self.truncation == "dtn" else "rectangles (PML edges)"
        return (f"{Path(self.driver).name} in an infinite baffle (front face z = {self.at:g} m, from r = "
                f"{self.inner_radius:g} m, {self.thickness * 1e3:g} mm thick), air to {self.radius:g} m: {bound}")

    # ── the builder ──────────────────────────────────────────────────────────
    def __call__(self, occ) -> dict:
        from loudpy.geometry.gmsh_session import gmsh_module
        from loudpy.geometry.sources import GeometrySource
        g = gmsh_module()
        layout = GeometrySource(self.driver).load(g)
        parts = _driver_surfaces(g, layout)
        groups = {n: list(t) for n, t in layout["groups"].items() if n not in parts}   # (a loop is a part)
        region, baffle = self._region(occ)
        part_dims = [(2, t) for ts in parts.values() for t in ts]
        curve_dims = sorted({(1, t) for ts in groups.values() for t in ts})
        inputs = [(2, t) for t in region] + [(2, baffle)] + part_dims + curve_dims
        _, pieces = occ.fragment(inputs[:1], inputs[1:])          # (booleans on the air once the baffle is cut
        occ.synchronize()                                          # out miss a part touching the baffle)
        after = {dt: [t for _, t in p] for dt, p in zip(inputs, pieces)}
        parts = {n: sorted({p for t in ts for p in after[(2, t)]}) for n, ts in parts.items()}
        groups = {n: sorted({p for t in ts for p in after[(1, t)]}) for n, ts in groups.items()}
        taken = {t for ts in parts.values() for t in ts}
        plate = set(after[(2, baffle)]) - taken
        faces = sorted({p for t in region for p in after[(2, t)]} - taken - plate)
        occ.remove([(2, t) for t in sorted(plate)])
        occ.synchronize()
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
            front, rear = half(zf, True), half(zr, False)
        else:
            front = [(2, occ.addRectangle(0.0, zf, 0.0, R, R))]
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
        far_rear = [1e-3 * R, float(self.at) - float(self.thickness) - 0.6 * R, 0.0]
        front = [t for t in faces if g.model.isInside(2, t, far_front)]
        rear = [t for t in faces if g.model.isInside(2, t, far_rear)]
        if len(front) != 1 or len(rear) != 1:
            raise MeshError(f"lp.InBaffle: {len(front)} front and {len(rear)} rear air regions (one each expected)")
        if front == rear:
            raise MeshError(f"lp.InBaffle: the front and rear air are joined — the driver does not meet the baffle "
                            f"(its rim must touch the plane z = {self.at:g} m or the baffle's edge r = "
                            f"{self.inner_radius:g} m)")
        out = {"air_front": front, "air_rear": rear}
        for i, t in enumerate(sorted(set(faces) - set(front) - set(rear)), start=1):
            out[f"air_pocket_{i}"] = [t]
        return out

    def _name_edges(self, g, named) -> dict:
        """The outer edges of the air ("dtn_*" or "pml_*") and the baffle's faces in it ("baffle")."""
        zf, zr, R = float(self.at), float(self.at) - float(self.thickness), float(self.radius)
        tol = 1e-7 * R
        out: dict = {"baffle": []}
        for half, faces, z0, s in (("front", named["air_front"], zf, 1.0), ("rear", named["air_rear"], zr, -1.0)):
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
                         np.all(np.abs(r - float(self.inner_radius)) < tol) and np.all((z >= zr - tol) & (z <= zf + tol))):
                    out["baffle"].append(c)
        out["baffle"] = sorted(set(out["baffle"]))
        return out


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


__all__ = ["InBaffle", "TRUNCATIONS"]
