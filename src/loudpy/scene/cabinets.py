"""
Ready-made cabinets for lp.Scene: a parametric box, or your own CAD file.

    box = lp.cabinets.Box(width=0.20, height=0.30, depth=0.18, depth_top=0.11,          # slanted back
                          wall=0.015, braces=[lp.cabinets.Brace(y=0.08, thickness=0.015, depth=0.08)],
                          ports=[lp.cabinets.Port(at=(0.06, 0.06), radius=0.02, length=0.062)])
    cad = lp.cabinets.Step("my_box.step", openings=[lp.cabinets.Port(at=(0.06, 0.06), radius=0.02,
                                                                     length=0.062, wall=0)])
    scene = lp.Scene.vented_box(box, driver, at=(0.125, 0.19), f_max=3000)      # or lp.Scene(box, [...])

Frame (both): the drivers' axis is +z (the front faces +z), y is up, x across; the box stands on the ground
y = 0. The drivers set the front: the inside air ends on their rear baffle plane and the front face of the
box is their front plane (Driver.z_baffle, Driver.z_front), so a box needs no front coordinate.

Box: inner dimensions width (x, from 0), height (y, from `bottom`), depth (z, back to front at the bottom),
depth_top (at the top: slanted back; default = depth); `wall` the thickness of the sides, top and back (0: the
outer box is the inside up to the front face), `bottom` that of the bottom (default 0: the inside air stands on
the ground). Braces: horizontal shelves across the width, from the back wall; ports: round tubes through the
front, `length` from the front face inwards, tube wall `wall` inside the box (0: a plain hole).

Step: a CAD file (STEP / IGES / BREP, any unit: read in metres) of the cabinet as built — walls, panels,
braces, port tubes, as one or several solids, in the frame above (scale=, rotate=, translate= otherwise: a file
drawn with z up comes in lying on its side, rotate=(-90, 0, 0) stands it up). The inside
air is found by loudpy: the closed void enclosed by the solids (and the ground y = `ground` when the box has no
bottom, as a box standing on the floor of the scene; ground=None: the file must be closed). Driver holes are closed at the drivers'
positions (a plug between their baffle and front planes); port bores must be named, as openings= (an
lp.cabinets.Port, or a point inside a solid of the file that is the bore's air). Checked when meshing: one
closed inside void (else the message says what is open), every driver's baffle on the inside air and its front
on the outside. Several inside voids (a sealed chamber for a tweeter beside a line for the woofer): inner= a
point in each; each driver's rear then faces the one it is mounted on, a sealed one stays a closed volume of air.
"""
from __future__ import annotations

import functools
import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from loudpy.errors import MeshError, ModelError

if TYPE_CHECKING:
    from loudpy.geometry.gmsh_session import Occ
    from loudpy.scene.driver import PlacedDriver
    from loudpy.scene.mount import PanelFace
    from loudpy.scene.scene import Cabinet

__all__ = ["Box", "Brace", "Panel", "Port", "Step", "volume"]


@dataclass(frozen=True)
class Brace:
    """A horizontal brace across the inside: at height y (from the inner bottom), thickness, depth from the back."""
    y: float
    thickness: float = 0.015
    depth: float = 0.08

    def __post_init__(self):
        from loudpy.model.parameters import has_references
        if has_references(self):                                  # lp.P: checked once resolved
            return
        for name in ("thickness", "depth"):
            if not getattr(self, name) > 0:
                raise ModelError(f"lp.cabinets.Brace: {name} must be > 0 m, got {getattr(self, name)!r}")


@dataclass(frozen=True)
class Panel:
    """
    One panel of elastic cabinet walls (Scene.walls(panels={key: Panel(…)})): its material (a library name or an
    lp.Material), thickness [m] and damping (lp.Rayleigh / Hysteretic / Undamped); None keeps the walls' own — the
    thickness then is the one measured on the cabinet (a STEP solid, a Box wall). Keys: a STEP cabinet's solids by
    their index in the file (0, 1, …); a Box's sides "left", "right", "bottom", "top", "back", "front".
    """
    material: object = None
    thickness: float | None = None
    damping: object = None

    def __post_init__(self):
        from loudpy.model.parameters import has_references
        if has_references(self) or self.thickness is None:
            return
        if not self.thickness > 0:
            raise ModelError(f"lp.cabinets.Panel: thickness must be > 0 m, got {self.thickness!r}")


BOX_SIDES = ("left", "right", "bottom", "top", "back", "front")


@dataclass(frozen=True)
class Port:
    """A round port through the front face: axis at (x, y), radius, length from the front face inwards, tube
    wall thickness inside the box (0: no tube)."""
    at: tuple
    radius: float
    length: float
    wall: float = 0.003

    def __post_init__(self):
        from loudpy.model.parameters import has_references
        if has_references(self):                                  # lp.P: checked once resolved
            return
        for name in ("radius", "length"):
            if not getattr(self, name) > 0:
                raise ModelError(f"lp.cabinets.Port: {name} must be > 0 m, got {getattr(self, name)!r}")
        if not self.wall >= 0:
            raise ModelError(f"lp.cabinets.Port: wall must be ≥ 0 m, got {self.wall!r}")

    def tuning(self, volume: float, c: float | None = None) -> float:
        """Helmholtz estimate f_b = c/2π √(S / (V L')), L' = L + 0.85a + 0.6a (one flanged, one free end) [Hz];
        c: speed of sound (default: the library's Air)."""
        if c is None:
            from loudpy.model.materials import materials
            c = float(materials["Air"].c)
        S = np.pi * self.radius ** 2
        return float(c / (2 * np.pi) * np.sqrt(S / (volume * (self.length + 1.45 * self.radius))))

    def _bore(self, occ, z_out):
        x, y = self.at
        return occ.addCylinder(x, y, z_out - self.length, 0, 0, self.length, self.radius)

    def _tube(self, occ, z_out, z_in):
        """The tube wall inside the box (z_out − length → z_in), or None."""
        z0 = z_out - self.length
        if self.wall <= 0 or z0 >= z_in:
            return None
        x, y = self.at
        t_out = occ.addCylinder(x, y, z0, 0, 0, z_in - z0, self.radius + self.wall)
        t_in = occ.addCylinder(x, y, z0, 0, 0, z_in - z0, self.radius)
        wall, _ = occ.cut([(3, t_out)], [(3, t_in)])
        return [t for d, t in wall if d == 3]


def _front_planes(drivers):
    """(rear baffle z, front z) shared by the drivers (axis +z), from their profiles."""
    if not drivers:
        raise ModelError("a ready-made cabinet takes its front from the drivers: place at least one")
    zb, zf = set(), set()
    for d in drivers:
        R = np.asarray(d.frame.rotation, float)
        if not np.allclose(R, np.eye(3), atol=1e-9):
            raise ModelError(f"driver {d.name!r}: placed with at= a driver of a ready-made cabinet is on the front "
                             f"face (axis +z); mount it on any panel, tilted, with mount=lp.Mount(…)")
        z0 = float(np.asarray(d.frame.origin, float)[2])
        zb.add(round(z0 + d.driver.z_baffle, 9))
        zf.add(round(z0 + d.driver.z_front, 9))
    if len(zb) > 1 or len(zf) > 1:
        raise ModelError(f"the drivers' baffle / front planes differ ({sorted(zb)} / {sorted(zf)}): one front face")
    return zb.pop(), zf.pop()


def _hole(m, face, d) -> tuple:
    """A mounted driver's openings as plain numbers (the box's signature holds them): (type, origin, axis, hole
    radius, hole from local z, hole length, bore radius, bore from local z, bore length, chamfer)."""
    a = np.asarray(d.frame.rotation, float)[:, 2]
    o = np.asarray(d.frame.origin, float)
    cos = max(float(np.dot(a, face.normal)), 1e-6)
    r = max(d.driver.r_rear, d.driver.r_front)
    through = (face.thickness + m.sink(d.driver)) / cos + r * np.sqrt(1 - cos ** 2) / cos + 0.01
    if m.type == "rear":
        hole = (0.0, 0.0, 0.0)
    else:                                                          # inside air from the baffle plane inwards
        hole = (m.hole_radius(d.driver), float(d.driver.z_baffle) - through, through)
    if m.has_bore(d.driver):                                       # outside air from the front plane outwards
        bore = (m.bore_radius(d.driver), float(d.driver.z_front), through)
    else:
        bore = (0.0, 0.0, 0.0)
    r = lambda xs: tuple(round(float(x), 12) for x in xs)
    return (m.type, r(o), r(a), *r(hole), *r(bore), round(float(m.chamfer), 12))


def _open_panel(occ, inner, outer, h):
    """The inside air fused with a driver's hole, the outer solid cut by its bore (and chamfer). inner: a volume
    tag, or a list of them (several inside voids: the hole joins the one behind it)."""
    from loudpy.geometry.gmsh_session import gmsh_module
    _kind, o, a, rh, zh, lh, rb, zb_, lb, ch = h
    o, a = np.asarray(o), np.asarray(a)
    several = isinstance(inner, list)
    voids = list(inner) if several else [inner]
    if rh > 0:
        p = o + zh * a
        occ.synchronize()
        k = next((i for i, t in enumerate(voids) if gmsh_module().model.isInside(3, t, list(p + 1e-4 * a))), 0)
        cyl = occ.addCylinder(*p, *(lh * a), rh)
        out, _ = occ.fuse([(3, voids[k])], [(3, cyl)])
        vols = [t for d_, t in out if d_ == 3]
        voids[k] = vols[0] if len(vols) == 1 else occ.fuse([(3, vols[0])], [(3, t) for t in vols[1:]])[0][0][1]
    inner = voids if several else voids[0]
    if rb > 0:
        p = o + zb_ * a
        tools = [(3, occ.addCylinder(*p, *(lb * a), rb))]
        if ch > 0:                                                  # 45°: radius rb at depth ch, rb + ch outside
            q = o + (zb_ + lb - 0.01 - ch) * a
            tools.append((3, occ.addCone(*q, *((ch + 0.01) * a), rb, rb + ch + 0.01)))
        tools, _ = occ.cut(tools, [(3, t) for t in voids], removeTool=False)   # never into the inside air (a
                                                                    # tilted rear mount)
        cut, _ = occ.cut([(3, outer)], tools)
        vols = [t for d_, t in cut if d_ == 3]
        outer = vols[0]
    return inner, outer


@dataclass(frozen=True)
class Box:
    """A parametric box (module docstring). Lengths in m."""
    width: float
    height: float
    depth: float
    depth_top: float | None = None
    wall: float = 0.0
    bottom: float = 0.0
    braces: tuple = ()
    ports: tuple = ()
    port_size: float | None = 0.005          # mesh size on the walls around the ports (merged air)
    front: float | None = None               # inside front plane z (set from the drivers by lp.Scene)
    front_face: float | None = None          # outer front face z (set from the drivers by lp.Scene)
    front_wall: float | None = None          # the front panel's thickness when every driver is mounted (lp.Mount)
    holes: tuple = field(default=(), repr=False)   # the mounted drivers' openings (set by for_drivers)

    def __post_init__(self):
        from loudpy.model.parameters import has_references
        object.__setattr__(self, "braces", tuple(self.braces))
        object.__setattr__(self, "ports", tuple(self.ports))
        if has_references(self):                                  # lp.P: checked once resolved
            return
        if self.port_size is not None and not self.port_size > 0:
            raise ModelError(f"lp.cabinets.Box: port_size must be > 0 m (or None), got {self.port_size!r}")
        for name in ("width", "height", "depth"):
            if not getattr(self, name) > 0:
                raise ModelError(f"lp.cabinets.Box: {name} must be > 0 m, got {getattr(self, name)!r}")
        if self.front_wall is not None and not self.front_wall > 0:
            raise ModelError(f"lp.cabinets.Box: front_wall must be > 0 m, got {self.front_wall!r}")
        if self.depth_top is not None and not self.depth_top > 0:
            raise ModelError("lp.cabinets.Box: depth_top must be > 0 m")
        if self.wall < 0 or self.bottom < 0:
            raise ModelError("lp.cabinets.Box: wall and bottom thicknesses are ≥ 0")
        for b in self.braces:
            if not (b.y >= 0 and b.y + b.thickness <= self.height):
                raise ModelError(f"lp.cabinets.Box: brace at y = {b.y} m is outside the inner height")
        for p in self.ports:
            x, y = p.at
            if not (p.radius <= x <= self.width - p.radius and self.bottom + p.radius <= y + 1e-12
                    and y <= self.bottom + self.height - p.radius):
                raise ModelError(f"lp.cabinets.Box: port at {p.at} (radius {p.radius} m) is not on the front face")

    # the front planes come from the drivers (placed with at=), or the box has its own front panel (lp.Mount)
    def for_drivers(self, drivers: Sequence[PlacedDriver]) -> Box:
        """The box for the placed drivers (called by lp.Scene). Drivers placed with at= set the front planes (they
        lie on the front face, overlap neither each other nor a port); drivers placed with mount= (lp.Mount) are put
        on their panel — the box then has its own front panel (front_wall, else wall) — and the panel is opened for
        them (a hole of inside air behind them, a bore of outside air in front of a recessed / rear one)."""
        from loudpy.model.parameters import has_references
        from loudpy.scene.mount import overlap
        plain = [d for d in drivers if d.mount is None]
        mounted = [(d, m) for d in drivers if (m := d.mount) is not None]
        later = bool(mounted) and (has_references(self) or any(has_references(m) for _, m in mounted))
        if plain:
            zb, zf = _front_planes(plain)
            self._check_drivers(plain)
            for given, z, what in ((self.front, zb, "front (rear baffle plane)"),
                                   (self.front_face, zf, "front_face")):
                if given is not None and abs(given - z) > 1e-9:
                    raise ModelError(f"lp.cabinets.Box: {what} = {given} m, but the drivers' plane is z = {z} m")
        elif later:
            return self                                           # (lp.P: placed per run, lp.Scene._cabinet)
        else:                                                     # every driver mounted: the box's own front
            zb = self.front if self.front is not None else 0.0
            if self.front_wall is not None:
                zf = zb + self.front_wall
            else:
                zf = self.front_face if self.front_face is not None else zb + self.wall
        box = replace(self, front=zb, front_face=zf)
        if not mounted or later:
            return box
        holes, seen = [], []
        for d, m in mounted:
            if m.panel == "bottom":
                raise ModelError(f"driver {d.name!r}: the box stands on the ground (y = 0): no driver on its bottom")
            face = box.panel(m.panel)
            m.check(face, d.driver, d.name)
            d.frame = m.frame(face, d.driver)
            seen.append((d.name, m, d.driver, face))
            holes.append(_hole(m, face, d))
        bad = overlap(seen)
        if bad:
            raise ModelError(f"lp.cabinets.Box: {bad}")
        return replace(box, holes=tuple(holes))

    # ── its panels (lp.Mount) ───────────────────────────────────────────────────────────────────────────────
    def panel(self, name: str) -> PanelFace:
        """A panel of the box (lp.scene.mount.PanelFace): its outer face, outward normal, axes as seen from outside,
        thickness, the corners of its inner face — "front", "back", "left", "right", "top", "bottom"."""
        face = self._outer_panel(name)
        zb, _ = self._planes()
        W, b, H = self.width, self.bottom, self.height
        bz = lambda y: float(self.back_z(y))
        inner = {"front": [(0, b, zb), (W, b, zb), (W, b + H, zb), (0, b + H, zb)],
                 "back": [(W, b, bz(b)), (0, b, bz(b)), (0, b + H, bz(b + H)), (W, b + H, bz(b + H))],
                 "left": [(0, b, bz(b)), (0, b, zb), (0, b + H, zb), (0, b + H, bz(b + H))],
                 "right": [(W, b, zb), (W, b, bz(b)), (W, b + H, bz(b + H)), (W, b + H, zb)],
                 "top": [(0, b + H, zb), (W, b + H, zb), (W, b + H, bz(b + H)), (0, b + H, bz(b + H))],
                 "bottom": [(0, b, zb), (W, b, zb), (W, b, bz(b)), (0, b, bz(b))]}[name]
        return replace(face, inner=np.array(inner, float))

    def _outer_panel(self, name: str):
        from loudpy.scene.mount import PanelFace
        zb, zf = self._planes()
        W, H, b, t = self.width, self.height, self.bottom, self.wall
        X, Y, Z = np.eye(3)
        y0, y1 = 0.0, b + H + t
        zbk0, zbk1 = float(self.back_z(y0)) - t, float(self.back_z(y1)) - t   # outer back at the bottom, the top
        if name == "front":
            c = np.array([W / 2, (y0 + y1) / 2, zf])
            corners = np.array([[-t, y0, zf], [W + t, y0, zf], [W + t, y1, zf], [-t, y1, zf]])
            return PanelFace("front", c, Z, X, Y, ((W + 2 * t) / 2, (y1 - y0) / 2), zf - zb, corners)
        if name == "back":
            p0, p1 = np.array([W / 2, y0, zbk0]), np.array([W / 2, y1, zbk1])
            v = (p1 - p0) / np.linalg.norm(p1 - p0)
            n = np.cross(-X, v)
            corners = np.array([[W + t, y0, zbk0], [-t, y0, zbk0], [-t, y1, zbk1], [W + t, y1, zbk1]])
            return PanelFace("back", (p0 + p1) / 2, n / np.linalg.norm(n), -X, v,
                             ((W + 2 * t) / 2, float(np.linalg.norm(p1 - p0)) / 2), t, corners)
        if name in ("left", "right"):
            x = -t if name == "left" else W + t
            corners = np.array([[x, y0, zbk0], [x, y0, zf], [x, y1, zf], [x, y1, zbk1]])
            n, u = (-X, Z) if name == "left" else (X, -Z)
            if name == "right":
                corners = corners[[1, 0, 3, 2]]
            zc = (zf + (zbk0 + zbk1) / 2) / 2
            return PanelFace(name, np.array([x, (y0 + y1) / 2, zc]), n, u, Y,
                             ((zf - (zbk0 + zbk1) / 2) / 2, (y1 - y0) / 2), t, corners)
        if name in ("top", "bottom"):
            y, n = (y1, Y) if name == "top" else (y0, -Y)
            zbk = zbk1 if name == "top" else zbk0
            v = -Z if name == "top" else Z
            corners = np.array([[-t, y, zf], [W + t, y, zf], [W + t, y, zbk], [-t, y, zbk]])
            thick = t if name == "top" else b
            return PanelFace(name, np.array([W / 2, y, (zf + zbk) / 2]), n, X, v, ((W + 2 * t) / 2, (zf - zbk) / 2),
                             thick, corners)
        raise ModelError(f"lp.cabinets.Box: no panel {name!r} (panels: {BOX_SIDES})")

    def panels(self) -> list[str]:
        """The panels a driver can be mounted on (not the bottom: the box stands on the ground)."""
        return ["front", "top", "left", "right", "back"]

    def locate(self, point: ArrayLike, tol: float | None = None) -> tuple[str, tuple[float, float]] | None:
        """The panel a point of the box's outer surface lies on and its place there: (name, (u, v) about the
        panel's centre), or None (a click in a 3D view: Mount.moved(box.panel(name), uv) puts a driver there)."""
        tol = tol if tol is not None else 1e-3 * max(self.width, self.height, self.depth)
        return locate_on({name: self.panel(name) for name in self.panels()}, point, tol)

    def _check_drivers(self, drivers) -> None:
        from loudpy.model.parameters import P
        if any(isinstance(getattr(self, n), P) for n in ("width", "height", "bottom")):
            return                                                # the face is a parameter: checked once resolved
        ports = [p for p in self.ports if not any(isinstance(v, P) for v in (p.radius, p.wall, *p.at))]
        circles = []
        for d in drivers:
            r = float(max(d.driver.r_front if d.driver.front else 0.0, d.driver.r_rear))
            c = np.asarray(d.frame.origin, float)[:2]
            if c[0] - r < -1e-12 or c[0] + r > self.width + 1e-12 or c[1] - r < self.bottom - 1e-12 \
                    or c[1] + r > self.bottom + self.height + 1e-12:
                raise ModelError(f"lp.cabinets.Box: driver {d.name!r} (radius {r * 1e3:.0f} mm at x = {c[0]:g}, "
                                 f"y = {c[1]:g} m) is not on the front face ({self.width:g} × {self.height:g} m)")
            circles.append((d.name, c, r))
        for i, (a, ca, ra) in enumerate(circles):
            for b, cb, rb in circles[i + 1:]:
                if np.linalg.norm(ca - cb) < ra + rb - 1e-12:
                    raise ModelError(f"lp.cabinets.Box: drivers {a!r} and {b!r} overlap")
            for p in ports:
                if np.linalg.norm(ca - np.asarray(p.at, float)) < ra + p.radius + p.wall - 1e-12:
                    raise ModelError(f"lp.cabinets.Box: driver {a!r} overlaps the port at {p.at}")

    def _planes(self):
        if self.front is None or self.front_face is None:
            raise ModelError("lp.cabinets.Box: no front plane — use it in an lp.Scene (the drivers set it), or "
                             "give front= and front_face=")
        return self.front, self.front_face

    def back_z(self, y: ArrayLike) -> np.ndarray:
        """z of the inner back wall at height y (slanted when depth_top is set)."""
        zb, _ = self._planes()
        top = self.depth if self.depth_top is None else self.depth_top
        return zb - self.depth + (self.depth - top) * (np.asarray(y, float) - self.bottom) / self.height

    def wall_panels(self, points: ArrayLike, normals: ArrayLike, tol: float = 1e-4) -> tuple[list, dict]:
        """The side of the box each cavity wall point lies on (normals into the inside air): "left", "right",
        "bottom", "top", "back", "front" (None on a brace, a port tube, or the ground when the box has no bottom),
        and each side's thickness [m] (wall, bottom, the front panel between the drivers' planes; None when 0)."""
        zb, zf = self._planes()
        X, N = np.asarray(points, float), np.asarray(normals, float)
        b, H, W = self.bottom, self.height, self.width
        out: list = []
        for x, n in zip(X, N):
            k = int(np.argmax(np.abs(n)))
            side = None
            if k == 0 and n[0] > 0 and abs(x[0]) < tol:
                side = "left"
            elif k == 0 and n[0] < 0 and abs(x[0] - W) < tol:
                side = "right"
            elif k == 1 and n[1] > 0 and abs(x[1] - b) < tol:
                side = "bottom" if b > 0 else None                  # no bottom: the ground (rigid)
            elif k == 1 and n[1] < 0 and abs(x[1] - b - H) < tol:
                side = "top"
            elif k == 2 and n[2] < 0 and abs(x[2] - zb) < tol and not any(
                    np.hypot(x[0] - p.at[0], x[1] - p.at[1]) < p.radius + p.wall + tol for p in self.ports):
                side = "front"                                       # (a port's mouth is no wall)
            elif n[2] > 0 and abs(x[2] - float(self.back_z(x[1]))) < tol * 10:
                side = "back"
            out.append(side)
        t = {"left": self.wall, "right": self.wall, "top": self.wall, "back": self.wall, "bottom": self.bottom,
             "front": zf - zb}
        return out, {k: (float(v) if v and v > 0 else None) for k, v in t.items() if k in set(out)}

    def _prism(self, occ, x0, x1, y0, y1, z_front, back_offset):
        pts = [(y0, z_front), (y0, self.back_z(y0) - back_offset), (y1, self.back_z(y1) - back_offset), (y1, z_front)]
        p = [occ.addPoint(x0, float(y), float(z)) for y, z in pts]
        loop = occ.addCurveLoop([occ.addLine(p[i], p[(i + 1) % 4]) for i in range(4)])
        return [t for d, t in occ.extrude([(2, occ.addPlaneSurface([loop]))], x1 - x0, 0, 0) if d == 3][0]

    def __call__(self, occ):
        """The lp.Cabinet of the box in the current gmsh OCC model."""
        from loudpy.scene.scene import Cabinet
        zb, zf = self._planes()
        b, t, H = self.bottom, self.wall, self.height
        inner = self._prism(occ, 0.0, self.width, b, b + H, zb, 0.0)
        outer = self._prism(occ, -t, self.width + t, 0.0, b + H + t, zf, t)
        cuts = [occ.addBox(0.0, b + br.y, float(self.back_z(b + br.y + br.thickness)) - 0.01, self.width,
                           br.thickness, br.depth + 0.01) for br in self.braces]
        openings = []
        for p in self.ports:
            tube = p._tube(occ, zf, zb)
            cuts += tube or []
            openings.append(p._bore(occ, zf))
        for h in self.holes:                                      # the mounted drivers' openings in their panel
            inner, outer = _open_panel(occ, inner, outer, h)
        return Cabinet(inner=inner, cuts=cuts, outer=outer, openings=openings,
                       opening_size=self.port_size if self.ports else None)

    def corners(self, outer: bool = True) -> np.ndarray:
        """The 8 corners of the outer (or inner) box (x, y, z)."""
        zb, zf = self._planes()
        if outer:
            t = self.wall
            xs, ys, zfront, off = (-t, self.width + t), (0.0, self.bottom + self.height + t), zf, t
        else:
            xs, ys, zfront, off = (0.0, self.width), (self.bottom, self.bottom + self.height), zb, 0.0
        return np.array([(x, y, z) for x in xs for y in ys for z in (zfront, float(self.back_z(y)) - off)])

    def signature(self) -> str:
        """What the meshes depend on."""
        return "lp.cabinets.Box/1 " + repr(self) + (f" holes={self.holes!r}" if self.holes else "")

    def describe(self) -> str:
        """A short description (scene tree)."""
        slant = "" if self.depth_top is None else f"–{self.depth_top:g}"
        extra = [f"walls {self.wall:g} m"] if self.wall else []
        extra += [f"{len(self.braces)} brace(s)"] if self.braces else []
        extra += [f"{len(self.ports)} port(s)"] if self.ports else []
        return (f"Box {self.width:g} × {self.height:g} × {self.depth:g}{slant} m inside"
                + (f" ({', '.join(extra)})" if extra else ""))


@dataclass(frozen=True)
class Step:
    """A cabinet from a CAD file (module docstring)."""
    path: str | Path
    openings: tuple = ()                     # lp.cabinets.Port, or points (x, y, z) inside bore solids of the file
    inner: tuple | None = None               # a point of the inside air when the solids enclose several voids,
                                             # or several points: several inside voids (sealed chambers)
    scale: float = 1.0                       # applied after reading in metres (e.g. a file drawn at 1:10)
    translate: tuple = (0.0, 0.0, 0.0)       # applied after the scale and the rotation
    rotate: tuple = (0.0, 0.0, 0.0)          # degrees about x, then y, then z (through the origin), after the scale
    port_size: float | None = 0.005
    plug_drivers: bool = True                # close the driver holes at the drivers' positions
    ground: float | None = 0.0               # y of a rigid ground closing the bottom (None: the file is closed)
    drivers: tuple = field(default=(), repr=False, compare=False)
    holes: tuple = field(default=(), repr=False)   # the mounted drivers' openings (set by for_drivers)

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "rotate", rotation_angles(self.rotate, "lp.cabinets.Step"))
        object.__setattr__(self, "openings", tuple(o if isinstance(o, Port) else tuple(float(c) for c in o)
                                                   for o in self.openings))
        if self.inner is not None:
            pts = np.asarray(self.inner, float)
            if pts.shape != (3,) and not (pts.ndim == 2 and pts.shape[1] == 3 and len(pts)):
                raise ModelError(f"lp.cabinets.Step: inner= is a point (x, y, z) or a list of points, got {self.inner!r}")
            object.__setattr__(self, "inner", tuple(map(float, pts)) if pts.ndim == 1 else
                               tuple(tuple(map(float, p)) for p in pts))
        if isinstance(self.scale, (int, float)) and not self.scale > 0:
            raise ModelError(f"lp.cabinets.Step: scale must be > 0, got {self.scale!r}")
        if isinstance(self.port_size, (int, float)) and not self.port_size > 0:
            raise ModelError(f"lp.cabinets.Step: port_size must be > 0 m (or None), got {self.port_size!r}")
        if not self.path.exists():
            raise ModelError(f"lp.cabinets.Step: {self.path} not found")
        if self.path.suffix.lower() not in (".step", ".stp", ".iges", ".igs", ".brep", ".brp"):
            raise ModelError(f"lp.cabinets.Step: {self.path.name} is not a STEP / IGES / BREP file")

    def for_drivers(self, drivers: Sequence[PlacedDriver]) -> Step:
        """The cabinet with the placed drivers (their holes are plugged; called by lp.Scene); drivers placed with
        mount= (lp.Mount) are put on their panel (Step.panels(): a face of a file of faces, an outer face of a wall
        solid) and the panel is opened for them, as on an lp.cabinets.Box."""
        from loudpy.scene.mount import overlap
        box = replace(self, drivers=tuple(drivers))
        mounted = [(d, m) for d in drivers if (m := d.mount) is not None]
        if not mounted:
            return box
        faces = box.panel_faces()
        holes, seen = [], []
        for d, m in mounted:
            face = faces.get(m.panel)
            if face is None:
                raise ModelError(f"driver {d.name!r}: no panel {m.panel!r} on {Path(self.path).name} (its "
                                 f"panels: {', '.join(faces) or 'none flat'})")
            m.check(face, d.driver, d.name)
            d.frame = m.frame(face, d.driver)
            seen.append((d.name, m, d.driver, face))
            holes.append(_hole(m, face, d))
        bad = overlap(seen)
        if bad:
            raise ModelError(f"lp.cabinets.Step: {bad}")
        return replace(box, holes=tuple(holes))

    def inner_points(self) -> list:
        """The points of inner= as a list (none, one or several)."""
        if self.inner is None:
            return []
        return [tuple(self.inner)] if np.ndim(self.inner) == 1 else [tuple(p) for p in self.inner]

    def panel_faces(self) -> dict:
        """{panel name: lp.scene.mount.PanelFace} of the cabinet's flat panels (read once per file version)."""
        p = Path(self.path)
        return dict(_step_panels(str(p), p.stat().st_mtime, float(self.scale), tuple(map(float, self.translate)),
                                 self.rotate))

    def panels(self) -> list[str]:
        """The panels a driver can be mounted on: "face_<i>" (a file of faces) or "solid_<i>.<j>" (the outer face j
        of the wall solid i), the flat ones."""
        return list(self.panel_faces())

    def panel(self, name: str) -> PanelFace:
        """A panel of the cabinet (lp.scene.mount.PanelFace)."""
        faces = self.panel_faces()
        if name not in faces:
            raise ModelError(f"lp.cabinets.Step: no panel {name!r} (panels: {', '.join(faces) or 'none flat'})")
        return faces[name]

    def locate(self, point: ArrayLike, tol: float | None = None) -> tuple[str, tuple[float, float]] | None:
        """The panel a point of the cabinet's outer surface lies on and its place there (as lp.cabinets.Box.locate),
        or None."""
        faces = self.panel_faces()
        if not faces:
            return None
        size = max(float(np.linalg.norm(np.ptp(f.corners, axis=0))) for f in faces.values())
        return locate_on(faces, point, tol if tol is not None else 1e-3 * size)

    def _plain(self) -> list:
        """The drivers placed by at= (not mounted on a panel)."""
        return [d for d in self.drivers if getattr(d, "mount", None) is None]

    def _front(self):
        return _front_planes(self._plain()) if self._plain() else (None, None)

    def __call__(self, occ):
        """The lp.Cabinet in the current gmsh OCC model: the inside void of the file's solids (module docstring)."""
        from loudpy.geometry.gmsh_session import gmsh_module
        from loudpy.scene.scene import Cabinet
        g = gmsh_module()
        dim, solids = import_shapes(occ, self.path, self.scale, self.translate, self.rotate)   # (solids()' order)
        _zb, zf = self._front()
        bores, picked = [], set()
        for o in self.openings:
            if isinstance(o, Port):
                if zf is None:
                    raise ModelError("lp.cabinets.Step: a Port opening needs the drivers (the front face plane)")
                bores.append(o._bore(occ, zf))
            elif dim != 3:
                raise ModelError(f"lp.cabinets.Step: {self.path.name} is made of faces: name its port bores with "
                                 f"lp.cabinets.Port (a point opening is inside a solid of the file)")
            else:
                hit = [t for t in solids if t not in picked and g.model.isInside(3, t, list(map(float, o)))]
                if len(hit) != 1:
                    raise ModelError(f"lp.cabinets.Step: the opening point {tuple(o)} is inside {len(hit)} solids of "
                                     f"{self.path.name} (one expected: the bore's air)")
                picked.add(hit[0])
                bores.append(hit[0])
        walls = [t for t in solids if t not in picked]
        plugs = []
        if self.plug_drivers:
            for d in self.drivers:
                r = max(d.driver.r_rear, d.driver.r_front)
                a = d.frame.to_global(np.array([[0.0, 0.0, d.driver.z_baffle]]))[0]
                h = d.driver.z_front - d.driver.z_baffle
                if h > 0:                                          # along the driver's axis
                    plugs.append(occ.addCylinder(*a, *(h * np.asarray(d.frame.rotation, float)[:, 2]), r))
        occ.synchronize()
        tools = walls + bores + plugs
        dims = [(dim, t) for t in walls] + [(3, t) for t in bores + plugs]      # (walls: solids, or faces)
        lo_hi = np.array([g.model.getBoundingBox(d, t) for d, t in dims]).reshape(-1, 2, 3)
        lo, hi = lo_hi[:, 0].min(axis=0), lo_hi[:, 1].max(axis=0)
        m = 0.05 * float(np.linalg.norm(hi - lo))
        box = occ.addBox(*(lo - m), *(hi - lo + 2 * m))
        closers = []                                              # the ground closes a box without a bottom
        if self.ground is not None and self.ground > lo[1] - m:
            closers.append(occ.addBox(lo[0] - m, lo[1] - m, lo[2] - m, hi[0] - lo[0] + 2 * m,
                                      self.ground - lo[1] + m, hi[2] - lo[2] + 2 * m))
        _, mp = occ.fragment([(3, box)], dims + [(3, t) for t in closers])
        occ.synchronize()
        pieces = [[t for d, t in m_ if d == 3] for m_ in mp]
        solid_pieces = {t for ps in pieces[1:] for t in ps}               # tools and the ground slab
        bore_set = {t for ps in pieces[1 + len(walls):1 + len(walls) + len(bores)] for t in ps}   # air, also
        wall_pieces = {t for ps in pieces[1:1 + len(walls)] for t in ps} - bore_set           # where a wall is
        plug_pieces = {t for ps in pieces[1 + len(walls) + len(bores):1 + len(tools)] for t in ps} - bore_set
        ground_pieces = {t for ps in pieces[1 + len(tools):] for t in ps}
        voids = [t for t in pieces[0] if t not in solid_pieces]
        blo, bhi = lo - m, hi + m

        def touches_outside(t):
            b = np.array(g.model.getBoundingBox(3, t)).reshape(2, 3)
            tol = 1e-3 * m                                       # OCC boxes are enlarged by the tolerances
            return bool(np.any(np.abs(b[0] - blo) < tol) or np.any(np.abs(b[1] - bhi) < tol))
        outside = [t for t in voids if touches_outside(t)]
        inside = [t for t in voids if t not in outside]
        points = self.inner_points()
        if points:
            picked_inside = [[t for t in inside if g.model.isInside(3, t, list(p))] for p in points]
            if len(points) > 1:
                bad = [p for p, ts in zip(points, picked_inside) if len(ts) != 1]
                if bad:
                    raise MeshError(f"{self.path.name}: the point(s) {bad} of inner= are in no closed inside void")
                inside = list(dict.fromkeys(ts[0] for ts in picked_inside))
                if len(inside) != len(points):
                    raise MeshError(f"{self.path.name}: two points of inner= are in the same inside void")
            else:
                inside = picked_inside[0]
        if len(inside) != 1 and len(points) <= 1:
            if not inside:
                raise MeshError(f"{self.path.name}: no closed inside air — the cabinet is open to the outside. Name "
                                f"the port bores (openings=[lp.cabinets.Port(…) or a point inside the bore solid]); "
                                f"driver holes are closed at the drivers' positions, so check that the drivers are "
                                f"placed on the front panel (translate= moves the file)")
            vols = ", ".join(f"{occ.getMass(3, t) * 1e3:.3g} L" for t in inside)
            raise MeshError(f"{self.path.name}: {len(inside)} separate inside voids ({vols}); give inner=(x, y, z) "
                            f"a point of the one the drivers radiate into")
        inners = inside
        for d in self._plain():                                    # the drivers sit on the front panel (mounted
                                                                   # ones: checked by their lp.Mount)
            behind = d.frame.to_global(np.array([[0.0, 0.0, d.driver.z_baffle - 2e-4]]))[0]
            ahead = d.frame.to_global(np.array([[0.0, 0.0, d.driver.z_front + 2e-4]]))[0]
            if not any(g.model.isInside(3, t, behind.tolist()) for t in inners):
                raise MeshError(f"{self.path.name}: driver {d.name!r} at {np.round(d.frame.origin, 4).tolist()}: the "
                                f"point behind its baffle {np.round(behind, 4).tolist()} is not in the inside air — "
                                f"the baffle plane (z = {behind[2] + 2e-4:.4f} m) must be on the inner face of the "
                                f"front panel or in its hole (translate= moves the file)")
            if any(g.model.isInside(3, t, ahead.tolist()) for t in wall_pieces | plug_pieces):
                raise MeshError(f"{self.path.name}: driver {d.name!r}: its front (z = {ahead[2] - 2e-4:.4f} m) is "
                                f"inside the cabinet — the drivers' front plane must be the outer front face")
        keep_inner = [occ.copy([(3, t)])[0][1] for t in inners]
        keep_bores = [occ.copy([(3, t)])[0][1] for t in sorted(bore_set)]
        shell = sorted(wall_pieces | plug_pieces | bore_set | set(inners))
        fused, _ = occ.fuse([(3, shell[0])], [(3, t) for t in shell[1:]])
        outer = [t for d, t in fused if d == 3]
        occ.remove([(3, t) for t in outside + sorted(ground_pieces - wall_pieces - plug_pieces - bore_set)],
                   recursive=True)
        occ.synchronize()
        if len(outer) != 1:
            raise MeshError(f"{self.path.name}: the cabinet is {len(outer)} separate solids (expected one body)")
        inner_t, outer_t = keep_inner, outer[0]
        for h in self.holes:                                      # the mounted drivers' openings in their panel
            inner_t, outer_t = _open_panel(occ, inner_t, outer_t, h)
        return Cabinet(inner=inner_t[0] if len(inner_t) == 1 else inner_t, cuts=[], outer=outer_t, openings=keep_bores,
                       opening_size=self.port_size if keep_bores else None)

    def solids(self, occ: Occ) -> tuple[list, set]:
        """The file's solids (or faces, a file of faces or curves) in the current gmsh OCC model, scaled and
        translated: (their tags in file order, the tags of the port bores named by points in openings=)."""
        from loudpy.geometry.gmsh_session import gmsh_module
        g = gmsh_module()
        dim, solids = import_shapes(occ, self.path, self.scale, self.translate, self.rotate)
        bores = {t for o in self.openings if not isinstance(o, Port) and dim == 3 for t in solids
                 if g.model.isInside(3, t, list(map(float, o)))}
        return solids, bores

    def made_of_faces(self) -> bool:
        """Whether the file is a model of faces (or of curves: their closed loops' faces), not of solids — its walls
        then have no thickness of their own: give them one (walls(thickness=…), lp.cabinets.Panel)."""
        from loudpy.geometry import gmsh_session
        with gmsh_session() as g:
            g.model.add("loudpy_kind")
            return import_shapes(g.model.occ, self.path, self.scale, self.translate, self.rotate)[0] == 2

    def wall_panels(self, points: ArrayLike, normals: ArrayLike, samples: int = 25) -> tuple[list, dict]:
        """The solid of the file each cavity wall point lies on (normals into the inside air): its index in the file
        (0, 1, …; None on a plug, the ground or a port bore), and each solid's thickness [m] measured through it
        along the normals (the median over up to `samples` of its points). A file of faces: the face each point lies
        on, no thickness (it has none). Read in a gmsh model of its own."""
        from loudpy.geometry.gmsh_session import gmsh_module
        g = gmsh_module()
        current = g.model.getCurrent() if g.model.list() else None
        g.model.add("loudpy_panels")
        try:
            occ = g.model.occ
            solids, bores = self.solids(occ)
            X, N = np.asarray(points, float), np.asarray(normals, float)
            if not any(d == 3 and t in solids for d, t in g.model.getEntities(3)):     # a file of faces
                return _on_faces(g, solids, X), dict.fromkeys(range(len(solids)))
            N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
            size = float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0
            delta = 1e-4 * size                                          # just inside the wall
            walls = [(i, t) for i, t in enumerate(solids) if t not in bores]
            labels: list = []
            for x, n in zip(X, N):
                y = (x - delta * n).tolist()
                hit = next((i for i, t in walls if g.model.isInside(3, t, y)), None)
                labels.append(hit)
            thickness = {}
            for i, t in walls:
                idx = [k for k, lab in enumerate(labels) if lab == i]
                if not idx:
                    continue
                pick = np.asarray(idx)[np.linspace(0, len(idx) - 1, min(samples, len(idx))).astype(int)]
                lo_hi = np.array(g.model.getBoundingBox(3, t)).reshape(2, 3)
                reach = float(np.linalg.norm(lo_hi[1] - lo_hi[0]))
                values = []
                for k in pick:
                    a, b = delta, reach                                  # inside at a, outside at b
                    if not g.model.isInside(3, t, (X[k] - a * N[k]).tolist()):
                        continue
                    for _ in range(40):
                        m = 0.5 * (a + b)
                        if g.model.isInside(3, t, (X[k] - m * N[k]).tolist()):
                            a = m
                        else:
                            b = m
                    values.append(0.5 * (a + b))
                thickness[i] = float(np.median(values)) if values else None
            return labels, thickness
        finally:
            g.model.remove()
            if current:
                g.model.setCurrent(current)

    def signature(self) -> str:
        """What the meshes depend on: the file's content and the settings."""
        digest = hashlib.sha256(Path(self.path).read_bytes()).hexdigest()[:16]
        return (f"lp.cabinets.Step/1 {digest} openings={self.openings!r} inner={self.inner!r} scale={self.scale!r} "
                f"translate={tuple(self.translate)!r} port_size={self.port_size!r} plug_drivers={self.plug_drivers!r}"
                + (f" rotate={self.rotate!r}" if any(self.rotate) else "")
                + (f" holes={self.holes!r}" if self.holes else ""))

    def describe(self) -> str:
        """A short description (scene tree)."""
        return f"Step {Path(self.path).name}" + (f" ({len(self.openings)} opening(s))" if self.openings else "")


type CabinetLike = Box | Step | Callable[..., Cabinet]   # what lp.Scene takes: a ready-made cabinet, or a builder
#                                                          occ → lp.Cabinet (or (occ, parameters) → lp.Cabinet)


def locate_on(faces: Mapping[str, PanelFace], point: ArrayLike, tol: float) -> tuple[str, tuple[float, float]] | None:
    """The panel ({name: PanelFace}) a point lies on (within tol of its plane, inside its outline) and its (u, v)
    about the panel's centre: (name, (u, v)), or None."""
    x = np.asarray(point, float)
    best = None
    for name, f in faces.items():
        dist = abs(float(np.dot(x - f.centre, f.normal)))
        if dist <= tol and f.contains(f.local(x), 0.0) and (best is None or dist < best[0]):
            best = (dist, name, f.local(x))
    return None if best is None else (best[1], (float(best[2][0]), float(best[2][1])))


@functools.lru_cache(maxsize=16)
def _step_panels(path: str, mtime: float, scale: float, translate: tuple, rotate: tuple = (0.0, 0.0, 0.0)) -> tuple:
    """((name, PanelFace), …) of a CAD file's flat panels: each face of a file of faces (its normal away from the
    middle of all of them), else each outer face of a wall solid (its normal out of the solid, nothing beyond it;
    its thickness measured through the solid). In a gmsh model of its own."""
    from loudpy.geometry.gmsh_session import gmsh_module
    g = gmsh_module()
    current = g.model.getCurrent() if g.model.list() else None
    g.model.add("loudpy_step_panels")
    try:
        occ = g.model.occ
        dim, tags = import_shapes(occ, Path(path), scale, translate, rotate)
        out = []
        if dim == 2:
            middle = np.mean([occ.getCenterOfMass(2, t) for t in tags], axis=0)
            for i, t in enumerate(tags):
                f = _flat_face(g, t, f"face_{i}", lambda c, n: n if np.dot(c - middle, n) >= 0 else -n, None)
                if f is not None:
                    out.append((f.name, f))
            return tuple(out)
        lo_hi = np.array([g.model.getBoundingBox(3, t) for t in tags]).reshape(-1, 2, 3)
        lo, hi = lo_hi[:, 0].min(0), lo_hi[:, 1].max(0)
        reach, middle = float(np.linalg.norm(hi - lo)), 0.5 * (lo + hi)
        eps = 1e-5 * reach
        biggest = max(occ.getMass(2, ft) for t in tags for _, ft in g.model.getBoundary([(3, t)], oriented=False))
        for i, t in enumerate(tags):
            def outward(c, n, t=t):
                return -n if g.model.isInside(3, t, (c + eps * n).tolist()) else n
            for j, (_, ft) in enumerate(g.model.getBoundary([(3, t)], oriented=False)):
                if occ.getMass(2, ft) < 0.01 * biggest:                # (a wall's edge, a strip: no panel)
                    continue
                f = _flat_face(g, ft, f"solid_{i}.{j}", outward, (t, middle, reach))
                if f is not None:
                    out.append((f.name, f))
        return tuple(out)
    finally:
        g.model.remove()
        if current:
            g.model.setCurrent(current)


def _flat_face(g, tag, name, orient, solid):
    """A flat face as a PanelFace (None: not flat, or — solid given (its tag, the middle of the cabinet, its size) —
    not an outer face: its normal out of the solid turned toward the middle), its thickness measured through the
    solid (0: a face)."""
    from loudpy.scene.mount import PanelFace
    if g.model.getType(2, tag) != "Plane":
        return None
    occ = g.model.occ
    c = np.asarray(occ.getCenterOfMass(2, tag), float)
    uv = g.model.getParametrization(2, tag, c.tolist())
    n = np.asarray(g.model.getNormal(tag, list(uv)), float)
    n = orient(c, n / np.linalg.norm(n))
    thickness = 0.0
    if solid is not None:
        t, middle, reach = solid
        if np.dot(c - middle, n) <= 0:
            return None                                            # (an inner face: toward the cavity)
        a, b = 1e-6 * reach, reach
        if not g.model.isInside(3, t, (c - a * n).tolist()):
            return None
        for _ in range(40):
            m = 0.5 * (a + b)
            a, b = (m, b) if g.model.isInside(3, t, (c - m * n).tolist()) else (a, m)
        thickness = 0.5 * (a + b)
    up = np.array([0.0, 1.0, 0.0])
    if abs(n @ up) > 0.99:                                         # a horizontal panel: v toward the back / front
        v = np.array([0.0, 0.0, -1.0]) if n[1] > 0 else np.array([0.0, 0.0, 1.0])
    else:
        v = up - (up @ n) * n
        v /= np.linalg.norm(v)
    u = np.cross(v, n)
    corners = _outline(g, tag)
    loc = np.array([[(x - c) @ u, (x - c) @ v] for x in corners])
    half = (float(np.ptp(loc[:, 0])) / 2, float(np.ptp(loc[:, 1])) / 2)
    return PanelFace(name, c, n, u, v, half, float(thickness), corners, corners - thickness * n)


def _outline(g, tag, per_curve: int = 12) -> np.ndarray:
    """The points of a face's outer loop, in order (its largest loop: the holes left out); the loop's curves chained
    end to start (gmsh gives them without their direction)."""
    occ = g.model.occ
    _, loops = occ.getCurveLoops(tag)
    best, area = np.zeros((0, 3)), -1.0
    for curves in loops:
        runs = []
        for cv in curves:
            lo, hi = g.model.getParametrizationBounds(1, abs(int(cv)))
            s = np.linspace(lo[0], hi[0], per_curve)
            runs.append(np.asarray(g.model.getValue(1, abs(int(cv)), list(s)), float).reshape(-1, 3))
        chain = [runs.pop(0)]
        while runs:                                                # the next curve: the one starting (or ending)
            end = chain[-1][-1]                                    # where the chain ends
            k = int(np.argmin([min(np.linalg.norm(r[0] - end), np.linalg.norm(r[-1] - end)) for r in runs]))
            r = runs.pop(k)
            chain.append(r if np.linalg.norm(r[0] - end) <= np.linalg.norm(r[-1] - end) else r[::-1])
        p = np.vstack([r[:-1] for r in chain])
        c = p.mean(axis=0)
        a = float(np.linalg.norm(np.sum(np.cross(p - c, np.roll(p, -1, axis=0) - c), axis=0)))
        if a > area:
            best, area = p, a
    return best


def _on_faces(g, faces, points, tol: float | None = None) -> list:
    """The face (its index in `faces`) each point lies on, or None (farther than tol from all of them)."""
    pts = np.asarray(points, float)
    size = float(np.linalg.norm(np.ptp(pts, axis=0))) or 1.0
    tol = tol if tol is not None else 1e-3 * size
    out: list = []
    for x in pts:
        best, which = np.inf, None
        for i, t in enumerate(faces):
            y = np.asarray(g.model.getClosestPoint(2, t, x.tolist())[0], float)
            d = float(np.linalg.norm(y - x))
            if d < best:
                best, which = d, i
        out.append(which if best < tol else None)
    return out


def import_shapes(occ, path, scale: float = 1.0, translate=(0.0, 0.0, 0.0),
                  rotate=(0.0, 0.0, 0.0)) -> tuple[int, list]:
    """The shapes of a CAD file (STEP / IGES / BREP) in the current gmsh OCC model, in metres, scaled, rotated (degrees
    about x, then y, then z, through the origin) and translated:
    (3, its solids) when it has some, else (2, its faces) — a file of curves only: the faces of their closed loops
    (loudpy.geometry.loops) — in file order (MeshError when it has none of them)."""
    from loudpy.geometry.gmsh_session import gmsh_module, in_metres, max_extent, step_correction
    from loudpy.geometry.loops import fill_loops
    g = gmsh_module()
    path = Path(path)
    with in_metres(g):
        shapes = occ.importShapes(str(path), highestDimOnly=True)
    occ.synchronize()
    dim = max((d for d, _ in shapes), default=-1)
    tags = [t for d, t in shapes if d == dim]
    if dim == 1:                                                   # a wireframe: the faces of its closed loops
        dim, tags = 2, fill_loops(tags)
    if dim < 2 or not tags:
        raise MeshError(f"{path.name}: no solid, face or closed loop of curves in the file")
    dims = [(dim, t) for t in tags]
    k = step_correction(path, max_extent(g, dims))                 # (OpenCASCADE's unit state)
    if k != 1.0:
        occ.dilate(dims, 0.0, 0.0, 0.0, k, k, k)
    if float(scale) != 1.0:
        occ.dilate(dims, 0.0, 0.0, 0.0, float(scale), float(scale), float(scale))
    for axis, deg in zip(np.eye(3), rotation_angles(rotate, path.name)):
        if deg:
            occ.rotate(dims, 0.0, 0.0, 0.0, *axis, np.radians(deg))
    if any(translate):
        occ.translate(dims, *map(float, translate))
    occ.synchronize()
    return dim, tags


def rotation_angles(rotate, who: str) -> tuple:
    """rotate= as three angles in degrees (about x, y, z), ModelError otherwise."""
    try:
        out = tuple(float(a) for a in (rotate or (0.0, 0.0, 0.0)))
    except (TypeError, ValueError):
        out = ()
    if len(out) != 3:
        raise ModelError(f"{who}: rotate= takes three angles in degrees (about x, y, z), got {rotate!r}")
    return out


def import_solids(occ, path, scale: float = 1.0, translate=(0.0, 0.0, 0.0), rotate=(0.0, 0.0, 0.0)) -> list:
    """The solids of a CAD file (import_shapes; MeshError when it has none: it must hold solids)."""
    dim, tags = import_shapes(occ, path, scale, translate, rotate)
    if dim != 3:
        raise MeshError(f"{Path(path).name}: no solid in the file (it must hold solids here, e.g. a room's air)")
    return tags


def volume(cabinet: CabinetLike, drivers: Sequence[PlacedDriver] = ()) -> float:
    """The inside air volume of a cabinet (lp.cabinets.Box / Step, or a builder occ → lp.Cabinet): the inside
    minus the cuts and the openings [m³]. Drivers: placed drivers, needed for a Box without front planes."""
    from loudpy.geometry import gmsh_session
    if hasattr(cabinet, "for_drivers") and drivers:
        cabinet = cabinet.for_drivers(drivers)
    with gmsh_session() as g:
        g.model.add("volume")
        occ = g.model.occ
        cab = cabinet(occ)
        tools = [(3, t) for t in list(cab.cuts) + list(cab.openings)]
        inner = [(3, t) for t in (cab.inner if isinstance(cab.inner, list) else [cab.inner])]
        vol, _ = occ.cut(inner, tools) if tools else (inner, None)
        occ.synchronize()
        return float(sum(occ.getMass(d, t) for d, t in vol if d == 3))
