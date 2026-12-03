"""
Mounting a driver on a panel of a cabinet: where on the panel, tilted how, and how it sits in the panel.

    hp.place("woofer", mount=lp.Mount("front", at=(0.0, -0.05)))                      flush on the front, 5 cm below
                                                                                        the panel's centre
    hp.place("tweeter", mount=lp.Mount("top", at=(0.02, 0.0), tilt=15, toward=90))    on the top, tilted 15°
    hp.place("sub", mount=lp.Mount("front", type="rear", chamfer=0.01))              behind the front panel
    hp.place("tw", mount=lp.Mount("front", at=(0.0, 0.08), origin="top"))            centred, 8 cm below the top
    hp.place("w", mount=lp.Mount("front", at=(0.12, 0.15), origin="bottom left"))    12 cm from the left edge, 15 cm
                                                                                        up from the bottom edge

panel: a side of the cabinet ("front", "back", "left", "right", "top", "bottom" of an lp.cabinets.Box; "face_<i>" of
a STEP file of faces, "solid_<i>.<j>" an outer face of a wall solid: lp.cabinets.Step(…).panels()), seen from
outside (u to the right, v up; on the top u = +x and v toward the back, on the bottom u = +x and v toward the front).
at (a, b) [m]: where the driver's centre is, measured from `origin`, a point of the panel's outer face:
  "centre"                     a, b along u, v from the panel's centre (signed)
  "top", "bottom"              b: the distance from that edge inward; a: from the vertical centre line (signed)
  "left", "right"              a: the distance from that edge inward; b: from the horizontal centre line (signed)
  "top left", "bottom right" … a, b: the distances from the two edges of that corner, inward
(edges of the outer face, its extent along u and v). lp.cabinets.Box.locate(point) gives the panel and the place
of a point on the box (a click in a view). tilt [°]: the driver's axis turned away from the panel's normal, toward
the direction `toward` [°] in the panel (0: +v, 90: +u).

type — where the driver's planes sit (its rear baffle plane z_baffle and its front plane z_front, Driver):
  flush      the front plane on the panel's outer face (the flange let into the panel)
  surface    the baffle plane on the outer face (the flange on the panel; not tilted)
  recessed   the front plane `depth` below the outer face (a bore in front of it)
  rear       the front plane on the panel's inner face (the driver behind the panel, a bore through it)
A tilted driver sits in a sloped recess: it goes down until the highest point of its rim is on that plane, with a
bore of outside air in front of it.
cutout: the radius of the hole through the panel (default: the driver's baffle radius, or its front radius for a
bore, plus a clearance of 2 mm or 3 %); chamfer [m]: a 45° chamfer on the outer edge of the bore. The driver's frame
fills the hole from its baffle plane up (a ring as wide as the hole: the inside air ends on the baffle).

The cabinet opens the panel accordingly: the hole between the panel's inner face and the driver's baffle plane is
inside air; the bore between the driver's front plane and the outer face (recessed, rear) is outside air.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from loudpy.errors import ModelError

if TYPE_CHECKING:
    from loudpy.geometry.frame import Frame
    from loudpy.scene.driver import Driver

TYPES = ("flush", "surface", "recessed", "rear")
ORIGINS = ("centre", "top", "bottom", "left", "right", "top left", "top right", "bottom left", "bottom right")


def _clip(poly, n, c):
    """The part of a polygon (k, 2) where n · x ≥ c (Sutherland–Hodgman)."""
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        fa, fb = float(np.dot(n, a) - c), float(np.dot(n, b) - c)
        if fa >= 0:
            out.append(a)
        if fa * fb < 0:
            out.append(a + fa / (fa - fb) * (b - a))
    return np.array(out).reshape(-1, 2)


def inset(poly, d: float, into=None):
    """A convex polygon (k, 2) shrunk by d (the points at least d inside it), clipped to `into` when given."""
    poly = np.asarray(poly, float)
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    out = np.asarray(into, float) if into is not None else poly
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        t = (b - a) / max(np.linalg.norm(b - a), 1e-300)
        n = np.array([-t[1], t[0]]) if area > 0 else np.array([t[1], -t[0]])      # inward
        out = _clip(out, n, float(np.dot(n, a)) + d)
        if not len(out):
            break
    return out


@dataclass(frozen=True)
class PanelFace:
    """A panel of a cabinet: the centre of its outer face, its outward normal, its in-plane axes u, v (as seen from
    outside), its half sizes along them, its thickness, and the corners of its outer face (a polygon)."""
    name: str
    centre: np.ndarray
    normal: np.ndarray
    u: np.ndarray
    v: np.ndarray
    half: tuple
    thickness: float
    corners: np.ndarray
    inner: np.ndarray | None = None                                   # the corners of its inner face

    def extent(self) -> tuple:
        """(u_min, u_max, v_min, v_max) of the outer face about its centre [m]."""
        uv = np.array([self.local(c) for c in self.corners])
        return float(uv[:, 0].min()), float(uv[:, 0].max()), float(uv[:, 1].min()), float(uv[:, 1].max())

    def polygon(self, inner: bool = False) -> np.ndarray:
        """The outer face (or the inner face, projected) as a polygon of (u, v) about the centre."""
        pts = self.inner if inner and self.inner is not None else self.corners
        return np.array([self.local(c) for c in pts])

    def point(self, at) -> np.ndarray:
        """A point of the outer face from (u, v) about its centre."""
        return self.centre + float(at[0]) * self.u + float(at[1]) * self.v

    def local(self, x) -> np.ndarray:
        """(u, v) of a point of the face."""
        d = np.asarray(x, float) - self.centre
        return np.array([d @ self.u, d @ self.v])

    def contains(self, at, radius: float, inner: bool = False) -> bool:
        """Whether a circle of `radius` about (u, v) lies inside the outer face (the inner face, projected)."""
        pts = self.inner if inner and self.inner is not None else self.corners
        poly = np.array([self.local(c) for c in pts])
        c = np.asarray(at, float)
        n = len(poly)
        inside = False
        for i in range(n):                                            # ray casting
            a, b = poly[i], poly[(i + 1) % n]
            if (a[1] > c[1]) != (b[1] > c[1]) and c[0] < a[0] + (c[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                inside = not inside
        if not inside:
            return False
        for i in range(n):                                            # far enough from every edge
            a, b = poly[i], poly[(i + 1) % n]
            t = np.clip(np.dot(c - a, b - a) / max(np.dot(b - a, b - a), 1e-300), 0.0, 1.0)
            if np.linalg.norm(c - (a + t * (b - a))) < radius - 1e-12:
                return False
        return True


@dataclass(frozen=True)
class Mount:
    """Where and how a driver sits on a panel of the cabinet (module docstring)."""
    panel: str = "front"
    at: tuple = (0.0, 0.0)
    tilt: float = 0.0
    toward: float = 0.0
    type: str = "flush"
    depth: float = 0.0
    cutout: float | None = None
    chamfer: float = 0.0
    origin: str = "centre"

    def __post_init__(self):
        from loudpy.model.parameters import has_references
        object.__setattr__(self, "at", tuple(self.at))
        if self.type not in TYPES:
            raise ModelError(f"lp.Mount: type is one of {TYPES}, got {self.type!r}")
        if self.origin not in ORIGINS:
            raise ModelError(f"lp.Mount: origin is one of {ORIGINS}, got {self.origin!r}")
        if has_references(self):
            return
        if len(self.at) != 2:
            raise ModelError(f"lp.Mount: at is (u, v) on the panel [m], got {self.at!r}")
        if not 0.0 <= float(self.tilt) < 60.0:
            raise ModelError(f"lp.Mount: tilt is 0 … 60° from the panel's normal, got {self.tilt!r}")
        if float(self.depth) < 0 or (self.type != "recessed" and float(self.depth) != 0):
            raise ModelError("lp.Mount: depth ≥ 0, and only for type 'recessed'")
        if self.cutout is not None and not float(self.cutout) > 0:
            raise ModelError(f"lp.Mount: cutout is a radius > 0 m, got {self.cutout!r}")
        if float(self.chamfer) < 0:
            raise ModelError(f"lp.Mount: chamfer ≥ 0 m, got {self.chamfer!r}")
        if self.type == "surface" and float(self.tilt) != 0:
            raise ModelError("lp.Mount: a 'surface' mount lies on the panel (tilt 0); a tilted driver is 'flush', "
                             "'recessed' or 'rear' (it sits in a sloped recess)")

    # ── where on the panel ───────────────────────────────────────────────────────────────────────────────────
    def uv(self, face: PanelFace) -> np.ndarray:
        """The driver's centre (u, v) about the panel's centre, from `at` measured from `origin`."""
        return self.uv_of(face, self.at, self.origin)

    @staticmethod
    def uv_of(face: PanelFace, at: Sequence[float] | np.ndarray, origin: str = "centre") -> np.ndarray:
        """The point (u, v) about the panel's centre of an `at` measured from `origin`."""
        u0, u1, v0, v1 = face.extent()
        a, b = float(at[0]), float(at[1])
        u = u0 + a if "left" in origin else u1 - a if "right" in origin else a
        v = v0 + b if "bottom" in origin else v1 - b if "top" in origin else b
        return np.array([u, v])

    @staticmethod
    def at_of(face: PanelFace, uv: Sequence[float] | np.ndarray, origin: str = "centre") -> tuple:
        """`at` measured from `origin` of a point (u, v) about the panel's centre (Mount.uv_of inverted)."""
        u0, u1, v0, v1 = face.extent()
        u, v = float(uv[0]), float(uv[1])
        a = u - u0 if "left" in origin else u1 - u if "right" in origin else u
        b = v - v0 if "bottom" in origin else v1 - v if "top" in origin else v
        return (round(a, 6), round(b, 6))

    def moved(self, face: PanelFace, uv: Sequence[float] | np.ndarray) -> Mount:
        """This mount with its driver's centre on (u, v) of `face` (another panel too), measured as before."""
        from dataclasses import replace
        return replace(self, panel=face.name, at=self.at_of(face, uv, self.origin))

    def _hole_shift(self, face: PanelFace, driver: Driver) -> np.ndarray:
        """Where the driver's axis meets the panel's inner face, about where it meets the outer face (u, v)."""
        a, n = self.axis(face), face.normal
        p = face.centre - self.below(face, driver) * n
        s = float(np.dot(face.centre - face.thickness * n - p, n) / np.dot(a, n))
        return face.local(p + s * a)

    def allowed(self, face: PanelFace, driver: Driver) -> np.ndarray:
        """The polygon (u, v about the panel's centre) where the driver's centre may be: its footprint inside the
        outer face and its hole (its body, rear-mounted) inside the inner face (empty: it fits nowhere)."""
        cos = max(float(np.cos(np.deg2rad(float(self.tilt)))), 1e-6)
        out = inset(face.polygon(), self.footprint(driver) / cos)
        if face.inner is not None and len(out):
            r = float(max(driver.r_front, driver.r_rear)) if self.type == "rear" else self.hole_radius(driver)
            shift = self._hole_shift(face, driver)
            out = inset(face.polygon(inner=True) - shift, r / cos, into=out)
        return out

    def range(self, face: PanelFace, driver: Driver) -> str:
        """Where the driver may go on the panel, in the terms of `at` (from `origin`), in words."""
        poly = self.allowed(face, driver)
        if not len(poly):
            return f"it fits nowhere on the {face.name} panel"
        ats = np.array([self.at_of(face, p, self.origin) for p in poly])
        (a0, b0), (a1, b1) = ats.min(axis=0), ats.max(axis=0)
        frm = "the centre" if self.origin == "centre" else f"the {self.origin} " + \
            ("corner" if " " in self.origin else "edge")
        return f"at from {frm}: a from {a0:.3f} to {a1:.3f} m, b from {b0:.3f} to {b1:.3f} m"

    # ── the driver's frame ───────────────────────────────────────────────────────────────────────────────────
    def axis(self, face: PanelFace) -> np.ndarray:
        """The driver's axis: the panel's normal tilted `tilt` toward the direction `toward` in the panel."""
        t, w = np.deg2rad(float(self.tilt)), np.deg2rad(float(self.toward))
        d = np.cos(w) * face.v + np.sin(w) * face.u
        a = np.cos(t) * face.normal + np.sin(t) * d
        return a / np.linalg.norm(a)

    def sink(self, driver: Driver) -> float:
        """How far a tilted driver goes down so that its rim does not stand out of its plane [m]."""
        return float(max(driver.r_front, driver.r_rear)) * float(np.sin(np.deg2rad(float(self.tilt))))

    def below(self, face: PanelFace, driver: Driver) -> float:
        """How far the centre of the driver's front plane lies below the panel's outer face [m]."""
        base = {"recessed": float(self.depth), "rear": face.thickness}.get(self.type, 0.0)
        return base + (self.sink(driver) if self.type != "surface" else 0.0)

    def has_bore(self, driver: Driver) -> bool:
        """Whether outside air reaches down to the driver through the panel (recessed, rear, tilted)."""
        return self.type in ("recessed", "rear") or (self.type == "flush" and float(self.tilt) > 0)

    def front_point(self, face: PanelFace, driver: Driver | None = None) -> np.ndarray:
        """Where the driver's reference plane meets its axis (module docstring: the type's plane)."""
        d = self.below(face, driver) if driver is not None else \
            {"recessed": float(self.depth), "rear": face.thickness}.get(self.type, 0.0)
        return face.point(self.uv(face)) - d * face.normal

    def frame(self, face: PanelFace, driver: Driver) -> Frame:
        """The driver's Frame (lp.geometry.frame): origin on its axis so that its plane sits as the type says."""
        from loudpy.geometry.frame import Frame
        a = self.axis(face)
        z_ref = driver.z_baffle if self.type == "surface" else driver.z_front
        origin = self.front_point(face, driver) - z_ref * a
        return Frame.from_axis(origin, a, face.v if abs(np.dot(face.v, a)) < 0.99 else face.u)

    # ── the panel's openings ─────────────────────────────────────────────────────────────────────────────────
    @staticmethod
    def clearance(driver: Driver) -> float:
        """The gap between the driver and the edge of its hole [m]: 2 mm, or 3 % of its baffle radius."""
        return max(0.002, 0.03 * float(driver.r_rear))

    def hole_radius(self, driver: Driver) -> float:
        """The radius of the hole through the panel behind the driver (inside air up to its baffle; its frame
        fills it from there)."""
        own = float(self.cutout) if self.cutout is not None and self.type in ("flush", "surface") else 0.0
        return max(own, float(driver.r_rear) + self.clearance(driver))

    def bore_radius(self, driver: Driver) -> float:
        """The radius of the bore in front of a recessed, rear-mounted or tilted driver (outside air)."""
        own = float(self.cutout) if self.cutout is not None and self.has_bore(driver) else 0.0
        return max(own, float(max(driver.r_front, driver.r_rear)) + self.clearance(driver))

    def footprint(self, driver: Driver) -> float:
        """The radius the driver takes on the panel's outer face (its flange, its bore and chamfer)."""
        r = float(max(driver.r_front, driver.r_rear))
        if self.has_bore(driver):
            r = max(r, self.bore_radius(driver) + float(self.chamfer))
        return r

    def check(self, face: PanelFace, driver: Driver, name: str = "") -> None:
        """Refused with a message when the driver does not fit on the panel."""
        who = f"driver {name!r}" if name else "the driver"
        r = self.footprint(driver)
        if not face.contains(self.uv(face), r / max(np.cos(np.deg2rad(float(self.tilt))), 1e-6)):
            u0, u1, v0, v1 = face.extent()
            raise ModelError(f"{who} (radius {r * 1e3:.0f} mm) at {self.at} m is not inside the {face.name} panel "
                             f"({u1 - u0:.3f} × {v1 - v0:.3f} m): {self.range(face, driver)}")
        if self.type in ("flush", "recessed") and self.below(face, driver) >= face.thickness + 1e-12:
            why = f"tilted {self.tilt:g}°, it" if self.tilt else "it"
            raise ModelError(f"{who}: {why} goes {self.below(face, driver) * 1e3:.0f} mm into a "
                             f"{face.thickness * 1e3:.0f} mm panel — use type 'rear' (behind the panel)"
                             + (" or a smaller tilt" if self.tilt else ""))
        if face.inner is not None:                                    # its hole (its body) within the inner face
            a, n = self.axis(face), face.normal
            p = self.front_point(face, driver)
            s = float(np.dot(face.centre - face.thickness * n - p, n) / np.dot(a, n))
            r = float(max(driver.r_front, driver.r_rear)) if self.type == "rear" else self.hole_radius(driver)
            if not face.contains(face.local(p + s * a), r / max(np.cos(np.deg2rad(float(self.tilt))), 1e-6),
                                 inner=True):
                raise ModelError(f"{who}: its hole through the {face.name} panel (radius {r * 1e3:.0f} mm) runs into "
                                 f"another wall: {self.range(face, driver)}")
        if self.type in ("flush", "recessed") and face.thickness <= 0:
            raise ModelError(f"{who}: the {face.name} panel has no thickness (a face, or wall = 0): mount it "
                             f"'surface' (its flange on the panel) or 'rear', or give the cabinet its walls")

    def describe(self) -> str:
        """In words (the scene tree)."""
        tilt = f", tilted {self.tilt:g}°" if self.tilt else ""
        frm = "" if self.origin == "centre" else f" from the {self.origin}"
        return f"{self.type} on the {self.panel} at {tuple(round(float(x), 4) for x in self.at)} m{frm}{tilt}"


def overlap(mounts) -> str | None:
    """The first pair of drivers whose footprints overlap on a panel ([(name, Mount, driver, PanelFace)]), in
    words, with the distance needed."""
    for i, (a, ma, da, fa) in enumerate(mounts):
        for b, mb, db, fb in mounts[i + 1:]:
            gap, need = float(np.linalg.norm(ma.uv(fa) - mb.uv(fb))), ma.footprint(da) + mb.footprint(db)
            if ma.panel == mb.panel and gap < need - 1e-12:
                return (f"drivers {a!r} and {b!r} overlap on the {ma.panel} panel (centres {gap * 1e3:.0f} mm apart, "
                        f"{need * 1e3:.0f} mm needed)")
    return None


__all__ = ["Mount", "PanelFace", "TYPES", "ORIGINS", "inset", "overlap"]
