"""
Where a quantity is evaluated, as plain data — the places results offer, a sensible default of each, and the
selection it stands for. The same for every kind of result: 2D (r, z) and 3D scenes (x, y, z).

    kinds(res, field)          the kinds of place these results offer for a quantity read from `field` ("u", "p"):
                               point, line, arc, plane, and "on" (a named part, when the field's mesh has one)
    places(res, field)         the named parts lp.On takes for that field (2D: its boundaries, then the regions of
                               its mesh — a solid region is not offered for an air pressure; a 3D scene: the named
                               surfaces of its air mesh and its drivers, when the field is kept)
    default(res, kind, field)  a place of that kind that lies in the results (on the axis in front of the structure,
                               an arc around it, a plane across it …)
    where(spec_where, dim)     the selection (lp.Point, lp.Line, lp.Arc, lp.Plane, lp.On) of a place

    {"kind": "point", "point": [r, z]}             {"kind": "line", "start": […], "end": […], "n": 100}
    {"kind": "arc", "radius": R, "from": 0, "to": 90, "step": 2, "center": […]}
    {"kind": "plane", "origin": […], "u": […], "v": […], "n": [60, 60]}
    {"kind": "on", "name": "coil1", "reduce": None | "mean" | "integral" | "max"}
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeIs

import numpy as np

from loudpy.errors import ResultsError
from loudpy.plot.cache import MISSING, ResultCache

if TYPE_CHECKING:
    from loudpy.results.scene import SceneResults

KINDS = ("point", "line", "arc", "plane", "on")
_PLACES = ResultCache(16)                                             # the named parts of 2D results (places)
LABELS = {"point": "a point", "line": "along a line", "arc": "on an arc (angle)", "plane": "on a plane (a map)",
          "on": "on a named boundary or region"}


def where(spec_where: dict | None, dim: int):
    """The selection of a place (plain data, module docstring) for results of dimension `dim`; None: no place."""
    from loudpy.results.selection import Arc, Line, On, Plane, Point
    w = dict(spec_where or {})
    kind = w.get("kind")
    try:
        if kind is None:
            return None
        if kind == "point":
            return Point(*[float(x) for x in w["point"]])
        if kind == "line":
            return Line(np.asarray(w["start"], float), np.asarray(w["end"], float), int(w.get("n", 100)))
        if kind == "on":                                              # (several parts; clicked curves, selections)
            return On(w["name"], w.get("reduce") or None, curves=w.get("curves"), groups=w.get("groups"))
        if kind == "arc":
            lo, hi, step = float(w.get("from", 0.0)), float(w.get("to", 90.0)), float(w.get("step", 2.0))
            center = w.get("center") or [0.0] * dim
            kw = {k: w[k] for k in ("axis", "toward") if k in w}
            return Arc(float(w["radius"]), np.arange(lo, hi + 1e-9, step), np.asarray(center, float), **kw)
        if kind == "plane":
            return Plane(w["origin"], w["u"], w["v"], w.get("n", (60, 60)))
    except (KeyError, TypeError, ValueError) as e:
        raise ResultsError(f"where {kind!r}: {e} (got {w})") from None
    raise ResultsError(f"where: kind one of {KINDS}, got {kind!r}")


# ── what the results hold ────────────────────────────────────────────────────
def is_scene(res: object) -> TypeIs[SceneResults]:
    """A 3D scene's results (drivers, cavity, exterior air)."""
    from loudpy.results.scene import SceneResults
    return isinstance(res, SceneResults)


def dim_of(res) -> int:
    """2 (r, z) or 3 (x, y, z)."""
    if is_scene(res):
        return 3
    try:
        return int(np.asarray(next(iter(res.blocks[0].meshes.values())).coords).shape[1])
    except Exception:                                                # noqa: BLE001  (no mesh stored)
        return 3


def _mesh(res, field):
    """The mesh of a field in the first block (None: not stored)."""
    try:
        b = res.blocks[0]
        name = field if field in b.fields else next(iter(b.fields))
        return b.mesh_of(name)
    except Exception:                                                # noqa: BLE001  (no field stored)
        return None


def _driver_parts(res) -> dict:
    from loudpy.results.places import driver_parts
    return driver_parts(res)


def _coords(res, field) -> np.ndarray:
    """Points that lie in the results for a field: its mesh's nodes; a scene: its air (FE mesh, cavity nodes),
    else a box around its hemisphere."""
    m = _mesh(res, field)
    if m is not None and not (is_scene(res) and field == "u"):
        return np.asarray(m.coords, float)
    att = getattr(res, "attachments", None) or {}
    if is_scene(res) or att.get("room") is not None or att.get("cavity") is not None:     # (a scene's modes too)
        air = att.get("room") or att.get("cavity")                    # (a room: its air, not the box's)
        if air is not None:
            return np.asarray(air["nodes"], float)
        h = res.scene.get("hemisphere")
        if h:
            c, R = np.asarray(h["center"], float), float(h["radius"])
            return np.array([c - R, c + R])
    raise ResultsError("these results store no mesh to place a point on")


PARTS = {"driver": "a driver (its coil, its impedance)", "source": "what moves the air: the drivers, the walls, a panel",
         "panel": "the elastic walls, or one of their panels"}


def circuit_of(res):
    """The circuit a frequency response was driven by (loudpy.circuit.Circuit), None if none."""
    meta = getattr(res, "meta", None) or {}
    att = getattr(res, "attachments", None) or {}
    if getattr(res, "kind", "") != "frequency" or not (meta.get("circuit") or "circuit" in att):
        return None
    return res.circuit.circuit


def _parts(res, field: str) -> list[str]:
    """The parts a quantity read from a part takes (PARTS): a scene's drivers; what moves its air (the drivers, the
    walls, each panel); the walls and each panel — [] for results that have none to choose from."""
    if not is_scene(res):
        return []
    if field == "driver":
        return list(res.drivers)
    att = getattr(res, "attachments", None) or {}
    if field == "panel":
        panels = res.wall_panels if "walls" in att else []
        return (["walls"] + ([f"panel {p}" for p in panels] if panels != ["walls"] else [])) if panels else []
    out = []
    if "volume_disp" in (att.get("cavity") or {}) or "drive_volume_disp" in att:
        out.append("drivers")
    if "walls" in att:
        panels = res.wall_panels
        out += ["walls"] + ([f"panel {p}" for p in panels] if panels != ["walls"] else [])
    return out


def places(res, field: str | None = None) -> list[str]:
    """The named parts lp.On takes for a quantity read from `field`: 2D, the boundaries on that field's mesh, then
    its regions; a 3D scene, the named surfaces of its air mesh, then its drivers (the pressure kept); a quantity
    read from a part (PARTS: "driver", "source"), those parts."""
    if field in PARTS:
        return _parts(res, field)
    if dim_of(res) != 2:
        if field == "u" and _driver_parts(res):                       # a scene's drivers' parts ("woofer cone" …)
            return list(_driver_parts(res))
        if not is_scene(res):                                         # 3D fields on their own mesh (the walls'
            from loudpy.results.places import surfaces_3d  # modes: the walls, each panel)
            mesh = _mesh(res, field)
            return [] if mesh is None or field not in getattr(res.blocks[0], "fields", {}) else \
                list(surfaces_3d(res, mesh))
        if field != "p":
            return []
        from loudpy.results.places import room_surfaces, selections_3d, surfaces_3d
        mesh = _mesh(res, "p") if "p" in (getattr(res, "names", None) or []) else None
        fe = [] if mesh is None else [n for n in surfaces_3d(res, mesh) if n != "dtn"]
        mine = [n for n in selections_3d(res) if n not in fe] if mesh is not None else []   # (Scene.selection)
        return fe + mine + [n for n in room_surfaces(res) if n not in fe]   # (a room's walls: from its modes)
    hit = _PLACES.get(res, field)
    if hit is not MISSING:                                            # (a result's parts: a few hundred ms each time)
        return list(hit)
    return list(_PLACES.put(res, _places_2d(res, field), field))


def _places_2d(res: Any, field: str | None) -> list[str]:
    """places() of 2D results: the boundaries on every mesh of the field (a sweep meshed per band), its regions."""
    from loudpy.results.places import boundary_nodes
    mesh = _mesh(res, field)
    if mesh is None:
        return []
    blocks = [b for b in getattr(res, "blocks", []) if field is None or field in b.fields] or [None]

    def on_every_mesh(name) -> bool:                                  # (a sweep meshed per band: on each band's)
        for b in blocks:
            try:
                bds = (res.boundaries_of(b) or res.boundaries) if b is not None else res.boundaries
                boundary_nodes(bds[name], b.mesh_of(field or next(iter(b.fields))) if b is not None else mesh)
            except Exception:                                        # noqa: BLE001  (not on this field's mesh)
                return False
        return True
    out = [name for name in (getattr(res, "boundaries", {}) or {}) if on_every_mesh(name)]
    from loudpy.results.places import region_items  # the domains by their items' names (cone),
    items = region_items(res, mesh)                                   # the others by the mesh's (surface_3)
    covered = {g for groups in items.values() for g in groups}
    return out + [n for n in items if n not in out] + [n for n in mesh.names(2) if n not in out and n not in covered]


def kinds(res, field: str | None = None) -> list[str]:
    """The kinds of place these results offer for a quantity read from `field` (module docstring); a quantity read
    from a part: "on" (its parts), or none (a single one: nothing to choose)."""
    if field in PARTS or (field == "u" and _driver_parts(res)):     # (a scene's drivers: on their parts only)
        return ["on"] if places(res, field) else []
    out = ["point", "line", "arc", "plane"]
    if places(res, field):
        out.append("on")
    return out


def parts_at(res, field: str | None, point) -> list[tuple[str, float]]:
    """The named parts lp.On takes for a quantity read from `field` (places) at a point — (r, z) in 2D, (x, y, z) in
    a 3D scene: the point clicked —, nearest first: [(name, distance [m])]. 2D: a boundary by its nodes, a region
    containing the point at 0; a scene: its air's surfaces, its room's walls, its drivers' parts (the point taken in
    each driver's frame, (r, z) at its azimuth), its walls' panels, its drivers (their centres)."""
    p = np.asarray(point, float).ravel()
    names = places(res, field)
    out: list[tuple[str, float]] = []
    if not names:
        return out

    def nearest(X) -> float:                                          # (the nearest of points (n, d) to p)
        X = np.asarray(X, float)
        return float(np.min(np.linalg.norm(X - p[None, :X.shape[1]], axis=1))) if len(X) else np.inf

    if dim_of(res) == 2 and len(p) == 2:
        from loudpy.results.places import nodes_on
        mesh = _mesh(res, field)
        bds = set(getattr(res, "boundaries", {}) or {})
        for n in names:
            if n in bds:
                d = nodes_on(res, n, field)
                out.append((n, nearest(np.column_stack([d["r"], d["z"]]))))
            elif mesh is not None and n in mesh.groups:
                cells = np.asarray(mesh.groups[n].cells)
                C = np.asarray(mesh.coords, float)[mesh.rows_of(cells[:, :3].ravel())].reshape(-1, 3, 2)
                a, b, c = C[:, 0], C[:, 1], C[:, 2]
                det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
                with np.errstate(divide="ignore", invalid="ignore"):
                    l1 = ((b[:, 0] - p[0]) * (c[:, 1] - p[1]) - (c[:, 0] - p[0]) * (b[:, 1] - p[1])) / det
                    l2 = ((c[:, 0] - p[0]) * (a[:, 1] - p[1]) - (a[:, 0] - p[0]) * (c[:, 1] - p[1])) / det
                inside = np.any((l1 >= -1e-9) & (l2 >= -1e-9) & (1 - l1 - l2 >= -1e-9))
                out.append((n, 0.0 if inside else nearest(C.reshape(-1, 2))))
        return sorted(out, key=lambda t: t[1])
    if not is_scene(res) and field == "u" and not _driver_parts(res):  # (a scene's walls' modes: their mesh)
        from loudpy.results.places import surface_nodes, surfaces_3d
        mesh = _mesh(res, field)
        for n, groups in (surfaces_3d(res, mesh) if mesh is not None else {}).items():
            if n in names:
                _, rows, _ = surface_nodes(groups, mesh)
                out.append((n, nearest(np.asarray(mesh.coords, float)[rows])))
        return sorted(out, key=lambda t: t[1])
    from loudpy.geometry.frame import Frame
    from loudpy.results.places import driver_parts, room_surfaces, surface_nodes, surfaces_3d
    att = getattr(res, "attachments", None) or {}
    drivers = ((att.get("scene") or {}).get("meta") or {}).get("drivers") or []
    frames = {d["name"]: Frame(d["origin"], np.asarray(d["rotation"])) for d in drivers}
    if field == "u":
        for n, (drv, _, rows, _) in driver_parts(res).items():
            local = frames[drv].to_local(p[None, :])[0]
            rz = np.array([np.hypot(local[0], local[1]), local[2]])
            xy = np.asarray(att[next(d["modes"] for d in drivers if d["name"] == drv)]["xy"], float)[rows]
            out.append((n, float(np.min(np.linalg.norm(xy - rz, axis=1)))))
    elif field == "p":
        mesh = _mesh(res, "p") if "p" in (getattr(res, "names", None) or []) else None
        if mesh is not None:
            for n, groups in surfaces_3d(res, mesh).items():
                if n in names:
                    _, rows, _ = surface_nodes(groups, mesh)
                    out.append((n, nearest(np.asarray(mesh.coords, float)[rows])))
        room = att.get("room") or {}
        for n, tri in room_surfaces(res).items():
            out.append((n, nearest(np.asarray(room["nodes"], float)[np.unique(tri)])))
    elif field in ("panel", "source") and "walls" in att:
        w = att["walls"]
        X = np.asarray(w["nodes"], float)
        cells = np.asarray(w["cells"])
        labels = np.asarray(w["panel"]).astype(str) if "panel" in w else np.full(len(cells), "walls")
        centres = X[cells[:, :3]].mean(axis=1)
        k = int(np.argmin(np.linalg.norm(centres - p, axis=1)))
        dist = float(np.linalg.norm(centres[k] - p))
        for n in names:
            if n == f"panel {labels[k]}":
                out.append((n, dist))
            elif n == "walls":
                out.append((n, dist * (1 + 1e-9)))                    # (the panel first, then all the walls)
    if field in ("driver", "source"):
        for n in names:
            if n in frames:
                out.append((n, float(np.linalg.norm(np.asarray(frames[n].origin, float) - p))))
            elif n == "drivers" and frames:
                out.append((n, min(float(np.linalg.norm(np.asarray(f.origin, float) - p)) for f in frames.values())))
    return sorted(out, key=lambda t: t[1])


# ── defaults ─────────────────────────────────────────────────────────────────
def _structure_top(res, X) -> float:
    """The highest z (2D) / y-or-z (3D) of the structure on the axis: the u mesh's top, else the lowest point."""
    u = _mesh(res, "u") if not is_scene(res) else None
    if u is not None:
        return float(np.asarray(u.coords)[:, -1].max())
    return float(X[:, -1].min())


def _structure_size(res) -> float:
    """The largest extent of the structure (the u mesh) [m], 0 without one."""
    u = _mesh(res, "u") if not is_scene(res) else None
    if u is None or "u" not in getattr(res.blocks[0], "fields", {}):
        return 0.0
    c = np.asarray(u.coords, float)
    return float(np.ptp(c, axis=0).max())


def _in_front(res, X) -> np.ndarray:
    """A point in front of a scene's first driver, on its axis: 1 m out, or 60 % of the way to the air's bound."""
    d = res.scene["drivers"][0]
    o, a = np.asarray(d["origin"], float), np.asarray(d["rotation"], float)[:, 2]
    lo, hi = X.min(axis=0), X.max(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.where(a > 1e-9, (hi - o) / a, np.where(a < -1e-9, (lo - o) / a, np.inf))
    return o + a * min(1.0, 0.6 * float(np.min(steps)))


def _centre(res, X) -> np.ndarray:
    if is_scene(res):
        h = res.scene.get("hemisphere")
        if h:
            return np.asarray(h["center"], float)
        if "room" in res.attachments and res.scene.get("drivers"):
            return _in_front(res, X)                                   # (in a room: where one listens)
        return 0.5 * (X.min(axis=0) + X.max(axis=0))
    if X.shape[1] == 3:                                               # (a scene's modes: the middle of its air)
        return 0.5 * (X.min(axis=0) + X.max(axis=0))
    return np.array([0.0, _structure_top(res, X)])


def default(res, kind: str, field: str | None = None) -> dict:
    """A place of that kind lying in the results, for a quantity read from `field` (module docstring)."""
    X = _coords(res, field)
    lo, hi = X.min(axis=0), X.max(axis=0)
    size = float(np.linalg.norm(hi - lo)) or 1.0
    c = _centre(res, X)
    d = len(lo)
    if kind == "on" and field in PARTS:
        names = places(res, field)
        if not names:
            raise ResultsError(f"no {PARTS[field].split(' (')[0].split(':')[0]} to choose in these results")
        return {"kind": "on", "name": names[0]}
    if kind == "on":
        names = places(res, field)
        if not names:
            raise ResultsError("these results have no named boundary or region on this field's mesh")
        if is_scene(res):                                             # a scene: its walls, else its first driver
            return {"kind": "on", "name": "walls" if "walls" in names else names[0]}
        bds = [n for n in names if n in (getattr(res, "boundaries", {}) or {})]
        if bds:
            bd = res.boundaries
            big = max(bds, key=lambda n: len(np.asarray(bd[n].get("node_tags", []))))
            return {"kind": "on", "name": big}
        return {"kind": "on", "name": names[0]}
    if d == 2:
        top = _structure_top(res, X)
        in_air = field == "p" and hi[1] > top
        S = _structure_size(res) or size                               # places near the structure, not across a
        z = top + min(0.5 * (hi[1] - top), 2.0 * S) if in_air else top  # far-reaching air (a PML, 9 m of air)
        point = _nearest(X, [0.0, z])
        if kind == "point":
            return {"kind": "point", "point": point}
        if kind == "line":
            start = _nearest(X, [0.0, lo[1] if not in_air else top])
            return {"kind": "line", "start": start, "end": point if point != start else _nearest(X, [0.0, hi[1]]),
                    "n": 100}
        if kind == "arc":
            reach = float(min(hi[0], hi[1] - top, top - lo[1] if lo[1] < top else hi[1] - top))
            R = min(0.8 * reach, 5.0 * S) if in_air and reach > 0 else 0.4 * size
            to = 180.0 if lo[1] < top - 0.5 * R else 90.0
            return {"kind": "arc", "radius": round(R, 5), "from": 0.0, "to": to, "step": 2.0,
                    "center": [0.0, round(top, 6)]}
        if kind == "plane":
            r1 = min(float(hi[0]), 5.0 * S)
            z0, z1 = max(float(lo[1]), top - 3.0 * S), min(float(hi[1]), top + 5.0 * S)
            return {"kind": "plane", "origin": [0.0, round(z0, 6)], "u": [round(r1, 6), 0.0],
                    "v": [0.0, round(z1 - z0, 6)], "n": [60, 80]}
    else:
        if kind == "point":
            h = res.scene.get("hemisphere") if is_scene(res) else None
            p = c + np.r_[0.0, 0.0, 0.5 * float(h["radius"])] if h else c
            return {"kind": "point", "point": [round(float(x), 6) for x in p]}
        if kind == "line":
            a, b = c.copy(), c.copy()
            a[2], b[2] = lo[2], hi[2]
            return {"kind": "line", "start": [float(x) for x in a], "end": [float(x) for x in b], "n": 100}
        room = is_scene(res) and "room" in res.attachments and res.scene.get("drivers")
        if kind == "arc":
            h = res.scene.get("hemisphere") if is_scene(res) else None
            R = 1.5 * float(h["radius"]) if h else \
                0.4 * float(np.min(hi - lo)) if is_scene(res) else 0.4 * size    # (no outside air: in the cavity)
            if room:                                                  # around the driver, through the listener
                o = np.asarray(res.scene["drivers"][0]["origin"], float)
                R, c = float(np.linalg.norm(c - o)), o
            return {"kind": "arc", "radius": round(R, 4), "from": -90.0, "to": 90.0, "step": 2.0,
                    "center": [float(x) for x in c], "axis": "z", "toward": "x"}
        if kind == "plane":                                           # across x, through the centre
            h = res.scene.get("hemisphere") if is_scene(res) else None
            span = (hi - lo) * 1.1
            origin = np.array([c[0], c[1] - 0.5 * span[1], c[2] - 0.5 * span[2]])
            if room:                                                  # the whole room, through the driver's x
                span, origin = hi - lo, np.array([c[0], lo[1], lo[2]])
            if h:                                                     # a half-space: from the ground up
                up = int(h.get("up", 1))
                origin[up] = float(h["center"][up])
                span[up] = 1.1 * (hi[up] - origin[up]) if hi[up] > origin[up] else span[up]
            return {"kind": "plane", "origin": [round(float(x), 6) for x in origin], "u": [0.0, round(float(span[1]), 6), 0.0],
                    "v": [0.0, 0.0, round(float(span[2]), 6)], "n": [30, 30]}     # (3D: 900 points, minutes saved)
    raise ResultsError(f"no default place of kind {kind!r} (kinds: {KINDS})")


def _nearest(X, p) -> list:
    """The mesh node nearest a point (so a default point is in the results)."""
    k = int(np.argmin(np.linalg.norm(X - np.asarray(p, float), axis=1)))
    return [round(float(x), 6) for x in X[k]]


__all__ = ["circuit_of", "KINDS", "LABELS", "where", "kinds", "places", "default", "dim_of", "is_scene"]
