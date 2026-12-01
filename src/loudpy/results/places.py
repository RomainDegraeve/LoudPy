"""
Results on a named part of the model (lp.On): a boundary ("coil1", "fluidstructure1" — the model's boundary items,
stored with the results) or a region ("cone", or a selector of domains), for every entry; optionally reduced to one
value per entry.

    res.probe("u", at=lp.On("fluidstructure1"))              Data over (entry, s): s = distance along the boundary [m],
                                                             nodes ordered along its edges (pieces one after another)
    res.displacement(at=lp.On("coil1", reduce="mean"), component="z")    the mean u_z of the coil over the entries
    res.pressure(at=lp.On("front", reduce="integral"))      ∫ p dA over the revolved surface [Pa·m²]
    res.probe("u", at=lp.On("cone"))                         Data over (entry, node) on a region
    res.nodes_on("fluidstructure1")                          {"node_tags", "r", "z", "s", "piece"} in the same order

reduce: "mean" and "integral" over the surface (a boundary) or the volume (a region) of revolution, weight 2πr dA
(quadratic edges by Simpson's rule, quadratic triangles by their mid-edge nodes: exact for quadratic fields up to the
r factor); "max": the largest modulus.

3D scenes: a named surface of the air's FE mesh ("walls", "ground", "openings", a driver's wet faces "interface_…"
— res.air_surfaces) or a driver by its name (its wet faces in that air), the field stored with the results
(solve(…, store=)): values at the surface's nodes (a "node" dimension), or reduced — "mean" / "integral" over its
area (quadratic triangles by their mid-edge nodes), "max". Data.meta["positions"] holds the nodes' coordinates
(x, y, z; r, z in 2D) for exports one row per node and entry (Data.to_csv(path, layout="rows")).

Results whose blocks lie on different meshes (a sweep meshed per frequency band): the values at the nodes of the
first block's part, the other blocks' fields interpolated there (exact in their elements); reduced values are each
block's own (its nodes, its weights).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from loudpy.errors import ResultsError

REDUCE = (None, "mean", "integral", "max")


# ── the nodes of a place on one mesh ─────────────────────────────────────────
def _chain(edges) -> list[list[int]]:
    """Node tags of the edges ordered along the curves they form: one list per piece, from an end (a closed curve:
    from any node); each edge's inner nodes between its corners (gmsh line order: corners, then inner nodes)."""
    edges = [tuple(int(t) for t in e) for e in np.asarray(edges)]
    at: dict[int, list[int]] = {}
    for k, e in enumerate(edges):
        at.setdefault(e[0], []).append(k)
        at.setdefault(e[1], []).append(k)
    used, pieces = set(), []
    starts = [n for n, ks in at.items() if len(ks) == 1] + list(at)        # ends first, then loops
    for start in starts:
        if all(k in used for k in at[start]):
            continue
        piece, node = [start], start
        while True:
            nxt = next((k for k in at[node] if k not in used), None)
            if nxt is None:
                break
            used.add(nxt)
            e = edges[nxt]
            inner = list(e[2:])
            if e[0] == node:
                piece += inner + [e[1]]
                node = e[1]
            else:
                piece += inner[::-1] + [e[0]]
                node = e[0]
        pieces.append(piece)
    return pieces


def boundary_nodes(bd, mesh):
    """(tags in order, rows on `mesh`, s, weights 2πr ds, piece of each node) of a stored boundary {"node_tags",
    "edges"} on the mesh of a field; the edges whose nodes are not all on that mesh left out."""
    edges = np.asarray(bd["edges"])
    if edges.ndim != 2 or not len(edges):
        raise ResultsError("this boundary was stored without its edges (results written before loudpy 0.2)")
    rows = mesh.rows_of(edges.ravel(), missing="ignore").reshape(edges.shape)
    edges = edges[(rows >= 0).all(axis=1)]
    if not len(edges):
        raise ResultsError("the boundary is not on the mesh of this field")
    tags, s, seen, which = [], [], 0.0, []
    for k, piece in enumerate(_chain(edges)):
        xy = np.asarray(mesh.coords)[mesh.rows_of(np.asarray(piece)), :2]
        d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        tags += piece
        which += [k] * len(piece)
        s += list(seen + d)
        seen += d[-1]
    tags = np.asarray(tags)
    r = mesh.rows_of(tags)
    w = np.zeros(len(tags))
    pos = {int(t): i for i, t in enumerate(tags)}
    xy = np.asarray(mesh.coords)[:, :2]
    for e in edges:
        a, b = xy[mesh.rows_of(np.asarray(e[:2]))]
        length = float(np.linalg.norm(b - a))
        if len(e) == 3:                                              # Simpson: ends 1/6, middle 4/6
            parts = ((e[0], 1 / 6), (e[1], 1 / 6), (e[2], 4 / 6))
        else:
            parts = [(t, 1.0 / len(e)) for t in e]
        for t, f in parts:
            i = pos[int(t)]
            w[i] += f * length * 2 * np.pi * xy[r[i], 0]
    return tags, r, np.asarray(s), w, np.asarray(which)


def _cross(a, b):
    """The z component of a × b for 2D vectors (np.cross refuses 2D vectors since NumPy 2)."""
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


_MID = {6: (3, 4, 5)}                     # quadratic triangles: the mid-edge rule (exact for quadratics)


def _region_nodes(names, mesh):
    """(tags, rows, weights 2πr dA) of the 2D mesh groups `names`."""
    xy = np.asarray(mesh.coords)[:, :2]
    weights: dict[int, float] = {}
    for n in names:
        cells = np.asarray(mesh.groups[n].cells)
        k = cells.shape[1]
        corners = xy[mesh.rows_of(cells[:, :3].ravel())].reshape(-1, 3, 2)
        area = 0.5 * np.abs(_cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        if k == 4 or k in (8, 9):                                    # quadrilaterals: two triangles
            c4 = xy[mesh.rows_of(cells[:, :4].ravel())].reshape(-1, 4, 2)
            area = area + 0.5 * np.abs(_cross(c4[:, 2] - c4[:, 0], c4[:, 3] - c4[:, 0]))
        cols = _MID.get(k, tuple(range(3 if k in (3, 6, 10) else 4)))
        for j in cols:
            for t, a in zip(cells[:, j], area):
                weights[int(t)] = weights.get(int(t), 0.0) + a / len(cols)
    tags = np.unique(np.concatenate([np.asarray(mesh.groups[n].cells).ravel() for n in names]))
    rows = mesh.rows_of(tags)
    w = np.array([weights.get(int(t), 0.0) for t in tags]) * 2 * np.pi * xy[rows, 0]
    return tags, rows, w


def _surface_nodes(names, mesh):
    """(tags, rows, weights dA) of the face groups `names` of a 3D mesh: each node's share of the area (quadratic
    triangles: a third of each triangle's area at its mid-edge nodes — exact for quadratic fields on flat faces;
    linear ones: at its corners)."""
    X = np.asarray(mesh.coords, float)
    weights: dict[int, float] = {}
    for n in names:
        cells = np.asarray(mesh.groups[n].cells)
        c = X[mesh.rows_of(cells[:, :3].ravel())].reshape(-1, 3, 3)
        area = 0.5 * np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1)
        cols = (3, 4, 5) if cells.shape[1] >= 6 else (0, 1, 2)
        for j in cols:
            np_t = cells[:, j]
            for t, a in zip(np_t, area):
                weights[int(t)] = weights.get(int(t), 0.0) + a / 3.0
    tags = np.unique(np.concatenate([np.asarray(mesh.groups[n].cells).ravel() for n in names]))
    return tags, mesh.rows_of(tags), np.array([weights.get(int(t), 0.0) for t in tags])


def surfaces_3d(res, mesh) -> dict:
    """{name: [face groups]} a 3D scene's lp.On takes on this air mesh: its named surfaces, and each driver by its
    name (its wet faces there: "interface_driver[_j]" / "interface_front[_j]")."""
    faces = [n for n, g in mesh.groups.items() if getattr(g, "dim", 2) == 2 and len(g.cells)]
    out = {n: [n] for n in faces}
    drivers = [d["name"] for d in (getattr(res, "scene", None) or {}).get("drivers", [])]
    for j, name in enumerate(drivers):
        own = [n for n in faces if n in (f"interface_driver_{j}", f"interface_front_{j}")
               or (len(drivers) == 1 and n in ("interface_driver", "interface_front"))]
        if own and name not in out:
            out[name] = own
    return out


def _place(res, block, on, mesh):
    """("boundary" | "region", label, tags, rows, s or None, weights, piece or None) of `on` on the mesh of a field
    in a block (a 3D scene: a named surface of its air mesh, or a driver's wet faces — a "surface")."""
    from loudpy.geometry.naming import matches
    if np.asarray(mesh.coords).shape[1] == 3:
        named = surfaces_3d(res, mesh)
        if not isinstance(on, str) or on not in named:
            raise ResultsError(f"lp.On: no surface {on!r} on this air mesh (surfaces and drivers: {list(named)})")
        tags, rows, w = _surface_nodes(named[on], mesh)
        return "surface", on, tags, rows, None, w, None
    if isinstance(on, str):
        bds = res.boundaries_of(block) or res.boundaries
        hit = [n for n in bds if n == on] or [n for n in bds if matches(on, n)]
        if hit:
            if len(hit) > 1:
                bd = {"edges": np.concatenate([np.asarray(bds[n]["edges"]) for n in hit])}
            else:
                bd = bds[hit[0]]
            tags, rows, s, w, piece = boundary_nodes(bd, mesh)
            return "boundary", on, tags, rows, s, w, piece
        names = [n for n in mesh.names(2) if n == on] or [n for n in mesh.names(2) if matches(on, n)]
        if not names:
            raise ResultsError(f"lp.On: no boundary or region {on!r} (boundaries: {list(bds)}; regions: "
                               f"{mesh.names(2)})")
    else:
        from loudpy.geometry.selectors import Domains, as_selector
        sel = as_selector(on).domains(Domains.from_mesh(mesh))
        names = [n for n in mesh.names(2) if n in sel]
        if not names:
            raise ResultsError(f"lp.On: {on!r} selects no region of this mesh ({mesh.names(2)})")
        on = repr(as_selector(on))
    tags, rows, w = _region_nodes(names, mesh)
    return "region", on, tags, rows, None, w, None


# ── evaluation ───────────────────────────────────────────────────────────────
def _read(arr, rows):
    """arr[:, rows] (arrays or lazy HDF5 datasets: read at sorted rows, then put in order)."""
    order = np.unique(rows)
    sub = np.asarray(arr[:, order])
    return sub[:, np.searchsorted(order, rows)]


def room_surfaces(res) -> dict:
    """{name: TRI6 faces (rows of the room's nodes)} lp.On takes on a scene's room, its pressure from its modes
    (results that keep its walls): "room walls" (all of them), "room <wall>" (floor, ceiling, front …)."""
    room = (getattr(res, "attachments", None) or {}).get("room") or {}
    tri = np.asarray(room.get("walls_tri", np.zeros((0, 6), int)), int)
    if not len(tri):
        return {}
    of = np.asarray(room.get("walls_of", np.zeros(len(tri), int)), int)
    names = [str(n) for n in ((room.get("meta") or {}).get("wall_names") or [])]
    return {"room walls": tri, **{f"room {n}": tri[of == i] for i, n in enumerate(names) if (of == i).any()}}


def driver_parts(res) -> dict:
    """{"<driver> <part>": (driver, kind, rows, weights)} of a scene's results (its response or its modes): the named
    parts of each driver — its regions and boundaries ("woofer cone", "woofer coil" …), rows of its modes' nodes —
    for results whose drivers keep them (lp.Driver.from_modes); {} otherwise."""
    att = getattr(res, "attachments", None) or {}
    out: dict = {}
    for d in ((att.get("scene") or {}).get("meta") or {}).get("drivers") or []:
        a = att.get(d.get("modes"), {}) or {}
        meta = a.get("meta") or {}
        names, kinds = list(meta.get("part_names") or []), list(meta.get("part_kinds") or [])
        if not names or "part_ptr" not in a:
            continue
        ptr, rows, w = (np.asarray(a[k]) for k in ("part_ptr", "part_rows", "part_w"))
        for i, n in enumerate(names):
            out[f"{d['name']} {n}"] = (d["name"], str(kinds[i]), rows[ptr[i]:ptr[i + 1]].astype(np.int64),
                                       w[ptr[i]:ptr[i + 1]].astype(float))
    return out


def _driver_u(res, driver: str, rows) -> np.ndarray:
    """(n, nodes, 3) displacement (u_r, u_z, u_θ at θ = 0, the driver's frame) of a scene's driver at its modes'
    nodes `rows`, for every entry (its modal amplitudes q: per frequency, or per mode of the scene's modes)."""
    att = res.attachments
    d = next(d for d in att["scene"]["meta"]["drivers"] if d["name"] == driver)
    a = att[d["modes"]]
    U = np.asarray(a["U"])[:, rows, :]
    m, fam = np.asarray(a["m"], int), np.asarray(a["family"]).astype(str)
    q = res._stacked("q") if hasattr(res, "_stacked") else np.asarray(res.extra("q"))
    q = np.asarray(q)[:, int(d["offset"]):int(d["offset"]) + len(m)]
    a_ = np.where(fam == "s", 0.0, 1.0)                               # (cos mθ, sin mθ at θ = 0)
    b_ = np.where(fam == "s", -1.0, 0.0)                              # (u_θ: sin mθ, −cos mθ; 1 for m = 0)
    b_[m == 0] = 1.0
    return np.stack([q @ (U[:, :, 0] * a_[:, None]), q @ (U[:, :, 1] * a_[:, None]), q @ (U[:, :, 2] * b_[:, None])],
                    axis=-1)


def _values(res, name: str, on, reduce):
    """(kind, label, tags, s, weights, positions, values (n, nodes[, dpn])) of a field on a part, block by block:
    blocks on other meshes than the first (a sweep meshed per band) read at the first block's nodes when the values
    stay per node; a scene's room walls from its modes."""
    parts = driver_parts(res) if name == "u" and isinstance(on, str) else {}
    if on in parts:                               # a driver's part in a scene: its modes (u_r, u_z, u_θ at θ = 0)
        drv, kind, rows, w = parts[on]
        xy = np.asarray(res.attachments[next(d["modes"] for d in res.attachments["scene"]["meta"]["drivers"]
                                             if d["name"] == drv)]["xy"], float)
        yield kind, on, rows, None, w, xy[rows], _driver_u(res, drv, rows)
        return
    surfaces = room_surfaces(res) if name == "p" and isinstance(on, str) else {}
    if on in surfaces and "p" not in (getattr(res, "names", None) or []):
        mesh = res.room_field(float(res.frequencies[0])).mesh          # (the room's nodes: tags = rows)
        from loudpy.geometry.mesh import MeshGroup
        mesh.groups.setdefault(on, MeshGroup(on, 2, "tri6", surfaces[on]))
        tags, rows, w = _surface_nodes([on], mesh)
        psi = np.asarray(res.attachments["room"]["psi"], float)[rows]
        yield "surface", on, tags, None, w, np.asarray(mesh.coords, float)[rows], res._stacked("P_room") @ psi.T
        return
    first = None
    for b in res.blocks:
        if name not in b.fields:
            raise ResultsError(f"no field {name!r} in block {b.label!r} (fields: {list(b.fields)})")
        mesh = b.mesh_of(name)
        kind, label, tags, rows, s, w, _ = _place(res, b, on, mesh)
        here = np.asarray(mesh.coords, float)[rows]
        if reduce is None and first is not None and (len(tags) != len(first) or not np.allclose(here, first)):
            from loudpy.results.results import at_rows                 # another mesh (a sweep remeshed per band):
            v = at_rows(b.fields[name], mesh.interpolation(first))      # read at the first block's nodes
        else:
            v = _read(b.fields[name], rows)                           # (n, nodes[, dpn])
        first = here if first is None else first
        yield kind, label, tags, s, w, here, v


def evaluate(res, name: str, on, reduce: str | None = None, component: str | None = None):
    """A field on a named part for every entry (module docstring): lp.Data."""
    from loudpy.results.data import Data
    from loudpy.results.quantities import COMPONENTS, quantity
    if reduce not in REDUCE:
        raise ResultsError(f"lp.On: reduce is one of {REDUCE}, got {reduce!r}")
    parts, kind, label, first = [], None, "", None
    for kind, label, tags, s, w, here, v in _values(res, name, on, reduce):
        if reduce is None:
            first = first or (tags, s, here)
        else:
            if v.ndim == 3:
                w3 = w[None, :, None]
            else:
                w3 = w[None, :]
            if reduce == "max":
                v = np.abs(v).max(axis=1)
            elif reduce == "integral":
                v = (v * w3).sum(axis=1)
            else:
                v = (v * w3).sum(axis=1) / max(float(w.sum()), 1e-300)
        parts.append(v)
    width = max(p.shape[-1] for p in parts) if parts[0].ndim == (3 if reduce is None else 2) else 0
    if width:                                                         # vector fields: pad the missing u_theta
        parts = [np.concatenate([p, np.zeros(p.shape[:-1] + (width - p.shape[-1],), p.dtype)], axis=-1)
                 if p.shape[-1] < width else p for p in parts]
    v = np.concatenate(parts, axis=0)
    if res.real:
        v = np.real(v)
    q = quantity(name)
    vector = v.ndim == (3 if reduce is None else 2)
    if vector and component is not None:
        v, q = v[..., COMPONENTS[component]], quantity(f"{name}_{component}")
        vector = False
    coords: dict = {res.dim: res._coord()}
    positions = None
    if reduce is None and first is not None:
        tags, s, positions = first
        along = kind == "boundary" and s is not None                  # (a driver's boundary in a scene: its nodes)
        coords["s" if along else "node"] = s if along else tags
    if vector:
        coords["component"] = np.array(["r", "z", "theta"][:v.shape[-1]])
    if reduce == "max":
        q = q.part("abs") if q.complex else q
        q = dataclasses.replace(q, label=f"max |{q.label}|")
    elif reduce == "integral":
        unit = "m²" if kind in ("boundary", "surface") else "m³"
        q = dataclasses.replace(q, name=f"∫{q.name}", label=f"∫ {q.label} d{'A' if kind != 'region' else 'V'}",
                                unit=f"{q.unit}·{unit}" if q.unit else unit)
    elif reduce == "mean":
        q = dataclasses.replace(q, label=f"mean {q.label}")
    meta = res._meta(on=label, part=kind, **({"reduce": reduce} if reduce else {}),
                     **({"positions": positions} if positions is not None else {}))
    return Data(v, coords, q, label=f"{label}" + (f" ({reduce})" if reduce else ""), meta=meta)


def parts_nodes(res, field: str = "u", block: int = 0) -> dict:
    """{name: (kind "boundary" | "region", rows, weights)} of every named part of a 2D block as lp.On reads it — the
    boundaries on the field's mesh, then its regions (rows of that mesh's nodes; weights 2πr ds or 2πr dA): what a
    scene keeps of a driver's parts (lp.Driver.from_modes) to read them in 3D."""
    b = res.blocks[block]
    mesh = b.mesh_of(field)
    out: dict = {}
    for name in [*(res.boundaries_of(b) or res.boundaries or {}), *mesh.names(2)]:
        if name in out:
            continue
        try:
            kind, _, _, rows, _, w, _ = _place(res, b, name, mesh)
        except Exception:                                            # noqa: BLE001  (not on this field's mesh)
            continue
        out[name] = (kind, np.asarray(rows, np.int64), np.asarray(w, float))
    return out


def nodes_on(res, on, field: str | None = None, block: int = 0) -> dict:
    """The nodes of a named part as lp.On evaluates them (same order): node_tags, r, z, s and piece (a boundary: the
    distance along it, the index of each separate piece; None for a region), on the mesh of `field` (default: the
    first field) in `block`."""
    b = res.blocks[block]
    name = field or next(iter(b.fields))
    mesh = b.mesh_of(name)
    kind, label, tags, rows, s, w, piece = _place(res, b, on, mesh)
    xy = np.asarray(mesh.coords)[rows, :2]
    return {"node_tags": tags, "r": xy[:, 0], "z": xy[:, 1], "s": s, "piece": piece, "part": kind, "on": label}
