"""
loudpy.geometry.loops — faces from the closed loops of a set of curves (a wireframe of a CAD file), in the current
gmsh OCC model.

    faces = fill_loops(curve_tags)          the surface tags made

The curves are grouped by the planes they lie in; in each plane the regions their graph bounds become plane surfaces
(a loop inside another in the same plane is a hole in it: a driver's or a port's cut-out). A closed chain of curves in
no plane becomes a filled surface (occ.addSurfaceFilling). Curves in no closed loop are left as they are.
"""
from __future__ import annotations

import numpy as np


def _gmsh():
    from loudpy.geometry.gmsh_session import gmsh_module
    return gmsh_module()


def _samples(tag: int, n: int = 9) -> np.ndarray:
    """Points along a curve, from its start to its end."""
    g = _gmsh()
    lo, hi = g.model.getParametrizationBounds(1, tag)
    return np.asarray(g.model.getValue(1, tag, list(np.linspace(lo[0], hi[0], n))), float).reshape(-1, 3)


def _vertices(curves, tol):
    """{curve: (start vertex index, end vertex index)}, the vertices' coordinates and each curve's samples."""
    pts: list = []
    ends, samples = {}, {}

    def index(x):
        for i, p in enumerate(pts):
            if np.linalg.norm(p - x) < tol:
                return i
        pts.append(x)
        return len(pts) - 1
    for c in curves:
        s = _samples(c)
        samples[c] = s
        ends[c] = (index(s[0]), index(s[-1]))
    return ends, np.array(pts), samples


def _plane_of(points, tol):
    """(normal, offset) of the plane through points, or None when they are not in one plane."""
    c = points.mean(axis=0)
    _, sv, vt = np.linalg.svd(points - c)
    if sv[-1] > tol * max(1.0, np.sqrt(len(points))):
        return None
    n = vt[-1]
    n = n * (1 if n[np.argmax(np.abs(n))] > 0 else -1)                # one sign per plane
    return n, float(n @ c)


def _planes(curves, ends, samples, tol):
    """The planes holding at least a loop: [(normal, offset, curves in it)]: one from each pair of curves that meet."""
    out: list = []
    by_vertex: dict = {}
    for c, (a, b) in ends.items():
        by_vertex.setdefault(a, []).append(c)
        by_vertex.setdefault(b, []).append(c)
    for cs in by_vertex.values():
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                pl = _plane_of(np.vstack([samples[cs[i]], samples[cs[j]]]), tol)
                if pl is None or any(np.allclose(pl[0], n) and abs(pl[1] - d) < tol for n, d, _ in out):
                    continue
                inside = [c for c in curves if np.all(np.abs(samples[c] @ pl[0] - pl[1]) < tol)]
                if len(inside) >= 2:
                    out.append((pl[0], pl[1], inside))
    return out


def _faces_in_plane(normal, curves, ends, samples):
    """The bounded regions of a plane's graph: [(signed area, [(curve, forward)])] from the half-edge walk (each
    edge's direction at a vertex by its first sample step)."""
    e1 = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    to2 = lambda x: np.array([x @ e1, x @ e2])                         # noqa: E731
    half: dict = {}                                                    # vertex → [(angle, curve, forward, to)]
    for c in curves:
        a, b = ends[c]
        s = samples[c]
        if a == b:                                                     # a closed curve: a loop by itself
            continue
        da, db = to2(s[1]) - to2(s[0]), to2(s[-2]) - to2(s[-1])
        half.setdefault(a, []).append((np.arctan2(da[1], da[0]), c, True, b))
        half.setdefault(b, []).append((np.arctan2(db[1], db[0]), c, False, a))
    for around in half.values():
        around.sort(key=lambda h: h[0])
    used, faces = set(), []
    for v0, hs in half.items():
        for h0 in hs:
            if (h0[1], h0[2]) in used:
                continue
            loop, v, h = [], v0, h0
            for _ in range(4 * len(curves) + 4):
                used.add((h[1], h[2]))
                loop.append((h[1], h[2]))
                w = h[3]
                back = next(k for k, x in enumerate(half[w]) if x[1] == h[1] and x[2] != h[2])
                h = half[w][(back - 1) % len(half[w])]                 # the next edge clockwise: the face on the left
                v = w
                if (h[1], h[2]) == (h0[1], h0[2]) and v == v0:
                    break
            poly = np.vstack([np.array([to2(p) for p in (samples[c] if fwd else samples[c][::-1])[:-1]])
                              for c, fwd in loop])
            faces.append((_area(poly), loop, poly))
    for c in curves:                                                   # closed curves (a circle): their own region
        a, b = ends[c]
        if a == b:
            poly = np.array([to2(p) for p in samples[c][:-1]])
            faces.append((abs(_area(poly)), [(c, True)], poly))
    return [f for f in faces if f[0] > 1e-12]                          # counter-clockwise: bounded regions


def _area(poly) -> float:
    """Signed area of a polygon (counter-clockwise > 0)."""
    return 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))


def _holes(regions, k) -> list[int]:
    """The regions directly inside region k (its holes): inside it, smaller, and inside no other one inside it."""
    area, _, poly = regions[k]
    inner = [j for j, r in enumerate(regions) if j != k and r[0] < area and _inside(poly, r[2][0])]
    return [j for j in inner if not any(m != j and regions[m][0] > regions[j][0] and
                                        _inside(regions[m][2], regions[j][2][0]) for m in inner)]


def _inside(poly, x) -> bool:
    from matplotlib.path import Path as PolygonPath
    return bool(PolygonPath(poly).contains_point(x))


def fill_loops(curves, tol: float | None = None) -> list[int]:
    """Faces from the closed loops of the curves (module docstring); the new surface tags."""
    g = _gmsh()
    occ = g.model.occ
    occ.synchronize()
    curves = list(curves)
    if not curves:
        return []
    ends, _, samples = _vertices(curves, 1e-7)
    size = float(np.linalg.norm(np.ptp(np.vstack(list(samples.values())), axis=0))) or 1.0
    tol = tol if tol is not None else 1e-6 * size
    made, seen = [], set()
    placed = set()
    for normal, _, inplane in _planes(curves, ends, samples, tol):
        regions = sorted(_faces_in_plane(normal, inplane, ends, samples), key=lambda r: -r[0])        # outer first
        for k, (_, loop, _) in enumerate(regions):
            key = frozenset(c for c, _ in loop)
            if key in seen:
                continue
            seen.add(key)
            wires = [occ.addCurveLoop([c if fwd else -c for c, fwd in loop])]
            for j in _holes(regions, k):                               # (a hole is no face of its own)
                seen.add(frozenset(c for c, _ in regions[j][1]))
                wires.append(occ.addCurveLoop([c if fwd else -c for c, fwd in regions[j][1]]))
            made.append(occ.addPlaneSurface(wires))
            placed |= {c for c, _ in loop}
    for loop in _closed_chains([c for c in curves if c not in placed], ends):   # loops in no plane
        made.append(occ.addSurfaceFilling(occ.addCurveLoop(loop)))
    occ.synchronize()
    return made


def _closed_chains(curves, ends) -> list[list[int]]:
    """Chains of curves whose vertices all join exactly two of them, closed: [signed curve tags in order]."""
    by_vertex: dict = {}
    for c in curves:
        for v in ends[c]:
            by_vertex.setdefault(v, []).append(c)
    out, used = [], set()
    for c0 in curves:
        if c0 in used or any(len(by_vertex[v]) != 2 for v in ends[c0]):
            continue
        chain, c, v = [c0], c0, ends[c0][1]
        used.add(c0)
        while v != ends[c0][0]:
            nxt = [x for x in by_vertex[v] if x != c and x not in used]
            if len(nxt) != 1:
                break
            c = nxt[0]
            used.add(c)
            forward = ends[c][0] == v
            chain.append(c if forward else -c)
            v = ends[c][1] if forward else ends[c][0]
        if v == ends[c0][0] and len(chain) > 1:
            out.append(chain)
    return out


__all__ = ["fill_loops"]
