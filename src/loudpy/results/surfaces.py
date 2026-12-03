"""
3D surfaces of scene results for plotting (pyvista datasets).

    driver_surface(modes, q, frame)    deformed driver: its meridian boundary revolved, displaced by
                                       the modal amplitudes q (all azimuthal orders summed)
    driver_motion, motion_surface      the same in two parts: the motion evaluated once, then drawn
    revolve(field, order)              one axisymmetric displacement field (azimuthal order m) revolved
    revolved(field, order)             the same kept as complex amplitudes (Revolved: an instant at any phase), with
                                       its outline (corners, parts' borders, cut faces)
    cavity_grid(cavity)                linear-tetrahedron grid of a cavity mesh (P2 corner nodes)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from loudpy.geometry.frame import Frame


def driver_surface(drv, q, center=(0.0, 0.0, 0.0), theta=(0.0, 2 * np.pi),
                   n_theta=73, deformation=0.10, phase=None, u_max=None):
    """
    Deformed driver (boundary of the meridian mesh revolved over `theta`, placed at `center`:
    a translation (x0, y0[, z0]), or an lp.Frame for any orientation; θ is measured from its
    x_l axis) for the modal amplitudes q (complex, all orders summed): real part at `phase`
    (default: phase of the largest displacement), max |u| = deformation × driver diameter.
    u_max: displacement [m] mapped to that deformation and to |u| = 1 (default: the max of this
    surface); pass a common value (and phase) to draw several drivers at one scale and instant.
    Returns (pv.PolyData with point data "|u|" (normalised) and "|u| [m]", phase).
    """
    return motion_surface(driver_motion(drv, q, theta, n_theta), center, deformation, phase, u_max)


def driver_motion(drv: Any, q: np.ndarray, theta: tuple[float, float] = (0.0, 2 * np.pi), n_theta: int = 73) -> dict:
    """The complex motion of a driver's surface for the modal amplitudes q (the boundary of its meridian mesh at
    n_theta azimuths over `theta`): what driver_surface draws, evaluated once — {"drv", "edges", "nodes", "theta",
    "u": (u_r, u_θ, u_z) complex (n_nodes, n_theta)}. peak_phase(motion) and real_magnitude(motion, phase) read it,
    motion_surface(motion, …) draws it (several drivers at one instant and scale from one evaluation each)."""
    t = drv.tris
    e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    edges = uniq[cnt == 1]
    nodes = np.unique(edges)
    th = np.linspace(theta[0], theta[1], n_theta)
    return {"drv": drv, "edges": edges, "nodes": nodes, "theta": th, "u": drv.displacement(q, nodes, th)}


def peak_phase(motion: dict) -> float:
    """The phase that brings the largest displacement of a driver's motion to its real part."""
    ur, ut, uz = motion["u"]
    j = np.argmax((np.abs(ur) ** 2 + np.abs(ut) ** 2 + np.abs(uz) ** 2).ravel())
    big = max((ur.ravel()[j], ut.ravel()[j], uz.ravel()[j]), key=abs)
    return float(-np.angle(big))


def real_magnitude(motion: dict, phase: float) -> np.ndarray:
    """|u| of a driver's motion at one instant (the real part at `phase`) [m], (n_nodes, n_theta)."""
    return np.sqrt(sum(np.real(x * np.exp(1j * phase)) ** 2 for x in motion["u"]))


def motion_surface(motion: dict, center: Any = (0.0, 0.0, 0.0), deformation: float = 0.10, phase: float | None = None,
                   u_max: float | None = None) -> tuple:
    """A driver's motion (driver_motion) drawn as driver_surface draws it. Returns (pv.PolyData, phase)."""
    import pyvista as pv
    drv, edges, nodes, th = motion["drv"], motion["edges"], motion["nodes"], motion["theta"]
    n_theta = len(th)
    loc = np.full(len(drv.xy), -1)
    loc[nodes] = np.arange(len(nodes))
    if phase is None:
        phase = peak_phase(motion)
    ur, ut, uz = (np.real(x * np.exp(1j * phase)) for x in motion["u"])
    mag = np.sqrt(ur ** 2 + ut ** 2 + uz ** 2)
    ref = max(mag.max() if u_max is None else u_max, 1e-30)
    sc = deformation * 2 * drv.xy[:, 0].max() / ref
    r, z = drv.xy[nodes, 0][:, None], drv.xy[nodes, 1][:, None]
    rr = r + sc * ur
    pts = np.column_stack([(rr * np.cos(th) - sc * ut * np.sin(th)).ravel(),
                           (rr * np.sin(th) + sc * ut * np.cos(th)).ravel(),
                           (z + sc * uz).ravel()])
    if isinstance(center, Frame):
        pts = center.to_global(pts)
    else:
        pts = pts + np.array([center[0], center[1], center[2] if len(center) > 2 else 0.0])
    ia, ib = loc[edges[:, 0]], loc[edges[:, 1]]
    k = np.arange(n_theta - 1)
    quads = np.stack([np.full((len(edges), n_theta - 1), 4), ia[:, None] * n_theta + k,
                      ib[:, None] * n_theta + k, ib[:, None] * n_theta + k + 1,
                      ia[:, None] * n_theta + k + 1], axis=2)
    surf = pv.PolyData(pts, quads.reshape(-1))
    surf["|u|"] = (mag / ref).ravel()
    surf["|u| [m]"] = mag.ravel()
    return surf, phase


def cavity_grid(cav):
    """Linear-tetrahedron pyvista grid of the cavity (P2 corner nodes), point data "node"."""
    import pyvista as pv
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: cav.tets[:, :4]}, cav.nodes)
    grid["node"] = np.arange(len(cav.nodes))
    return grid


def _boundary_edges(tris):
    """Edges of a triangle mesh used by one triangle only (both faces of thin parts)."""
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    return uniq[cnt == 1]


@dataclass
class Revolved:
    """
    A 2D axisymmetric displacement revolved in 3D, kept as complex amplitudes (an instant: their real part at its
    phase): the surface at rest (pv.PolyData: the meridian's boundary revolved), the displacement at each of its
    points — `cylindrical` (n, k): the field's own components u_r, u_z (, u_θ) and `cartesian` (n, 3) —, the outline
    drawn on it (lines between its points: the meridian's corners and its parts' borders revolved, the outline of the
    cut faces) and the size (the outer diameter or the height, the larger).
    """
    surface: Any
    cylindrical: np.ndarray
    cartesian: np.ndarray
    outline: np.ndarray
    size: float


def revolved(field: Any, order: int = 0, sweep: float = 2 * np.pi, n_theta: int = 73, frame: Frame | None = None,
             corner: float = 35.0) -> Revolved:
    """
    An axisymmetric displacement field of azimuthal order m revolved over `sweep` [rad] (Revolved):
        u_r = U_r cos mθ,  u_z = U_z cos mθ,  u_θ = U_θ sin mθ  (m = 0: u_θ uniform).
    corner [°]: a turn of the meridian's boundary drawn as a circle of the outline. frame: an lp.Frame to place it.
    """
    import pyvista as pv
    mesh = field.mesh
    xy = np.asarray(mesh.coords, float)
    edges = _boundary_edges(mesh.triangles(refine=True))
    nodes = np.unique(edges)
    loc = np.full(len(xy), -1)
    loc[nodes] = np.arange(len(nodes))
    U = np.asarray(field.values).astype(complex)
    th = np.linspace(0.0, sweep, n_theta)
    m = int(order)
    c = np.cos(m * th)[None, :]
    s = np.sin(m * th)[None, :] if m > 0 else np.ones((1, n_theta))
    ur, uz = U[nodes, 0][:, None] * c, U[nodes, 1][:, None] * c
    ut = U[nodes, 2][:, None] * s if U.shape[1] > 2 else np.zeros_like(ur)
    r, z = xy[nodes, 0][:, None], xy[nodes, 1][:, None]
    rest = np.column_stack([(r * np.cos(th)).ravel(), (r * np.sin(th)).ravel(), (z + 0.0 * th).ravel()])
    cart = np.column_stack([(ur * np.cos(th) - ut * np.sin(th)).ravel(), (ur * np.sin(th) + ut * np.cos(th)).ravel(),
                            uz.ravel()])
    if frame is not None:                                            # (offsets: the frame's rotation only)
        zero = frame.to_global(np.zeros((1, 3)))
        rest = frame.to_global(rest)
        cart = (frame.to_global(cart.real) - zero) + 1j * (frame.to_global(cart.imag) - zero)
    ia, ib = loc[edges[:, 0]], loc[edges[:, 1]]
    k = np.arange(n_theta - 1)
    quads = np.stack([np.full((len(edges), n_theta - 1), 4), ia[:, None] * n_theta + k, ib[:, None] * n_theta + k,
                      ib[:, None] * n_theta + k + 1, ia[:, None] * n_theta + k + 1], axis=2)
    cyl = np.column_stack([ur.ravel(), uz.ravel()] + ([ut.ravel()] if U.shape[1] > 2 else []))
    size = max(2 * xy[:, 0].max(), float(np.ptp(xy[:, 1])))
    lines = _outline(mesh, xy, edges, loc, n_theta, full=sweep >= 2 * np.pi - 1e-9, corner=corner, size=size)
    return Revolved(pv.PolyData(rest, quads.reshape(-1)), cyl, cart, lines, size)


def _outline(mesh: Any, xy: np.ndarray, edges: np.ndarray, loc: np.ndarray, n_theta: int, full: bool, corner: float,
             size: float) -> np.ndarray:
    """Lines (m, 2) between the points of a revolved surface: a circle through each corner of the meridian's boundary
    (a turn over `corner` degrees, or a node where two parts meet) and the outline of both cut faces (none when
    revolved all round)."""
    nbrs: dict[int, list[int]] = {}
    for a, b in edges:
        nbrs.setdefault(int(a), []).append(int(b))
        nbrs.setdefault(int(b), []).append(int(a))
    parts: dict[int, set] = {}
    for name in mesh.names(2):
        for n in np.unique(mesh.triangles([name], refine=True)):
            parts.setdefault(int(n), set()).add(name)
    marked = []
    for n, nb in nbrs.items():
        if xy[n, 0] < 1e-9 * size:                                    # (on the axis: a point, not a circle)
            continue
        turn = 180.0
        if len(nb) == 2:
            d1, d2 = xy[n] - xy[nb[0]], xy[nb[1]] - xy[n]
            cosang = float(np.dot(d1, d2) / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-300))
            turn = float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
        if turn > corner or len(parts.get(n, ())) > 1:
            marked.append(loc[n])
    k = np.arange(n_theta - 1)
    rings = [np.column_stack([i * n_theta + k, i * n_theta + k + 1]) for i in marked]
    ia, ib = loc[edges[:, 0]], loc[edges[:, 1]]
    cuts = [] if full else [np.column_stack([ia * n_theta + j, ib * n_theta + j]) for j in (0, n_theta - 1)]
    out = rings + cuts
    return np.vstack(out).astype(np.int64) if out else np.zeros((0, 2), np.int64)


def revolve(field: Any, order: int = 0, sweep: float = 2 * np.pi, n_theta: int = 73, deformation: float = 0.10,
            phase: float | None = None, frame: Frame | None = None) -> Any:
    """
    3D surface of an axisymmetric displacement field (a "revolution" dataset): the boundary of the
    meridian mesh revolved over `sweep` [rad] and deformed by the field of azimuthal order m (revolved),
    real part at `phase` [rad] (default: the phase of the peak); the largest displacement is
    `deformation` × the largest dimension (outer diameter). frame: an lp.Frame to place it.
    Returns pv.PolyData with point data "|u|" (normalised to 1) and "|u| [m]".
    """
    import pyvista as pv
    rev = revolved(field, order, sweep, n_theta, frame)
    U = np.asarray(field.values)
    turn = 1.0
    if np.iscomplexobj(U):
        turn = np.exp(1j * (-np.angle(U.ravel()[np.argmax(np.abs(U))]) if phase is None else phase))
    mag = np.linalg.norm(np.real(rev.cylindrical * turn), axis=1)
    ref = max(float(mag.max()), 1e-300)
    pts = np.asarray(rev.surface.points) + (deformation * rev.size / ref) * np.real(rev.cartesian * turn)
    surf = pv.PolyData(pts, rev.surface.faces)
    surf["|u|"] = mag / ref
    surf["|u| [m]"] = mag
    return surf
