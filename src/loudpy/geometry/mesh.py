"""
Mesh: one data model for 2D (axisymmetric meridian) and 3D meshes.

    nodes   : node_tags (n,), coords (n, dim)
    groups  : {name: MeshGroup(name, dim, cell_type, cells)} — cells hold node tags

The 2D mesher (meshing2d) and the 3D builders (meshing3d) both produce it.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import pyvista as pv
    import scipy.sparse as sp

    from loudpy.geometry.meshing2d import MeshPart, NodeSet

CELL_TYPES = {"line2": (1, 2), "line3": (1, 3), "line4": (1, 4), "tri3": (2, 3), "tri6": (2, 6),
              "tri10": (2, 10), "quad4": (2, 4), "quad9": (2, 9), "tet4": (3, 4), "tet10": (3, 10),
              "tet20": (3, 20)}                                     # name: (dim, nodes per cell)
_SUB_TRI6 = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])   # gmsh TRI6 → 4 linear triangles
# linear sub-triangles through every node (plotting / interpolation), gmsh node layouts
_SUB_CELLS = {
    6: _SUB_TRI6,
    10: np.array([[0, 3, 8], [3, 4, 9], [3, 9, 8], [4, 1, 5], [4, 5, 9], [8, 9, 7], [9, 6, 7], [9, 5, 6],
                  [7, 6, 2]]),                                       # TRI10 → 9
    4: np.array([[0, 1, 2], [0, 2, 3]]),                             # QUAD4 → 2
    9: np.array([[0, 4, 8], [0, 8, 7], [4, 1, 5], [4, 5, 8], [7, 8, 6], [7, 6, 3], [8, 5, 2],
                 [8, 2, 6]]),                                        # QUAD9 → 8
}
_CORNERS = {3: 3, 6: 3, 10: 3, 4: 4, 9: 4}
SUB_TET10 = np.array([[0, 4, 6, 7], [4, 1, 5, 9], [6, 5, 2, 8], [7, 9, 8, 3],
                      [4, 8, 5, 6], [4, 8, 6, 7], [4, 8, 7, 9], [4, 8, 9, 5]])   # gmsh TET10 → 8 linear tetrahedra


@dataclass(frozen=True)
class MeshGroup:
    """A named group of cells of one type: name, dimension, cell type ("tri6", "line3", "tet10"…) and
    the cells as node tags (n_cells, nodes per cell)."""
    name: str
    dim: int
    cell_type: str
    cells: np.ndarray                  # (n_cells, nodes per cell) node tags

    @property
    def node_tags(self) -> np.ndarray:
        """Sorted node tags used by the cells of the group."""
        return np.unique(self.cells)

    def __len__(self) -> int:
        return len(self.cells)


@dataclass
class Mesh:
    """A mesh: node tags, coordinates (n, dim) and named cell groups (MeshGroup); `path` is the file it
    was read from or written to."""
    node_tags: np.ndarray              # (n,)
    coords: np.ndarray                 # (n, dim)
    groups: dict[str, MeshGroup] = field(default_factory=dict)
    path: str | None = None            # file it was read from / written to

    @property
    def dim(self) -> int:
        """Spatial dimension of the coordinates (2: r–z section, 3: 3D)."""
        return self.coords.shape[1]

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.node_tags)

    def names(self, dim: int | None = None) -> list[str]:
        """Names of the groups (of one dimension when dim is given)."""
        return [n for n, g in self.groups.items() if dim is None or g.dim == dim]

    def rows_of(self, tags: ArrayLike, missing: str = "raise") -> np.ndarray:
        """
        Row indices (into node_tags / coords) of node tags, same shape. A tag that is not a node of this mesh raises
        MeshError (listing a few of them); missing="ignore" gives −1 for them instead (when the caller means it).
        """
        return self._rows(tags, missing)

    def grid(self) -> pv.UnstructuredGrid:
        """The mesh as a pyvista UnstructuredGrid of linear cells through every node — a TET10 as 8 tetrahedra, a P2
        triangle as 4 —, the volume cells when it has some, else its surfaces; 2D coordinates at z = 0. No data: VTK
        files and views add theirs (point data in the order of the nodes)."""
        import pyvista as pv
        pts = np.asarray(self.coords, float)
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(len(pts))])
        tets = [g.cells for g in self.groups.values() if g.cell_type == "tet10"]
        if tets:
            rows = self.rows_of(np.vstack(tets))[:, SUB_TET10].reshape(-1, 4)
            return pv.UnstructuredGrid({pv.CellType.TETRA: rows}, pts)
        return pv.UnstructuredGrid({pv.CellType.TRIANGLE: self.triangles(refine=True)}, pts)

    def triangles(self, groups: Sequence[str] | None = None, refine: bool = False) -> np.ndarray:
        """
        (n, 3) linear triangles (row indices) of the 2D groups (all, or the named ones), for plotting
        and interpolation: the corner triangles, or with refine=True the 4 sub-triangles of each
        6-node triangle through its mid-side nodes (smoother, uses every node).
        """
        names = [n for n in (groups or self.names(2)) if self.groups[n].dim == 2]
        if not names:
            return np.zeros((0, 3), np.int64)
        out = []
        for n in names:
            cells = self.groups[n].cells
            k = cells.shape[1]
            if refine and k in _SUB_CELLS:
                cells = cells[:, _SUB_CELLS[k]].reshape(-1, 3)
            elif _CORNERS.get(k) == 4:                                 # quadrilaterals: 2 triangles
                cells = cells[:, _SUB_CELLS[4]].reshape(-1, 3)
            out.append(self.rows_of(cells[:, :3]))
        return np.vstack(out)

    @overload
    def interpolation(self, points: ArrayLike, gradient: Literal[False] = False,
                      outside: str = "nearest") -> sp.csr_matrix: ...

    @overload
    def interpolation(self, points: ArrayLike, gradient: Literal[True],
                      outside: str = "nearest") -> tuple[sp.csr_matrix, list[sp.csr_matrix]]: ...

    @overload
    def interpolation(self, points: ArrayLike, gradient: bool,
                      outside: str = "nearest") -> sp.csr_matrix | tuple[sp.csr_matrix, list[sp.csr_matrix]]: ...

    def interpolation(self, points: ArrayLike, gradient: bool = False,
                      outside: str = "nearest") -> sp.csr_matrix | tuple[sp.csr_matrix, list[sp.csr_matrix]]:
        """
        Sparse (n_points, n_nodes) matrix W with values(points) = W @ nodal values, exact for the mesh's own
        elements: each point is located in a cell of the mesh's dimension (KD-tree on the cell centres, then
        the reference coordinates by Newton on the isoparametric map, curved cells included) and weighted by
        that cell's Lagrange basis (P1–P3 triangles, Q1–Q2 quadrilaterals, P1–P3 tetrahedra). A point in no
        cell takes the value of the nearest node (outside="nearest"), or NaN (outside="nan": a map that stops at
        the mesh's edge).

        gradient=True: also the gradient matrices [W_0, …, W_dim-1] (∂/∂r, ∂/∂z in 2D; ∂/∂x, ∂/∂y, ∂/∂z in 3D)
        of the field in the cell containing each point (zero for points in no cell).
        """
        import scipy.sparse as sp
        pts = np.atleast_2d(np.asarray(points, float))[:, :self.dim]
        n = len(pts)
        rows, cols, vals = [], [], []
        found = np.zeros(n, bool)
        grad: list | None = [([], [], []) for _ in range(self.dim)] if gradient else None
        if self.n_nodes and not gradient:                  # a point on a node: that node's value, exactly
            from scipy.spatial import cKDTree
            d, near = cKDTree(self.coords).query(pts)
            on_node = d <= 1e-12 * max(self._scale, 1e-300)
            rows += list(np.flatnonzero(on_node))
            cols += list(near[on_node])
            vals += [1.0] * int(on_node.sum())
            found |= on_node
        by_nodes: dict[int, list] = {}
        for g in self.groups.values():
            if g.dim == self.dim and len(g):
                by_nodes.setdefault(np.asarray(g.cells).shape[1], []).append(np.asarray(g.cells))
        for k, lst in by_nodes.items():
            todo = np.flatnonzero(~found)
            if not len(todo):
                break
            R = self._rows(np.vstack(lst))
            cell, W, G = _locate(self.coords[R], self.dim, k, pts[todo], self._scale)
            for j, (i, c, w) in enumerate(zip(todo, cell, W)):
                if c >= 0:
                    rows += [i] * k
                    cols += list(R[c])
                    vals += list(w)
                    found[i] = True
                    if grad is not None:
                        for d in range(self.dim):
                            grad[d][0].extend([i] * k)
                            grad[d][1].extend(R[c])
                            grad[d][2].extend(G[j, :, d])
        if outside not in ("nearest", "nan"):
            raise ValueError(f"outside: 'nearest' or 'nan', got {outside!r}")
        for i in np.flatnonzero(~found):
            rows.append(i)
            cols.append(self.nearest(pts[i]) if outside == "nearest" else 0)
            vals.append(1.0 if outside == "nearest" else np.nan)
        W = sp.csr_matrix((vals, (rows, cols)), shape=(n, self.n_nodes))
        if grad is None:
            return W
        return W, [sp.csr_matrix((v, (r, c)), shape=(n, self.n_nodes)) for r, c, v in grad]

    @property
    def _scale(self) -> float:
        return float(np.linalg.norm(np.ptp(self.coords, axis=0))) if self.n_nodes else 1.0

    def _rows(self, tags, missing: str = "raise") -> np.ndarray:
        """Rows of node tags (rows_of): vectorised, strict unless missing="ignore" (−1 for unknown tags)."""
        from loudpy.errors import MeshError
        tags = np.asarray(tags)
        if not hasattr(self, "_sorted_tags"):
            order = np.argsort(self.node_tags, kind="stable")
            object.__setattr__(self, "_sorted_tags", (order, np.asarray(self.node_tags)[order]))
        order, st = self._sorted_tags  # type: ignore[attr-defined]   # cached on the frozen instance
        flat = tags.ravel()
        if not len(st):
            if len(flat) and missing != "ignore":
                raise MeshError(f"node tags {flat[:5].tolist()} looked up in an empty mesh")
            return np.full(tags.shape, -1, dtype=np.int64)
        idx = np.clip(np.searchsorted(st, flat), 0, len(st) - 1)
        rows = order[idx].astype(np.int64)
        found = st[idx] == flat
        if not found.all():
            if missing == "raise":
                bad = np.unique(flat[~found])
                raise MeshError(f"{len(bad)} node tag(s) not in the mesh ({self.n_nodes} nodes, tags "
                                f"{int(st[0])}…{int(st[-1])}): {bad[:8].tolist()}{' …' if len(bad) > 8 else ''}")
            if missing != "ignore":
                raise ValueError(f"missing must be 'raise' or 'ignore', got {missing!r}")
            rows[~found] = -1
        return rows.reshape(tags.shape)

    def nearest(self, point: ArrayLike) -> int:
        """Row of the node nearest to `point`."""
        return int(np.argmin(np.linalg.norm(self.coords - np.asarray(point, float)[:self.dim], axis=1)))

    def coords_of(self, tags: ArrayLike) -> np.ndarray:
        """Coordinates of node tags (MeshError for a tag not in the mesh)."""
        return self.coords[self._rows(tags).ravel()].reshape(np.shape(tags) + (self.dim,))

    @property
    def _positions(self) -> dict[int, int]:
        if not hasattr(self, "_pos_cache"):
            object.__setattr__(self, "_pos_cache", {int(t): i for i, t in enumerate(self.node_tags)})
        return self._pos_cache  # type: ignore[attr-defined]

    def __repr__(self) -> str:
        by_dim = {d: len(self.names(d)) for d in sorted({g.dim for g in self.groups.values()})}
        return f"Mesh({self.n_nodes} nodes, dim {self.dim}, groups per dim {by_dim}, path={self.path!r})"

    # ── builders ───────────────────────────────────────────────────────────
    @classmethod
    def from_axisymmetric(cls, domains: Iterable[MeshPart], boundaries: Iterable[MeshPart], nodes: NodeSet,
                          path: str | None = None) -> Mesh:
        """From the 2D mesher output (TR6_Surfs domains, L3_Edges boundaries, Nodes)."""
        from loudpy.fem.reference import cell_type_name
        groups = {}
        for d in domains:
            cells = np.asarray(d.tri)
            groups[d.name] = MeshGroup(d.name, 2, cell_type_name(2, cells.shape[1]), cells)
        for b in boundaries:
            cells = np.asarray(b.edges)
            groups[b.name] = MeshGroup(b.name, 1, cell_type_name(1, cells.shape[1]), cells)
        coords = np.asarray(nodes.node_coords).reshape(-1, 3)[:, :2]
        return cls(np.asarray(nodes.node_tags), coords, groups, path)


def _by_corners(corners, pts, cand, tol=0.05):
    """For each point, the first of its candidates whose straight simplex (its corners) contains it within tol of
    its size (Newton then checks the curved cell), −1 when none does."""
    C = corners[cand]                                                   # (n, k, d+1, d)
    v0 = C[:, :, 0, :]
    T = np.swapaxes(C[:, :, 1:, :] - v0[:, :, None, :], -1, -2)        # (n, k, d, d): columns are the edges
    det = np.linalg.det(T)
    ok = np.abs(det) > 1e-300
    T[~ok] = np.eye(T.shape[-1])
    lam = np.linalg.solve(T, (pts[:, None, :] - v0)[..., None])[..., 0]   # barycentric (without λ0)
    inside = ok & (lam >= -tol).all(axis=-1) & (lam.sum(axis=-1) <= 1.0 + tol)
    return np.where(inside.any(axis=1), cand[np.arange(len(pts)), inside.argmax(axis=1)], -1)


def _locate(X, dim, n_nodes, pts, scale, n_candidates=None, tol=1e-9):
    """
    For each point: the index of the cell (rows of X: (n_cells, n_nodes, dim) node coordinates) containing it,
    −1 if none, the basis values there (n_points, n_nodes) and their physical gradients (n_points, n_nodes,
    dim). Candidates: the cells with the nearest centres; a point found in none of them (a large cell beside many
    small ones, in a graded mesh) is tried in every cell whose bounding sphere holds it. Reference coordinates by
    Newton on the isoparametric map.
    """
    k0 = n_candidates or (16 if dim == 2 else 32)
    cell, W, G = _locate_among(X, dim, n_nodes, pts, scale, k0, tol)
    miss = np.flatnonzero(cell < 0)
    if len(miss) and k0 < len(X):
        cand = _holding_spheres(X, pts[miss])
        some = np.flatnonzero(cand[:, 0] >= 0)
        if len(some):
            from loudpy.fem.reference import element_for_cells
            c, w, g = _newton(X, element_for_cells(dim, n_nodes), pts[miss[some]], cand[some], scale, tol)
            cell[miss[some]], W[miss[some]], G[miss[some]] = c, w, g
    return cell, W, G


def _holding_spheres(X, pts) -> np.ndarray:
    """(n_points, k) the cells whose bounding sphere (about the centre of their nodes, through the farthest one)
    holds each point, padded with the first (−1: none)."""
    from scipy.spatial import cKDTree
    centre = X.mean(axis=1)
    radius = np.linalg.norm(X - centre[:, None], axis=2).max(axis=1) * 1.01
    hits = cKDTree(pts).query_ball_point(centre, radius)              # from the cells: each a cheap query
    per: list[list] = [[] for _ in range(len(pts))]
    for c, lst in enumerate(hits):
        for i in lst:
            per[i].append(c)
    k = max([1, *(len(v) for v in per)])
    out = np.full((len(pts), k), -1, dtype=np.int64)
    for i, v in enumerate(per):
        if v:
            out[i, :len(v)] = v
            out[i, len(v):] = v[0]
    return out


def _locate_among(X, dim, n_nodes, pts, scale, n_candidates, tol):
    """_locate with the n_candidates cells of the nearest centres."""
    from scipy.spatial import cKDTree

    from loudpy.fem.reference import element_for_cells
    elem = element_for_cells(dim, n_nodes)
    ref = elem.cell
    nv = len(ref.vertices)
    kk = min(n_candidates, len(X))
    _, cand = cKDTree(X[:, :nv].mean(axis=1)).query(pts, k=kk)
    cand = np.asarray(cand).reshape(len(pts), kk)
    if ref.simplex and nv == dim + 1 and len(pts) > 1:                 # first the straight cells through the corners:
        best = _by_corners(X[:, :nv], pts, cand)                     # the points in one: Newton on that cell only
        hit = best >= 0
        if hit.any():
            out = [np.full(len(pts), -1), np.zeros((len(pts), n_nodes)), np.zeros((len(pts), n_nodes, dim))]
            c, w, g = _newton(X, elem, pts[hit], best[hit][:, None], scale, tol)
            out[0][hit], out[1][hit], out[2][hit] = c, w, g
            again = ~hit | (out[0] < 0)                                # (a curved cell said no: all candidates)
            if again.any():
                c, w, g = _newton(X, elem, pts[again], cand[again], scale, tol)
                out[0][again], out[1][again], out[2][again] = c, w, g
            return out[0], out[1], out[2]
    return _newton(X, elem, pts, cand, scale, tol)


def _newton(X, elem, pts, cand, scale, tol):
    """The cell among each point's candidates containing it (−1: none), its basis values and gradients there:
    reference coordinates by Newton on the isoparametric map."""
    ref = elem.cell
    dim = X.shape[2]
    kk = cand.shape[1]
    P = np.repeat(pts, kk, axis=0)
    Xc = X[cand.ravel()]                                               # (m, n_nodes, dim)
    xi = np.repeat(ref.vertices.mean(axis=0)[None], len(P), axis=0)
    lo, hi = ref.vertices.min(axis=0) - 1.0, ref.vertices.max(axis=0) + 1.0
    for _ in range(30):
        N, dN = elem.tabulate(xi)
        r = P - np.einsum("mk,mkd->md", N, Xc)
        A = np.einsum("mkj,mki->mji", Xc, dN)                          # ∂x_j / ∂ξ_i
        det = np.linalg.det(A)
        A[np.abs(det) < 1e-300] = np.eye(dim)
        step = np.linalg.solve(A, r[..., None])[..., 0]
        xi = np.clip(xi + step, lo, hi)
        if np.abs(step).max() < 1e-13:
            break
    N, dN = elem.tabulate(xi)
    resid = np.linalg.norm(P - np.einsum("mk,mkd->md", N, Xc), axis=1)
    if ref.simplex:
        inside = (xi >= -tol).all(axis=1) & (xi.sum(axis=1) <= 1.0 + tol)
    else:
        inside = (np.abs(xi) <= 1.0 + tol).all(axis=1)
    inside &= resid <= 1e-9 * max(scale, 1e-12)
    inside = inside.reshape(len(pts), kk)
    first = np.where(inside.any(axis=1), inside.argmax(axis=1), -1)
    cells = np.where(first >= 0, cand[np.arange(len(pts)), np.maximum(first, 0)], -1)
    pick = np.arange(len(pts)) * kk + np.maximum(first, 0)
    W = N[pick]
    A = np.einsum("mkj,mki->mji", Xc[pick], dN[pick])                 # ∂x_j / ∂ξ_i at the chosen points
    A[np.abs(np.linalg.det(A)) < 1e-300] = np.eye(dim)
    G = np.einsum("mki,mij->mkj", dN[pick], np.linalg.inv(A))         # ∂N_k / ∂x_j
    return cells, W, G
