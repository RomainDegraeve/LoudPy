"""
loudpy.physics.shell — shell structures (MITC3 / MITC4, loudpy.fem.shell) and their direct coupling to a 3D air
domain of P2 tetrahedra.

    walls = wall_shells(cavity.nodes, cavity.tets, cavity.face_set("walls"))      # shells on the air's faces
    shell = ShellStructure(walls.nodes, walls.cells, "MDF", thickness=0.018, fixed=walls.feature_nodes())
    A = walls.coupling(n_air=len(cavity.nodes))                                  # 6 n_s × n_air

Conforming coupling. The shell cells are the corner triangles of the air mesh's TRI6 boundary faces (one MITC3
cell per face, its normal n pointing into the air), so the shell nodes are air nodes and the coupling is exact
face by face:

    A[6a + i, j] = ∫_S N_a n_i N_j dS        (N_a: linear shell basis, N_j: P2 pressure basis)

Equations (time convention e^{st}, s = jω; d shell DOFs, p air pressure; n out of the structure into the air):

    (K + s C + s² M) d + A p = F                     the air pushes on the shell with −p n
    (H + s² Q) p − ρ s² Aᵀ d = 0                     ∂p/∂n_air,out = ρ s² d·n on the wall

with H = ∫∇N∇N, Q = ∫N N / c². A closed cavity at low frequency gives p = ρc² ΔV / V (ΔV = ∫ d·n dS > 0 when the
wall moves into the air). `direct_builder` puts this on a SystemBuilder (fields "d", "p"); `direct_modes` gives the
coupled modes (unsymmetric eigenproblem, shift-invert); `direct_response` a frequency sweep (one sparse LU per
frequency).

The shells are placed on the air's boundary (the wall's mid-surface is taken at its inner face: no offset).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from loudpy.errors import MeshError, ModelError
from loudpy.fem import shell as fe


# ════════════════════════════════════════════════════════════════════════════
#  Shell structure
# ════════════════════════════════════════════════════════════════════════════
class ShellStructure:
    """
    A shell structure: linear cells (MITC3 triangles / MITC4 quadrilaterals), one material and thickness (or one
    per cell), damping, fixed DOFs.

        ShellStructure(nodes, cells, "MDF", thickness=0.018, damping=lp.Rayleigh(), fixed=rows)

    material: a library name or an lp.Material (solid); damping: lp.Rayleigh() (default, the material's fit),
    lp.Hysteretic() (complex stiffness K (1 + iη)), lp.Undamped(); fixed: node rows clamped on every DOF, or
    DOF indices with fixed_dofs=…

    Panels of different materials: panels=(label per cell, {label: (material, damping)}) — every cell takes its
    panel's material and damping (thickness per cell through `thickness`); the modal damping is then the projection
    of each panel's damping on the modes: ζ_k = φ_kᵀ C φ_k / 2ω_k + φ_kᵀ K_η φ_k / 2ω_k² with C = Σ α_p M_p + β_p K_p
    (Rayleigh panels) and K_η = Σ η_p K_p (hysteretic panels).
    """

    def __init__(self, nodes, cells, material, thickness, damping=None, fixed=(), fixed_dofs=None,
                 shear_factor=fe.SHEAR_FACTOR, drill=fe.DRILL, panels=None):
        from loudpy.checks import check
        from loudpy.model.damping import Hysteretic, Rayleigh, Undamped
        from loudpy.model.materials import Material, materials
        self.nodes = np.asarray(nodes, float)
        self.cells = fe.cell_sets(cells)
        mat = material if isinstance(material, Material) else materials[material]
        if mat.kind != "solid":
            raise ModelError(f"shell material {mat.name!r} is a {mat.kind}, not a solid")
        mat.require("rho", "E", "nu")
        self.material = mat
        for h in np.atleast_1d(np.concatenate([np.ravel(v) for v in thickness.values()])
                               if isinstance(thickness, dict) else thickness):
            check(float(h), "length", "shell thickness")
        self.thickness = thickness
        self.damping = Rayleigh() if damping is None else damping
        if not isinstance(self.damping, (Rayleigh, Hysteretic, Undamped)):
            raise ModelError(f"shell damping: lp.Rayleigh, lp.Hysteretic or lp.Undamped, not {self.damping!r}")
        dofs = [fe.fixed_dofs(np.asarray(fixed, np.int64))] if len(fixed) else []
        if fixed_dofs is not None:
            dofs.append(np.asarray(fixed_dofs, np.int64))
        self.fixed = np.unique(np.concatenate(dofs)) if dofs else np.zeros(0, np.int64)
        self.free = np.setdiff1d(np.arange(fe.NDOF * len(self.nodes)), self.fixed)
        self.panels = None
        if panels is None:
            self._K, self._M = fe.shell_matrices(self.nodes, self.cells, mat.E, mat.nu, mat.rho, thickness,
                                                 shear_factor, drill)
        else:
            self._panel_matrices(panels, shear_factor, drill)

    def _panel_matrices(self, panels, shear_factor, drill):
        """K, M of panels of their own material (one cell set), and the damping C, K_η they carry."""
        from loudpy.model.damping import Hysteretic, Rayleigh, Undamped
        from loudpy.model.materials import Material, materials
        if len(self.cells) != 1:
            raise ModelError("shell panels: one kind of cell (triangles or quadrilaterals)")
        (key, cells), = self.cells.items()
        labels, table = np.asarray(panels[0]), dict(panels[1])
        if len(labels) != len(cells):
            raise ModelError(f"shell panels: {len(labels)} labels for {len(cells)} cells")
        h = np.broadcast_to(np.asarray(fe._value(self.thickness, key) if isinstance(self.thickness, dict)
                                       else self.thickness, float), (len(cells),))
        n = fe.NDOF * len(self.nodes)
        K = sp.csr_matrix((n, n))
        M = sp.csr_matrix((n, n))
        C = sp.csr_matrix((n, n))
        Ke = sp.csr_matrix((n, n))
        self.panels = {}
        for lab in np.unique(labels):
            if lab not in table:
                raise ModelError(f"shell panels: no material for panel {lab!r}")
            mat, damping = table[lab]
            mat = mat if isinstance(mat, Material) else materials[mat]
            if mat.kind != "solid":
                raise ModelError(f"panel {lab!r}: {mat.name!r} is a {mat.kind}, not a solid")
            mat.require("rho", "E", "nu")
            damping = Rayleigh() if damping is None else damping
            sel = labels == lab
            Kp, Mp = fe.shell_matrices(self.nodes, cells[sel], mat.E, mat.nu, mat.rho, h[sel], shear_factor, drill)
            K, M = K + Kp, M + Mp
            if isinstance(damping, Rayleigh):
                fit = mat.rayleigh or (None, None)
                a = damping.alpha if damping.alpha is not None else fit[0]
                b = damping.beta if damping.beta is not None else fit[1]
                if a is None or b is None:
                    raise ModelError(f"panel {lab!r}: {mat.name}: no Rayleigh fit for lp.Rayleigh()")
                C = C + float(a) * Mp + float(b) * Kp
            elif isinstance(damping, Hysteretic):
                eta = damping.eta if damping.eta is not None else mat.loss_factor
                if eta is None:
                    raise ModelError(f"panel {lab!r}: {mat.name}: no loss factor for lp.Hysteretic()")
                Ke = Ke + float(eta) * Kp
            elif not isinstance(damping, Undamped):
                raise ModelError(f"panel {lab!r} damping: lp.Rayleigh, lp.Hysteretic or lp.Undamped")
            self.panels[lab] = dict(material=mat, damping=damping, thickness=float(np.mean(h[sel])),
                                    cells=int(sel.sum()))
        self._K, self._M, self._C, self._Keta = K.tocsr(), M.tocsr(), C.tocsr(), Ke.tocsr()

    @property
    def n_dofs(self) -> int:
        """Number of DOFs (6 per node)."""
        return fe.NDOF * len(self.nodes)

    @property
    def K(self):
        """Stiffness (real; complex K (1 + iη) with lp.Hysteretic)."""
        from loudpy.model.damping import Hysteretic
        if self.panels is not None:
            return self._K + 1j * self._Keta if self._Keta.nnz else self._K
        if isinstance(self.damping, Hysteretic):
            eta = self.damping.eta if self.damping.eta is not None else self.material.loss_factor
            if eta is None:
                raise ModelError(f"{self.material.name}: no loss factor for lp.Hysteretic()")
            return self._K * (1 + 1j * eta)
        return self._K

    @property
    def M(self):
        """Consistent mass matrix."""
        return self._M

    @property
    def rayleigh(self) -> tuple[float, float]:
        """(α, β) of the viscous damping C = α M + β K ((0, 0) unless lp.Rayleigh)."""
        from loudpy.model.damping import Rayleigh
        if not isinstance(self.damping, Rayleigh):
            return 0.0, 0.0
        fit = self.material.rayleigh or (None, None)
        a = self.damping.alpha if self.damping.alpha is not None else fit[0]
        b = self.damping.beta if self.damping.beta is not None else fit[1]
        if a is None or b is None:
            raise ModelError(f"{self.material.name}: no Rayleigh fit for lp.Rayleigh()")
        return float(a), float(b)

    @property
    def C(self):
        """Viscous damping α M + β K (zero unless lp.Rayleigh; panels: Σ α_p M_p + β_p K_p)."""
        if self.panels is not None:
            return self._C
        a, b = self.rayleigh
        return a * self._M + b * self._K

    def modes(self, n=None, f_max=None, sigma=0.0):
        """
        In-vacuo modes: frequencies [Hz], mass-normalised vectors (n_dofs × k, zero on the fixed DOFs) and modal
        damping ratios (Rayleigh: ζ = α/2ω + βω/2; hysteretic: η/2; undamped: 0). Give n, or f_max (all modes up
        to f_max, found by growing the count).
        """
        if n is None and f_max is None:
            raise ModelError("ShellStructure.modes: give n or f_max")
        k = n or 20
        while True:
            f, phi = fe.modes(self._K, self._M, k, self.fixed, sigma)
            if f_max is None or f[-1] > f_max or k >= len(self.free) - 2:
                break
            k = int(k * 1.6) + 10
        if f_max is not None:
            keep = f <= f_max
            f, phi = f[keep], phi[:, keep]
        if self.panels is not None:                       # each panel's damping projected on the modes
            w = 2 * np.pi * np.maximum(f, 1e-12)
            c = np.einsum("ik,ik->k", phi, np.asarray(self._C @ phi))
            ke = np.einsum("ik,ik->k", phi, np.asarray(self._Keta @ phi))
            return f, phi, c / (2 * w) + ke / (2 * w * w)
        return f, phi, self.modal_damping(f)

    def modal_damping(self, f):
        """Modal damping ratios at the frequencies f [Hz]: α/2ω + βω/2 (Rayleigh), η/2 (hysteretic), 0."""
        from loudpy.model.damping import Hysteretic, Rayleigh
        w = 2 * np.pi * np.maximum(np.asarray(f, float), 1e-12)
        if isinstance(self.damping, Rayleigh):
            a, b = self.rayleigh
            return a / (2 * w) + b * w / 2
        if isinstance(self.damping, Hysteretic):
            eta = self.damping.eta if self.damping.eta is not None else self.material.loss_factor
            return np.full(len(w), 0.5 * eta)
        return np.zeros(len(w))


# ════════════════════════════════════════════════════════════════════════════
#  Shells on the faces of a P2 air mesh
# ════════════════════════════════════════════════════════════════════════════
_FLIP6 = np.array([0, 2, 1, 5, 4, 3])          # TRI6 with the corners 1 and 2 swapped (mid-edge nodes follow)


@dataclass
class WallShells:
    """Shell cells laid on TRI6 boundary faces of an air mesh: `rows` (air node row of each shell node),
    `nodes` (their coordinates), `cells` (tri3, shell node indices, normals into the air), `faces` (the TRI6
    faces, air rows, oriented like the cells)."""
    rows: np.ndarray
    nodes: np.ndarray
    cells: np.ndarray
    faces: np.ndarray

    def feature_nodes(self, angle=30.0):
        """Shell nodes on the free boundary of the walls and on their folds (panel edges)."""
        return fe.feature_nodes(self.nodes, self.cells, angle)

    def free_boundary_nodes(self):
        """Shell nodes where the walls end (the rims of the driver cut-outs, the port tubes, the ground): their
        folds and T-junctions left joined."""
        return fe.free_boundary_nodes(self.nodes, self.cells)

    def corner_nodes(self, angle=30.0):
        """Shell nodes at the cabinet's corners (three folds meeting)."""
        return fe.corner_nodes(self.nodes, self.cells, angle)

    def coupling(self, n_air):
        """A (6 n_shell × n_air, csr): ∫ N_a n_i N_j dS (see the module docstring)."""
        return shell_air_coupling(self, n_air)

    def area(self) -> float:
        """Total area of the shell cells [m²]."""
        return float(fe.cell_normals(self.nodes, self.cells)[1].sum())


def wall_shells(nodes, tets, faces) -> WallShells:
    """
    Shells on the TRI6 faces `faces` (air rows) of a P2 tetrahedral mesh (nodes, tets): one MITC3 cell per face,
    oriented with its normal into the air (towards the tetrahedron that owns the face).
    """
    nodes = np.asarray(nodes, float)
    tets = np.asarray(tets, np.int64)
    faces = np.asarray(faces, np.int64).copy()
    if len(faces) == 0:
        raise MeshError("no wall faces")
    corners = tets[:, :4]
    local = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    tf = np.sort(corners[:, local].reshape(-1, 3), axis=1)
    owner = np.repeat(np.arange(len(tets)), 4)
    key_t = tf[:, 0] * (len(nodes) ** 2) + tf[:, 1] * len(nodes) + tf[:, 2]
    fs = np.sort(faces[:, :3], axis=1)
    key_f = fs[:, 0] * (len(nodes) ** 2) + fs[:, 1] * len(nodes) + fs[:, 2]
    order = np.argsort(key_t)
    pos = np.searchsorted(key_t[order], key_f)
    pos = np.minimum(pos, len(order) - 1)
    hit = key_t[order][pos] == key_f
    if not np.all(hit):
        raise MeshError(f"{int(np.sum(~hit))} wall faces are not faces of the tetrahedra")
    t = owner[order][pos]
    X = nodes[faces[:, :3]]
    n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    inward = np.einsum("ij,ij->i", n, nodes[corners[t]].mean(axis=1) - X.mean(axis=1)) > 0
    faces[~inward] = faces[~inward][:, _FLIP6]
    rows, cells = np.unique(faces[:, :3], return_inverse=True)
    return WallShells(rows, nodes[rows], cells.reshape(-1, 3), faces)


def shell_air_coupling(walls: WallShells, n_air: int):
    """A[6a + i, j] = ∫ N_a n_i N_j dS on every wall face (flat triangle, P1 shell × P2 pressure, exact)."""
    from loudpy.fem.quadrature import quadrature
    from loudpy.fem.reference import lagrange
    rule = quadrature("triangle", 4)
    N2, _ = lagrange("triangle", 2).tabulate(rule.points)              # (q, 6)
    N1, _ = lagrange("triangle", 1).tabulate(rule.points)              # (q, 3)
    nrm, area = fe.cell_normals(walls.nodes, walls.cells)
    w = rule.weights / rule.weights.sum()                              # Σ w = 1 → × area
    local = np.einsum("q,qa,qj->aj", w, N1, N2)                        # (3, 6) ∫ N_a N_j / area
    vals = area[:, None, None, None] * local[None, :, None, :] * nrm[:, None, :, None]   # (f, a, i, j)
    rows = fe.NDOF * walls.cells[:, :, None, None] + np.arange(3)[None, None, :, None]
    rows = np.broadcast_to(rows, vals.shape)
    cols = np.broadcast_to(walls.faces[:, None, None, :], vals.shape)
    A = sp.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(fe.NDOF * len(walls.nodes), n_air))
    A.sum_duplicates()
    return A


# ════════════════════════════════════════════════════════════════════════════
#  Direct (monolithic) shell + air system
# ════════════════════════════════════════════════════════════════════════════
def direct_builder(shell: ShellStructure, A, H, Mair, rho, c, F=None):
    """
    SystemBuilder with fields "d" (free shell DOFs) and "p" (air pressure, all nodes) for the equations of the
    module docstring; F: force on all shell DOFs (or None). H, Mair: ∫∇N∇N, ∫N N of the air (assemble_p2).
    """
    from loudpy.physics.builder import Field, Load, SystemBuilder, Term
    fr = shell.free
    Af = sp.csr_matrix(A)[fr]
    K, M = shell.K[fr][:, fr], shell.M[fr][:, fr]
    n_s = len(fr)

    def expand(x):
        out = np.zeros(x.shape[:-1] + (shell.n_dofs,), dtype=x.dtype)
        out[..., fr] = x
        return out
    b = SystemBuilder()
    b.add_field(Field("d", n_s, expand))
    b.add_field(Field("p", H.shape[0]))
    b.add(Term("d", "d", sp.csr_matrix(K)), Term("d", "d", sp.csr_matrix(shell.C[fr][:, fr]), power=1),
          Term("d", "d", sp.csr_matrix(M), power=2), Term("d", "p", Af),
          Term("p", "p", sp.csr_matrix(H)), Term("p", "p", sp.csr_matrix(Mair) / c ** 2, power=2),
          Term("p", "d", sp.csr_matrix(-rho * Af.T), power=2))
    if F is not None:
        b.add_load(Load("d", np.asarray(F)[fr]))
    return b


def _lu(A):
    return spla.splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.1)


def direct_modes(shell, A, H, Mair, rho, c, n, f_shift=0.0):
    """
    Undamped coupled modes of the shell + air system nearest above f_shift: frequencies [Hz] (ascending) and
    vectors split into (d on all shell DOFs, p). Unsymmetric eigenproblem K x = ω² M x, shift-invert.
    """
    b = direct_builder(shell, A, H, Mair, rho, c)
    K0, _, M2 = b.polynomial()
    K0 = sp.csc_matrix(K0.real)
    M2 = sp.csc_matrix(M2.real)                          # A(s) = K0 + s² M2, s² = −ω² → K0 x = ω² M2 x
    sigma = (2 * np.pi * f_shift) ** 2 - 1.0
    lu = _lu(K0 - sigma * M2)
    # standard eigenproblem of (K0 − σ M2)⁻¹ M2 (ARPACK's generalized mode needs a symmetric M): ν = 1 / (λ − σ)
    op = spla.LinearOperator(K0.shape, matvec=lambda v: lu.solve(np.asarray(M2 @ v)), dtype=float)
    from loudpy.solvers.eigen import start_vector
    nu, vec = spla.eigs(op, k=n + 1, which="LM", v0=start_vector(K0.shape[0], complex_=False))
    lam = sigma + 1.0 / nu
    lam, vec = lam.real, vec.real
    o = np.argsort(lam)
    lam, vec = lam[o], vec[:, o]
    # the u–p form has a static solution at ω = 0 (uniform pressure balanced by the walls' static deflection,
    # K0 is singular through H): not a vibration mode
    keep = lam > 1e-6 * max(lam.max(), 1.0)
    lam, vec = lam[keep][:n], vec[:, keep][:, :n]
    parts = b.split(vec.T)
    d = b.fields["d"].expand(parts["d"])
    return np.sqrt(np.maximum(lam, 0.0)) / (2 * np.pi), d, parts["p"]


def direct_response(shell, A, H, Mair, rho, c, freqs, F):
    """Forced response: d (n_f, n_dofs) and p (n_f, n_air) for the force F on the shell DOFs."""
    b = direct_builder(shell, A, H, Mair, rho, c, F)
    d = np.zeros((len(freqs), shell.n_dofs), complex)
    p = np.zeros((len(freqs), H.shape[0]), complex)
    for i, f in enumerate(np.atleast_1d(freqs)):
        s = 2j * np.pi * f
        x = _lu(b.at(s)).solve(b.rhs(s))
        parts = b.split(x)
        d[i] = b.fields["d"].expand(parts["d"])
        p[i] = parts["p"]
    return d, p


# ════════════════════════════════════════════════════════════════════════════
#  Elastic cavity walls by modes (the walls of lp.Scene)
# ════════════════════════════════════════════════════════════════════════════
class WallModes:
    """
    In-vacuo modes of shell walls laid on faces of a cavity mesh, as extra modal coordinates of the cavity
    coupling (physics.modal): freq [Hz], zeta, phi (6 n_shell × k, mass-normalised) and the coupling columns
    B[i, k] = ∫ N_i (φ_k·n) dS on the cavity nodes `rows` (n into the air: the definition of the drivers' Bc).
    """

    def __init__(self, walls: WallShells, shell: ShellStructure, freq, phi, zeta, n_air):
        self.walls, self.shell = walls, shell
        self.freq, self.phi, self.zeta = np.asarray(freq), np.asarray(phi), np.asarray(zeta)
        self.labels: np.ndarray | None = None                     # each shell cell's panel (walls with panels)
        A = walls.coupling(n_air)
        self.rows = np.unique(walls.faces)
        self.B = np.asarray((A.T @ self.phi))[self.rows]
        self.volume_disp = self.B.sum(axis=0)                     # ∫ φ_k·n dS (into the air)

    def __len__(self):
        return len(self.freq)

    def add_faces(self, rows, B):
        """More coupling columns on other cavity rows (wall_face_coupling: faces moving with the shells)."""
        rows = np.asarray(rows)
        every = np.union1d(self.rows, rows)
        out = np.zeros((len(every), self.B.shape[1]))
        out[np.searchsorted(every, self.rows)] += self.B
        np.add.at(out, np.searchsorted(every, rows), B)
        self.rows, self.B = every, out
        self.volume_disp = self.B.sum(axis=0)

    def translations(self):
        """Mode shapes as nodal translations (k, n_shell, 3)."""
        return self.phi.reshape(len(self.walls.nodes), 6, -1)[:, :3].transpose(2, 0, 1)

    def normal(self):
        """Mode shapes as normal displacements into the air at the shell nodes (k, n_shell): cell normals
        averaged at the nodes, weighted by area."""
        n, a = fe.cell_normals(self.walls.nodes, self.walls.cells)
        acc = np.zeros((len(self.walls.nodes), 3))
        np.add.at(acc, self.walls.cells.ravel(), np.repeat(n * a[:, None], 3, axis=0))
        acc /= np.linalg.norm(acc, axis=1, keepdims=True)
        return np.einsum("knd,nd->kn", self.translations(), acc)


_P2_FACE_MASS = np.array([[6, -1, -1, 0, -4, 0], [-1, 6, -1, 0, 0, -4], [-1, -1, 6, -4, 0, 0],
                          [0, 0, -4, 32, 16, 16], [-4, 0, 0, 16, 32, 16], [0, -4, 0, 16, 16, 32]], float) / 180.0
#   ∫ N_a N_b dS / area on a TRI6 face (gmsh order: corners 1 2 3, mid-edges 12 23 31)


def closest_on_triangles(points, nodes, tris, candidates: int = 8):
    """For each point: the barycentric coordinates (n, 3) of its closest point on the triangles (nodes, tris), the
    triangle, and the distance — among the `candidates` triangles of nearest centroid."""
    from scipy.spatial import cKDTree
    P = np.asarray(points, float)
    T = np.asarray(nodes, float)[np.asarray(tris)]                    # (m, 3, 3)
    k = min(candidates, len(T))
    _, idx = cKDTree(T.mean(axis=1)).query(P, k=k)
    idx = idx.reshape(len(P), k)
    best = np.full(len(P), np.inf)
    lam = np.zeros((len(P), 3))
    cell = np.zeros(len(P), np.int64)
    for j in range(k):
        A, B, C = (T[idx[:, j], i] for i in range(3))
        q, l3 = _closest_point(P, A, B, C)
        d = np.linalg.norm(P - q, axis=1)
        better = d < best
        best[better], lam[better], cell[better] = d[better], l3[better], idx[better, j]
    return lam, cell, best


def _closest_point(P, A, B, C):
    """Closest points of the triangles (A, B, C) to the points P (vectorised; Ericson, Real-Time Collision
    Detection, 5.1.5) and their barycentric coordinates."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp, cp = P - B, P - C
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    lam = np.zeros((len(P), 3))
    den = np.where(np.abs(va + vb + vc) > 0, va + vb + vc, 1.0)
    v, w = vb / den, vc / den
    lam[:] = np.c_[1 - v - w, v, w]                                   # inside the face
    def put(mask, l):
        lam[mask] = l[mask]
    with np.errstate(divide="ignore", invalid="ignore"):
        tab = np.where(np.abs(d1 - d3) > 0, d1 / (d1 - d3), 0.0)
        tac = np.where(np.abs(d2 - d6) > 0, d2 / (d2 - d6), 0.0)
        tbc = np.where(np.abs((d4 - d3) + (d5 - d6)) > 0, (d4 - d3) / ((d4 - d3) + (d5 - d6)), 0.0)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.c_[1 - tab, tab, 0 * tab])             # edge AB
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.c_[1 - tac, 0 * tac, tac])             # edge AC
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.c_[0 * tbc, 1 - tbc, tbc])  # edge BC
    one = np.ones(len(P))
    put((d1 <= 0) & (d2 <= 0), np.c_[one, 0 * one, 0 * one])                         # vertex A
    put((d3 >= 0) & (d4 <= d3), np.c_[0 * one, one, 0 * one])                        # vertex B
    put((d6 >= 0) & (d5 <= d6), np.c_[0 * one, 0 * one, one])                        # vertex C
    q = lam[:, :1] * A + lam[:, 1:2] * B + lam[:, 2:] * C
    return q, lam




def wall_face_coupling(walls, nodes, tets, faces, gap=None):
    """
    Wall modes (WallModes) on wet faces of an air mesh (nodes, P2 tets) that are not the shells' own: the outer face
    of a wall, the other side of a board, every face of a merged air domain. Rigid through the thickness: each point
    moves with the shell at its nearest point; faces farther than `gap` (default 1.5 × the thickest panel + 2 mm)
    from every shell stay rigid. Returns (rows, B[i, k] = ∫ N_i (u_k·n) dS with n into that air, the distance of
    each row to the shells).
    """
    out = wall_shells(nodes, tets, faces)                         # oriented: normals into that air
    F = out.faces
    nodes = np.asarray(nodes, float)
    X = nodes[F[:, :3]]
    nrm = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= np.maximum(2 * area, 1e-300)[:, None]
    h = np.max(np.atleast_1d(np.asarray(walls.shell.thickness, float)))
    gap = 1.5 * h + 2e-3 if gap is None else float(gap)
    rows = np.unique(F)
    lam, cell, dist = closest_on_triangles(nodes[rows], walls.walls.nodes, walls.walls.cells)
    U = walls.translations()                                     # (k, n_shell, 3)
    u = np.einsum("ra,krad->rkd", lam, U[:, walls.walls.cells[cell]])    # (n_rows, k, 3)
    u[dist > gap] = 0.0                                          # not over a wall: rigid
    pos = np.searchsorted(rows, F)                               # (n_f, 6) → index into rows
    un = np.einsum("fakd,fd->fak", u[pos], nrm)                  # u·n at the face nodes
    local = np.einsum("ab,fbk->fak", _P2_FACE_MASS, un) * area[:, None, None]
    B = np.zeros((len(rows), U.shape[0]))
    np.add.at(B, pos.ravel(), local.reshape(-1, U.shape[0]))
    return rows, B, dist


def one_side(normals, areas, labels, cos: float = 0.7):
    """The faces of each panel that carry its shell: one side of it (a board wet on both faces gets one shell, not
    two) — the faces whose normal is within acos(cos) of the panel's main direction, on the side of larger area; the
    other faces of the panel move with the shell (wall_face_coupling)."""
    normals, areas = np.asarray(normals, float), np.asarray(areas, float)
    labels = np.asarray(labels, dtype=object)
    keep = np.zeros(len(labels), bool)
    for lab in set(labels.tolist()):
        sel = np.where(labels == lab)[0]
        n, a = normals[sel], areas[sel]
        main = np.linalg.eigh(np.einsum("f,fi,fj->ij", a, n, n))[1][:, -1]
        d = n @ main
        pos, neg = d > cos, d < -cos
        keep[sel[pos if a[pos].sum() >= a[neg].sum() else neg]] = True
    return keep


FIXED = {"joined": "the panels joined at their folds (one folded shell), held at the cabinet's corners and where "
                   "the walls end — the rims of the driver cut-outs, the port tubes, the ground",
         "edges": "every panel clamped along its edges (independent plates: the stiffest — an upper bound on the "
                  "wall frequencies)"}


def cavity_walls(nodes, tets, faces, material, thickness, damping=None, fixed="joined", f_max=1000.0,
                 angle=30.0, panels=None) -> WallModes:
    """Shells on the wall faces of a cavity (`faces`: TRI6, cavity rows), their in-vacuo modes up to f_max and
    the coupling columns. fixed: "joined" (the panels joined at their folds, held at the cabinet's corners — three
    folds meeting — and where the walls end: the rims of the driver cut-outs, the port tubes, the ground), "edges" (also every fold sharper than `angle` clamped: each
    panel an independent clamped plate) or a function of the node coordinates (n, 3) → mask of clamped nodes.
    panels: (label per face, {label: (material, thickness, damping)}) — each panel of its own material, thickness
    [m] and damping; faces labelled None are not walls (rigid: a plug, the ground, a port tube)."""
    table, extra = None, None
    if panels is not None:
        labels = np.asarray(panels[0], dtype=object)
        keep = np.array([lab is not None for lab in labels])
        if not keep.any():
            raise ModelError("no wall face lies on a panel of the cabinet")
        faces, labels = np.asarray(faces)[keep], labels[keep]
        table = dict(panels[1])
        oriented = wall_shells(nodes, tets, faces)
        n, a = fe.cell_normals(oriented.nodes, oriented.cells)
        side = one_side(n, a, labels)                            # one shell per panel (a board: one side)
        extra = faces[~side] if (~side).any() else None
        faces, labels = faces[side], labels[side]
    walls = wall_shells(nodes, tets, faces)
    if isinstance(fixed, str):
        if fixed not in FIXED:
            raise ModelError(f"walls fixed= one of {list(FIXED)} or a function of the node coordinates, not {fixed!r}")
        rows = walls.feature_nodes(angle) if fixed == "edges" else \
            np.union1d(walls.free_boundary_nodes(), walls.corner_nodes(angle))
    elif callable(fixed):
        rows = np.where(np.asarray(fixed(walls.nodes), bool))[0]
    else:
        raise ModelError(f"walls fixed= one of {list(FIXED)} or a function of the node coordinates")
    if len(rows) == 0:
        raise ModelError("the walls are not held anywhere (fixed selects no node): their rigid motions would be free"
                         + (" — joined walls are held where they end (a driver cut-out, a port tube, the ground), "
                            "and these walls close on themselves: give fixed='edges' or a function"
                            if fixed == "joined" else ""))
    if table is None:
        shell = ShellStructure(walls.nodes, walls.cells, material, thickness, damping, fixed=rows)
    else:
        order = _face_order(faces, walls.faces)                   # wall_shells keeps the faces' order
        cell_labels = labels[order]
        h = np.array([table[lab][1] for lab in cell_labels], float)
        shell = ShellStructure(walls.nodes, walls.cells, material, h, damping, fixed=rows,
                               panels=(cell_labels, {lab: (v[0], v[2]) for lab, v in table.items()}))
    freq, phi, zeta = shell.modes(f_max=f_max)
    modes = WallModes(walls, shell, freq, phi, zeta, len(nodes))
    if table is not None:
        modes.labels = np.asarray([str(x) for x in cell_labels])
    if extra is not None and len(modes):                         # the panels' other wet faces: with their shells
        rows, B, _ = wall_face_coupling(modes, nodes, tets, extra)
        modes.add_faces(rows, B)
    return modes


def _face_order(faces, oriented):
    """Index of each oriented face (wall_shells' faces) in `faces` (same faces, the corners maybe swapped)."""
    a = np.sort(np.asarray(faces)[:, :3], axis=1)
    b = np.sort(np.asarray(oriented)[:, :3], axis=1)
    if len(a) == len(b) and np.array_equal(a, b):
        return np.arange(len(a))
    index = {tuple(r): i for i, r in enumerate(a)}
    return np.array([index[tuple(r)] for r in b])
