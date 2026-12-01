"""
loudpy.physics.modal — 3D acoustic cavity of any shape coupled to the azimuthal-order (Fourier)
modes of axisymmetric drivers, by modal superposition (the cavity side of lp.Scene).

Ingredients
-----------
  - driver : in-vacuo modes of orders m = 0, 1, 2, ... (lp.Modes(model).solve(orders=[0, 1, …])),
             made real and mass-normalised, with both azimuthal families for m ≥ 1
                 cos family : u_r = U_r cos mθ,  u_z = U_z cos mθ,  u_θ =  U_θ sin mθ
                 sin family : u_r = U_r sin mθ,  u_z = U_z sin mθ,  u_θ = −U_θ cos mθ
  - cavity : rigid-wall acoustic modes ψ_n of a 3D cavity meshed with P2 tetrahedra
             (K ψ = κ² M ψ, ψᵀMψ = 1, κ = ω/c), the driver cut out of it; its wet surface
             is the physical surface "interface_driver"
  - coupling: Bc[i, k] = ∫_S N_i (φ_k·n) dS  over the wet surface (n out of the structure,
             into the air), evaluated on the cavity surface: each point is mapped to (r, θ, z)
             in the driver frame and φ_k·n is taken on the nearest wet edge of the meridian
             mesh;  S = Bcᵀ ψ  (structure modes × cavity modes)

Coupled equations (e^{iωt}, q structural modal amplitudes, P cavity modal pressures)
-------------------------------------------------------------------------------------
    (ω_k² + 2iζ_k ω_k ω − ω²) q_k − ρω² (R q)_k + Σ_n S_kn P_n = F_k
    (ω_n² + iη ω_n ω − ω²) P_n + ρc²ω² Σ_k S_kn q_k = 0

R = Bcᵀ K⁺ Bc − Σ_{n≥1} S_n S_nᵀ / κ_n² is the static correction of the truncated cavity modes
(added mass of the air near the wet surface). Eliminating P gives the structure loaded by the
cavity modal impedance; the same matrices give the coupled modes (quadratic eigenproblem).
Only the cavity side is loaded: the front of the driver is in vacuo.

Several drivers
---------------
Each driver has its own frame (Frame: origin + rotation, any orientation) and its own
wet patch ("interface_driver_0", "interface_driver_1", ...). MultiDriver stacks their modal
coordinates (driver 0 first), so q, S, R and the solvers are unchanged: the drivers interact
through the off-diagonal blocks of S D Sᵀ + R, i.e. through the air.
"""
from __future__ import annotations


import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from loudpy.fem.tet10 import assemble_p2, surface_quadrature
from loudpy.geometry.frame import as_frame
from loudpy.geometry.meshing3d import read_p2_mesh
from loudpy.model.materials import C_AIR, RHO_AIR
from loudpy.atomic import write_atomic
from loudpy.solvers.eigen import modes_up_to
from loudpy.errors import ModelError, SelectionError


# ════════════════════════════════════════════════════════════════════════════
#  Cavity modes (3D P2 acoustic FE)
# ════════════════════════════════════════════════════════════════════════════
class CavityModes:
    """Rigid-wall acoustic modes of a 3D cavity (P2 tetrahedra)."""

    def __init__(self, nodes, tets, patch_tris, patches=None):
        self.nodes = np.asarray(nodes, float)            # (n, 3)
        self.tets = np.asarray(tets, np.int64)           # (n_e, 10)
        self.patch_tris = np.asarray(patch_tris, np.int64)  # (n_f, 6) wet surface (all drivers)
        self.patches = dict(patches or {})               # wet surface of each driver, by name
        self.surfaces = {}                               # other named TRI6 surfaces (e.g. port mouth)
        self.kappa2 = None                               # (n_modes,) κ_n² = (ω_n / c)²
        self.psi = None                                  # (n, n_modes), ψᵀMψ = I
        self.c = C_AIR
        self.f_max = np.nan                              # the frequency the modes were solved up to [Hz]
        self._K = self._M = self._lu = None
        self._shift = 0.0                                # (K + shift M) is what _lu factorises

    # ── input ──────────────────────────────────────────────────────────────
    @classmethod
    def from_msh(cls, msh_path, patch="interface_driver", surfaces=()):
        """
        patch: name (or list of names) of the wet surface(s). With a single name, the per-driver
        surfaces "<patch>_0", "<patch>_1", … of a multi-driver mesh are read too. surfaces: other named
        surfaces to read (glob patterns allowed: "room_*").
        """
        from fnmatch import fnmatch
        names = [patch, f"{patch}_*"] if isinstance(patch, str) else list(patch)
        nodes, tets, faces = read_p2_mesh(msh_path, [*names, *surfaces])
        is_surface = {k: any(fnmatch(k, s) for s in surfaces) for k in faces}     # (glob patterns: "room_*")
        patches = {k: v for k, v in faces.items() if not is_surface[k] and len(v)}
        tris = np.vstack(list(patches.values())) if patches else np.zeros((0, 6), np.int64)
        obj = cls(nodes, tets, tris, patches)
        obj.surfaces = {k: v for k, v in faces.items() if is_surface[k]}
        return obj

    def face_set(self, name):
        """TRI6 faces of a named wet patch or surface."""
        if name in self.patches:
            return self.patches[name]
        if name in self.surfaces:
            return self.surfaces[name]
        raise SelectionError(f"no surface {name!r} (patches: {list(self.patches)}, "
                       f"surfaces: {list(self.surfaces)})")

    # ── FE ─────────────────────────────────────────────────────────────────
    def assemble(self):
        """Assemble the P2 stiffness and mass of the cavity (and its volume)."""
        self._K, self._M, self.volume = assemble_p2(self.nodes, self.tets)
        return self._K, self._M

    def solve(self, f_max, c=C_AIR, n_guess=None, keep_factor=False):
        """Modes up to f_max (the constant mode, κ = 0, first). keep_factor: the factorisation of K + s M the
        eigensolver uses is kept for static_inverse (one factorisation instead of two on a large mesh)."""
        self.c = c
        if self._K is None:
            self.assemble()
        k_max2 = (2 * np.pi * f_max / c) ** 2
        shift = 1e-4 * k_max2
        opinv = None
        if keep_factor:
            self._lu, self._shift = spla.splu((self._K + shift * self._M).tocsc()), shift
            opinv = spla.LinearOperator(self._K.shape, matvec=self._lu.solve, dtype=float)
        n = n_guess or int(1.4 * self.volume * (2 * np.pi * f_max / c) ** 3 / (6 * np.pi ** 2)) + 30
        lam, vec, _ = modes_up_to(self._K, self._M, k_max2, n, shift, opinv=opinv)   # (every mode up to f_max)
        self.f_max = float(f_max)
        lam[0] = 0.0
        vec[:, 0] = 1.0 / np.sqrt(self.volume)                 # exact constant mode
        self.kappa2, self.psi = lam, vec
        return self.freqs

    @property
    def freqs(self):
        """Rigid-wall frequencies of the modes [Hz]."""
        return self.c * np.sqrt(np.maximum(self.kappa2, 0.0)) / (2 * np.pi)

    def static_inverse(self, B):
        """(K + s M)⁻¹ B on the mean-free subspace (columns of B are loads): K⁺ B to the small shift s (_shift),
        which static_correction takes into account."""
        if self._K is None:
            self.assemble()
        psi0 = np.full(len(self.nodes), 1.0 / np.sqrt(self.volume))
        if getattr(self, "_lu", None) is None:
            if len(self.kappa2) < 2:
                from loudpy.errors import ModelError
                raise ModelError("the cavity keeps only its constant mode below its f_max: raise the cavity's f_max "
                                 "(scene.cavity(f_max=…)) above its first acoustic mode")
            self._shift = 1e-8 * self.kappa2[1]
            self._lu = spla.splu((self._K + self._shift * self._M).tocsc())
        lu = self._lu
        Bm = B - np.outer(self._M @ psi0, psi0 @ B)
        X = lu.solve(np.asarray(Bm))
        return X - np.outer(psi0, psi0 @ (self._M @ X))

    # ── storage ────────────────────────────────────────────────────────────
    def save(self, path):
        """Write the mesh and the modes to an HDF5 file (whole or not at all), with the f_max they were solved to."""
        import h5py

        def write(tmp):
            with h5py.File(tmp, "w") as f:
                f["nodes"], f["tets"], f["patch_tris"] = self.nodes, self.tets, self.patch_tris
                f["kappa2"], f["psi"] = self.kappa2, self.psi.astype(np.float32)
                f.attrs["c"], f.attrs["volume"] = self.c, self.volume
                f.attrs["f_max"] = float(getattr(self, "f_max", np.nan))
                for k, v in self.surfaces.items():
                    f[f"surfaces/{k}"] = v
                for k, v in self.patches.items():
                    f[f"patches/{k}"] = v
        write_atomic(path, write)

    @classmethod
    def load(cls, path):
        """Read modes written by save()."""
        import h5py
        with h5py.File(path, "r") as f:
            obj = cls(f["nodes"][()], f["tets"][()], f["patch_tris"][()])
            obj.kappa2, obj.psi = f["kappa2"][()], f["psi"][()].astype(float)
            obj.c, obj.volume = float(f.attrs["c"]), float(f.attrs["volume"])
            obj.f_max = float(f.attrs.get("f_max", np.nan))           # (a cache written before: unknown, NaN)
            if "surfaces" in f:
                obj.surfaces = {k: f[f"surfaces/{k}"][()] for k in f["surfaces"]}
            if "patches" in f:
                obj.patches = {k: f[f"patches/{k}"][()] for k in f["patches"]}
        return obj

    def nearest_node(self, x):
        """Row of the node nearest a point."""
        return int(np.argmin(np.linalg.norm(self.nodes - np.asarray(x, float), axis=1)))


# ════════════════════════════════════════════════════════════════════════════
#  Driver modes (real, mass-normalised, both azimuthal families)
# ════════════════════════════════════════════════════════════════════════════
class DriverModes:
    """
    Modes of an axisymmetric driver, one column per (order m, family, mode):
      m[k], family[k] ('c' or 's'), freq[k] (undamped, Hz), zeta[k], U[k] (n_nodes, 3).
    The complex QEP-normalised modes (φᵀ(2sM + C)φ = 1) are turned into real ones with unit
    modal mass: φ = Re(U √(2iω_d)) after phase alignment (exact for proportional damping).
    """

    def __init__(self, xy, tris, m, family, freq, zeta, U):
        self.xy, self.tris = np.asarray(xy, float), np.asarray(tris, np.int64)
        self.m, self.family = np.asarray(m, int), np.asarray(family)
        self.freq, self.zeta = np.asarray(freq, float), np.asarray(zeta, float)
        self.U = np.asarray(U, float)                          # (n_modes, n_nodes, 3)
        self.parts: dict = {}                                  # {name: (kind, rows of xy, weights)}: its named parts

    @classmethod
    def from_results(cls, res, orders, f_max=None):
        """
        Modes of the azimuthal orders `orders` from the results of an lp.Modes study of a driver (its
        structure's modes; read from a file by loudpy.results.files.driver_modes).
        """
        m_, fam, fr, ze, Us = [], [], [], [], []

        def add(m, freq, zeta, U):
            if f_max is not None and freq > f_max:
                return
            U = np.asarray(U)
            if U.shape[1] == 2:
                U = np.column_stack([U, np.zeros(len(U))])
            w = 2 * np.pi * freq
            v = U * np.sqrt(2j * w * np.sqrt(max(1 - zeta ** 2, 0.0)))
            v = (v * np.exp(-1j * np.angle(v.ravel()[np.argmax(np.abs(v))]))).real
            for f_ in (("c", "s") if m > 0 else ("c",)):
                m_.append(m), fam.append(f_), fr.append(freq), ze.append(zeta), Us.append(v)

        for m in orders:
            b = res.order(m).blocks[0]
            for k in range(len(b)):
                add(m, float(b.values[k]), float(b.extra["zeta"][k]), b.fields["u"][k])
            mesh = b.mesh_of("u")
            xy, tris, tags = np.asarray(mesh.coords), mesh.triangles(), np.asarray(mesh.node_tags)
        out = cls(xy, tris, m_, fam, fr, ze, np.array(Us))
        out.node_tags = tags                    # node tag of each row of xy (for boundaries of the file)
        return out

    def __len__(self):
        return len(self.freq)

    def angular(self, theta):
        """(n_modes, n_theta) factors of the (u_r, u_z) components: cos mθ or sin mθ."""
        th = np.atleast_1d(theta)[None, :]
        mm = self.m[:, None]
        return np.where((self.family == "s")[:, None], np.sin(mm * th), np.cos(mm * th))

    def displacement(self, q, nodes, theta):
        """3D displacement (u_r, u_θ, u_z) at meridian nodes × angles for modal amplitudes q."""
        q = np.asarray(q)
        th = np.atleast_1d(theta)
        a = self.angular(th)                                                   # (k, t)
        b = np.where((self.family == "s")[:, None], -np.cos(self.m[:, None] * th[None]),
                     np.sin(self.m[:, None] * th[None]))
        b[self.m == 0] = 1.0
        U = self.U[:, nodes, :]                                                # (k, n, 3)
        ur = np.einsum("k,kn,kt->nt", q, U[..., 0], a)
        uz = np.einsum("k,kn,kt->nt", q, U[..., 1], a)
        ut = np.einsum("k,kn,kt->nt", q, U[..., 2], b)
        return ur, ut, uz


class MultiDriver:
    """
    Several axisymmetric drivers placed in one 3D model, each with its modes (DriverModes) and
    its frame (Frame, or a 2D center for an axis along global z). Their modal coordinates
    are stacked, driver 0 first: m, family, freq, zeta, len() describe the whole set, like
    DriverModes, so DriverCavityCoupling, ExteriorFE and the solvers take it in place of one
    driver. Identical drivers can share one DriverModes object (pass it once).
    """

    def __init__(self, modes, frames, names=None):
        self.frames = [as_frame(f) for f in frames]
        n_d = len(self.frames)
        self.modes = [modes] * n_d if isinstance(modes, DriverModes) else list(modes)
        if len(self.modes) != n_d:
            raise ModelError(f"{len(self.modes)} DriverModes for {n_d} frames")
        self.names = list(names) if names is not None else [f"driver_{j}" for j in range(n_d)]
        n = [len(d) for d in self.modes]
        self.offsets = np.concatenate([[0], np.cumsum(n)]).astype(int)
        self.m = np.concatenate([d.m for d in self.modes])
        self.family = np.concatenate([d.family for d in self.modes])
        self.freq = np.concatenate([d.freq for d in self.modes])
        self.zeta = np.concatenate([d.zeta for d in self.modes])
        self.driver_index = np.repeat(np.arange(n_d), n)        # driver of each modal column

    def __len__(self):
        return int(self.offsets[-1])

    @property
    def n_drivers(self):
        """Number of drivers."""
        return len(self.frames)

    def slice(self, j):
        """Columns of driver j in the stacked coordinates."""
        return slice(self.offsets[j], self.offsets[j + 1])

    def split(self, q):
        """Per-driver modal amplitudes q[..., slice(j)] (extra columns after the modes are ignored)."""
        q = np.asarray(q)
        return [q[..., self.slice(j)] for j in range(self.n_drivers)]

    def coil_force(self, j, coil_nodes, total=1.0):
        """
        Modal force of an axial force `total` [N] (complex: amplitude and phase) on the coil
        nodes of driver j (meridian node indices, axisymmetric force along its axis). Zero on the
        other drivers' columns.
        """
        d, sl = self.modes[j], self.slice(j)
        F = np.zeros(len(self), np.result_type(total, float))
        F[sl] = total * d.U[:, coil_nodes, 1].mean(axis=1) * (d.m == 0)
        return F

    def coil_forces(self, coil_nodes, amplitudes=None):
        """
        Unit coil forces of all drivers, one column per driver (n_modes × n_drivers), or their
        combination F = Σ_j a_j F_j for complex amplitudes a_j. coil_nodes: one array for all
        drivers, or one per driver.
        """
        per = (isinstance(coil_nodes, (list, tuple)) and len(coil_nodes) == self.n_drivers
               and np.ndim(coil_nodes[0]) == 1)
        Fs = np.column_stack([self.coil_force(j, coil_nodes[j] if per else coil_nodes)
                              for j in range(self.n_drivers)])
        return Fs if amplitudes is None else Fs @ np.asarray(amplitudes)

    def __repr__(self):
        return (f"MultiDriver({self.n_drivers} drivers, {len(self)} modes: "
                + ", ".join(f"{nm} {len(d)} @ {fr.origin.round(4).tolist()}"
                            for nm, d, fr in zip(self.names, self.modes, self.frames)) + ")")


def as_drivers(driver, profile=None, center=(0.0, 0.0)):
    """(MultiDriver, per-driver profiles, single?) from one DriverModes or a MultiDriver."""
    if isinstance(driver, MultiDriver):
        if profile is None or len(profile) != driver.n_drivers:
            raise ModelError("with a MultiDriver, profile is a list with one wet profile per driver")
        return driver, list(profile), False
    return MultiDriver([driver], [center]), [profile], True


def wet_edges(driver: DriverModes, profile, tol=2.5e-4):
    """
    Boundary edges of the meridian mesh lying on the wet profile (chained polylines), with their
    outward normals. A tuple of profiles (e.g. (front, rear)) gives the edges of all of them.
    """
    if isinstance(profile, tuple):
        parts = [wet_edges(driver, p, tol) for p in profile]
        e, n = np.vstack([a for a, _ in parts]), np.vstack([b for _, b in parts])
        _, keep = np.unique(np.sort(e, axis=1), axis=0, return_index=True)
        return e[keep], n[keep]
    t = driver.tris
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    opp = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = cnt[inv.ravel()] == 1
    e, opp = e[bnd], opp[bnd]
    xy = driver.xy
    mid = 0.5 * (xy[e[:, 0]] + xy[e[:, 1]])
    poly = np.vstack(profile) if isinstance(profile, (list, tuple)) else np.asarray(profile)
    dense = np.vstack([np.linspace(poly[i], poly[i + 1], 20) for i in range(len(poly) - 1)])
    d, _ = cKDTree(dense).query(mid)
    sel = d < tol
    e, opp = e[sel], opp[sel]
    tvec = xy[e[:, 1]] - xy[e[:, 0]]
    n = np.column_stack([tvec[:, 1], -tvec[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    away = np.einsum("ij,ij->i", n, 0.5 * (xy[e[:, 0]] + xy[e[:, 1]]) - xy[opp]) > 0
    n[~away] *= -1
    return e, n


# ════════════════════════════════════════════════════════════════════════════
#  Coupling
# ════════════════════════════════════════════════════════════════════════════
def add_driver_modes(b, w_s, zeta, S, R, kappa2, rho=RHO_AIR, c=C_AIR, eta_air=0.0, H_extra=None, field="q"):
    """
    Terms of the driver modes (+ extra coordinates) on the field `field` of a SystemBuilder, the cavity
    eliminated through its modes (time convention e^{st}, s = jω, k = ω/c):

        [diag(ω_s²) + s diag(2ζω_s) + s² I] q + H_extra(ω) x + ρ s² (S D(s) Sᵀ + R) q,
        D(s) = 1/(κ² − k² + iη κ k)          (S None or with no column: no cavity)
    """
    from loudpy.physics.builder import Term
    ns = len(w_s)
    n_y = b.fields[field].size

    def pad(block):
        out = np.zeros((n_y, n_y), complex)
        out[:ns, :ns] = block
        return out

    b.add(Term(field, field, pad(np.diag(w_s ** 2))), Term(field, field, pad(np.diag(2 * zeta * w_s)), power=1),
          Term(field, field, pad(np.eye(ns)), power=2))
    if H_extra is not None:
        def extra(z):
            out = np.zeros((n_y, n_y), complex)
            out[ns:, ns:] = H_extra(z.imag)
            return out
        b.add(Term(field, field, extra))
    if S is not None and S.shape[1]:
        def cavity(z):
            k = z.imag / c
            D = 1.0 / (kappa2 - k * k + 1j * eta_air * np.sqrt(kappa2) * k)
            return rho * ((S * D) @ S.T + R)
        b.add(Term(field, field, cavity, power=2))
    elif R is not None and np.any(R):
        b.add(Term(field, field, rho * np.asarray(R, complex), power=2))


def add_coils(b, Fc, Bl, Re, Le, n, U, field="q"):
    """
    The drivers' coil circuits on a SystemBuilder (time convention e^{st}): one current per driver (field "I"),
    coupled to the modal field `field` through the unit coil forces Fc (n_y, n_d; zero rows for the walls and
    extra coordinates):

        q row:  … − Fc diag(Bl) I                         (the coil force Bl I on each driver)
        I row:  s diag(Bl) Fcᵀ q + diag(Re + sⁿ Le) I = U   (the back-EMF Bl v_coil, the blocked impedance)

    The same equations as the 2D voltage drive (physics.builder): solved with the modes, not iterated.
    """
    from loudpy.physics.builder import Field, Load, Term
    Fc = np.asarray(Fc, float)
    Bl, Re, Le, n = (np.asarray(x, float).reshape(-1) for x in (Bl, Re, Le, n))
    b.add_field(Field("I", Fc.shape[1]))
    b.add(Term(field, "I", -Fc * Bl[None, :]),
          Term("I", field, Bl[:, None] * Fc.T, power=1),
          Term("I", "I", lambda z: np.diag(Re + Le * z ** n)))
    b.add_load(Load("I", np.asarray(U, complex).reshape(-1)))


def add_circuit(b, circuit, forces, field="q"):
    """
    A circuit (loudpy.circuit.Circuit) on a SystemBuilder: its MNA unknowns (field "e": node voltages, branch
    currents) coupled to the modal field `field` through its coils — forces {coil name: its driver's unit coil
    force on the modes (n_y,)}: q row −Bl f i, coil row Z i + s Bl fᵀ q − (v_a − v_b) = 0.
    """
    from loudpy.physics.builder import Field, Load, Term
    b.add_field(Field("e", circuit.size))
    qe, eq = circuit.coupling(forces)
    b.add(Term("e", "e", lambda z: circuit.matrix(z)), Term(field, "e", qe), Term("e", field, eq, power=1))
    b.add_load(Load("e", circuit.rhs()))


def add_electric(b, coils=None, circuit=None, field="q") -> str | None:
    """The drive's electrical side on a SystemBuilder: coil circuits (add_coils, field "I"), a circuit
    (add_circuit: (Circuit, forces), field "e"), or nothing (a force drive): the name of its field."""
    if coils is not None:
        add_coils(b, field=field, **coils)
        return "I"
    if circuit is not None:
        add_circuit(b, circuit[0], circuit[1], field)
        return "e"
    return None


def solve_forced(freqs, F, w_s, zeta, S, R, kappa2, rho=RHO_AIR, c=C_AIR, eta_air=0.0, coils=None, circuit=None):
    """
    Forced response of the coupled system from its modal data (see the module docstring):
    q (n_f, n_s) driver modal amplitudes, P (n_f, n_a) cavity modal pressures.
    S = None gives the driver in vacuo (P = 0).
    F may be (n_s, n_rhs), e.g. one unit coil force per driver (MultiDriver.coil_forces): then
    q is (n_f, n_s, n_rhs) and P (n_f, n_a, n_rhs), one factorisation per frequency.
    The system is a SystemBuilder (add_driver_modes) solved directly by BlockSolver.
    coils: dict(Fc, Bl, Re, Le, n, U) of add_coils — a voltage drive — or circuit: (Circuit, forces) of
    add_circuit: F is then ignored and the electrical unknowns (coil currents I (n_f, n_d), or the circuit's (n_f,
    size)) are returned too: (q, P, E).
    """
    from loudpy.physics.builder import BlockSolver, Field, SystemBuilder
    F = np.asarray(F)
    rhs = F.shape[1:]
    b = SystemBuilder()
    b.add_field(Field("q", len(w_s)))
    add_driver_modes(b, w_s, zeta, S, R if S is not None else None, kappa2, rho, c, eta_air)
    fld = add_electric(b, coils, circuit)
    if fld is not None:
        solver = BlockSolver(b, small=["q", fld])
        q = np.zeros((len(freqs), len(w_s)), complex)
        I = np.zeros((len(freqs), b.fields[fld].size), complex)
        P = np.zeros((len(freqs), len(kappa2)), complex)
        for i, f in enumerate(freqs):
            w = 2 * np.pi * f
            x = solver.solve(1j * w)[0]
            q[i], I[i] = x["q"], x[fld]
            if S is not None:
                D = 1.0 / (kappa2 - (w / c) ** 2 + 1j * eta_air * np.sqrt(kappa2) * w / c)
                P[i] = -rho * w ** 2 * D * (S.T @ q[i])
        return q, P, I
    solver = BlockSolver(b, small="q")
    q = np.zeros((len(freqs), len(w_s)) + rhs, complex)
    P = np.zeros((len(freqs), len(kappa2)) + rhs, complex)
    for i, f in enumerate(freqs):
        w = 2 * np.pi * f
        q[i] = solver.solve(1j * w, rhs=F.astype(complex))[0]["q"]
        if S is not None:                                             # cavity modal pressures
            D = 1.0 / (kappa2 - (w / c) ** 2 + 1j * eta_air * np.sqrt(kappa2) * w / c)
            P[i] = -rho * w ** 2 * D.reshape((-1,) + (1,) * len(rhs)) * (S.T @ q[i])
    return q, P

def surface_coupling(nodes, tri, drv, edges, edge_n, center, map_tol=5e-4):
    """
    Bc[i, k] = ∫_S N_i (φ_k·n) dS on a TRI6 wet surface of a 3D air mesh (n out of the
    structure). Each quadrature point is mapped to (r, θ, z) in the driver frame (`center`: a
    Frame, or a 2D center for an axis along global z); φ_k·n is interpolated on the
    nearest wet edge of the meridian mesh (points farther than map_tol from it are rigid).
    Returns (surface nodes, Bc, wet area).
    """
    xq, wq, surf_nodes, W = surface_quadrature(nodes, tri)
    xl = as_frame(center).to_local(xq)
    dx, dy = xl[:, 0], xl[:, 1]
    r, th, z = np.hypot(dx, dy), np.arctan2(dy, dx), xl[:, 2]
    xy = drv.xy
    A, B = xy[edges[:, 0]], xy[edges[:, 1]]
    _, cand = cKDTree(0.5 * (A + B)).query(np.column_stack([r, z]), k=min(8, len(A)))
    P = np.column_stack([r, z])[:, None, :]
    AB = (B - A)[cand]
    t = np.clip(np.einsum("qkd,qkd->qk", P - A[cand], AB) / np.einsum("qkd,qkd->qk", AB, AB), 0, 1)
    d = np.linalg.norm(P - (A[cand] + t[..., None] * AB), axis=2)
    j = np.argmin(d, axis=1)
    rows = np.arange(len(r))
    best, tb = cand[rows, j], t[rows, j]
    wet = d[rows, j] < map_tol                                   # off the wet surface → rigid
    ia, ib = edges[best, 0], edges[best, 1]
    nr, nz = edge_n[best, 0], edge_n[best, 1]
    U = drv.U
    Un = ((1 - tb) * (U[:, ia, 0] * nr + U[:, ia, 1] * nz)
          + tb * (U[:, ib, 0] * nr + U[:, ib, 1] * nz))                                   # (k, q)
    vn = Un * drv.angular(th) * wet[None]                                                # φ_k·n
    Bc = np.asarray(W.T @ (wq[:, None] * vn.T))                                          # (n_surf, k)
    return surf_nodes, Bc, float(wq[wet].sum())


def add_pistons(nodes, surf_nodes, B, pistons):
    """
    Append columns to a surface coupling matrix B (rows: surf_nodes): for each piston
    (TRI6 faces, scale) the column scale·∫_S N_i dS, for None a zero column. Returns the union of
    the surface nodes and the extended matrix.
    """
    cols = [(surf_nodes, B)]
    for pst in pistons:
        if pst is None:
            cols.append((np.zeros(0, np.int64), np.zeros((0, 1))))
            continue
        tris, scale = pst
        xq, wq, sn, W = surface_quadrature(nodes, tris)
        cols.append((sn, scale * np.asarray(W.T @ wq).reshape(-1, 1)))
    return stack_columns(cols)


def stack_columns(blocks):
    """
    Side-by-side surface coupling matrices on different (possibly overlapping) node sets:
    blocks [(nodes_j, B_j (len(nodes_j) × k_j)), …] → (union of the nodes, B (n × Σ k_j)).
    """
    allnodes = np.unique(np.concatenate([np.asarray(sn, np.int64) for sn, _ in blocks]))
    out = np.zeros((len(allnodes), sum(B.shape[1] for _, B in blocks)))
    c = 0
    for sn, B in blocks:
        if len(sn):
            out[np.searchsorted(allnodes, sn), c:c + B.shape[1]] += B
        c += B.shape[1]
    return allnodes, out


def couple_drivers(nodes, face_sets, drivers: MultiDriver, profiles, map_tol=5e-4):
    """
    Surface coupling of every driver with its own wet faces of one air mesh, stacked
    (surface_coupling per driver, then stack_columns). face_sets: TRI6 faces per driver.
    Returns (surface nodes, B, wet area per driver, (edges, edge normals) per driver).
    """
    blocks, areas, wet = [], [], []
    for drv, prof, fr, tris in zip(drivers.modes, profiles, drivers.frames, face_sets):
        e, en = wet_edges(drv, prof)
        sn, B, a = surface_coupling(nodes, tris, drv, e, en, fr, map_tol)
        blocks.append((sn, B))
        areas.append(a)
        wet.append((e, en))
    sn, B = stack_columns(blocks)
    return sn, B, areas, wet


def static_correction(cav: CavityModes, rows, B, S=None):
    """
    R = Bᵀ K⁺ B − Σ_{n≥1} S_n S_nᵀ / κ_n² for surface coupling columns B (on the cavity nodes `rows`), S = Bᵀ ψ:
    the static (added-mass) part of the cavity modes left out by the truncation. (K⁺ is (K + s M)⁻¹ on the mean-free
    modes, Σ ψψᵀ / (κ² + s): the kept modes are taken out with the same s, the others are off by s / κ² ≤ 1e-4.)
    """
    n = len(cav.nodes)
    k = B.shape[1]
    if S is None:
        S = B.T @ cav.psi[rows]
    R = np.zeros((k, k))
    Bfull = sp.csr_matrix((B.ravel(), (np.repeat(rows, k), np.tile(np.arange(k), len(rows)))), shape=(n, k))
    for s0 in range(0, k, 64):
        cols = slice(s0, min(s0 + 64, k))
        X = cav.static_inverse(Bfull[:, cols].toarray())
        R[:, cols] = B.T @ X[rows]
    S1, k1 = S[:, 1:], cav.kappa2[1:]
    R -= (S1 / (k1 + cav._shift)) @ S1.T
    return 0.5 * (R + R.T)


class DriverCavityCoupling:
    """
    Modal coupling of a cavity (CavityModes) and an axisymmetric driver (DriverModes), or
    several drivers (MultiDriver), each on its own wet patch.
    """

    def __init__(self, cavity: CavityModes, driver: DriverModes | MultiDriver, profile,
                 center=(0.0, 0.0), rho=RHO_AIR, c=None, eta_air=0.0, map_tol=5e-4,
                 static_correction=True, pistons=(), patch=None, walls=None):
        """
        driver, profile, center: one DriverModes, its wet profile and its center or Frame;
            or a MultiDriver (frames inside, center ignored) and a list with one wet profile per
            driver.
        patch: wet patch name(s) in the cavity. Default: the whole wet surface for one driver,
            "interface_driver_<j>" for driver j of a MultiDriver.
        walls: elastic walls (physics.shell.WallModes): their in-vacuo modes are appended after the driver modes
            (same modal form: unit modal mass, ω, ζ) and couple through the cavity modes like the drivers.
        pistons: extra generalised coordinates appended after the driver (and wall) modes, each a uniform
            normal displacement of a cavity surface: (TRI6 faces, displacement into the air per
            unit coordinate), or None for a coordinate that does not touch the cavity.
        """
        self.cav, self.drv = cavity, driver
        self.drivers, profiles, single = as_drivers(driver, profile, center)
        self.center = np.asarray(center, float) if single else None
        self.rho, self.c = rho, (c or cavity.c)
        self.eta_air = eta_air
        if single:
            faces = [cavity.patch_tris if patch is None else cavity.face_set(patch)]
        else:
            names = patch or [f"interface_driver_{j}" for j in range(self.drivers.n_drivers)]
            faces = [cavity.face_set(nm) for nm in names]
        self.patch_nodes: np.ndarray
        self.Bc: np.ndarray
        self._build_Bc(faces, profiles, map_tol)
        self.walls = walls
        self.w_s = 2 * np.pi * self.drivers.freq
        self.zeta = np.asarray(self.drivers.zeta, float)
        if walls is not None and len(walls):
            self.patch_nodes, self.Bc = stack_columns([(self.patch_nodes, self.Bc), (walls.rows, walls.B)])
            self.w_s = np.concatenate([self.w_s, 2 * np.pi * walls.freq])
            self.zeta = np.concatenate([self.zeta, walls.zeta])
            self.volume_disp = self.Bc.sum(axis=0)
        if pistons:
            self.patch_nodes, self.Bc = add_pistons(cavity.nodes, self.patch_nodes, self.Bc, pistons)
            self.volume_disp = self.Bc.sum(axis=0)
        self.S = self.Bc.T @ cavity.psi[self.patch_nodes]                     # (n_y, n_a)
        self.R = self._static_correction() if static_correction else np.zeros((self.Bc.shape[1],) * 2)
        self.w_a = self.c * np.sqrt(np.maximum(cavity.kappa2, 0.0))

    # ── Bc = ∫_S N_i (φ_k·n) dS on the cavity side ─────────────────────────
    def _build_Bc(self, faces, profiles, map_tol):
        self.patch_nodes, self.Bc, self.wet_areas, self.wet = couple_drivers(
            self.cav.nodes, faces, self.drivers, profiles, map_tol)
        self.wet_area = float(sum(self.wet_areas))
        self.edges, self.edge_n = self.wet[0]                    # first driver (single-driver API)
        self.volume_disp = self.Bc.sum(axis=0)                                          # ∫ φ·n dS

    def _static_correction(self):
        return static_correction(self.cav, self.patch_nodes, self.Bc, self.S)

    # ── forced response ────────────────────────────────────────────────────
    def coil_force(self, coil_nodes, total=1.0, driver=0):
        """
        Modal force of an axial force `total` [N] (complex allowed: amplitude and phase) shared
        by the coil nodes of driver `driver` (axisymmetric); zero on the other drivers.
        """
        return self.drivers.coil_force(driver, coil_nodes, total)

    def coil_forces(self, coil_nodes, amplitudes=None):
        """Unit coil force of each driver (columns), or Σ_j a_j F_j (MultiDriver.coil_forces)."""
        return self.drivers.coil_forces(coil_nodes, amplitudes)

    def forced(self, freqs, F, loaded=True, coils=None, circuit=None):
        """
        Modal amplitudes q (n_f, n_s) and cavity modal pressures P (n_f, n_a); with F of shape
        (n_s, n_rhs) (e.g. coil_forces), one response per column: the transfer matrix. coils (a voltage
        drive, solve_forced): (q, P, I) with the coil currents.
        """
        F = np.asarray(F)
        if F.shape[0] < len(self.w_s):                               # driver forces: zero on the wall modes
            F = np.concatenate([F, np.zeros((len(self.w_s) - F.shape[0],) + F.shape[1:], F.dtype)])
        if coils is not None and np.shape(coils["Fc"])[0] < len(self.w_s):   # zero rows on the wall modes
            pad = np.zeros((len(self.w_s) - np.shape(coils["Fc"])[0], np.shape(coils["Fc"])[1]))
            coils = dict(coils, Fc=np.vstack([coils["Fc"], pad]))
        if circuit is not None:                                      # zero rows on the wall modes
            circuit = (circuit[0], {k: np.concatenate([v, np.zeros(len(self.w_s) - len(v))])
                                    for k, v in circuit[1].items()})
        return solve_forced(freqs, F, self.w_s, self.zeta, self.S if loaded else None,
                            self.R, self.cav.kappa2, self.rho, self.c, self.eta_air, coils=coils, circuit=circuit)

    # ── coupled modes ──────────────────────────────────────────────────────
    def coupled_modes(self, f_max=None):
        """Coupled eigenvalues s = −ζω + iω_d and right vectors x = (q, P)."""
        from loudpy.physics.builder import Field, SystemBuilder, Term
        ns, na = len(self.w_s), len(self.w_a)
        b = SystemBuilder()                    # fields q (driver modes), a (cavity modes): polynomial form
        b.add_field(Field("q", ns))
        b.add_field(Field("a", na))
        b.add(Term("q", "q", np.diag(self.w_s ** 2)), Term("q", "a", self.S), Term("a", "a", np.diag(self.w_a ** 2)),
              Term("q", "q", np.diag(2 * self.zeta * self.w_s), power=1),
              Term("a", "a", np.diag(self.eta_air * self.w_a), power=1),
              Term("q", "q", np.eye(ns) + self.rho * self.R, power=2),
              Term("a", "q", -self.rho * self.c ** 2 * self.S.T, power=2), Term("a", "a", np.eye(na), power=2))
        K, C, M = (A.toarray() for A in b.polynomial())
        n = ns + na
        Z, I = np.zeros((n, n)), np.eye(n)
        s, X = sla.eig(np.block([[Z, I], [-K, -C]]), np.block([[I, Z], [Z, M]]))
        keep = (s.imag > 1.0) & np.isfinite(s)
        s, X = s[keep], X[:n, keep]
        o = np.argsort(s.imag)
        s, X = s[o], X[:, o]
        if f_max is not None:
            k = s.imag / (2 * np.pi) <= f_max
            s, X = s[k], X[:, k]
        return s, X[:ns], X[ns:]
