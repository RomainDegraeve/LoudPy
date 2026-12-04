"""
Modes: eigenmodes of a model.

    modes = lp.Modes(model).solve(f_max=6000)                        structural modes (in vacuo)
    modes = lp.Modes(model).solve(f_max=6000, orders=[0, 1, 2, 3])   azimuthal orders m (3D modes of
                                                                     the axisymmetric structure)
    modes = lp.Modes(model, physics="coupled").solve(f_max=9000, dtn_center=..., ...)
                                                                     structure + air with the exact
                                                                     DtN radiation (lp.Radiation)
    modes = lp.Modes(model, physics="acoustic").solve(f_max=3000)    air only (rigid structure)

Structural modes use several shift-invert solves spread over the band (method="multishift",
default) or one solve with n_modes around f_target (method="arpack").

Damping is read from the assembled operators:

    K real,    no C   GEP (K − λM)φ = 0, real λ = ω²
    K real,    C      QEP (s²M + sC + K)φ = 0 (state space)
    K complex, no C   GEP with complex λ (hysteretic)
    K complex, C      QEP

and ζ = −Re(s)/|s|, η = 2ζ from the eigenvalue s for all four.

partners=True (the structure's modes): every eigenpair of the band — each mode, its partner, a real s once — all
normalised φᵀ(2sM + C)φ = 1, each row with s ("s"), its half-plane ("half": +1, −1, 0), its partner's row
("partner_row") and its coil force φᵀF per newton on the coil ("coil_force"; 0 for m ≥ 1): the exact modal sum
(s²M + sC + K)⁻¹ = Σ φφᵀ/(s − s_k) for any damping (solvers.eigen.with_partners).
"""
from __future__ import annotations

import contextlib
import io
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from loudpy.checks import check
from loudpy.errors import ConvergenceWarning, ModelError
from loudpy.physics.registry import select
from loudpy.results.results import Block, ModeResults
from loudpy.solvers import eigen as eig
from loudpy.study.base import Study, timed

if TYPE_CHECKING:
    from collections.abc import Sequence

    import scipy.sparse as sp

    from loudpy.model.model import Model
    from loudpy.results.output import Output
    from loudpy.scene.scene import Scene

log = logging.getLogger("loudpy.study")

PHYSICS = ("structure", "coupled", "acoustic", "walls")


def _damping(K, C):
    """(K, M-compatible C or None, hysteretic, viscous) from assembled operators."""
    if C is not None and np.abs(C).sum() < 1e-30:
        C = None
    return C, eig.has_imaginary_part(K), C is not None


class Modes(Study):
    """Eigenmodes of a Model (physics "structure" — the default —, "acoustic" or "coupled") or of an lp.Scene
    (physics "coupled", the default: driver + cavity [+ wall] modes; "acoustic": the rigid-wall modes of its air,
    each with its pressure shape; "walls": the in-vacuo modes of its elastic walls).

        modes = lp.Modes(model).solve(f_max=20000)
        walls = lp.Modes(scene, physics="walls").solve(f_max=2000)
        room = lp.Modes(scene, physics="acoustic").solve(f_max=300)"""
    accepts_scene = True

    def __init__(self, model: Model | Scene, physics: str | None = None) -> None:
        super().__init__(model)
        physics = physics if physics is not None else ("coupled" if self.is_scene else "structure")
        if physics not in PHYSICS:
            raise ModelError(f"physics must be one of {PHYSICS}, got {physics!r}")
        if self.is_scene and physics == "structure":
            raise ModelError("lp.Modes(scene, physics='structure'): a scene's modes are coupled (the default: its "
                             "drivers with its cavity), acoustic (its air, rigid walls) or walls (its elastic walls); "
                             "a driver's structure alone: lp.Modes(its 2D model)")
        if not self.is_scene and physics == "walls":
            raise ModelError('physics="walls": the elastic walls of an lp.Scene (scene.walls(…))')
        self.physics = physics

    @timed
    def solve(self, f_max: float, f_min: float = 20.0, *, orders: Sequence[int] | None = None,
              method: str = "multishift",
              n_shifts: int | None = None, n_per_shift: int = 20, n_modes: int = 30, f_target: float = 100.0,
              output: Output | None = None, partners: bool = False,
              **options: Any) -> ModeResults:
        """
        f_min, f_max : band of the modes [Hz]
        output       : an lp.Output (fields kept, every n-th mode, probes over the modes); 2D models
        orders       : azimuthal orders m of the structure in vacuo (None: the axisymmetric modes, m = 0); the
                       coupled, acoustic and scene modes are axisymmetric or 3D: orders other than [0] are refused
        method       : "multishift" (n_shifts shifts over the band — None: about one per octave —, n_per_shift
                       modes each) or "arpack"
                       (n_modes around f_target)
        n_modes      : arpack: the modes computed around f_target; physics="acoustic": every mode of the band is
                       returned, n_modes is the first count looked for
        partners     : every eigenpair of the band (each mode and its partner), normalised φᵀ(2sM + C)φ = 1, with s and
                       the coil force per row: the exact modal sum for any damping (Rayleigh, a loss factor, both);
                       the structure's modes (physics="structure"); with a loss factor and Rayleigh damping together
                       the partners are solved (about twice the time)
        options      : multishift: f_targets, dedup_freq_tol_hz, mac_tol;
                       coupled: dtn_center, dtn_half, dtn_order, mac_tol, cover_zeta_max, cover_overlap,
                       max_shifts, cover_goal, cover_avoid_frac, dedup_freq_tol_hz, dedup_rel_tol,
                       checkpoint_path, checkpoint_every (see coupled_modes)
        """
        check(f_max, "frequency_positive", "Modes.solve(f_max)")
        check(f_min, "frequency", "Modes.solve(f_min)")
        if f_min >= f_max:
            raise ModelError(f"Modes.solve: f_min = {f_min:g} Hz must be below f_max = {f_max:g} Hz")
        if int(n_per_shift) < 1 or int(n_modes) < 1 or not f_target > 0:
            raise ModelError(f"Modes.solve: n_per_shift ≥ 1, n_modes ≥ 1 and f_target > 0, got {n_per_shift!r}, "
                             f"{n_modes!r} and {f_target!r}")
        if n_shifts is not None:
            if int(n_shifts) < 1:
                raise ModelError(f"Modes.solve: n_shifts ≥ 1 (or None: about one per octave), got {n_shifts!r}")
            if self.physics != "structure" or method != "multishift":
                raise ModelError("Modes.solve: n_shifts is for structural modes with method='multishift' (coupled "
                                 "modes place their shifts themselves; arpack and acoustic modes use n_modes around "
                                 "f_target)")
            if "f_targets" in options:
                raise ModelError("Modes.solve: n_shifts or f_targets (the shift frequencies themselves), not both")
            options = {**options, "f_targets": eig.default_shifts(f_min, f_max, int(n_shifts))}
        if partners and (self.is_scene or self.physics != "structure"):
            raise ModelError("partners=True: the structure's modes (physics='structure', in vacuo) — the coupled, "
                             "acoustic and scene modes keep their own sets")
        if partners and output is not None and output.every > 1:
            raise ModelError(f"partners=True keeps every row (each mode and its partner: the modal sum needs every "
                             f"row); Output(every={output.every}) would leave some out — keep every=1")
        if orders is not None and (self.is_scene or self.physics != "structure"):
            if self.is_scene or [int(m) for m in orders] != [0]:
                what = "a scene's modes are 3D (its drivers carry their own orders)" if self.is_scene else \
                    f"the {self.physics} modes are axisymmetric (m = 0) only"
                raise ModelError(f"Modes.solve: orders={list(orders)} — {what}; azimuthal orders are for the "
                                 f"structure in vacuo (physics='structure')")
            orders = None
        if self.is_scene:                       # drivers + cavity modes (scene configuration "cavity")
            if output is not None:
                raise ModelError("output= is for 2D models (scene results keep modal coordinates only)")
            from loudpy.study import scene_response
            solve = {"walls": scene_response.wall_modes, "acoustic": scene_response.air_modes,
                     "coupled": scene_response.coupled_modes}[self.physics]
            self.results = self._finish(solve(self, f_max=f_max))
            return self.results
        parts = self._parts()
        if self.physics == "structure":
            if orders is not None:
                if method != "multishift":
                    raise ModelError(f"Modes.solve: azimuthal orders are computed by method='multishift' (n_shifts, "
                                     f"n_per_shift), not {method!r}")
                from loudpy import progress
                blocks = []
                for k, m in enumerate(orders):                       # one progress count over every order
                    with progress.part(k, len(orders), f"order {m}: "):
                        blocks.append(fourier_modes(parts, m, f_min, f_max, n_per_shift, partners=partners,
                                                    **options))
            elif method == "multishift":
                blocks = [structural_modes(parts, f_min, f_max, n_per_shift=n_per_shift, partners=partners,
                                           **options)]
            elif method == "arpack":
                blocks = [structural_modes(parts, f_min, f_max, n_modes=n_modes, f_target=f_target,
                                           partners=partners)]
            else:
                raise ModelError(f"method must be 'multishift' or 'arpack', got {method!r}")
        elif self.physics == "coupled":
            blocks = [coupled_modes(parts, f_min, f_max, n_per_shift, boundaries=self.model.boundary_nodes(),
                                    meta=self._meta(), **options)]
        else:
            if not any(p.role == "air" for p in parts):
                raise ModelError("Modes(physics='acoustic'): the modes of the air — this model has no air region "
                                 "(lp.Air)")
            open_air = sorted({p.name for p in parts if p.role in ("pml", "radiation")})
            if open_air:                                          # (the air's modes are those of a closed cavity)
                raise ModelError(f"Modes(physics='acoustic'): the modes of the air closed by rigid walls — this "
                                 f"model's {', '.join(open_air)} (PML / radiation) would be ignored; remove them for "
                                 f"the cavity's modes, or use physics='coupled' (structure + air with the exact "
                                 f"radiation)")
            blocks = [acoustic_modes(parts, n_modes, f_min, f_max, f_target)]
        blocks.sort(key=lambda b: (0, b.meta["order"]) if "order" in b.meta else (1, b.label))
        from loudpy.results.output import apply
        self.results = self._finish(apply(ModeResults(blocks, self._meta(), self.model.boundary_nodes()), output))
        return self.results

    def _meta(self):
        return {"study": "Modes", "physics": self.physics, "geometry": str(self.model.geometry)}


# ════════════════════════════════════════════════════════════════════════════
#  Structural modes
# ════════════════════════════════════════════════════════════════════════════
def _structural_block(s, parts, label, order, s_vals, phi, K, M, C, hysteretic, viscous, f_min, f_max, params,
                      partners=False, lower=None, coil=None):
    """The block of a structural mode set; partners=True: every eigenpair (eig.with_partners; `lower`: the solved
    partners of a complex K with C), each row's s, half, partner_row and coil force φᵀ`coil` (None: no coil)."""
    from loudpy.physics.systems import meshes, nodal
    extra = {}
    if partners:
        s_vals, reduced, half, row = eig.with_partners(s_vals, phi, f_min, f_max, M, C, hysteretic, viscous, lower)
        frequencies, zeta = eig.frequency_and_zeta(s_vals)
        extra.update(s=s_vals, half=half, partner_row=row)
        if coil is not None:
            extra["coil_force"] = coil @ reduced
        norm = eig.NORM_STATE
    else:
        frequencies, zeta, loss, s_vals, phi = eig.filter_modes(s_vals, phi, f_min, f_max,
                                                                filter_halfplane=(hysteretic or viscous))
        reduced = eig.normalise_modes(phi, s_vals, M, C, hysteretic, viscous)
        eig.print_mode_summary(frequencies, zeta, loss, hysteretic, viscous)
        norm = eig.normalisation(hysteretic, viscous)
    full = np.array([s.meca.expand(reduced[:, i]) for i in range(reduced.shape[1])])
    dpn = int(s.meca.dofs_per_node)
    meta = {k: v for k, v in params.items() if np.isscalar(v)}
    meta["order"] = order
    meta["normalisation"] = norm
    if partners:
        meta["partners"] = True
    fields = {"u": nodal(full.reshape(len(frequencies), -1), len(s.meca.unique_tags), dpn)}
    return Block(meshes(s, parts), np.asarray(frequencies), fields, {"zeta": np.asarray(zeta), **extra}, meta, label)


def _lower(K, M, C, hysteretic, viscous, partners, solve):
    """The solved partners (lower half-plane, mac_deduplicate'd) when partners are asked of a complex K with C, else
    None: `solve(half)` gives the raw eigenpairs of a half-plane."""
    if not (partners and hysteretic and viscous):
        return None
    return eig.mac_deduplicate(*solve(-1), freq_tol_rad=1.0, mac_tol=0.99999)


def piles(parts: list) -> list[tuple[str, float]]:
    """(mesh group, |s|/2π [Hz]) where the overdamped eigenvalues of each Rayleigh-damped solid part accumulate:
    its high modes' s → −1/β (βK: η = βω grows past 2), by that frequency."""
    found = [(p.name, 1.0 / p.beta_ray / (2.0 * np.pi)) for p in select(parts, "solid") if p.beta_ray > 0.0]
    return sorted(found, key=lambda x: x[1])


def _multishift(K: sp.spmatrix, M: sp.spmatrix, C: sp.spmatrix | None, hysteretic: bool, viscous: bool,
                partners: bool, f_targets: list[float], n_per_shift: int, dedup_freq_tol_hz: float,
                mac_tol: float, band: tuple[float, float], parts: list) -> tuple[np.ndarray, np.ndarray, tuple | None,
                                                                                 dict]:
    """eig.multishift over f_targets, mac_deduplicate'd, with the solved partners (_lower) when asked; returns
    (s_vals, phi, lower, params): params say the shifts that stalled or failed and the parts of the band no shift
    reached (eig.SHIFT_ITERATIONS); a stalled shift also says where the parts' overdamped eigenvalues pile (piles)."""
    s_vals, phi, problems = eig.multishift(K, M, C, f_targets, n_per_shift, hysteretic, band=band)
    s_vals, phi = eig.mac_deduplicate(s_vals, phi, freq_tol_rad=2.0 * np.pi * dedup_freq_tol_hz, mac_tol=mac_tol)

    def lower_half(half: int) -> tuple[np.ndarray, np.ndarray]:
        s_l, phi_l, problems_l = eig.multishift(K, M, C, f_targets, n_per_shift, hysteretic, half, band=band)
        problems.extend(problems_l)
        return s_l, phi_l
    lower = _lower(K, M, C, hysteretic, viscous, partners, lower_half)
    near = [(name, f) for name, f in piles(parts) if f <= 4.0 * band[1]]
    if near and any("eigenvalues, to" in p for p in problems):
        where = ", ".join(f"{name!r} at {f:.0f} Hz" for name, f in near)
        warnings.warn(f"modes: the overdamped eigenvalues of Rayleigh-damped parts pile at |s|/2π = 1/(2πβ): {where} "
                      f"— a shift whose wanted set reaches a pile stops there; the modes are found by the shifts that "
                      f"do not (a loss factor, lp.Hysteretic, on such a part has no pile)", ConvergenceWarning,
                      stacklevel=3)
    return s_vals, phi, lower, ({"shift_problems": "; ".join(problems)} if problems else {})


def structural_modes(parts, f_min, f_max, *, n_per_shift=None, n_modes=None, f_target=100.0, f_targets=None,
                     dedup_freq_tol_hz=0.5, mac_tol=0.99, partners=False) -> Block:
    """Axisymmetric structural modes (m = 0): multishift (n_per_shift) or one ARPACK solve (n_modes); partners: every
    eigenpair with s and the coil force (see the module docstring)."""
    from loudpy.physics.systems import assemble
    s = assemble(parts)
    K, M = eig.to_csc_complex(s.K, s.M)
    [C] = eig.to_csc_complex(s.C)
    C, hysteretic, viscous = _damping(K, C)
    log.info("structure: K %s, viscous damping %s", "complex" if hysteretic else "real", "yes" if viscous else "no")
    if n_modes is not None:                                       # one ARPACK solve around f_target
        s_vals, phi = (eig.solve_qep(K, M, C, n_modes, f_target) if viscous
                       else eig.solve_gep(K, M, n_modes, f_target, hysteretic))
        s_vals, phi = eig.mac_deduplicate(s_vals, phi, freq_tol_rad=1.0, mac_tol=0.99999)
        lower = _lower(K, M, C, hysteretic, viscous, partners,
                       lambda half: eig.solve_qep(K, M, C, n_modes, f_target, half))
        params = dict(n_modes=n_modes, f_min=f_min, f_max=f_max, f_target=f_target)
    else:
        f_targets = f_targets if f_targets is not None else eig.default_shifts(f_min, f_max)
        s_vals, phi, lower, said = _multishift(K, M, C, hysteretic, viscous, partners, f_targets, n_per_shift,
                                               dedup_freq_tol_hz, mac_tol, (f_min, f_max), parts)
        params = dict(n_modes_per_shift=n_per_shift, n_shifts=len(f_targets), f_min=f_min, f_max=f_max, **said)
    coil = np.asarray(s.F, float).reshape(-1) if s.F is not None else None
    return _structural_block(s, parts, "m0", 0, s_vals, phi, K, M, C, hysteretic, viscous, f_min, f_max, params,
                             partners, lower, coil)


def fourier_modes(parts, m, f_min, f_max, n_per_shift=20, f_targets=None, dedup_freq_tol_hz=0.5,
                  mac_tol=0.99, partners=False) -> Block:
    """
    In-vacuo modes of azimuthal order m of the axisymmetric structure (multishift).

    The 3D mode is  u_r = U_r(r,z) cos mθ,  u_z = U_z(r,z) cos mθ,  u_θ = U_θ(r,z) sin mθ
    (each mode of order m ≥ 1 has a twin rotated by π/(2m): same frequency). m = 0 gives the
    axisymmetric modes (2 DOF per node); m ≥ 1 has 3 DOF per node (U_r, U_z, U_θ). The modes are
    normalised over the full 3D body (θ-integral π for m ≥ 1, 2π for m = 0). partners: every eigenpair (see the
    module docstring); the coil force of a mode of order m ≥ 1 is 0 (the coil pushes the same all around: cos 0θ).
    """
    from loudpy.physics.systems import assemble_fourier
    m = int(m)
    if m == 0:
        return structural_modes(parts, f_min, f_max, n_per_shift=n_per_shift, f_targets=f_targets,
                                dedup_freq_tol_hz=dedup_freq_tol_hz, mac_tol=mac_tol, partners=partners)
    s = assemble_fourier(parts, m)
    K, M = eig.to_csc_complex(s.K, s.M)
    [C] = eig.to_csc_complex(s.C)
    C, hysteretic, viscous = _damping(K, C)
    log.info("azimuthal order m = %d: %d DOF (3 per node), %d after constraints", m, s.meca.matrix_size, K.shape[0])
    f_targets = f_targets if f_targets is not None else eig.default_shifts(f_min, f_max)
    s_vals, phi, lower, said = _multishift(K, M, C, hysteretic, viscous, partners, f_targets, n_per_shift,
                                           dedup_freq_tol_hz, mac_tol, (f_min, f_max), parts)
    params = dict(azimuthal_order=m, n_modes_per_shift=n_per_shift, n_shifts=len(f_targets), f_min=f_min, f_max=f_max,
                  **said)
    coil = np.zeros(K.shape[0]) if select(parts, "coil") else None
    return _structural_block(s, parts, f"m{m}", m, s_vals, phi, K, M, C, hysteretic, viscous, f_min, f_max,
                             params, partners, lower, coil)


# ════════════════════════════════════════════════════════════════════════════
#  Acoustic modes (rigid structure)
# ════════════════════════════════════════════════════════════════════════════
ACOUSTIC_CAP = 1500                                   # most acoustic modes looked for (memory: n_dof × this)


def acoustic_modes(parts, n_modes=30, f_min=20.0, f_max=20_000.0, f_target=100.0) -> Block:
    """Every mode of the air alone from f_min to f_max, (H − ω²Q) p = 0 (real symmetric), mass-normalised pᵀQp = 1:
    n_modes is the first count looked for, grown until the band is covered (at most ACOUSTIC_CAP modes: when the
    band holds more, the modes found are kept and a ConvergenceWarning says where they stop). f_target: kept for scripts."""
    import warnings

    from loudpy.errors import ConvergenceWarning
    from loudpy.physics.systems import assemble_acoustic, meshes, nodal
    s = assemble_acoustic(parts)
    assert s.H is not None and s.Q is not None
    H, Q = s.H.tocsc().astype(float), s.Q.tocsc().astype(float)
    lam_max = float((2.0 * np.pi * f_max) ** 2)
    lam, phi, complete = eig.modes_up_to(H, Q, lam_max, n_modes, 1e-4 * lam_max, n_cap=max(n_modes, ACOUSTIC_CAP),
                                         tol=1e-10)
    freqs = np.sqrt(np.maximum(lam, 0.0)) / (2.0 * np.pi)
    if not complete:
        warnings.warn(f"acoustic modes: the {len(freqs)} found reach {freqs[-1]:.0f} Hz, not f_max = {f_max:g} Hz — "
                      f"the band holds more (lower f_max)", ConvergenceWarning, stacklevel=3)
    keep = (freqs >= f_min) & (freqs <= f_max)
    freqs, phi = freqs[keep], phi[:, keep]
    order = np.argsort(freqs)
    freqs, phi = freqs[order], phi[:, order]
    shapes = np.ascontiguousarray(phi.T)
    for k in range(len(freqs)):
        norm = shapes[k] @ (Q @ shapes[k])
        if norm > 1e-30:
            shapes[k] /= np.sqrt(norm)
    eig.print_acoustic_summary(freqs)
    meta = dict(n_modes=n_modes, f_min=f_min, f_max=f_max, f_target=f_target, complete=complete)
    return Block(meshes(s, parts), freqs, {"p": nodal(shapes, len(s.acou.unique_tags), 1)}, {}, meta, "acou")


# ════════════════════════════════════════════════════════════════════════════
#  Coupled structure + air modes, exact DtN radiation
# ════════════════════════════════════════════════════════════════════════════
def _goal_check(s, parts, Ks, Ms, Cs, nm, na, f_min, f_max, goal):
    """Goal-oriented stop of the covering: modal sum vs exact pressure at receivers (DtN form)."""
    from loudpy.solvers.linear import factorize
    F = s.F * float(goal.get("force", 1.0))
    rhs = np.zeros(Ks.shape[0], dtype=complex)
    rhs[:nm] = F
    xy = {}
    for o in parts:
        cc = np.asarray(o.node_coords).reshape(len(o.node_tags), -1)
        for t, c_ in zip(o.node_tags, cc):
            xy[int(t)] = c_[:2]
    axy = np.array([xy[int(t)] for t in s.acou.unique_tags])
    rec = np.array([int(np.argmin(np.sum((axy - np.asarray(q)) ** 2, axis=1))) for q in goal["receivers"]])
    freqs = np.asarray(goal.get("freqs", np.geomspace(max(20.0, f_min), f_max / 1.6, 30)))
    tol = float(goal.get("tol_db", 1.0))
    p_ex = np.empty((freqs.size, rec.size), dtype=complex)
    for i, f in enumerate(freqs):
        sv = 2j * np.pi * f
        x = factorize(sv * sv * Ms + sv * Cs + Ks).solve(rhs)
        p_ex[i] = -sv * x[nm:nm + na][rec]
    log.info("goal: exact pressure at %d receivers, %d frequencies (%.0f–%.0f Hz), tolerance %g dB",
             rec.size, freqs.size, freqs.min(), freqs.max(), tol)
    jw = 2j * np.pi * freqs[:, None]
    cache = {}

    def stop_fn(s_list, phi_list):
        for k in range(len(cache), len(s_list)):
            (sk,), (real,) = eig.real_modes([s_list[k]])
            x = phi_list[k]
            if not ((sk.real < 0) and (real or sk.imag > 0)):
                cache[k] = None
                continue
            x = x / np.sqrt(x @ (2.0 * sk * (Ms @ x) + Cs @ x))
            cache[k] = (sk, (0.5 if real else 1.0) * (x[:nm] @ F), -sk * x[nm:nm + na][rec])
        items = [v for v in cache.values() if v is not None]
        if not items:
            return False, "no mode yet"
        S = np.array([v[0] for v in items])
        A = np.array([v[1] for v in items])
        P = np.array([v[2] for v in items])
        p = (((jw / S) * A / (jw - S)) @ P
             + ((jw / np.conj(S)) * np.conj(A) / (jw - np.conj(S))) @ np.conj(P))
        e = 20 * np.log10(np.abs(p) / np.abs(p_ex))
        emax = float(np.abs(e).max())
        return emax <= tol, f"max error {emax:.2f} dB, rms {np.sqrt(np.mean(e ** 2)):.2f} dB ({len(items)} modes)"
    return stop_fn


def coupled_modes(parts, f_min=20.0, f_max=5000.0, n_per_shift=30, *, dedup_freq_tol_hz=0.5,
                  dedup_rel_tol=0.002, mac_tol=0.99, cover_zeta_max=0.999, cover_overlap=0.85, max_shifts=60,
                  dtn_center=None, dtn_half=True, dtn_order=None, cover_goal=None, cover_avoid_frac=0.25,
                  checkpoint_path=None, checkpoint_every=3, boundaries=None, meta=None) -> Block:
    """
    Coupled structure–air modes of the loudspeaker radiating in free space, with the exact DtN
    condition on the radiation arc(s) (lp.Radiation; one arc per half-space, oriented ±1).

    dtn_center : centre (0, z0) of every arc, {arc name: (0, z0)}, or None (found from each arc)
    dtn_half   : hemispheres on a rigid baffle through their centres (even orders), else spheres
    dtn_order  : truncation N (default ⌈k_max R⌉ + 10)

    The modes come from a gap-free covering of the s-plane (solvers.eigen.covering): every mode
    with f in [f_min, f_max] and ζ ≤ cover_zeta_max, including the heavily damped radiation
    modes the modal sum of the pressure needs, and the real (overdamped) eigenvalues, stored with
    Im(s) = 0. A real mode enters the modal sum once:
        p(jω) = Σ_oscillating [(jω/s)p a/(jω − s) + conjugate] + Σ_real (jω/s)p a/(jω − s)

    cover_avoid_frac : Rayleigh damping sends the structural modes above 1/(πβ) to ζ > 1, piling
                       them on the real axis at s = −1/β; the covering avoids a disc of radius
                       cover_avoid_frac/β around each pile (0: off).
    cover_goal       : stop once the modal sum matches the exact forced pressure within tol_db at
                       given receivers: dict(receivers=[(r, z), …], freqs=…, tol_db=1.0, force=1.0)
    checkpoint_path  : the modes found so far are written there (result format 3, atomic) every
                       checkpoint_every shifts

    Normalisation x_kᵀ(2 s_k Ms + Cs) x_k = 1 on the symmetric u–ψ–φ form (p = −sψ), so that for a
    structural force F:  u(jω) = Σ_k u_k (u_kᵀF)/(jω − s_k) + conj,  p(jω) = Σ_k (jω/s_k) p_k (u_kᵀF)/(jω − s_k) + conj.
    The block holds "u", "p", "zeta" and the eigenvalues "s".
    """
    from loudpy.physics.systems import assemble, dtn_system, meshes, nodal
    if not select(parts, "radiation"):
        raise ModelError("coupled modes need a radiation boundary (lp.Radiation)")
    s = assemble(parts, air=True)
    Ks, Ms, Cs, ds = dtn_system(s, parts, dtn_center, f_max, dtn_half, dtn_order)
    nm, na = ds["nm"], ds["na"]
    if np.abs(Cs).sum() == 0:
        raise ModelError("the coupled DtN system has no damping matrix (C = 0)")
    stop_fn = _goal_check(s, parts, Ks, Ms, Cs, nm, na, f_min, f_max, cover_goal) if cover_goal is not None else None
    avoid = []
    if cover_avoid_frac > 0:
        betas = sorted({float(getattr(o, "beta_ray", 0.0) or 0.0) for o in parts} - {0.0})
        for b in betas:
            if 1.0 / b <= 1.3 * 2 * np.pi * f_max:
                avoid.append((-1.0 / b + 0j, cover_avoid_frac / b))
    ms = meshes(s, parts)

    def block(s_raw, phi_raw, shifts, quiet=False):
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()) if quiet \
                else contextlib.nullcontext():
            if quiet:
                warnings.simplefilter("ignore")
            freqs, zeta, loss, s_vals, phi = eig.filter_modes(s_raw, phi_raw, f_min, f_max, filter_halfplane=True,
                                                              keep_real=True)
        phi = eig.normalise_symmetric(phi, s_vals, Ms, Cs)
        u = np.array([s.meca.expand(phi[:nm, k]) for k in range(phi.shape[1])])
        p = np.ascontiguousarray((-s_vals[None, :] * phi[nm:nm + na]).T)
        if not quiet:
            eig.print_mode_summary(freqs, zeta, loss, True, True)
        params = dict(n_modes_per_shift=n_per_shift, f_min=f_min, f_max=f_max, cover_zeta_max=cover_zeta_max,
                      exterior="dtn", dtn_arcs=", ".join(a["name"] for a in ds["arcs"]),
                      dtn_orders=len(ds["arcs"][0]["orders"]), dtn_half=dtn_half, n_shifts=len(shifts))
        fields = {"u": nodal(u.reshape(len(freqs), -1), len(s.meca.unique_tags), 2),
                  "p": nodal(p.reshape(len(freqs), -1), len(s.acou.unique_tags), 1)}
        return Block(ms, np.asarray(freqs), fields, {"zeta": np.asarray(zeta), "s": np.asarray(s_vals)}, params,
                     "fsi")

    def checkpoint(s_list, phi_list, shifts) -> None:
        b = block(np.array(s_list), np.column_stack(phi_list), shifts, quiet=True)
        tmp = f"{checkpoint_path}.partial"
        try:
            ModeResults([b], dict(meta or {}, checkpoint_shifts=len(shifts)), boundaries).save(tmp)
            Path(tmp).replace(checkpoint_path)
            log.info("checkpoint: %d modes after %d shifts → %s", len(b), len(shifts), checkpoint_path)
        except OSError as e:                                       # e.g. a synced folder holding the file
            log.warning("checkpoint skipped (%s: %s)", type(e).__name__, e)

    s_vals, phi, shifts = eig.covering(
        Ks, Ms, Cs, f_min, f_max, n_per_shift, zeta_cover=cover_zeta_max, overlap=cover_overlap,
        max_shifts=max_shifts, freq_tol_rad=2.0 * np.pi * dedup_freq_tol_hz, mac_tol=mac_tol,
        rel_tol=dedup_rel_tol, stop_fn=stop_fn, avoid=avoid,
        progress_fn=checkpoint if checkpoint_path else None, progress_every=checkpoint_every)
    return block(s_vals, phi, shifts)
