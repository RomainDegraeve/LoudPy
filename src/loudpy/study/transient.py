"""
Transient: time response of the structure to a force signal on the coil.

    res = lp.Transient(model, drive=lp.Force(signal, fs=48_000)).solve()

Geometrically nonlinear (total Lagrangian) axisymmetric structure with Rayleigh damping,
generalised-α time integration (loudpy.solvers.time). signal[k] is the force [N] at t = k / fs;
the run starts at rest and covers len(signal) − 1 steps (or n_steps / duration).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from loudpy.errors import ModelError
from loudpy.model.drives import Force
from loudpy.physics.registry import select
from loudpy.results.results import Block, TimeResults
from loudpy.study.base import Study, timed

if TYPE_CHECKING:
    from loudpy.model.model import Model
    from loudpy.results.output import Output


class Transient(Study):
    """Time response (generalised-alpha, Newton–Raphson for the nonlinear coil) to a Force signal.

        res = lp.Transient(model, drive=lp.Force(signal, fs=48000)).solve(duration=0.1)"""
    def __init__(self, model: Model, drive: Force, nonlinear: bool = True, rho_inf: float = 0.8,
                 nr_tol: float = 1e-5, nr_max_iter: int = 10) -> None:
        super().__init__(model)
        if not (isinstance(drive, Force) and drive.is_signal and drive.fs):
            raise ModelError("Transient needs lp.Force(signal, fs=...)")
        if not nonlinear:
            raise NotImplementedError("only the nonlinear (total Lagrangian) transient is available; for "
                                      "small amplitudes it gives the linear response")
        if not 0 <= rho_inf <= 1:
            raise ModelError(f"Transient: rho_inf must be in [0, 1], got {rho_inf!r}")
        if not nr_tol > 0 or not int(nr_max_iter) >= 1:
            raise ModelError(f"Transient: nr_tol > 0 and nr_max_iter ≥ 1, got {nr_tol!r} and {nr_max_iter!r}")
        self.drive, self.rho_inf, self.nr_tol, self.nr_max_iter = drive, rho_inf, nr_tol, nr_max_iter

    def _check_damping(self) -> None:
        """Hysteretic damping (a loss factor, complex stiffness) has no time-domain form: refuse it rather
        than run the region undamped."""
        from loudpy.model.damping import Hysteretic
        hyst = [r.name for r in self.model.regions if isinstance(getattr(r, "damping", None), Hysteretic)]
        if hyst:
            raise ModelError(f"Transient: {', '.join(map(repr, hyst))} use hysteretic damping (a loss factor), which "
                             f"exists only in frequency-domain studies; use lp.Rayleigh() (the material's fit) or "
                             f"lp.Rayleigh.from_loss_factor(eta) for a transient study")

    @timed
    def solve(self, n_steps: int | None = None, duration: float | None = None,
              output: Output | None = None) -> TimeResults:
        """Integrate in time (generalized-α, Newton for the geometric nonlinearity) for n_steps steps or a
        duration [s]; returns TimeResults. output: an lp.Output (fields kept, every n-th step, full-rate probes)."""
        from loudpy.physics.structural import MecaAssemblerNL
        from loudpy.physics.systems import System, meshes, nodal
        from loudpy.solvers.time import free_dof_reducer, generalized_alpha_newton
        if n_steps is not None and not int(n_steps) >= 1:
            raise ModelError(f"Transient.solve: n_steps must be ≥ 1, got {n_steps!r}")
        if duration is not None and not duration > 0:
            raise ModelError(f"Transient.solve: duration must be > 0 s, got {duration!r}")
        sig = np.asarray(self.drive.amplitude, float)
        dt = 1.0 / float(self.drive.fs)  # type: ignore[arg-type]   # checked by the drive (a signal has fs)
        if duration is not None:
            n_steps = int(round(duration / dt))
        n_steps = len(sig) - 1 if n_steps is None else int(n_steps)
        if n_steps > len(sig) - 1:
            raise ModelError(f"the signal has {len(sig)} samples: at most {len(sig) - 1} steps")
        self._check_damping()
        parts = self._parts()
        coils = select(parts, "coil")
        if not coils:
            raise ModelError("the model has no coil boundary (lp.Coil)")
        comps = {1 if tuple(c.direction) == (1,) else 0 for c in coils}   # axial (z) or radial (r) drive
        comp = max(comps)

        nl = MecaAssemblerNL(parts)
        n_dof = nl.matrix_size
        free = nl._free_dofs(parts)
        nl._free = free
        K_T0, M_full, _, _ = nl.assemble_tangent(np.zeros(n_dof))
        M_red = M_full[free, :][:, free].tocsc()
        reduce = free_dof_reducer(K_T0, free)                           # one CSR pattern for every tangent

        F_red = coil_force(coils, nl, n_dof)[free]
        F_red = F_red / F_red.sum()

        def tangent(u_full):
            K_T, _, C, F_int = nl.assemble_tangent(u_full)
            return K_T, C, F_int

        from dataclasses import replace

        from loudpy.results.output import Output
        if output is not None and not isinstance(output, Output):
            raise ModelError(f"output= takes an lp.Output, got {type(output).__name__}")
        unknown = [f for f in (output.fields or ()) if f not in ("u", "v", "a")] if output is not None else []
        if unknown:
            raise ModelError(f"Output(fields=…): no field {unknown} in these results (fields: ['u', 'v', 'a'])")
        every, keep = 1, ("u", "v", "a")
        inside = output is not None and not output.probes            # (full-rate probes need every step's field:
        if output is not None and inside:                             #  thinned after, by Output)
            every = output.every
            keep = tuple(output.fields) if output.fields is not None else keep
        t, U, V, A, _ = generalized_alpha_newton(
            tangent, M_red, reduce, free, n_dof, F_red, sig, dt, n_steps, rho_inf=self.rho_inf,
            nr_max_iter=self.nr_max_iter, nr_tol=self.nr_tol, reuse_tangent=True, reuse_max_iter=3, every=every,
            keep=keep)
        asked = output
        if output is not None and inside:
            output = replace(output, every=1, fields=None)            # (already applied)
        n = len(nl.unique_tags)
        fields = {k: nodal(np.asarray(x), n, 2) for k, x in (("u", U), ("v", V), ("a", A)) if x is not None}
        extra = {"force": np.real(sig)[::every]} if len(sig) == n_steps + 1 else {}
        params = dict(dt=dt, n_steps=n_steps, nr_max_iter=self.nr_max_iter, nr_tol=self.nr_tol, rho_inf=self.rho_inf,
                      t_total=float(n_steps * dt), force_amplitude=1.0, force_direction="_z_" if comp else "_r_")
        block = Block(meshes(System(nl, None, None, None), parts), np.asarray(t), fields, extra, params, "run0")
        meta = {"study": "Transient", "fs": float(self.drive.fs),  # type: ignore[arg-type]
                "geometry": str(self.model.geometry)}
        from loudpy.results.output import apply
        res = apply(TimeResults([block], meta, self.model.boundary_nodes()), output)
        if asked is not None:
            res.meta["output"] = asked.describe()                     # (what was asked, applied while computed)
        self.results = self._finish(res)
        return self.results


def coil_force(coils, nl, n_dof) -> np.ndarray:
    """The coil force pattern on the structure's DOFs (n_dof,): every coil edge's consistent nodal forces ∫ N 2πr ds,
    each along its coil's direction (r: DOF 0, z: DOF 1 of a node) — the frequency response's (physics.forcing)
    before its normalisation."""
    from loudpy.fem.assembly import cell_tabulation
    from loudpy.fem.kernels import boundary_load_kernel
    F = np.zeros(n_dof)
    for coil in coils:
        comp = 1 if tuple(coil.direction) == (1,) else 0
        pos = {int(t): i for i, t in enumerate(coil.node_tags)}
        edges = np.asarray(coil.edges)
        ec = np.ascontiguousarray([[coil.node_coords[pos[int(t)]][:2] for t in edge] for edge in edges], dtype=float)
        N, dN, w = cell_tabulation(1, edges.shape[1])
        fe = np.empty(edges.shape)
        boundary_load_kernel(ec, N, dN, w, np.ones((len(ec), len(w))), True, fe)
        for i, edge in enumerate(edges):
            for k, t in enumerate(edge):
                F[2 * nl.tag_to_local[int(t)] + comp] += fe[i, k]
    return F
