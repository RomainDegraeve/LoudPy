"""
loudpy.physics.room — air domains as modes coupled to the drivers' modes, a room's absorbing walls among them.

An air domain (the cavity of a cabinet, a room) is its rigid-wall modes ψ_n (κ_n² = (ω_n / c)², ψᵀMψ = 1, CavityModes)
and its coupling with the structure's modes, S = Bcᵀ ψ (structure × air modes) and the static correction R
(DriverCavityCoupling). Absorbing walls add their admittance projected on the modes:

    (κ² − k² + i η κ k) P + i k A(f) P = −ρ ω² Sᵀ q,      A(f) = Σ_walls β_w(f) M_w,   M_w = ∫_wall ψ ψᵀ dS

(e^{iωt}, k = ω / c, β the normalised admittance ρc / Z, lp.rooms.Absorption). Eliminating P loads the structure
with ρ ω² (S D(f) Sᵀ + R), D = (κ² − k² + i η κ k + i k A)⁻¹ — dense when A is, a matrix of the size of the air's
modes per frequency. Several domains add their loads (the inside of a cabinet on the drivers' rear, the room on
their front).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from loudpy.fem.tet10 import surface_quadrature


def modal_denominator(kappa2, k, eta: float = 0.0) -> np.ndarray:
    """κ² − k² + i η κ k: an air's modal impedance D inverted (rigid walls), each mode — the one place it is written.
    k a wavenumber, or several (an array: then (n_k, n_modes))."""
    kappa2 = np.asarray(kappa2, float)
    kappa = np.sqrt(np.maximum(kappa2, 0.0))
    k = np.asarray(k, float)
    if k.ndim:
        return kappa2[None, :] - k[:, None] ** 2 + 1j * eta * kappa[None, :] * k[:, None]
    return kappa2 - k * k + 1j * eta * kappa * k


def wall_matrices(modes, walls: dict) -> dict:
    """{wall name: M_w = ∫_wall ψ_n ψ_m dS (n_modes × n_modes)} of CavityModes on TRI6 faces {name: faces}."""
    out = {}
    for name, tri in walls.items():
        if not len(tri):
            continue
        _, wq, surf_nodes, W = surface_quadrature(modes.nodes, tri)
        psi = W @ modes.psi[surf_nodes]                               # (n_q, n_modes) at the quadrature points
        out[name] = psi.T @ (np.asarray(wq).ravel()[:, None] * psi)
    return out


@dataclass
class AirModes:
    """One air domain as modes, its coupling with the structure's modes and its absorbing walls: S (n_s × n_a), R
    (n_s × n_s), κ² (n_a), η its modal loss factor, walls {name: M_w} and absorption {name: lp.Absorption}."""
    S: np.ndarray
    R: np.ndarray
    kappa2: np.ndarray
    eta: float = 0.0
    walls: dict = field(default_factory=dict)
    absorption: dict = field(default_factory=dict)

    def admittance(self, f: float) -> np.ndarray | None:
        """A(f) = Σ β_w(f) M_w (None: rigid walls)."""
        A = None
        for name, M in self.walls.items():
            a = self.absorption.get(name)
            if a is None:
                continue
            beta = complex(a.beta([f])[0])
            if beta != 0:
                A = beta * M if A is None else A + beta * M
        return A

    def inverse(self, f: float, c: float) -> np.ndarray:
        """D⁻¹(f) = diag(κ² − k² + i η κ k) + i k A(f) (dense; a vector of its diagonal when A is None)."""
        k = 2 * np.pi * f / c
        d = modal_denominator(self.kappa2, k, self.eta)
        A = self.admittance(f)
        return d if A is None else np.diag(d) + 1j * k * A

    def load(self, f: float, rho: float, c: float) -> np.ndarray:
        """ρ (S D Sᵀ + R) (n_s × n_s): the structure's load per ρ ω² of this air at f."""
        Dinv = self.inverse(f, c)
        X = self.S.T / Dinv[:, None] if Dinv.ndim == 1 else np.linalg.solve(Dinv, self.S.T.astype(complex))
        return rho * (self.S @ X + self.R)

    def pressures(self, f: float, q: np.ndarray, rho: float, c: float) -> np.ndarray:
        """The modal pressures P = −ρ ω² D Sᵀ q (n_a [, n_rhs])."""
        w = 2 * np.pi * f
        rhs = self.S.T @ q
        Dinv = self.inverse(f, c)
        X = rhs / (Dinv.reshape((-1,) + (1,) * (rhs.ndim - 1))) if Dinv.ndim == 1 else np.linalg.solve(Dinv, rhs)
        return -rho * w * w * X


def solve_forced(freqs, F, w_s, zeta, airs, rho, c, coils=None, circuit=None):
    """
    Forced response of the structure's modes (ω_s, ζ: drivers, walls) loaded by air domains (AirModes, each S padded
    to the structure's modes): q (n_f, n_s[, n_rhs]) and each domain's modal pressures [(n_f, n_a[, n_rhs])]; a
    voltage (coils) or a circuit (physics.modal.add_electric): F ignored, the electrical unknowns returned too.
    """
    from loudpy.physics.builder import BlockSolver, Field, SystemBuilder, Term
    from loudpy.physics.modal import add_driver_modes, add_electric
    F = np.asarray(F)
    n_s = len(w_s)
    b = SystemBuilder()
    b.add_field(Field("q", n_s))
    add_driver_modes(b, w_s, zeta, None, None, np.zeros(0), rho, c)

    def loads(z):
        n_y = b.fields["q"].size
        out = np.zeros((n_y, n_y), complex)
        for air in airs:
            out[:n_s, :n_s] += air.load(z.imag / (2 * np.pi), rho, c)
        return out
    b.add(Term("q", "q", loads, power=2))
    fld = add_electric(b, coils, circuit)
    solver = BlockSolver(b, small=["q", fld] if fld is not None else "q")
    rhs = F.shape[1:]
    q = np.zeros((len(freqs), n_s) + (() if fld is not None else rhs), complex)
    P = [np.zeros((len(freqs), len(a.kappa2)) + (() if fld is not None else rhs), complex) for a in airs]
    E = np.zeros((len(freqs), b.fields[fld].size), complex) if fld is not None else None
    from loudpy import progress
    for i, f in enumerate(freqs):
        progress.step("frequency", i + 1, len(freqs))
        x = solver.solve(2j * np.pi * f) if fld is not None else \
            solver.solve(2j * np.pi * f, rhs=F.astype(complex))
        x = x[0]
        q[i] = x["q"][:n_s]
        if fld is not None:
            E[i] = x[fld]
        for k, air in enumerate(airs):
            P[k][i] = air.pressures(f, q[i], rho, c)
    return (q, P, E) if fld is not None else (q, P)


__all__ = ["AirModes", "wall_matrices", "solve_forced"]
