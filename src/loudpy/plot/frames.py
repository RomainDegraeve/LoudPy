"""
A drawing at every instant of the period without evaluating it again. What a harmonic field shows at the phase φ is
Re(x e^{iφ}) (loudpy.plot.display, show "instant"): linear in its complex amplitude x. So the points of a deformed
shape and the values coloured are kept once as complex amplitudes, and each frame is cos φ · Re x − sin φ · Im x —
what a player's frames and a phase slider need (several frames a second).

    frames = Frames(base, moves, values, clim)    kept once (Resolved.frames, view3d.revolved_layers)
    points, values = frames.at(30.0)              the frame at 30°: what resolving the spec at that phase draws
    instant_amplitudes(x, component)              the complex amplitudes whose instant is what a field shows
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from loudpy.plot import display


@dataclass
class Frames:
    """
    A drawing over the period (module docstring): its points at rest `base` (n, 3) moved by Re(moves e^{iφ}) (moves
    (n, 3) complex, None: they stay), and its values Re(values e^{iφ}) — values (n,) complex; (n, k) complex with
    `norm` the length of each row (a vector's magnitude), else the rows themselves (arrows); None: the values stay as
    drawn. clim: the colour range kept over the period (the colours do not rescale from one frame to the next).
    """
    base: np.ndarray
    moves: np.ndarray | None = None
    values: np.ndarray | None = None
    norm: bool = False
    clim: tuple[float, float] | None = None

    def at(self, phase: float) -> tuple[np.ndarray, np.ndarray | None]:
        """(points, values) of the frame at `phase` [°]."""
        turn = np.exp(1j * np.deg2rad(float(phase)))
        points = self.base if self.moves is None else self.base + np.real(self.moves * turn)
        if self.values is None:
            return points, None
        v = np.real(self.values * turn)
        return points, (np.linalg.norm(v, axis=1) if self.norm and v.ndim == 2 else v)

    def mirrored(self) -> Frames:
        """Both sides of the axis (a 2D axisymmetric drawing with mirror): the points again at −x, after these."""
        flip = np.array([-1.0, 1.0, 1.0])
        return Frames(np.vstack([self.base, self.base * flip]),
                      None if self.moves is None else np.vstack([self.moves, self.moves * flip]),
                      None if self.values is None else np.concatenate([self.values, self.values]), self.norm,
                      self.clim)

    def subset(self, rows: np.ndarray | slice) -> Frames:
        """The frames of some points only (arrows at some nodes)."""
        return Frames(self.base[rows], None if self.moves is None else self.moves[rows],
                      None if self.values is None else self.values[rows], self.norm, self.clim)


def instant_amplitudes(x: Any, component: str | None) -> tuple[np.ndarray, bool]:
    """(amplitudes, norm) whose instant at φ — Re(amplitudes e^{iφ}), each row's length when norm — is what
    display.component(x, component, "instant", φ) shows of a field or of data at points (n, components): a scalar's
    values, one component's, or every component (the magnitude: norm; "vector": the arrows)."""
    values = np.asarray(x.values)
    if not display.is_vector(x):
        return values, False
    names = display.component_names(x)
    if component in names:
        return values[:, names.index(component)], False
    return values, component != "vector"


def instant_range(amplitudes: np.ndarray, norm: bool) -> tuple[float, float]:
    """The colour range of an instant kept over the period: 0 … the largest length (a magnitude), else symmetric
    about 0 up to the largest modulus."""
    a = np.abs(amplitudes)
    top = float(np.nanmax(np.linalg.norm(a, axis=1) if norm and a.ndim == 2 else a)) if a.size else 0.0
    top = top or 1.0
    return (0.0, top) if norm else (-top, top)


def padded(points: np.ndarray) -> np.ndarray:
    """Points (n, 2) or (n, 3) as (n, 3) (z = 0 for a drawing in the r–z plane); complex offsets too."""
    p = np.asarray(points)
    if p.shape[1] >= 3:
        return p[:, :3]
    out = np.zeros((len(p), 3), dtype=p.dtype)
    out[:, :p.shape[1]] = p
    return out
