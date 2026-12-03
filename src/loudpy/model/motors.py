"""
The coil models — a driver's motor: the blocked coil's impedance Z(s) and its force factor Bl. A drive holds one
(lp.Voltage(U, motor=…), a circuit's Coil(…, model=…)); loudpy.circuit re-exports them.

    Semi(Re, Bl, Le, n)       Re + sⁿ Le
    Leach(Re, Bl, K, n)       Re + K sⁿ
    LR2(Re, Bl, Le, R2, L2)   Re + s Le + (R2 ∥ s L2)
    Wright(Re, Bl, Krm, Erm, Kxm, Exm)
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from loudpy.errors import ModelError


# ── coil models (the magnetic side): Z(s) of the blocked coil, and its force factor ─────────────────────────────────
@dataclass
class Semi:
    """Re + (s)ⁿ Le: a resistance and a (semi-)inductance (n = 1: an inductance; n < 1: eddy-current losses)."""
    Re: float
    Bl: float
    Le: float = 0.0
    n: float = 1.0

    def impedance(self, s: complex) -> complex:
        """The blocked coil's impedance at s = jω [Ω]."""
        return self.Re + s ** self.n * self.Le


@dataclass
class Leach:
    """Leach's model: Re + K (s)ⁿ (the semi-inductance under its usual names)."""
    Re: float
    Bl: float
    K: float = 0.0
    n: float = 0.7

    def impedance(self, s: complex) -> complex:
        """The blocked coil's impedance at s = jω [Ω]."""
        return self.Re + self.K * s ** self.n


@dataclass
class LR2:
    """The LR-2 model: Re + s Le + (R2 ∥ s L2) — the coil inductance and the eddy-current branch."""
    Re: float
    Bl: float
    Le: float = 0.0
    R2: float = 0.0
    L2: float = 0.0

    def impedance(self, s: complex) -> complex:
        """The blocked coil's impedance at s = jω [Ω]."""
        par = 0.0 if self.R2 == 0 or self.L2 == 0 else self.R2 * s * self.L2 / (self.R2 + s * self.L2)
        return self.Re + s * self.Le + par


@dataclass
class Wright:
    """Wright's empirical model: Re + Krm ω^Erm + j Kxm ω^Exm (ω = 2πf)."""
    Re: float
    Bl: float
    Krm: float = 0.0
    Erm: float = 1.0
    Kxm: float = 0.0
    Exm: float = 1.0

    def impedance(self, s: complex) -> complex:
        """The blocked coil's impedance at s = jω [Ω]."""
        w = abs(complex(s).imag)
        return self.Re + self.Krm * w ** self.Erm + 1j * self.Kxm * w ** self.Exm


COIL_MODELS = (Semi, Leach, LR2, Wright)
type CoilModel = Semi | Leach | LR2 | Wright      # a driver's motor


def unplain(v: Any) -> Any:
    """A plain value back: {"P": …} a parameter reference (lists too)."""
    from loudpy.model.parameters import P
    if isinstance(v, dict) and "P" in v:
        return P(v["P"], float(v.get("scale", 1.0)), float(v.get("offset", 0.0)))
    if isinstance(v, list):
        return [unplain(x) for x in v]
    return v


def motor_to_dict(m: CoilModel | None) -> dict | None:
    """A coil model (a driver's motor) as plain data: {"type": "Semi", "Re": …, …}; None stays None."""
    if m is None:
        return None
    from loudpy.model.parameters import plain
    return {"type": type(m).__name__, **{k: plain(getattr(m, k)) for k in m.__dataclass_fields__}}


def motor_from_dict(d: Mapping[str, Any] | CoilModel | None) -> CoilModel | None:
    """The coil model of motor_to_dict (also a result file's description of it); None stays None."""
    if d is None or isinstance(d, COIL_MODELS):
        return d
    models = {t.__name__: t for t in COIL_MODELS}
    d = dict(d)
    kind = str(d.pop("type")).split(".")[-1]
    if kind not in models:
        raise ModelError(f"a motor is one of {list(models)}, got {kind!r}")
    return models[kind](**{k: unplain(v) for k, v in d.items() if k in models[kind].__dataclass_fields__})
