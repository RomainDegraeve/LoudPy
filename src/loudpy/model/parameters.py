"""
Parameters: named values a model refers to, for parametric studies (the global parameters of commercial FE software).

    p = lp.Parameters(t_cone=0.3e-3, E_cone=3.5e9, h=1e-3)
    model = lp.Model("speaker.geo", parameters=p)
    model.add(lp.Solid("cone", "Paper", E=lp.P("E_cone"), mesh_size=lp.P("h")),
              lp.Solid("surround", "Rubber", mesh_size=0.5 * lp.P("h")))

    def builder(occ, p):                       # a geometry builder whose 2nd argument is named p (or params)
        return {"plate": occ.addRectangle(0, 0, 0, 0.1, p["t"])}

    model.with_parameters(E_cone=4e9)          # a copy of the model with other values
    lp.Sweep(lp.Modes(model), "E_cone", [3e9, 3.5e9, 4e9]).solve(f_max=3000)

lp.P(name) stands for a parameter in any numeric field of an item (sizes, PML settings, material overrides,
damping coefficients); `a * lp.P(name) + b` is allowed. The values are resolved, and checked, when the model
is meshed or checked. Parameter values given to a builder enter the mesh signature.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import numpy as np

from loudpy.errors import ModelError

__all__ = ["Parameters", "P", "resolve", "names_in"]


@dataclasses.dataclass(frozen=True)
class P:
    """A reference to a parameter: value = scale · parameters[name] + offset."""
    name: str
    scale: float = 1.0
    offset: float = 0.0

    def value(self, params: Mapping) -> float:
        """The value of the reference with these parameters: scale · params[name] + offset."""
        if params is None or self.name not in params:
            known = sorted(params) if params else []
            raise ModelError(f"unknown parameter {self.name!r}; parameters: {known}")
        return self.scale * params[self.name] + self.offset

    def __mul__(self, k):
        return P(self.name, self.scale * float(k), self.offset * float(k))

    __rmul__ = __mul__

    def __truediv__(self, k):
        return self * (1.0 / float(k))

    def __add__(self, k):
        return P(self.name, self.scale, self.offset + float(k))

    __radd__ = __add__

    def __sub__(self, k):
        return self + (-float(k))

    def __repr__(self) -> str:
        s = f"P({self.name!r})"
        if self.scale != 1.0:
            s = f"{self.scale:g}*{s}"
        if self.offset:
            s = f"{s} + {self.offset:g}"
        return s


class Parameters(Mapping):
    """Named real values (SI units). Immutable: with_(**changes) gives a new set."""

    def __init__(self, **values: float) -> None:
        def ok(v):
            try:
                return np.isfinite(float(v)) and not isinstance(v, (str, bytes, bool))
            except (TypeError, ValueError):
                return False
        bad = {k: v for k, v in values.items() if not ok(v)}
        if bad:
            raise ModelError(f"parameters must be finite numbers, got {bad}")
        self._values = {k: float(v) for k, v in values.items()}

    def __getitem__(self, name):
        return self._values[name]

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def with_(self, **changes: float) -> Parameters:
        """A copy with some values changed (only existing names)."""
        unknown = set(changes) - set(self._values)
        if unknown:
            raise ModelError(f"unknown parameters {sorted(unknown)}; parameters: {sorted(self._values)}")
        return Parameters(**{**self._values, **changes})

    def __repr__(self) -> str:
        return "Parameters(" + ", ".join(f"{k}={v:g}" for k, v in self._values.items()) + ")"

    def __eq__(self, other):
        return isinstance(other, Parameters) and other._values == self._values

    __hash__ = None  # type: ignore[assignment]   # mutable-looking equality: not hashable


def names_in(obj) -> set[str]:
    """The parameters (lp.P) an object refers to: in its fields (nested dataclasses), lists and dicts."""
    if isinstance(obj, P):
        return {obj.name}
    if isinstance(obj, (list, tuple)):
        return set().union(*(names_in(x) for x in obj)) if obj else set()
    if isinstance(obj, dict):
        return set().union(*(names_in(x) for x in obj.values())) if obj else set()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return set().union(*(names_in(getattr(obj, f.name)) for f in dataclasses.fields(obj)))
    return set()


def has_references(obj) -> bool:
    """True if a P appears in the fields of an item (nested dataclasses included)."""
    if isinstance(obj, P):
        return True
    if isinstance(obj, (tuple, list)):
        return any(has_references(x) for x in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return any(has_references(getattr(obj, f.name)) for f in dataclasses.fields(obj))
    return False


def resolve(obj, params):
    """A copy of an item (dataclass) with every P replaced by its value (nested dataclasses too); the item
    itself when it holds no reference. The copy is validated again by its own checks."""
    if isinstance(obj, P):
        return obj.value(params)
    if isinstance(obj, (tuple, list)):
        return type(obj)(resolve(x, params) for x in obj) if has_references(obj) else obj
    if not (dataclasses.is_dataclass(obj) and not isinstance(obj, type)) or not has_references(obj):
        return obj
    changes = {f.name: resolve(getattr(obj, f.name), params) for f in dataclasses.fields(obj)
               if has_references(getattr(obj, f.name))}
    init = {f.name for f in dataclasses.fields(obj) if f.init}
    out = dataclasses.replace(obj, **{k: v for k, v in changes.items() if k in init})
    for k, v in changes.items():
        if k not in init:
            object.__setattr__(out, k, v)
    return out


def plain(x):
    """A value as plain data (JSON-able): numbers, strings, lists, None; lp.P as {"P": name[, scale, offset]};
    complex as {"complex": [re, im]}; NumPy values and arrays as numbers and lists; a path as text. Anything else is
    returned as it is (lp.schema.to_value describes building blocks on top of this)."""
    from pathlib import Path
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (int, float)):
        return x
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, complex):
        return {"complex": [x.real, x.imag]} if x.imag else x.real
    if isinstance(x, np.ndarray):
        return [plain(v) for v in x.tolist()]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, P):
        out: dict = {"P": x.name}
        if x.scale != 1.0:
            out["scale"] = x.scale
        if x.offset != 0.0:
            out["offset"] = x.offset
        return out
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    return x
