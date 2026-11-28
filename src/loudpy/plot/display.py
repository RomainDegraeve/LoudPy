"""
How a value is displayed — one place for every plot, table, field and export: which part of a complex amplitude
(the "show") and which component of a vector. Both work on lp.Data (a "component" dimension for a vector) and on
lp.Field (values (nodes, components)), and say which of their choices apply to a given value, so a program offers
exactly the choices that work.

    shows(x)                       the shows that apply: complex → modulus, real, imaginary, phase, dB, instant (and
                                   SPL for a pressure); real → as it is, modulus, dB (SPL for a pressure)
    show(x, "instant", phase=90)   Re(x e^{iφ}) — the value at one instant of the period (φ in degrees)
    components(x)                  a vector's choices: its components ("r", "z", "theta" / "x", "y", "z"),
                                   "magnitude" (the length) and "vector" (all of them: a curve each, arrows on a field)
    component(x, "z", show)        one component, or the magnitude of the shown parts, or all of them

SHOWS:
  auto      SPL for a complex pressure, the modulus for another complex value, the value itself otherwise
  abs       modulus |x|                       real, imag   the parts           phase   arg x [°]
  db        20 log10 |x| / 1 (dB re 1 unit)   spl          dB re 20 µPa (a pressure, RMS)
  instant   Re(x e^{iφ}): the field or curve at a phase of the period (a control 0…345°: play it to animate)
"""
from __future__ import annotations

import dataclasses

import numpy as np

SHOWS = ("auto", "abs", "real", "imag", "phase", "db", "spl", "instant")
LABELS = {"auto": "automatic", "abs": "modulus", "real": "real part", "imag": "imaginary part", "phase": "phase [°]",
          "db": "level [dB re 1 unit]", "spl": "SPL [dB re 20 µPa]", "instant": "instant (rolling phase)"}
VECTOR_CHOICES = ("magnitude", "vector")
_OLD = {"r": "r", "z": "z", "theta": "theta"}                     # former shows that were components


def _values(x) -> np.ndarray:
    return np.asarray(x.values)


def is_field(x) -> bool:
    """An lp.Field (values on a mesh), not lp.Data."""
    return hasattr(x, "mesh")


def is_pressure(x) -> bool:
    """A pressure (SPL applies)."""
    q = x.quantity
    return q.name in ("p", "pressure", "Re p", "Im p") or getattr(q, "kind", "") in ("pressure",) or \
        "pressure" in q.label.lower() and not q.unit.startswith("dB")


def is_complex(x) -> bool:
    """A complex amplitude (harmonic results, modes with damping)."""
    return np.iscomplexobj(_values(x))


def is_vector(x) -> bool:
    """A vector: a field with several components per node, or Data with a "component" dimension."""
    return x.is_vector if is_field(x) else "component" in x.dims


def shows(x) -> list[str]:
    """The shows that apply to this value (module docstring)."""
    if _values(x).dtype.kind not in "fciu":
        return ["auto"]
    if is_complex(x):
        out = ["auto", "abs", "real", "imag", "phase", "db", "instant"]
    else:
        out = ["auto", "abs", "db"]
    if is_pressure(x):
        out.insert(out.index("db") + 1, "spl")
    return out


def needs_phase(x, show_: str) -> bool:
    """Whether this show of this value has a phase control (the instant of a complex amplitude)."""
    return show_ == "instant" and is_complex(x)


def resolved(x, show_: str | None) -> str:
    """The show actually used ("auto" and a show that does not apply replaced: the first that does)."""
    s = show_ or "auto"
    if s == "auto":
        if is_complex(x):
            return "spl" if is_pressure(x) else "abs"
        return "real"
    if s in ("real",) and not is_complex(x):
        return "real"
    if s not in shows(x):
        raise ValueError(f"show {s!r} does not apply to {x.quantity.label.lower()} "
                         f"({'complex' if is_complex(x) else 'real'} values); it takes {shows(x)}")
    return s


def show(x, show_: str | None = None, phase: float = 0.0, unwrap: bool = True):
    """The value as shown (real numbers): lp.Data or lp.Field of the same shape. phase [°] for "instant"."""
    s = resolved(x, show_)
    if s == "real":
        return x if not is_complex(x) else x.real
    if s == "imag":
        return x.imag
    if s == "abs":
        return x.abs() if not is_field(x) else _field_part(x, np.abs(_values(x)), "abs")
    if s == "phase":
        if is_field(x):
            return _field_part(x, np.rad2deg(np.angle(_values(x))), "phase_deg")
        return x.phase(deg=True, unwrap=unwrap)
    if s == "db":
        v = 20 * np.log10(np.maximum(np.abs(_values(x)), 1e-300))
        return _field_part(x, v, "db") if is_field(x) else x._new(v, x.quantity.part("db"))
    if s == "spl":
        return x.spl()
    if s == "instant":
        v = np.real(_values(x) * np.exp(1j * np.deg2rad(phase)))
        if is_field(x):
            return x.with_values(v, x.quantity.part("real"), phase=float(phase))
        return x._new(v, x.quantity.part("real"), phase=float(phase))
    raise ValueError(f"show: one of {SHOWS}, got {show_!r}")


def _field_part(f, values, part):
    return f.with_values(values, f.quantity.part(part))


# ── components ───────────────────────────────────────────────────────────────
def component_names(x) -> list[str]:
    """The names of a vector's components ([] for a scalar)."""
    if not is_vector(x):
        return []
    if is_field(x):
        names = list(x.meta.get("components") or (("x", "y", "z") if x.mesh.dim == 3 and _values(x).shape[1] == 3
                                                    else ("r", "z", "theta")))
        return names[:_values(x).shape[1]]
    return [str(c) for c in np.asarray(x.coords["component"])]


def components(x) -> list[str]:
    """A vector's component choices: its components, "magnitude", "vector" ([] for a scalar)."""
    names = component_names(x)
    return names + list(VECTOR_CHOICES) if names else []


def component(x, c: str | None, show_: str | None = None, phase: float = 0.0):
    """
    A vector reduced as chosen, then shown: one component (shown as asked), "magnitude" (the length of the shown
    parts: of the moduli for abs / dB / SPL / auto, of the real parts, imaginary parts or instants for those), or
    "vector" / None (all components, each shown). A scalar is only shown. Returns real values.
    """
    if not is_vector(x):
        return show(x, show_, phase)
    names = component_names(x)
    c = c or "vector"
    if c in names:
        part = x.component(c) if is_field(x) else data_component(x, c)
        return show(part, show_, phase)
    if c == "vector":
        if is_field(x):                                              # (a field's vector: drawn as arrows)
            s = resolved(first_component(x), show_)
            return show(x, s, phase) if s in ("real", "imag", "instant") and is_complex(x) else x
        return show(x, show_, phase)
    if c == "magnitude":
        s = resolved(first_component(x), show_)
        if s in ("real", "imag", "instant"):
            parts = show(x, s, phase)
            v = np.linalg.norm(_values(parts), axis=_comp_axis(x))
            q = parts.quantity
        else:
            v = np.linalg.norm(np.abs(_values(x)), axis=_comp_axis(x))
            q = x.quantity.part("abs") if is_complex(x) else x.quantity
        q = dataclasses.replace(q, label=f"{q.label} (magnitude)")
        mag = _with_magnitude(x, v, q)
        if s in ("db", "spl", "phase"):
            if s == "phase":
                raise ValueError("the phase of a vector's magnitude is not defined: choose a component")
            return show(mag, s)
        return mag
    raise ValueError(f"component: one of {components(x)}, got {c!r}")


def _comp_axis(x) -> int:
    return 1 if is_field(x) else list(x.dims).index("component")


def first_component(x):
    """A vector's first component (lp.Data or lp.Field): what decides which shows apply to its parts."""
    return x.component(component_names(x)[0]) if is_field(x) else data_component(x, component_names(x)[0])


def data_component(d, c):
    """One component of vector Data (its "component" dimension removed), named as that component's quantity."""
    from loudpy.results.quantities import quantity as as_quantity
    out = d.sel(component=c) if hasattr(d, "sel") else d
    name = d.quantity.name
    try:
        q = as_quantity(f"{name}_{c}") if len(name) == 1 else out.quantity
    except Exception:                                                # noqa: BLE001  (no such named quantity)
        q = out.quantity
    return out.rename(quantity=q)


def _with_magnitude(x, values, q):
    if is_field(x):
        return x.with_values(np.asarray(values, float), q)
    from loudpy.results.data import Data
    coords = {k: v for k, v in x.coords.items() if k != "component"}
    return Data(np.asarray(values, float), coords, q, x.label, {**x.meta, "component": "magnitude"})


def legacy(style: dict, component: str | None) -> tuple[dict, str | None]:
    """A former spec's show "r" / "z" / "theta" (a component given as a show): (style, component) as now."""
    s = dict(style or {})
    if s.get("show") in _OLD:
        component = component or _OLD[s.pop("show")]
    return s, component


__all__ = ["SHOWS", "LABELS", "shows", "show", "resolved", "needs_phase", "components", "component",
           "component_names", "is_vector", "is_complex", "is_pressure", "is_field", "legacy", "data_component",
           "first_component"]
