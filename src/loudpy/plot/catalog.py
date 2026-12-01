"""
What can be plotted or exported from results: one entry per quantity — its title, when results offer it, the FE
field it reads (which decides the places offered), and how it is evaluated at a place. A quantity is evaluated
whole (every entry, every point of the place, every component of a vector); the component, the part shown, the
transform and the view are chosen afterwards (loudpy.plot.display, loudpy.plot.spec), the same for every quantity.

    QUANTITIES                 name → Quantity
    quantities(res)            the quantities these results offer
    fields(res)                the FE fields quantity "field" offers: the stored ones, v and a of a displacement
                               (jω u, −ω² u harmonic; the time derivative of a transient), a scene's pressure, and
                               "p+u" (the pressure in the air with the structure on top, coloured by |u|; a 3D
                               scene: the pressure with its drivers and elastic walls moving — the scene in layers)
    field_at(res, name, k)     that field at entry k (a mode shape, a frequency, a time step)
    TRANSFORMS                 "" (none), "spectrum" (the FFT of a time signal: over f), "impulse" (the impulse
                               response of a frequency response: over t); transforms(res) those that apply
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from loudpy.errors import ResultsError
from loudpy.plot.where import is_scene

PLACES = ("point", "line", "arc", "plane", "on")
COUPLED = "p+u"                                                       # the pressure and the structure together
TRANSFORMS = {"": "none", "spectrum": "spectrum (FFT of the time signal)",
              "impulse": "impulse response (inverse FFT of the frequency response)"}


@dataclass(frozen=True)
class Quantity:
    """A plottable quantity: title, offered(res) → bool, evaluate(res, selection, spec) → lp.Data | lp.Field,
    the places it takes (() : its own dimensions, e.g. an impedance over f) and the FE field it reads."""
    title: str
    offered: Callable
    evaluate: Callable
    where: tuple = PLACES
    reads: str | None = None


def names(res) -> list:
    """The stored FE fields."""
    return list(getattr(res, "names", ()) or ())


def kind(res) -> str:
    """The kind of results: "modes", "frequency", "time" ("" for others)."""
    return getattr(res, "kind", "")


def _modal_air(res) -> bool:
    """Whether a scene's results hold an air as modes (its cavity, its room)."""
    return is_scene(res) and any(res.attachments.get(k) is not None for k in ("cavity", "room"))


def _pressure(res) -> bool:
    """Whether results give a pressure at a point: a stored p, a scene's modal air (cavity, room) or exterior
    expansion."""
    if "p" in names(res):
        return True
    return _modal_air(res) or (is_scene(res) and bool(res.scene.get("hemisphere")))


def _impedance(res) -> bool:
    if kind(res) != "frequency":
        return False
    if is_scene(res):
        return _coil_current(res)                                    # (a voltage or a circuit drives its coils)
    return "I_coil" in getattr(res.blocks[0], "extra", {})


def _moves(res) -> bool:
    """A displacement field, or a scene whose drivers keep their parts (their displacement read on them)."""
    from loudpy.results.places import driver_parts
    return "u" in names(res) or bool(driver_parts(res))


def _forced(res) -> bool:
    return kind(res) in ("frequency", "time")


def _part(at):
    """The name of the part a quantity is read on (lp.On), None: the only one."""
    return None if at is None else at.name


def _coil_current(res) -> bool:
    if kind(res) != "frequency" or not is_scene(res):
        return False
    att = getattr(res, "attachments", None) or {}
    return "circuit" in att or "U" in (att.get("drive") or {})


def _volume_velocity(res) -> bool:
    from loudpy.plot.where import places
    return kind(res) == "frequency" and bool(places(res, "source"))


def _volume(res, name):
    if name in (None, "drivers"):
        return res.driver_volume_velocity()
    return res.wall_volume_velocity(None if name == "walls" else name.removeprefix("panel "))


QUANTITIES: dict[str, Quantity] = {
    "spl": Quantity("SPL", lambda r: kind(r) == "frequency" and _pressure(r), lambda r, at, s: r.spl(at=at),
                    reads="p"),
    "pressure": Quantity("Pressure", lambda r: _forced(r) and _pressure(r), lambda r, at, s: r.pressure(at=at),
                         reads="p"),
    "displacement": Quantity("Displacement", lambda r: _moves(r),               # modes too: their shapes
                             lambda r, at, s: r.displacement(at=at), reads="u"),
    "velocity": Quantity("Velocity", lambda r: _forced(r) and _moves(r), lambda r, at, s: r.velocity(at=at),
                         reads="u"),
    "acceleration": Quantity("Acceleration", lambda r: _forced(r) and _moves(r),
                             lambda r, at, s: r.acceleration(at=at), reads="u"),
    "impedance": Quantity("Electrical impedance", _impedance,
                          lambda r, at, s: r.impedance(_part(at)) if is_scene(r) else r.impedance(), where=("on",),
                          reads="driver"),
    "coil current": Quantity("Coil current", _coil_current, lambda r, at, s: r.coil_current(_part(at)),
                             where=("on",), reads="driver"),
    "coil excursion": Quantity("Coil excursion", lambda r: kind(r) == "frequency" and is_scene(r),
                               lambda r, at, s: r.driver(_part(at) or r.drivers[0]).coil_excursion(), where=("on",),
                               reads="driver"),
    "volume velocity": Quantity("Volume velocity", _volume_velocity, lambda r, at, s: _volume(r, _part(at)),
                                where=("on",), reads="source"),
    "wall displacement": Quantity("Wall displacement (RMS)",
                                  lambda r: kind(r) == "frequency" and is_scene(r) and "walls" in (r.attachments or {}),
                                  lambda r, at, s: r.wall_displacement(
                                      None if _part(at) in (None, "walls") else _part(at).removeprefix("panel ")),
                                  where=("on",), reads="panel"),
    "field": Quantity("A field at one entry", lambda r: bool(fields(r)), lambda r, at, s: None, where=()),
}


def quantities(res) -> list[str]:
    """The quantities these results offer (one run of a sweep)."""
    out = []
    for name, q in QUANTITIES.items():
        try:
            if q.offered(res):
                out.append(name)
        except Exception:                                            # noqa: BLE001  (results without that part)
            continue
    return out


def fields(res) -> list[str]:
    """The FE fields quantity "field" offers (module docstring)."""
    out = names(res)
    if "u" in out and _forced(res) and not (kind(res) == "frequency" and getattr(res, "real", False)):
        out += [n for n in ("v", "a") if n not in out]
    if "p" not in out and (_modal_air(res) or getattr(res, "cavity_modal", False)):
        out.append("p")                                              # (a modal air; a scene's coupled modes: P ψ)
    if "p" in out and "u" in out and not is_scene(res):
        out.append(COUPLED)
    elif is_scene(res) and "p" in out and kind(res) == "frequency":
        out.append(COUPLED)                                          # (the drivers and walls move as their modes say)
    return out


def field_at(res, name: str, k: int):
    """The field `name` at entry k: a mode shape, a frequency (stored, or v / a from u; a scene's room or cavity
    pressure) or a time step (v, a: the time derivative of u)."""
    if name not in fields(res):
        raise ResultsError(f"no field {name!r} in these results (fields: {fields(res)})")
    if name == COUPLED:                                               # the pressure (the structure: Resolved.structure)
        name = "p"
    if kind(res) == "modes":
        return res.mode(k, name)
    if is_scene(res) and name == "p" and "p" not in names(res):          # from the modes: the room's, the cavity's
        f = float(res.values[k])
        return res.room_field(f) if res.attachments.get("room") is not None else res.cavity_field(f)
    return res.field(name, index=k)


def transforms(res) -> list[str]:
    """The transforms that apply to quantities of these results: a time signal's spectrum, a frequency response's
    impulse response."""
    return ["", "spectrum"] if kind(res) == "time" else ["", "impulse"] if kind(res) == "frequency" else [""]


def transform(d, name: str):
    """Data over the solved axis transformed (TRANSFORMS): spectrum (t → f), impulse response (f → t)."""
    if not name:
        return d
    if name == "spectrum":
        if "t" not in d.dims:
            raise ResultsError("spectrum: the FFT of a time signal (a time dimension 't')")
        return d.spectrum()
    if name == "impulse":
        if "f" not in d.dims:
            raise ResultsError("impulse response: the inverse FFT of a frequency response (a frequency dimension 'f')")
        return d.impulse_response()
    raise ResultsError(f"transform: one of {list(TRANSFORMS)}, got {name!r}")


__all__ = ["COUPLED", "QUANTITIES", "Quantity", "TRANSFORMS", "quantities", "fields", "field_at", "transforms", "transform"]
