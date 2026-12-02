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

from collections.abc import Callable
from dataclasses import dataclass

from loudpy.errors import ResultsError
from loudpy.plot.where import is_scene

PLACES = ("point", "line", "arc", "plane", "on")
STRICT = [False]                                       # strict(): errors raised where a choice is otherwise left out


class strict:
    """with strict(): an error while offering or evaluating a choice is raised instead of leaving the choice out (the
    plot contract's tests: a broken quantity no longer hides as "not offered")."""

    def __enter__(self):
        self._was = STRICT[0]
        STRICT[0] = True
        return self

    def __exit__(self, *exc):
        STRICT[0] = self._was
        return False
class ResultCache:
    """What was computed from results, kept while they live — a weak reference: the cache never keeps a result in
    memory (a 3D result is gigabytes) — the last `size` entries, by result and key. get() → MISSING when absent."""

    def __init__(self, size: int):
        import collections
        self.size = size
        self._entries: collections.OrderedDict = collections.OrderedDict()

    def get(self, res, key=()):
        """What was kept for these results and key, MISSING when nothing (or a dead result's id reused)."""
        hit = self._entries.get((id(res), key))
        if hit is None or hit[0]() is not res:                         # (none, or a dead result's id reused)
            return MISSING
        self._entries.move_to_end((id(res), key))
        return hit[1]

    def put(self, res, value, key=()):
        """Keep `value` for these results and key (the oldest entry dropped past `size`); returns value."""
        import weakref
        try:
            ref = weakref.ref(res)
        except TypeError:                                             # (no weak reference: kept while cached)
            ref = (lambda r: (lambda: r))(res)
        self._entries[(id(res), key)] = (ref, value)
        self._entries.move_to_end((id(res), key))
        while len(self._entries) > self.size:
            self._entries.popitem(last=False)
        return value

    def __len__(self):
        return len(self._entries)


MISSING = object()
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
    view: str = ""                                     # its view when none is asked ("table": a table of numbers)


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


def _circuit(res) -> bool:
    """A frequency response driven by a circuit (lp.Circuit)."""
    from loudpy.plot.where import circuit_of
    return circuit_of(res) is not None


def _loads(res) -> bool:
    """A circuit whose amplifier drives a load (not only an ideal filter block's input: no current drawn)."""
    from loudpy.plot.where import circuit_of
    c = circuit_of(res)
    return c is not None and bool(c.loads())


def over_names(each: list, names: list, dim: str):
    """The same quantity read several times (on several parts, at each node of a circuit …) as one lp.Data over a
    last dimension `dim` named by `names`."""
    import numpy as np

    from loudpy.results.data import Data
    first = each[0]
    for d, n in zip(each, names):
        if d.dims != first.dims or any(not np.array_equal(d.coords[k], first.coords[k]) for k in first.dims):
            raise ResultsError(f"{dim} {n!r}: not over the same {list(first.dims)} as {names[0]!r}")
    return Data(np.stack([np.asarray(d.values) for d in each], axis=-1), {**first.coords, dim: np.array(names)},
                first.quantity, label=first.label, meta=dict(first.meta, at=", ".join(map(str, names))))


def _nodes(res) -> list[str]:
    from loudpy.plot.where import circuit_of
    return [n for n in circuit_of(res).nodes if n != "0"]


def _circuit_parts(res) -> list[str]:
    """The parts of the circuit, its coils first."""
    from loudpy.plot.where import circuit_of
    c = circuit_of(res)
    coils = [x.name for x in c.coils]
    return coils + [x.name for x in c.parts if x.name not in coils]


def _input_impedance(res):
    import numpy as np
    with np.errstate(divide="ignore", invalid="ignore"):
        z = res.input_impedance()
    if not np.isfinite(np.asarray(z.values)).all():
        raise ResultsError("the amplifier drives an ideal filter block (it draws no current): its load is the "
                           "coil's impedance (quantity impedance), or a part's current (part current)")
    return z


TS_UNITS = dict(Re="Ω", Le="H·s^(1−n)", n="", Bl="T·m", fs="Hz", Mms="kg", Cms="m/N", Rms="kg/s", Qms="", Qes="",
                Qts="", Sd="m²", Vas="m³")


def _mode_table(res):
    """Each mode's frequency, damping ratio, Q and azimuthal order: lp.Data over (mode, column)."""
    import numpy as np

    from loudpy.results.data import Data
    from loudpy.results.table import entries_of
    e = entries_of(res)
    cols = [k for k in ("f [Hz]", "zeta", "Q", "m") if k in e.keys]
    v = np.column_stack([np.asarray(e.keys[k], float) for k in cols])
    return Data(v, {"mode": np.arange(len(v)), "column": np.array(cols)}, "mode table", label="Mode table")


_TS = ResultCache(16)                                                 # whether a result's fit can be made


def _voltage_driven(res) -> bool:
    """A frequency response driven by a voltage, not a scene's, whose Thiele–Small fit can be made (enough
    frequencies around the resonance): computed once per result."""
    drive = ((getattr(res, "study", None) or {}).get("drive") or {})
    if kind(res) != "frequency" or is_scene(res) or drive.get("type") != "Voltage":
        return False
    ok = _TS.get(res)
    if ok is MISSING:
        try:
            res.thiele_small()
            ok = True
        except ResultsError:                                          # (too few frequencies, no motor recorded)
            ok = False
        _TS.put(res, ok)
    return bool(ok)


def _thiele_small(res):
    """The Thiele–Small parameters (Results.thiele_small): lp.Data over "parameter" (each with its unit)."""
    import numpy as np

    from loudpy.results.data import Data
    ts = res.thiele_small()
    names = [f"{k} [{TS_UNITS[k]}]" if TS_UNITS.get(k) else k for k in ts]
    return Data(np.array([float(np.real(v)) for v in ts.values()]), {"parameter": np.array(names)}, "thiele-small",
                label="Thiele–Small parameters")


def _probed(res) -> bool:
    from loudpy.results.output import probe_names
    return kind(res) in ("time", "frequency") and bool(probe_names(res))


def _probe_signals(res):
    """Every probe's recorded displacement (or the first field they all recorded), full rate: lp.Data over (t | f,
    probe[, component])."""
    import numpy as np

    from loudpy.results.data import Data
    from loudpy.results.output import PROBES, probe_names
    probes = probe_names(res)
    att = res.attachments.get(PROBES) or {}
    recorded = [{k.split(":", 1)[1] for k in att if k.startswith(f"{p}:")} for p in probes]
    common = set.intersection(*recorded) if recorded else set()
    field = "u" if "u" in common else (sorted(common) or ["u"])[0]
    datas = [res.probe_signal(p, field) for p in probes]
    first = list(datas[0].coords)[0]
    v = np.stack([np.asarray(d.values) for d in datas], axis=1)
    coords = {first: np.asarray(datas[0].coords[first]), "probe": np.array(probes)}
    if v.ndim == 3:
        coords["component"] = np.asarray(datas[0].coords["component"])
    return Data(v, coords, datas[0].quantity, label=f"{field} at the probes")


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
    "input impedance": Quantity("Input impedance (the amplifier's load)", _loads,
                                lambda r, at, s: _input_impedance(r), where=()),
    "node voltage": Quantity("Node voltage", _circuit, lambda r, at, s: over_names(
                             [r.voltage(n) for n in _nodes(r)], _nodes(r), "circuit node"), where=()),
    "part current": Quantity("Part current", _circuit, lambda r, at, s: over_names(
                             [r.current(n) for n in _circuit_parts(r)], _circuit_parts(r), "circuit part"), where=()),
    "transfer": Quantity("Transfer (a node's voltage over the source's)", _circuit, lambda r, at, s: over_names(
                         [r.transfer(n) for n in _nodes(r)], _nodes(r), "circuit node"), where=()),
    "mode table": Quantity("Mode table", lambda r: kind(r) == "modes", lambda r, at, s: _mode_table(r), where=(),
                           view="table"),
    "thiele-small": Quantity("Thiele–Small parameters", _voltage_driven, lambda r, at, s: _thiele_small(r), where=(),
                             view="table"),
    "probe signal": Quantity("Signals at the probes", _probed, lambda r, at, s: _probe_signals(r), where=()),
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
            if STRICT[0]:
                raise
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


__all__ = ["ResultCache", "MISSING", "over_names", "COUPLED", "QUANTITIES", "Quantity", "TRANSFORMS", "quantities", "fields", "field_at", "transforms", "transform"]
