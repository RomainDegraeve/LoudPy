"""
A plot described as plain data (JSON), resolved on results by one pipeline — the same for every kind of result
(modes, frequency responses, transients, sweeps, 2D and 3D scenes), every quantity, every view and every export:

    1. what   the quantity (loudpy.plot.catalog), evaluated whole at a place (loudpy.plot.where: a point, a line,
              an arc, a plane, a named boundary or region) — or an FE field at one entry
    2. transform   optionally: the spectrum of a time signal, the impulse response of a frequency response
    3. component   of a vector: one of them, its magnitude, or all of them (a curve each, arrows on a field)
    4. show   the part shown (loudpy.plot.display): modulus, real, imaginary, phase, dB, SPL, instant (a phase
              control: the rolling phase)
    5. view   chosen among those the data's dimensions allow; every other dimension is a control (a slider over
              frequencies, times, modes, sweep runs, distances … or the phase), so a program builds its widgets,
              steps through them or plays them as an animation

options(res, spec) gives, for every setting, the choices that work with the others (read from the data, never a fixed
list), and every_spec(res) every combination these results offer — what a program offers, and what the tests run, so
an offered choice always resolves and draws.

    spec = lp.plot.PlotSpec(quantity="spl", where={"kind": "arc", "radius": 0.5, "to": 180}, axes=["angle"],
                            view="polar", at={"f": 1000.0})
    out = spec.resolve(res)          Resolved: out.data, out.view "polar", out.controls [Control f …]
    out.shown()                      the values as shown (lp.Data, or lp.Field on its mesh)
    out.plot()                       the same in matplotlib (loudpy's style)
    spec.to_dict() / PlotSpec.from_dict(…)        plain data, saved with a simulation

    PlotSpec(quantity="field", field="p", view="field", style={"show": "instant"})    the pressure at one phase of
                                     the period: controls f and phase (0…359°: play it to animate)
    PlotSpec(quantity="pressure", where={"kind": "plane", …}, view="map")              a pressure map on a plane
    PlotSpec(quantity="displacement", where={"kind": "point", …}, transform="spectrum")    the spectrum of a transient
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from loudpy.errors import ResultsError
from loudpy.plot import display
from loudpy.plot.catalog import (
    COUPLED,
    MISSING,
    QUANTITIES,
    STRICT,
    TRANSFORMS,
    Quantity,
    ResultCache,
    field_at,
    fields,
    over_names,
    quantities,
    transform,
    transforms,
)
from loudpy.plot.frames import Frames, instant_amplitudes, instant_range, padded
from loudpy.plot.where import PARTS, dim_of, is_scene, kinds, places, where  # re-exported
from loudpy.plot.where import default as default_where
from loudpy.results.quantities import pretty

if TYPE_CHECKING:
    from pathlib import Path

    from loudpy.results.data import Data, PathLike
    from loudpy.results.results import Results
    from loudpy.results.sweep import SweepResults

_CACHE = ResultCache(24)                                         # the last evaluations (weak: results not kept)
VIEWS = ("curve", "map", "polar", "table", "field", "view3d", "bode", "nyquist", "balloon")
PHASES = tuple(float(x) for x in range(360))                      # the phase control's values [°]: 1° steps
PHASE_MOVIE = 15                                                      # a movie of the phase: a frame every 15°
PLACE_DIMS = ("s", "angle", "node", "point", "r", "z", "x", "y", "u", "v")
LABELS = {"f": "frequency", "t": "time", "mode": "mode", "s": "distance", "angle": "angle", "node": "node",
          "run": "run", "phase": "phase", "point": "point", "part": "part", "circuit node": "node",
          "circuit part": "part"}
UNITS = {"f": "Hz", "t": "s", "s": "m", "angle": "°", "r": "m", "z": "m", "x": "m", "y": "m", "u": "m", "v": "m",
         "phase": "°"}


def _dim(res) -> int:
    """The coordinate dimension of results (2: r, z; 3: x, y, z)."""
    return dim_of(res)


def _axis(res) -> tuple[str, str, np.ndarray]:
    """(dimension, unit, values) of the results' solved axis: f [Hz] (frequencies, modes), t [s]."""
    k = getattr(res, "kind", "")
    return ("mode" if k == "modes" else "t" if k == "time" else "f",
            "s" if k == "time" else "Hz", np.asarray(res.values, float))


def mode_orders(res) -> list:
    """The azimuthal order m of each mode of modes results (loudpy.results.table.mode_orders)."""
    from loudpy.results.table import mode_orders as orders
    return orders(res)


def orders_of(res) -> list[int]:
    """The azimuthal orders modes results hold (sorted; [] when none is known)."""
    return sorted({m for m in mode_orders(res) if m is not None})


def of_order(res, order):
    """The modes of one azimuthal order (style "order"), refused with the orders there are."""
    have = orders_of(res)
    if not have:
        raise ResultsError("order: the modes of one azimuthal order — these results hold no modes of azimuthal orders "
                           "(lp.Modes(model).solve(…, orders=[0, 1, 2]))")
    m = int(round(float(order)))
    if m not in have:
        raise ResultsError(f"order {m}: these modes are of orders {have}")
    return res.order(m)


def _index(values, at) -> int:
    """The position of `at` among values: {"index": k}, a value (the nearest), None (the first)."""
    if at is None or len(values) == 0:
        return 0
    if isinstance(at, dict):
        return int(np.clip(int(at.get("index", 0)), 0, len(values) - 1))
    vals = np.asarray(values)
    if vals.dtype.kind in "fiu":
        return int(np.argmin(np.abs(vals.astype(float) - float(at))))
    hit = np.flatnonzero(vals == at)
    return int(hit[0]) if len(hit) else 0


@dataclass
class Control:
    """A dimension not plotted: its name, label, unit, values (numbers or names) and the index shown; numeric
    controls are sliders (step, play), named ones choices."""
    dim: str
    label: str
    values: list
    index: int = 0
    unit: str = ""
    names: list = dataclasses.field(default_factory=list)    # how each value is said (modes: "170.9 Hz, m = 1")
    every: int = 1                                           # an animation plays one value in `every` (the phase)

    @property
    def numeric(self) -> bool:
        """Whether its values are numbers (a slider)."""
        return all(isinstance(v, (int, float, np.integer, np.floating)) for v in self.values)

    @property
    def value(self):
        """The value shown."""
        return self.values[self.index] if self.values else None

    def text(self, i: int | None = None) -> str:
        """A value as shown: "1000 Hz", "run 2", "cone", a mode "170.9 Hz, m = 1"."""
        k = self.index if i is None else i
        if self.names:
            return str(self.names[k])
        v = self.values[k]
        return (pretty(v, self.unit) if isinstance(v, (float, np.floating)) else
                f"{v} {self.unit}".strip())

    def to_dict(self) -> dict:
        """As plain data (the interface's widget)."""
        return {"dim": self.dim, "label": self.label, "unit": self.unit, "index": int(self.index),
                "values": [float(v) if isinstance(v, (float, np.floating)) else
                           int(v) if isinstance(v, (int, np.integer)) else str(v) for v in self.values],
                "texts": [self.text(i) for i in range(len(self.values))], "numeric": self.numeric,
                "every": int(self.every)}


def _control(dim, values, index) -> Control:
    return Control(dim, LABELS.get(dim, dim), list(values), int(index), UNITS.get(dim, ""))


def _modes_named(control: Control, res: Any, numbered: bool) -> Control:
    """A mode control with each mode said by its frequency and, where known, its azimuthal order ("684.2 Hz, m = 1"):
    its values the modes' frequencies (a field), or their numbers (data at places: numbered)."""
    if control.dim != "mode" or _axis(res)[0] != "mode":
        return control
    freqs, orders = np.asarray(res.values, float), mode_orders(res)
    rows = [int(v) for v in control.values] if numbered else list(range(len(control.values)))
    control.names = [pretty(float(freqs[i]), "Hz") + (f", m = {orders[i]}" if i < len(orders) and orders[i] is not None
                                                      else "") for i in rows]
    return control


def _layered(res, name) -> bool:
    """Whether a field can be drawn as a scene in layers (view "view3d"): a scene's response with an air to draw —
    its FE air kept, or a room's or a cavity's modes."""
    att = getattr(res, "attachments", None) or {}
    air = "p" in (res.names or []) or att.get("room") is not None or att.get("cavity") is not None
    return is_scene(res) and name in ("p", COUPLED) and getattr(res, "kind", "") == "frequency" and air


PROJECTIONS = {"polar": "polar", "balloon": "3d"}                  # (the views not drawn on flat axes)


@dataclass
class Resolved:
    """A spec resolved on results: the data as evaluated (lp.Data, or an lp.Field: complex amplitudes and vectors
    kept), the view, the controls of the dimensions not plotted, a title, the style, and how it is shown: the
    component, the phase [°] of an instant, the displacement that deforms a field (deform), the structure drawn on
    top of a pressure field (field "p+u": its displacement field), the plane cutting a 3D field (cut: normal,
    origin)."""
    data: Any
    view: str
    controls: list
    title: str = ""
    style: dict = dataclasses.field(default_factory=dict)
    component: str | None = None
    phase: float = 0.0
    deform: Any = None
    structure: Any = None
    cut: Any = None
    source: Any = None                    # (view "view3d": the scene results drawn around the field)

    def control(self, dim: str) -> Control | None:
        """The control of a dimension (None: it has none)."""
        return next((c for c in self.controls if c.dim == dim), None)

    @property
    def projection(self) -> str | None:
        """The matplotlib axes it is drawn on: "polar" (a polar), "3d" (a balloon), None (flat axes)."""
        return PROJECTIONS.get(self.view)

    def heading(self) -> str:
        """The title with where its controls stand — "Displacement at wet · mode: 684.2 Hz, m = 1" (a mode's frequency
        and azimuthal order), a frequency, a run …; not the phase of an instant (it plays), nor where the title says
        already (a field's: "Displacement, mode 0 (93.2 Hz, m = 0)"): what one drawing of it shows."""
        shown = [f"{c.label}: {c.text()}" for c in self.controls
                 if c.dim != "phase" and c.values and c.text() not in self.title]
        return " · ".join([self.title, *shown])

    def shown(self):
        """The values as shown (real numbers): component, show, then for Data mirror and normalize
        (loudpy.plot.draw.prepare); a field's "vector" component: the field itself (drawn as arrows)."""
        from loudpy.plot.draw import prepare
        if display.is_field(self.data):
            return display.component(self.data, self.component, self.style.get("show"), self.phase)
        return prepare(self.data, self.style, self.component, self.phase)

    def plot(self, ax=None, **kwargs):
        """The same plot in matplotlib, loudpy's style, with the spec's style options (loudpy.plot.draw); returns
        the axes (bode: the two axes)."""
        from loudpy.plot.draw import draw
        return draw(self, ax=ax, style=self.style, **kwargs)

    def table(self) -> tuple[list, list]:
        """(header, rows) of the data as shown, as text (the table view)."""
        from loudpy.plot.draw import table_rows
        from loudpy.plot.options import get
        return table_rows(self.shown(), int(get(self.style, "digits")))

    @property
    def instant(self) -> bool:
        """Whether it is drawn at one instant of the period (show "instant", or the structure's of a p+u): the
        phase control moves the shape and the values."""
        return self.style.get("show") == "instant" or \
            (self.structure is not None and self.style.get("structure_show") == "instant")

    def deformation(self, points: np.ndarray | None = None, fraction: float | None = None) -> np.ndarray | None:
        """The displacement drawn, as complex offsets (n, d) of the points: the points at an instant φ are
        points + Re(D e^{iφ}) (drawn at one instant: D the displacement itself; else turned to the phase of its
        largest value, drawn at φ = 0); the largest displacement over the period is `fraction` of the drawing's size
        (style deform_scale, default 0.05), the same scale at every phase. None: nothing deforms it."""
        u = self.deform
        if u is None or np.ndim(u.values) == 1:
            return None
        pts = np.asarray(points if points is not None else u.mesh.coords, float)
        U = np.asarray(u.values).astype(complex)
        if not self.instant:
            j = np.unravel_index(np.argmax(np.abs(U)), U.shape)
            U = U * np.exp(-1j * np.angle(U[j]))
        peak = float(np.abs(U).max()) or 1.0
        frac = float(fraction if fraction is not None else (self.style.get("deform_scale") or 0.05))
        d = min(pts.shape[1], U.shape[1], u.mesh.dim)
        size = float(max(np.ptp(pts[:, k]) for k in range(d))) or 1.0
        out = np.zeros(pts.shape, complex)
        out[:, :d] = (frac * size / peak) * U[:, :d]
        return out

    def deformed_points(self, points: np.ndarray | None = None, fraction: float | None = None) -> np.ndarray:
        """The mesh points moved by the displacement (deform): the instant at the shown phase (drawn at one
        instant), else the real part at the phase of the largest displacement (deformation: the same scale at every
        phase)."""
        u = self.deform
        pts = np.array(points if points is not None else (u.mesh.coords if u is not None else self.data.mesh.coords),
                       float)
        offsets = self.deformation(pts, fraction)
        if offsets is None:
            return pts
        return pts + np.real(offsets * np.exp(1j * np.deg2rad(self.phase if self.instant else 0.0)))

    def frames(self, points: np.ndarray | None = None) -> Frames | None:
        """The field's drawing at every phase without resolving again (loudpy.plot.frames): its points at rest
        (the mesh's, or `points`) moved by its own deformation (a p+u's pressure stays: the structure moves,
        structure_frames), its values the instant of the component shown, the colour range kept over the period —
        None when not drawn at one instant (show "instant" of a complex field)."""
        if self.style.get("show") != "instant" or not display.is_complex(self.data):
            return None
        amp, norm = instant_amplitudes(self.data, "magnitude" if self.component == "vector" else self.component)
        base = padded(np.asarray(points if points is not None else self.data.mesh.coords, float))
        offsets = self.deformation(base) if self.structure is None else None
        return Frames(base, offsets, amp, norm, instant_range(amp, norm))

    def structure_shown(self) -> tuple[np.ndarray, Any, str, bool]:
        """(values, quantity, colormap, symmetric) of the structure drawn on a pressure (field "p+u"), as its own
        style says: structure_component (default the magnitude) and structure_show (default the modulus; "instant"
        at the phase shown)."""
        from loudpy.plot.fields import scalar_values
        if self.structure is None:
            raise ResultsError("the structure's colours: a pressure with its structure on top (field \"p+u\")")
        show_ = self.style.get("structure_show") or "abs"
        return scalar_values(self.structure, show_, self.style.get("structure_component") or "magnitude",
                             self.phase if show_ == "instant" else None)

    def structure_frames(self, points: np.ndarray | None = None) -> Frames | None:
        """The structure of a p+u at every phase (frames): None when it is not drawn at one instant."""
        if self.structure is None or not self.instant:
            return None
        base = padded(np.asarray(points if points is not None else self.structure.mesh.coords, float))
        moves = self.deformation(base)
        if self.style.get("structure_show") != "instant" or not display.is_complex(self.structure):
            return Frames(base, moves)                               # (it moves, its colours stay)
        amp, norm = instant_amplitudes(self.structure, self.style.get("structure_component") or "magnitude")
        return Frames(base, moves, amp, norm, instant_range(amp, norm))


@dataclass
class PlotSpec:
    """
    What to plot, as plain data (module docstring): quantity (QUANTITIES), where (a place: loudpy.plot.where),
    field (the FE field of quantity "field"), transform ("", "spectrum", "impulse"), component (of a vector: "r",
    "z", "theta" / "x", "y", "z", "magnitude", "vector"), axes (the dimensions plotted; default: the view's), at
    ({dimension: a value, or {"index": k}} for the others; "run" for a sweep, "phase" [°]), view (VIEWS), style
    (loudpy.plot.options: show, scales, colours, deform …), preset and params (a plot made by a program's own
    recipe: kept here, not resolved here), name.
    """
    quantity: str = "spl"
    where: dict = dataclasses.field(default_factory=dict)
    component: str = ""
    field: str = ""
    axes: list = dataclasses.field(default_factory=list)
    at: dict = dataclasses.field(default_factory=dict)
    view: str = ""
    style: dict = dataclasses.field(default_factory=dict)
    preset: str = ""
    params: dict = dataclasses.field(default_factory=dict)
    name: str = ""
    transform: str = ""

    def to_dict(self) -> dict:
        """As plain data (JSON): only what differs from an empty spec, and the quantity."""
        out: dict = {"quantity": self.quantity}
        for k in ("where", "component", "field", "transform", "axes", "at", "view", "style", "preset", "params",
                  "name"):
            v = getattr(self, k)
            if v not in ("", [], {}, None):
                out[k] = copy.deepcopy(v)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> PlotSpec:
        """A spec from plain data (unknown keys refused)."""
        known = set(cls.__dataclass_fields__)
        bad = set(d) - known
        if bad:
            raise ResultsError(f"PlotSpec: unknown keys {sorted(bad)} (keys: {sorted(known)})")
        return cls(**copy.deepcopy(d))

    # ── resolving: the pipeline ─────────────────────────────────────────────
    def resolve(self, res: Results | SweepResults) -> Resolved:
        """The data this spec shows on `res` (a sweep: the run at["run"]) and the controls of every dimension not
        plotted (module docstring); a choice that does not apply is refused with the ones that do."""
        from loudpy.plot.options import check
        style, comp = display.legacy(self.style, self.component or None)
        try:
            style = check(style, self.view)
        except ValueError as e:
            raise ResultsError(str(e)) from None
        controls: list = []
        res = self._run(res, controls)
        q = self._quantity(res)
        if self.quantity == "field":
            return self._field(res, controls, style, comp)
        d = self.evaluate(res)
        comp = self._component(d, comp)
        if comp in display.component_names(d):                       # one component: a selection of the data
            d = display.data_component(d, comp)
        cplx = display.is_complex(d)
        show_ = style.get("show")
        self._check_show(d, comp, show_)
        dims = [n for n in d.dims if n != "component" or comp == "vector"]
        offered = _views(q, d, dims, cplx, comp, _dim(res))
        view = self.view or q.view or _default_view(dims, self.where)
        if not self.view and view not in offered:                     # (a plane's vector: no map, its curves)
            view = offered[0]
        if view not in offered:
            raise ResultsError(f"view {view!r} does not apply to {q.title.lower()} here (dimensions {dims}): "
                               f"views {offered}")
        axes = list(self.axes) or ([d for d in dims if d != "component"] if q.view == "table" else   # (a table
                                   _default_axes(dims, view, getattr(res, "kind", "")))        #  of numbers: whole)
        bad = [a for a in axes if a not in dims]
        if bad:
            raise ResultsError(f"axes {bad} are not dimensions of {self.quantity} here ({dims})")
        need = {"map": 2, "polar": 1, "balloon": 1, "bode": 1, "nyquist": 1, "curve": 1}.get(view)
        if need == 2 and len(axes) < 2:
            raise ResultsError(f"a map takes two axes (dimensions {dims})")
        for name in [n for n in dims if n not in axes and n != "component"]:
            values = np.asarray(d.coords[name]).tolist()
            k = _index(values, self.at.get(name))
            controls.append(_modes_named(_control(name, values, k), res, numbered=True))
            d = d.isel(**{name: k})
        phase = self._phase(d, show_, controls)
        sel = where(self.where, _dim(res)) if q.where else None
        title = f"{TRANSFORMS[self.transform].split(' (')[0].capitalize()} of {q.title.lower()}" if self.transform \
            else q.title
        title += f" at {sel.describe()}" if sel is not None else ""
        return Resolved(d, view, controls, title, style, comp, phase)

    def evaluate(self, res: Results | SweepResults) -> Data:
        """Step 1 and 2 of the pipeline: the quantity at its place, every entry and point and component, transformed
        (lp.Data; for quantity "field" use resolve). The last few evaluations are kept (a slider, a show, a view
        changed: nothing evaluated again)."""
        import json
        key = json.dumps([self.quantity, self.where, self.transform], sort_keys=True, default=str)
        hit = _CACHE.get(res, key)
        if hit is not MISSING:
            return hit
        return _CACHE.put(res, self._evaluate(res), key)

    def _evaluate(self, res):
        q = self._quantity(res)
        sel = where(self.where, _dim(res)) if q.where else None
        if q.where and sel is None and q.reads in PARTS:              # a part: the first one (or the only one)
            parts = places(res, q.reads)
            sel = where({"kind": "on", "name": parts[0]}, _dim(res)) if parts else None
            return self._finish(res, q.evaluate(res, sel, self))
        if q.where and sel is None:
            raise ResultsError(f"{self.quantity}: where is it evaluated? (places: {kinds(res, q.reads)})")
        if sel is not None and self.where.get("kind") not in kinds(res, q.reads):
            raise ResultsError(f"{self.quantity}: no place of kind {self.where.get('kind')!r} here "
                               f"(places: {kinds(res, q.reads)})")
        own = {*(self.where.get("curves") or {}), *(self.where.get("groups") or {})}    # (clicked, selected since)
        names = self.where.get("name")
        names = list(names) if isinstance(names, (list, tuple)) else [names]
        if self.where.get("kind") == "on" and any(n not in own and n not in places(res, q.reads) for n in names):
            raise ResultsError(f"{self.quantity}: {self.where.get('name')!r} is not a named part of the "
                               f"{q.reads or ''} mesh (parts: {places(res, q.reads)})")
        if q.reads in PARTS and isinstance(self.where.get("name"), (list, tuple)):   # several parts: a curve each
            each = [q.evaluate(res, where({**self.where, "name": n}, _dim(res)), self) for n in names]
            return self._finish(res, over_names(each, names, "part"))
        return self._finish(res, q.evaluate(res, sel, self))

    def _finish(self, res, d):
        """The evaluated quantity, transformed."""
        if self.transform:
            if self.transform not in transforms(res):
                raise ResultsError(f"transform {self.transform!r} does not apply to {getattr(res, 'kind', '')} "
                                   f"results (transforms: {transforms(res)[1:]})")
            d = transform(d, self.transform)
        return d

    def _run(self, res, controls):
        if getattr(res, "is_sweep", False):
            runs = [", ".join(f"{k} = {v:g}" for k, v in r.items()) for r in res.runs]
            if not len(res):
                raise ResultsError("the sweep has no run")
            k = _index(list(range(len(runs))), self.at.get("run", {"index": 0}))
            controls.append(Control("run", "run", list(range(len(runs))), k))
            return res.results[k]
        return res

    def _quantity(self, res) -> Quantity:
        if self.quantity not in QUANTITIES:
            raise ResultsError(f"no quantity {self.quantity!r}; quantities: {list(QUANTITIES)}")
        if self.quantity not in quantities(res):
            raise ResultsError(f"these {getattr(res, 'kind', '')} results do not offer {self.quantity!r} "
                               f"(they offer {quantities(res)})")
        return QUANTITIES[self.quantity]

    @staticmethod
    def _component(x, comp):
        """The component used: as given (checked), else z for a vector at points, the magnitude on a field."""
        choices = display.components(x)
        if not choices:
            if comp not in (None, "", "magnitude"):
                raise ResultsError(f"component {comp!r}: {x.quantity.label.lower()} is not a vector")
            return None
        if comp in (None, ""):
            if display.is_field(x):
                return "magnitude"
            return "z" if "z" in choices else choices[0]
        if comp not in choices:
            raise ResultsError(f"component {comp!r}: the choices are {choices}")
        return comp

    @staticmethod
    def _check_show(x, comp, show_) -> None:
        ok = shows_for(x, comp)
        if (show_ or "auto") not in ok:
            raise ResultsError(f"show {show_!r} does not apply here: shows {ok}")

    def _phase(self, x, show_, controls) -> float:
        if display.needs_phase(x, show_ or "auto"):
            j = _index(list(PHASES), self.at.get("phase", 0.0))
            controls.append(dataclasses.replace(_control("phase", PHASES, j), every=PHASE_MOVIE))
            return PHASES[j]
        return 0.0

    def _field(self, res, controls, style, comp) -> Resolved:
        if style.get("order") is not None:
            res = of_order(res, style["order"])
        dim, unit, values = _axis(res)
        k = _index(list(values), self.at.get(dim))
        control = _modes_named(_control(dim, values, k), res, numbered=False)
        controls.append(control)
        offered = fields(res)
        name = self.field or ("p" if "p" in offered and getattr(res, "kind", "") != "modes" else offered[0])
        f = field_at(res, name, k)
        comp = self._component(f, comp)
        self._check_show(f, comp, style.get("show"))
        u = f
        if comp in display.component_names(f):
            f = f.component(comp)
        if self.view and self.view not in ("field", "view3d"):
            raise ResultsError(f"a field is drawn on its mesh: view 'field', or a scene's 'view3d' (got {self.view!r})")
        layers = self.view == "view3d" or (is_scene(res) and name == COUPLED)     # a scene's p+u: in layers
        if layers and not _layered(res, name):
            raise ResultsError("view 'view3d': a scene's response with its air's pressure kept (solve(…, store=)), "
                               "drawn in layers (a cut, the air's surfaces, the drivers and the walls deformed)")
        structure_show = style.get("structure_show") if name == COUPLED else None
        phase = self._phase(f, "instant" if structure_show == "instant" else style.get("show"), controls)
        if layers:                                                    # (the drivers' and walls' motion: modal)
            what = f"{f.quantity.label} at {pretty(values[k], unit)}"
            return Resolved(f, "view3d", controls, f"{what}: a cut, the surfaces, the drivers and walls", style,
                            comp, phase, None, None, None, res)
        structure = field_at(res, "u", k) if name == COUPLED else None
        if structure is not None:
            _check_structure(structure, style)
        deform = None
        if style.get("deform"):
            if name not in ("u", "v", "a", COUPLED):
                raise ResultsError(f"deform: a field of the structure (u, v, a, or the structure of p+u) moves with "
                                   f"the displacement; {name!r} does not")
            deform = u if name == "u" else structure if structure is not None else field_at(res, "u", k)
        if style.get("revolve") is not None:                          # a 2D displacement seen revolved in 3D
            if u.mesh.dim != 2 or name not in ("u", "v", "a"):
                raise ResultsError(f"revolve: a 2D axisymmetric displacement (u, v, a) is revolved in 3D; {name!r} "
                                   f"of a {u.mesh.dim}D result is not")
            if not 0 < float(style["revolve"]) <= 360:
                raise ResultsError(f"revolve: the angle drawn, 1 … 360°, got {style['revolve']:g}")
            deform = u
        cut = None
        if self.where:
            if self.where.get("kind") != "plane" or f.mesh.dim != 3:
                raise ResultsError("a field takes a place only to cut a 3D field: {'kind': 'plane', …}")
            pl = where(self.where, 3)
            normal = np.cross(pl.u, pl.v)
            cut = (normal / np.linalg.norm(normal), pl.origin + 0.5 * (pl.u + pl.v))
        what = f"{f.quantity.label} at {pretty(values[k], unit)}" if dim != "mode" else \
            f"{f.quantity.label}, mode {k} ({control.names[k] if control.names else pretty(values[k], 'Hz')})"
        return Resolved(f, "field", controls, what, style, comp, phase, deform, structure, cut)

    # ── stepping and animations ────────────────────────────────────────────
    def step(self, res: Results | SweepResults, dim: str, by: int = 1, wrap: bool = True) -> PlotSpec:
        """The spec with the control `dim` moved by `by` positions (wrapping round, as a player does)."""
        out = self.resolve(res)
        c = out.control(dim)
        if c is None:
            raise ResultsError(f"no control {dim!r} (controls: {[x.dim for x in out.controls]})")
        n = len(c.values)
        i = (c.index + by) % n if wrap else int(np.clip(c.index + by, 0, n - 1))
        new = copy.deepcopy(self)
        new.at[dim] = {"index": i}
        return new

    def animate(self, res: Results | SweepResults, dim: str, path: PathLike, fps: float = 6.0,
                **kwargs: Any) -> PathLike:
        """Play the control `dim` (every value in turn: the frequencies, the times, the runs, the phase — one value
        in the control's `every`: a frame every 15° of the phase) into an animation: .gif (Pillow) or .mp4 (ffmpeg
        from imageio-ffmpeg); each frame is the spec resolved at that value and drawn by Resolved.plot (kwargs:
        passed to it). Returns the path."""
        import matplotlib.pyplot as plt
        from matplotlib import animation

        from loudpy.plot import style
        from loudpy.plot.animate import writer as _movie_writer
        first = self.resolve(res)
        c = first.control(dim)
        if c is None:
            raise ResultsError(f"no control {dim!r} to animate (controls: {[x.dim for x in first.controls]})")
        with style.context():
            fig = plt.figure(figsize=(6.4, 4.8))

            def draw(i):
                fig.clear()
                axes = fig.add_subplot(projection=first.projection)
                spec = copy.deepcopy(self)
                spec.at[dim] = {"index": i}
                spec.resolve(res).plot(ax=axes, **kwargs)
                axes.set_title(f"{c.label} = {c.text(i)}", fontsize=10)
                return []
            anim = animation.FuncAnimation(fig, draw, frames=range(0, len(c.values), c.every), blit=False)
            anim.save(str(path), writer=_movie_writer(path, fps))
            plt.close(fig)
        return path

    def pages(self, res: Results | SweepResults, dim: str, path: PathLike, per_page: int = 1,
              every: int | None = None, **kwargs: Any) -> PathLike:
        """A PDF of the spec at every value of the control `dim` — each mode, frequency, time step or run (the phase:
        one value in the control's `every`, a page every 15°) —, `per_page` drawings a page (a grid: 4 is 2 × 2, 6 is
        3 × 2 …; a Bode plot: one, its own two axes), each titled where it stands (Resolved.heading: a mode's
        frequency and azimuthal order). every: one value in that many. kwargs: passed to Resolved.plot. The path."""
        import math

        import matplotlib.pyplot as plt

        from loudpy.plot import style
        first = self.resolve(res)
        c = first.control(dim)
        if c is None:
            raise ResultsError(f"no control {dim!r} to page through (controls: {[x.dim for x in first.controls]})")
        if int(per_page) < 1:
            raise ResultsError(f"per_page: at least one drawing a page (got {per_page!r})")
        own = first.view == "bode"                                    # (its own figure: the modulus over the phase)
        n = 1 if own else int(per_page)
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        index = list(range(0, len(c.values), max(1, int(every or c.every))))
        size = 10 if n == 1 else 8                                    # (the titles' points; wrapped to their column:
        line = max(20, int((6.4 if n == 1 else 11.69 / cols) * 0.8 * 120 / size))   # ≈ 120 / size characters an inch)
        with style.context(), style.pdf_pages(path) as pdf:
            for start in range(0, len(index), n):
                fig: Any = None if own else plt.figure(figsize=(6.4, 4.8) if n == 1 else (11.69, 8.27))  # (A4)
                for j, i in enumerate(index[start:start + n]):
                    spec = copy.deepcopy(self)
                    spec.at[dim] = {"index": i}
                    out = spec.resolve(res)
                    title = _wrapped(out.heading() + (f" · {c.label} {c.text(i)}" if dim == "phase" else ""), line)
                    if fig is None:
                        fig = out.plot(**kwargs)[0].figure
                        fig.suptitle(title, fontsize=size)
                        continue
                    ax = fig.add_subplot(rows, cols, j + 1, projection=out.projection)
                    out.plot(ax=ax, **kwargs)
                    ax.set_title(title, fontsize=size)
                pdf.savefig(fig)
        return path


def _wrapped(title: str, width: int) -> str:
    """A title in lines of at most `width` characters, broken between its parts (" · ") — "Displacement at clamped1"
    over "mode: 93.2 Hz, m = 0", not "… m =" over "0" — and inside a part only when it alone is longer."""
    import textwrap
    lines: list[str] = []
    for part in title.split(" · "):
        if lines and len(lines[-1]) + 3 + len(part) <= width:
            lines[-1] += " · " + part
        else:
            lines += textwrap.wrap(part, width) or [part]
    return "\n".join(lines)


def _structure_options(u: Any, style: dict) -> dict:
    """The choices of a p+u's structure colours: structure_component, structure_show (those of the component)."""
    comps = [c for c in display.components(u) if c != "vector"]
    c = style.get("structure_component") or "magnitude"
    shows = [x for x in shows_for(u, c if c in comps else "magnitude") if x not in ("auto", "spl")]
    return {"structure_component": comps, "structure_show": shows}


def _check_structure(u: Any, style: dict) -> None:
    """The structure's own colours (a p+u): a component of its displacement (or the magnitude) and a show that
    applies to it."""
    comp = style.get("structure_component") or "magnitude"
    o = _structure_options(u, style)
    if comp not in o["structure_component"]:
        raise ResultsError(f"structure_component {comp!r}: the structure's choices are {o['structure_component']}")
    shows = o["structure_show"]
    if (style.get("structure_show") or "abs") not in shows:
        raise ResultsError(f"structure_show {style.get('structure_show')!r} does not apply here: shows {shows}")


# ── what applies: views, shows, every setting ────────────────────────────────
def _views(q, d, dims, complex_: bool, component, dim: int) -> list[str]:
    """The views of this quantity's data: a table of numbers its table; else views_for, without a map over named
    values (circuit nodes, parts: a map's axes are numbers)."""
    if q.view == "table":
        return ["table"]
    out = views_for(dims, complex_, component, dim)
    if any(np.asarray(d.coords[n]).dtype.kind in "USO" for n in dims if n != "component"):
        out = [v for v in out if v != "map"]
    return out


def views_for(dims, complex_: bool, component: str | None = None, dim: int = 2) -> list[str]:
    """The views data of these dimensions allow: curve and table (one or more dimensions), map (two), polar and
    balloon (over an angle; a balloon revolves an axisymmetric directivity), bode and nyquist (complex values over
    f); a vector's components together ("vector"): curves and tables."""
    dims = [d for d in dims if d != "component"]
    if not dims:
        return ["table"]
    out = ["curve", "table"]
    if component == "vector":
        return out
    if len(dims) >= 2:
        out.append("map")
    if "angle" in dims:
        out.append("polar")
        if dim == 2:
            out.append("balloon")
    if "f" in dims and complex_ and component != "magnitude":       # (a magnitude is real)
        out += ["bode", "nyquist"]
    return out


def shows_for(x, component: str | None) -> list[str]:
    """The shows that apply to a value with this component choice (loudpy.plot.display)."""
    if display.is_vector(x):
        names = display.component_names(x)
        if component in names:
            part = x.component(component) if display.is_field(x) else display.data_component(x, component)
            return display.shows(part)
        base = display.shows(display.first_component(x))
        if component == "magnitude" or (component == "vector" and display.is_field(x)):
            return [s for s in base if s not in ("phase", "spl")]  # (a field's vector: arrows over its magnitude)
        return base                                                  # "vector" of Data: each component alike
    if str(getattr(x.quantity, "unit", "")).startswith("dB"):
        return ["auto"]                                               # (already a level)
    return display.shows(x)


def _default_view(dims, where_) -> str:
    if (where_ or {}).get("kind") == "plane":
        return "map"
    return "curve" if [d for d in dims if d != "component"] else "table"


def _default_axes(dims, view, kind) -> list:
    dims = [d for d in dims if d != "component"]
    if view in ("polar", "balloon") and "angle" in dims:
        return ["angle"]
    if view == "map" and len(dims) >= 2:
        space = [d for d in dims if d in PLACE_DIMS]
        return space[:2] if len(space) >= 2 else dims[:2]
    if view in ("bode", "nyquist") and "f" in dims:
        return ["f"]
    if kind == "modes":                                               # a mode shape: along its place
        space = [d for d in dims if d in PLACE_DIMS]
        if space:
            return space[:1]
    return dims[:1]


def _first_run(res: Any) -> Any:
    """The results a sweep's choices are read from (its first run); other results themselves."""
    return res.results[0] if getattr(res, "is_sweep", False) and len(res) else res


def _as_spec(spec: dict | PlotSpec) -> PlotSpec:
    return spec if isinstance(spec, PlotSpec) else PlotSpec.from_dict({k: v for k, v in spec.items()
                                                                       if k not in ("result", "export")})


def options(res, spec: dict | PlotSpec, keep_view: bool = False) -> dict:
    """
    For every setting of a spec, the choices that work with the others on these results — read from the data:
        quantity, field (quantity "field"), where (the kinds of place) and places (named parts, kind "on"),
        transform, component, show, view, axes (the dimensions a view can plot); a field: deform (a displacement
        moves it), revolve (a 2D displacement seen revolved in 3D), orders (modes of several azimuthal orders: the
        orders style "order" picks from), structure_component and structure_show (a 2D p+u: the structure's own
        colours).
    A setting that does not apply has no key. Choices of a setting depend on those before it (in that order), so a
    program fills a form top to bottom with them.
    keep_view: only the choices under which the spec's view stays one it can be drawn as (a plot whose kind is
    fixed: a curve stays a curve) — a quantity drawable so at one of its places, a kind of place, a transform, a
    component, a field (fit_view moves a spec there; views_of tells it without evaluating a field).
    """
    s = _as_spec(spec)
    out = _options(_first_run(res), s)
    if keep_view and s.view:
        _keeping(_first_run(res), s, out)
    return out


def _options(run: Any, s: PlotSpec) -> dict:
    """options() of one run (its docstring)."""
    out: dict = {"quantity": quantities(run)}
    if s.quantity not in out["quantity"]:
        return out
    q = QUANTITIES[s.quantity]
    if s.quantity == "field":
        return _field_options(run, s, out)
    if q.where and kinds(run, q.reads):                               # (a single part: no place to choose)
        out["where"] = kinds(run, q.reads)
        if "on" in out["where"]:
            out["places"] = places(run, q.reads)
            w = s.where or {}
            if w.get("kind") == "on":                                 # (clicked curves, selections made since)
                out["places"] += [n for n in [*(w.get("curves") or {}), *(w.get("groups") or {})]
                                  if n not in out["places"]]
    out["transform"] = transforms(run)
    try:
        d = s.evaluate(run)
    except Exception:                                                # an unfinished spec
        if STRICT[0]:
            raise
        return out
    comp = s.component or None
    if display.components(d):
        out["component"] = display.components(d)
        comp = PlotSpec._component(d, comp if comp in out["component"] else None)
    out["show"] = shows_for(d, comp)
    dims = [n for n in d.dims if n != "component" or comp == "vector"]
    out["view"] = _views(q, d, dims, display.is_complex(d), comp, _dim(run))
    out["axes"] = [n for n in dims if n != "component"]
    return out


def _field_options(run: Any, s: PlotSpec, out: dict) -> dict:
    """options() of quantity "field": the fields, component, show, view, deform, revolve, orders and a p+u's
    structure colours."""
    out["field"] = fields(run)
    if len(orders_of(run)) > 1:
        out["orders"] = orders_of(run)                            # (style "order": the modes of one order)
        if (s.style or {}).get("order") not in (None, ""):
            with contextlib.suppress(ResultsError):
                run = of_order(run, s.style["order"])
    k = _index(list(np.asarray(run.values)), s.at.get(_axis(run)[0]))
    name = s.field if s.field in out["field"] else out["field"][0]
    try:
        f = field_at(run, name, k)
    except Exception:
        if STRICT[0]:
            raise
        return out
    comp = PlotSpec._component(f, s.component or None) if (not s.component or s.component in
                                                            display.components(f)) else None
    if display.components(f):
        out["component"] = display.components(f)
    out["show"] = shows_for(f, comp)
    out["view"] = ["view3d"] if is_scene(run) and name == COUPLED else \
        ["field"] + (["view3d"] if _layered(run, name) else [])
    out["deform"] = name in ("u", "v", "a", COUPLED)
    if name == COUPLED and not is_scene(run):                      # (the structure's own colours)
        out.update(_structure_options(field_at(run, "u", k), s.style or {}))
    out["revolve"] = f.mesh.dim == 2 and name in ("u", "v", "a")  # (style "revolve": seen in 3D)
    if f.mesh.dim == 3:
        out["where"] = ["plane"]                                  # (optional: a cut through the 3D field)
    return out


FIELD_READ = ("p", "u")              # quantities interpolated from a stored field at a place (seconds: many entries)


def views_of(res: Any, spec: dict | PlotSpec) -> list[str]:
    """
    The views a spec's data can be drawn as — options(res, spec)["view"] — told without interpolating a field: from
    the solved axis after the transform, the dimensions of the place (Selection.along: a line's "s", an arc's
    "angle", a plane's two, a part's unless reduced), the component, real or complex values (a level in dB is real).
    What a form offering only the choices that keep a plot's view asks of every choice (options() evaluates the
    spec: seconds on large results). A quantity read from no field at a place (an impedance, a circuit, a table, a
    field), or a spec without its place, is evaluated as options() does. [] when the spec does not apply.
    """
    s = _as_spec(spec)
    run = _first_run(res)
    if s.quantity not in quantities(run):
        return []
    q = QUANTITIES[s.quantity]
    if not q.where or q.view == "table" or q.reads not in FIELD_READ:
        return list(_options(run, s).get("view", []))               # (nothing interpolated: evaluated)
    sel = where(s.where, _dim(run)) if s.where else None
    if sel is None or s.where.get("kind") not in kinds(run, q.reads) or s.transform not in transforms(run):
        return []                                                     # (no place: nothing drawn)
    axis = {"spectrum": "f", "impulse": "t"}.get(s.transform, _axis(run)[0])
    complex_ = axis == "f" and not q.level and (s.transform == "spectrum" or not run.real)
    return views_for([axis, *sel.along], complex_, s.component or None, _dim(run))


def fit_view(res: Any, spec: dict | PlotSpec) -> dict:
    """The spec (plain data) changed as little as needed for its view to apply: its component, then its transform,
    then its kind of place (the default place of that kind) — a plot whose kind is fixed after a change of quantity.
    The spec as it is when it has no view or already applies; ResultsError when nothing makes it apply."""
    s = _as_spec(spec)
    if not s.view:
        return s.to_dict()
    found = _somewhere(_first_run(res), s, s.view)
    if found is None:
        raise ResultsError(f"{s.quantity!r} cannot be drawn as a {s.view} here (at no place, with no transform or "
                           f"component)")
    return found.to_dict()


def _somewhere(run: Any, s: PlotSpec, view: str, place: bool = True, transform: bool = True) -> PlotSpec | None:
    """s, or s with another component, transform (when allowed) or kind of place (when allowed), that can be drawn
    as `view` (views_of); None: none."""
    if s.quantity not in quantities(run):
        return None
    q = QUANTITIES[s.quantity]
    wheres = [s.where]
    if place and q.where:
        for k in kinds(run, q.reads):
            if k != s.where.get("kind"):
                with contextlib.suppress(ResultsError):               # (no default of that kind here)
                    wheres.append(default_where(run, k, q.reads))
    for w in wheres:
        for tr in dict.fromkeys([s.transform, *(transforms(run) if transform else ())]):
            for comp in dict.fromkeys([s.component, ""]):            # (a component: every view a vector's allows)
                t = dataclasses.replace(s, where=w, transform=tr, component=comp)
                if view in views_of(run, t):
                    return t
    return None


def _keeping(run: Any, s: PlotSpec, out: dict) -> None:
    """options(…, keep_view=True): out's choices kept to those under which s.view applies (options' docstring)."""
    view = s.view

    def drawable(v: str) -> bool:
        t = dataclasses.replace(s, quantity=v, field="", component="", transform="",
                                where=s.where if s.where.get("kind") in _kinds_of(run, v) else {})
        if v == "field":                                              # (one of its fields)
            return any(view in views_of(run, dataclasses.replace(t, field=n)) for n in fields(run))
        return _somewhere(run, t, view) is not None

    out["quantity"] = [v for v in out["quantity"] if drawable(v)]
    if "field" in out:
        out["field"] = [n for n in out["field"] if view in views_of(run, dataclasses.replace(s, field=n))]
    if out.get("where") and s.quantity != "field":
        reads = QUANTITIES[s.quantity].reads
        out["where"] = [k for k in out["where"] if _somewhere(
            run, dataclasses.replace(s, where=_default_or_none(run, k, reads)), view, place=False)]
    if "transform" in out:
        out["transform"] = [tr for tr in out["transform"]
                            if _somewhere(run, dataclasses.replace(s, transform=tr), view, place=False,
                                          transform=False)]
    if "component" in out:
        out["component"] = [c for c in out["component"] if view in views_of(run, dataclasses.replace(s, component=c))]


def _kinds_of(run: Any, quantity: str) -> list[str]:
    q = QUANTITIES[quantity]
    return kinds(run, q.reads) if q.where else []


def _default_or_none(run: Any, kind: str, reads: str | None) -> dict:
    try:
        return default_where(run, kind, reads)
    except ResultsError:                                              # (no place of that kind here)
        return {}


def _field_specs(run: Any, name: str) -> Iterator[dict]:
    """every_spec of one field: each component and show, deformed, revolved in 3D (arrows for "vector"), a p+u's
    structure colours, the modes of one order, a cut of a 3D field."""
    fbase = {"quantity": "field", "field": name, "view": "field"}
    o = options(run, fbase)
    for comp in o.get("component") or [None]:
        for sh in shows_for(field_at(run, name, 0), comp):
            spec = {**fbase, **({"component": comp} if comp else {}), "style": {"show": sh}}
            yield spec
            if o.get("deform") and comp in (None, "magnitude", "vector"):
                yield {**spec, "style": {"show": sh, "deform": True}}
            if o.get("revolve") and (sh in ("auto", "instant") if comp != "vector" else sh == "auto"):
                yield {**spec, "style": {"show": sh, "revolve": 270.0}}      # (seen in 3D; "vector": arrows)
            for ss in o.get("structure_show", []) if sh == "auto" and comp is None else ():
                yield {**spec, "style": {"show": sh, "deform": True, "structure_show": ss,
                                         "structure_component": o["structure_component"][0]}}
            for m in o.get("orders", [])[1:2] if comp in (None, "magnitude") and sh == "auto" else ():
                yield {**spec, "style": {"show": sh, "order": m}}           # (one order's modes)
            if "plane" in o.get("where", []):
                yield {**spec, "where": default_where(run, "plane", "p")}


def every_spec(res, places_per_kind: int = 1):
    """Every spec these results offer (default places): each quantity at each kind of place, each transform,
    component, show and view, and each field with each component, show and deform (and revolved in 3D, the modes of
    one azimuthal order) — what a program offers, what the tests resolve and draw. Yields plain dicts."""
    from loudpy.plot.options import option
    shown_by = option("show").views                                   # (the views style "show" applies to)
    run = _first_run(res)
    for qname in quantities(run):
        q = QUANTITIES[qname]
        if qname == "field":
            for name in fields(run):
                yield from _field_specs(run, name)
            continue
        wheres = [default_where(run, k, q.reads) for k in kinds(run, q.reads)] if q.where else [None]
        for w in wheres or [None]:                                    # (a single part, e.g. a 2D model's driver)
            base: dict = {"quantity": qname, **({"where": w} if w else {})}
            for tr in transforms(run):
                b = {**base, **({"transform": tr} if tr else {})}
                o = options(run, b)
                if "show" not in o:
                    continue
                for comp in o.get("component") or [None]:
                    oc = options(run, {**b, **({"component": comp} if comp else {})})
                    for view in oc.get("view", []):
                        for sh in oc.get("show", ["auto"]) if view in shown_by else ["auto"]:   # (Bode: its own)
                            yield {**b, **({"component": comp} if comp else {}), "view": view,
                                   **({"axes": ["angle"]} if view in ("polar", "balloon") else {}),
                                   "style": {"show": sh}}


def whole(res, spec):
    """The data of a spec over all its dimensions (no slider): what a data export writes — as evaluated (complex
    values: real and imaginary parts), or as its style shows it (show: modulus, real, dB …)."""
    s = spec if isinstance(spec, PlotSpec) else PlotSpec.from_dict({k: v for k, v in spec.items()
                                                                    if k not in ("result", "export", "study", "overlay")})
    if s.quantity != "field" and s.view != "table":                   # (data, not drawn: a table takes any dimensions)
        s = copy.deepcopy(s)
        s.view, s.axes = "table", []
    out = s.resolve(res)
    dims = list(getattr(out.data, "dims", ())) + [c.dim for c in out.controls if c.dim not in ("phase", "run")]
    if len(dims) > len(getattr(out.data, "dims", ())):
        s = copy.deepcopy(s)
        s.axes = [d for d in dims if d != "component"]
        s.at = {k: v for k, v in s.at.items() if k == "run"}
        out = s.resolve(res)
    d = out.shown() if s.style.get("show") else out.data
    run = _first_run(res)
    if getattr(run, "kind", "") == "modes" and "mode" in getattr(d, "dims", ()):     # each mode: f, ζ, Q, m beside it
        from loudpy.results.table import entries_of
        d.meta["entries"] = {"dim": "mode", **{k: v for k, v in entries_of(run).keys.items() if k != "mode"}}
    return d


def export_spec(res: Results | SweepResults, spec: dict, folder: PathLike,
                name: str | None = None) -> Path | list[Path]:
    """Write an export of results to folder: an lp.ExportSpec dict, or a plot kept with "export" (read as one,
    lp.ExportSpec.from_dict); name: the file's name when the export gives none (lp.exports.write_kept). The path
    (several: their list)."""
    from loudpy import hooks
    return hooks.call("export_spec", res, spec, folder, name)


def figure_of(r: Resolved) -> Any:
    """The matplotlib figure of a resolved plot (its own axes: polar, 3D, bode's two)."""
    drawn = r.plot()
    return (drawn[0] if isinstance(drawn, (tuple, list)) else drawn).figure


SCRIPT = '''"""
{name}: redraws {name}.pdf (a loudpy plot) from the result
    {result}
Restyle it below, then run
    python {name}.py
(the plot is lp.plot.spec.PlotSpec: change SPEC to plot something else of the same result).
"""
from pathlib import Path

import matplotlib.pyplot as plt

import loudpy as lp
from loudpy.plot import style
from loudpy.plot.spec import PlotSpec

HERE = Path(__file__).resolve().parent
RESULT = {result_code}
SPEC = {spec}

res = lp.load(RESULT)
plot = PlotSpec.from_dict(SPEC).resolve(res)
with style.context():
    drawn = plot.plot()                                    # matplotlib axes (bode: modulus, phase)
    ax = drawn[0] if isinstance(drawn, (tuple, list)) else drawn
    fig = ax.figure
    # ax.set_title("…"); ax.set_xlim(20, 2000); fig.set_size_inches(3.5, 2.6) …
    style.save(fig, HERE / "{name}.pdf")
    plt.close(fig)
print("written", HERE / "{name}.pdf")
'''


def export_figure(res: Results | SweepResults, spec: dict, folder: PathLike, name: str | None = None,
                  result: PathLike | None = None) -> tuple[Path, Path]:
    """A plot drawn to folder/<name>.pdf, with folder/<name>.py next to it: a script that draws the same PDF again
    from the result file (loudpy's style, the axes there to restyle: a figure for a paper). result: the result
    file (default: the file the results were read from). (pdf path, script path)."""
    import os
    import pprint
    import re
    from pathlib import Path

    import matplotlib.pyplot as plt

    from loudpy.plot import style
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    d = {k: v for k, v in dict(spec).items() if k not in ("result", "export", "study", "overlay")}
    stem = re.sub(r"[^\w\-]+", "_", str(name or d.get("name") or d.get("quantity") or "plot")).strip("_") or "plot"
    r = PlotSpec.from_dict(d).resolve(res)
    with style.context():
        fig = figure_of(r)
        pdf = style.save(fig, folder / f"{stem}.pdf")
        plt.close(fig)
    src = result if result is not None else getattr(res, "source", None)
    src = src[0] if isinstance(src, (list, tuple)) and len(src) == 1 else src
    if isinstance(src, (str, os.PathLike)) and str(src):
        p = Path(src).resolve()
        try:
            rel = Path(os.path.relpath(p, folder.resolve()))
        except ValueError:                                            # (another drive)
            rel = p
        near = not rel.is_absolute() and rel.parts.count("..") <= 3     # (a simulation's folder: relative)
        code = "HERE / " + repr(rel.as_posix()) if near else repr(str(p))
        shown = p.name
    else:
        code, shown = "'<the result file>'  # where the results were saved", "file"
    text = SCRIPT.format(name=stem, result=shown, result_code=code,
                         spec=pprint.pformat(PlotSpec.from_dict(d).to_dict(), width=100, sort_dicts=False))
    script = folder / f"{stem}.py"
    script.write_text(text)
    return pdf, script


def save_plots(res: Results | SweepResults, specs: Iterable[dict], folder: PathLike, fmt: str = "png",
               exports: PathLike | None = None) -> list[Path | list[Path]]:
    """Draw plots (PlotSpec dicts, e.g. a study's kept plots) of results and save each to folder/<name>.<fmt>
    (its name, else its quantity and position); an export (an lp.ExportSpec dict, or a plot with "export") is
    written instead, in `exports` (default: folder; export_spec). The paths. A plot that cannot be drawn on these
    results is said and skipped, the others are saved."""
    import re
    from pathlib import Path

    import matplotlib.pyplot as plt

    from loudpy._log import logger
    from loudpy.plot import style
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i, spec in enumerate(specs):
        d = {k: v for k, v in dict(spec).items() if k not in ("result", "export", "study", "overlay")}
        name = re.sub(r"[^\w\-.]+", "_", str(d.get("name") or f"{d.get('quantity', 'plot')}_{i}")).strip("_.")
        if isinstance(spec.get("export"), dict) or "items" in spec:    # an export: its file(s) written again
            try:
                out.append(export_spec(res, spec, folder if exports is None else exports, name))
            except Exception as e:                                   # noqa: BLE001  (said; the next one is written)
                logger.warning("export %r not written: %s", name, e)
            continue
        try:
            r = PlotSpec.from_dict(d).resolve(res)
            with style.context():
                fig = figure_of(r)
                out.append(style.save(fig, folder / f"{name}.{fmt}"))
                plt.close(fig)
        except Exception as e:                                       # noqa: BLE001  (said; the next one is drawn)
            logger.warning("plot %r not drawn: %s", name, e)
    return out


__all__ = ["save_plots", "export_spec", "export_figure", "figure_of", "whole", "PlotSpec", "Resolved", "Control", "Quantity", "QUANTITIES", "VIEWS", "PHASES", "TRANSFORMS",
           "quantities", "fields", "where", "options", "every_spec", "views_for", "views_of", "fit_view",
           "shows_for"]
