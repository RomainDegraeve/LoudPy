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
                                     the period: controls f and phase (0…345°: play it to animate)
    PlotSpec(quantity="pressure", where={"kind": "plane", …}, view="map")              a pressure map on a plane
    PlotSpec(quantity="displacement", where={"kind": "point", …}, transform="spectrum")    the spectrum of a transient
"""
from __future__ import annotations

import collections
import copy
import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

from loudpy.errors import ResultsError
from loudpy.plot import display
from loudpy.plot.catalog import (COUPLED, QUANTITIES, TRANSFORMS, Quantity, field_at, fields,  # noqa: F401
                                 quantities, transform, transforms)
from loudpy.plot.where import default as default_where
from loudpy.plot.where import PARTS, dim_of, is_scene, kinds, places, where  # noqa: F401  (re-exported)

_CACHE: "collections.OrderedDict" = collections.OrderedDict()   # (id(res), what) → (res, Data): the last evaluations
VIEWS = ("curve", "map", "polar", "table", "field", "view3d", "bode", "nyquist", "balloon")
PHASES = tuple(float(x) for x in range(0, 360, 15))                  # the phase control's values [°]
PLACE_DIMS = ("s", "angle", "node", "point", "r", "z", "x", "y", "u", "v")
LABELS = {"f": "frequency", "t": "time", "mode": "mode", "s": "distance", "angle": "angle", "node": "node",
          "run": "run", "phase": "phase", "point": "point"}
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
    """The azimuthal order m of each mode of modes results, in the order of res.values (None where unknown; [] for
    other results)."""
    if getattr(res, "kind", "") != "modes":
        return []
    out: list = []
    for b in getattr(res, "blocks", []):
        m = b.meta.get("order", b.meta.get("azimuthal_order"))
        out += [None if m is None else int(m)] * len(b.values)
    return out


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
        return (f"{v:.4g} {self.unit}".strip() if isinstance(v, (float, np.floating)) else
                f"{v} {self.unit}".strip())

    def to_dict(self) -> dict:
        """As plain data (the interface's widget)."""
        return {"dim": self.dim, "label": self.label, "unit": self.unit, "index": int(self.index),
                "values": [float(v) if isinstance(v, (float, np.floating)) else
                           int(v) if isinstance(v, (int, np.integer)) else str(v) for v in self.values],
                "texts": [self.text(i) for i in range(len(self.values))], "numeric": self.numeric}


def _control(dim, values, index) -> Control:
    return Control(dim, LABELS.get(dim, dim), list(values), int(index), UNITS.get(dim, ""))


def _layered(res, name) -> bool:
    """Whether a field can be drawn as a scene in layers (view "view3d"): a scene's response with an air to draw —
    its FE air kept, or a room's or a cavity's modes."""
    att = getattr(res, "attachments", None) or {}
    air = "p" in (res.names or []) or att.get("room") is not None or att.get("cavity") is not None
    return is_scene(res) and name in ("p", COUPLED) and getattr(res, "kind", "") == "frequency" and air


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

    def deformed_points(self, points=None, fraction: float | None = None) -> np.ndarray:
        """The mesh points moved by the displacement (deform): the instant at the shown phase (show "instant"),
        else the real part at the phase of the largest displacement; the largest displacement over the period is
        `fraction` of the drawing's size (style deform_scale, default 0.05), the same scale at every phase."""
        u = self.deform
        pts = np.array(points if points is not None else (u.mesh.coords if u is not None else self.data.mesh.coords),
                       float)
        if u is None:
            return pts
        U = np.asarray(u.values)
        if U.ndim == 1:
            return pts
        if np.iscomplexobj(U):
            if self.style.get("show") == "instant":
                U = np.real(U * np.exp(1j * np.deg2rad(self.phase)))
            else:
                j = np.unravel_index(np.argmax(np.abs(U)), U.shape)
                U = np.real(U * np.exp(-1j * np.angle(U[j])))
        peak = float(np.abs(np.asarray(u.values)).max()) or 1.0
        frac = float(fraction if fraction is not None else (self.style.get("deform_scale") or 0.05))
        d = min(pts.shape[1], U.shape[1], u.mesh.dim)
        size = float(max(np.ptp(pts[:, k]) for k in range(d))) or 1.0
        pts[:, :d] += (frac * size / peak) * U[:, :d]
        return pts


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
    def from_dict(cls, d: dict) -> "PlotSpec":
        """A spec from plain data (unknown keys refused)."""
        known = {f for f in cls.__dataclass_fields__}
        bad = set(d) - known
        if bad:
            raise ResultsError(f"PlotSpec: unknown keys {sorted(bad)} (keys: {sorted(known)})")
        return cls(**copy.deepcopy(d))

    # ── resolving: the pipeline ─────────────────────────────────────────────
    def resolve(self, res) -> Resolved:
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
        offered = views_for(dims, cplx, comp, _dim(res))
        view = self.view or _default_view(dims, self.where)
        if view not in offered:
            raise ResultsError(f"view {view!r} does not apply to {q.title.lower()} here (dimensions {dims}): "
                               f"views {offered}")
        axes = list(self.axes) or _default_axes(dims, view, getattr(res, "kind", ""))
        bad = [a for a in axes if a not in dims]
        if bad:
            raise ResultsError(f"axes {bad} are not dimensions of {self.quantity} here ({dims})")
        need = {"map": 2, "polar": 1, "balloon": 1, "bode": 1, "nyquist": 1, "curve": 1}.get(view)
        if need == 2 and len(axes) < 2:
            raise ResultsError(f"a map takes two axes (dimensions {dims})")
        for name in [n for n in dims if n not in axes and n != "component"]:
            values = np.asarray(d.coords[name]).tolist()
            k = _index(values, self.at.get(name))
            controls.append(_control(name, values, k))
            d = d.isel(**{name: k})
        phase = self._phase(d, show_, controls)
        sel = where(self.where, _dim(res)) if q.where else None
        title = f"{TRANSFORMS[self.transform].split(' (')[0].capitalize()} of {q.title.lower()}" if self.transform \
            else q.title
        title += f" at {sel.describe()}" if sel is not None else ""
        return Resolved(d, view, controls, title, style, comp, phase)

    def evaluate(self, res):
        """Step 1 and 2 of the pipeline: the quantity at its place, every entry and point and component, transformed
        (lp.Data; for quantity "field" use resolve). The last few evaluations are kept (a slider, a show, a view
        changed: nothing evaluated again)."""
        import json
        key = (id(res), json.dumps([self.quantity, self.where, self.transform], sort_keys=True, default=str))
        hit = _CACHE.get(key)
        if hit is not None and hit[0] is res:
            _CACHE.move_to_end(key)
            return hit[1]
        d = self._evaluate(res)
        _CACHE[key] = (res, d)
        while len(_CACHE) > 24:
            _CACHE.popitem(last=False)
        return d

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
    def _check_show(x, comp, show_):
        ok = shows_for(x, comp)
        if (show_ or "auto") not in ok:
            raise ResultsError(f"show {show_!r} does not apply here: shows {ok}")

    def _phase(self, x, show_, controls) -> float:
        if display.needs_phase(x, show_ or "auto"):
            j = _index(list(PHASES), self.at.get("phase", 0.0))
            controls.append(_control("phase", PHASES, j))
            return PHASES[j]
        return 0.0

    def _field(self, res, controls, style, comp) -> Resolved:
        several = len(orders_of(res)) > 1                             # modes of several azimuthal orders
        if style.get("order") is not None:
            res = of_order(res, style["order"])
        dim, unit, values = _axis(res)
        k = _index(list(values), self.at.get(dim))
        control = _control(dim, values, k)
        if dim == "mode" and several:                                 # each mode said with its order
            control.names = [f"{v:.4g} Hz" + (f", m = {m}" if m is not None else "")
                             for v, m in zip(values, mode_orders(res))]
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
        phase = self._phase(f, style.get("show"), controls)
        if layers:                                                    # (the drivers' and walls' motion: modal)
            what = f"{f.quantity.label} at {values[k]:.4g} {unit}"
            return Resolved(f, "view3d", controls, f"{what}: a cut, the surfaces, the drivers and walls", style,
                            comp, phase, None, None, None, res)
        structure = field_at(res, "u", k) if name == COUPLED else None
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
        what = f"{f.quantity.label} at {values[k]:.4g} {unit}" if dim != "mode" else \
            f"{f.quantity.label}, mode {k} ({control.names[k] if control.names else f'{values[k]:.4g} Hz'})"
        return Resolved(f, "field", controls, what, style, comp, phase, deform, structure, cut)

    # ── stepping and animations ────────────────────────────────────────────
    def step(self, res, dim: str, by: int = 1, wrap: bool = True) -> "PlotSpec":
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

    def animate(self, res, dim: str, path, fps: float = 6.0, **kwargs):
        """Play the control `dim` (every value in turn: the frequencies, the times, the runs, the phase …) into an
        animation: .gif (Pillow) or .mp4 (ffmpeg from imageio-ffmpeg); each frame is the spec resolved at that value
        and drawn by Resolved.plot (kwargs: passed to it). Returns the path."""
        import matplotlib.pyplot as plt
        from matplotlib import animation
        from loudpy.plot.animate import writer as _movie_writer
        from loudpy.plot import style
        first = self.resolve(res)
        c = first.control(dim)
        if c is None:
            raise ResultsError(f"no control {dim!r} to animate (controls: {[x.dim for x in first.controls]})")
        polar = first.view == "polar"
        with style.context():
            fig = plt.figure(figsize=(6.4, 4.8))

            def draw(i):
                fig.clear()
                axes = fig.add_subplot(projection="polar" if polar else None)
                spec = copy.deepcopy(self)
                spec.at[dim] = {"index": i}
                spec.resolve(res).plot(ax=axes, **kwargs)
                axes.set_title(f"{c.label} = {c.text(i)}", fontsize=10)
                return []
            anim = animation.FuncAnimation(fig, draw, frames=len(c.values), blit=False)
            anim.save(str(path), writer=_movie_writer(path, fps))
            plt.close(fig)
        return path


# ── what applies: views, shows, every setting ────────────────────────────────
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


def options(res, spec: dict | PlotSpec) -> dict:
    """
    For every setting of a spec, the choices that work with the others on these results — read from the data:
        quantity, field (quantity "field"), where (the kinds of place) and places (named parts, kind "on"),
        transform, component, show, view, axes (the dimensions a view can plot); a field: deform (a displacement
        moves it), revolve (a 2D displacement seen revolved in 3D), orders (modes of several azimuthal orders: the
        orders style "order" picks from).
    A setting that does not apply has no key. Choices of a setting depend on those before it (in that order), so a
    program fills a form top to bottom with them.
    """
    s = spec if isinstance(spec, PlotSpec) else PlotSpec.from_dict({k: v for k, v in spec.items()
                                                                    if k not in ("result", "export")})
    run = res.results[0] if getattr(res, "is_sweep", False) and len(res) else res
    out: dict = {"quantity": quantities(run)}
    if s.quantity not in out["quantity"]:
        return out
    q = QUANTITIES[s.quantity]
    if s.quantity == "field":
        out["field"] = fields(run)
        if len(orders_of(run)) > 1:
            out["orders"] = orders_of(run)                            # (style "order": the modes of one order)
            if (s.style or {}).get("order") not in (None, ""):
                try:
                    run = of_order(run, s.style["order"])
                except ResultsError:
                    pass
        k = _index(list(np.asarray(run.values)), s.at.get(_axis(run)[0]))
        name = s.field if s.field in out["field"] else out["field"][0]
        try:
            f = field_at(run, name, k)
        except Exception:                                            # noqa: BLE001
            return out
        comp = PlotSpec._component(f, s.component or None) if (not s.component or s.component in
                                                                display.components(f)) else None
        if display.components(f):
            out["component"] = display.components(f)
        out["show"] = shows_for(f, comp)
        out["view"] = ["view3d"] if is_scene(run) and name == COUPLED else \
            ["field"] + (["view3d"] if _layered(run, name) else [])
        out["deform"] = name in ("u", "v", "a", COUPLED)
        out["revolve"] = f.mesh.dim == 2 and name in ("u", "v", "a")  # (style "revolve": seen in 3D)
        if f.mesh.dim == 3:
            out["where"] = ["plane"]                                  # (optional: a cut through the 3D field)
        return out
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
    except Exception:                                                # noqa: BLE001  (an unfinished spec)
        return out
    comp = s.component or None
    if display.components(d):
        out["component"] = display.components(d)
        comp = PlotSpec._component(d, comp if comp in out["component"] else None)
    out["show"] = shows_for(d, comp)
    dims = [n for n in d.dims if n != "component" or comp == "vector"]
    out["view"] = views_for(dims, display.is_complex(d), comp, _dim(run))
    out["axes"] = [n for n in dims if n != "component"]
    return out


def every_spec(res, places_per_kind: int = 1):
    """Every spec these results offer (default places): each quantity at each kind of place, each transform,
    component, show and view, and each field with each component, show and deform (and revolved in 3D, the modes of
    one azimuthal order) — what a program offers, what the tests resolve and draw. Yields plain dicts."""
    run = res.results[0] if getattr(res, "is_sweep", False) and len(res) else res
    for qname in quantities(run):
        q = QUANTITIES[qname]
        if qname == "field":
            for name in fields(run):
                fbase = {"quantity": "field", "field": name, "view": "field"}
                o = options(run, fbase)
                for comp in o.get("component") or [None]:
                    for sh in shows_for(field_at(run, name, 0), comp):
                        spec = {**fbase, **({"component": comp} if comp else {}), "style": {"show": sh}}
                        yield spec
                        if o.get("deform") and comp in (None, "magnitude", "vector"):
                            yield {**spec, "style": {"show": sh, "deform": True}}
                        if o.get("revolve") and comp in (None, "magnitude") and sh in ("auto", "instant"):
                            yield {**spec, "style": {"show": sh, "revolve": 270.0}}      # (seen in 3D)
                        for m in o.get("orders", [])[1:2] if comp in (None, "magnitude") and sh == "auto" else ():
                            yield {**spec, "style": {"show": sh, "order": m}}           # (one order's modes)
                        if "plane" in o.get("where", []):
                            yield {**spec, "where": default_where(run, "plane", "p")}
            continue
        wheres = [default_where(run, k, q.reads) for k in kinds(run, q.reads)] if q.where else [None]
        for w in wheres:
            base: dict = {"quantity": qname, **({"where": w} if w else {})}
            for tr in transforms(run):
                b = {**base, **({"transform": tr} if tr else {})}
                o = options(run, b)
                if "show" not in o:
                    continue
                for comp in o.get("component") or [None]:
                    oc = options(run, {**b, **({"component": comp} if comp else {})})
                    for view in oc.get("view", []):
                        for sh in oc.get("show", ["auto"]):
                            yield {**b, **({"component": comp} if comp else {}), "view": view,
                                   **({"axes": ["angle"]} if view in ("polar", "balloon") else {}),
                                   "style": {"show": sh}}


DATA_FILES = {"CSV": ".csv", "text": ".txt", "MAT": ".mat", "NumPy": ".npz", "netCDF": ".nc"}
VALUES = {"as shown": None, "real and imaginary": "re/im", "modulus and phase": "abs/phase",
          "dB and phase": "db/phase"}               # an export's values: as the plot shows them, or the complex ones
FIELD_FILES = {"VTU (ParaView)": ".vtu", "CSV (nodes)": ".csv", "MAT": ".mat", "NumPy": ".npz", "HTML viewer": ".html"}
SERIES_FILES = {"PVD series (ParaView)": ".pvd", "CSV (one file)": ".csv", "MAT": ".mat", "NumPy": ".npz"}
ENTRIES = ("this one", "every entry")


def whole(res, spec):
    """The data of a spec over all its dimensions (no slider): what a data export writes — as evaluated (complex
    values: real and imaginary parts), or as its style shows it (show: modulus, real, dB …)."""
    s = spec if isinstance(spec, PlotSpec) else PlotSpec.from_dict({k: v for k, v in spec.items()
                                                                    if k not in ("result", "export", "study", "overlay")})
    out = s.resolve(res)
    dims = list(getattr(out.data, "dims", ())) + [c.dim for c in out.controls if c.dim not in ("phase", "run")]
    if len(dims) > len(getattr(out.data, "dims", ())):
        s = copy.deepcopy(s)
        s.axes = [d for d in dims if d != "component"]
        s.at = {k: v for k, v in s.at.items() if k == "run"}
        out = s.resolve(res)
    d = out.shown() if s.style.get("show") else out.data
    run = res.results[0] if getattr(res, "is_sweep", False) and len(res) else res
    if getattr(run, "kind", "") == "modes" and "mode" in getattr(d, "dims", ()):     # each mode: f, ζ, Q beside it
        z = np.real(np.asarray(run.extra("zeta"), complex))
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(z > 0, 1.0 / (2.0 * z), np.inf)
        d.meta["entries"] = {"dim": "mode", "f [Hz]": np.asarray(run.values, float), "zeta": z, "Q": q}
        m = [np.nan if x is None else float(x) for x in mode_orders(run)]
        if len(m) == len(run.values) and not np.all(np.isnan(m)):
            d.meta["entries"]["m"] = np.asarray(m)                    # (each mode's azimuthal order)
    return d


def export_spec(res, spec: dict, folder, name: str | None = None):
    """Write an export (a spec with "export": {"format", "file", "entries", "layout", "values"}) of results to
    folder/<file><ext>: a quantity whole (every entry, every point of its place: DATA_FILES; a mode's frequency,
    damping ratio and Q beside it; each point's coordinates — layout "rows": one row per entry and point with them,
    "columns": in the header; values (VALUES): as the plot shows them, or the complex values as real and imaginary
    parts, modulus and phase, dB and phase — CSV, text, MAT), a field at the entry its "at" names (FIELD_FILES), or
    at every entry (a series: SERIES_FILES; v, a computed per entry). The path."""
    import re
    from pathlib import Path
    e = dict(spec.get("export") or {})
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w\-.]+", "_", str(e.get("file") or name or spec.get("name") or "export")).strip("_.") or "export"
    run = res.results[0] if getattr(res, "is_sweep", False) and len(res) else res
    plain = {k: v for k, v in spec.items() if k not in ("result", "export", "study", "overlay")}
    if plain.get("quantity") == "field" and e.get("entries") == ENTRIES[1]:
        fmt = str(e.get("format")) if e.get("format") in SERIES_FILES else next(iter(SERIES_FILES))
        fname = plain.get("field") or "u"
        path = folder / f"{stem}{SERIES_FILES[fmt]}"
        if path.suffix == ".csv":                                     # every entry in one table
            return field_table(run, fname, path, layout="rows" if e.get("layout") == "rows" else "columns",
                               parts=VALUES.get(str(e.get("values") or "as shown")) or "re/im")
        if fname in getattr(run, "names", ()):
            return run.export(path, fields=[fname])
        return _series(run, fname, path)
    if plain.get("quantity") == "field":
        fmt = str(e.get("format")) if e.get("format") in FIELD_FILES else next(iter(FIELD_FILES))
        return PlotSpec.from_dict(plain).resolve(res).data.export(folder / f"{stem}{FIELD_FILES[fmt]}")
    fmt = str(e.get("format")) if e.get("format") in DATA_FILES else next(iter(DATA_FILES))
    parts = VALUES.get(str(e.get("values") or "as shown"))
    if e.get("values") not in (None, "", *VALUES):
        raise ValueError(f"export values: one of {list(VALUES)}, got {e.get('values')!r}")
    if parts is not None:                                             # the complex values, not as shown (an SPL:
        plain = {**plain, "style": {k: v for k, v in (plain.get("style") or {}).items() if k != "show"},   # its
                 **({"quantity": "pressure"} if plain.get("quantity") == "spl" else {})}                   # pressure)
    d = whole(res, plain)
    path = folder / f"{stem}{DATA_FILES[fmt]}"
    if fmt in ("CSV", "text"):
        return d.to_csv(path, layout="rows" if e.get("layout") == "rows" else "columns", parts=parts or "re/im")
    if fmt == "MAT":
        return d.to_mat(path, parts=parts or "re/im")
    return d.export(path)                                             # (NumPy, netCDF: complex values kept)


def field_table(res, name: str, path, layout: str = "columns", parts: str = "re/im"):
    """A field at every entry (frequency, mode, time) in one CSV table: layout "columns" — a row per node (its tag,
    its coordinates), a column per entry (and component, and part: re/im, abs/phase, db/phase), the entries' values
    (a mode's frequency, damping ratio and Q) in header lines; "rows" — a row per entry and node (the entry, a
    mode's f, ζ, Q, the node, its coordinates, the values), written entry by entry (any size, a sweep meshed per
    band too). The path."""
    from pathlib import Path
    import dataclasses
    from loudpy.plot import display
    from loudpy.results.data import Data, write_atomic
    from loudpy.results.quantities import quantity as as_quantity
    path = Path(path)
    n = len(res)
    dim = getattr(res, "dim", "f")
    coord = np.asarray(res.values, float)
    extra = {}
    if getattr(res, "kind", "") == "modes":                           # (each mode: its number, f, ζ, Q, order m)
        z = np.real(np.asarray(res.extra("zeta"), complex))
        with np.errstate(divide="ignore", invalid="ignore"):
            extra = {"f [Hz]": coord, "zeta": z, "Q": np.where(z > 0, 1.0 / (2.0 * z), np.inf)}
        m = [np.nan if x is None else float(x) for x in mode_orders(res)]
        if len(m) == n and not np.all(np.isnan(m)):
            extra["m"] = np.asarray(m)
        coord = np.arange(n, dtype=float)
    first = field_at(res, name, 0)
    comps = display.component_names(first) or [None]
    q = first.quantity

    def columns_of(f):
        """(names, (n_nodes, k) values) of one entry: each component, each part."""
        v = np.asarray(f.values)
        v = v.reshape(len(v), -1)
        out_n, out_v = [], []
        for j, c in enumerate(comps):
            qc = q if c is None else dataclasses.replace(q, name=f"{q.name}_{c}", label=f"{q.label} {c}")
            d = Data(v[:, j], {"node": np.arange(len(v))}, qc)
            for suffix, column, a in d._split(v[:, j], parts):
                out_n.append(column if column is not None else f"{qc.column()}{suffix or ''}")
                out_v.append(a)
        return out_n, np.column_stack(out_v)

    def xyz(f):
        X = np.asarray(f.mesh.coords, float)
        return X, ["x [m]", "y [m]", "z [m]"] if X.shape[1] == 3 else ["r [m]", "z [m]"]
    head = f"quantity: {q.name}\nlabel: {q.label}\nunit: {q.unit}\nentries: {n} ({dim})"
    if layout == "rows":
        def write(tmp):
            with open(tmp, "w") as fh:
                names, _ = columns_of(first)
                X, axes = xyz(first)
                cols = [as_quantity(dim).column(), *extra, "node", *axes, *names]
                fh.write("\n".join(f"# {ln}" for ln in head.split("\n")) + "\n# " + ",".join(cols) + "\n")
                for k in range(n):
                    f = first if k == 0 else field_at(res, name, k)
                    _, vals = columns_of(f)
                    X, _ = xyz(f)
                    lead = np.column_stack([np.full(len(X), coord[k]), *[np.full(len(X), v[k]) for v in
                                                                          extra.values()],
                                            np.asarray(f.mesh.node_tags, float)])
                    np.savetxt(fh, np.column_stack([lead, X, vals]), delimiter=",", fmt="%.10g")
        return write_atomic(path, write)
    if layout != "columns":
        raise ValueError(f"field_table: layout 'columns' or 'rows', got {layout!r}")
    entries = [first] + [field_at(res, name, k) for k in range(1, n)]
    if any(len(f.mesh.node_tags) != len(first.mesh.node_tags) or not np.array_equal(f.mesh.node_tags,
                                                                                    first.mesh.node_tags)
           for f in entries):
        raise ResultsError(f"every entry of {name!r} in columns: the entries lie on different meshes (a sweep "
                           f"meshed per band) — write layout rows")
    X, axes = xyz(first)
    blocks = [columns_of(f) for f in entries]
    names = [f"{nm} {dim}={coord[k]:.6g}" for k, (nms, _) in enumerate(blocks) for nm in nms]
    per = len(blocks[0][0])
    for key, v in {dim: coord, **extra}.items():                     # the entries' values above their columns
        head += f"\n{as_quantity(key).column() if key == dim else key} of each column: " + \
            ",".join([""] * (1 + len(axes)) + [f"{x:.10g}" for x in np.repeat(np.asarray(v, float), per)])
    table = np.column_stack([np.asarray(first.mesh.node_tags, float), X, *[b[1] for b in blocks]])

    def write(tmp):
        np.savetxt(tmp, table, delimiter=",", fmt="%.10g", header=head + "\n" + ",".join(["node", *axes, *names]),
                   comments="# ")
    return write_atomic(path, write)


def _series(res, name: str, path):
    """A computed field (v, a, p+u's p) at every entry: a ParaView series (one .vtu per entry in <stem>/, the
    entry's value as the time step) or one array (entries × nodes [× components]) with the coordinates."""
    from pathlib import Path
    from loudpy.results.data import write_atomic
    path = Path(path)
    entries = [field_at(res, name, k) for k in range(len(res))]
    coord = np.array([float(f.coordinate) for f in entries])
    if path.suffix == ".pvd":
        sub = path.with_suffix("")
        sub.mkdir(parents=True, exist_ok=True)
        rows = []
        for k, f in enumerate(entries):
            f.export(sub / f"{path.stem}_{k:04d}.vtu")
            rows.append(f'    <DataSet timestep="{coord[k]:.10g}" file="{sub.name}/{path.stem}_{k:04d}.vtu"/>')
        text = ('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n  <Collection>\n' +
                "\n".join(rows) + "\n  </Collection>\n</VTKFile>\n")
        return write_atomic(path, lambda tmp: Path(tmp).write_text(text))
    if any(len(f.mesh.node_tags) != len(entries[0].mesh.node_tags) or
           not np.array_equal(f.mesh.node_tags, entries[0].mesh.node_tags) for f in entries):
        raise ResultsError(f"every entry of {name!r}: the entries lie on different meshes (a remeshed sweep) — "
                           f"write the PVD series")
    mesh = entries[0].mesh
    data = {"values": np.stack([np.asarray(f.values) for f in entries]), getattr(res, "dim", "f"): coord,
            "coords": np.asarray(mesh.coords), "node_tags": mesh.node_tags}
    if path.suffix == ".mat":
        from scipy.io import savemat
        return write_atomic(path, lambda tmp: savemat(tmp, data))
    return write_atomic(path, lambda tmp: np.savez(tmp, **data))


def _figure(r):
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


def export_figure(res, spec: dict, folder, name: str | None = None, result=None) -> tuple:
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
        fig = _figure(r)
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


def save_plots(res, specs, folder, fmt: str = "png", exports=None) -> list:
    """Draw plots (PlotSpec dicts, e.g. a study's kept plots) of results and save each to folder/<name>.<fmt>
    (its name, else its quantity and position); an export (a spec with "export") is written instead, in `exports`
    (default: folder; export_spec). The paths. A plot that cannot be drawn on these results is said and skipped, the others are
    saved."""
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
        if isinstance(spec.get("export"), dict):                     # an export: its file written again
            try:
                out.append(export_spec(res, spec, folder if exports is None else exports, name))
            except Exception as e:                                   # noqa: BLE001  (said; the next one is written)
                logger.warning("export %r not written: %s", name, e)
            continue
        try:
            r = PlotSpec.from_dict(d).resolve(res)
            with style.context():
                fig = _figure(r)
                out.append(style.save(fig, folder / f"{name}.{fmt}"))
                plt.close(fig)
        except Exception as e:                                       # noqa: BLE001  (said; the next one is drawn)
            logger.warning("plot %r not drawn: %s", name, e)
    return out


__all__ = ["save_plots", "export_spec", "export_figure", "whole", "DATA_FILES", "FIELD_FILES", "SERIES_FILES", "ENTRIES", "PlotSpec", "Resolved", "Control", "Quantity", "QUANTITIES", "VIEWS", "PHASES", "TRANSFORMS",
           "quantities", "fields", "where", "options", "every_spec", "views_for", "shows_for"]
