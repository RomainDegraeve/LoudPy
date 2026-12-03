"""
Ready-made plots of results — PlotSpec dicts built from the results themselves (their places, fields and
quantities), offered only when they resolve on these results: what a program shows first, and a starting point to
change (every setting of a preset is a PlotSpec setting).

    presets(res)        {title: spec dict}: SPL on the axis, directivity (polar, map), maps of the SPL and of the
                        pressure at an instant on a plane (a cut through a 3D scene), the pressure field (rolling
                        phase), pressure and structure, the structure deformed (and revolved in 3D), displacement / velocity / acceleration at a point and along
                        the radiating surface, the impedance (Bode, Nyquist), impulse responses, spectra of a transient,
                        mode shapes … — those that apply
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from loudpy.plot.cache import MISSING, ResultCache
from loudpy.plot.catalog import fields, quantities
from loudpy.plot.where import default, dim_of, is_scene, kinds, places

if TYPE_CHECKING:
    from loudpy.results.results import Results
    from loudpy.results.sweep import SweepResults


def _candidates(res) -> list[tuple[str, dict]]:
    q = set(quantities(res))
    f = set(fields(res))
    kind = getattr(res, "kind", "")
    out: list[tuple[str, dict]] = []

    def place(k, field):
        try:
            return default(res, k, field) if k in kinds(res, field) else None
        except Exception:                                            # noqa: BLE001  (no such place here)
            return None

    pt_p, arc, plane = place("point", "p"), place("arc", "p"), place("plane", "p")
    if plane is not None and len(plane["origin"]) == 2:
        plane = None                                    # (2D: the field view draws the section itself, exactly)
    pt_u, on_u = place("point", "u"), place("on", "u")
    if "spl" in q and pt_p:
        out.append(("SPL on the axis", {"quantity": "spl", "where": pt_p, "view": "curve",
                                        "style": {"xscale": "log"}}))
    if "spl" in q and arc:
        out.append(("Directivity (polar)", {"quantity": "spl", "where": arc, "view": "polar", "axes": ["angle"],
                                            "style": {"mirror": True} if len(arc.get("center", [])) == 2 else {}}))
        out.append(("Directivity map", {"quantity": "spl", "where": arc, "view": "map",
                                        "style": {"mirror": True} if len(arc.get("center", [])) == 2 else {}}))
    if "spl" in q and plane:
        out.append(("SPL map on a plane", {"quantity": "spl", "where": plane, "view": "map"}))
    if "pressure" in q and plane and kind == "frequency":
        out.append(("Pressure on a plane (rolling phase)", {"quantity": "pressure", "where": plane, "view": "map",
                                                           "style": {"show": "instant"}}))
    if "p" in f and kind == "frequency" and is_scene(res):         # a scene in layers: any air (FE, room, cavity)
        out.append(("3D view: a cut, the surfaces, the drivers and walls",
                    {"quantity": "field", "field": "p", "view": "view3d"}))
    if "p" in f:
        whole = ("Pressure field", {"quantity": "field", "field": "p"})
        if plane and len(plane["origin"]) == 3:                    # (3D: the cut through the drivers first — the
            out += [("Pressure field, cut by a plane", {"quantity": "field", "field": "p", "where": plane}), whole]
        else:                                                      #  whole air's skin hides the speaker)
            out.append(whole)
        if kind == "frequency":
            out.append(("Pressure field (rolling phase)", {"quantity": "field", "field": "p",
                                                           "style": {"show": "instant"}}))
    if "p+u" in f and not is_scene(res):                             # (a scene's: the 3D view above)
        out.append(("Pressure and structure", {"quantity": "field", "field": "p+u",
                                               "style": {"show": "instant" if kind != "modes" else "real",
                                                         "deform": True}}))
    if "u" in f:
        title = "Mode shapes" if kind == "modes" else "Structure, deformed"
        out.append((title, {"quantity": "field", "field": "u", "style": {"deform": True}}))
        if dim_of(res) == 2:                                        # (the structure revolved, each mode its order m)
            out.append((f"{title} in 3D", {"quantity": "field", "field": "u", "style": {"revolve": 270.0}}))
        out.append((f"{title} with arrows", {"quantity": "field", "field": "u", "component": "vector",
                                             "style": {"deform": True}}))
    if "a" in f:
        out.append(("Acceleration field with arrows", {"quantity": "field", "field": "a", "component": "vector",
                                                       "style": {"deform": True}}))
    for name in ("displacement", "velocity", "acceleration"):
        if name in q and pt_u:
            out.append((f"{name.capitalize()} at a point", {"quantity": name, "where": pt_u, "component": "z",
                                                           **({"style": {"xscale": "log", "yscale": "log"}}
                                                              if kind == "frequency" else {})}))
    if "displacement" in q and on_u:
        surface = {**on_u, "kind": "on"}
        out.append(("Displacement along the radiating surface",
                    {"quantity": "displacement", "where": surface, "component": "z", "axes": ["s"],
                     "style": {"show": "real" if kind == "modes" else "abs"}}))
    if "impedance" in q:
        out.append(("Impedance (Bode)", {"quantity": "impedance", "view": "bode"}))
        out.append(("Impedance (Nyquist)", {"quantity": "impedance", "view": "nyquist"}))
        out.append(("Impedance, impulse response", {"quantity": "impedance", "transform": "impulse"}))
    log = {"xscale": "log", "yscale": "log", "show": "abs"}
    if "coil excursion" in q:                                         # (a scene: its first driver; on= another)
        out.append(("Coil excursion", {"quantity": "coil excursion", "view": "curve", "style": dict(log)}))
    if "coil current" in q:
        out.append(("Coil current", {"quantity": "coil current", "view": "curve", "style": dict(log)}))
    if "volume velocity" in q:                                        # (the drivers, the walls, a panel)
        out.append(("Volume velocity", {"quantity": "volume velocity", "view": "curve", "style": dict(log)}))
        sources = places(res, "source")
        if "walls" in sources:                                        # (all together: a curve each)
            out.append(("Wall motion: volume velocity", {"quantity": "volume velocity", "view": "curve",
                                                         "where": {"kind": "on", "name": sources},
                                                         "axes": ["f", "part"], "style": dict(log)}))
    if "wall displacement" in q:
        out.append(("Wall motion: RMS displacement", {"quantity": "wall displacement", "view": "curve",
                                                      "where": {"kind": "on", "name": places(res, "panel")},
                                                      "axes": ["f", "part"], "style": dict(log)}))
    if "input impedance" in q:                                        # (a circuit: its amplifier's load …)
        out.append(("Input impedance", {"quantity": "input impedance", "view": "curve", "style": dict(log)}))
    for name, title in (("node voltage", "Node voltage"), ("part current", "Part current"), ("transfer", "Transfer")):
        if name in q:                                                 # (… a node, a part: the control)
            out.append((title, {"quantity": name, "view": "curve", "style": {"xscale": "log", "show": "abs"}}))
    if "pressure" in q and pt_p and kind == "frequency":
        out.append(("Impulse response on the axis", {"quantity": "pressure", "where": pt_p, "transform": "impulse"}))
    if kind == "time" and "displacement" in q and pt_u:
        out.append(("Spectrum at a point", {"quantity": "displacement", "where": pt_u, "component": "z",
                                            "transform": "spectrum", "style": {"show": "db", "xscale": "log"}}))
    if "u" in f and not is_scene(res) and dim_of(res) == 2:
        out.append(("Structure revolved (3D)", {"quantity": "field", "field": "u",       # (seen in 3D, deformed)
                                                "style": {"revolve": 270.0, "deform": True}}))
    if "mode table" in q:
        out.append(("Mode table", {"quantity": "mode table"}))
    if "thiele-small" in q:
        out.append(("Thiele–Small parameters", {"quantity": "thiele-small"}))
    if "probe signal" in q:
        out.append(("Signals at the probes", {"quantity": "probe signal"}))
    return out


_KEPT = ResultCache(32)                                               # once per result (weak: results not kept)


def presets(res: Results | SweepResults) -> dict[str, dict]:
    """The ready-made plots that resolve on these results (module docstring): {title: spec dict}. Computed once per
    result (a plane's map is offered from what the results hold, not evaluated here)."""
    from loudpy.plot.spec import PlotSpec
    from loudpy.results.sweep import SweepResults
    hit = _KEPT.get(res)
    if hit is not MISSING:
        return dict(hit)
    run = res.results[0] if isinstance(res, SweepResults) and len(res) else res
    out = {}
    for title, spec in _candidates(run):
        if (spec.get("where") or {}).get("kind") != "plane":
            try:
                PlotSpec.from_dict(spec).resolve(res)
            except Exception:                                        # noqa: BLE001  (not for these results)
                continue
        out[title] = {**spec, "name": title}
    return dict(_KEPT.put(res, out))


__all__ = ["presets"]
