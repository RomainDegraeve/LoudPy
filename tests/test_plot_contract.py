"""
The plotting contract: on results of every kind (modes with several azimuthal orders, a coupled frequency response
driven by a voltage, a transient, a parametric sweep, a 3D scene), every spec that lp.plot.spec.every_spec offers —
each quantity at each kind of place, each transform, component, show and view, each field with each component, show
and deform — resolves, is shown and is exported; one of each view is drawn; and nothing fails silently: real and
imaginary parts differ for complex values, the phase of an instant moves it, a deformed field moves, the values are
not all NaN. A program that offers only what options() / every_spec() say therefore offers nothing that fails.
"""
import collections
from pathlib import Path

import matplotlib
import numpy as np
import pytest

import loudpy as lp
from loudpy.plot import display
from loudpy.plot.spec import PlotSpec, every_spec, options
from support import current_api as api

matplotlib.use("Agg")
FREQS = [150.0, 400.0, 900.0, 1600.0]


class _Kinds(dict):
    """Results of each kind, small — each made on first use (a parallel run spreads this file's parametrized tests
    over its workers, conftest.SPREAD: a worker makes only those its tests read)."""

    def __init__(self, mesh_dir: Path, folder: Path) -> None:
        super().__init__()
        self.mesh_dir, self.folder = mesh_dir, folder

    def __missing__(self, name: str) -> object:
        self[name] = res = getattr(self, f"_{name}")()
        return res

    def _voltage(self) -> lp.Results:
        fsi = api._meshed(api.speaker_model(acoustic=True), self.mesh_dir, api._speaker_tag(1e-3, True, False))
        return lp.FrequencyResponse(fsi, drive=lp.Voltage(2.83, Re=8.0, Le=4e-4, Bl=7.0)).solve(FREQS)

    def _modes(self) -> lp.Results:
        meca = api._meshed(api.speaker_model(), self.mesh_dir, api._speaker_tag(1e-3, False, False))
        return lp.Modes(meca).solve(f_max=2500.0, f_min=20.0, orders=[0, 1], n_per_shift=8)

    def _time(self) -> lp.Results:
        return api.speaker_transient(self.mesh_dir, n_steps=40)[1].solve(n_steps=40)

    def _sweep(self) -> lp.Results:
        from test_parameters import plate_model
        plate = plate_model()
        plate.mesh(self.folder / "plate.msh")
        return lp.Sweep(lp.Modes(plate), "E", [1.9e11, 2.1e11]).solve(f_max=2000.0, f_min=10.0, n_per_shift=6)

    def _circuit(self) -> lp.Results:
        from loudpy.circuit import Coil, Inductor, Semi, Source
        return self["voltage"].redrive(lp.Circuit(Source("amp", "a", U=2.83), Inductor("L", "a", "c", 5e-4),
                                                  Coil("vc", "c", "0", Semi(Re=8.0, Bl=7.0, Le=4e-4))))


@pytest.fixture(scope="module")
def kinds(mesh_dir, tmp_path_factory):
    """Results of each kind, small, made on first use (_Kinds)."""
    return _Kinds(mesh_dir, tmp_path_factory.mktemp("contract"))


def _check(res, spec, seen, tmp_path):
    """Resolve, show and export one spec; the silent failures of its kind."""
    out = PlotSpec.from_dict(spec).resolve(res)
    shown = out.shown()
    v = np.asarray(shown.values)
    assert v.dtype.kind != "c" or (display.is_field(shown) and out.component == "vector"), spec
    if v.size and v.dtype.kind in "fc":
        assert np.isfinite(v).any() or (spec.get("where") or {}).get("kind") == "plane", f"all NaN: {spec}"
    key = (spec["quantity"], (spec.get("where") or {}).get("kind"), out.view, spec.get("component"),
           spec.get("transform", ""))
    if key not in seen:                                              # one export of each data / place / view
        seen.add(key)
        path = tmp_path / f"x{len(seen)}{'.vtu' if display.is_field(shown) else '.csv'}"
        (shown if not display.is_field(shown) or shown.values.ndim == 1 else out.data).export(path)
        assert path.exists() and path.stat().st_size > 0
    return out


def _same(a, b) -> bool:
    """Equal to round-off, relative to their size (both zero: not compared — u_r on the axis, u_θ of order 0)."""
    a, b = np.nan_to_num(np.asarray(a.values, float)), np.nan_to_num(np.asarray(b.values, float))
    scale = max(np.abs(a).max(initial=0.0), np.abs(b).max(initial=0.0))
    return scale > 0 and np.allclose(a, b, rtol=1e-9, atol=1e-9 * scale)


def _silent(res, spec):
    """Real ≠ imaginary, an instant moves with its phase, a deformed field moves."""
    st = spec.get("style", {})
    out = PlotSpec.from_dict(spec).resolve(res)
    if st.get("show") == "imag":
        real = PlotSpec.from_dict({**spec, "style": {**st, "show": "real"}}).resolve(res).shown()
        assert not _same(real, out.shown()), f"real and imaginary parts draw the same: {spec}"
    if st.get("show") == "instant":
        later = PlotSpec.from_dict({**spec, "at": {**spec.get("at", {}), "phase": 90.0}}).resolve(res).shown()
        assert not _same(later, out.shown()), f"the phase does not move the instant: {spec}"
    if st.get("deform"):
        if getattr(res, "kind", "") == "time":                        # (a transient starts at rest: a later step)
            out = PlotSpec.from_dict({**spec, "at": {"t": {"index": len(res) - 1}}}).resolve(res)
        rest = np.asarray(out.deform.mesh.coords, float)
        assert np.abs(out.deformed_points() - rest).max() > 0, f"deform on, nothing moves: {spec}"


OFFERED = {                                                  # the quantities each kind of result must offer
    "voltage": {"spl", "pressure", "displacement", "velocity", "acceleration", "impedance", "field"},   # (4 f:
    # no Thiele–Small fit — tests/test_derived_values plots its table)
    "circuit": {"spl", "displacement", "impedance", "input impedance", "node voltage", "part current", "transfer",
                "field"},
    "modes": {"displacement", "mode table", "field"},
    "time": {"displacement", "velocity", "acceleration", "field"},
    "sweep": {"displacement", "mode table", "field"},
}


@pytest.mark.parametrize("name", [pytest.param("voltage", marks=pytest.mark.slow),
                                  pytest.param("circuit", marks=pytest.mark.slow), "modes", "time", "sweep"])
def test_every_offered_spec_works(kinds, name, tmp_path):
    """Every spec offered resolves, draws and exports — strict: an error while offering or evaluating a choice is
    raised (it left the choice out without a word: a broken quantity looked "not offered"), and the quantities each
    kind of result must offer are there."""
    from loudpy.plot.catalog import quantities, strict
    res = kinds[name]
    run = res.results[0] if getattr(res, "is_sweep", False) else res
    with strict():
        missing = OFFERED[name] - set(quantities(run))
        assert not missing, f"{name}: {sorted(missing)} not offered"
        specs = list(every_spec(res))
    assert len(specs) > 30, f"{name}: only {len(specs)} specs offered"
    failed, seen, views = [], set(), {}
    for spec in specs:
        try:
            out = _check(res, spec, seen, tmp_path)
            _silent(res, spec)
            sh = spec.get("style", {}).get("show")
            views.setdefault((out.view, spec.get("component"), spec.get("transform", ""), spec.get("field"),
                              (spec.get("where") or {}).get("kind"), sh if sh in ("phase", "instant", "spl") else "",
                              bool(spec.get("style", {}).get("deform"))), spec)
        except Exception as e:                                       # noqa: BLE001  (collected, all said at once)
            failed.append(f"{type(e).__name__}: {str(e)[:200]} — {spec}")
    assert not failed, f"{len(failed)} of {len(specs)} offered specs fail on {name}:\n" + "\n".join(failed[:30])
    import matplotlib.pyplot as plt
    drawn = []
    for spec in views.values():          # each view × component × transform × field × place × show kind drawn
        try:
            PlotSpec.from_dict(spec).resolve(res).plot()
        except Exception as e:                                       # noqa: BLE001
            drawn.append(f"{type(e).__name__}: {str(e)[:200]} — {spec}")
        plt.close("all")
    assert not drawn, f"{len(drawn)} of {len(views)} kinds of plot fail to draw on {name}:\n" + "\n".join(drawn[:20])


def test_what_is_offered_follows_the_data(kinds):
    """The choices are read from the data: a transient offers its spectrum and v, a of its displacement field; a
    frequency response its impulse response, the impedance, Bode and Nyquist; modes neither; a plane is a map;
    the displacement's components, its magnitude and the vector; a pressure SPL, a displacement no SPL."""
    t, v, m = kinds["time"], kinds["voltage"], kinds["modes"]
    assert options(t, {"quantity": "displacement"})["transform"] == ["", "spectrum"]
    assert {"v", "a"} <= set(options(t, {"quantity": "field"})["field"])
    o = options(v, {"quantity": "pressure", "where": lp.plot.where.default(v, "point", "p")})
    assert o["transform"] == ["", "impulse"] and "spl" in o["show"] and {"bode", "nyquist"} <= set(o["view"])
    assert "impedance" in options(v, {})["quantity"]
    od = options(v, {"quantity": "displacement", "where": lp.plot.where.default(v, "point", "u")})
    assert od["component"] == ["r", "z", "magnitude", "vector"] and "spl" not in od["show"]
    assert options(m, {"quantity": "displacement"})["transform"] == [""]
    plane = lp.plot.where.default(v, "plane", "p")
    op = options(v, {"quantity": "spl", "where": plane})
    assert "map" in op["view"] and set(op["axes"]) >= {"r", "z"}
    assert "on" in options(v, {"quantity": "displacement"})["where"]
    regions_p = options(v, {"quantity": "pressure", "where": {"kind": "on", "name": "x"}}).get("places", [])
    assert "cone" not in regions_p                                   # a solid region is not offered for a pressure


def test_spectrum_and_impulse_response(kinds):
    """The spectrum of a transient's displacement peaks at its drive frequency; the impulse response of a
    frequency response comes back to it by FFT on the computed band."""
    t = kinds["time"]
    w = lp.plot.where.default(t, "point", "u")
    out = PlotSpec(quantity="displacement", where=w, component="z", transform="spectrum").resolve(t)
    assert out.data.dims == ("f",) and np.iscomplexobj(out.data.values)
    v = kinds["voltage"]
    imp = PlotSpec(quantity="impedance", transform="impulse").resolve(v)
    assert imp.data.dims == ("t",) and np.isrealobj(imp.data.values)
    plane = PlotSpec(quantity="pressure", where=lp.plot.where.default(v, "plane", "p"), transform="impulse",
                     view="map").resolve(v)
    assert set(plane.data.dims) == {"r", "z"} and [c.dim for c in plane.controls] == ["t"]


@pytest.mark.slow
@pytest.mark.parametrize("air", ["cavity", "room"])
def test_every_offered_spec_works_on_a_scene(air, mesh_dir, cache_dir, tmp_path):
    """A 3D scene (a driver in a box: cavity modes, no stored pressure field; or the box in a room): pressure and SPL
    at points, along a line, on an arc and on planes; its cavity pressure field."""
    from test_scene import FRONT, REAR, H, W, box_cabinet
    api.driver_modes(mesh_dir, cache_dir)
    driver = lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1, 2], f_max=5000.0,
                                  geometry=api.SPEAKER_GEO, rear=REAR, front=FRONT)
    scene = lp.Scene(box_cabinet if air == "cavity" else lp.cabinets.Box(W, H, api.BOX[2]),
                     [driver.place("main", at=(W / 2, H / 2))])
    scene.cavity(f_max=3000.0, eta=0.02, file="box_one_driver.msh", cache_modes=False)
    freqs = FREQS
    if air == "room":                                                 # (its own mesh folder: not the committed ones)
        scene.cavity(mesh_size=(0.012, 0.03), f_max=1500.0, eta=0.02, cache_modes=False)        # (coarse: light)
        scene.room(lp.rooms.Box(3.0, 2.5, 4.0, at=(-1.4, -3.0), walls={"default": lp.Absorption(0.1)}), f_max=150.0)
        scene.mesh(tmp_path / "meshes")
        freqs = [40.0, 90.0, 150.0]
    else:
        scene.mesh(mesh_dir, reuse="always")
    res = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve(freqs)
    q = options(res, {})["quantity"]
    assert {"spl", "pressure", "field"} <= set(q)
    assert "plane" in options(res, {"quantity": "spl"})["where"]
    specs = list(every_spec(res))
    failed, seen = [], set()
    kinds_ = collections.Counter()
    for spec in specs:
        try:
            _check(res, spec, seen, tmp_path)
            kinds_[(spec.get("where") or {}).get("kind")] += 1
        except Exception as e:                                       # noqa: BLE001
            failed.append(f"{type(e).__name__}: {str(e)[:200]} — {spec}")
    assert not failed, f"{len(failed)} of {len(specs)} offered specs fail on the scene:\n" + "\n".join(failed[:30])
    assert kinds_["plane"] > 0
    # the rigid-wall modes of its air (lp.Modes(scene, physics="acoustic")): each air's pressure, cut and table
    modes = lp.Modes(scene, physics="acoustic").solve(f_max=freqs[-1] if air == "room" else 800.0)
    assert [b.label for b in modes.blocks] == (["cavity", "room"] if air == "room" else ["cavity"])
    assert {"Mode table", "Pressure field", "Pressure field, cut by a plane"} <= set(lp.plot.presets(modes))
    specs = list(every_spec(modes))
    for spec in specs:
        try:
            _check(modes, spec, seen, tmp_path)
        except Exception as e:                                       # noqa: BLE001
            failed.append(f"{type(e).__name__}: {str(e)[:200]} — {spec}")
    assert not failed, f"{len(failed)} of {len(specs)} offered specs fail on its air's modes:\n" + "\n".join(failed)
    if air == "room":                                                 # its ready-made plots draw
        import matplotlib.pyplot as plt
        point = lp.plot.presets(res)["SPL on the axis"]["where"]["point"]
        assert point[2] > 0.5                                         # in the room, in front of the driver
        for spec in lp.plot.presets(res).values():
            PlotSpec.from_dict(spec).resolve(res).plot()
            plt.close("all")


def test_pressure_and_structure_together(kinds, tmp_path):
    """Field "p+u": the pressure in the air, the structure on top deformed and coloured by |u|; drawn and saved."""
    v = kinds["voltage"]
    assert "p+u" in options(v, {"quantity": "field"})["field"]
    out = PlotSpec(quantity="field", field="p+u", style={"show": "instant", "deform": True}).resolve(v)
    assert out.data.name == "p" and out.structure.name == "u" and out.deform is out.structure
    assert [c.dim for c in out.controls] == ["f", "phase"]
    paths = lp.plot.save_plots(v, [{"quantity": "field", "field": "p+u", "style": {"deform": True}, "name": "pu"},
                                   {"quantity": "nonsense"}], tmp_path)
    assert [p.name for p in paths] == ["pu.png"]                      # (the bad one said and skipped)


def test_plots_kept_with_a_study(tmp_path):
    """A study's plots are kept in the document (checked) and drawn by its generated script."""
    model = api.speaker_model(acoustic=True)
    plots = [{"quantity": "spl", "where": {"kind": "point", "point": [0.0, 0.1]}, "name": "spl_axis"},
             {"quantity": "field", "field": "p+u", "name": "field"}]
    doc = lp.Document.of(model, [{"name": "fr", "type": "FrequencyResponse",
                                  "params": {"drive": {"type": "Force", "params": {"amplitude": 1.0}},
                                             "freqs": [200.0, 400.0]}, "plots": plots}], name="spk", folder=tmp_path)
    assert doc.check() == []
    assert lp.Document.from_dict(doc.to_dict()).studies[0]["plots"] == plots           # saved and read back
    script = doc.to_script()
    assert "lp.plot.save_plots(" in script and "'spl_axis'" in script and "HERE / 'plots' / 'fr'" in script
    compile(script, "spk.py", "exec")
    doc.studies[0]["plots"].append({"quantity": "spl", "nonsense": 1})
    assert any("study 'fr', plot 2" in m for m in doc.check())


def test_presets_resolve_and_draw(kinds, tmp_path):
    """The ready-made plots of each kind of result resolve and draw (lp.plot.presets offers only those)."""
    import matplotlib.pyplot as plt
    expect = {"voltage": {"SPL on the axis", "Directivity (polar)", "Pressure and structure", "Impedance (Bode)",
                          "Impulse response on the axis", "Pressure field (rolling phase)"},
              "circuit": {"SPL on the axis", "Impedance (Bode)", "Input impedance", "Node voltage", "Part current",
                          "Transfer"},
              "modes": {"Mode shapes", "Mode shapes in 3D", "Displacement along the radiating surface"},
              "time": {"Spectrum at a point", "Velocity at a point", "Acceleration field with arrows"},
              "sweep": {"Mode shapes"}}
    for name, res in kinds.items():
        p = lp.plot.presets(res)
        assert expect[name] <= set(p), (name, sorted(p))
        assert name == "scene" or not any("on a plane" in t for t in p)   # (2D: the field view, not a sampled map)
        for spec in p.values():
            PlotSpec.from_dict(spec).resolve(res).plot()
            plt.close("all")


def test_modes_of_one_order_revolved_in_3d(kinds, tmp_path):
    """Modes of several azimuthal orders: the slider says each mode's order, style "order" keeps one order's modes,
    style "revolve" draws the structure revolved with the mode's own order — an m = 1 mode varies around the axis
    (cos θ), an m = 0 mode does not; a revolve or an order that does not apply is refused."""
    from loudpy.plot.view3d import revolved_view
    m = kinds["modes"]
    o = options(m, {"quantity": "field", "field": "u"})
    assert o["orders"] == [0, 1] and o["revolve"] is True
    every = PlotSpec(quantity="field", field="u").resolve(m).controls[0]
    assert len(every.values) == len(m) and every.text(0).endswith("m = 0")
    one = PlotSpec(quantity="field", field="u", style={"order": 1}).resolve(m)
    assert len(one.controls[0].values) == len(m.order(1)) and all(t.endswith("m = 1") for t in
                                                                     one.controls[0].to_dict()["texts"])
    spread = {}
    for order in (0, 1):
        out = PlotSpec(quantity="field", field="u", style={"order": order, "revolve": 360.0}).resolve(m)
        assert out.deform is not None and out.deform.meta["order"] == order
        surf = revolved_view(out).items[0][0]
        u = np.asarray(surf.point_data["shown"]).reshape(-1, 73)            # (rows: boundary nodes; columns: θ)
        spread[order] = float(np.max(np.std(u, axis=1)) / np.max(u))
    assert spread[0] < 1e-9 and spread[1] > 0.1, spread
    path = tmp_path / "revolved.png"
    out.plot().figure.savefig(path)
    assert path.stat().st_size > 0
    for bad in ({"revolve": 400.0}, {"order": 5}):
        with pytest.raises(lp.errors.ResultsError):
            PlotSpec(quantity="field", field="u", style=bad).resolve(m)
    with pytest.raises(lp.errors.ResultsError, match="revolve"):
        PlotSpec(quantity="field", field="p", style={"revolve": 90.0}).resolve(kinds["voltage"])


def test_a_frame_at_any_phase_is_the_spec_resolved_there(kinds):
    """A player's frames (Resolved.frames, loudpy.plot.frames): the points and values of a field drawn at one instant,
    computed for any phase from the complex amplitudes kept once, are what resolving the spec at that phase draws —
    the deformed shape and the values, a component or the magnitude — in a colour range kept over the period."""
    v = kinds["voltage"]
    for comp in ("r", "magnitude"):
        spec = PlotSpec(quantity="field", field="u", component=comp, style={"show": "instant", "deform": True})
        frames = spec.resolve(v).frames()
        assert frames is not None and frames.moves is not None
        lo, hi = frames.clim
        for phase in (0.0, 37.0, 200.0):
            spec.at["phase"] = phase
            out = spec.resolve(v)
            points, values = frames.at(phase)
            assert np.allclose(points[:, :2], out.deformed_points(), atol=1e-12)
            assert np.allclose(values, np.asarray(out.shown().values, float), atol=1e-12 * max(abs(hi), 1.0))
            assert lo <= float(np.min(values)) + 1e-12 and float(np.max(values)) <= hi + 1e-12
        assert (lo, hi) == ((0.0, hi) if comp == "magnitude" else (-hi, hi))
    assert PlotSpec(quantity="field", field="u", style={"show": "abs"}).resolve(v).frames() is None
    assert PlotSpec(quantity="field", field="p", style={"show": "instant"}).resolve(v).control("phase").every == 15


def test_a_revolved_shape_at_any_phase_with_its_outline(kinds):
    """A 2D displacement revolved in 3D (view3d.revolved_layers): coloured by the component and show asked, its frame
    at any phase is the spec resolved there; its outline circles the meridian's corners and draws the cut faces;
    component "vector" adds arrows."""
    from loudpy.plot.view3d import revolved_layers
    v = kinds["voltage"]
    spec = PlotSpec(quantity="field", field="u", component="z", style={"show": "instant", "revolve": 270.0})
    layers = revolved_layers(spec.resolve(v))
    assert layers.cmap == lp.plot.style.DIVERGING and layers.clim[0] == -layers.clim[1]
    for phase in (0.0, 123.0):
        spec.at["phase"] = phase
        now = revolved_layers(spec.resolve(v))
        points, values = layers.frames.at(phase)
        assert np.allclose(points, now.surface.points, atol=1e-12)
        assert np.allclose(values, now.surface["shown"], atol=1e-12 * layers.clim[1])
        assert np.allclose(now.outline.points, now.surface.points)               # (the outline moves with it)
    rings = revolved_layers(PlotSpec(quantity="field", field="u", style={"revolve": 360.0}).resolve(v)).outline
    cut = layers.outline
    assert 0 < rings.n_cells < cut.n_cells                              # (270°: the cut faces' outline too)
    shows = {sh: revolved_layers(PlotSpec(quantity="field", field="u", component="r",
                                          style={"show": sh, "revolve": 90.0}).resolve(v)).surface["shown"]
             for sh in ("abs", "real", "imag")}
    assert np.min(shows["abs"]) >= 0 and np.min(shows["real"]) < 0 and not np.allclose(shows["real"], shows["imag"])
    arrows = revolved_layers(PlotSpec(quantity="field", field="u", component="vector",
                                      style={"revolve": 90.0}).resolve(v))
    assert arrows.arrows is not None and arrows.arrow_glyphs().n_points > 0


def test_the_structure_of_a_p_u_has_its_own_colours(kinds):
    """A pressure with its structure on top (field "p+u"): the structure is coloured as its own options say
    (structure_component, structure_show), "instant" gives a phase control even with the pressure's SPL, its frames
    are the spec resolved there, and a choice that does not apply is refused with the choices."""
    v = kinds["voltage"]
    o = options(v, {"quantity": "field", "field": "p+u"})
    assert "r" in o["structure_component"] and "instant" in o["structure_show"]
    spec = PlotSpec(quantity="field", field="p+u", style={"deform": True, "structure_show": "instant",
                                                          "structure_component": "z"})
    out = spec.resolve(v)
    assert out.control("phase") is not None and out.instant
    frames = out.structure_frames()
    for phase in (0.0, 75.0):
        spec.at["phase"] = phase
        now = spec.resolve(v)
        points, values = frames.at(phase)
        assert np.allclose(points[:, :2], now.deformed_points(), atol=1e-12)
        assert np.allclose(values, now.structure_shown()[0], atol=1e-12 * frames.clim[1])
    both = PlotSpec(quantity="field", field="p+u", style={"show": "instant", "deform": True})
    pressure = both.resolve(v).frames()                              # (the air does not move with the structure)
    assert pressure.moves is None and len(pressure.base) == len(both.resolve(v).data.mesh.coords)
    both.at["phase"] = 140.0
    assert np.allclose(pressure.at(140.0)[1], both.resolve(v).shown().values, atol=1e-9 * pressure.clim[1])
    plain = PlotSpec(quantity="field", field="p+u").resolve(v)
    assert plain.control("phase") is None and plain.structure_frames() is None
    assert np.min(plain.structure_shown()[0]) >= 0                     # (default: the modulus of the magnitude)
    for bad in ({"structure_component": "vector"}, {"structure_show": "spl"}):
        with pytest.raises(lp.errors.ResultsError, match="structure_"):
            PlotSpec(quantity="field", field="p+u", style=bad).resolve(v)


def test_exports_of_any_data_and_field(kinds, tmp_path):
    """An export spec written whole (every entry and point) or as a field (one entry, every entry: v computed);
    save_plots writes a study's exports in their own folder."""
    v = kinds["voltage"]
    w = lp.plot.where.default(v, "line", "p")
    path = lp.plot.export_spec(v, {"quantity": "pressure", "where": w, "export": {"format": "CSV", "file": "line"}},
                               tmp_path)
    assert path.name == "line.csv" and len(np.loadtxt(path, delimiter=",", comments="#", dtype=str)) >= len(FREQS)
    one = lp.plot.export_spec(v, {"quantity": "field", "field": "u", "export": {"format": "VTU (ParaView)",
                                                                            "file": "u"}}, tmp_path)
    series = lp.plot.export_spec(v, {"quantity": "field", "field": "v", "export": {
        "format": "NumPy", "file": "v", "entries": "every entry"}}, tmp_path)
    back = lp.read_table(series)
    vz = next(c for c in back.sheets[0].columns if c.name.startswith("v_z"))
    np.testing.assert_allclose(vz.values[1], 2j * np.pi * FREQS[1] * v.field("u", index=1).values[:, 1], rtol=1e-6)
    assert one.suffix == ".pvd"                                       # (a field: a ParaView series, lp.ExportSpec)
    out = lp.plot.save_plots(v, [{"quantity": "spl", "where": lp.plot.where.default(v, "point", "p"), "name": "s"},
                                 {"quantity": "impedance", "name": "z", "export": {"format": "MAT", "file": "z"}}],
                             tmp_path / "plots", exports=tmp_path / "exports")
    assert sorted(p.relative_to(tmp_path).as_posix() for p in out) == ["exports/z.mat", "plots/s.png"]


def test_an_export_on_a_part_says_each_modes_frequency_and_loss(kinds, tmp_path):
    """Only what is chosen is written: a quantity on a named part (a boundary), reduced or along it; with modes,
    each mode's frequency, damping ratio and Q beside its values; layout "rows": a row per mode and node with its
    coordinates."""
    from scipy.io import loadmat
    modes = kinds["modes"]
    part = lp.plot.where.places(modes, "u")[0]

    def columns(path):
        return [ln for ln in Path(path).read_text().splitlines() if ln.startswith("#")][-1].lstrip("# ").split(",")
    mean = lp.plot.export_spec(modes, {"quantity": "displacement", "component": "z",
                                       "where": {"kind": "on", "name": part, "reduce": "mean"},
                                       "export": {"format": "CSV", "file": "mean"}}, tmp_path)
    assert columns(mean)[:4] == ["mode", "f [Hz]", "zeta", "Q"]
    table = np.loadtxt(mean, delimiter=",", comments="#")
    np.testing.assert_allclose(table[:, 1], modes.values)                 # each mode's frequency, its ζ
    np.testing.assert_allclose(table[:, 2], np.real(modes.extra("zeta")))
    rows = lp.plot.export_spec(modes, {"quantity": "displacement", "component": "z",
                                       "where": {"kind": "on", "name": part},
                                       "export": {"format": "CSV", "file": "rows", "layout": "rows"}}, tmp_path)
    head = columns(rows)
    assert head[:4] == ["mode", "f [Hz]", "zeta", "Q"] and {"r [m]", "z [m]"} <= set(head)
    mat = loadmat(lp.plot.export_spec(modes, {"quantity": "displacement", "component": "z",
                                             "where": {"kind": "on", "name": part, "reduce": "max"},
                                             "export": {"format": "MAT", "file": "m"}}, tmp_path))
    np.testing.assert_allclose(np.ravel(mat["f_Hz"]), modes.values)


@pytest.mark.child_python
def test_a_figure_with_its_script(kinds, tmp_path):
    """export_figure: a plot as a PDF and a script next to it that draws the same PDF again from the result file."""
    import os
    import subprocess
    import sys

    from loudpy.plot.spec import export_figure
    path = kinds["voltage"].save(tmp_path / "results" / "fr.h5")
    res = lp.load(path)
    for title, spec in lp.plot.presets(res).items():
        if title in ("SPL on the axis", "Directivity (polar)", "Impedance (Bode)"):
            pdf, script = export_figure(res, spec, tmp_path / "figures", title)
            assert pdf.read_bytes().startswith(b"%PDF") and "HERE / '../results/fr.h5'" in script.read_text()
            pdf.unlink()
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "MPLBACKEND": "Agg"}
            run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=300)
            assert run.returncode == 0, run.stderr
            assert pdf.read_bytes().startswith(b"%PDF")


def test_a_plain_label_keeps_tex_spacing_as_spaces():
    """Text drawn outside matplotlib (VTK colour bars, HTML) shows a label without its TeX: a thin space (\\, as in
    a real part's symbol "\\mathrm{Re}\\,u") is a space, not a comma ("Re,u")."""
    from loudpy.plot.style import plain_label
    from loudpy.results.quantities import Quantity
    q = Quantity("u", "Displacement", "u", "m").part("real")
    assert plain_label(q.axis_label()).endswith("Re u [m]")
    assert plain_label(r"$a\;b\!c\ d\quad e$") == "a bc d e"



def test_a_curves_title_says_where_its_sliders_stand(kinds):
    """The user's line curve of a mode: its title says the mode's frequency and azimuthal order m (Resolved.heading;
    the mode slider of data at places said like a field's: "684.2 Hz, m = 1"), not the phase of an instant."""
    modes = kinds["modes"]
    part = lp.plot.where.places(modes, "u")[0]
    out = PlotSpec(quantity="displacement", component="z", where={"kind": "on", "name": part}, axes=["s"],
                   at={"mode": 3}, style={"show": "instant"}).resolve(modes)
    from loudpy.plot.spec import mode_orders
    from loudpy.results.quantities import pretty
    c = out.control("mode")
    assert c.text() == f"{pretty(float(modes.values[3]), 'Hz')}, m = {mode_orders(modes)[3]}"
    assert out.heading() == f"{out.title} · mode: {c.text()}" and out.control("phase") is not None


@pytest.mark.parametrize("name", ["voltage", "modes", "time", "sweep"])
def test_the_views_told_without_evaluating_are_the_evaluated_ones(kinds, name):
    """views_of (what a form asks of its every choice: no field interpolated) says what options() says after
    evaluating — on every spec offered, and on a part reduced to one value."""
    import json

    from loudpy.plot.spec import views_of
    res = kinds[name]
    wrong, seen = [], set()
    for spec in every_spec(res):
        base = {k: v for k, v in spec.items() if k not in ("view", "axes", "style")}
        variants = [base]
        if (base.get("where") or {}).get("kind") == "on" and base.get("quantity") != "field":
            variants.append({**base, "where": {**base["where"], "reduce": "mean"}})
        for b in variants:
            key = json.dumps(b, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            told, evaluated = views_of(res, b), options(res, b).get("view", [])
            if told != evaluated:
                wrong.append(f"{b}: told {told}, evaluated {evaluated}")
    assert len(seen) > 10
    assert not wrong, f"{len(wrong)} of {len(seen)} specs:\n" + "\n".join(wrong[:20])


def test_a_plot_keeps_its_view_through_the_choices_offered(kinds):
    """options(…, keep_view=True): a polar offers only what keeps an angle (an arc; quantities at places), a Bode plot
    only complex values over f (no SPL, no magnitude, no impulse response); fit_view moves a spec where its view
    applies, and refuses when nothing does."""
    from loudpy.errors import ResultsError
    from loudpy.plot.spec import default_where, fit_view, views_of
    v = kinds["voltage"]
    polar = {"quantity": "pressure", "where": default_where(v, "arc", "p"), "view": "polar", "axes": ["angle"]}
    o = options(v, polar, keep_view=True)
    assert o["where"] == ["arc"]
    assert "impedance" not in o["quantity"] and {"spl", "pressure", "displacement"} <= set(o["quantity"])
    assert set(options(v, polar)["where"]) > {"arc"}                   # (without keep_view: every kind of place)
    bode = {"quantity": "displacement", "where": default_where(v, "point", "u"), "view": "bode"}
    o = options(v, bode, keep_view=True)
    assert "spl" not in o["quantity"] and "impedance" in o["quantity"]
    assert "magnitude" not in o["component"] and "vector" not in o["component"] and "z" in o["component"]
    assert o["transform"] == [""]
    moved = fit_view(v, {"quantity": "spl", "where": default_where(v, "point", "p"), "view": "polar"})
    assert moved["where"]["kind"] == "arc" and "polar" in views_of(v, moved)
    kept = {"quantity": "pressure", "where": default_where(v, "line", "p"), "view": "map"}
    assert fit_view(v, kept) == kept                                  # (applies: as it is)
    with pytest.raises(ResultsError, match="polar"):
        fit_view(v, {"quantity": "impedance", "view": "polar"})


def _pdf_pages(path) -> int:
    import re
    return len(re.findall(rb"/Type\s*/Page[^s]", Path(path).read_bytes()))


def test_a_pdf_of_every_mode_one_a_page_or_several(kinds, tmp_path):
    """PlotSpec.pages: a page per mode (or per frequency), or several a page in a grid; a control it has not is
    refused."""
    import math

    from loudpy.errors import ResultsError
    from loudpy.plot.spec import default_where
    m = kinds["modes"]
    shapes = PlotSpec(quantity="field", field="u", view="field")
    n = len(m.values)
    assert _pdf_pages(shapes.pages(m, "mode", tmp_path / "one.pdf")) == n
    assert _pdf_pages(shapes.pages(m, "mode", tmp_path / "four.pdf", per_page=4)) == math.ceil(n / 4)
    v = kinds["voltage"]
    polar = PlotSpec(quantity="spl", where=default_where(v, "arc", "p"), view="polar", axes=["angle"])
    assert _pdf_pages(polar.pages(v, "f", tmp_path / "polar.pdf", per_page=2)) == math.ceil(len(v.values) / 2)
    bode = PlotSpec(quantity="impedance", view="bode")
    with pytest.raises(ResultsError, match="no control"):
        bode.pages(v, "f", tmp_path / "bode.pdf")                      # (over f: no control of f)
    with pytest.raises(ResultsError, match="no control"):
        shapes.pages(m, "f", tmp_path / "x.pdf")


def test_a_pages_titles_say_where_they_stand_once_and_keep_to_their_column(kinds, tmp_path, monkeypatch):
    """The user's PDF of mode shapes, 6 a page: a field's title names its mode already ("Displacement, mode 0 (93.2 Hz,
    m = 0)"), its heading does not say it again ("· mode: 93.2 Hz, m = 0"); the titles of one row of the grid do not
    run into each other (they did: one line each, wider than their column)."""
    import contextlib
    import itertools

    from loudpy.plot import style
    pages = []

    class Kept:
        def savefig(self, fig):
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            pages.append([(ax.get_title(), ax.title.get_window_extent(r), ax.get_position().y0)
                          for ax in fig.axes if ax.get_title()])

    monkeypatch.setattr(style, "pdf_pages", lambda path: contextlib.nullcontext(Kept()))
    m = kinds["modes"]
    shapes = PlotSpec(quantity="field", field="u", view="field")
    out = shapes.resolve(m)
    assert out.control("mode").text() in out.title and out.heading() == out.title      # (said once)
    shapes.pages(m, "mode", tmp_path / "six.pdf", per_page=6)
    titles = [t for page in pages for t, _, _ in page]
    assert len(titles) == len(m.values) and all(t.count("Hz") == 1 for t in titles), titles[:3]
    for page in pages:
        for (_, a, ya), (_, b, yb) in itertools.pairwise(page):
            assert ya != yb or a.x1 <= b.x0, (a, b)                    # (side by side: apart)
    pages.clear()             # a curve along a line, 9 a page (46 characters a line): "Displacement at <its part>" over
    part = lp.plot.where.places(m, "u")[0]          # "mode: 116.2 Hz, m = 0" (each part fits), not cut inside one
    curve = PlotSpec(quantity="displacement", component="z", where={"kind": "on", "name": part}, axes=["s"])
    curve.pages(m, "mode", tmp_path / "curves.pdf", per_page=9)
    titles = [t for page in pages for t, _, _ in page]
    heads = [PlotSpec(**{**curve.__dict__, "at": {"mode": {"index": i}}}).resolve(m).heading()
             for i in range(len(titles))]
    assert all("\n" in t for t in titles) and [t.replace("\n", " · ") for t in titles] == heads, titles[:2]


def test_every_spec_lists_a_show_only_where_its_view_takes_one(kinds):
    """Bode and Nyquist draw their own parts (modulus and phase; real and imaginary): every_spec lists them once, not
    once per show they would ignore (a form offering only what applies could not reach those)."""
    from loudpy.plot.options import option
    specs = list(every_spec(kinds["voltage"]))
    assert {"bode", "nyquist"} <= {s["view"] for s in specs}
    ignored = [s for s in specs if s["view"] not in option("show").views and s["style"].get("show", "auto") != "auto"]
    assert not ignored, ignored[:3]
