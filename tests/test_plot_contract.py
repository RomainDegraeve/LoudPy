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
        u = np.asarray(surf.point_data["|u| [m]"]).reshape(-1, 73)          # (rows: boundary nodes; columns: θ)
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
