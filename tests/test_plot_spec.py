"""
A plot as plain data (lp.plot.PlotSpec): resolved on results by slicing named dimensions, every dimension not plotted
a control (slider / choice), the same numbers as the results' own evaluation; JSON round trip; a harmonic field's
phase as a control; stepping a control as a player does.
"""
import json

import numpy as np
import pytest

import loudpy as lp
from loudpy.plot.spec import PHASES, PlotSpec, quantities
from support import current_api as api

FREQS = [200.0, 500.0, 1000.0]


@pytest.fixture(scope="module")
def fsi(mesh_dir):
    model = api._meshed(api.speaker_model(acoustic=True), mesh_dir, api._speaker_tag(1e-3, True, False))
    return lp.FrequencyResponse(model, drive=lp.Force(1.0)).solve(FREQS)


def test_quantities_offered(fsi):
    q = quantities(fsi)
    assert {"spl", "pressure", "displacement", "velocity", "field"} <= set(q) and "impedance" not in q


def test_a_curve_a_map_a_polar_and_their_controls(fsi):
    arc = {"kind": "arc", "radius": 0.1, "from": 0, "to": 90, "step": 10, "center": [0.0, 0.03]}
    full = fsi.spl(at=lp.Arc(0.1, np.arange(0, 91, 10.0), (0.0, 0.03)))
    out = PlotSpec(quantity="spl", where=arc).resolve(fsi)                       # default: over f, the angle a control
    assert out.view == "curve" and out.data.dims == ("f",) and [c.dim for c in out.controls] == ["angle"]
    np.testing.assert_array_equal(out.data.values, full.isel(angle=0).values)
    polar = PlotSpec(quantity="spl", where=arc, axes=["angle"], view="polar", at={"f": 480.0}).resolve(fsi)
    (c,) = polar.controls
    assert polar.view == "polar" and c.dim == "f" and c.index == 1 and c.text() == "500 Hz" and c.numeric
    np.testing.assert_array_equal(polar.data.values, full.isel(f=1).values)
    m = PlotSpec(quantity="spl", where=arc, view="map").resolve(fsi)
    assert m.view == "map" and m.data.dims == ("f", "angle") and m.controls == []
    line = PlotSpec(quantity="displacement", where={"kind": "line", "start": [0.0, 0.0], "end": [0.04, 0.0], "n": 5},
                    component="z", axes=["s"], at={"f": {"index": 2}}).resolve(fsi)
    np.testing.assert_array_equal(line.data.values, fsi.displacement(
        at=lp.Line((0.0, 0.0), (0.04, 0.0), 5), component="z").isel(f=2).values)
    assert line.control("f").index == 2


def test_spec_round_trip_and_step(fsi):
    spec = PlotSpec(quantity="spl", where={"kind": "point", "point": [0.0, 0.2]}, axes=["f"], name="on axis")
    back = PlotSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert back == spec and spec.to_dict() == {"quantity": "spl", "where": {"kind": "point", "point": [0.0, 0.2]},
                                               "axes": ["f"], "name": "on axis"}
    with pytest.raises(lp.errors.ResultsError, match="unknown keys"):
        PlotSpec.from_dict({"quantity": "spl", "colour": "red"})
    polar = PlotSpec(quantity="spl", where={"kind": "arc", "radius": 0.1, "center": [0.0, 0.03]}, axes=["angle"],
                     view="polar")
    nxt = polar.step(fsi, "f", +1)
    assert nxt.at["f"] == {"index": 1} and polar.at == {}
    assert polar.step(fsi, "f", -1).at["f"] == {"index": 2}                      # a player wraps round
    with pytest.raises(lp.errors.ResultsError, match="no control"):
        polar.step(fsi, "t")


def test_a_harmonic_field_at_a_phase(fsi):
    out = PlotSpec(quantity="field", field="u", component="vector", style={"show": "instant"},
                   at={"f": 1000.0, "phase": 90.0}).resolve(fsi)
    assert [c.dim for c in out.controls] == ["f", "phase"] and out.control("phase").values == list(PHASES)
    u = fsi.field("u", index=2)
    np.testing.assert_array_equal(out.data.values, u.values)                 # the amplitude, as evaluated
    np.testing.assert_allclose(out.shown().values, np.real(u.values * 1j), atol=1e-30)   # the instant at 90°
    real = PlotSpec(quantity="field", field="u", component="z", style={"show": "real"}).resolve(fsi)
    assert "phase" not in [c.dim for c in real.controls]                       # the real part: no phase
    np.testing.assert_allclose(real.shown().values, np.real(fsi.field("u", index=0).values[:, 1]))
    plain = PlotSpec(quantity="field", field="p", at={"f": {"index": 0}}).resolve(fsi)
    assert [c.dim for c in plain.controls] == ["f"] and plain.view == "field"
    np.testing.assert_array_equal(plain.data.values, fsi.field("p", index=0).values)


def test_a_half_polar_has_its_title_above_the_half_it_draws(fsi):
    """matplotlib centres half a circle in the square of its axes: the title goes just above the half drawn and its
    angle labels (it stood above the square, an empty quarter of it below) — a title the style names too."""
    import matplotlib.pyplot as plt

    from loudpy.plot.spec import figure_of
    spec = {"quantity": "spl", "view": "polar", "axes": ["angle"], "style": {"mirror": True}, "at": {"f": 500.0},
            "where": {"kind": "arc", "radius": 0.08, "from": 0.0, "to": 90.0, "step": 15.0}}
    for style, title in (({}, "Sound pressure level"), ({"title": "named"}, "named")):
        fig = figure_of(PlotSpec.from_dict({**spec, "style": {**spec["style"], **style}}).resolve(fsi))
        ax = fig.axes[0]
        fig.canvas.draw()
        labels = max(t.get_window_extent().y1 for t in ax.xaxis.get_ticklabels() if t.get_text())
        gap = ax.title.get_window_extent().y0 - labels
        assert ax.title.get_text().startswith(title) and ax.title.get_position()[1] == pytest.approx(0.75)
        assert 0 < gap < 0.08 * ax.bbox.height                    # (above the labels, not a quarter of the square)
        plt.close(fig)


def test_a_curve_at_an_instant_keeps_its_range_over_the_period(fsi):
    """A curve shown at one instant (show "instant") is drawn between ± its largest modulus (+5 %) at every phase:
    played, the curve moves, not its axis (it used to fit each instant, the motion then hidden)."""
    import matplotlib.pyplot as plt

    from loudpy.plot.spec import figure_of
    spec = {"quantity": "displacement", "view": "curve", "axes": ["s"], "style": {"show": "instant"},
            "where": {"kind": "on", "name": "interface_acou_meca_front"}}
    limits = []
    for phase in (0.0, 60.0, 150.0):
        r = PlotSpec.from_dict({**spec, "at": {"f": 500.0, "phase": phase}}).resolve(fsi)
        fig = figure_of(r)
        limits.append(fig.axes[0].get_ylim())
        plt.close(fig)
    top = 1.05 * float(np.max(np.abs(np.asarray(PlotSpec.from_dict({**spec, "style": {"show": "abs"},
                                                                    "at": {"f": 500.0}}).resolve(fsi).shown().values))))
    np.testing.assert_allclose(limits, [(-top, top)] * 3, rtol=1e-9)
    fixed = PlotSpec.from_dict({**spec, "style": {"show": "instant", "ymin": -1.0, "ymax": 2.0}}).resolve(fsi)
    fig = figure_of(fixed)
    assert fig.axes[0].get_ylim() == (-1.0, 2.0)                             # (a range set: kept)
    plt.close(fig)


def test_a_pressure_and_structure_field_framed_inside_its_air():
    """A p+u drawn in 2D is framed on the structure (twice its size around it: in a room, the driver), never beyond
    the air: a domain smaller than that frame is drawn whole, without an empty band around it (a tweeter in a
    10 cm half-space used to be drawn in a 33 cm window)."""
    from types import SimpleNamespace

    from loudpy.plot.draw import _framed_on

    def mesh(*corners):
        return SimpleNamespace(mesh=SimpleNamespace(coords=np.array([[x, z, 0.0] for x, z in corners])))
    tweeter = mesh((0.0, -0.055), (0.045, 0.005))                     # S = 0.06 m
    small = mesh((0.0, -0.1), (0.1, 0.101), (0.0, 0.101))
    assert _framed_on(tweeter, small, mirror=True) == ((-0.1, 0.1), (-0.1, 0.101))
    assert _framed_on(tweeter, small, mirror=False) == ((0.0, 0.1), (-0.1, 0.101))
    room = mesh((0.0, -5.0), (10.0, 5.0))                            # a room: framed on the driver
    (x0, x1), (z0, z1) = _framed_on(tweeter, room, mirror=True)
    np.testing.assert_allclose([x0, x1, z0, z1], [-0.165, 0.165, -0.175, 0.185])


def test_refusals(fsi):
    with pytest.raises(lp.errors.ResultsError, match="no quantity"):
        PlotSpec(quantity="loudness").resolve(fsi)
    with pytest.raises(lp.errors.ResultsError, match="do not offer 'impedance'"):
        PlotSpec(quantity="impedance").resolve(fsi)
    with pytest.raises(lp.errors.ResultsError, match="where is it evaluated"):
        PlotSpec(quantity="spl").resolve(fsi)
    with pytest.raises(lp.errors.ResultsError, match="axes"):
        PlotSpec(quantity="spl", where={"kind": "point", "point": [0, 0.2]}, axes=["angle"]).resolve(fsi)


def test_plots_kept_in_the_document(tmp_path, mesh_dir):
    model = api._meshed(api.speaker_model(acoustic=True), mesh_dir, api._speaker_tag(1e-3, True, False))
    spec = PlotSpec(quantity="spl", where={"kind": "point", "point": [0.0, 0.2]}, name="on axis").to_dict()
    doc = lp.Document.of(model, [], name="spk", folder=tmp_path)
    assert doc.plots == [] and "plots" not in doc.to_dict()
    ws = lp.Workspace(doc, tmp_path)
    ws.insert("plots", {**spec, "result": "fr_1"})
    assert doc.get("plots/0/name") == "on axis" and doc.check() == []
    back = lp.Document.load(doc.save(tmp_path / "spk.loudpy.json"))
    assert back.plots == [{**spec, "result": "fr_1"}]
    ws.undo()
    assert doc.plots == []
    doc.plots.append({"quantity": "spl", "colour": "red"})
    assert any("unknown keys" in m for m in doc.check()) and doc.problems()[0][0] == "plots/0"


def test_any_control_played_into_an_animation(fsi, tmp_path):
    polar = PlotSpec(quantity="spl", where={"kind": "arc", "radius": 0.1, "to": 90, "step": 10,
                                            "center": [0.0, 0.03]}, axes=["angle"], view="polar")
    gif = polar.animate(fsi, "f", tmp_path / "polar.gif", fps=4)
    from PIL import Image
    with Image.open(gif) as im:
        assert im.n_frames == len(FREQS)
    field = PlotSpec(quantity="field", field="u", style={"show": "instant"}, at={"f": 500.0})
    mp4 = field.animate(fsi, "phase", tmp_path / "phase.mp4", fps=12)
    assert mp4.stat().st_size > 1000
    with pytest.raises(lp.errors.ResultsError, match="no control 'run'"):
        polar.animate(fsi, "run", tmp_path / "x.gif")
    balloon = PlotSpec(quantity="spl", where=polar.where, axes=["angle"], view="balloon")   # (3D axes: it refused)
    with Image.open(balloon.animate(fsi, "f", tmp_path / "balloon.gif", fps=4)) as im:
        assert im.n_frames == len(FREQS)
