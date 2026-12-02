"""
The export contract (lp.ExportSpec): on results of every kind (a coupled frequency response driven by a voltage,
modes of two azimuthal orders, a transient, a parametric sweep), every export lp.exports.every_export offers —
each quantity at each kind of place, every field at every entry, two items on two places, one split per entry —
is written, read back to the same numbers (lp.read_table), and holds what a plot of the same data shows at each
entry; the entries chosen are the computed ones only; what an item cannot be on a place is said, not written; an
export saved before ExportSpec is read as one.
"""
from pathlib import Path

import numpy as np
import pytest

import loudpy as lp
from loudpy.exports import every_export, options, preview
from loudpy.plot.spec import PlotSpec
from loudpy.plot.where import places
from support import current_api as api

FREQS = [150.0, 400.0, 900.0, 1600.0]


@pytest.fixture(scope="module")
def kinds(mesh_dir, tmp_path_factory):
    """Results of each kind, small."""
    folder = tmp_path_factory.mktemp("exports")
    fsi = api._meshed(api.speaker_model(acoustic=True), mesh_dir, api._speaker_tag(1e-3, True, False))
    voltage = lp.FrequencyResponse(fsi, drive=lp.Voltage(2.83, Re=8.0, Le=4e-4, Bl=7.0)).solve(FREQS)
    meca = api._meshed(api.speaker_model(), mesh_dir, api._speaker_tag(1e-3, False, False))
    modes = lp.Modes(meca).solve(f_max=2500.0, f_min=20.0, orders=[0, 1], n_per_shift=8)
    time = api.speaker_transient(mesh_dir, n_steps=40)[1].solve(n_steps=40)
    from test_parameters import plate_model
    plate = plate_model()
    plate.mesh(folder / "plate.msh")
    sweep = lp.Sweep(lp.Modes(plate), "E", [1.9e11, 2.1e11]).solve(f_max=2000.0, f_min=10.0, n_per_shift=6)
    return {"voltage": voltage, "modes": modes, "time": time, "sweep": sweep}


def _shown_at(res, item, place, k):
    """What a plot of the same item and place shows at entry k (a mode, a frequency, a time step)."""
    dim = {"modes": "mode", "time": "t"}.get(getattr(res, "kind", ""), "f")
    spec = {"quantity": item["quantity"], "where": place or {}, "at": {dim: {"index": k}}}
    if item.get("component"):
        spec["component"] = item["component"]
    out = PlotSpec.from_dict(spec).resolve(res)
    d = out.data
    for c in out.controls:                                            # (the place's other dimensions: shown whole)
        if c.dim not in (dim, "phase", "run"):
            return None
    return np.asarray(d.values).reshape(-1)


def _index_in(res, t, k):
    """The index in the results of a table's entry k (the entries an export chose)."""
    d = t.entries.dims[0]
    if d == "mode":
        return int(t.entries.keys["mode"][k])
    return int(np.flatnonzero(np.isclose(np.asarray(res.values, float), float(t.entries.keys[d][k])))[0])


@pytest.mark.parametrize("kind", [pytest.param("voltage", marks=pytest.mark.slow), "modes", "time", "sweep"])
def test_every_offered_export_reads_back(kinds, kind, tmp_path):
    res = kinds[kind]
    specs = every_export(res)
    assert specs and any(s.items[0].get("quantity") == "field" for s in specs)
    if kind == "voltage":                                             # (crossover tools' curves: SPL, impedance)
        assert {"FRD", "ZMA"} <= {s.format for s in specs}
    checked = 0
    for s in specs:
        tables = s.gather(res)
        paths = s.write(res, tmp_path / s.name.replace(" ", "_"))
        assert paths and all(Path(p).stat().st_size > 0 for p in paths), s.to_dict()
        if not s.split:
            for t, p in zip(tables, paths):
                back = lp.read_table(p)
                rtol = 1e-8 if s.shape().values in ("re/im", "complex") else 1e-7
                assert t.allclose(back, rtol=rtol, atol=1e-12), (s.to_dict(), Path(p).name)
        o = options(res, s)
        assert "problem" not in o and o["format"][s.format] is None, (s.to_dict(), o.get("problem"))
        item, place = s.items[0], (s.places or [None])[0]
        if item.get("quantity") == "spl" and s.values != "as shown":   # (an SPL's complex values: its pressure)
            item = {**item, "quantity": "pressure"}
        if kind != "sweep" and len(s.items) == 1 and item.get("quantity") not in ("field", "entries") and \
                (item.get("component") or "component" not in o["items"][0]):
            t = tables[0]
            for k in (0, len(t) - 1):
                shown = _shown_at(res, item, place, _index_in(res, t, k))
                if shown is not None and shown.size == len(t.sheets[0].points):
                    np.testing.assert_allclose(t.sheets[0].at(t.sheets[0].columns[0], k), shown, rtol=1e-12,
                                               err_msg=str(s.to_dict()))
                    checked += 1
    assert checked or kind == "sweep"


@pytest.fixture(scope="module")
def fsi(kinds):
    return kinds["voltage"]


def _two_boundaries(res):
    mesh = res.blocks[0].meshes["solid"]
    out = []
    for name, bd in res.boundaries.items():
        e = np.asarray(bd["edges"])
        if len(e) > 2 and (mesh.rows_of(e.ravel(), missing="ignore") >= 0).all() and \
                np.abs(res.displacement(at=lp.On(name, reduce="max"), component="z").values).min() > 0:
            out.append(name)
    return out[:2]


def test_two_items_on_two_places_in_one_file(fsi, tmp_path):
    """Two items on a part and on two parts together: one table, a sheet per place, a column per item — v = jω u,
    the values those of the direct API, written in one file and read back."""
    a, b = _two_boundaries(fsi)
    spec = lp.ExportSpec(items=[{"quantity": "displacement", "component": "z"},
                                {"quantity": "velocity", "component": "z"}],
                         places=[{"kind": "on", "name": a}, {"kind": "on", "name": [a, b], "reduce": "mean"}],
                         values="abs/phase", layout="long", format="CSV", file="motion")
    (t,) = spec.gather(fsi)
    assert [s.name for s in t.sheets] == [a, f"{a} + {b} (mean)"] and t.columns == ["u_z [m]", "v_z [m/s]"]
    u, v = (c.every(len(t)) for c in t.sheets[0].columns)
    np.testing.assert_allclose(v, 2j * np.pi * np.asarray(FREQS)[:, None] * u, rtol=1e-12)
    direct = fsi.displacement(at=lp.On([a, b], reduce="mean"), component="z").values
    np.testing.assert_allclose(t.sheets[1].columns[0].every(len(t))[:, 0], direct, rtol=1e-12)
    (path,) = spec.write(fsi, tmp_path)
    assert path.name == "motion.csv" and t.allclose(lp.read_table(path), rtol=1e-7)
    head = [ln for ln in path.read_text().splitlines() if ln.startswith("# f [Hz],place")][0]
    assert "|u_z| [m]" in head and "phase v_z [°]" in head and "r [m]" in head


def test_the_entries_chosen_are_computed_ones(fsi):
    spec = dict(items=[{"quantity": "spl"}], places=[{"kind": "point", "point": [0.0, 0.5]}])
    pick = [len(lp.ExportSpec(entries=e, **spec).gather(fsi)[0]) for e in
            ({"f": [400.0, 1600.0]}, {"f": {"from": 300, "to": 1000}}, {"index": [0, 3]}, {"every": 2})]
    assert pick == [2, 2, 2, 2]
    with pytest.raises(lp.errors.ResultsError, match="not a computed entry"):
        lp.ExportSpec(entries={"f": [500.0]}, **spec).gather(fsi)


def test_split_into_files(fsi, tmp_path):
    """split by place and entry: a file each, its labels in its name."""
    a, b = _two_boundaries(fsi)
    spec = lp.ExportSpec(name="cone", items=[{"quantity": "displacement", "component": "z"}],
                         places=[{"kind": "on", "name": a}, {"kind": "on", "name": b}], entries={"index": [0, 1]},
                         split=["place", "entry"], format="MAT")
    paths = spec.write(fsi, tmp_path)
    assert len(paths) == 4 and {p.suffix for p in paths} == {".mat"}
    assert {p.name for p in paths} == {f"cone_{x}_f{f:g}.mat" for x in (a, b) for f in FREQS[:2]}
    t = lp.read_table(next(p for p in paths if p.name == f"cone_{b}_f{FREQS[1]:g}.mat"))
    np.testing.assert_allclose(t.sheets[0].columns[0].values[0],
                               fsi.displacement(at=lp.On(b), component="z").values[1], rtol=1e-12)


def test_a_field_at_every_entry_and_what_is_left_out(fsi, tmp_path):
    """A field item: on its whole mesh at every entry (each component a column); on a place it is left out, said in
    the table and in the file's header."""
    a, _ = _two_boundaries(fsi)
    spec = lp.ExportSpec(items=[{"quantity": "field", "field": "u"}, {"quantity": "displacement", "component": "z"}],
                         places=[{"kind": "on", "name": a}], format="CSV")
    tables = spec.gather(fsi)
    assert any("a field is written on its whole mesh" in x for x in tables[0].skipped)
    path = spec.write(fsi, tmp_path)[0]
    assert "# left out: field u on" in path.read_text()
    whole = lp.ExportSpec(items=[{"quantity": "field", "field": "u"}], layout="by point").gather(fsi)[0]
    f = fsi.field("u", index=2)
    np.testing.assert_allclose(whole.sheets[0].columns[1].at(2), f.values[:, 1], rtol=0)
    assert whole.sheets[0].points.ids["node"].tolist() == list(f.mesh.node_tags)


def test_a_vector_on_a_part_offers_its_components_and_writes_them_all(kinds):
    """A displacement on a named part: its components are offered (read where the export puts it — without its
    place it has no values, and none were offered, so it was written as z alone); "vector" writes each one, a column
    each. A field item is written by component: no magnitude offered."""
    modes = kinds["modes"]
    a = places(modes, "u")[0]
    spec = {"items": [{"quantity": "displacement"}], "places": [{"kind": "on", "name": a}], "format": "CSV"}
    assert {"r", "z", "vector"} <= set(options(modes, spec)["items"][0]["component"])
    spec["items"][0]["component"] = "vector"
    (t,) = lp.ExportSpec.from_dict(spec).gather(modes)
    assert {"u_r [m]", "u_z [m]"} <= {c.name for c in t.sheets[0].columns}
    field = options(modes, {"items": [{"quantity": "field", "field": "u"}]})["items"][0]["component"]
    assert "vector" in field and "magnitude" not in field


def test_modes_write_their_frequency_damping_and_order(kinds, tmp_path):
    modes = kinds["modes"]
    spec = lp.ExportSpec(items=[{"quantity": "field", "field": "u", "component": "z"}], entries={"order": 1},
                         layout="by point", format="CSV")
    (t,) = spec.gather(modes)
    assert list(t.entries.keys) == ["mode", "f [Hz]", "zeta", "Q", "m"] and set(t.entries.keys["m"]) == {1.0}
    text = spec.write(modes, tmp_path)[0].read_text()
    assert "# m of each column" in text and "# f [Hz] of each column" in text


def test_a_sweep_writes_each_run_with_its_parameters(kinds):
    sweep = kinds["sweep"]
    spec = every_export(sweep)[0]
    (t,) = spec.gather(sweep)
    assert t.entries.dims == ("run", "mode") and list(t.entries.keys)[2] == "E"
    assert sorted(set(t.entries.keys["E"])) == [1.9e11, 2.1e11]


def test_options_preview_and_an_old_export(fsi):
    """options says what works and why not; preview gives the first rows; an export kept before ExportSpec (a
    PlotSpec with "export") is read as one, in a document too."""
    a, b = _two_boundaries(fsi)
    spec = lp.ExportSpec(items=[{"quantity": "displacement", "component": "z"}],
                         places=[{"kind": "on", "name": a}, {"kind": "on", "name": b}])
    o = options(fsi, spec)
    assert o["format"]["CSV"] is None and "one place per file" in o["format"]["netCDF"]
    assert "by point" not in o["layout"] and a in o["places"] and "complex" not in o["values"]
    names, rows = preview(fsi, spec, rows=5)
    assert names[:2] == ["f [Hz]", "place"] and len(rows) == 5
    old = {"quantity": "displacement", "component": "z", "where": {"kind": "on", "name": a},
           "export": {"format": "CSV", "file": "front", "layout": "rows", "values": "dB and phase"}}
    e = lp.ExportSpec.from_dict(old)
    assert (e.items, e.places, e.layout, e.values, e.file) == (
        [{"quantity": "displacement", "component": "z"}], [{"kind": "on", "name": a}], "long", "db/phase", "front")
    assert lp.ExportSpec.from_dict(e.to_dict()) == e
    doc = lp.Document.of(api.speaker_model(acoustic=True), [], name="doc")
    doc.plots = [{**e.to_dict(), "result": "fr"}, {**e.to_dict(), "values": "hex"}]
    assert [m for m in doc.check() if "plot" in m] == [
        "plot 1: ExportSpec values: one of ['as shown', 're/im', 'abs/phase', 'db/phase', 'complex'], got 'hex'"]


def test_presets_of_each_kind_of_result(kinds, tmp_path):
    """The ready-made exports offered on each kind of result are written and read back: a frequency response to an
    FRD file, an impedance to a ZMA file, a mode table, every mode shape as a ParaView series, the whole result."""
    from loudpy.exports import presets
    want = {"voltage": {"Frequency response (FRD)", "Impedance (ZMA)", "Whole result (HDF5)"},
            "modes": {"Mode table", "Every mode shape (ParaView)", "Whole result (HDF5)"},
            "time": {"Whole result (HDF5)"}}
    for kind, names in want.items():
        res = kinds[kind]
        offered = presets(res)
        assert names <= set(offered), (kind, sorted(offered))
        for name, spec in offered.items():
            paths = spec.write(res, tmp_path / kind)
            for t, p in zip(spec.gather(res), paths):
                assert t.allclose(lp.read_table(p), rtol=1e-7, atol=1e-12), (kind, name)
    table = presets(kinds["modes"])["Mode table"].gather(kinds["modes"])[0]
    assert list(table.entries.keys) == ["mode", "f [Hz]", "zeta", "Q", "m"] and not table.sheets
    from loudpy.plot.draw import table_rows
    from loudpy.plot.spec import PlotSpec
    out = PlotSpec(quantity="mode table").resolve(kinds["modes"])      # (on screen: whole, a row per mode)
    assert out.view == "table" and out.controls == []
    head, rows = table_rows(out.data)
    assert head[1:] == ["f [Hz]", "zeta", "Q", "m"] and len(rows) == len(table.entries.keys["mode"])
    frd = presets(kinds["voltage"])["Frequency response (FRD)"].write(kinds["voltage"], tmp_path / "frd")[0]
    rows = [ln.split() for ln in frd.read_text().splitlines() if not ln.startswith("*")]
    assert [float(r[0]) for r in rows] == FREQS and len(rows[0]) == 3


def test_whole_result_by_suffix(kinds, tmp_path):
    """res.export(path) writes every field at every entry by the path's suffix (lp.exports.whole): .pvd a ParaView
    series of each mesh, .vtkhdf a file per mesh, .mat, .npz; each read back."""
    res = kinds["voltage"]
    for suffix in (".pvd", ".mat", ".npz"):
        path = res.export(tmp_path / f"all{suffix}")
        assert lp.read_table(path).sheets, suffix
    paths = res.export(tmp_path / "all.vtkhdf")
    assert isinstance(paths, list) and len(paths) == 2                # (the structure's mesh, the air's)
