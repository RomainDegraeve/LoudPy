"""
Results on a named part (lp.On) and how a plot is shown (lp.plot.options, loudpy.plot.draw): a boundary's nodes in
order along it, its surface of revolution and a region's volume of revolution as the reductions weigh them (against
the geometry), a region's maximum against the field restricted to it; PlotSpec on a named part; the style options
checked and applied by every view (curve, map, polar, table, field, bode, nyquist, balloon).
"""
import matplotlib
import numpy as np
import pytest

import loudpy as lp
from loudpy.plot import options as opts
from loudpy.plot.spec import PlotSpec
from loudpy.results import places
from support import current_api as api

matplotlib.use("Agg")
FREQS = [200.0, 500.0, 1000.0]


@pytest.fixture(scope="module")
def fsi(mesh_dir):
    model = api._meshed(api.speaker_model(acoustic=True), mesh_dir, api._speaker_tag(1e-3, True, False))
    return lp.FrequencyResponse(model, drive=lp.Force(1.0)).solve(FREQS)


def _solid_boundary(res):
    """A stored boundary all of whose edges lie on the solid mesh."""
    mesh = res.blocks[0].meshes["solid"]
    for name, bd in res.boundaries.items():
        rows = mesh.rows_of(np.asarray(bd["edges"]).ravel(), missing="ignore")
        if len(bd["edges"]) > 4 and (rows >= 0).all():
            return name
    pytest.skip("no boundary on the solid mesh")


def test_a_boundary_in_order_and_its_surface(fsi):
    name = _solid_boundary(fsi)
    d = fsi.probe("u", at=lp.On(name))
    n = fsi.nodes_on(name)
    assert d.dims == ("f", "s", "component") and d.shape[:2] == (len(FREQS), len(n["node_tags"]))
    assert set(n["node_tags"]) == set(fsi.boundary(name)) and np.all(np.diff(d.coords["s"]) >= 0)
    np.testing.assert_allclose(d.coords["s"], n["s"])
    area = 0.0
    for k in np.unique(n["piece"]):                                      # each separate piece of the boundary
        on = n["piece"] == k
        xy = np.column_stack([n["r"][on], n["z"][on]])
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        assert step.max() < 0.25 * max(np.ptp(n["s"][on]), 1e-12)       # neighbours along the curve, no jumps
        np.testing.assert_allclose(np.diff(n["s"][on]), step, rtol=1e-12)
        area += 2 * np.pi * np.sum(0.5 * (xy[1:, 0] + xy[:-1, 0]) * step)    # 2π ∫ r ds along the chained nodes
    *_, w, _ = places._place(fsi, fsi.blocks[0], name, fsi.blocks[0].meshes["solid"])
    np.testing.assert_allclose(w.sum(), area, rtol=2e-3)
    u_z = fsi.displacement(at=lp.On(name), component="z")
    mean = fsi.displacement(at=lp.On(name, reduce="mean"), component="z")
    total = fsi.displacement(at=lp.On(name, reduce="integral"), component="z")
    assert mean.dims == ("f",) and total.quantity.unit == "m·m²"
    np.testing.assert_allclose(mean.values, (u_z.values * w).sum(axis=1) / w.sum(), rtol=1e-12)
    np.testing.assert_allclose(total.values, mean.values * w.sum(), rtol=1e-12)



def test_a_line_runs_from_the_axis_over_named_parts(fsi):
    """A curve along a boundary (the user's tweeter: "how is s chosen?"): each piece of the line starts at its end
    nearest the axis, and the data keeps the parts it runs over (meta "parts_along": runs of s on one domain group,
    named by the model's region item holding it) — the dotted lines and names its curve shows (draw.part_marks)."""
    from loudpy.plot.draw import part_marks
    name = _solid_boundary(fsi)
    n = fsi.nodes_on(name)
    for k in np.unique(n["piece"]):
        r = n["r"][n["piece"] == k]
        assert r[0] <= r[-1] + 1e-12                                     # from the axis outwards
    d = fsi.displacement(at=lp.On(name), component="z")
    runs, s, tags = d.meta["parts_along"], np.asarray(d.coords["s"]), np.asarray(n["node_tags"])
    mesh = fsi.blocks[0].meshes["solid"]
    items = places.region_items(fsi, mesh)
    assert runs[0][0] == 0.0 and runs[-1][1] == pytest.approx(float(s[-1]))
    for a, b, part in runs:                                              # the nodes inside a run: on its part
        assert a < b and part
        if " / " not in part:
            on = set(np.concatenate([np.asarray(mesh.groups[g].cells).ravel() for g in items.get(part, [part])]))
            assert set(tags[(s > a) & (s < b)].tolist()) <= on
    cuts, named = part_marks(d.isel(f=0))
    assert named == [tuple(r) for r in runs] and len(cuts) == len({x for r in runs for x in r[:2]}) - 2
    assert part_marks(fsi.displacement(at=lp.On(name, reduce="mean"), component="z")) == ([], [])

def test_a_region_its_volume_and_maximum(fsi):
    mesh = fsi.blocks[0].meshes["solid"]
    region = mesh.names(2)[0]
    d = fsi.probe("u", at=lp.On(region), component="z")
    assert d.dims == ("f", "node")
    mx = fsi.probe("u", at=lp.On(region, reduce="max"), component="z")
    for k, f in enumerate(FREQS):
        ref = fsi.field("u", f=f).restrict(region).component("z")
        np.testing.assert_allclose(mx.values[k], np.abs(ref.values).max(), rtol=1e-12)
    *_, w, _ = places._place(fsi, fsi.blocks[0], region, mesh)
    cells = np.asarray(mesh.groups[region].cells)[:, :3]
    c = np.asarray(mesh.coords)[:, :2][mesh.rows_of(cells.ravel())].reshape(-1, 3, 2)
    area = 0.5 * np.abs(places._cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]))
    volume = 2 * np.pi * np.sum(area * c[:, :, 0].mean(axis=1))          # Pappus on straight-sided triangles
    np.testing.assert_allclose(w.sum(), volume, rtol=5e-3)


def test_refusals(fsi):
    with pytest.raises(lp.errors.ResultsError, match="no boundary or region"):
        fsi.probe("u", at=lp.On("nothing_like_this"))
    with pytest.raises(ValueError, match="reduce"):
        lp.On("x", reduce="sum")
    with pytest.raises(ValueError, match="named part"):
        fsi.field("p", f=500.0).at(lp.On("x"))


def test_plot_spec_on_a_named_part_and_its_table(fsi):
    name = _solid_boundary(fsi)
    out = PlotSpec(quantity="displacement", component="z", where={"kind": "on", "name": name}, axes=["s"],
                   at={"f": 500.0}).resolve(fsi)
    assert out.view == "curve" and out.data.dims == ("s",) and [c.dim for c in out.controls] == ["f"]
    t = PlotSpec(quantity="displacement", component="z", where={"kind": "on", "name": name, "reduce": "mean"},
                 view="table", style={"digits": 3}).resolve(fsi)
    head, rows = t.table()
    assert head[0].startswith("f") and len(rows) == len(FREQS) and all(len(r) == 2 for r in rows)
    spec = PlotSpec(quantity="displacement", where={"kind": "on", "name": name, "reduce": "max"}, style={"marker": "o"})
    assert PlotSpec.from_dict(spec.to_dict()) == spec


def test_style_options_declared_and_checked():
    names = [o.name for o in opts.STYLE_OPTIONS]
    assert len(names) == len(set(names)) and all(set(o.views) <= set(opts.ALL) for o in opts.STYLE_OPTIONS)
    assert {"xscale", "yscale", "line", "marker", "palette"} <= {o.name for o in opts.options("curve")}
    assert {"cmap", "levels", "contours", "range_db"} <= {o.name for o in opts.options("map")}
    assert opts.check({"linewidth": "2", "yscale": "log", "title": ""}) == {"linewidth": 2.0, "yscale": "log"}
    for bad, msg in (({"yscale": "loggy"}, "one of"), ({"colour": "red"}, "no style option"), ({"edges": "yes"}, "true")):
        with pytest.raises(ValueError, match=msg):
            opts.check(bad)


def test_every_view_draws_with_its_options(fsi):
    import matplotlib.pyplot as plt
    arc = {"kind": "arc", "radius": 0.1, "from": 0, "to": 90, "step": 10, "center": [0.0, 0.03]}
    point = {"kind": "point", "point": [0.0, 0.05]}
    cases = [
        (dict(quantity="spl", where=point, style={"yscale": "linear", "line": "dashed", "marker": "o",
                                                  "palette": "Dark2", "grid": "both", "xmin": 150.0}), None),
        (dict(quantity="spl", where=arc, view="map", style={"normalize": "first", "levels": 8, "contours": 2,
                                                            "cmap": "jet", "reverse": True, "mirror": True}), None),
        (dict(quantity="spl", where=arc, view="polar", at={"f": 500.0},
              style={"mirror": True, "range_db": 20.0, "zero": "E", "clockwise": False}), "polar"),
        (dict(quantity="pressure", where=point, view="table", style={"show": "phase", "digits": 4}), None),
        (dict(quantity="displacement", component="z", where=point, view="bode", style={"show": "db"}), None),
        (dict(quantity="displacement", component="z", where=point, view="nyquist", style={"marker": "s"}), None),
        (dict(quantity="spl", where=arc, view="balloon", at={"f": 1000.0}, style={"range_db": 25.0}), "3d"),
        (dict(quantity="field", field="p", view="field", at={"f": 500.0},
              style={"show": "real", "symmetric": True, "edges": True, "mirror": True, "cmap": "coolwarm"}), None),
    ]
    for spec, projection in cases:
        out = PlotSpec(**spec).resolve(fsi)
        fig = plt.figure()
        ax = fig.add_subplot(projection=projection) if projection else None
        drawn = out.plot(ax=ax)
        assert drawn is not None, spec
        plt.close("all")
    shown = PlotSpec(quantity="spl", where=arc, view="map", style={"normalize": "first"}).resolve(fsi).shown()
    np.testing.assert_allclose(shown.isel(angle=0).values, 0.0, atol=1e-12)     # relative to the axis


def test_fields_offered_and_a_kept_export_in_the_document(fsi):
    """quantity "field" offers v and a of a harmonic displacement (jω u, −ω² u); a plot kept in a document may say
    how it is exported."""
    from loudpy.plot.spec import fields
    names = fields(fsi)
    assert {"u", "p", "v", "a"} <= set(names)
    out = PlotSpec(quantity="field", field="a", view="field").resolve(fsi)
    u = fsi.field("u", index=0)
    np.testing.assert_allclose(out.data.values, -(2 * np.pi * u.coordinate) ** 2 * u.values)
    plot = {"quantity": "field", "field": "v", "view": "field", "result": "fr",
            "export": {"format": "VTU (ParaView)", "file": "fr_v", "entries": "this one"}}
    doc = lp.Document.of(api.speaker_model(acoustic=True), [], name="doc")
    doc.plots = [plot, {**plot, "nonsense": 1}]
    problems = doc.check()
    assert [m for m in problems if "plot" in m] == ["plot 1: PlotSpec: unknown keys ['nonsense'] (keys: "
                                                    + str(sorted(PlotSpec.__dataclass_fields__)) + ")"]


# ── several parts, a clicked curve, the model's item names, the coordinates written with the values ──────────────────
def _solid_boundaries(res):
    """The stored boundaries lying on the solid mesh, with their edges (sets of node pairs)."""
    mesh = res.blocks[0].meshes["solid"]
    out = {}
    for name, bd in res.boundaries.items():
        e = np.asarray(bd["edges"])
        if len(e) > 2 and (mesh.rows_of(e.ravel(), missing="ignore") >= 0).all():
            out[name] = {tuple(sorted(map(int, x[:2]))) for x in e}
    return out


def _segments(res, name):
    """A stored boundary as the interface gives a clicked curve: its edges' end points (m, 2, 2) [(r, z)]."""
    mesh = res.blocks[0].meshes["solid"]
    e = np.asarray(res.boundaries[name]["edges"])[:, :2]
    return np.asarray(mesh.coords, float)[:, :2][mesh.rows_of(e.ravel())].reshape(-1, 2, 2)


def test_several_parts_are_one_place(fsi):
    """lp.On([a, b]): the union of boundaries (or of regions) — its integral the sum of theirs when they share no
    edge (no cell); a boundary with a region refused."""
    bds = _solid_boundaries(fsi)
    a, b = next((x, y) for x in bds for y in bds if x < y and not bds[x] & bds[y])
    both = fsi.displacement(at=lp.On([a, b], reduce="integral"), component="z")
    each = [fsi.displacement(at=lp.On(n, reduce="integral"), component="z") for n in (a, b)]
    np.testing.assert_allclose(both.values, each[0].values + each[1].values, rtol=1e-10)
    regions = fsi.blocks[0].meshes["solid"].names(2)[:2]
    both = fsi.displacement(at=lp.On(list(regions), reduce="integral"), component="z")
    each = [fsi.displacement(at=lp.On(n, reduce="integral"), component="z") for n in regions]
    np.testing.assert_allclose(both.values, each[0].values + each[1].values, rtol=1e-10)
    with pytest.raises(lp.errors.ResultsError, match="separate places"):
        fsi.displacement(at=lp.On([a, regions[0]]), component="z")


def test_a_clicked_curve_is_a_place(fsi):
    """A curve given by its segments (clicked in the interface, named by no item): the cell edges on it — the same
    nodes and values as the stored boundary it follows."""
    name = next(n for n in _solid_boundaries(fsi)                     # (one that moves: not a clamped one)
                if np.abs(fsi.displacement(at=lp.On(n, reduce="max"), component="z").values).min() > 0)
    clicked = fsi.displacement(at=lp.On("clicked", curves={"clicked": _segments(fsi, name)}), component="z")
    stored = fsi.displacement(at=lp.On(name), component="z")
    assert clicked.shape == stored.shape

    def by_place(d):                                                  # (its pieces may come in another order)
        X = np.asarray(d.meta["positions"])
        k = np.lexsort((X[:, 1], X[:, 0]))
        return X[k], d.values[:, k]
    (Xc, vc), (Xs, vs) = by_place(clicked), by_place(stored)
    np.testing.assert_allclose(Xc, Xs, atol=1e-12)
    np.testing.assert_allclose(vc, vs, rtol=1e-12)
    m = fsi.displacement(at=lp.On("clicked", reduce="mean", curves={"clicked": _segments(fsi, name)}), component="z")
    np.testing.assert_allclose(m.values, fsi.displacement(at=lp.On(name, reduce="mean"), component="z").values,
                               rtol=1e-10)


def test_the_model_item_names_are_places(fsi):
    """A region item named apart from its domains ("paper" on two of them, read back from the model description
    with from_text, never run) is a place: its values those of the union of its domains."""
    import copy

    from loudpy.geometry.selectors import Group, SelectionError, from_text
    mesh = fsi.blocks[0].meshes["solid"]
    g = mesh.names(2)[:2]
    res = copy.copy(fsi)
    res.model = {"regions": [{"type": "Solid", "name": "paper", "on": f"(Group({g[0]!r}) | Group({g[1]!r}))"}]}
    assert places.region_items(res, mesh) == {"paper": list(g)}
    np.testing.assert_allclose(res.displacement(at=lp.On("paper", reduce="integral"), component="z").values,
                               fsi.displacement(at=lp.On(list(g), reduce="integral"), component="z").values,
                               rtol=1e-12)
    assert repr(from_text("surface_7")) == repr(Group("surface_7"))          # (a bare label: a group)
    with pytest.raises(SelectionError):
        from_text("__import__('os').system('true')")


def test_parts_at_a_point(fsi):
    """The named parts at a clicked point, nearest first: a boundary through one of its nodes at distance 0."""
    from loudpy.plot.where import parts_at
    name = _solid_boundary(fsi)
    p = fsi.nodes_on(name)
    hit = parts_at(fsi, "u", (p["r"][len(p["r"]) // 2], p["z"][len(p["z"]) // 2]))
    assert hit and hit[0][1] < 1e-9 and name in [n for n, d in hit if d < 1e-9]


def test_exports_write_the_coordinates_and_the_values_asked(fsi, tmp_path):
    """Every point's coordinates with its values (layout rows: on each row; columns: in header lines), the complex
    values as real and imaginary parts, modulus and phase, or dB and phase."""
    name = _solid_boundary(fsi)
    d = fsi.displacement(at=lp.On(name), component="z")
    n = fsi.nodes_on(name)
    np.testing.assert_allclose(d.meta["positions"], np.column_stack([n["r"], n["z"]]), atol=1e-12)
    path = d.to_csv(tmp_path / "rows.csv", layout="rows", parts="abs/phase")
    rows = np.loadtxt(path, delimiter=",", comments="#")
    assert len(rows) == len(FREQS) * len(n["r"])
    k = len(n["r"]) + 3                                               # (f = FREQS[1], the fourth node)
    np.testing.assert_allclose(rows[k, -2], abs(d.values[1, 3]), rtol=1e-9)
    np.testing.assert_allclose(rows[k, -1], np.degrees(np.angle(d.values[1, 3])), rtol=1e-6, atol=1e-6)
    assert np.allclose(rows[k, -4:-2], (n["r"][3], n["z"][3]), atol=1e-9)
    cols = d.to_csv(tmp_path / "cols.csv", parts="db/phase").read_text().splitlines()
    assert any(ln.startswith("# r [m] of each column") for ln in cols)
    assert any(ln.startswith("# z [m] of each column") for ln in cols)


def test_every_entry_of_a_field_in_one_file(fsi, tmp_path):
    """A field at every frequency in one CSV: rows (a row per frequency and node: its tag, its coordinates, each
    component's real and imaginary parts) and columns (a row per node, a column per frequency and part, the
    frequency of each column in a header line) hold the same numbers as the fields."""
    from loudpy.plot.spec import export_spec
    f = [fsi.field("u", index=k) for k in range(len(FREQS))]
    nn = len(f[0].mesh.node_tags)
    for layout in ("rows", "columns"):
        path = export_spec(fsi, {"quantity": "field", "field": "u", "export": {
            "format": "CSV (one file)", "file": f"u_{layout}", "entries": "every entry", "layout": layout,
            "values": "real and imaginary"}}, tmp_path)
        t = np.loadtxt(path, delimiter=",", comments="#")
        if layout == "rows":
            assert t.shape == (len(FREQS) * nn, 4 + 4)
            row = t[nn + 7]                                           # (the second frequency, the eighth node)
            assert row[0] == FREQS[1] and row[1] == f[1].mesh.node_tags[7]
            np.testing.assert_allclose(row[2:4], f[1].mesh.coords[7, :2], atol=1e-9)
            np.testing.assert_allclose(row[6] + 1j * row[7], f[1].values[7, 1], rtol=1e-8)
        else:
            assert t.shape == (nn, 3 + 4 * len(FREQS))
            freq = [ln for ln in path.read_text().splitlines() if ln.startswith("# f [Hz] of each column")][0]
            assert [float(x) for x in freq.split(":")[1].split(",")[3:]] == list(np.repeat(FREQS, 4))
            np.testing.assert_allclose(t[7, 3 + 4 * 2 + 2] + 1j * t[7, 3 + 4 * 2 + 3], f[2].values[7, 1], rtol=1e-8)


def test_a_data_export_writes_the_values_asked(fsi, tmp_path):
    """export values (lp.plot.spec.VALUES): the complex values as dB and phase — not the plot's display."""
    from loudpy.plot.spec import export_spec
    name = _solid_boundary(fsi)
    d = fsi.displacement(at=lp.On(name, reduce="mean"), component="z")
    path = export_spec(fsi, {"quantity": "displacement", "component": "z", "style": {"show": "real"},
                             "where": {"kind": "on", "name": name, "reduce": "mean"},
                             "export": {"format": "CSV", "file": "u_db", "values": "dB and phase"}}, tmp_path)
    t = np.loadtxt(path, delimiter=",", comments="#")
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(t[:, 1], 20 * np.log10(np.abs(d.values)), rtol=1e-8)
    with pytest.raises(ValueError, match="export values"):
        export_spec(fsi, {"quantity": "displacement", "where": {"kind": "on", "name": name, "reduce": "mean"},
                          "export": {"format": "CSV", "values": "hex"}}, tmp_path)
