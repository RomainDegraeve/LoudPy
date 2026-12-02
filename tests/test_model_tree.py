"""
Phase F1: the model tree, model.check(), mesh controls by selection (lp.MeshSize), deterministic meshing
by default, and studies that never change the user's model.
"""
import json

import numpy as np
import pytest

import loudpy as lp
from loudpy.errors import ModelError, SelectionError
from support import current_api as api


def test_tree_and_check():
    model = api.speaker_model(acoustic=True)
    model.add(lp.MeshSize(on=lp.Group("surround", "spider"), size=0.5e-3, name="suspension"))
    assert model.check() == []                      # coil, coupling: no note
    tree = model.tree(selections=True)
    for line in ("Regions (9)", "Solid 'glue': SolidGlue, Rayleigh, h 1 mm  → submeca_glue_1, submeca_glue_2",
                 "PML 'PML': thickness 100 mm, tuned to 1000.0 Hz", "Clamped 'interface_constrained_r': dofs r",
                 "MeshSize suspension: h 0.5 mm", "Mesh: not meshed"):
        assert line in tree, line
    assert str(model).startswith("Model HPNEW-Sketch.geo")

    structure = api.plate_model()
    assert structure.check() == ["no lp.Coil: modes only (a forced response needs a coil)"]


def test_check_lists_every_problem():
    model = lp.Model(api.SPEAKER_GEO, api.MATERIALS)
    model.add(lp.Solid("membranne", "NoSuchMaterial"), lp.Solid("nothing_like_this", "Paper"),
              lp.PML("PML", thickness=0.1))
    with pytest.raises(ModelError) as e:
        model.check()
    msg = str(e.value)
    assert "nothing_like_this" in msg and "NoSuchMaterial" in msg and "tuned_to" in msg


def test_mesh_size_control(tmp_path):
    """A MeshSize overrides the region's size on the groups it selects; it must select a meshed group."""
    def meshed(control):
        model = api.plate_model()
        if control:
            model.add(lp.MeshSize(on="plate", size=api.PLATE["h"] / 2))
        model.mesh(tmp_path / f"plate_{control}.msh")
        return model, json.loads((tmp_path / f"plate_{control}.msh.json").read_text())
    coarse, sig0 = meshed(False)
    fine, sig1 = meshed(True)
    n0 = sum(len(g) for g in coarse.meshed.groups.values() if g.dim == 2)
    n1 = sum(len(g) for g in fine.meshed.groups.values() if g.dim == 2)
    assert n1 > 2 * n0
    assert sig1["domains"][0][2] == pytest.approx(api.PLATE["h"] / 2) and sig0["domains"][0][2] == api.PLATE["h"]
    bad = api.plate_model().add(lp.MeshSize(on=lp.Box(r=(5.0, 6.0)), size=1e-3, name="far away"))
    with pytest.raises(SelectionError, match="far away"):
        bad.mesh(tmp_path / "bad.msh")


def test_identical_meshes_twice(tmp_path):
    """Deterministic meshing is the default: the same model meshed twice gives the same mesh."""
    meshes = []
    for k in range(2):
        model = api.speaker_model()
        model.mesh(tmp_path / f"speaker_{k}.msh", reuse=False)
        meshes.append(model.meshed)
    a, b = meshes
    np.testing.assert_array_equal(a.node_tags, b.node_tags)
    np.testing.assert_array_equal(a.coords, b.coords)
    for name in a.groups:
        np.testing.assert_array_equal(a.groups[name].cells, b.groups[name].cells)


def test_copy_is_independent():
    model = api.speaker_model(acoustic=True)
    twin = model.copy()
    twin["PML"].thickness = 0.5
    twin["subacou"].mesh_size = 1.0
    assert model["PML"].thickness == 0.1 and model["subacou"].mesh_size == 0.01
    assert [it.name for it in twin.regions + twin.boundaries] == [it.name for it in model.regions + model.boundaries]
    assert twin.meshed is None


@pytest.mark.slow
def test_remeshed_sweep_leaves_the_model_alone(mesh_dir, tmp_path):
    """FrequencyResponse(remesh=…) meshes copies: the user's items and mesh are unchanged."""
    model = api.speaker_problem(mesh_dir, acoustic=True)
    before = [(r.name, r.mesh_size, getattr(r, "thickness", None), getattr(r, "tuned_to", None))
              for r in model.regions]
    mesh_before = model.meshed
    rule = lp.PerWavelength(bands=[100.0, 400.0], air_max_size=0.02, folder=tmp_path)
    res = lp.FrequencyResponse(model).solve([100.0, 400.0], remesh=rule)
    assert len(res.blocks) == 2
    assert [(r.name, r.mesh_size, getattr(r, "thickness", None), getattr(r, "tuned_to", None))
            for r in model.regions] == before
    assert model.meshed is mesh_before


def test_a_selection_names_curves_for_the_results(tmp_path):
    """lp.Selection keeps named curves with the results — a place for plots and exports (lp.On) — and adds no
    physics: the same response with or without it; a fluid–structure item in a model without air is said to couple
    nothing."""
    def model(extra):
        m = lp.Model(api.SPEAKER_GEO, api.MATERIALS)
        m.add([lp.Solid(n, mat, mesh_size=3e-3) for n, mat in api.SPEAKER_PARTS],
              lp.Clamped("interface_constrained_rz"), lp.Clamped("interface_constrained_r", dofs="r"),
              lp.Coil("interface_forced"), *extra)
        return m
    lonely = model([lp.FluidStructure("interface_acou_meca_front")])
    assert any("couples nothing" in n and "lp.Selection" in n for n in lonely.check())
    named = model([lp.Selection("interface_acou_meca_front")])
    assert not any("couples nothing" in n for n in named.check())
    bare = model([])
    freqs = [200.0, 800.0]
    named.mesh(tmp_path / "named.msh")
    bare.mesh(tmp_path / "bare.msh")
    res = lp.FrequencyResponse(named, drive=lp.Force(1.0)).solve(freqs)
    ref = lp.FrequencyResponse(bare, drive=lp.Force(1.0)).solve(freqs)
    front = res.displacement(at=lp.On("interface_acou_meca_front", reduce="mean"), component="z")
    assert front.dims == ("f",) and np.all(np.abs(front.values) > 0)
    np.testing.assert_allclose(res.field("u", index=1).values, ref.field("u", index=1).values, rtol=1e-8)


def test_a_named_selection_of_domains(tmp_path):
    """lp.DomainSelection: a named set of domains with no physics — the same response with or without it, the mesh
    unchanged — kept with the results: lp.On(name) gives its points, its mean (here the cone and the dustcap together),
    it is a place for plots and exports, and it round-trips through a document and a generated script."""
    def model(extra):
        m = lp.Model(api.SPEAKER_GEO, api.MATERIALS)
        m.add([lp.Solid(n, mat, mesh_size=3e-3) for n, mat in api.SPEAKER_PARTS],
              lp.Clamped("interface_constrained_rz"), lp.Clamped("interface_constrained_r", dofs="r"),
              lp.Coil("interface_forced"), *extra)
        return m
    named = model([lp.DomainSelection("moving", on=lp.Group("membranne", "dustcap"))])
    bare = model([])
    assert named.selection()["moving"] and "DomainSelection 'moving'" in named.tree()
    assert [type(it).__name__ for it in named.items()][-1] == "DomainSelection"
    with pytest.raises(lp.errors.ModelError, match="already has an item named"):
        named.add(lp.DomainSelection("dustcap"))
    with pytest.raises(lp.errors.SelectionError, match="selects no domain"):
        model([lp.DomainSelection("nothing", on=lp.Group("no_such_part"))]).selection()
    freqs = [200.0, 800.0]
    named.mesh(tmp_path / "named.msh")
    bare.mesh(tmp_path / "bare.msh")
    res = lp.FrequencyResponse(named, drive=lp.Force(1.0)).solve(freqs)
    ref = lp.FrequencyResponse(bare, drive=lp.Force(1.0)).solve(freqs)
    np.testing.assert_allclose(res.field("u", index=1).values, ref.field("u", index=1).values, rtol=1e-8)
    moving = res.displacement(at=lp.On("moving", reduce="mean"), component="z")
    both = res.displacement(at=lp.On(lp.Group("membranne", "dustcap"), reduce="mean"), component="z")
    np.testing.assert_allclose(moving.values, both.values, rtol=1e-12)        # (the same domains)
    from loudpy.plot.where import places
    assert "moving" in places(res, "u")
    back = lp.load(res.save(tmp_path / "r.h5"))
    np.testing.assert_allclose(back.displacement(at=lp.On("moving", reduce="mean"), component="z").values,
                               moving.values, rtol=1e-12)
    table = lp.ExportSpec(items=[{"quantity": "displacement"}], places=[{"kind": "on", "name": "moving"}],
                          format="CSV").gather(back)[0]
    sheet = table.sheets[0]                                              # (a row per node of the selection)
    assert sheet.name == "moving" and sheet.points.shape[0] > 10
    doc = lp.Document.of(named, name="sel")
    assert doc.check() == [] and doc.build()["moving"].on is not None
    text = named.to_script(tmp_path)
    assert "DomainSelection(name='moving'" in text
    ns: dict = {"__file__": str(tmp_path / "m.py")}
    exec(compile(text, "m.py", "exec"), ns)                              # (the script builds it again)
    assert [type(i).__name__ for i in ns["model"].items()] == [type(i).__name__ for i in named.items()]

