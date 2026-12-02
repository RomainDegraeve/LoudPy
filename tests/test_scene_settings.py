"""
A scene's settings: one source (the settings as given, their values derived from them and the parameters), and the
air's element sizes on parts (Scene.mesh_size) in every air mesh.
"""
import numpy as np
import pytest

import loudpy as lp
from support import current_api as api

W, H, D = 0.26, 0.2, 0.15


def _stub():
    """A driver with straight wet profiles only (what a scene's checks and meshes need)."""
    rear = [np.array([[0.050, api.Z_B], [0.010, api.Z_B - 0.02]]), np.array([[0.010, api.Z_B - 0.02],
                                                                            [0.0, api.Z_B - 0.02]])]
    front = [np.array([[0.053, api.Z_F], [0.0, api.Z_F - 0.015]])]
    return lp.Driver(list(range(3)), rear, front, coil_nodes=[0], name="profiles")


def _scene(**kw):
    return lp.Scene(lp.cabinets.Box(W, H, D, wall=0.015), [_stub().place("main", at=(0.15, 0.12))], **kw)


def test_settings_have_one_source():
    """The settings as given are the only state kept: their values (lp.P resolved) follow the parameters, restore()
    and copies — never a second copy to keep in step by hand."""
    scene = _scene(parameters=lp.Parameters(h=0.02))
    scene.cavity(mesh_size=(lp.P("h"), 0.03), f_max=1500.0)
    assert scene._cavity.mesh_size == (0.02, 0.03)
    assert scene.settings["cavity"].mesh_size[0] == lp.P("h")             # as given
    run = scene.with_parameters(h=0.01)
    assert run._cavity.mesh_size == (0.01, 0.03) and scene._cavity.mesh_size == (0.02, 0.03)
    scene.parameters = scene.parameters.with_(h=0.015)                     # a parameter changed: the values follow
    assert scene._cavity.mesh_size == (0.015, 0.03)
    before = scene.settings
    scene.cavity(mesh_size=(0.005, 0.02), f_max=1500.0)
    assert scene._cavity.mesh_size == (0.005, 0.02)
    scene.restore(before)
    assert scene._cavity.mesh_size == (0.015, 0.03)
    copy = scene.copy()
    assert copy._cavity.mesh_size == (0.015, 0.03) and copy.settings["cavity"] is not before["cavity"]
    assert copy.settings["cavity"].mesh_size[0] == lp.P("h")             # a copy keeps the settings as given


def _real_driver(mesh_dir, cache_dir):
    api.driver_modes(mesh_dir, cache_dir)
    return lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1], f_max=3000.0, geometry=api.SPEAKER_GEO,
                                rear=api.REAR_PROFILE, front=api.FRONT_PROFILE)


def test_sizes_on_parts(tmp_path, mesh_dir, cache_dir):
    """scene.mesh_size(on=part): the air's size on a driver's faces, the walls, the openings, the ground — in every
    air mesh that has them; a mesh depends on it (built again), a document keeps it."""
    Wb, Hb, Db = api.BOX
    scene = lp.Scene(lp.cabinets.Box(Wb, Hb, Db), [_real_driver(mesh_dir, cache_dir).place("main", at=(Wb / 2, Hb / 2))])
    scene.cavity(mesh_size=(0.02, 0.04), near=(0.005, 0.05), f_max=1500.0, cache_modes=False)
    assert scene.parts() == ["main", "walls", "panel front", "panel back", "panel left", "panel right", "panel top"]
    with pytest.raises(lp.errors.ModelError, match="on= a driver"):
        scene.mesh_size("tweeter", 0.01)
    with pytest.raises(lp.errors.ModelError, match="> 0"):
        scene.mesh_size("walls", -1.0)
    scene.mesh(tmp_path / "a")
    coarse = lp.mesh_info(tmp_path / "a" / "cavity.msh")["nodes"]
    scene.mesh_size("walls", 0.01, near=(0.0, 0.03))
    assert scene.mesh_sizes == {"walls": (0.01, (0.0, 0.03))}
    assert [f["state"] for f in scene.mesh_files(tmp_path / "a")] == ["out of date"]   # its mesh depends on it
    scene.mesh(tmp_path / "a")
    fine = lp.mesh_info(tmp_path / "a" / "cavity.msh")["nodes"]
    assert fine > 1.5 * coarse, (coarse, fine)
    doc = lp.Document.of(scene)                                            # a setting node of the scene
    assert {"type": "Scene.mesh_size", "params": {"on": "walls", "size": 0.01, "near": [0.0, 0.03]}} \
        in doc.scene["settings"]
    assert "scene.mesh_size(on='walls', size=0.01, near=(0.0, 0.03))" in doc.to_script()
    scene.mesh_size("walls", None)                                         # back to the air's own sizes
    assert scene.mesh_sizes == {}
    scene.mesh_size("panel back", 0.006, near=(0.0, 0.02))                  # one panel of the box: its faces only
    scene.mesh(tmp_path / "a")
    box = scene.cabinet
    z_back, y_top = float(np.mean(box.panel("back").inner[:, 2])), float(np.mean(box.panel("top").inner[:, 1]))
    xyz = _nodes(tmp_path / "a" / "cavity.msh")
    back = np.sum(np.abs(xyz[:, 2] - z_back) < 0.005) / (Wb * Hb)          # nodes per m² next to each panel
    top = np.sum(np.abs(xyz[:, 1] - y_top) < 0.005) / (Wb * Db)
    assert back > 4 * top, (back, top)
    vented = lp.Scene(lp.cabinets.Box(W, H, D, wall=0.015, ports=[lp.cabinets.Port((0.05, 0.05), 0.02, 0.06)]),
                      [_stub().place("main", at=(0.15, 0.12))]).merged(bands=[(20, 500)])
    assert [p for p in vented.parts() if not p.startswith("panel ")] == ["main", "walls", "openings", "ground"]


@pytest.mark.slow
def test_coupled_modes_of_a_scene_give_their_pressure(tmp_path, mesh_dir, cache_dir):
    """lp.Modes(scene) (drivers + cavity modes): each mode's cavity pressure P ψ is a field of the results, kept with
    them (the cavity's modes saved in the file), drawn by the ready-made plots."""
    from loudpy.plot.presets import presets
    api.driver_modes(mesh_dir, cache_dir)
    hp = lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1], f_max=3000.0, geometry=api.SPEAKER_GEO,
                              rear=api.REAR_PROFILE, front=api.FRONT_PROFILE)
    scene = lp.Scene.sealed_box(lp.cabinets.Box(*api.BOX), hp, at=(api.BOX[0] / 2, api.BOX[1] / 2), f_max=1500)
    scene.cavity(mesh_size=(0.012, 0.03), f_max=3000.0, eta=0.02)
    scene.mesh(tmp_path / "meshes")
    modes = lp.Modes(scene).solve(f_max=1500.0)
    modes.save(tmp_path / "modes.h5")
    back = lp.load(tmp_path / "modes.h5")
    p = back.field("p", index=1)
    assert p.mesh.dim == 3 and np.abs(p.values).max() > 0
    np.testing.assert_allclose(p.values, modes.field("p", index=1).values, rtol=1e-5)
    assert "Pressure field" in presets(back)



def _nodes(path):
    """The node coordinates of a mesh file (n, 3)."""
    from loudpy.geometry.gmsh_session import gmsh_module
    g = gmsh_module()
    g.clear()
    g.open(str(path))
    try:
        return np.asarray(g.model.mesh.getNodes()[1], float).reshape(-1, 3)
    finally:
        g.clear()


def test_the_air_as_two_choices():
    """scene.set_air(inside, outside): the table of what combines (AIR_TABLE), loudpy's presets for f_max, what was set
    on an air of the same kind kept, the walls kept where they can be; a pair not offered, or one the cabinet refuses,
    leaves the scene as it was."""
    import dataclasses
    from loudpy.scene.scene import AIR_TABLE, CONFIGURATION_AIRS
    assert len(AIR_TABLE) == len(CONFIGURATION_AIRS) == 6
    scene = _scene()
    scene.set_air("modes", "open", f_max=1000.0)
    assert scene.configuration == "cavity+exterior" and scene.air_choice == ("modes", "open")
    assert scene._cavity.f_max == 2000.0 and scene._open.bands == [(20.0, 1000.0)]
    st = scene.settings
    scene.restore({**st, "air": dataclasses.replace(st["air"], margin=0.2)})
    scene.set_air("modes", "open", f_max=2000.0)                           # f_max changed: the margin kept
    assert scene._open.margin == 0.2 and scene._open.bands == [(20.0, 1000.0), (1000.0, 2000.0)]
    with pytest.raises(lp.errors.ModelError, match="not offered"):
        scene.set_air("joined", "none")
    with pytest.raises(lp.errors.ModelError, match="openings"):           # a sealed box: no one air through it
        scene.set_air("joined", "open")
    assert scene.air_choice == ("modes", "open") and scene._open.margin == 0.2
    scene.walls("MDF", thickness=0.018)
    scene.set_air("modes", "none", f_max=1000.0)
    assert scene.configuration == "cavity" and scene.settings["walls"] is not None      # the walls kept
    with pytest.raises(lp.errors.ModelError, match="give the room"):
        scene.set_air("modes", "room")
    scene.set_air("modes", "room", f_max=200.0, room=lp.rooms.Box(4.0, 2.5, 5.0, at=(-2.0, -1.0)))
    assert scene.configuration == "cavity+room" and scene.settings["walls"] is None and scene._room.f_max == 200.0
    scene.set_air("modes", "room", f_max=150.0)                            # the room kept
    assert scene._room.f_max == 150.0 and scene.settings["room"].room.width == 4.0


def test_named_places_in_the_airs_are_settings(tmp_path):
    """Scene.selection: a named place in the airs (faces or a volume inside a box, of named surfaces only when given)
    is a setting of the scene — checked, in settings / restore, kept in a document and a generated script."""
    scene = _scene()
    scene.selection("front_faces", lp.Box(z=(api.Z_F - 0.001, None)), surfaces=["walls"])
    scene.selection("in_front", lp.Box(x=(0.0, W), y=(0.0, H), z=(api.Z_F, api.Z_F + 0.03)), of="volume")
    assert scene.selections["in_front"] == {"of": "volume", "box": {"x": [0.0, W], "y": [0.0, H],
                                                                    "z": [api.Z_F, api.Z_F + 0.03]}, "surfaces": None}
    assert scene.selections["front_faces"]["box"] == {"z": [api.Z_F - 0.001, None]}
    for bad, match in ((dict(of="volume", surfaces=["walls"], box=lp.Box(z=0.0)), "not with of='volume'"),
                       (dict(of="volume"), "needs a box"), (dict(box=lp.Box(r=(0, 1))), "x=, y=, z="),
                       (dict(box=lp.Box(z=0.0), of="faces"), "'surfaces' or 'volume'")):
        with pytest.raises(lp.errors.ModelError, match=match):
            scene.selection("x", **bad)
    with pytest.raises(lp.errors.ModelError, match="already names a part"):
        scene.selection("main", lp.Box(z=0.0))
    before = scene.settings
    scene.selection("in_front")                                               # (nothing given: removed)
    assert list(scene.selections) == ["front_faces"]
    scene.restore(before)
    assert list(scene.selections) == ["front_faces", "in_front"]
    from loudpy import schema                                                  # (the block a document holds)
    other = _scene()
    schema.build({"type": "Scene.selection", "params": {"name": "in_front", "of": "volume", "box": {
        "type": "Box", "params": {"x": [0.0, W], "y": [0.0, H], "z": [api.Z_F, api.Z_F + 0.03]}}}}, scene=other)
    assert other.selections["in_front"] == scene.selections["in_front"]

