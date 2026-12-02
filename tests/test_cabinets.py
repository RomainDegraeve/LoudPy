"""
Ready-made cabinets (lp.cabinets) and scenes (lp.Scene.sealed_box / vented_box), default 3D views.

The geometry tests use a driver with profiles only (no modes); the slow test meshes and solves a scene from a
STEP file against the same box built by lp.cabinets.Box.
"""
import numpy as np
import pytest

import loudpy as lp
from loudpy.errors import MeshError, ModelError
from loudpy.geometry import gmsh_session
from support import current_api as api

W, H, D = api.BOX


def profile_driver():
    """A driver with straight wet profiles only (enough for the geometry): baffle radius 5 cm at Z_B, front 5.3 cm
    at Z_F, cone foot on the axis 2 cm behind the baffle."""
    rear = [np.array([[0.050, api.Z_B], [0.010, api.Z_B - 0.02]]), np.array([[0.010, api.Z_B - 0.02], [0.0, api.Z_B - 0.02]])]
    front = [np.array([[0.053, api.Z_F], [0.0, api.Z_F - 0.015]])]
    return lp.Driver(list(range(3)), rear, front, coil_nodes=[0], name="profiles")


def hand_box(occ):
    """The cabinet of tests/test_scene.py, written by hand."""
    inner = occ.addBox(0.0, 0.0, api.Z_B - D, W, H, D)
    outer = occ.addBox(0.0, 0.0, api.Z_B - D, W, H, D + (api.Z_F - api.Z_B))
    return lp.Cabinet(inner=inner, outer=outer)


def masses(cabinet):
    with gmsh_session() as g:
        g.model.add("m")
        occ = g.model.occ
        cab = cabinet(occ)
        occ.synchronize()
        return (occ.getMass(3, cab.inner), occ.getMass(3, cab.outer),
                np.array(occ.getBoundingBox(3, cab.outer)).reshape(2, 3))


def test_box_is_the_hand_written_cabinet():
    placed = [profile_driver().place("main", at=(W / 2, H / 2))]
    box = lp.cabinets.Box(W, H, D).for_drivers(placed)
    assert (box.front, box.front_face) == (api.Z_B, api.Z_F)                # the drivers set the front
    a, b = masses(box), masses(hand_box)
    assert a[0] == pytest.approx(b[0], rel=1e-12) and a[1] == pytest.approx(b[1], rel=1e-12)
    np.testing.assert_allclose(a[2], b[2], atol=1e-6)
    assert lp.cabinets.volume(lp.cabinets.Box(W, H, D), placed) == pytest.approx(W * H * D, rel=1e-12)
    np.testing.assert_allclose(box.corners().min(axis=0), [0, 0, api.Z_B - D], atol=1e-12)


def test_box_parts_and_checks():
    placed = [profile_driver().place("main", at=(0.15, 0.12))]
    port = lp.cabinets.Port(at=(0.05, 0.05), radius=0.02, length=0.06, wall=0.003)
    brace = lp.cabinets.Brace(y=0.08, thickness=0.015, depth=0.05)
    box = lp.cabinets.Box(W, H, D, depth_top=0.10, wall=0.015, braces=[brace], ports=[port])
    v = lp.cabinets.volume(box, placed)
    plain = lp.cabinets.volume(lp.cabinets.Box(W, H, D, depth_top=0.10), placed)
    assert plain == pytest.approx(W * H * 0.5 * (D + 0.10), rel=1e-12)       # slanted back
    wedge = W * 0.5 * 0.015 ** 2 * (D - 0.10) / H                          # the brace meets the slanted back
    removed = W * 0.015 * 0.05 + wedge + np.pi * ((0.023 ** 2 - 0.02 ** 2) * (0.06 - (api.Z_F - api.Z_B)) +
                                          0.02 ** 2 * (0.06 - (api.Z_F - api.Z_B)))
    assert v == pytest.approx(plain - removed, rel=1e-9)                     # brace, tube wall, bore
    assert 30 < port.tuning(v) < 300
    assert "1 port(s)" in box.describe() and "walls 0.015 m" in box.describe()
    with pytest.raises(ModelError, match="not on the front face"):
        lp.cabinets.Box(W, H, D, ports=[lp.cabinets.Port(at=(0.01, 0.05), radius=0.02, length=0.05)])
    with pytest.raises(ModelError, match="outside the inner height"):
        lp.cabinets.Box(W, H, D, braces=[lp.cabinets.Brace(y=H - 0.005, thickness=0.015)])
    with pytest.raises(ModelError, match="width must be > 0"):
        lp.cabinets.Box(0.0, H, D)
    with pytest.raises(ModelError, match="axis \\+z"):
        lp.cabinets.Box(W, H, D).for_drivers([profile_driver().place("side", at=(0.1, 0.1, 0.0), axis=(1, 0, 0))])
    with pytest.raises(ModelError, match="no front plane"):
        lp.cabinets.volume(lp.cabinets.Box(W, H, D))


def write_cad(path, box, placed, hole=True, inner_chamber=False):
    """The walls of `box` as a STEP file (metres), with the driver hole and the port bores cut through."""
    box = box.for_drivers(placed)
    with gmsh_session() as g:
        g.model.add("cad")
        occ = g.model.occ
        cab = box(occ)
        air = occ.cut([(3, cab.inner)], [(3, t) for t in cab.cuts])[0] if cab.cuts else [(3, cab.inner)]
        tools = air + [(3, t) for t in cab.openings]
        if hole:
            for d in placed:
                x, y, _ = d.frame.origin
                tools.append((3, occ.addCylinder(x, y, d.driver.z_baffle - 1e-3, 0, 0, 0.01, d.driver.r_rear)))
        walls, _ = occ.cut([(3, cab.outer)], tools)
        if inner_chamber:                                    # a sealed hollow brace: a second closed void
            shell = occ.addBox(0.02, 0.15, api.Z_B - 0.10, 0.06, 0.04, 0.06)
            hollow = occ.addBox(0.025, 0.155, api.Z_B - 0.095, 0.05, 0.03, 0.05)
            sh, _ = occ.cut([(3, shell)], [(3, hollow)])
            walls, _ = occ.fuse(walls, sh)
        occ.synchronize()
        g.option.setString("Geometry.OCCTargetUnit", "M")
        g.write(str(path))
    return path


def test_step_cabinet_finds_the_inside(tmp_path):
    placed = [profile_driver().place("main", at=(0.15, 0.12))]
    port = lp.cabinets.Port(at=(0.05, 0.05), radius=0.02, length=0.06, wall=0.003)
    box = lp.cabinets.Box(W, H, D, depth_top=0.10, wall=0.015, braces=[lp.cabinets.Brace(0.08, 0.015, 0.05)],
                          ports=[port])
    cad = write_cad(tmp_path / "box.step", box, placed)
    bore = [lp.cabinets.Port(port.at, port.radius, port.length, wall=0)]
    step = lp.cabinets.Step(cad, openings=bore)
    assert lp.cabinets.volume(step, placed) == pytest.approx(lp.cabinets.volume(box, placed), rel=1e-9)
    assert lp.cabinets.volume(lp.cabinets.Step(write_cad(tmp_path / "sealed.step", lp.cabinets.Box(W, H, D, wall=0.01),
                                                         placed)), placed) == pytest.approx(W * H * D, rel=1e-9)
    with pytest.raises(MeshError, match="no closed inside air"):              # the port is not named
        lp.cabinets.volume(lp.cabinets.Step(cad), placed)
    with pytest.raises(MeshError, match="no closed inside air"):              # the bottom needs the ground
        lp.cabinets.volume(lp.cabinets.Step(cad, openings=bore, ground=None), placed)
    with pytest.raises(MeshError, match="no closed inside air"):              # the file is 1 cm off the drivers
        lp.cabinets.volume(lp.cabinets.Step(cad, openings=bore, translate=(0, 0, 0.01)), placed)
    with pytest.raises(MeshError, match="the inside air|inside the cabinet"):  # moved back: hole closed by the panel
        lp.cabinets.volume(lp.cabinets.Step(write_cad(tmp_path / "nohole.step", box, placed, hole=False),
                                            openings=bore, translate=(0, 0, 0.0005)), placed)
    two = write_cad(tmp_path / "two.step", lp.cabinets.Box(W, H, D, wall=0.01), placed, inner_chamber=True)
    with pytest.raises(MeshError, match="2 separate inside voids"):
        lp.cabinets.volume(lp.cabinets.Step(two), placed)
    v = lp.cabinets.volume(lp.cabinets.Step(two, inner=(0.2, 0.05, api.Z_B - 0.05)), placed)
    assert v == pytest.approx(W * H * D - 0.06 * 0.04 * 0.06, rel=1e-9)
    main, chamber = (0.2, 0.05, api.Z_B - 0.05), (0.05, 0.17, api.Z_B - 0.07)       # several voids: a point in each
    both = lp.cabinets.Step(two, inner=[main, chamber])
    assert both.inner_points() == [main, chamber]
    assert lp.cabinets.volume(both, placed) == pytest.approx(v + 0.05 * 0.03 * 0.05, rel=1e-9)
    with pytest.raises(MeshError, match="same inside void"):
        lp.cabinets.volume(lp.cabinets.Step(two, inner=[main, (0.2, 0.06, api.Z_B - 0.05)]), placed)
    with pytest.raises(MeshError, match="in no closed inside void"):
        lp.cabinets.volume(lp.cabinets.Step(two, inner=[main, (0.05, 0.17, api.Z_B + 0.5)]), placed)
    with pytest.raises(ModelError, match="a point"):
        lp.cabinets.Step(two, inner=[(0.1, 0.2)])
    with pytest.raises(ModelError, match="not found"):
        lp.cabinets.Step(tmp_path / "missing.step")
    a, b = lp.cabinets.Step(cad, openings=bore).signature(), lp.cabinets.Step(cad, openings=bore, scale=1.0).signature()
    assert a == b and a != lp.cabinets.Step(cad, openings=bore, translate=(0, 0, 1e-3)).signature()


def test_ready_made_scenes_and_parameters(tmp_path):
    hp = profile_driver()
    sealed = lp.Scene.sealed_box(lp.cabinets.Box(W, H, D), hp, at=(0.15, 0.12), f_max=2500)
    assert sealed.configuration == "cavity" and sealed._cavity_spec.f_max == 5000.0
    radiating = lp.Scene.sealed_box(lp.cabinets.Box(W, H, D), hp, at=(0.15, 0.12), f_max=2500, radiating=True)
    assert radiating.configuration == "cavity+exterior"
    assert radiating._open_spec.bands == [(20.0, 1000.0), (1000.0, 2000.0), (2000.0, 2500.0)]
    vented = lp.Scene.vented_box(lp.cabinets.Box(W, H, D, ports=[lp.cabinets.Port((0.05, 0.05), 0.02, 0.06)]), hp,
                                 at=(0.15, 0.12))
    assert vented.configuration == "merged" and "Box 0.26 × 0.2 × 0.15 m inside" in vented.tree()
    vented.check()                                                     # (merged: the port is part of the air)
    ported = lp.cabinets.Box(W, H, D, ports=[lp.cabinets.Port((0.05, 0.05), 0.02, 0.06)])
    for closed in (lp.Scene(ported, [hp.place("main", at=(0.15, 0.12))]).cavity(),          # its port would be closed
                   lp.Scene(ported, [hp.place("main", at=(0.15, 0.12))]).cavity().exterior()):
        with pytest.raises(ModelError, match="1 opening.*merged\\(\\)"):
            closed.check()
        with pytest.raises(ModelError, match="1 opening"):
            closed.mesh(tmp_path / closed.configuration.replace("+", "_"))
    with pytest.raises(ModelError, match="1 opening"):
        lp.Scene.sealed_box(ported, hp, at=(0.15, 0.12)).check()
    with pytest.raises(ModelError, match="at=\\(x, y\\)"):
        lp.Scene.sealed_box(lp.cabinets.Box(W, H, D), hp)
    # a parameter in the box: resolved for meshing, part of the mesh signature
    scene = lp.Scene(lp.cabinets.Box(lp.P("w"), H, D), [hp.place("main", at=(0.15, 0.12))],
                     parameters=lp.Parameters(w=W)).cavity()
    other = scene.with_parameters(w=W + 0.02)
    assert scene._cabinet().width == W and other._cabinet().width == W + 0.02
    assert scene._signature("cavity") != other._signature("cavity")
    assert "0.26 × 0.2" in scene.tree()


def test_a_driver_of_its_own_mesh_size():
    """lp.Driver(mesh_size=): the air elements on its faces (the scene's when smaller), held over a proportionally
    thinner layer; it changes the scene's mesh signature."""
    small, plain = profile_driver(), profile_driver()
    small.mesh_size = 0.001
    scene = lp.Scene(lp.cabinets.Box(W, H, D), [plain.place("a", at=(0.07, 0.1)), small.place("b", at=(0.19, 0.1))])
    assert scene._driver_ramp(0, 0.004, (0.01, 0.15)) == (0.004, 0.01, 0.15)
    assert scene._driver_ramp(1, 0.004, (0.01, 0.15)) == pytest.approx((0.001, 0.0025, 0.15))
    assert scene._driver_ramp(1, 0.0005, (0.01, 0.15)) == pytest.approx((0.0005, 0.01, 0.15))
    other = lp.Scene(lp.cabinets.Box(W, H, D), [plain.place("a", at=(0.07, 0.1)), plain.place("b", at=(0.19, 0.1))])
    assert scene._signature("cavity") != other._signature("cavity")
    with pytest.raises(ModelError, match="mesh_size"):
        lp.Driver(list(range(3)), plain.rear, plain.front, coil_nodes=[0], mesh_size=-1.0)


def test_default_cameras():
    cams = lp.plot.default_cameras([[0, 0, -0.2], [0.3, 0.4, 0.03]], drivers=[(0.15, 0.2, 0.0)])
    assert len(cams) == 6 and all(isinstance(c, lp.plot.Camera) for c in cams.values())
    left = cams["front left (cut side)"]
    assert left.position[0] < 0.0 and left.position[2] > 0.03 and left.focus == pytest.approx((0.15, 0.2, -0.085))
    assert cams["close-up on the driver (cut side)"].focus == pytest.approx((0.15, 0.2, 0.0))


@pytest.mark.slow
def test_step_scene_like_the_box(tmp_path, mesh_dir, cache_dir):
    """A real driver in a sealed box from a STEP file: same cavity and response as the lp.cabinets.Box (other
    mesh: within the discretisation)."""
    api.driver_modes(mesh_dir, cache_dir)
    hp = lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1, 2], f_max=5000.0, geometry=api.SPEAKER_GEO,
                              rear=api.REAR_PROFILE, front=api.FRONT_PROFILE)
    placed = [hp.place("main", at=(W / 2, H / 2))]
    box = lp.cabinets.Box(W, H, D, wall=0.01)
    cad = write_cad(tmp_path / "box.step", box, placed)
    out = {}
    for name, cab in (("box", box), ("step", lp.cabinets.Step(cad))):
        scene = lp.Scene.sealed_box(cab, hp, at=(W / 2, H / 2), f_max=1500)
        scene.cavity(mesh_size=(0.006, 0.03), f_max=3000.0, eta=0.02, cache_modes=False)
        scene.mesh(tmp_path / name)
        out[name] = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([100.0, 400.0])
    a, b = out["box"], out["step"]
    np.testing.assert_allclose(b.cavity_frequencies[:6], a.cavity_frequencies[:6], rtol=2e-3)
    np.testing.assert_allclose(np.abs(b.driver("main").excursion().values),
                               np.abs(a.driver("main").excursion().values), rtol=2e-3)


def test_mounts_on_the_panels():
    """lp.Mount: a driver on any panel of a Box, flush / surface / recessed / rear; the panel opened for it."""
    d, t = profile_driver(), api.Z_F - api.Z_B
    old = [d.place("main", at=(W / 2, H / 2))]
    same = [d.place("main", mount=lp.Mount("front"))]                       # front panel as thick as the driver
    box = lp.cabinets.Box(W, H, D, front=api.Z_B, front_wall=t).for_drivers(same)
    np.testing.assert_allclose(same[0].frame.origin, old[0].frame.origin, atol=1e-12)
    assert lp.cabinets.volume(box) == pytest.approx(lp.cabinets.volume(lp.cabinets.Box(W, H, D), old), rel=1e-12)
    assert lp.Mount("front", cutout=0.06).hole_radius(d) == 0.06 and lp.Mount("front").bore_radius(d) == 0.055

    box = lp.cabinets.Box(W, H, D, front=api.Z_B, front_wall=0.018, wall=0.018)
    r_r, r_b = 0.052, 0.055                                     # hole, bore: baffle / front radius + 2 mm clearance
    full = masses(box.for_drivers([d.place("main", mount=lp.Mount("front"))]))[1]
    for kind, kw, hole, bore in (("flush", {}, 0.018 - t, 0.0), ("surface", {}, 0.018, 0.0),
                                 ("recessed", {"depth": 0.005}, 0.018 - 0.005 - t, 0.005),
                                 ("rear", {}, 0.0, 0.018)):
        b = box.for_drivers([d.place("main", mount=lp.Mount("front", type=kind, **kw))])
        assert lp.cabinets.volume(b) - W * H * D == pytest.approx(np.pi * r_r ** 2 * hole, rel=1e-9, abs=1e-12)
        assert full - masses(b)[1] == pytest.approx(np.pi * r_b ** 2 * bore, rel=1e-6, abs=1e-12)

    slanted = lp.cabinets.Box(W, H, D, depth_top=0.12, wall=0.018, front_wall=0.018)
    top = [d.place("tw", mount=lp.Mount("top", tilt=15))]                   # tilted toward the back (+v)
    slanted.for_drivers(top)
    np.testing.assert_allclose(top[0].frame.rotation[:, 2], [0, np.cos(np.radians(15)), -np.sin(np.radians(15))],
                               atol=1e-12)
    back = [d.place("b", mount=lp.Mount("back"))]
    slanted.for_drivers(back)
    n = np.array([0.0, D - 0.12, -H]) / np.hypot(D - 0.12, H)               # the slanted back's normal
    np.testing.assert_allclose(back[0].frame.rotation[:, 2], n, atol=1e-12)
    for name in ("front", "back", "left", "right", "top", "bottom"):           # each panel: a frame seen from outside
        f = replace_box(slanted).panel(name)
        np.testing.assert_allclose(np.cross(f.u, f.v), f.normal, atol=1e-12)
        assert all(np.min(np.linalg.norm(replace_box(slanted).corners() - c, axis=1)) < 1e-9 for c in f.corners)
    assert "tilted 20°" in lp.Mount("top", tilt=20).describe()


def replace_box(box):
    from dataclasses import replace
    return replace(box, front=0.0, front_face=0.018)


def test_mount_checks():
    d = profile_driver()
    box = lp.cabinets.Box(W, H, D, wall=0.018, front_wall=0.018)
    with pytest.raises(ModelError, match="not inside the front panel"):
        box.for_drivers([d.place("a", mount=lp.Mount("front", at=(0.12, 0.0)))])
    with pytest.raises(ModelError, match="overlap on the front panel"):
        box.for_drivers([d.place("a", mount=lp.Mount("front", at=(-0.04, 0.0))),
                         d.place("b", mount=lp.Mount("front", at=(0.04, 0.0)))])
    with pytest.raises(ModelError, match="use type 'rear'"):
        box.for_drivers([d.place("a", mount=lp.Mount("front", type="recessed", depth=0.02))])
    with pytest.raises(ModelError, match="smaller tilt"):                    # 53 mm × sin 30° > 18 mm
        box.for_drivers([d.place("a", mount=lp.Mount("front", tilt=30))])
    with pytest.raises(ModelError, match="runs into another wall"):          # on the outer face, not the inner one
        box.for_drivers([d.place("a", mount=lp.Mount("top", at=(0.0, -(D / 2 + 0.018) + 0.06)))])
    with pytest.raises(ModelError, match="'surface' mount lies on the panel"):
        lp.Mount("top", type="surface", tilt=10)
    with pytest.raises(ModelError, match="no driver on its bottom"):
        box.for_drivers([d.place("a", mount=lp.Mount("bottom"))])
    with pytest.raises(ModelError, match="no panel 'side'"):
        box.for_drivers([d.place("a", mount=lp.Mount("side"))])
    with pytest.raises(ModelError, match="no thickness"):
        lp.cabinets.Box(W, H, D, wall=0.0, front_wall=0.018).for_drivers([d.place("a", mount=lp.Mount("top"))])
    lp.cabinets.Box(W, H, D, wall=0.0, front_wall=0.018).for_drivers([d.place("a", mount=lp.Mount("top",
                                                                                                 type="surface"))])
    with pytest.raises(ModelError, match="tilt"):
        lp.Mount("top", tilt=70)
    with pytest.raises(ModelError, match="only for type 'recessed'"):
        lp.Mount("front", depth=0.01)
    with pytest.raises(ModelError, match="type is one of"):
        lp.Mount("front", type="glued")
    with pytest.raises(ModelError, match="cabinet builder or a STEP cabinet"):
        lp.Scene(hand_box, [d.place("a", mount=lp.Mount("front"))])


@pytest.mark.slow
def test_mounted_drivers_mesh_and_solve(tmp_path, mesh_dir, cache_dir):
    """A real driver mounted tilted on the top panel, and behind the front panel (rear, with a chamfer): the inside
    and outside air mesh, the cone moves as in the same box with the driver on the front (the box's stiffness rules
    at 100 Hz), and it radiates."""
    api.driver_modes(mesh_dir, cache_dir)
    hp = lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1, 2], f_max=5000.0, geometry=api.SPEAKER_GEO,
                              rear=api.REAR_PROFILE, front=api.FRONT_PROFILE)
    box = lp.cabinets.Box(W, H, D, wall=0.018, front_wall=0.018)
    out = {}
    for name, mount in (("front", lp.Mount("front")), ("top", lp.Mount("top", at=(0.0, 0.01), tilt=15)),
                        ("rear", lp.Mount("front", type="rear", chamfer=0.004))):
        scene = lp.Scene(box, [hp.place("main", mount=mount)])
        scene.cavity(mesh_size=(0.008, 0.03), f_max=2000.0, eta=0.02, cache_modes=False)
        scene.exterior(bands=[(20.0, 400.0)], driver_size=0.008, max_size=0.07, margin=0.04)
        scene.mesh(tmp_path / name)
        out[name] = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([100.0])
    x = {k: np.abs(r.driver("main").excursion().values[0]) for k, r in out.items()}
    assert x["top"] == pytest.approx(x["front"], rel=0.03) and x["rear"] == pytest.approx(x["front"], rel=0.03)
    for r in out.values():
        p = r.pressure(lp.Point(W / 2, H + 0.3, 0.3)).values
        assert np.all(np.isfinite(p)) and np.all(np.abs(p) > 0)


def test_mount_with_parameters():
    """An lp.Mount holding lp.P references is placed per run, with the scene's values."""
    d = profile_driver()
    scene = lp.Scene(lp.cabinets.Box(W, H, D, wall=0.018, front_wall=lp.P("t")),
                     [d.place("a", mount=lp.Mount("top", at=(lp.P("u"), 0.0)))], parameters=lp.Parameters(u=0.03, t=0.02))
    cab = scene.resolved_cabinet()                                     # (as the mesh draws it)
    assert cab.front_face - cab.front == pytest.approx(0.02) and len(cab.holes) == 1
    assert scene.drivers[0].frame.origin[0] == pytest.approx(W / 2 + 0.03)
    scene.parameters = lp.Parameters(u=-0.03, t=0.02)
    scene.resolved_cabinet()
    assert scene.drivers[0].frame.origin[0] == pytest.approx(W / 2 - 0.03)


def test_easy_positions_on_a_panel():
    """at measured from an edge or a corner; the allowed area is what the checks accept; a point of the box gives its
    panel and place (a click); refusals say where the driver may go."""
    d = profile_driver()
    box = replace_box(lp.cabinets.Box(W, H, D, wall=0.018, front_wall=0.018))
    front = box.panel("front")
    u0, u1, v0, v1 = front.extent()
    assert (u1 - u0, v1 - v0) == pytest.approx((W + 0.036, H + 0.018))
    top = lp.Mount("front", at=(0.0, 0.08), origin="top")                     # centred, 8 cm below the top edge
    np.testing.assert_allclose(top.uv(front), [0.0, v1 - 0.08])
    corner = lp.Mount("front", at=(0.12, 0.15), origin="bottom left")
    np.testing.assert_allclose(corner.uv(front), [u0 + 0.12, v0 + 0.15])
    for origin in ("centre", "right", "top right", "bottom"):                  # at_of inverts uv_of
        uv = np.array([0.031, -0.017])
        np.testing.assert_allclose(lp.Mount.uv_of(front, lp.Mount.at_of(front, uv, origin), origin), uv, atol=1e-6)
    m = lp.Mount("front")
    poly = m.allowed(front, d)
    r, rh, inner = m.footprint(d), m.hole_radius(d), front.polygon(inner=True)
    lo = np.maximum([u0 + r, v0 + r], inner.min(axis=0) + rh)                  # its flange inside the outer face,
    hi = np.minimum([u1 - r, v1 - r], inner.max(axis=0) - rh)                  # its hole inside the inner one
    np.testing.assert_allclose(poly.min(axis=0), lo, atol=1e-9)
    np.testing.assert_allclose(poly.max(axis=0), hi, atol=1e-9)
    tight = m.allowed(box.panel("top"), d)                                     # on the top: off the front panel
    inner = box.panel("top").polygon(inner=True)
    assert tight[:, 1].min() >= inner[:, 1].min() + m.hole_radius(d) - 1e-9
    for uv in tight:                                                           # every corner of the area fits
        box.for_drivers([d.place("a", mount=m.moved(box.panel("top"), uv * 0.999))])
    with pytest.raises(ModelError, match="a from .* to .* m, b from"):          # the refusal says where it may go
        box.for_drivers([d.place("a", mount=lp.Mount("front", at=(0.01, 0.02), origin="top left"))])
    name, uv = box.locate(front.point((0.05, -0.02)))                          # a click on the front face
    assert name == "front" and uv == pytest.approx((0.05, -0.02))
    side = box.panel("right")
    name, uv = box.locate(side.point((0.01, 0.03)) + 1e-5 * side.normal)
    moved = lp.Mount("front", origin="top").moved(box.panel(name), uv)
    assert name == "right" and moved.panel == "right" and moved.uv(side) == pytest.approx([0.01, 0.03], abs=1e-6)
    assert box.locate((W / 2, H / 2, -D / 2)) is None                           # inside: no panel
    assert "from the top" in lp.Mount("front", at=(0, 0.08), origin="top").describe()
    with pytest.raises(ModelError, match="origin is one of"):
        lp.Mount("front", origin="middle")


def write_faces(path, lo, hi, wire=False):
    """The six faces of a box (lo, hi corners) as a STEP file of faces (wire=True: of its twelve edges only)."""
    with gmsh_session() as g:
        g.model.add("faces")
        occ = g.model.occ
        b = occ.addBox(*lo, *np.subtract(hi, lo))
        occ.synchronize()
        occ.remove([(3, b)])                                            # its faces stay
        occ.synchronize()
        if wire:
            occ.remove(g.model.getEntities(2))
            occ.synchronize()
        g.option.setString("Geometry.OCCTargetUnit", "M")
        g.write(str(path))
    return path


def test_a_cabinet_made_of_faces(tmp_path):
    """lp.cabinets.Step of a file of faces (a surface model: the panels without thickness) or of curves (their closed
    loops filled): the inside air enclosed, the same as the Box; its panels are its faces, of no measured thickness."""
    placed = [profile_driver().place("main", at=(W / 2, H / 2))]
    box = lp.cabinets.Box(W, H, D)
    for wire in (False, True):
        path = write_faces(tmp_path / f"faces_{wire}.step", (0.0, 0.0, api.Z_B - D), (W, H, api.Z_B), wire)
        step = lp.cabinets.Step(path, ground=None)
        assert step.made_of_faces()
        assert lp.cabinets.volume(step, placed) == pytest.approx(lp.cabinets.volume(box, placed), rel=1e-9)
    inner, outer, _ = masses(step.for_drivers(placed))
    assert outer == pytest.approx(inner + np.pi * 0.053 ** 2 * (api.Z_F - api.Z_B), rel=1e-6)   # + the driver's plug
    centres = np.array([[W / 2, H / 2, api.Z_B], [0.0, H / 2, api.Z_B - D / 2], [W / 2, H, api.Z_B - D / 2]])
    normals = np.array([[0, 0, -1.0], [1.0, 0, 0], [0, -1.0, 0]])
    labels, thickness = step.wall_panels(centres, normals)
    assert len(set(labels)) == 3 and None not in labels and all(v is None for v in thickness.values())
    with pytest.raises(ModelError, match="made of faces"):
        lp.cabinets.volume(lp.cabinets.Step(path, openings=[(0.1, 0.1, 0.0)]), placed)
    upright = write_faces(tmp_path / "z_up.step", (0.0, -api.Z_B, 0.0), (W, D - api.Z_B, H))   # drawn with z up
    stood = lp.cabinets.Step(upright, ground=None, rotate=(-90, 0, 0))                     # (x, y, z) → (x, z, −y)
    assert lp.cabinets.volume(stood, placed) == pytest.approx(lp.cabinets.volume(box, placed), rel=1e-9)
    assert "rotate=(-90.0, 0.0, 0.0)" in stood.signature() and "rotate" not in step.signature()
    with pytest.raises(ModelError, match="three angles"):
        lp.cabinets.Step(path, rotate=(90,))


@pytest.mark.slow
def test_walls_of_a_cabinet_made_of_faces(tmp_path, mesh_dir, cache_dir):
    """Elastic walls on a cabinet of faces: each face a panel, its thickness given (none is measured); the response
    as the same Box's with the same walls; a panel of its own (lp.cabinets.Panel by face index)."""
    api.driver_modes(mesh_dir, cache_dir)
    hp = lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1], f_max=3000.0, geometry=api.SPEAKER_GEO,
                              rear=api.REAR_PROFILE, front=api.FRONT_PROFILE)
    faces = lp.cabinets.Step(write_faces(tmp_path / "faces.step", (0.0, 0.0, api.Z_B - D), (W, H, api.Z_B)),
                             ground=None)
    out = {}
    for name, cab in (("box", lp.cabinets.Box(W, H, D)), ("faces", faces)):
        scene = lp.Scene(cab, [hp.place("main", at=(W / 2, H / 2))])
        scene.cavity(mesh_size=(0.008, 0.03), f_max=2000.0, cache_modes=False).walls("MDF", thickness=0.018)
        scene.mesh(tmp_path / name)
        out[name] = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([80.0, 200.0])
    np.testing.assert_allclose(np.abs(out["faces"].driver("main").excursion().values),
                               np.abs(out["box"].driver("main").excursion().values), rtol=2e-3)
    scene = lp.Scene(faces, [hp.place("main", at=(W / 2, H / 2))])
    scene.cavity(mesh_size=(0.008, 0.03), f_max=2000.0, cache_modes=False).walls("MDF", thickness=None)
    scene.mesh(tmp_path / "unknown")
    with pytest.raises(ModelError, match="no thickness measured"):
        lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([80.0])
    scene.walls("MDF", thickness=0.018, panels={0: lp.cabinets.Panel(thickness=0.03)})
    res = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([80.0])
    assert np.all(np.isfinite(res.driver("main").excursion().values))


def test_mounts_on_a_step_cabinet(tmp_path):
    """lp.Mount on a STEP cabinet: its flat panels (faces of a file of faces; outer faces of wall solids, their
    thickness measured), a point of the cabinet located on its panel, the panel opened for the driver."""
    d = profile_driver()
    faces = lp.cabinets.Step(write_faces(tmp_path / "faces.step", (0.0, 0.0, api.Z_B - D), (W, H, api.Z_B)),
                             ground=None)
    assert sorted(faces.panels()) == [f"face_{i}" for i in range(6)]
    name, uv = faces.locate((W / 2 + 0.02, H, api.Z_B - D / 2))          # on the top face
    top = faces.panel(name)
    np.testing.assert_allclose(top.normal, [0, 1, 0], atol=1e-9)
    assert top.thickness == 0.0 and uv == pytest.approx((0.02, 0.0), abs=1e-9)
    placed = [d.place("tw", mount=lp.Mount(name, at=(0.02, 0.0), type="surface"))]
    with_tw = faces.for_drivers(placed)
    np.testing.assert_allclose(placed[0].frame.rotation[:, 2], [0, 1, 0], atol=1e-9)
    assert len(with_tw.holes) == 1 and lp.cabinets.volume(with_tw) > W * H * D - 1e-9
    with pytest.raises(ModelError, match="no thickness"):                # a face has none: no flush mount
        faces.for_drivers([d.place("tw", mount=lp.Mount(name))])
    with pytest.raises(ModelError, match="no panel 'front'"):
        faces.for_drivers([d.place("tw", mount=lp.Mount("front", type="surface"))])

    box = lp.cabinets.Box(W, H, D, wall=0.012)                            # a cabinet of wall solids
    plain = [d.place("main", at=(W / 2, H / 2))]
    solid = lp.cabinets.Step(write_cad(tmp_path / "walls.step", box, plain))
    name, uv = solid.locate((W / 2, H + 0.012, api.Z_B - D / 2))         # on the top's outer face
    top = solid.panel(name)
    assert name.startswith("solid_") and top.thickness == pytest.approx(0.012, rel=1e-3)
    np.testing.assert_allclose(top.normal, [0, 1, 0], atol=1e-9)
    assert solid.locate((W / 2, H, api.Z_B - D / 2)) is None              # the top's inner face: no panel
    mounted = [plain[0], d.place("tw", mount=lp.Mount(name, at=(uv[0], uv[1])))]
    opened = solid.for_drivers(mounted)
    assert lp.cabinets.volume(opened) == pytest.approx(lp.cabinets.volume(solid, plain) + np.pi * 0.052 ** 2 *
                                                       (0.012 - (api.Z_F - api.Z_B)), rel=1e-3)
