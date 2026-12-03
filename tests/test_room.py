"""
Rooms (lp.rooms, lp.Scene.room): the absorption of a wall (Paris), the modes of an empty rectangular room against the
exact ones, the walls' admittance projected on the modes against the analytic integrals, the decay of a mode against
Sabine; a driver in a box in a room (slow): it meshes, solves, the room's walls damp its modes.
"""
import numpy as np
import pytest

import loudpy as lp
from loudpy.errors import ModelError
from loudpy.geometry import gmsh_session
from loudpy.geometry.meshing3d import mesh_volume
from loudpy.physics.modal import CavityModes
from loudpy.physics.room import AirModes, wall_matrices
from loudpy.scene.rooms import ROOM_WALLS, impedance_of, paris

C = 343.0


def test_absorption_of_a_wall():
    """α ↔ the real impedance of a locally reacting wall (Paris inverted), tables interpolated in log f, checks."""
    for a in (0.01, 0.1, 0.5, 0.9):
        assert paris(impedance_of(a)) == pytest.approx(a, rel=1e-9)
    assert impedance_of(0.05) > impedance_of(0.5)                        # the harder wall absorbs less
    small = lp.Absorption(0.02)
    assert small.beta([100.0])[0].real == pytest.approx(0.02 / 8, rel=0.05)   # α ≈ 8 β for a hard wall
    table = lp.Absorption({125: 0.1, 500: 0.4})
    assert table.alpha_at([250.0])[0] == pytest.approx(0.25, rel=1e-6)    # halfway in log f
    assert table.alpha_at([50.0, 4000.0]) == pytest.approx([0.1, 0.4])   # held beyond the ends
    z = lp.Absorption(impedance=5 + 2j)
    assert z.beta([1.0])[0] == pytest.approx(1 / (5 + 2j))
    with pytest.raises(ModelError, match="alpha or impedance"):
        lp.Absorption()
    with pytest.raises(ModelError, match="0 … 0.95"):
        lp.Absorption(0.99)
    with pytest.raises(ModelError, match="passive"):
        lp.Absorption(impedance=-1.0)


def _empty_room(room, f_max, tmp_path, per_wavelength=4.0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "room.msh"
    with gmsh_session() as g:
        g.model.add("room")
        occ = g.model.occ
        vol, obstacles, wall_of = room.solid(occ)
        if obstacles:
            vol = [t for d, t in occ.cut([(3, vol)], [(3, t) for t in obstacles])[0] if d == 3][0]
        occ.synchronize()
        mesh_volume(path, vol, lambda t: "room_" + (wall_of(t) or "other"), {}, C / f_max / per_wavelength)
    modes = CavityModes.from_msh(path, patch=[], surfaces=["room_*"])
    modes.solve(f_max, c=C)
    return modes


def test_an_empty_room_against_the_exact_modes(tmp_path):
    """A rectangular room: its FE modes against c/2 √((l/W)² + (m/H)² + (n/D)²); the walls' matrices ∫ψψ dS of the
    constant mode (S/V) and of the first axial mode ((S + 2A)/V); a uniform absorption damps the constant mode as
    Sabine's room (energy decay 2cβS/V = c·8β·S/4V)."""
    room = lp.rooms.Box(3.0, 2.5, 4.0, walls={"default": lp.Absorption(0.1)})
    modes = _empty_room(room, 120.0, tmp_path)
    exact = room.modes(120.0, C)
    n = min(len(exact), len(modes.freqs)) - 1
    np.testing.assert_allclose(modes.freqs[1:n], exact[1:n], rtol=0.01)
    assert set(modes.surfaces) == {f"room_{w}" for w in ROOM_WALLS}
    M = sum(wall_matrices(modes, modes.surfaces).values())
    assert M[0, 0] == pytest.approx(room.area / room.volume, rel=1e-9)
    k = int(np.argmin(np.abs(modes.freqs - C / 8.0)))                    # (0, 0, 1): along the 4 m depth
    assert M[k, k] == pytest.approx((room.area + 2 * 3.0 * 2.5) / room.volume, rel=2e-3)
    air = AirModes(np.zeros((0, len(modes.kappa2))), np.zeros((0, 0)), modes.kappa2,
                   walls={w[5:]: m for w, m in wall_matrices(modes, modes.surfaces).items()},
                   absorption={w: room.absorption(w) for w in ROOM_WALLS})
    beta = room.absorption("floor").beta([100.0])[0].real
    A = air.admittance(100.0)
    assert A[0, 0].real == pytest.approx(beta * room.area / room.volume, rel=1e-9)
    assert room.sabine(500.0) == pytest.approx(0.161 * room.volume / (0.1 * room.area))
    assert room.schroeder() == pytest.approx(2000 * np.sqrt(room.sabine(500.0) / room.volume))   # 330 Hz


def test_room_checks():
    with pytest.raises(ModelError, match="no wall 'roof'"):
        lp.rooms.Box(3, 2.5, 4, walls={"roof": lp.Absorption(0.1)})
    with pytest.raises(ModelError, match="takes an lp.Absorption"):
        lp.rooms.Box(3, 2.5, 4, walls={"floor": 0.1})
    with pytest.raises(ModelError, match="width must be > 0"):
        lp.rooms.Box(0, 2.5, 4)
    assert "rigid walls" in lp.rooms.Box(3, 2.5, 4).describe()
    room = lp.rooms.Box(3, 2.5, 4, at=(-1, -2))                          # the wall a point lies on (a click)
    assert room.wall_near((0.0, 2.5, 0.0)) == "ceiling" and room.wall_near((-1.0, 1.0, 0.5)) == "left"
    assert room.wall_near((0.0, 1.0, 0.0)) is None
    assert "ceiling α 0.6" in lp.rooms.Box(3, 2.5, 4, walls={"ceiling": lp.Absorption(0.6)}).describe()


@pytest.fixture(scope="module")
def driver(mesh_dir, cache_dir):
    from support import current_api as api
    api.driver_modes(mesh_dir, cache_dir)
    return lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1], f_max=3000.0, geometry=api.SPEAKER_GEO,
                                rear=api.REAR_PROFILE, front=api.FRONT_PROFILE)


@pytest.mark.slow
def test_a_sealed_box_in_a_room(driver, tmp_path, monkeypatch):
    """A sealed box in a small rigid room: below its first mode the room is pressurised, p = ρc² ΔV / V (the
    driver's front volume displacement over the room's air); absorbing walls take energy out (lower peaks). Its 3D
    view played from the file reads the room's mode shapes once (V4: each frame read them, 0.13 GB in a room of
    the examples, and made a float64 and a complex copy of them — 0.8 GB a frame on an 8 GB machine)."""
    from support import current_api as api
    W, H, D = api.BOX
    out = {}
    for alpha in (None, 0.4):
        walls = {} if alpha is None else {"default": lp.Absorption(alpha)}
        room = lp.rooms.Box(1.2, 1.0, 1.4, at=(-0.47, -1.1), walls=walls)
        scene = lp.Scene(lp.cabinets.Box(W, H, D), [driver.place("main", at=(W / 2, H / 2))])
        scene.cavity(mesh_size=(0.006, 0.03), f_max=3000.0, cache_modes=False).room(room, f_max=300.0)
        scene.mesh(tmp_path / str(alpha))
        f = np.r_[10.0, np.linspace(100.0, 300.0, 41)]
        store = tmp_path / "rigid.h5" if alpha is None else None
        out[alpha] = res = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve(f, store=store)
        assert "room" in res.attachments and len(res.room_frequencies) > 5
    rigid = out[None]
    rm = rigid.attachments["room"]
    dV = rigid.q[0, :len(rm["volume_disp"])] @ np.asarray(rm["volume_disp"])           # front volume displacement
    p = rigid.pressure(lp.Point(0.13, 0.6, 0.15)).values[0]
    assert abs(p) == pytest.approx(abs(rigid.scene["rho"] * rigid.scene["c"] ** 2 * dV / rm["meta"]["volume"]),
                                   rel=0.03)
    at = lp.Point(0.13, 0.6, 0.15)
    peak_rigid = np.max(np.abs(rigid.pressure(at).values[1:]))
    peak_damped = np.max(np.abs(out[0.4].pressure(at).values[1:]))
    assert peak_damped < 0.5 * peak_rigid
    field = rigid.room_field(200.0)
    assert field.values.shape == (len(rm["nodes"]),)
    from loudpy.plot.presets import presets  # the scene in layers: the room's walls and
    from loudpy.plot.scene3d import layered_view  # the cabinet in the room's SPL, the cavity's
    from loudpy.plot.spec import PlotSpec  # inside, the driver, the cut's outline
    spec = presets(rigid)["3D view: a cut, the surfaces, the drivers and walls"]
    v = layered_view(PlotSpec.from_dict({**spec, "at": {"f": {"index": 20}}}).resolve(rigid))
    spl = [ds for ds, kw, _ in v.items if kw.get("scalars") == "spl"]
    assert len(spl) >= 4                                              # room walls, cabinet, the cut, the cavity's
    assert max(float(np.ptp(np.asarray(ds.points), axis=0).max()) for ds in spl) > 1.0      # (the room's walls)
    room = [(ds, kw) for ds, kw, _ in v.items if kw.get("culling") == "front"]
    assert len(room) == 1 and room[0][1].get("lighting")              # the room seen from inside: the walls between
    c = np.asarray(room[0][0].cell_centers().points)                 # the camera and the scene culled, the others lit
    n = np.asarray(room[0][0].cell_data["Normals"])
    centre = 0.5 * (np.asarray(room[0][0].bounds[::2]) + np.asarray(room[0][0].bounds[1::2]))
    assert np.mean(np.einsum("ij,ij->i", n, c - centre) > 0) > 0.99   # (its normals outward: culling picks the near)
    whole = PlotSpec.from_dict({"quantity": "field", "field": "p+u"}).resolve(rigid)
    assert whole.view == "view3d"
    from loudpy.plot.where import places  # the room's walls, a part: from its modes
    assert "room walls" in places(rigid, "p") and any(n.startswith("room ") and n != "room walls"
                                                      for n in places(rigid, "p"))
    on = rigid.pressure(at=lp.On("room walls"))
    rows = np.unique(np.asarray(rigid.attachments["room"]["walls_tri"]).ravel())
    np.testing.assert_allclose(on.values[20], rigid.room_field(rigid.frequencies[20]).values[rows], rtol=1e-12)
    from loudpy.results import schema
    from loudpy.results.lazy import LazyArray
    monkeypatch.setattr(schema, "LAZY_ELEMENTS", 0)                   # (read as a large room's: on demand)
    loaded, reads, whole_array = lp.load(tmp_path / "rigid.h5"), [], LazyArray.__array__

    def counted(self, *a, **k):
        reads.append(self.name)
        return whole_array(self, *a, **k)
    monkeypatch.setattr(LazyArray, "__array__", counted)
    for i in (20, 21):                                                # two frames of a player
        layered_view(PlotSpec.from_dict({**spec, "at": {"f": {"index": i}}}).resolve(loaded))
    assert sum(n.endswith("room/psi") for n in reads) == 1, reads
    np.testing.assert_allclose(loaded.room_field(f[21]).values, rigid.room_field(f[21]).values, rtol=1e-12)


@pytest.mark.slow
def test_a_vented_box_in_a_room_and_its_document(driver, tmp_path):
    """A vented box in a room as one air (inside, port, room: the driver wetted on both faces); the scene as a
    document and a script, read back the same."""
    from support import current_api as api
    W, H, D = api.BOX
    box = lp.cabinets.Box(W, H, D, ports=(lp.cabinets.Port((0.04, 0.04), 0.012, 0.04),))
    room = lp.rooms.Box(3.0, 2.5, 4.0, at=(-1.4, -3.0), walls={"default": lp.Absorption({125: 0.05, 250: 0.1})})
    scene = lp.Scene(box, [driver.place("main", at=(W / 2 + 0.03, H / 2))]).room(room, f_max=150.0)
    assert scene.configuration == "room" and "Room 3 × 2.5 × 4 m" in scene.tree()
    doc = lp.Document.of(scene, name="room")
    assert doc.check() == [] and doc.scene["settings"][0]["type"] == "Scene.room"
    again = lp.Document.load(doc.save(tmp_path / "room.loudpy.json")).build()
    assert again.to_script() == scene.to_script() and "room=lp.rooms.Box(" in scene.to_script()
    assert [m["state"] for m in scene.mesh_files(tmp_path / "meshes") if m["what"] == "room"] == ["missing"]
    scene.mesh(tmp_path / "meshes")
    assert [m["state"] for m in scene.mesh_files() if m["what"] == "room"] == ["built"]
    res = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([40.0, 80.0, 120.0])
    p = res.spl(lp.Point(0.1, 1.2, 1.0)).values
    assert np.all(np.isfinite(p)) and np.all(p > 0)
    from loudpy.plot.spec import PlotSpec, options  # its plots, from the stored file too
    stored = lp.load(res.save(tmp_path / "vented.h5"))
    assert {"spl", "pressure", "field"} <= set(options(stored, {})["quantity"])
    for spec in lp.plot.presets(stored).values():
        PlotSpec.from_dict(spec).resolve(stored).shown()
    with pytest.raises(ModelError, match="above the room's f_max"):
        lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([200.0])
    with pytest.raises(ModelError, match="the open air or the room"):
        scene.copy().exterior()


def test_a_room_from_a_cad_file(tmp_path):
    """lp.rooms.Step: the room's air read from a file (its faces listed, absorption by index); its modes as the
    same Box room's; a block of furniture inside is cut from it."""
    room = lp.rooms.Box(3.0, 2.5, 4.0)
    for name, furniture in (("empty", False), ("sofa", True)):
        with gmsh_session() as g:
            g.model.add(name)
            occ = g.model.occ
            occ.addBox(0, 0, 0, 3.0, 2.5, 4.0)
            if furniture:
                occ.addBox(0.5, 0.0, 0.5, 1.8, 0.8, 0.9)
            occ.synchronize()
            g.option.setString("Geometry.OCCTargetUnit", "M")
            g.write(str(tmp_path / f"{name}.step"))
    step = lp.rooms.Step(str(tmp_path / "empty.step"), walls={"default": lp.Absorption(0.1), 2: lp.Absorption(0.5)})
    assert len(step.faces()) == 6 and step.absorption("face_2").alpha == 0.5 and step.absorption("face_0").alpha == 0.1
    assert step.wall_near(step.faces()[4]["centre"]) == "face_4" and step.wall_near((1.5, 1.2, 2.0)) is None
    lying = lp.rooms.Step(str(tmp_path / "empty.step"), rotate=(0, 0, 90))            # turned about z: x → y
    centres = np.array([f["centre"] for f in lying.faces()])
    assert centres[:, 1].max() == pytest.approx(3.0) and centres[:, 0].min() == pytest.approx(-2.5)
    modes = {}
    for key, r in (("box", room), ("step", step), ("sofa", lp.rooms.Step(str(tmp_path / "sofa.step")))):
        modes[key] = _empty_room(r, 100.0, tmp_path / key)
        if key != "box":
            assert sorted(modes[key].surfaces) == [f"room_face_{i}" for i in range(6)] or key == "sofa"
    exact = room.modes(100.0, 343.0)[1:8]                                # (each its own mesh: both to the exact)
    np.testing.assert_allclose(modes["step"].freqs[1:8], exact, rtol=0.01)
    np.testing.assert_allclose(modes["box"].freqs[1:8], exact, rtol=0.01)
    assert modes["sofa"].volume == pytest.approx(30.0 - 1.8 * 0.8 * 0.9, rel=1e-9)
    assert not np.allclose(modes["sofa"].freqs[1:6], modes["box"].freqs[1:6], rtol=1e-3)
