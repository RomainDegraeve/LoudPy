"""
No silent answers (REVIEW-2026-12-01, phase Q1): each case gave a plausible wrong number, a lost file or a deep,
unreadable failure — and each test here failed before its fix.

    numbers     the spectrum's mean (K8), a document's parameters named like tags (K7), a coil along one direction
                (K9), every coil edge in the transient (K10), a consistent first step (K11), scenes that share a
                driver list (K13), a builder cabinet's values in its signature (K14), 3D components x, y, z (K6),
                every acoustic mode of the band (K4), the scene's speed of sound in its exterior (K1), a cached
                cavity basis solved to the f_max asked (K2), scene modes above a basis refused (K3)
"""
import json
import shutil

import numpy as np
import pytest

import loudpy as lp
from loudpy.results.data import Data
from support import current_api as api
from test_scene import box_cabinet


@pytest.fixture(scope="module")
def driver(mesh_dir, cache_dir):
    """The scene tests' driver (tests/test_scene.py)."""
    api.driver_modes(mesh_dir, cache_dir)
    return lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1, 2], f_max=5000.0, geometry=api.SPEAKER_GEO,
                                rear=api.REAR_PROFILE, front=api.FRONT_PROFILE)


# ── numbers ───────────────────────────────────────────────────────────────────
def test_the_spectrum_keeps_the_mean_once():
    """0.5 + sin(2π 50 t): a mean of 0.5 (not doubled), an amplitude of 1 at 50 Hz; the Nyquist bin of an even
    count not doubled either."""
    fs, n = 1000.0, 1000
    t = np.arange(n) / fs
    for x, at, want in [(0.5 + np.sin(2 * np.pi * 50 * t), [0.0, 50.0], [0.5, 1.0]),
                        (0.25 * np.cos(np.pi * fs * t), [fs / 2], [0.25])]:
        s = Data(x, {"t": t}, "u").spectrum(start=0.0, window=None)
        f = np.asarray(s.coords["f"])
        for fi, w in zip(at, want):
            assert abs(s.values[np.argmin(abs(f - fi))]) == pytest.approx(w, rel=1e-9)


def test_parameters_named_like_tags_are_kept():
    """lp.Parameters(P=2.0, h=1e-3) and Parameters(complex=…) were read back as lp.P(2.0) or a complex number,
    the other values lost; tags are read only when the keys are exactly theirs."""
    param = next(p for p in lp.schema.block("Model").params if p.name == "parameters")
    for given in ({"P": 2.0, "h": 1e-3}, {"P": 2.0}, {"complex": 3.0, "type": 1.0}, {"type": 2.0, "params": 1.0}):
        assert lp.schema.from_value(given, param) == given
    assert lp.schema.from_value({"P": "h", "scale": 2.0}) == lp.P("h", 2.0)
    assert lp.schema.from_value({"complex": [1.0, 2.0]}) == 1 + 2j
    assert lp.schema.from_value({"P": 2.0, "h": 1.0}) == {"P": 2.0, "h": 1.0}       # (not a reference: a number)
    model = lp.Model(api.PLATE_GEO, parameters=lp.Parameters(P=2.0, h=1e-3))
    doc = lp.Document.from_dict(json.loads(json.dumps(lp.Document.of(model, [], name="d").to_dict())))
    back = doc.build()
    back = back[0] if isinstance(back, tuple) else back
    assert dict(back.parameters) == {"P": 2.0, "h": 1e-3}


def test_a_coil_drives_along_one_direction():
    with pytest.raises(lp.errors.ModelError, match="one direction"):
        lp.Coil("drive", direction="rz")
    assert lp.Coil("drive", direction="r").direction == "r"


def _split_coil_model(mesh_dir, tmp_path):
    """The speaker with its coil given as two lp.Coil items (the edges below and above the coil's middle node),
    on a copy of the committed mesh."""
    from loudpy.physics.registry import select
    one = api._meshed(api.speaker_model(), mesh_dir, api._speaker_tag(1e-3, False, False))
    coil = select(lp.Transient(one, drive=lp.Force(np.zeros(3), fs=1e3))._parts(), "coil")[0]
    pos = {int(t): i for i, t in enumerate(coil.node_tags)}
    corners = np.unique([t for e in np.asarray(coil.edges) for t in e[:2]])     # (an edge's two end nodes)
    z = np.unique(np.round([np.asarray(coil.node_coords)[pos[int(t)], 1] for t in corners], 12))
    zm = z[len(z) // 2]                                               # (a corner: each edge on one side of it)
    two = lp.Model(api.SPEAKER_GEO, api.MATERIALS)                   # (api.speaker_model, its coil in two items)
    two.add([lp.Solid(n, m, mesh_size=1e-3) for n, m in api.SPEAKER_PARTS],
            lp.Clamped("interface_constrained_rz"), lp.Clamped("interface_constrained_r", dofs="r"),
            lp.Coil("lower", on=lp.Group("interface_forced") & lp.Box(z=(-1.0, zm + 1e-9))),
            lp.Coil("upper", on=lp.Group("interface_forced") & lp.Box(z=(zm - 1e-9, 1.0))),
            lp.FluidStructure("interface_acou_meca_front"))
    name = api._speaker_tag(1e-3, False, False)
    for suffix in (".msh", ".msh.json"):
        if (mesh_dir / f"{name}{suffix}").exists():
            shutil.copy(mesh_dir / f"{name}{suffix}", tmp_path / f"{name}{suffix}")
    two.mesh(tmp_path / f"{name}.msh")
    return one, two


def test_every_coil_edge_drives_the_transient(mesh_dir, tmp_path):
    """A coil given as two items: the transient drove the first one only (half the force on half the coil); now
    its force pattern is the frequency response's, and the one-item coil's."""
    from loudpy.physics.forcing import ForceAssembler
    from loudpy.physics.registry import select
    from loudpy.physics.structural import MecaAssemblerNL
    from loudpy.study.transient import coil_force
    patterns = []
    for model in _split_coil_model(mesh_dir, tmp_path):
        parts = lp.Transient(model, drive=lp.Force(np.zeros(3), fs=1e3))._parts()
        nl = MecaAssemblerNL(parts)
        coils = select(parts, "coil")
        F = coil_force(coils, nl, nl.matrix_size)
        F /= F.sum()
        np.testing.assert_allclose(F, ForceAssembler(parts, nl).assemble(), rtol=1e-12, atol=1e-15)
        patterns.append((len(coils), F))
    assert [n for n, _ in patterns] == [1, 2]
    if len(patterns[0][1]) == len(patterns[1][1]):                    # (the same mesh: the same pattern)
        np.testing.assert_allclose(patterns[1][1], patterns[0][1], rtol=1e-12, atol=1e-15)


def test_a_signal_not_at_zero_starts_consistently(mesh_dir):
    """A signal that starts at its peak: the first acceleration solves M a₀ = F(0) (it was 0, which costs
    generalised-α its order); a signal from zero keeps a₀ = 0."""
    model = api._meshed(api.speaker_model(), mesh_dir, api._speaker_tag(1e-3, False, False))
    fs, n = 48_000.0, 3
    t = np.arange(n + 1) / fs
    a0 = {}
    for name, sig in (("cos", np.cos(2 * np.pi * 200 * t)), ("sin", np.sin(2 * np.pi * 200 * t))):
        res = lp.Transient(model, drive=lp.Force(sig, fs=fs)).solve(n_steps=n)
        a0[name] = np.abs(np.asarray(res.blocks[0].fields["a"])[0]).max()
    assert a0["cos"] > 0 and a0["sin"] == 0


def test_scenes_do_not_move_each_others_drivers():
    """Two scenes made from one placed driver list: each holds its own copies (a mount sets their frames)."""
    from loudpy.scene.driver import PlacedDriver
    frame = object()
    placed = [PlacedDriver("main", driver=None, frame=frame)]
    a, b = (lp.Scene(lambda occ: None, placed) for _ in range(2))
    a.drivers[0].frame = object()
    assert placed[0].frame is frame and b.drivers[0].frame is frame and a.drivers[0] is not placed[0]


def test_a_builder_cabinets_values_are_in_its_signature():
    """Two cabinets from one factory make(w), w = 0.3 and 0.5: one source, two signatures (the first one's mesh
    was reused for the second)."""
    from loudpy.scene.scene import code_signature

    def make(w):
        def cabinet(gmsh):
            return w
        return cabinet
    assert code_signature(make(0.3)) != code_signature(make(0.5))
    assert code_signature(make(0.3)) == code_signature(make(0.3))
    import functools

    def plain(gmsh, depth=0.2):
        return depth
    assert code_signature(functools.partial(plain, depth=0.3)) != code_signature(functools.partial(plain, depth=0.4))


def _walls_modes(u=(1.0, 2.0, 3.0)):
    """ModeResults of 3D walls (as wall_modes makes them): two triangles, two modes, u the same at every node."""
    from loudpy.geometry.mesh import Mesh, MeshGroup
    from loudpy.results.results import Block, ModeResults
    nodes = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    cells = np.array([[0, 1, 2], [0, 2, 3]])
    mesh = Mesh(np.arange(4), nodes, {"walls": MeshGroup("walls", 2, "tri3", cells)})
    U = np.tile(np.asarray(u, float), (2, 4, 1))
    block = Block({"walls": mesh}, np.array([100.0, 200.0]), {"u": U}, {"zeta": np.full(2, 0.01)},
                  {"physics": "walls"}, "walls")
    return ModeResults([block], dict(study="Modes", scene=True, physics="walls"), {})


def test_3d_components_are_x_y_z_on_every_path(tmp_path):
    """A 3D field u = (1, 2, 3): "z" is u_z = 3 (it read u_y = 2), "x" exists (it raised), "r" is refused — on a part,
    at a point, as a field, in an export (its columns u_x, u_y, u_z)."""
    res = _walls_modes()
    for c, want in (("x", 1.0), ("y", 2.0), ("z", 3.0)):
        d = res.displacement(at=lp.On("walls"), component=c)
        assert np.allclose(d.values, want), c
        assert res.field("u", index=0).component(c).values.mean() == pytest.approx(want)
    with pytest.raises(lp.errors.ResultsError, match="components: x, y, z"):
        res.displacement(at=lp.On("walls"), component="r")
    whole = res.displacement(at=lp.On("walls"))
    assert list(whole.coords["component"]) == ["x", "y", "z"]
    table = lp.ExportSpec(items=[{"quantity": "field", "field": "u"}], layout="by point").gather(res)[0]
    assert [c.name.split(" ")[0] for c in table.sheets[0].columns] == ["u_x", "u_y", "u_z"]
    np.testing.assert_allclose(table.sheets[0].columns[2].at(1), 3.0)


def test_every_acoustic_mode_of_the_band(tmp_path):
    """The air's modes up to f_max: n_modes is where the search starts (2 modes asked: all of the band, as with 60;
    before, the first n_modes only)."""
    model = lp.Model(api.SPEAKER_GEO, api.MATERIALS).add(lp.Air("subacou", mesh_size=0.02))
    model.mesh(tmp_path / "air.msh")
    few = lp.Modes(model, physics="acoustic").solve(f_max=4000.0, n_modes=2)
    many = lp.Modes(model, physics="acoustic").solve(f_max=4000.0, n_modes=60)
    assert len(few) == len(many) > 2 and few.blocks[0].meta["complete"]
    np.testing.assert_allclose(few.frequencies, many.frequencies, rtol=1e-8)


def _cavity_scene(driver, mesh_dir, tmp_path, f_max, air="Air"):
    """The test box with the driver and its cavity (a copy of the committed cavity mesh), modes cached."""
    for suffix in (".msh", ".msh.json"):
        if not (tmp_path / f"scene_b_cavity{suffix}").exists():         # (copied once: a newer mesh is a new basis)
            shutil.copy(mesh_dir / f"scene_b_cavity{suffix}", tmp_path / f"scene_b_cavity{suffix}")
    W, H, _ = api.BOX
    scene = lp.Scene(box_cabinet, [driver.place("main", at=(W / 2, H / 2))], air=air)
    scene.cavity(f_max=f_max, eta=0.02, mesh_size=(0.006, 0.03), file="scene_b_cavity.msh", cache_modes=True)
    scene.mesh(tmp_path, reuse="always")
    return scene


@pytest.mark.slow
def test_a_cached_cavity_basis_reaches_the_f_max_asked(driver, mesh_dir, tmp_path):
    """The cavity's modes cached at f_max = 800 Hz, then asked to 1600 Hz: solved again (the 800 Hz basis was reused,
    and check_bases passed it); asked to 800 Hz again, the 1600 Hz cache is reused, cut at 800 Hz: the same modes
    as a fresh solve, whatever was cached before."""
    from loudpy.study.scene_response import cavity_modes
    low = cavity_modes(_cavity_scene(driver, mesh_dir, tmp_path, 800.0))
    assert low.f_max == 800.0 and low.freqs[-1] <= 800.0
    high = cavity_modes(_cavity_scene(driver, mesh_dir, tmp_path, 1600.0))
    assert high.f_max == 1600.0 and high.freqs[-1] > 800.0 and len(high.freqs) > len(low.freqs)
    cache = tmp_path / "scene_b_cavity_modes.h5"
    stamp = cache.stat().st_mtime_ns
    again = cavity_modes(_cavity_scene(driver, mesh_dir, tmp_path, 800.0))
    assert cache.stat().st_mtime_ns == stamp and again.f_max == 800.0          # (reused, not solved again)
    np.testing.assert_allclose(again.freqs, low.freqs, rtol=1e-6)


@pytest.mark.slow
def test_scene_modes_above_their_basis_are_refused(driver, mesh_dir, tmp_path):
    """lp.Modes(scene) to 1500 Hz on a cavity basis to 800 Hz: refused (it gave modes on a truncated basis)."""
    scene = _cavity_scene(driver, mesh_dir, tmp_path, 800.0)
    with pytest.raises(lp.errors.ModelError, match="above where these modal bases stop"):
        lp.Modes(scene).solve(f_max=1500.0)


@pytest.mark.slow
def test_the_exterior_uses_the_scenes_speed_of_sound(driver, mesh_dir, tmp_path, monkeypatch):
    """A scene in air at 0 °C (c = 331 m/s): its exterior's DtN is sized and evaluated with that c (it was sized
    with 343 m/s, and failed near a band's top with operands of different shapes)."""
    import loudpy.physics.exterior as exterior
    seen = []
    original = exterior.ExteriorFE

    class Spy(original):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self.c)
    monkeypatch.setattr(exterior, "ExteriorFE", Spy)
    for suffix in (".msh", ".msh.json"):
        for name in ("scene_b_cavity", "scene_b_exterior"):
            shutil.copy(mesh_dir / f"{name}{suffix}", tmp_path / f"{name}{suffix}")
    W, H, _ = api.BOX
    cold = lp.air(273.15)
    scene = lp.Scene(box_cabinet, [driver.place("main", at=(W / 2, H / 2))], air=cold)
    scene.cavity(f_max=3000.0, eta=0.02, mesh_size=(0.006, 0.03), file="scene_b_cavity.msh", cache_modes=False)
    scene.exterior(bands=[(20.0, 700.0)], driver_size=0.006, max_size=0.07, margin=0.04, file="scene_b_exterior.msh")
    scene.mesh(tmp_path, reuse="always")
    res = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([300.0, 700.0])
    assert seen and all(c == pytest.approx(scene.c) for c in seen) and scene.c < 335.0
    assert np.all(np.isfinite(res.q))
