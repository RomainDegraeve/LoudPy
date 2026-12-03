"""
No silent answers (REVIEW-2026-12-01, phase Q1): each case gave a plausible wrong number, a lost file or a deep,
unreadable failure — and each test here failed before its fix.

    numbers     the spectrum's mean (K8), a document's parameters named like tags (K7), a coil along one direction
                (K9), every coil edge in the transient (K10), a consistent first step (K11), scenes that share a
                driver list (K13), a builder cabinet's values in its signature (K14), 3D components x, y, z (K6),
                every acoustic mode of the band (K4), the scene's speed of sound in its exterior (K1), a cached
                cavity basis solved to the f_max asked (K2), scene modes above a basis refused (K3)
    files       saving over the file results were read from (R1), an interrupted run said (R2), a format newer
                than this loudpy refused (R4), meshes and caches written whole (R5)
    inputs      scene settings and circuit values out of range, bands with a gap (R6); a first-order air mesh, an
                open air without its outer boundary (R7)
    backlog     (2026-12-02, step 2) a shift that stalls asked fewer modes, one that fails skipped — both said (P3);
                a Rayleigh fit from a loss factor said (P4); a scene's acoustic modes are its air's, not the
                coupled ones (L1)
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
    from loudpy.physics import exterior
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



# ── files ─────────────────────────────────────────────────────────────────────
def _small_result(mesh_dir):
    model = api._meshed(api.speaker_model(), mesh_dir, api._speaker_tag(1e-3, False, False))
    return lp.FrequencyResponse(model, drive=lp.Force(1.0)).solve([200.0, 400.0])


def test_saving_over_the_file_results_were_read_from(mesh_dir, tmp_path, monkeypatch):
    """Results read lazily from a file, saved over that file: the file was opened for writing first, emptying what
    the lazy fields were about to copy; now it is written whole, then renamed."""
    from loudpy.results import schema
    from loudpy.results.lazy import LazyArray
    res = _small_result(mesh_dir)
    path = res.save(tmp_path / "r.h5")
    monkeypatch.setattr(schema, "LAZY_ELEMENTS", 0)                   # (every field read lazily)
    back = lp.load(path)
    u = back.blocks[0].fields["u"]
    assert isinstance(u, LazyArray) or any(isinstance(a, LazyArray) for a in getattr(u, "arrays", ()))
    back.save(path)
    again = lp.load(path)
    np.testing.assert_array_equal(np.asarray(again.blocks[0].fields["u"]), np.asarray(res.blocks[0].fields["u"]))
    assert not list(tmp_path.glob("*.tmp*"))


def test_an_interrupted_run_says_so(tmp_path):
    """A streamed file never closed (a crash in a long run): read back with a LoudpyWarning saying how many entries
    each block holds — its other rows are zeros, which looked like a result."""
    from loudpy.geometry.mesh import Mesh, MeshGroup
    from loudpy.results.schema import StreamWriter, info
    mesh = Mesh(np.arange(4), np.random.default_rng(0).random((4, 3)),
                {"air": MeshGroup("air", 3, "tet4", np.array([[0, 1, 2, 3]]))})
    w = StreamWriter(tmp_path / "run.h5", "frequency", {"study": "FrequencyResponse"})
    b = w.block("band", [100.0, 200.0, 300.0], {"air": mesh}, {"p": (4,)})
    w.row(b, "p", 0, np.ones(4, np.complex64))
    w.f.close()                                                       # (the run stops: close() never called)
    assert info(tmp_path / "run.h5")["complete"] is False
    with pytest.warns(lp.errors.LoudpyWarning, match="interrupted run.*1 of 3 entries"):
        lp.load(tmp_path / "run.h5")


def test_a_newer_format_is_refused(mesh_dir, tmp_path):
    """A file of a format this loudpy does not know was read as format 1 (a misleading error); one that needs a
    newer reader was read as if it were this one's."""
    import h5py
    path = _small_result(mesh_dir).save(tmp_path / "r.h5")
    with h5py.File(path, "r") as f:
        assert f.attrs["loudpy_format"] == "3.1" and f.attrs["min_reader"] == "3.1" and f.attrs["complete"]
    for fmt, need, match in (("4.0", "4.0", "not one this loudpy reads"), ("3.7", "3.7", "newer loudpy")):
        with h5py.File(path, "a") as f:
            f.attrs["loudpy_format"], f.attrs["min_reader"] = fmt, need
        with pytest.raises(lp.errors.ResultsFormatError, match=match):
            lp.load(path)
    with h5py.File(path, "a") as f:
        f.attrs["loudpy_format"], f.attrs["min_reader"] = "3.7", "3.0"   # (a newer file an older reader reads)
    assert len(lp.load(path)) == 2


# ── inputs ────────────────────────────────────────────────────────────────────
def test_scene_settings_out_of_range_are_refused():
    """cavity(f_max=-5, eta=-0.3), a mesh size of 3 m, bands backwards or with a gap: refused when given (they were
    accepted, then failed deep in the solve with an IndexError, or not at all)."""
    _W, _H, _ = api.BOX
    from loudpy.scene.driver import PlacedDriver
    scene = lp.Scene(box_cabinet, [PlacedDriver("main", driver=None, frame=None)])
    for call, match in ((lambda: scene.cavity(f_max=-5.0), "f_max"), (lambda: scene.cavity(eta=-0.3), "eta"),
                        (lambda: scene.cavity(mesh_size=(-0.003, 0.01)), "mesh_size"),
                        (lambda: scene.exterior(bands=[(500.0, 20.0)]), "lower to its upper"),
                        (lambda: scene.exterior(bands=[(20.0, 500.0), (600.0, 1000.0)]), "a gap"),
                        (lambda: scene.exterior(bands=[(20.0, 600.0), (500.0, 1000.0)]), "an overlap"),
                        (lambda: scene.walls(thickness=0.0), "thickness")):
        with pytest.raises(lp.errors.ModelError, match=match):
            call()
    scene.exterior(bands=[(20.0, 500.0), (500.0, 1000.0)])           # (contiguous bands: fine)


def test_circuit_values_out_of_range_are_refused():
    """R = 0 raised a bare ZeroDivisionError, R = −4 Ω solved: refused with the range."""
    from loudpy.circuit import Resistor, Source
    for R in (0.0, -4.0):
        with pytest.raises(lp.errors.ModelError, match="Resistor 'R' R"):
            lp.Circuit(Source("amp", "in", U=1.0), Resistor("R", "in", "0", R)).solve([100.0])


def _box_mesh(path, order, groups=("dtn",)):
    from loudpy.geometry import gmsh_session
    with gmsh_session() as g:
        g.model.add("box")
        v = g.model.occ.addBox(0, 0, 0, 0.1, 0.1, 0.1)
        g.model.occ.synchronize()
        g.model.addPhysicalGroup(3, [v], 1, name="air")
        faces = [t for _, t in g.model.getBoundary([(3, v)], oriented=False)]
        for k, name in enumerate(groups, start=2):
            g.model.addPhysicalGroup(2, faces[:3] if k == 2 else faces[3:], k, name=name)
        g.option.setNumber("Mesh.MeshSizeMax", 0.05)
        g.option.setNumber("Mesh.ElementOrder", order)
        g.model.mesh.generate(3)
        g.write(str(path))
    return path


def test_air_meshes_are_checked_when_read(tmp_path):
    """A first-order air mesh was read as TET10 (its nodes taken ten by ten); an open air without its outer
    boundary "dtn" became a rigid wall without a word."""
    from loudpy.geometry.meshing3d import read_p2_mesh
    from loudpy.physics.exterior import ExteriorFE, SphereDtN
    with pytest.raises(lp.errors.MeshError, match="second-order tetrahedra"):
        read_p2_mesh(_box_mesh(tmp_path / "p1.msh", 1), ["dtn"])
    _nodes, tets, faces = read_p2_mesh(_box_mesh(tmp_path / "p2.msh", 2), ["dtn"])
    assert tets.shape[1] == 10 and len(faces["dtn"])
    with pytest.raises(lp.errors.MeshError, match="no surface group 'dtn'"):
        ExteriorFE(str(_box_mesh(tmp_path / "no_dtn.msh", 2, groups=("walls",))), SphereDtN((0.05, 0.05, 0.05), 0.5), 500.0,
                   front="walls")


def _piled_chain(n_soft=600, alpha=300.0):
    """Rayleigh damping whose α overdamps the soft modes (ω ≪ α: their s piles at ≈ −α, the glue and dust cap of a
    speaker with a large loss factor fitted to Rayleigh), and ordinary modes from 50 Hz to 4 kHz."""
    import scipy.sparse as sp

    from loudpy.solvers import eigen as eig
    rng = np.random.default_rng(0)
    w = np.concatenate([2 * np.pi * rng.uniform(1.0, 15.0, n_soft), 2 * np.pi * np.geomspace(50.0, 4000.0, 40)])
    K, M = eig.to_csc_complex(sp.diags(w ** 2), sp.identity(w.size))
    [C] = eig.to_csc_complex(alpha * sp.identity(w.size) + 1e-6 * sp.diags(w ** 2))
    return K, M, C



def test_a_shift_that_stalls_keeps_what_converged():
    """A shift whose wanted set reaches a pile of overdamped eigenvalues (Rayleigh damping: soft modes s → −α here,
    high modes of a part damped by βK s → −1/β) never converges whole. A user's tweeter (its rubber surround, β =
    2.2e-5: a pile at 7.3 kHz) ran its first shift for hours, before and after step 2's halving, which retried the
    same stall twice more: each shift's ARPACK run is bounded (SHIFT_ITERATIONS) and keeps the eigenpairs that
    converged — the nearest, exact (the tweeter's 20 Hz shift: its 12 below the pile, in 12 s) —, and that is said:
    the shift, how many, how far it reached; then the parts of the band no shift reached."""
    from loudpy.solvers import eigen as eig
    K, M, C = _piled_chain()
    regular = np.geomspace(50.0, 4000.0, 40)                            # (the chain's ordinary modes)
    with pytest.warns(lp.errors.ConvergenceWarning, match=r"2 shift\(s\) stopped after 30 ARPACK restarts .*the "
                                                          r"nearest ones, kept \(20 Hz: 27 of 40, to 40 Hz; 1000 Hz: "
                                                          r"33 of 40, to 1956 Hz\)"):
        s, phi, problems = eig.multishift(K, M, C, [20.0, 1000.0], 20, hysteretic=False, band=(20.0, 4000.0))
    assert problems == ["20 Hz: 27 of 40 eigenvalues, to 40 Hz", "1000 Hz: 33 of 40 eigenvalues, to 1956 Hz",
                        "40–44 Hz: no shift reached", "1956–4000 Hz: no shift reached"]
    f = np.abs(s[s.imag > 0]) / (2 * np.pi)
    assert len(s) == phi.shape[1] and all(np.isclose(f, x, rtol=1e-4).any() for x in regular[regular < 1956.0])
    s, _phi, problems = eig.multishift(K, M, C, [20.0, 300.0, 1000.0, 3000.0], 20, hysteretic=False,
                                       band=(20.0, 4000.0))                 # (shifts that reach the whole band)
    f = np.abs(s[s.imag > 0]) / (2 * np.pi)
    assert not [p for p in problems if "no shift reached" in p]
    assert all(np.isclose(f, x, rtol=1e-4).any() for x in regular)


def test_a_shift_whose_stretch_is_reached_is_not_solved_again(monkeypatch):
    """Each shift reaches as far as its farthest eigenvalue: the tweeter's shifts from 43 Hz to 2 kHz found again the
    20 Hz shift's 12 (its reach: 7.3 kHz), at ~13 s each. A shift whose stretch of the band (from the shift below it
    to the one above) the shifts before reached is not solved; the modes are the same."""
    from loudpy.solvers import eigen as eig
    K, M, C = _piled_chain()
    solved, one = [], eig._one_shift

    def spy(*args):
        solved.append(args[4])
        return one(*args)
    monkeypatch.setattr(eig, "_one_shift", spy)
    with pytest.warns(lp.errors.ConvergenceWarning):
        s, _phi, _problems = eig.multishift(K, M, C, [20.0, 25.0, 30.0, 300.0, 1000.0, 1500.0, 3000.0], 20,
                                            hysteretic=False, band=(20.0, 4000.0))
    assert solved == [20.0, 30.0, 300.0, 1000.0, 1500.0, 3000.0]            # (25 Hz: 20–30 Hz reached by 20 Hz's)
    f = np.abs(s[s.imag > 0]) / (2 * np.pi)
    assert all(np.isclose(f, x, rtol=1e-4).any() for x in np.geomspace(50.0, 4000.0, 40))


def test_a_stalled_shift_names_the_parts_whose_eigenvalues_pile(tmp_path):
    """Where the overdamped eigenvalues of a Rayleigh-damped part accumulate (s → −1/β: |s|/2π = 1/(2πβ)) is said when
    a shift stalls — the user's tweeter: its rubber surround at 7334 Hz — with the way out (a loss factor has none);
    the study keeps what each shift found in the result (shift_problems)."""
    from loudpy.study.modes import _multishift, piles
    rubber = lp.Material("Rubber", rho=950.0, E=3e7, nu=0.45)
    model = lp.Model(api.PLATE_GEO).add(lp.Solid("plate", rubber, damping=lp.Rayleigh(alpha=0.0, beta=2.17e-5),
                                                 mesh_size=api.PLATE["h"]), lp.Clamped("interface_constrained_rz"))
    model.mesh(tmp_path / "plate.msh")
    assert piles(model.parts) == [("submeca_plate", pytest.approx(7334.3, abs=0.1))]       # (its mesh group)
    K, M, C = _piled_chain()
    with pytest.warns(lp.errors.ConvergenceWarning, match=r"pile at .*'submeca_plate' at 7334 Hz.* lp.Hysteretic"):
        *_, params = _multishift(K, M, C, False, True, False, [20.0, 1000.0], 20, 0.5, 0.99, (20.0, 4000.0),
                                 model.parts)
    assert params["shift_problems"].startswith("20 Hz: 27 of 40 eigenvalues, to 40 Hz; 1000 Hz: 33 of 40")


def test_a_shift_that_fails_is_said_and_skipped():
    """A shift that cannot be solved (here: exactly on an eigenvalue, K − σM singular) was said at the INFO level
    only: a warning names it, the other shifts' modes are kept."""
    import scipy.sparse as sp

    from loudpy.solvers import eigen as eig
    w = 2 * np.pi * np.append(np.geomspace(50.0, 4000.0, 30), 300.0)
    K, M = eig.to_csc_complex(sp.diags(w ** 2), sp.identity(w.size))
    with pytest.warns(lp.errors.ConvergenceWarning, match=r"shift 300 Hz → .*skipped"):
        s, _phi, problems = eig.multishift(K, M, None, [300.0, 1500.0], 4, hysteretic=False)
    assert problems == ["300 Hz: skipped"]
    f = np.sort(np.abs(s) / (2 * np.pi))
    assert len(f) == 4 and f[0] > 1000.0 and f[-1] < 2200.0                        # the 1500 Hz shift's four


def test_a_rayleigh_fit_from_a_loss_factor_is_said(tmp_path):
    """A part with Rayleigh damping whose material has a loss factor only got α, β fitted to it at 100 Hz and 1 kHz
    without a word (P4: a dust cap and glue, ζ 0.18 at 20 Hz, 0.023 at 316 Hz, 0.36 at 10 kHz): a warning says the
    fit and the loss factor it gives at 20 Hz and 10 kHz; the model's description keeps the loss factor fitted to."""
    from loudpy.results.description import describe
    glue = lp.Material("Glue", rho=1200.0, E=2e9, nu=0.4, loss_factor=0.3)
    model = lp.Model(api.PLATE_GEO).add(lp.Solid("plate", glue, damping=lp.Rayleigh(), mesh_size=api.PLATE["h"]),
                                        lp.Clamped("interface_constrained_rz"))
    with pytest.warns(lp.errors.LoudpyWarning, match=r"plate: Rayleigh damping from the loss factor η = 0.3 of "
                                                     r"material 'Glue'.* 100 Hz and 1 kHz.* 20 Hz.* 10 kHz"):
        model.mesh(tmp_path / "plate.msh")
        groups = describe(model)["groups"]
    fit = lp.Rayleigh.from_loss_factor(0.3)
    assert [(g["alpha_ray"], g["beta_ray"], g["rayleigh_fitted_to"]) for g in groups.values()] == \
        [(fit.alpha, fit.beta, 0.3)]
    own = lp.Model(api.PLATE_GEO).add(lp.Solid("plate", glue, damping=lp.Rayleigh(alpha=10.0, beta=1e-6),
                                               mesh_size=api.PLATE["h"]), lp.Clamped("interface_constrained_rz"))
    own.mesh(tmp_path / "plate.msh")                                       # (its own α, β: nothing to say)
    assert "rayleigh_fitted_to" not in next(iter(describe(own)["groups"].values()))


@pytest.mark.slow
def test_a_scenes_acoustic_modes_are_its_airs(driver, mesh_dir, tmp_path):
    """lp.Modes(scene, physics="acoustic") ran the coupled driver + cavity modes, its physics ignored (L1): it gives
    the rigid-wall modes of the scene's air — here its cavity — each with its pressure shape on the air's mesh; a
    scene's physics is coupled (its default), acoustic or walls, never the structure alone."""
    from loudpy.study.scene_response import cavity_modes
    scene = _cavity_scene(driver, mesh_dir, tmp_path, 800.0)
    air = lp.Modes(scene, physics="acoustic").solve(f_max=800.0)
    cav = cavity_modes(scene)
    want = cav.freqs[cav.freqs <= 800.0]
    [block] = air.blocks
    np.testing.assert_allclose(block.values, want, rtol=1e-12)
    assert block.label == "cavity" and block.fields["p"].shape == (len(want), len(cav.nodes))
    np.testing.assert_allclose(block.fields["p"], cav.psi[:, : len(want)].T, rtol=1e-6)
    coupled = lp.Modes(scene).solve(f_max=800.0).blocks[0]                    # (the default: coupled)
    assert air.study["physics"] == "acoustic" and coupled.label == "coupled" and len(coupled.values) != len(want)
    with pytest.raises(lp.errors.ModelError, match="physics='structure'"):
        lp.Modes(scene, physics="structure")
