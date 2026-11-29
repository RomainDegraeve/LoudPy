"""
The open air's truncation and shape (physics.exterior): a pulsating and an oscillating sphere in free space (SphereDtN)
and a pulsating hemisphere on the ground, with the exact DtN and with the local absorbing condition ("abc"), against
the exact radiated pressure; the scene's options (exterior / merged: shape, truncation, baffle).
"""
import numpy as np
import pytest

import loudpy as lp
from loudpy.errors import ModelError
from loudpy.fem.tet10 import surface_quadrature
from loudpy.geometry import gmsh_session
from loudpy.model.materials import C_AIR, RHO_AIR
from loudpy.physics.exterior import ExteriorFE, HalfSpaceDtN, SphereDtN, _h2, dtn_of

A, R, H = 0.10, 0.25, 0.04                                 # source radius, boundary radius, element size [m]


def _shell(path, half: bool):
    """The air between a source sphere (radius A) and the boundary (radius R): a whole shell, or its upper half on
    the ground y = 0; groups "dtn", "inner", "ground"; P2, curved."""
    with gmsh_session() as g:
        g.model.add("shell")
        occ = g.model.occ
        outer = [(3, occ.addSphere(0, 0, 0, R))]
        if half:
            outer, _ = occ.intersect(outer, [(3, occ.addBox(-1, 0, -1, 2, 1, 2))])
        shell, _ = occ.cut(outer, [(3, occ.addSphere(0, 0, 0, A))])
        occ.synchronize()
        vol = shell[0][1]
        groups: dict = {"dtn": [], "inner": [], "ground": []}
        for _, t in g.model.getBoundary([(3, vol)], oriented=False):
            lo_hi = np.array(g.model.getBoundingBox(2, t)).reshape(2, 3)
            if g.model.getType(2, t) != "Sphere":
                groups["ground"].append(t)
            else:
                groups["dtn" if np.abs(lo_hi).max() > 0.5 * (A + R) else "inner"].append(t)
        g.model.addPhysicalGroup(3, [vol], 1, name="air")
        for k, (name, ts) in enumerate(groups.items(), start=2):
            if ts:
                g.model.addPhysicalGroup(2, ts, k, name=name)
        for k, v in (("Mesh.MeshSizeMax", H), ("Mesh.MeshSizeMin", H / 2), ("Mesh.ElementOrder", 2),
                     ("Mesh.SecondOrderLinear", 0)):
            g.option.setNumber(k, v)
        g.model.mesh.generate(3)
        g.write(str(path))
    return path


def _radiate(msh, dtn, truncation, f, order):
    """The FE pressure at 1 m and the exact one for the source sphere moving as a monopole (order 0: u_n = 1) or a
    dipole (order 1: u_n = cos θ about +z)."""
    ext = ExteriorFE(msh, dtn, f, front="inner", truncation=truncation)
    xq, wq, nodes, W = surface_quadrature(ext.nodes, ext.faces["inner"])
    w, k = 2 * np.pi * f, 2 * np.pi * f / C_AIR
    un = np.ones(len(wq)) if order == 0 else xq[:, 2] / np.linalg.norm(xq, axis=1)
    rhs = np.zeros(len(ext.nodes), complex)
    rhs[nodes] = -RHO_AIR * w ** 2 * (W.T @ (wq * un))
    p, _, info = ext.solve(k, rhs, rtol=1e-12)
    assert info == 0
    t = np.linspace(0.2, 1.4, 5)                                       # above the ground y = 0
    far = np.c_[0.6 * np.sin(t), 0.8 * np.sin(t), np.cos(t)]
    amp = RHO_AIR * w ** 2 / (k * _h2(order, k * A, True))
    exact = amp * _h2(order, k * 1.0) * (1.0 if order == 0 else far[:, 2])
    return dtn.pressure(far, ext.coefficients(p, k), k), exact


@pytest.fixture(scope="module")
def shells(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shells")
    return {"full": _shell(folder / "sphere.msh", half=False), "half": _shell(folder / "hemi.msh", half=True)}


def test_free_space_and_absorbing_condition(shells):
    """SphereDtN: a pulsating and an oscillating sphere in free space to 2 %; the absorbing condition is exact for
    the centred monopole and approximate for the dipole (its error well above the DtN's)."""
    dtn = SphereDtN((0, 0, 0), R, up=1)
    assert dtn.n_harm(3) == 16 and dtn.n_max_of(16) == 3 and dtn_of({"center": (0, 0, 0), "radius": R,
                                                                      "full": True}).full
    err = {}
    for order in (0, 1):
        for truncation in ("dtn", "abc"):
            fe, exact = _radiate(shells["full"], dtn, truncation, 600.0, order)
            err[order, truncation] = float(np.max(np.abs(fe - exact)) / np.max(np.abs(exact)))
    assert err[0, "dtn"] < 0.02 and err[1, "dtn"] < 0.02
    assert err[0, "abc"] < 0.02                                       # (exact for a centred monopole)
    assert err[1, "abc"] > 3 * err[1, "dtn"] and err[1, "abc"] < 0.5


def test_half_space_with_the_absorbing_condition(shells):
    """The pulsating hemisphere on the ground with the absorbing condition: as the exact DtN (a monopole)."""
    dtn = HalfSpaceDtN((0, 0, 0), R, up=1)
    for truncation in ("dtn", "abc"):
        fe, exact = _radiate(shells["half"], dtn, truncation, 600.0, 0)
        assert np.max(np.abs(fe - exact)) / np.max(np.abs(exact)) < 0.02
    with pytest.raises(ModelError, match="truncation: one of"):
        ExteriorFE(shells["half"], dtn, 600.0, front="inner", truncation="pml")


@pytest.fixture(scope="module")
def driver(mesh_dir, cache_dir):
    from support import current_api as api
    api.driver_modes(mesh_dir, cache_dir)
    return lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0, 1], f_max=3000.0, geometry=api.SPEAKER_GEO,
                                rear=api.REAR_PROFILE, front=api.FRONT_PROFILE)


def _open_scene(driver, tmp, **air):
    from support import current_api as api
    W, H, D = api.BOX
    scene = lp.Scene(lp.cabinets.Box(W, H, D), [driver.place("main", at=(W / 2, H / 2))])
    scene.cavity(mesh_size=(0.008, 0.03), f_max=2000.0, cache_modes=False)
    scene.exterior(bands=[(20.0, 400.0)], driver_size=0.006, max_size=0.07, **air)
    scene.mesh(tmp)
    return scene, lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve([100.0, 300.0])


@pytest.mark.slow
def test_free_space_and_infinite_baffle_scenes(driver, tmp_path):
    """A box in free space (a sphere around it, no ground) with the exact DtN, and with the absorbing condition
    further out (the same SPL at 1.5 m: 0.2 dB at 300 Hz, 1 dB at 100 Hz — a local condition is weakest at low kR);
    the box in an infinite baffle (the ground on its front plane)."""
    from support import current_api as api
    free, res = _open_scene(driver, tmp_path / "free", shape="sphere", margin=0.05)
    h = free.hemisphere
    assert h["full"] and "sphere (free space), DTN" in free.tree()
    at = lp.Point(api.BOX[0] / 2, api.BOX[1] / 2, 1.5)
    dtn = res.spl(at).values
    _, res_abc = _open_scene(driver, tmp_path / "abc", shape="sphere", margin=0.6, truncation="abc")
    abc = res_abc.spl(at).values                                      # (weakest at low kR: 1.5 at 100 Hz)
    assert abs(abc[1] - dtn[1]) < 0.2 and abs(abc[0] - dtn[0]) < 1.0
    baffled, res_b = _open_scene(driver, tmp_path / "baffle", baffle="infinite")
    hb = baffled.hemisphere
    assert hb["up"] == 2 and hb["center"][2] == pytest.approx(api.Z_F) and not hb["full"]
    assert np.all(np.isfinite(res_b.spl(at).values))
    with pytest.raises(ModelError, match="half space"):
        lp.Scene(lp.cabinets.Box(*api.BOX), [driver.place("main", at=(0.1, 0.1))]).exterior(shape="sphere",
                                                                                           baffle="infinite")
