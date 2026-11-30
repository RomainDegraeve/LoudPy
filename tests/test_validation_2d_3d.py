"""
The 3D modal route checked against the 2D coupled route on a case both can solve: the woofer on an infinite baffle,
a closed cylindrical box (8 cm radius, 10 cm deep) behind it — axisymmetric, so the 2D model is exact up to its mesh.

  2D   lp.InBaffle(box=…): structure + front air (exact DtN half circle) + the box's air, fully coupled, one solve
  3D   lp.Scene: the driver's in-vacuo modes (order 0), the box's cavity modes (with their static correction), the
       front air in P2 FE on the infinite baffle (exact half-space DtN) — the drivers' recesses part of it

Agreement measured when written (100, 300, 700 Hz), as complex values (modulus and phase): coil excursion within
2.1 % and 1.0°, pressure at 0.5 m 3.5 % and 1.2°, 8 cm in front 4.9 % and 1.6°, in the box 4.4 % and 3.5° — the
largest complex deviation |3D/2D − 1| 2.4 % on the coil, 7 % in the box at 700 Hz. Three bugs this case found: the
infinite baffle left the cone's front (below the drivers' front plane) out of the air (−16 dB at 100 Hz); a point of
the outside air was given the cavity's pressure when the field was not stored, a point in the box the nearest outside
node's. Also here: the coupled modes (order 0, exact DtN) agree with the forced response.
"""
import numpy as np
import pytest

import loudpy as lp

pytestmark = pytest.mark.slow

DRIVER = "tests/data/geometries/Loudspeaker/HPNEW-driver.geo"
AT, T, INNER, RB, DB = 0.032, 0.001, 0.05435, 0.08, 0.10          # baffle front face, thickness, rim; box [m]
ZR = AT - T
PARTS = [("cone", "Paper"), ("coil", "Copper"), ("surround", "Rubber"), ("spider", "PhenolicCloth"),
         ("former", "Kapton"), ("glue", "SolidGlue"), ("dustcap", "Polypropylene")]
SOLIDS = lp.Group(*[n for n, _ in PARTS])
FREQS = np.array([100.0, 300.0, 700.0])


def _structure(model):
    return model.add(*[lp.Solid(n, m, mesh_size=None) for n, m in PARTS],
                     lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim")), lp.Clamped("axis", dofs="r"),
                     lp.Coil("coil_drive"))


def _geometry():
    return lp.InBaffle(DRIVER, at=AT, inner_radius=INNER, thickness=T, radius=0.15, box=(RB, DB))


@pytest.fixture(scope="module")
def coupled_2d(tmp_path_factory):
    folder = tmp_path_factory.mktemp("v2d")
    model = _structure(lp.Model(_geometry())).add(
        lp.Air("air", mesh_size=0.006), lp.FluidStructure("wet", on=lp.Interface(SOLIDS, lp.Group("air"))),
        lp.Radiation("dtn"))
    model.mesh(folder / "coupled2d.msh")
    return model


def _coil_excursion_2d(model, res):
    mesh = res.field("u", index=0).mesh
    rows = mesh.rows_of(np.unique(np.asarray(model.boundary_nodes()["coil_drive"]["node_tags"])))
    return np.array([np.mean(np.asarray(res.field("u", index=k).values)[rows, 1]) for k in range(len(res))])


def test_the_3d_scene_agrees_with_the_2d_coupled_model(coupled_2d, tmp_path):
    r2 = lp.FrequencyResponse(coupled_2d, drive=lp.Force(1.0)).solve(FREQS)
    x2 = _coil_excursion_2d(coupled_2d, r2)
    p2_far = np.asarray(r2.far_field([(0.0, AT + 0.5)], radius=0.12, center=(0.0, AT), baffle=AT).values).ravel()
    p2_front = np.asarray(r2.pressure(lp.Point(0.0, AT + 0.08)).values).ravel()
    p2_box = np.asarray(r2.pressure(lp.Point(0.0, ZR - 0.06)).values).ravel()

    driver_model = _structure(lp.Model(DRIVER))
    driver_model.mesh(tmp_path / "driver.msh")
    lp.Modes(driver_model).solve(f_max=8000.0, orders=[0], n_per_shift=20).save(tmp_path / "driver_modes.h5")
    driver = lp.Driver.from_modes(tmp_path / "driver_modes.h5", [0], geometry=_geometry(), name="woofer",
                                  rear=lp.Profile(lp.BoundaryOf("air_rear"), start=(INNER, ZR), end=(0.00633, 0.0052)),
                                  front=lp.Profile(lp.Interface(SOLIDS, "air_front"), start=(0.05735, AT)))

    def cylinder(occ):
        inner = occ.addCylinder(0.0, 0.0, ZR - DB, 0.0, 0.0, DB, RB)
        outer = occ.addCylinder(0.0, 0.0, ZR - DB - 0.01, 0.0, 0.0, DB + 0.01 + T, RB + 0.01)
        return lp.Cabinet(inner=inner, outer=outer)

    scene = lp.Scene(cylinder, [driver.place("main", at=(0.0, 0.0))])
    scene.cavity(f_max=6000.0, mesh_size=(0.004, 0.012), cache_modes=False)
    scene.exterior(baffle="infinite", bands=[(20.0, 800.0)], margin=0.06, points_per_wavelength=6.0,
                   driver_size=0.003)
    scene.mesh(tmp_path / "meshes")
    with pytest.raises(lp.errors.ResultsError, match="not kept"):      # (the outside air's field not stored)
        lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve(FREQS[:1]).pressure(lp.Point(0.0, 0.0, AT + 0.08))
    r3 = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve(FREQS, store=tmp_path / "scene.h5")
    x3 = np.asarray(r3.driver("main").coil_excursion().values).ravel()
    p3_far = np.asarray(r3.pressure(lp.Point(0.0, 0.0, AT + 0.5)).values).ravel()
    p3_front = np.asarray(r3.pressure(lp.Point(0.0, 0.0, AT + 0.08)).values).ravel()
    p3_box = np.asarray(r3.pressure(lp.Point(0.0, 0.0, ZR - 0.06)).values).ravel()

    off = lambda a, b: np.abs(np.asarray(a) / np.asarray(b) - 1.0)           # noqa: E731  (modulus and phase)
    for what, a, b, tol in (("coil excursion", x3, x2, 0.035), ("pressure at 0.5 m", p3_far, p2_far, 0.06),
                            ("8 cm in front", p3_front, p2_front, 0.08), ("in the box", p3_box, p2_box, 0.09)):
        assert off(a, b).max() < tol, (what, off(a, b), np.degrees(np.angle(np.asarray(a) / np.asarray(b))))


def test_coupled_modes_agree_with_the_forced_response(coupled_2d):
    """The coupled modes of order 0 with the exact DtN: the coil's response to a force peaks at the first one (the
    driver on its box), not beside it; orders other than 0 are refused there."""
    modes = lp.Modes(coupled_2d, physics="coupled").solve(f_max=1500.0, f_min=50.0)
    f1 = float(modes.frequencies[0])
    freqs = f1 * np.array([0.95, 0.98, 1.0, 1.02, 1.05])
    x = np.abs(_coil_excursion_2d(coupled_2d, lp.FrequencyResponse(coupled_2d, drive=lp.Force(1.0)).solve(freqs)))
    assert int(np.argmax(x)) == 2, (f1, x)
    with pytest.raises(lp.errors.ModelError, match="axisymmetric"):
        lp.Modes(coupled_2d, physics="coupled").solve(f_max=1500.0, orders=[1])
