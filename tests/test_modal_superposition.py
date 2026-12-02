"""
Modal superposition from a modes result: what a reader of the modes needs to sum them back into a response.

- A scene reads a driver's modes (DriverModes.from_results) as real shapes of unit modal mass, whatever damping the
  driver has: the result says the normalisation of its shapes (block meta "normalisation").
"""
import numpy as np
import pytest

import loudpy as lp
from loudpy.errors import LoudpyWarning
from loudpy.results.files import driver_modes
from support import current_api as api

DAMPING = {                                          # the test speaker's parts: which damping
    "Rayleigh": {},                                  # every part its material's Rayleigh fit (the library's)
    "loss factor": {n: lp.Hysteretic() for n, _ in api.SPEAKER_PARTS},
    "both": {"surround": lp.Hysteretic(), "spider": lp.Hysteretic()},    # loss factor on two parts, Rayleigh elsewhere
    "none": {n: lp.Undamped() for n, _ in api.SPEAKER_PARTS},
}


def _speaker(mesh_dir, case):
    model = api.speaker_model()
    for name, damping in DAMPING[case].items():
        model[name].damping = damping
    return api._meshed(model, mesh_dir, api._speaker_tag(1e-3, False, False))


def test_a_drivers_modes_have_unit_modal_mass_whatever_its_damping(mesh_dir, tmp_path):
    """A loss-factor or undamped driver's modes are stored with φᵀMφ = 1, a Rayleigh one's with φᵀ(2sM + C)φ = 1: the
    scene's real unit-mass shapes are the same for all three (they were √(2ω) too large — ×38 to ×90 on these modes —
    for a driver damped by a loss factor only or not at all)."""
    from loudpy.physics.modal import DriverModes
    shapes = {}
    for case in ("Rayleigh", "loss factor", "none"):
        res = lp.Modes(_speaker(mesh_dir, case)).solve(f_max=1000.0)
        assert res.blocks[0].meta["normalisation"] == ("phi^T (2 s M + C) phi = 1" if case == "Rayleigh"
                                                       else "phi^T M phi = 1")
        res.save(tmp_path / f"{case}.h5")                                # (what a scene reads: the file)
        d = driver_modes(tmp_path / f"{case}.h5", [0])
        shapes[case] = [float(np.max(np.abs(d.U[k]))) for k in range(4)]
    for case in ("loss factor", "none"):
        np.testing.assert_allclose(shapes[case], shapes["Rayleigh"], rtol=0.03)
    old = lp.Modes(_speaker(mesh_dir, "none")).solve(f_max=1000.0)
    del old.blocks[0].meta["normalisation"]                          # a file written before it was said
    with pytest.warns(LoudpyWarning, match="do not say the normalisation"):
        DriverModes.from_results(old, [0])
