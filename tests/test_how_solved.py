"""lp.how_solved: how a study is solved, in words, read from its model or scene (nothing meshed or solved)."""
import pytest

import loudpy as lp
from support import current_api as api
from test_scene_settings import _scene


def _rows(study, **kw) -> dict:
    return {r["name"]: r["value"] for r in lp.how_solved(study, **kw)}


def test_a_2d_model():
    """A 2D model: its unknowns and elements, its bound, its couplings, the study's solver and the drive's path."""
    model = api.speaker_model(size=3e-3, rear=True)
    modes = _rows(lp.Modes(model))
    assert "axisymmetric" in modes["geometry"] and "P2 triangles" in modes["structure"]
    assert "Lanczos" in modes["study"] and "Fourier order" in modes["study"]
    fr = _rows(lp.FrequencyResponse(model, drive=lp.Voltage(2.83, Re=6.0, Bl=5.0)))
    assert "sparse direct LU" in fr["study"] and "Semi" in fr["drive"] and "Bl·I" in fr["drive"]
    assert "2.83 V" in fr["drive"]
    air = api.speaker_model(size=3e-3, rear=True)
    air.add(lp.Air("air"))
    rows = _rows(lp.FrequencyResponse(air), remesh=lp.PerWavelength(bands=[20.0, 1000.0, 5000.0]))
    assert rows["air meshes"].startswith("one per frequency band (3 bands from 20, 1000, 5000 Hz)")


def test_a_3d_scene():
    """A scene: its air from the table, each modal basis against the top frequency, the air bands and their bound,
    the sizes set on parts, the solver of its configuration."""
    scene = _scene()
    scene.set_air("modes", "open", f_max=1000.0)
    scene.mesh_size("walls", 0.01)
    rows = _rows(lp.FrequencyResponse(scene, drive=lp.Force(1.0)), f_max=1000.0)
    assert rows["air"].startswith("cavity+exterior")
    assert "reaches the top" in rows["cavity"] and "BELOW the top" in rows["driver 'main'"]   # (a stub: no modes)
    assert "20–1000 Hz (h ≤ 60 mm)" in rows["outside air"] and "hemisphere" in rows["outside air"]
    assert rows["sizes on parts"] == "walls: 0.01 m" and "GMRES" in rows["study"]
    with pytest.raises(lp.errors.ModelError, match="configure"):
        lp.how_solved(lp.FrequencyResponse(lp.Scene(scene.cabinet, list(scene.drivers)), drive=lp.Force(1.0)))
