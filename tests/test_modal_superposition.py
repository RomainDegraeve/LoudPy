"""
Modal superposition from a modes result: what a reader of the modes needs to sum them back into a response.

- A scene reads a driver's modes (DriverModes.from_results) as real shapes of unit modal mass, whatever damping the
  driver has: the result says the normalisation of its shapes (block meta "normalisation").
- lp.Modes(model).solve(partners=True): every eigenpair of the band — each mode and its partner — normalised
  φᵀ(2sM + C)φ = 1, with s and the coil force a = φᵀF per row: H(jω) = Σ_k φ_k φ_kᵀ / (jω − s_k) is then the forced
  response, for Rayleigh damping, a loss factor, both (non-proportional: the partners are solved, not conjugated),
  or none.
"""
import numpy as np
import pytest

import loudpy as lp
from loudpy.errors import LoudpyWarning, ModelError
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


FREQS = [50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0]


@pytest.fixture(scope="module")
def solved(mesh_dir):
    """Each damping case (solved on first use): its modes with their partners to 20 kHz, its forced response to
    1 N on the coil."""
    out = {}

    def get(case):
        if case not in out:
            model = _speaker(mesh_dir, case)
            out[case] = (lp.Modes(model).solve(f_max=20000.0, partners=True),
                         lp.FrequencyResponse(model, drive=lp.Force(1.0)).solve(FREQS), model)
        return out[case]
    return get


@pytest.mark.parametrize("case", DAMPING)
def test_the_modes_and_their_partners_sum_to_the_forced_response(solved, case):
    """Over every row: the coil's mobility jω Σ a_k² / (jω − s_k) and the displacement Σ φ_k a_k / (jω − s_k) are the
    forced response's (the modes alone, without their partners, are off by 30 % to 400 % here)."""
    modes, forced, _ = solved(case)
    s, a = modes.extra("s"), modes.extra("coil_force")
    shapes = np.array([modes.mode(k).values for k in range(len(modes))])
    mobility = np.ravel(forced.extra("mobility"))
    for i, f in enumerate(FREQS):
        jw = 2j * np.pi * f
        q = a / (jw - s)                                                   # each row's modal amplitude
        assert abs(jw * np.sum(a * q) - mobility[i]) < 1e-2 * abs(mobility[i]), f
        u, direct = np.tensordot(q, shapes, axes=1), forced.field("u", index=i).values
        assert np.linalg.norm(u - direct) < 2e-2 * np.linalg.norm(direct), f


@pytest.mark.parametrize("case", DAMPING)
def test_each_mode_has_its_partner(solved, case):
    """Rows: half +1 (the mode, Im s > 0), −1 (its partner), 0 (a real s, counted once); partner_row: its partner's
    row in the set. Viscous damping: the partner is the conjugate; no C (a loss factor, or none): −s; both: solved
    (not the conjugate; some partners even have Re s > 0)."""
    modes, _, _ = solved(case)
    b = modes.blocks[0]
    s, a, half, row = (b.extra[k] for k in ("s", "coil_force", "half", "partner_row"))
    assert b.meta["partners"] and b.meta["normalisation"] == "phi^T (2 s M + C) phi = 1"
    up = np.flatnonzero(half == 1)
    assert len(up) > 20 and np.all(half[row[up]] == -1) and np.array_equal(row[row[up]], up)
    assert np.sum(half == -1) == len(up) and not np.any(half == 0)
    p = row[up]
    if case == "Rayleigh":
        np.testing.assert_allclose(s[p], np.conj(s[up]), rtol=1e-12)
        np.testing.assert_allclose(a[p], np.conj(a[up]), rtol=1e-9)
    elif case in ("loss factor", "none"):
        np.testing.assert_allclose(s[p], -s[up], rtol=1e-12)
    else:
        assert np.max(np.abs(s[p] - np.conj(s[up])) / np.abs(s[up])) > 1e-3 and np.any(s[p].real > 0)
    np.testing.assert_allclose(b.values, np.abs(s) / (2 * np.pi))
    assert np.all(np.diff(b.values[up]) >= 0)                                # the modes by frequency


def test_every_export_has_the_same_rows_with_s_and_the_coil_force(solved, mesh_dir, tmp_path):
    """A mode table, a field and a point export of the same modes: the same rows, each with s, its half, its partner
    (the mode number) and its coil force; the header says the shapes' normalisation and that every eigenpair is in
    (a plain result: its own normalisation, no partners); and a saved result keeps them."""
    from loudpy.plot.where import default
    modes, _, _ = solved("both")
    field = lp.ExportSpec(items=[{"quantity": "field", "field": "u", "component": "z"}], layout="by point",
                          format="CSV")
    point = lp.ExportSpec(items=[{"quantity": "displacement", "component": "z"}],
                          places=[default(modes, "point", "u")], format="CSV")
    keys = field.gather(modes)[0].entries.keys
    assert list(keys)[:4] == ["mode", "f [Hz]", "zeta", "Q"]
    assert {"s re [1/s]", "s im [rad/s]", "half", "partner", "coil force re", "coil force im"} <= set(keys)
    np.testing.assert_allclose(keys["s re [1/s]"] + 1j * keys["s im [rad/s]"], modes.extra("s"))
    np.testing.assert_allclose(keys["coil force re"] + 1j * keys["coil force im"], modes.extra("coil_force"))
    up = np.flatnonzero(keys["half"] == 1)
    assert np.array_equal(keys["partner"][keys["partner"][up].astype(int)], up)
    again = point.gather(modes)[0].entries.keys
    assert list(again) == list(keys) and all(np.array_equal(again[k], keys[k]) for k in keys)
    text = point.write(modes, tmp_path)[0].read_text()
    assert "partner" in text and "coil force re" in text
    assert "# normalisation: phi^T (2 s M + C) phi = 1\n" in text and "# partners: every eigenpair" in text
    plain = field.write(lp.Modes(_speaker(mesh_dir, "none")).solve(f_max=500.0), tmp_path / "plain")[0]
    head = plain.read_text()
    assert "# normalisation: phi^T M phi = 1\n" in head and "# partners" not in head
    table = modes.table()
    assert {"s", "half", "partner", "coil force"} <= set(table.columns)
    modes.save(tmp_path / "modes.h5")
    back = lp.load(tmp_path / "modes.h5")
    for k in ("s", "coil_force", "half", "partner_row"):
        np.testing.assert_array_equal(back.blocks[0].extra[k], modes.blocks[0].extra[k])
    assert back.blocks[0].meta["partners"] and back.blocks[0].meta["normalisation"] == "phi^T (2 s M + C) phi = 1"


def test_partners_of_every_order_and_what_a_scene_reads(solved):
    """Orders m ≥ 1 have partners too, and a coil force of exactly 0 (the coil pushes the same all around); a scene
    reads the modes alone (half +1) of a partners result: the same driver as from the plain result."""
    from loudpy.physics.modal import DriverModes
    _, _, model = solved("both")
    both = lp.Modes(model).solve(f_max=3000.0, orders=[0, 1], partners=True)
    m1 = both.order(1).blocks[0]
    assert np.sum(m1.extra["half"] == 1) == np.sum(m1.extra["half"] == -1) > 3
    assert np.all(m1.extra["coil_force"] == 0) and np.any(both.order(0).blocks[0].extra["coil_force"] != 0)
    plain = lp.Modes(model).solve(f_max=3000.0, orders=[0, 1])
    d, p = DriverModes.from_results(both, [0, 1]), DriverModes.from_results(plain, [0, 1])
    np.testing.assert_allclose(d.freq, p.freq, rtol=1e-6)
    np.testing.assert_allclose(np.abs(d.U).max(axis=(1, 2)), np.abs(p.U).max(axis=(1, 2)), rtol=1e-6)


def test_partners_are_refused_where_they_cannot_be_given(mesh_dir):
    """Partners are the structure's (in vacuo); every row is needed, so an Output that keeps every n-th mode is
    refused with them; both said before anything is solved."""
    model = _speaker(mesh_dir, "Rayleigh")
    with pytest.raises(ModelError, match="partners=True: the structure's modes"):
        lp.Modes(model, physics="coupled").solve(f_max=1000.0, partners=True)
    with pytest.raises(ModelError, match="every row"):
        lp.Modes(model).solve(f_max=1000.0, partners=True, output=lp.Output(every=2))


def test_a_loss_factor_with_rayleigh_damping_is_not_said_to_grow(mesh_dir):
    """With a loss factor on some parts and Rayleigh damping on others the partners below the real axis may have
    Re s > 0: partners, not modes that grow — the plain modes come without a warning to check the signs of M, C and K
    (18 of these partners were said to be growing eigenvalues here, below 3 kHz)."""
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = lp.Modes(_speaker(mesh_dir, "both")).solve(f_max=3000.0)
    assert not [str(w.message) for w in caught if "growing" in str(w.message)]
    assert len(res) > 10 and np.all(res.zeta > 0)
