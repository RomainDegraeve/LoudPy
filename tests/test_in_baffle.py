"""
lp.InBaffle and lp.FreeAir (loudpy.geometry.air2d): the air around a driver drawn by loudpy — in an infinite baffle
(the front and rear air) or in free space, closed by exact radiation arcs or by PML edges; the exact radiation in a frequency response (each arc's DtN at
each frequency: the result does not depend on where the arc is, and agrees with a large PML); the solid parts sized
from their thickness (mesh_size=None).
"""
from pathlib import Path

import numpy as np
import pytest

import loudpy as lp
from loudpy.errors import MeshError, ModelError
from loudpy.geometry import gmsh_session

DRIVER = "tests/data/geometries/Loudspeaker/HPNEW-driver.geo"
AT, INNER = 0.032, 0.05435                                 # the baffle's front face, its inner radius [m]
PARTS = [("cone", "Paper"), ("coil", "Copper"), ("surround", "Rubber"), ("spider", "PhenolicCloth"),
         ("former", "Kapton"), ("glue", "SolidGlue"), ("dustcap", "Polypropylene")]


def _drawn(**kw):
    """{label: tags} the builder returns and the areas of the surfaces [m²]."""
    with gmsh_session() as g:
        g.model.add("in_baffle")
        out = lp.InBaffle(DRIVER, at=AT, inner_radius=INNER, **kw)(g.model.occ)
        area = {k: sum(g.model.occ.getMass(2, t) for t in v) for k, v in out.items() if isinstance(v[0], int)}
    return out, area


def test_the_air_around_the_driver(tmp_path):
    """The driver's parts and groups kept, the front and rear air split by the driver and the baffle (their areas:
    the two halves and the band between the baffle's faces, less the baffle and the parts), the outer edges
    named; a baffle the driver does not meet joins the two airs (said)."""
    R, t = 0.2, 0.001
    for truncation, halves in (("dtn", np.pi * R ** 2 / 2), ("pml", 2 * R * R)):
        out, area = _drawn(truncation=truncation, radius=R, thickness=t)
        parts = sum(area[n] for n in area if not n.startswith("air"))
        assert area["air_front"] + area["air_rear"] == pytest.approx(halves + R * t - (R - INNER) * t - parts,
                                                                      rel=1e-5)
        assert {"cone", "glue_1", "glue_2", "wet_front", "surround_rim", "baffle"} <= set(out)
        edges = ["dtn_front", "dtn_rear"] if truncation == "dtn" else \
            ["pml_front_r", "pml_front_z", "pml_rear_r", "pml_rear_z"]
        assert all(len(out[e]) == 1 for e in edges) and not any(n.startswith("air_pocket") for n in out)
    with pytest.raises(MeshError, match="joined"):
        lp.Model(lp.InBaffle(DRIVER, at=0.045, inner_radius=0.07, radius=R)).groups("domain")
    with pytest.raises(ModelError, match="truncation"):
        lp.InBaffle(DRIVER, at=AT, inner_radius=INNER, truncation="abc")
    with pytest.raises(ModelError, match="inner_radius"):
        lp.InBaffle(DRIVER, at=AT, inner_radius=0.3, radius=0.2)
    geo = lp.InBaffle(DRIVER, at=AT, inner_radius=INNER)
    assert "lp.InBaffle/1" in geo.signature() and eval(geo.code(), {"lp": lp}) == geo
    script = lp.Model(geo).add(lp.Solid("cone", "Paper")).to_script()           # a script of a model on it
    assert "lp.InBaffle(" in script and "at=0.032" in script
    model = lp.Model(geo).add(lp.Solid("cone", "Paper"))                       # and a document: back as it was
    doc = lp.Document.of(model, folder=tmp_path)
    assert doc.name == "HPNEW-driver_in_baffle" and doc.to_dict(tmp_path)["model"]["params"]["geometry"]["type"] == \
        "InBaffle"
    assert lp.Document.of(doc.build(), folder=tmp_path).to_dict(tmp_path) == doc.to_dict(tmp_path)
    assert doc.build().source.builder == geo and "lp.InBaffle(" in doc.to_script(tmp_path)


def _membrane(path, outline) -> Path:
    """A one-part driver (.geo, metres): the closed outline [(r, z), …], from the axis to its rim."""
    points = "".join(f"Point({i}) = {{{r!r}, {z!r}, 0}};\n" for i, (r, z) in enumerate(outline, start=1))
    n = len(outline)
    lines = "".join(f"Line({i}) = {{{i}, {i % n + 1}}};\n" for i in range(1, n + 1))
    loop = ", ".join(str(i) for i in range(1, n + 1))
    path.write_text(f"SetFactory(\"OpenCASCADE\");\n{points}{lines}Curve Loop(1) = {{{loop}}};\n"
                    f"Plane Surface(1) = {{1}};\nPhysical Surface(\"membrane\") = {{1}};\n")
    return path


def test_a_baffle_at_the_rim_meets_its_flat_lower_edge(tmp_path):
    """lp.InBaffle.at_rim: the baffle's front face on the flat lower edge of the part reaching farthest from the axis
    (a surround's clamped flange), from that edge's inner end. A tweeter whose surround dips below its flange: the
    part's lowest point and 95 % of its radius (what the interface took) leave a gap under the flange, the front
    and rear air joined. A rim without a flat lower edge meets the baffle at its outer side's lowest corner."""
    flange = _membrane(tmp_path / "flange.geo", [(0.0, 0.0), (0.030, -0.0004), (0.040, 0.001), (0.045, 0.001),
                                                   (0.045, 0.002), (0.040, 0.002), (0.030, 0.0004), (0.0, 0.0008)])
    baffle = lp.InBaffle.at_rim(flange, radius=0.2)
    assert (baffle.at, baffle.inner_radius, baffle.radius) == pytest.approx((0.001, 0.040, 0.2), abs=1e-12)
    assert {"membrane", "air_front", "air_rear"} == set(lp.Model(baffle).groups("domain"))
    with pytest.raises(MeshError, match=r"joined.*at_rim"):                       # the part's lowest point: a gap
        lp.Model(lp.InBaffle(flange, at=-0.0004, inner_radius=0.95 * 0.045, radius=0.2)).groups("domain")
    hpnew = lp.InBaffle.at_rim(DRIVER, truncation="pml", radius=0.3, thickness=0.002)
    assert (hpnew.at, hpnew.inner_radius) == pytest.approx((AT, 0.0543488), abs=1e-7)  # its surround's flange
    assert (hpnew.truncation, hpnew.radius, hpnew.thickness) == ("pml", 0.3, 0.002)
    corner = _membrane(tmp_path / "corner.geo", [(0.0, 0.0), (0.040, 0.0015), (0.045, 0.001), (0.045, 0.002),
                                                 (0.0, 0.0008)])
    baffle = lp.InBaffle.at_rim(corner, radius=0.2)                              # no flat lower edge: its corner
    assert (baffle.at, baffle.inner_radius) == pytest.approx((0.001, 0.045), abs=1e-12)
    assert {"membrane", "air_front", "air_rear"} == set(lp.Model(baffle).groups("domain"))



def test_a_baffle_on_an_edge_picked_by_hand(tmp_path):
    """lp.InBaffle.at_rim(edge=(r, z)): the baffle on the flat edge drawn nearest that point (a curve of the drawing,
    not of a mesh), from the inner end of the flat edges joined to it; an edge that is not flat is refused."""
    step = _membrane(tmp_path / "step.geo", [(0.0, 0.0), (0.030, -0.0004), (0.035, 0.0), (0.040, 0.0),
                                             (0.040, 0.001), (0.045, 0.001), (0.045, 0.002), (0.0, 0.0008)])
    assert lp.InBaffle.at_rim(step).at == pytest.approx(0.001)                   # the rim's own: its outer step
    baffle = lp.InBaffle.at_rim(step, edge=(0.037, 0.00005), radius=0.2)
    assert (baffle.at, baffle.inner_radius, baffle.radius) == pytest.approx((0.0, 0.035, 0.2), abs=1e-12)
    assert {"membrane", "air_front", "air_rear"} == set(lp.Model(baffle).groups("domain"))
    with pytest.raises(ModelError, match=r"nearest \(0.032, -0.0002\) is not flat"):
        lp.InBaffle.at_rim(step, edge=(0.032, -0.0002))

def _response(tmp_path, truncation, radius, solid=0.001, freqs=(200.0, 2000.0), free=False, at=None, **pml):
    geo = lp.FreeAir(DRIVER, center=0.02, truncation=truncation, radius=radius) if free else \
        lp.InBaffle(DRIVER, at=AT, inner_radius=INNER, truncation=truncation, radius=radius)
    model = lp.Model(geo)
    model.add(*[lp.Solid(n, m, mesh_size=solid) for n, m in PARTS], lp.Air("air", mesh_size=0.01),
              lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim")), lp.Clamped("axis", dofs="r"),
              lp.Coil("coil_drive"), lp.FluidStructure("wet_front"), lp.FluidStructure("wet_rear"),
              lp.Radiation("dtn") if truncation == "dtn" else lp.PML("pml", **pml))
    model.mesh(str(tmp_path / f"{truncation}_{radius}_{solid}_{free}.msh"))
    res = lp.FrequencyResponse(model, drive=lp.Force(0.1)).solve(list(freqs))
    return model, res.spl(lp.Point(0.0, at if at is not None else AT + 0.12)).values


@pytest.mark.slow
def test_exact_radiation_in_a_frequency_response(tmp_path):
    """lp.Radiation in a frequency response: the SPL at 12 cm the same with the arcs at 0.15 m and at 0.3 m (to
    0.01 dB: the exact condition), and as with a large PML (0.3 dB); before, the arcs were rigid walls there."""
    _, near = _response(tmp_path, "dtn", 0.15)
    _, far = _response(tmp_path, "dtn", 0.3)
    _, pml = _response(tmp_path, "pml", 0.4, strength=3.0, thickness=0.3, tuned_to=200.0, mesh_size=0.02, order=2)
    np.testing.assert_allclose(near, far, atol=0.01)
    np.testing.assert_allclose(near, pml, atol=0.3)


@pytest.mark.slow
def test_the_driver_in_free_space(tmp_path):
    """lp.FreeAir: the air around the whole driver (no baffle): a half circle from the axis to the axis with the
    exact radiation (a whole sphere) agrees with a large PML box; behind the driver the field is there too (no baffle
    hides it); a radius the driver does not fit in is refused."""
    _, dtn = _response(tmp_path, "dtn", 0.15, free=True, freqs=(300.0, 2000.0), at=0.13)
    model, pml = _response(tmp_path, "pml", 0.3, free=True, freqs=(300.0, 2000.0), at=0.13, strength=3.0,
                           thickness=0.3, tuned_to=300.0, mesh_size=0.02, order=2)
    np.testing.assert_allclose(dtn, pml, atol=0.5)
    assert {"air", "pml_r", "pml_front_z", "pml_rear_z"} <= set(model.groups("domain")) | set(model.groups("boundary"))
    _, behind = _response(tmp_path, "dtn", 0.15, free=True, freqs=(300.0,), at=-0.09)
    assert np.isfinite(behind).all() and behind[0] > 40.0
    doc = lp.Document.of(model, folder=tmp_path)                                # a document holds it
    assert doc.to_dict(tmp_path)["model"]["params"]["geometry"]["type"] == "FreeAir"
    assert doc.build().source.builder == model.source.builder and "lp.FreeAir(" in model.to_script(tmp_path)
    with pytest.raises(ModelError, match="radius must be larger"):
        lp.Model(lp.FreeAir(DRIVER, center=0.02, radius=0.03)).groups("domain")


def test_solid_sizes_from_the_thickness(tmp_path):
    """mesh_size=None: three elements across each part (its thickness 2·area / perimeter): the spider (0.5 mm thick)
    gets elements of about 0.17 mm, the cone (1 mm) of about 0.33 mm."""
    model = lp.Model(DRIVER)
    model.add(*[lp.Solid(n, m, mesh_size=None) for n, m in PARTS],
              lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim")), lp.Clamped("axis", dofs="r"))
    model.mesh(str(tmp_path / "auto.msh"))
    mesh = model.meshed
    X = np.asarray(mesh.coords)[:, :2]

    def edge(name):                                                   # the mean corner-to-corner edge length
        tri = mesh.triangles([name])[:, :3]
        return float(np.mean(np.linalg.norm(X[tri] - X[np.roll(tri, 1, axis=1)], axis=2)))
    assert edge("spider") == pytest.approx(0.166e-3, rel=0.35) and edge("cone") == pytest.approx(0.327e-3, rel=0.35)
    assert "a third of each part's thickness" in model.tree()


def test_a_driver_whose_profiles_come_from_an_in_baffle_geometry(mesh_dir, cache_dir, tmp_path):
    """Driver.from_modes(geometry=lp.InBaffle(…)): the profiles sampled on the drawn air; the driver keeps the
    InBaffle (not its text), so a document and a script of its scene hold it."""
    from loudpy.document import _driver_params
    from support import current_api as api
    api.driver_modes(mesh_dir, cache_dir)
    geo = lp.InBaffle(DRIVER, at=AT, inner_radius=INNER)
    solids = lp.Group(*[n for n, _ in PARTS])
    hp = lp.Driver.from_modes(cache_dir / "driver_modes.h5", [0], f_max=2000.0, geometry=geo,
                              rear=lp.Profile(lp.BoundaryOf("air_rear"), start=(INNER, AT - 0.001),
                                              end=(0.00633, 0.0052)),
                              front=lp.Profile(lp.Interface(solids, "air_front"), start=(0.05735, AT)))
    assert hp.source["geometry"] == geo and hp.r_rear == pytest.approx(INNER)
    node = _driver_params(hp)["geometry"]
    assert node["type"] == "InBaffle" and node["params"]["at"] == AT
    scene = lp.Scene(lp.cabinets.Box(0.3, 0.3, 0.2), [hp.place("main", at=(0.15, 0.15))])
    assert "lp.InBaffle(" in scene.to_script(tmp_path)



def _drawing_rows() -> list:
    """What the air drawings make on fixed cases (InBaffle and FreeAir, exact and PML): each entity's dimension and
    bounding box, each labelled group's area, in a stable order: [[case, what, numbers …]]."""
    rows = []
    cases = [lp.InBaffle(DRIVER, at=AT, inner_radius=INNER, truncation=t) for t in ("dtn", "pml")] + \
            [lp.FreeAir(DRIVER, center=0.0, truncation=t) for t in ("dtn", "pml")]
    for n, case in enumerate(cases):
        with gmsh_session() as g:
            g.model.add("drawing")
            out = case(g.model.occ)
            g.model.occ.synchronize()
            for dim in (1, 2):
                boxes = sorted(tuple(g.model.getBoundingBox(dim, t)) for _, t in g.model.getEntities(dim))
                rows += [[n, f"dim {dim}", *b] for b in boxes]
            rows += [[n, k, sum(g.model.occ.getMass(2, t) for t in v)] for k, v in sorted(out.items())
                     if v and isinstance(v[0], int)]
    return rows


DRAWN = Path(__file__).parent / "data" / "air2d_drawing.json"            # air2d.DRAWING and what it draws


def test_the_drawing_version_follows_the_drawing():
    """The meshes of an InBaffle / FreeAir are reused while air2d.DRAWING is the same (the source file is no longer
    hashed: a comment or a typing note made every mesh stale): a change that moves a line of the drawing must bump
    DRAWING and write what it draws again (tests/data/air2d_drawing.json, with DRAWING)."""
    import json

    from loudpy.geometry import air2d
    got = _drawing_rows()
    kept = json.loads(DRAWN.read_text())
    same = kept["rows"] and len(kept["rows"]) == len(got) and all(
        a[:2] == b[:2] and np.allclose(a[2:], b[2:], rtol=0, atol=1e-6) for a, b in zip(kept["rows"], got))
    assert same or kept["drawing"] != air2d.DRAWING, (
        "the air drawing changed: bump loudpy.geometry.air2d.DRAWING (its meshes are built again) and write "
        "tests/data/air2d_drawing.json again (_drawing_rows)")
    assert kept["drawing"] == air2d.DRAWING, "air2d.DRAWING changed: write tests/data/air2d_drawing.json again"
