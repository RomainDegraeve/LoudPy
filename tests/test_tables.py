"""
lp.Table and its formats (loudpy.results.table, loudpy.results.formats): every format, layout and way of writing
complex values reads back to the same table (entries, ids, coordinates, values to 10 digits); what a format cannot
write is refused with the reason; the tables of what loudpy exports (Data, Field, curves, rows, a field at every
entry, a sweep meshed per band) hold what they come from.
"""
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import loudpy as lp
from loudpy.results import formats
from loudpy.results.data import Data, Field
from loudpy.results.table import Column, Entries, Points, Shape, Sheet, Table, field_series

RNG = np.random.default_rng(0)
F = np.array([100.0, 200.0, 400.0])


def cx(*s):
    return RNG.normal(size=s) + 1j * RNG.normal(size=s)


def _tables():
    data = {
        "f": Data(cx(3), {"f": F}, "p"),
        "f s": Data(cx(3, 5), {"f": F, "s": np.linspace(0, 0.1, 5)}, "u",
                    meta={"positions": RNG.random((5, 2)), "positions_dims": ["s"]}),
        "f s component": Data(cx(3, 4, 2), {"f": F, "s": np.linspace(0, 0.1, 4), "component": np.array(["r", "z"])}, "u"),
        "modes": Data(RNG.normal(size=(4, 6)), {"mode": np.arange(4), "node": np.arange(10, 16)}, "u",
                      meta={"entries": {"dim": "mode", "f [Hz]": np.array([50.0, 80, 120, 300]), "zeta": np.full(4, 0.01),
                                        "Q": np.full(4, 50.0)},
                            "positions": RNG.random((6, 3)), "positions_dims": ["node"]}),
        "angle": Data(cx(7), {"angle": np.arange(7) * 15.0}, "p"),
        "plane": Data(cx(2, 3, 4), {"f": F[:2], "u": np.arange(3.0), "v": np.arange(4.0)}, "p",
                      meta={"positions": RNG.random((12, 3)), "positions_dims": ["u", "v"]}),
    }
    out = {k: Table.of(v) for k, v in data.items()}
    out["three places"] = Table(Entries({"f": F}, ("f",)), [
        Sheet("cone", Points({"node": np.arange(4)}, RNG.random((4, 2))), [Column("u", cx(3, 4)), Column("v", cx(3, 4))]),
        Sheet("rim", Points({"s": np.linspace(0, 1, 3)}, RNG.random((3, 2))), [Column("u", cx(3, 3)), Column("p", cx(3, 3))]),
        Sheet("mean", Points(), [Column("u", cx(3, 1))])])
    out["two meshes"] = Table(Entries({"f": np.array([100.0, 200, 300, 400, 500])}, ("f",)), [
        Sheet("mesh 1", Points({"node": np.arange(4)}, RNG.random((4, 2))), [Column("u", cx(2, 4))], only=[0, 1]),
        Sheet("mesh 2", Points({"node": np.arange(6)}, RNG.random((6, 2))), [Column("u", cx(3, 6))], only=[2, 3, 4])])
    return out


TABLES = _tables()
CASES = [(t, fmt, values, layout) for t, fmt, values, layout in
         itertools.product(TABLES, formats.FORMATS, ["re/im", "abs/phase", "db/phase", "complex"], list(lp.results.table.LAYOUTS))
         if formats.FORMATS[fmt].family == "table" or layout == "long"]


@pytest.mark.parametrize("name,fmt,values,layout", CASES)
def test_every_format_reads_back(name, fmt, values, layout, tmp_path):
    t, shape = TABLES[name], Shape(values=values, layout=layout)
    why = formats.FORMATS[fmt].why_not(t, shape)
    if why:
        with pytest.raises(lp.errors.ResultsError):
            t.write(tmp_path / "x", shape, fmt)
        return
    path = t.write(tmp_path / "x", shape, fmt)
    assert path.suffix == formats.FORMATS[fmt].suffixes[0]
    back = lp.read_table(path)
    assert t.allclose(back, rtol=1e-8 if values in ("re/im", "complex") else 1e-7, atol=1e-12)


def test_what_a_format_cannot_write_is_said():
    t = TABLES["three places"]
    assert "one place per file" in formats.why_not(t, Shape(), "netCDF")
    assert "one place per file" in formats.why_not(t, Shape(layout="by point"), "CSV")
    assert "complex" in formats.why_not(TABLES["f"], Shape(values="complex"), "CSV")
    assert "different meshes" in formats.why_not(TABLES["two meshes"], Shape(layout="by point"), "CSV")
    with pytest.raises(ValueError, match="layout"):
        Shape(layout="diagonal")


def test_a_data_as_a_table_and_its_csv(tmp_path):
    """Data.to_csv through the table: a row per frequency and a column per point (its s, r, z in header lines), or
    a row per frequency and point (layout rows), the values as asked."""
    d = Data(cx(3, 5), {"f": F, "s": np.linspace(0, 0.1, 5)}, "u",
             meta={"positions": RNG.random((5, 2)), "positions_dims": ["s"]})
    lines = d.to_csv(tmp_path / "c.csv").read_text().splitlines()
    names = [ln for ln in lines if ln.startswith("# f [Hz]")][0][2:].split(",")
    assert names[:3] == ["f [Hz]", "u [m] re s=0", "u [m] im s=0"] and len(names) == 1 + 2 * 5
    r = [ln for ln in lines if ln.startswith("# r [m] of each column")][0].split(": ")[1].split(",")
    np.testing.assert_allclose([float(x) for x in r[1::2]], d.meta["positions"][:, 0], rtol=1e-9)
    rows = np.loadtxt(d.to_csv(tmp_path / "r.csv", layout="rows", parts="abs/phase"), delimiter=",", comments="#")
    assert rows.shape == (15, 1 + 1 + 2 + 2)                         # f, s, r, z, |u|, phase
    np.testing.assert_allclose(rows[7, 4], abs(d.values[1, 2]), rtol=1e-9)
    assert Table.of(d).allclose(lp.read_table(tmp_path / "c.csv"))


def test_a_field_curves_and_rows(tmp_path):
    """A field (a row per node: tag, coordinates, each component), curves (a column each) and rows (a mode table)
    as tables, through lp.export."""
    mesh = SimpleNamespace(node_tags=np.arange(1, 7), coords=RNG.random((6, 2)), dim=2,
                           triangles=lambda refine=True: np.array([[0, 1, 2], [3, 4, 5]]))
    f = Field("u", mesh, cx(6, 2), 1000.0, "f")
    t = lp.read_table(lp.export(f, tmp_path / "u.csv"))
    assert t.allclose(Table.of(f)) and t.sheets[0].points.ids["node"].tolist() == list(range(1, 7))
    assert [c.name for c in t.sheets[0].columns] == ["u_r [m]", "u_z [m]"]
    curves = [Data(cx(3), {"f": F}, "p", label=f"mic {i}") for i in range(2)]
    tc = lp.read_table(lp.export(curves, tmp_path / "c.csv"))
    assert tc.allclose(Table.of(curves)) and tc.columns[0].startswith("mic 0")
    rows = [{"set": "m=0", "f [Hz]": 50.0, "zeta": 0.01}, {"set": "m=1", "f [Hz]": 80.0, "zeta": 0.02}]
    tr = lp.read_table(lp.export(rows, tmp_path / "modes.csv"))
    assert tr.entries.keys["set"].tolist() == ["m=0", "m=1"] and tr.entries.keys["zeta"].tolist() == [0.01, 0.02]


def test_a_field_at_every_entry_on_each_band_mesh(tmp_path):
    """field_series: a sweep meshed per band — a sheet per band's mesh holding its entries, read one at a time;
    the long layout writes each entry on its own mesh, a row per point is refused."""
    meshes = [SimpleNamespace(node_tags=np.arange(n), coords=RNG.random((n, 2)), dim=2,
                              triangles=lambda refine=True: np.zeros((0, 3), int)) for n in (4, 6)]
    values = [cx(4, 2), cx(4, 2), cx(6, 2), cx(6, 2), cx(6, 2)]
    asked = []

    def at(k):
        asked.append(k)
        return Field("u", meshes[0 if k < 2 else 1], values[k], [100, 200, 300, 400, 500][k], "f")
    res = _Res([2, 3], np.array([100.0, 200, 300, 400, 500]))
    t = field_series(res, "u", at)
    assert [len(s.points) for s in t.sheets] == [4, 6] and [list(s.only) for s in t.sheets] == [[0, 1], [2, 3, 4]]
    back = lp.read_table(t.write(tmp_path / "u.csv", Shape(layout="long")))
    assert back.allclose(t)
    np.testing.assert_allclose(back.sheets[1].columns[1].values[2], values[4][:, 1], rtol=1e-9)
    with pytest.raises(lp.errors.ResultsError, match="different meshes"):
        t.write(tmp_path / "p.csv", Shape(layout="by point"))


class _Res:
    """Results of blocks of these sizes (a sweep meshed per band)."""
    kind = "frequency"

    def __init__(self, sizes, values):
        self.blocks = [list(range(n)) for n in sizes]
        self.values = values

    def __len__(self):
        return len(self.values)


def test_frd_and_zma_for_crossover_tools(tmp_path):
    """FRD: f, SPL re 20 µPa RMS (a pressure), phase [°]; ZMA: f, |Z| [Ω], phase [°] — "*" comment lines the
    tools skip, read back by lp.read_table; more than one point or quantity, or real values, refused with why."""
    p = Data(cx(3), {"f": F}, "p")
    path = Table.of(p).write(tmp_path / "on_axis", Shape(values="db/phase", layout="by entry"), "FRD")
    rows = [ln.split() for ln in path.read_text().splitlines() if not ln.startswith("*")]
    np.testing.assert_allclose([float(r[0]) for r in rows], F)
    np.testing.assert_allclose([float(r[1]) for r in rows], 20 * np.log10(abs(p.values) / np.sqrt(2) / 20e-6),
                               rtol=1e-9)
    np.testing.assert_allclose([float(r[2]) for r in rows], np.degrees(np.angle(p.values)), rtol=1e-9)
    assert Table.of(p).allclose(lp.read_table(path), rtol=1e-8)
    z = Data(8 + cx(3), {"f": F}, "Z")
    path = Table.of(z).write(tmp_path / "z", Shape(values="abs/phase", layout="by entry"), "ZMA")
    assert path.suffix == ".zma" and Table.of(z).allclose(lp.read_table(path), rtol=1e-8)
    fmt = formats.FORMATS["FRD"]
    assert "one point" in fmt.why_not(TABLES["f s"], fmt.fit(Shape()))
    assert "frequency" in fmt.why_not(TABLES["modes"], fmt.fit(Shape()))
    assert "impedance" in formats.FORMATS["ZMA"].why_not(Table.of(p), formats.FORMATS["ZMA"].fit(Shape()))
    assert fmt.fit(Shape(values="re/im", layout="long")) == Shape(values="db/phase", layout="by entry")


def _p2_field(n_entries=3):
    """A field on a real P2 mesh (two TRI6 triangles), at n entries, as a Table (field_series)."""
    from loudpy.geometry.mesh import Mesh, MeshGroup
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0], [1, 0.5], [0.5, 0.5], [0.5, 1], [0, 0.5]], float)
    mesh = Mesh(np.arange(1, 10), xy, {"cone": MeshGroup("cone", 2, "tri6", np.array([[1, 2, 3, 5, 6, 7],
                                                                                       [1, 3, 4, 7, 8, 9]]))})
    vals = [cx(9, 2) for _ in range(n_entries)]
    res = _Res([n_entries], np.array([100.0, 200.0, 400.0][:n_entries]))
    return field_series(res, "u", lambda k: Field("u", mesh, vals[k], res.values[k], "f")), vals


@pytest.mark.parametrize("fmt", ["PVD", "VTKHDF"])
@pytest.mark.parametrize("values", ["re/im", "abs/phase", "db/phase"])
def test_paraview_series_read_back(fmt, values, tmp_path):
    """A field at every entry as a ParaView series (PVD: a .vtu per entry; VTKHDF: one file): a step per entry (its
    frequency), each component's point data (u_z_re, u_z_im …), the nodes' coordinates; lp.read_table reads it back."""
    pytest.importorskip("pyvista")
    t, vals = _p2_field()
    path = t.write(tmp_path / "u", Shape(values=values), fmt)
    back = lp.read_table(path)
    assert t.allclose(back, rtol=1e-8 if values == "re/im" else 1e-7, atol=1e-12)
    if fmt == "PVD":
        import pyvista as pv
        text = path.read_text()
        assert text.count("<DataSet") == 3 and 'timestep="200"' in text
        g = pv.read(path.parent / "u_files" / "u_00001_0.vtu")
        if values == "re/im":
            np.testing.assert_allclose(g.point_data["u_z_re"], vals[1][:, 1].real)
    why = formats.FORMATS[fmt].why_not(TABLES["f s"], Shape())
    assert "fields on their meshes" in why


def test_the_entries_alone_and_no_points():
    """A table of the entries alone (a mode table): a row per entry in any table format; a row per point refused."""
    t = Table(Entries({"mode": np.arange(3), "f [Hz]": np.array([50.0, 80.0, 120.0])}, ("mode",)), [])
    assert "no points" in formats.FORMATS["CSV"].why_not(t, Shape(layout="by point"))
    assert formats.FORMATS["CSV"].why_not(t, Shape(layout="by entry")) is None
