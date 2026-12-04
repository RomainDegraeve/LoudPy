"""
A simulation's report in one self-contained HTML file (lp.report): what was modelled, how it was solved and what came
out. It reads the simulation's document and the newest result of each of its studies, and shows

    the key numbers     each order's first mode, the impedance's peak (and the minimum above it), the moving mass
    the model           its geometry drawn with the parts named and the boundaries coloured, the parts (material,
                        damping, mesh, mass), the materials as used (ρ, E, ν, damping), the boundaries, the mesh
    the drive           each circuit's parts and values
    the studies         each one's settings, its result file, what it holds, how long its solve took
    the modes           every mode found: frequency, azimuthal order, damping
    the plots           every plot the simulation keeps, in its order — drawn once, or, when it has a slider (a mode,
                        a frequency, a time, a run), at each of its stops: the frequencies nearest the 1/3-octave
                        bands, the first modes, at most `frames` of them; a plot shown at an instant (show "instant")
                        has a second slider, its phase (every 30°; its first slider then has a third of the stops)

Fixed views (no 3D model in the page), each a vector figure (SVG: sharp at any size; a mesh, a field or a surface
drawn inside it as a picture of 256 colours), cut to what it draws (a half polar's half, a balloon's surface — not
the square or the box around them; every picture of a slider cut alike, so it does not jump), the tables as text: a
few MB, readable offline. Printed (the browser's "Save as PDF"), each slider is unrolled into its pictures.

    lp.report(doc)                                       <folder>/exports/<name>_report.html
    lp.report("sim/tweeter.loudpy.json", "report.html", frames=12)
"""
from __future__ import annotations

import base64
import copy
import datetime as _dt
import gzip
import html
import io
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from loudpy.errors import ResultsError

if TYPE_CHECKING:
    from loudpy.document import Document
    from loudpy.plot.spec import Control

PathLike = str | Path
SLIDERS = ("mode", "f", "t", "run", "phase")         # the dimensions a report walks (a phase: a curve at an instant)
PHASE_STOPS = 12                                     # a phase's stops: every 30°
NOT_SPEC = ("result", "export", "study", "overlay")  # a kept plot's keys that are not the PlotSpec's


# ── the entry point ──────────────────────────────────────────────────────────────────────────────────────────────
def report(document: Document | PathLike, path: PathLike | None = None, *, title: str | None = None,
           frames: int = 30, dpi: int = 150) -> Path:
    """Write the report of a simulation (module docstring): `document` an lp.Document (its folder known: saved or
    loaded) or the path of a .loudpy.json, or of a folder holding one; path (default: <folder>/exports/<name>
    _report.html); frames: the most pictures a slider shows; dpi: the resolution of what a figure draws as a picture
    (a mesh, a field, a surface). A plot that cannot be drawn says why in its place. The path written."""
    from loudpy._log import logger
    doc, folder = _document(document)
    newest = newest_results(doc, folder)
    loaded = {study: _load(p) for study, p in newest.items()}
    out = Path(path) if path is not None else folder / "exports" / f"{doc.name}_report.html"
    sections = [_cover(doc, folder, newest, loaded), _key_numbers(loaded),
                _model(loaded, dpi), _circuits(doc), _studies(doc, newest, loaded), _modes(loaded),
                _plots(doc, folder, newest, loaded, frames, dpi)]
    body = "\n".join(s for s in sections if s)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_page(title or f"{doc.name} — simulation report", body), encoding="utf-8")
    logger.info("report written: %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


def _document(document: Document | PathLike) -> tuple[Document, Path]:
    """(the document, its folder) of a document or of a path to it (a .loudpy.json, or a folder holding one)."""
    from loudpy.document import Document
    if isinstance(document, Document):
        if document.folder is None:
            raise ResultsError("lp.report: the document has no folder (save it, or load it from its file)")
        return document, Path(document.folder)
    p = Path(document)
    if p.is_dir():
        found = sorted(p.glob("*.loudpy.json"))
        if len(found) != 1:
            raise ResultsError(f"lp.report: {p} holds {len(found)} simulation documents (*.loudpy.json): name one")
        p = found[0]
    doc = Document.load(p)
    return doc, p.parent


def newest_results(doc: Document, folder: PathLike) -> dict[str, Path]:
    """{study name: its newest result file in the simulation's folder} (a study not run yet: left out)."""
    from loudpy.results.files import latest
    out = {}
    for s in doc.studies or []:
        try:
            out[s["name"]] = latest(folder, s["name"])
        except FileNotFoundError:                                    # (not run yet: said in the studies' table)
            continue
    return out


def _load(path: Path) -> Any:
    import loudpy as lp
    return lp.load(path)


def kept_plots(doc: Document) -> list[dict]:
    """The plots a simulation keeps, in its order: its own ("plots"), then each study's (with "study": its name);
    exports (an "export" or "items") left out — files, not pictures."""
    out = [copy.deepcopy(p) for p in doc.plots or []]
    for s in doc.studies or []:
        out += [{**copy.deepcopy(p), "study": s["name"]} for p in s.get("plots") or []]
    return [p for p in out if not (isinstance(p.get("export"), dict) or "items" in p)]


def result_of(spec: dict, folder: PathLike, newest: dict[str, Path]) -> Path | None:
    """The result file a kept plot reads: its study's newest; its "result" naming a study (its newest) or a file
    of the simulation's results (by its name); None: none of them there."""
    from loudpy.results.files import results_of
    if spec.get("study") in newest:
        return newest[spec["study"]]
    name = spec.get("result")
    if name in newest:
        return newest[name]
    return next((p for p in reversed(results_of(folder)) if p.stem == name), None)


# ── pictures ─────────────────────────────────────────────────────────────────────────────────────────────────────
HEAVY = 400                 # an artist of more pieces than this (a mesh, a field, a surface) is drawn as a picture
LARGER = {"field": 1.6, "view3d": 1.5, "balloon": 1.4, "polar": 1.3}   # a view's figure that much larger (its text
#                                                                      the same size: the drawing gets the room)
PAD = 0.1                   # inches of margin around what a picture draws
INK_DPI = 40                # the resolution at which what a figure draws is found (_inked)


def _figure(r: Any) -> Any:
    """The figure of a resolved plot as the report shows it: a field, a balloon or a polar larger (LARGER)."""
    from loudpy.plot.spec import figure_of
    fig = figure_of(r)
    fig.set_size_inches(fig.get_size_inches() * LARGER.get(r.view, 1.0))
    return fig


def _picture(fig: Any, dpi: int) -> str:
    """A figure as the page holds it (_vector), cut to what it draws."""
    svg, box, ink = _vector(fig, dpi)
    return _packed(svg, box, ink.padded(PAD))


def _pictures(drawn: list[tuple[str, Any, Any]]) -> list[str]:
    """The pictures of the frames of a slider [(SVG, box, ink) of each: _vector], every one cut to what any of them
    draws: the same size, the same place."""
    from matplotlib.transforms import Bbox
    crop = Bbox.union([ink for _, _, ink in drawn]).padded(PAD)
    return [_packed(svg, box, crop) for svg, box, _ in drawn]


def _vector(fig: Any, dpi: int) -> tuple[str, Any, Any]:
    """(SVG, the box it shows, the box of what it draws: _inked), in inches, of a figure — a vector image (its axes,
    text and curves sharp at any size; its text as text, the style's font family the fallback), its heavy artists (a
    mesh, a field, an image: more than HEAVY pieces; any surface of a 3D view) drawn inside it as pictures at `dpi` in
    256 colours, coordinates to 0.01 pt; the figure closed."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.collections import Collection
    from matplotlib.image import AxesImage
    for ax in fig.axes:
        for a in ax.get_children():
            if isinstance(a, AxesImage) or (isinstance(a, Collection) and (ax.name == "3d" or
                                                                           len(a.get_paths()) > HEAVY)):
                a.set_rasterized(True)
    fig.draw_without_rendering()                    # (its layout made: the box is the one it is drawn in)
    box = fig.get_tightbbox().padded(PAD)
    ink = _inked(fig, box)
    buf = io.BytesIO()
    generic = mpl.rcParams["font.family"][0]
    with mpl.rc_context({"svg.fonttype": "none"}):
        fig.savefig(buf, format="svg", dpi=dpi, bbox_inches=box, metadata={"Date": None, "Creator": None})
    plt.close(fig)
    svg = re.sub(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)", _fewer_colours, buf.getvalue().decode("utf-8"))
    svg = re.sub(r'="([^"]*)"', _shorter, svg)                              # (attributes only: not the text)
    return re.sub(r"font-family: ('[^']+')", rf"font-family: \1, {generic}", svg), box, ink


def _inked(fig: Any, box: Any) -> Any:
    """The box (inches) of what a figure draws in `box`: its pixels other than its background (a corner of `box`,
    inside the margin), found at INK_DPI — a half polar's half, a balloon's surface, not the square or the box around
    them; `box` when it draws nothing."""
    from matplotlib.transforms import Bbox
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=INK_DPI, bbox_inches=box)
    pixels = np.asarray(Image.open(buf).convert("RGB"), dtype=float)
    rows, cols = np.nonzero(np.abs(pixels - pixels[0, 0]).max(axis=2) > 8)
    if not rows.size:
        return box
    return Bbox.from_extents(box.x0 + cols.min() / INK_DPI, box.y1 - (rows.max() + 1) / INK_DPI,
                             box.x0 + (cols.max() + 1) / INK_DPI, box.y1 - rows.min() / INK_DPI)


def _packed(svg: str, box: Any, crop: Any) -> str:
    """A picture of the page: an SVG drawn in `box` showing `crop` (inches; 72 pt each) — gzip-compressed, in base64
    (the page unpacks it: JS)."""
    x, y, w, h = (crop.x0 - box.x0) * 72, (box.y1 - crop.y1) * 72, crop.width * 72, crop.height * 72
    svg, n = re.subn(r'width="[\d.]+pt" height="[\d.]+pt" viewBox="[^"]*"',
                     f'width="{w:.2f}pt" height="{h:.2f}pt" viewBox="{x:.2f} {y:.2f} {w:.2f} {h:.2f}"', svg, count=1)
    if n != 1:
        raise ValueError("an SVG without the size of its page: not one matplotlib wrote")
    return base64.b64encode(gzip.compress(svg.encode("utf-8"), mtime=0)).decode("ascii")


def _img(picture: str, alt: str) -> str:
    """The tag of a picture (_picture): unpacked by the page's script."""
    return f'<img data-z="{picture}" alt="{_e(alt)}">'


def _shorter(m: re.Match) -> str:
    """An SVG attribute's numbers to 0.01 (pt: what a screen shows); a picture's data left as it is."""
    if m.group(1).startswith("data:"):
        return m.group(0)
    return '="' + re.sub(r"(\d\.\d\d)\d+", r"\1", m.group(1)) + '"'


def _fewer_colours(m: re.Match) -> str:
    """An embedded PNG (a match of its base64) in 256 colours, its transparency kept."""
    from PIL import Image
    image = Image.open(io.BytesIO(base64.b64decode(re.sub(r"\s", "", m.group(1))))).convert("RGBA")
    out = io.BytesIO()
    image.quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(out, format="PNG",
                                                                                         optimize=True)
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def stops(control: Control, most: int) -> list[int]:
    """The positions a report shows of a slider: a phase's every 360°/`most`; every one when there are at most
    `most`; else a frequency's the values nearest the 1/3-octave band centres (1 kHz · 2^(k/3)), the first `most`
    modes, or `most` evenly spread (a time, a run) — at most `most`, the first and the last of an even spread kept."""
    n, most = len(control.values), max(1, int(most))
    if control.dim == "phase":                                            # (a cycle: 360° is 0°, not shown twice)
        return list(range(0, n, max(1, round(n / most))))[:most]
    if n <= most:
        return list(range(n))
    if control.dim == "mode":
        return list(range(most))
    if control.dim == "f":
        f = np.asarray(control.values, float)
        k = np.arange(np.floor(3 * np.log2(max(f.min(), 1e-9) / 1000)), np.ceil(3 * np.log2(f.max() / 1000)) + 1)
        near = sorted({int(np.argmin(np.abs(np.log(f) - np.log(1000 * 2 ** (j / 3))))) for j in k})
        if len(near) <= most:
            return near
        return [near[int(i)] for i in np.unique(np.round(np.linspace(0, len(near) - 1, most)))]
    return [int(i) for i in np.unique(np.round(np.linspace(0, n - 1, most)))]


def _drawn(res: Any, spec: dict, frames: int, dpi: int) -> tuple[str, list, list, list | None]:
    """(heading, its sliders [(dimension, label, [each stop's text])], its pictures [(their stop on each slider,
    caption, picture)] — one, or one per stop of its sliders —, a table view's [header, rows]) of a kept plot on its
    results."""
    from itertools import product

    from loudpy.plot import style
    from loudpy.plot.spec import PlotSpec
    ps = PlotSpec.from_dict({k: v for k, v in spec.items() if k not in NOT_SPEC})
    first = ps.resolve(res)
    if first.view == "table":
        header, rows = first.table()
        return first.heading(), [], [], [header, rows]
    moving = [c for c in first.controls if c.dim in SLIDERS and len(c.values) > 1]
    with style.context():
        if not moving:
            return first.heading(), [], [((), first.heading(), _picture(_figure(first), dpi))], None
        at = [stops(c, PHASE_STOPS if c.dim == "phase" else frames if len(moving) == 1 else max(2, frames // 3))
              for c in moving]
        drawn = []
        for key in product(*(range(len(a)) for a in at)):
            s = copy.deepcopy(ps)
            for c, a, k in zip(moving, at, key, strict=True):
                s.at[c.dim] = {"index": a[k]}
            caption = " · ".join(f"{c.label}: {c.text(a[k])}" for c, a, k in zip(moving, at, key, strict=True))
            drawn.append((key, caption, _vector(_figure(s.resolve(res)), dpi)))
    pictures = [(key, caption, picture) for (key, caption, _), picture
                in zip(drawn, _pictures([d for *_, d in drawn]), strict=True)]
    return first.title, [(c.dim, c.label, [c.text(i) for i in a]) for c, a in zip(moving, at, strict=True)], \
        pictures, None


def _geometry(res: Any, dpi: int) -> list[tuple[str, str]]:
    """The 2D section's pictures, [(caption, picture)] (none: a 3D model — its views are the plots'): the parts, each
    filled in its colour and named in a legend; the boundaries, each a coloured line on the parts in grey, its edges'
    midpoints marked (a short one shows); the whole domain: the air's groups, the parts, the boundaries of the air
    alone."""
    import matplotlib.pyplot as plt

    from loudpy.plot import style
    if int(res.model.data.get("dim", 3)) != 2:
        return []
    groups, parts = res.model.groups, _section(res)
    solid = {g: v for g, v in parts.items() if groups.get(g, {}).get("role") == "solid"}
    air = {g: v for g, v in parts.items() if g not in solid}
    drawn = [(name, seg, physics) for name, b in sorted(_boundaries(res).items())
             for seg, physics in [_edges_xy(res, b)] if seg is not None and len(seg)]
    colour = {d[0]: plt.get_cmap("tab10")(k % 10) for k, d in enumerate(drawn)}
    drawn.sort(key=lambda d: -len(d[1]))                                   # (the long ones first, the short on top)
    with style.context():
        out = [("the parts", _picture(_parts_figure(solid, groups), dpi)),
               ("the boundaries", _picture(_boundaries_figure(solid, drawn, colour), dpi))]
        if air:
            out.append(("the whole domain", _picture(_domain_figure(solid, air, drawn, colour), dpi)))
    return out


def _fill(ax: Any, xy: np.ndarray, tri: np.ndarray, colour: Any) -> None:
    """A mesh group's triangles filled in one colour [mm] (their edges in it too: no hairline between them)."""
    from matplotlib.collections import PolyCollection
    ax.add_collection(PolyCollection(xy[tri[:, :3]] * 1e3, facecolors=[colour], edgecolors=[colour],
                                     linewidths=0.2))


def _framed(ax: Any, groups: dict, title: str, handles: list) -> Any:
    """The axes fitted to the groups drawn (equal scales, r and z in mm), the legend outside on the right."""
    xy = np.concatenate([xy[np.unique(tri[:, :3])] for xy, tri in groups.values()]) * 1e3
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = 0.05 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("z [mm]")
    ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), title=title,
              title_fontsize=8, frameon=False)
    return ax.figure


def _parts_figure(solid: dict, groups: dict) -> Any:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    _fig, ax = plt.subplots(figsize=(7.0, 4.6))
    regions = list(dict.fromkeys(groups[g].get("region", g) for g in solid))
    colour = {r: plt.get_cmap("tab10")(k % 10) for k, r in enumerate(regions)}
    for g, (xy, tri) in solid.items():
        _fill(ax, xy, tri, colour[groups[g].get("region", g)])
    return _framed(ax, solid, "parts", [Patch(facecolor=colour[r], label=r) for r in regions])


def _boundaries_figure(solid: dict, drawn: list, colour: dict) -> Any:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    _fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for xy, tri in solid.values():
        _fill(ax, xy, tri, (0.84, 0.86, 0.88))
    for name, seg, _physics in drawn:
        ax.add_collection(LineCollection(seg * 1e3, colors=[colour[name]], linewidths=1.6))
        mid = seg.mean(axis=1) * 1e3
        ax.plot(mid[:, 0], mid[:, 1], "o", ms=2.2, color=colour[name])
    handles = [Line2D([], [], color=colour[n], marker="o", ms=3, lw=1.6, label=n) for n in sorted(colour)]
    return _framed(ax, solid, "boundaries", handles)


def _domain_figure(solid: dict, air: dict, drawn: list, colour: dict) -> Any:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    _fig, ax = plt.subplots(figsize=(7.0, 4.6))
    pale = plt.get_cmap("Pastel1")
    handles: list = []
    for k, (g, (xy, tri)) in enumerate(air.items()):
        _fill(ax, xy, tri, pale(k % 9))
        handles.append(Patch(facecolor=pale(k % 9), label=g))
    for xy, tri in solid.values():
        _fill(ax, xy, tri, (0.3, 0.33, 0.36))
    handles.append(Patch(facecolor=(0.3, 0.33, 0.36), label="the parts"))
    for name, seg, physics in drawn:
        if physics == "air":
            ax.add_collection(LineCollection(seg * 1e3, colors=[colour[name]], linewidths=1.8))
            handles.append(Line2D([], [], color=colour[name], lw=1.8, label=name))
    return _framed(ax, {**air, **solid}, "domain", handles)


def _section(res: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{mesh group: (node coordinates, triangles as rows)} of the 2D meshes a result holds: its structure and its
    air (the first block's)."""
    out: dict = {}
    for physics in ("solid", "air"):
        try:
            mesh = res.mesh(physics=physics, block=0)
        except (ResultsError, KeyError, ValueError, TypeError):           # (no such physics in this result)
            continue
        xy = np.asarray(mesh.coords, float)[:, :2]
        for name, g in mesh.groups.items():
            if g.dim == 2 and name not in out:
                out[name] = (xy, mesh.rows_of(np.asarray(g.cells).ravel()).reshape(np.shape(g.cells)))
    return out


def _boundaries(res: Any) -> dict:
    """{name: {"node_tags", "edges"}} of a result's boundaries on its first block's meshes (the ones drawn: a sweep
    remeshed per band has its own per block)."""
    from loudpy.results.boundaries import boundaries_of
    return boundaries_of(res, res.blocks[0])


def _edges_xy(res: Any, boundary: dict) -> tuple[np.ndarray | None, str | None]:
    """(the segments (n, 2, 2) of a boundary's edges [m], the physics whose mesh holds their nodes: the structure's
    first); (None, None): neither."""
    tags = np.asarray(boundary["edges"])[:, :2]
    for physics in ("solid", "air"):
        try:
            mesh = res.mesh(physics=physics, block=0)
            rows = mesh.rows_of(tags)
        except (ResultsError, KeyError, ValueError, TypeError):           # (a node of the other physics' mesh)
            continue
        xy = np.asarray(mesh.coords, float)[:, :2]
        return np.stack([xy[rows[:, 0]], xy[rows[:, 1]]], axis=1), physics
    return None, None


# ── numbers ──────────────────────────────────────────────────────────────────────────────────────────────────────
def masses(res: Any) -> dict[str, float]:
    """{part: mass [kg]} of a result's solid parts, from its mesh and the densities it used: ρ ∫ 2πr dA (a 2D
    axisymmetric section), ρ ∫ dV (3D)."""
    groups = res.model.groups
    out: dict[str, float] = {}
    for name, (xy, tri) in _section(res).items():
        g = groups.get(name, {})
        if g.get("role") != "solid" or g.get("rho") is None:
            continue
        p = xy[tri[:, :3]]
        d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        m = float(g["rho"]) * float(np.sum(2 * np.pi * p[:, :, 0].mean(axis=1) * area))
        out[g.get("region", name)] = out.get(g.get("region", name), 0.0) + m
    return out


def _impedance(res: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """(f, |Z|) of a frequency result driven through a coil; None: it has no impedance."""
    from loudpy.plot.catalog import quantities
    from loudpy.plot.spec import PlotSpec
    if res.kind != "frequency" or "impedance" not in quantities(res):
        return None
    z = PlotSpec(quantity="impedance").evaluate(res)
    return np.asarray(z.coords["f"], float), np.abs(np.asarray(z.values)).ravel()


def solve_seconds(res: Any) -> float | None:
    """The wall time of the solve that made a result [s] (meta "solve_seconds", loudpy.study.base.timed); None: not
    recorded (a result written before loudpy recorded it)."""
    v = res.meta.get("solve_seconds")
    return None if v is None else float(v)


def _duration(seconds: float) -> str:
    """A time as read: 42 s, 3 min 05 s, 1 h 02 min."""
    t = round(float(seconds))
    if t < 60:
        return f"{seconds:.3g} s"
    if t < 3600:
        return f"{t // 60} min {t % 60:02d} s"
    return f"{t // 3600} h {t % 3600 // 60:02d} min"


def _hz(f: float) -> str:
    from loudpy.results.quantities import pretty
    return pretty(float(f), "Hz")


# ── sections ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _e(x: Any) -> str:
    return html.escape(str(x))


def _table(header: list, rows: list, cls: str = "") -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _num(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return f"{float(v):.{digits}g}"
    return str(v)


def _cover(doc: Document, folder: Path, newest: dict[str, Path], loaded: dict[str, Any]) -> str:
    import loudpy as lp
    now = _dt.datetime.now(_dt.UTC).astimezone().strftime("%Y-%m-%d %H:%M")
    rows = [["simulation", doc.name], ["folder", str(folder)], ["written", now],
            ["loudpy", lp.__version__]]
    rows += [[f"result of {s}", f"{p.name} ({p.stat().st_size / 1e6:.0f} MB)"] for s, p in newest.items()]
    took = [solve_seconds(r) for r in loaded.values()]
    if took:
        rows.append(["computation time", "unknown (a result solved before loudpy recorded it)" if None in took
                     else f"{_duration(sum(t for t in took if t is not None))} (the studies' solves)"])
    return f'<section id="cover"><h1>{_e(doc.name)}</h1><p class="sub">simulation report</p>' + \
        _table(["", ""], rows, "kv") + "</section>"


def _key_numbers(loaded: dict[str, Any]) -> str:
    rows = []
    for study, res in loaded.items():
        if res.kind == "modes":
            for m in res.orders:
                f = np.asarray(res.order(m).values, float)
                if len(f):
                    rows.append([study, f"first mode, m = {m}", _hz(f[0])])
        z = _impedance(res)
        if z is not None:
            f, mag = z
            k = int(np.argmax(mag))
            rows.append([study, "impedance peak", f"{mag[k]:.2f} Ω at {_hz(f[k])}"])
            if k < len(f) - 1:
                j = k + int(np.argmin(mag[k:]))
                rows.append([study, "impedance minimum above it", f"{mag[j]:.2f} Ω at {_hz(f[j])}"])
    first = next(iter(loaded.values()), None)
    if first is not None:
        mass = masses(first)
        if mass:
            rows.append(["model", "mass of the parts", f"{sum(mass.values()) * 1e3:.3g} g"])
    if not rows:
        return ""
    return '<section id="numbers"><h2>Key numbers</h2>' + _table(["from", "what", "value"], rows) + "</section>"


def _model(loaded: dict[str, Any], dpi: int) -> str:
    """The model as solved (the richest result's record: its air too): geometry, parts, materials, boundaries,
    mesh."""
    if not loaded:
        return ""
    res = max(loaded.values(), key=lambda r: len(_section(r)))
    desc = res.model
    data, groups = desc.data, desc.groups
    what = (f"{_e(str(data.get('geometry', {}).get('name', '')))} — {int(data.get('dim', 0))}D, "
            f"P{int(data.get('mesh_order', 0))} elements, grading {_num(data.get('grading'))}")
    out = ['<section id="model"><h2>Model</h2>', f"<p>{what}</p>"]
    pictures = _geometry(res, dpi)
    if pictures:
        out.append('<div class="pics">' + "".join(f'<figure>{_img(p, c)}<figcaption>{_e(c)}'
                                                  "</figcaption></figure>" for c, p in pictures) + "</div>")
    mass = masses(res)
    count = {g.get("region", k): 0 for k, g in groups.items()}
    for name, (_xy, tri) in _section(res).items():
        r = groups.get(name, {}).get("region", name)
        count[r] = count.get(r, 0) + len(tri)
    rows = [[r["name"], r["type"], r.get("material") or "—", _damping(r.get("damping")), _size(r),
             count.get(r["name"], "—"), f"{mass[r['name']] * 1e3:.3g} g" if r["name"] in mass else "—"]
            for r in data.get("regions", [])]
    out.append("<h3>Parts</h3>" + _table(["part", "kind", "material", "damping", "element size", "elements",
                                          "mass"], rows))
    out.append("<h3>Materials as used</h3>" + _materials(data.get("regions", []), groups, data.get("materials")))
    rows = [[b["name"], b["type"], ", ".join(f"{k} {v}" for k, v in b.items() if k not in ("name", "type", "on")
                                             and v is not None) or "—",
             len(_boundaries(res).get(b["name"], {}).get("edges", [])), b.get("on") or "—"]
            for b in data.get("boundaries", [])]
    out.append("<h3>Boundaries</h3>" + _table(["boundary", "kind", "settings", "edges", "picked by"], rows, "wrap"))
    out.append("<h3>Mesh</h3>" + _meshes(loaded))
    return "\n".join(out) + "</section>"


def _damping(d: dict | None) -> str:
    """A part's damping as set: its type, its values (none set: the material's)."""
    if not d:
        return "—"
    values = ", ".join(f"{k} {_num(v)}" for k, v in d.items() if k != "type" and v is not None)
    return f"{d.get('type', '—')} ({values or 'the material’s values'})"


def _size(region: dict) -> str:
    """A part's element size as set: mm, or a solid's default (a third of its thickness)."""
    if region.get("mesh_size") is not None:
        return f"{float(region['mesh_size']) * 1e3:.3g} mm"
    return "⅓ of the thickness" if region["type"] == "Solid" else "—"


def _materials(regions: list, groups: dict, library: Any) -> str:
    """One row per material the model uses, with the values the solve read (a part that sets its own: a row of its
    own), the parts using it and the library's source."""
    material_of = {r["name"]: r.get("material") or "—" for r in regions}
    keys = ("rho", "E", "nu", "c", "eta", "alpha_ray", "beta_ray")
    used: dict = {}                                                       # (material, values) → parts
    for g in groups.values():
        region = g.get("region")
        users = used.setdefault((material_of.get(region, "—"), tuple(g.get(k) for k in keys)), [])
        if region not in users:
            users.append(region)
    sources = _sources(library)
    rows = [[name, ", ".join(users), *(_num(v) for v in values), sources.get(name, "—")]
            for (name, values), users in used.items()]
    return _table(["material", "used by", "ρ [kg/m³]", "E [Pa]", "ν", "c [m/s]", "η", "Rayleigh α [1/s]",
                   "Rayleigh β [s]", "source"], rows, "wrap")


def _sources(library: Any) -> dict[str, str]:
    """{material: its "source"} of a materials library file; {} when it is not a readable file (its sources are then
    shown as unknown, "—")."""
    if not (isinstance(library, str) and Path(library).is_file()):
        return {}
    try:
        found = json.loads(Path(library).read_text(encoding="utf-8")).get("materials", {})
    except (OSError, ValueError) as e:                                    # (said in the log; the sources shown "—")
        from loudpy._log import logger
        logger.warning("report: the materials library %s is not readable: %s", library, e)
        return {}
    return {k: str(v["source"]) for k, v in found.items() if isinstance(v, dict) and v.get("source")}


def _meshes(loaded: dict[str, Any]) -> str:
    """Each study's meshes: the structure's (one for every band), the air's (one per band of a remeshed sweep: the
    band, its wavelength at the top and the largest edge)."""
    rows = []
    for study, res in loaded.items():
        for physics in ("solid", "air"):
            for k, b in enumerate(res.blocks):
                try:
                    mesh = res.mesh(physics=physics, block=k)
                except (ResultsError, KeyError, ValueError, TypeError, IndexError):   # (no such mesh here)
                    break
                cells = sum(len(g.cells) for g in mesh.groups.values() if g.dim >= 2)
                edge = _largest_edge(mesh)
                meta = b.meta or {}
                banded = physics == "air" and "band_start" in meta
                if banded:
                    lam = float(meta["wavelength"])
                    rows.append([study, physics, f"{_hz(meta['band_start'])} – {_hz(meta['band_top'])}",
                                 mesh.n_nodes, cells, f"{edge * 1e3:.3g}", f"{lam * 1e3:.3g}", f"{lam / edge:.1f}"])
                    continue
                rows.append([study, physics, "—", mesh.n_nodes, cells, f"{edge * 1e3:.3g}", "—", "—"])
                break                                                    # (one mesh for every block)
    return _table(["study", "physics", "band", "nodes", "elements", "largest edge [mm]", "λ at the band top [mm]",
                   "λ / largest edge"], rows)


def _largest_edge(mesh: Any) -> float:
    """The longest element edge of a 2D mesh [m] (where it is coarsest)."""
    xy = np.asarray(mesh.coords, float)[:, :2]
    longest = 0.0
    for g in mesh.groups.values():
        if g.dim != 2:
            continue
        tri = mesh.rows_of(np.asarray(g.cells).ravel()).reshape(np.shape(g.cells))[:, :3]
        e = np.linalg.norm(xy[tri] - xy[np.roll(tri, 1, axis=1)], axis=2)
        longest = max(longest, float(e.max()))
    return longest


def _value(v: Any) -> str:
    """A study setting as read: a node "Type(a=…)", a frequency list "from – to, n points, spacing"."""
    if isinstance(v, dict) and {"from", "to", "points"} <= set(v):
        return f"{_hz(v['from'])} – {_hz(v['to'])}, {v['points']} points, {v.get('spacing', 'linear')}"
    if isinstance(v, dict) and "type" in v:
        params = v.get("params") or {}
        if v["type"] == "CircuitRef":
            return f"{params.get('name')} (a circuit)"
        inner = ", ".join(f"{k}={_value(x)}" for k, x in params.items() if x is not None)
        return f"{v['type'].removeprefix('circuit.')}({inner})"
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in v[:12]) + (", …" if len(v) > 12 else "") + "]"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _circuits(doc: Document) -> str:
    if not doc.circuits:
        return ""
    out = ['<section id="drive"><h2>Drive</h2>']
    for name, node in doc.circuits.items():
        rows = []
        for part in (node.get("params") or {}).get("parts", []):
            p = dict(part.get("params") or {})
            kind = part.get("type", "").removeprefix("circuit.")
            nodes = f"{p.pop('a', '—')} – {p.pop('b', '0')}"
            label = p.pop("name", "—")
            rows.append([label, kind, nodes, ", ".join(f"{k} = {_value(v)}" for k, v in p.items() if v is not None)])
        out.append(f"<h3>{_e(name)}</h3>" + _table(["part", "kind", "nodes", "values"], rows))
    return "\n".join(out) + "</section>"


def _studies(doc: Document, newest: dict[str, Path], loaded: dict[str, Any]) -> str:
    out = ['<section id="studies"><h2>Studies</h2>']
    for s in doc.studies or []:
        rows = [[k, _value(v)] for k, v in (s.get("params") or {}).items() if v is not None]
        res = loaded.get(s["name"])
        if res is None:
            rows.append(["result", "not run yet"])
        else:
            vals = np.asarray(res.values, float)
            what = "modes" if res.kind == "modes" else "entries"
            held = f" — {len(vals)} {what}, {_hz(vals.min())} – {_hz(vals.max())}" if len(vals) else ""
            rows.append(["result", newest[s["name"]].name + held])
            took = solve_seconds(res)
            rows.append(["computed", "unknown (solved before loudpy recorded it)" if took is None else
                         f"{_duration(took)}, started {str(res.meta.get('solved_at', '—')).replace('T', ' ')}"])
        out.append(f"<h3>{_e(s['name'])} — {_e(s.get('type', ''))}</h3>" + _table(["setting", "value"], rows, "kv"))
    return "\n".join(out) + "</section>"


def _modes(loaded: dict[str, Any]) -> str:
    """Every mode of each modal study (folded: one line opens it): frequency, azimuthal order, damping."""
    out = []
    for study, res in loaded.items():
        if res.kind != "modes":
            continue
        t = res.table()
        rows = [[i, f"{f:.1f}", int(m) if np.isfinite(m) else "—", f"{z:.3g}" if np.isfinite(z) else "—",
                 f"{q:.3g}" if np.isfinite(q) else "—"]
                for i, (f, m, z, q) in enumerate(zip(np.asarray(t["f [Hz]"], float), np.asarray(t["order"], float),
                                                     np.asarray(t["zeta"], float), np.asarray(t["Q"], float),
                                                     strict=True))]
        f = np.asarray(t["f [Hz]"], float)
        out.append(f"<h3>{_e(study)}</h3><details><summary>{len(f)} modes, {_hz(f.min())} – {_hz(f.max())}</summary>"
                   + _table(["#", "f [Hz]", "order m", "ζ", "Q"], rows, "narrow") + "</details>")
    return '<section id="modes"><h2>Modes</h2>' + "\n".join(out) + "</section>" if out else ""


def _plots(doc: Document, folder: Path, newest: dict[str, Path], loaded: dict[str, Any], frames: int,
           dpi: int) -> str:
    from loudpy._log import logger
    out = ['<section id="plots"><h2>Plots</h2>']
    for n, spec in enumerate(kept_plots(doc)):
        name = spec.get("name") or spec.get("quantity", "plot")
        path = result_of(spec, folder, newest)
        anchor = f"plot{n}"
        if path is None:
            out.append(f'<div class="plot" id="{anchor}"><h3>{_e(name)}</h3><p class="err">not drawn: no result of '
                       f"{_e(spec.get('study') or spec.get('result'))} in this folder</p></div>")
            continue
        res = next((r for s, r in loaded.items() if newest[s] == path), None) or _load(path)
        try:
            heading, sliders, pictures, table = _drawn(res, spec, frames, dpi)
        except (ResultsError, ValueError, LookupError, TypeError) as e:     # (a spec these results refuse, a view
            # its data does not fit: said in its place, the next one drawn)
            logger.warning("report: plot %r not drawn: %s", name, e)
            out.append(f'<div class="plot" id="{anchor}"><h3>{_e(name)}</h3><p class="err">not drawn: {_e(e)}</p>'
                       "</div>")
            continue
        out.append(_plot_html(anchor, name, f"{heading} · {path.name}", sliders, pictures, table))
    return "\n".join(out) + "</section>"


def _plot_html(anchor: str, name: str, sub: str, sliders: list, pictures: list, table: list | None) -> str:
    """A plot's block: its table, its picture, or its pictures under its sliders (one row of controls each; printed,
    the stops of its first slider only)."""
    head = f'<div class="plot" id="{anchor}"><h3>{_e(name)}</h3><p class="sub">{_e(sub)}</p>'
    if table is not None:
        header, rows = table
        return head + _table(header, rows, "narrow") + "</div>"
    if not sliders:
        return head + f'<figure class="one">{_img(pictures[0][2], name)}</figure></div>'
    figs = "".join(f'<figure class="frame{" later" if any(key[1:]) else ""}" data-k="{",".join(map(str, key))}">'
                   f'{_img(p, c)}<figcaption>{_e(c)}</figcaption></figure>' for key, c, p in pictures)
    rows = "".join(f'<div class="controls" data-ms="{120 if dim == "phase" else 700}"><span class="name">{_e(label)}'
                   '</span><button class="prev">◀</button><button class="play">▶ play</button><input type="range" '
                   f'min="0" max="{len(texts) - 1}" value="0"><button class="next">▶</button><span class="stop">'
                   "</span></div>" for dim, label, texts in sliders)
    labels = _e(json.dumps([texts for _dim, _label, texts in sliders]))
    return head + f'<div class="slider" data-labels="{labels}">{rows}<div class="frames">{figs}</div></div></div>'


# ── the page ─────────────────────────────────────────────────────────────────────────────────────────────────────
CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#1d232a;background:#fff;margin:0}
main{max-width:1100px;margin:0 auto;padding:16px 24px 64px}
nav{position:sticky;top:0;background:#f5f7fa;border-bottom:1px solid #dde3ea;padding:8px 24px;font-size:13px;z-index:2}
nav a{margin-right:14px;color:#2f5d8a;text-decoration:none}
h1{font-size:26px;margin:24px 0 0}h2{font-size:20px;border-bottom:2px solid #2f5d8a;padding-bottom:4px;margin-top:36px}
h3{font-size:15px;margin:22px 0 6px}.sub{color:#5b6670;margin:2px 0 10px;font-size:13px}
table{border-collapse:collapse;margin:6px 0 12px;font-size:13px;width:100%}
th,td{border:1px solid #dde3ea;padding:3px 8px;text-align:left;vertical-align:top}th{background:#f5f7fa}
table.kv td:first-child{width:28%;color:#5b6670}table.narrow{width:auto}table.wrap td{overflow-wrap:anywhere}
figure{margin:6px 0}img{max-width:100%;height:auto;display:block}figcaption{font-size:12px;color:#5b6670}
.plot img{width:100%;max-height:88vh;object-fit:contain}.pics img{width:100%}
.plot{margin-bottom:28px;break-inside:avoid}
.pics{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px}.err{color:#a03030}.note{font-size:12px;color:#5b6670}
.frame{display:none}.frame.on{display:block}.frame figcaption{display:none}
.controls{display:flex;align-items:center;gap:8px;margin:4px 0}.controls input{flex:1}
.controls button{border:1px solid #c5ced8;background:#f5f7fa;border-radius:4px;padding:2px 10px;cursor:pointer}
.stop{min-width:190px;font-size:13px;font-variant-numeric:tabular-nums}
.controls .name{min-width:72px;font-size:13px;color:#5b6670}
details summary{cursor:pointer;color:#2f5d8a}
@media print{nav,.controls{display:none}.frame{display:block;break-inside:avoid}.frame figcaption{display:block}
.frame.later{display:none}
.frames{display:grid;grid-template-columns:1fr 1fr;gap:8px}details>*{display:block}main{max-width:none}}
"""

JS = """
function unpack(img) {                       // a figure's gzip-compressed SVG (data-z) made its source, once
  if (!img || img.dataset.state) { return Promise.resolve(); }
  img.dataset.state = 'unpacking';
  var bytes = Uint8Array.from(atob(img.dataset.z), function (c) { return c.charCodeAt(0); });
  var svg = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(svg).blob().then(function (b) {
    img.src = URL.createObjectURL(new Blob([b], {type: 'image/svg+xml'})); });
}
if (typeof DecompressionStream === 'undefined') {
  document.getElementById('old').hidden = false;
}
document.querySelectorAll('.slider').forEach(function (s) {
  var labels = JSON.parse(s.dataset.labels), rows = s.querySelectorAll('.controls'), frames = {};
  var idx = labels.map(function () { return 0; });
  s.querySelectorAll('.frame').forEach(function (f) { frames[f.dataset.k] = f; });
  function show() {
    var key = idx.join(',');
    unpack(frames[key].querySelector('img'));
    Object.keys(frames).forEach(function (k) { frames[k].classList.toggle('on', k === key); });
    rows.forEach(function (row, d) {
      row.querySelector('input').value = idx[d];
      var stop = labels[d][idx[d]] + '  (' + (idx[d] + 1) + ' / ' + labels[d].length + ')';
      row.querySelector('.stop').textContent = stop;
    });
  }
  rows.forEach(function (row, d) {
    var n = labels[d].length, play = row.querySelector('.play'), timer = null;
    function go(k) { idx[d] = (k + n) % n; show(); }
    row.querySelector('input').addEventListener('input', function (e) { go(+e.target.value); });
    row.querySelector('.prev').onclick = function () { go(idx[d] - 1); };
    row.querySelector('.next').onclick = function () { go(idx[d] + 1); };
    play.onclick = function () {
      if (timer) { clearInterval(timer); timer = null; play.textContent = '\\u25b6 play'; return; }
      timer = setInterval(function () { go(idx[d] + 1); }, +row.dataset.ms);
      play.textContent = '\\u275a\\u275a pause';
    };
  });
  show();
});
if (typeof DecompressionStream !== 'undefined') {    // the figures in view first, then every other (printing)
  var all = Array.prototype.slice.call(document.querySelectorAll('img[data-z]'));
  var first = all.filter(function (i) { var f = i.closest('.frame'); return !f || f.classList.contains('on'); });
  first.concat(all).reduce(function (done, img) { return done.then(function () { return unpack(img); }); },
                           Promise.resolve());
}
window.addEventListener('beforeprint', function () {
  document.querySelectorAll('details').forEach(function (d) { d.open = true; }); });
"""


def _page(title: str, body: str) -> str:
    links = "".join(f'<a href="#{k}">{v}</a>' for k, v in (("numbers", "Key numbers"), ("model", "Model"),
                                                            ("drive", "Drive"), ("studies", "Studies"),
                                                            ("modes", "Modes"), ("plots", "Plots"))
                    if f'id="{k}"' in body)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{_e(title)}</title><style>{CSS}</style></head>'
            f'<body><nav>{links}</nav><main><p id="old" class="err" hidden>This browser cannot unpack the figures '
            "(Chrome or Edge 80, Safari 16.4, Firefox 113 or newer can).</p>"
            f"{body}</main><script>{JS}</script></body></html>")


__all__ = ["report", "newest_results", "kept_plots", "result_of", "stops", "masses", "solve_seconds", "SLIDERS",
           "PHASE_STOPS"]
