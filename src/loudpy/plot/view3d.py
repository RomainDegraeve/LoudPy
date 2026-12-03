"""
3D views: pyvista scenes rendered off screen into matplotlib axes, with loudpy colormaps and
matplotlib colour bars (so 3D figures share fonts, sizes and labels with the 2D ones).

    v = lp.plot.View3D(size=(900, 700))
    v.add(lp.plot.view3d.tet_grid(field.mesh, field.spl().values), quantity="spl", clim=(60, 110))
    v.add(res.driver("top").surface(500)[0], scalars="|u|", cmap="viridis", colorbar=False)
    v.camera((1.0, 0.7, 1.0), focus=(0.1, 0.1, 0), up=(0, 1, 0))
    ax = v.show(ax)                                    # image + colour bars in the axes

    v.save("view.png")                                 # .png .jpg .pdf .svg: the figure (image + colour bars)
    v.save("view.html")                                # interactive, self-contained (no server, no package)
    v.save("view.glb")                                 # 3D model with its colours (Blender, PowerPoint, web; .gltf)
    v.save("view.vtm")                                 # the datasets with their values (ParaView)
    v.interactive()                                    # a window to turn the scene (or inline in Jupyter)

    res.field("p", f=500).view(cut=((1, 0, 0), (0, 0, 0)))  a View3D of a Field (3D, or a 2D displacement revolved)
    scene_res.view(500)                                       one view of a scene result

Datasets:
    tet_grid(mesh, values)        P2 tetrahedra as linear sub-tetrahedra through the mid-edge nodes
    tri_surface(mesh, group, values)   a TRI6 surface group as linear sub-triangles
    clip(grid, normal, origin)    the part of a grid on one side of a plane (a cut-away view)
    shown_3d(grid, in3d, cut, slices)   a 3D field as shown (cut-away, slices, inner surfaces, skin) and the model's
                                  edges (the air's inner faces: cabinet, drivers)
    isolines(meshes, levels)      iso-value lines of point data on surfaces
    edges(meshes)                 feature edges (wall corners) of surfaces
    dashed(a, b)                  a dashed segment (outlines of removed parts)
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from loudpy.geometry.mesh import SUB_TET10 as _SUB_TET  # gmsh TET10 → 8 tetrahedra
from loudpy.plot import display, style
from loudpy.plot.frames import Frames, instant_amplitudes, instant_range
from loudpy.results.quantities import quantity as as_quantity

if TYPE_CHECKING:
    import pyvista as pv
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from numpy.typing import ArrayLike

    from loudpy.results.data import PathLike
    from loudpy.results.quantities import Quantity

_SUB_TRI = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])                    # gmsh TRI6 → 4 triangles


def _rows(mesh, cells):
    return mesh.rows_of(cells) if not np.array_equal(mesh.node_tags, np.arange(mesh.n_nodes)) else np.asarray(cells)


_GRIDS: dict = {}                     # (id(mesh), group) → linear grid (several frequencies share a mesh)


def tet_grid(mesh, values=None, name: str = "values", group: str | None = None):
    """pyvista UnstructuredGrid of the TET10 groups (or one group) of a 3D Mesh, values as point data."""
    import pyvista as pv
    key = (id(mesh), group)
    if key not in _GRIDS:
        names = [group] if group else [n for n, g in mesh.groups.items() if g.cell_type == "tet10"]
        tets = np.vstack([_rows(mesh, mesh.groups[n].cells) for n in names])
        if len(_GRIDS) > 8:
            _GRIDS.clear()
        _GRIDS[key] = (mesh, pv.UnstructuredGrid({pv.CellType.TETRA: tets[:, _SUB_TET].reshape(-1, 4)},
                                                 np.asarray(mesh.coords, float)))
    grid = _GRIDS[key][1].copy(deep=False)
    if values is not None:
        grid.point_data[name] = np.asarray(values)
    return grid


def tri_surface(mesh_or_nodes, group_or_tris, values=None, name: str = "values"):
    """pyvista PolyData of a TRI6 surface: (Mesh, group name) or (nodes (n, 3), tri6 rows (m, 6))."""
    import pyvista as pv
    if hasattr(mesh_or_nodes, "groups"):
        mesh = mesh_or_nodes
        nodes, tris = np.asarray(mesh.coords, float), _rows(mesh, mesh.groups[group_or_tris].cells)
    else:
        nodes, tris = np.asarray(mesh_or_nodes, float), np.asarray(group_or_tris)
    t3 = tris[:, _SUB_TRI].reshape(-1, 3) if tris.shape[1] == 6 else tris
    surf = pv.PolyData(nodes, np.hstack([np.full((len(t3), 1), 3), t3]).ravel())
    if values is not None:
        surf.point_data[name] = np.asarray(values)
    return surf


def clip(grid, normal, origin, invert: bool = True):
    """A cut-away: the part of a grid behind the plane (normal, origin), the side the normal points
    away from (the side toward the normal is removed: put the camera there)."""
    return grid.clip(normal=normal, origin=origin, invert=invert)


IN3D = ("auto", "cut", "slices", "surfaces", "whole")


def inner_surface(grid):
    """The faces of a 3D air mesh other than its outer bound (a sphere, a room's walls): its surface without the
    connected piece of the largest extent — the cabinet's and the drivers' faces (the whole surface when it is one
    piece)."""
    surf = grid.extract_surface(algorithm="dataset_surface")
    parts = surf.connectivity(extraction_mode="all")
    ids = np.asarray(parts.cell_data["RegionId"])
    if len(np.unique(ids)) < 2:
        return surf
    extent = {}
    for k in np.unique(ids):
        b = np.asarray(parts.extract_cells(np.flatnonzero(ids == k)).bounds).reshape(3, 2)
        extent[int(k)] = float(np.linalg.norm(b[:, 1] - b[:, 0]))
    outer = max(extent, key=extent.get)
    return parts.extract_cells(np.flatnonzero(ids != outer)).extract_surface(algorithm="dataset_surface")


def slice_planes(grid, x=None, y=None, z=None) -> list:
    """The slices [(normal, origin)] at x / y / z = the values given; none given: one plane x = const through the
    mean of the nodes (where the mesh is finest: by the drivers)."""
    o = np.asarray(grid.points, float).mean(axis=0)
    out = [(tuple(np.eye(3)[k]), tuple(np.where(np.arange(3) == k, float(v), o)))
           for k, v in enumerate((x, y, z)) if v is not None]
    return out or [((1.0, 0.0, 0.0), tuple(o))]


def shown_3d(grid, in3d: str = "auto", cut=None, slices=None):
    """A 3D field as shown: (the dataset coloured, the model's edges as lines). in3d: "cut" (the part behind the plane
    cut=(normal, origin)), "slices" (the planes slices=[(normal, origin)], default slice_planes), "surfaces" (the faces
    of the cabinet and drivers: inner_surface), "whole" (the air's outer skin); "auto": cut with a plane, else
    slices."""
    import pyvista as pv

    from loudpy.errors import ResultsError
    if in3d not in IN3D:
        raise ResultsError(f"in3d: one of {IN3D}, got {in3d!r}")
    mode = ("cut" if cut is not None else "slices") if in3d == "auto" else in3d
    inner = inner_surface(grid)
    if mode == "cut":
        if cut is None:
            raise ResultsError("in3d 'cut': the field takes a plane (where: {'kind': 'plane', …})")
        shown = clip(grid, *cut)
    elif mode == "slices":
        shown = pv.merge([grid.slice(normal=n, origin=o) for n, o in (slices or slice_planes(grid))])
    elif mode == "surfaces":
        shown = inner
    else:
        shown = grid.extract_surface(algorithm="dataset_surface")
    lines = inner.extract_feature_edges(feature_angle=30.0, boundary_edges=True, manifold_edges=False,
                                        non_manifold_edges=False)
    return shown, lines


def isolines(meshes, levels, scalars: str = "values"):
    """Iso-value lines of point data `scalars` at `levels` on one or several surfaces (None if none)."""
    import pyvista as pv
    meshes = meshes if isinstance(meshes, (list, tuple)) else [meshes]
    lines = [ln for ln in (m.contour(isosurfaces=list(levels), scalars=scalars) for m in meshes) if ln.n_points]
    return pv.merge(lines) if lines else None


def edges(meshes, angle: float = 35.0):
    """Feature edges (folds sharper than `angle` degrees: wall corners) of one or several surfaces."""
    import pyvista as pv
    meshes = meshes if isinstance(meshes, (list, tuple)) else [meshes]
    return pv.merge([m.extract_feature_edges(feature_angle=angle, boundary_edges=False, manifold_edges=False,
                                             non_manifold_edges=False) for m in meshes])


def dashed(a, b, dash: float = 0.008):
    """Dashed segment a → b (pieces of length `dash`)."""
    import pyvista as pv
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.linalg.norm(b - a) / dash))
    pts = np.linspace(a, b, n + 1)
    return pv.merge([pv.Line(pts[i], pts[i + 1]) for i in range(0, n, 2)])


class View3D:
    """An off-screen 3D scene drawn into matplotlib axes (see the module docstring)."""

    def __init__(self, size: Sequence[int] = (900, 700), background: str = "white", smooth: bool = True) -> None:
        self.size, self.background, self.smooth = tuple(size), background, smooth
        self.items: list = []
        self.bars: list = []
        self.cam: tuple | None = None
        self.labels: list = []                                       # [(points (n, 3), texts)]: names drawn

    def add(self, dataset: pv.DataSet, scalars: str | None = None, quantity: str | Quantity | None = None,
            cmap: str | Colormap | None = None, clim: Sequence[float] | None = None, colorbar: bool | str = True,
            label: str | None = None, **kwargs: Any) -> View3D:
        """
        Add a pyvista dataset. scalars: point-data name (default: its active scalars); quantity: the
        quantity of the values (name or Quantity) for the colormap and the colour-bar label; clim:
        colour range; colorbar: False, True or "shared" (one bar for the datasets with the same
        colormap, range and label); other keywords go to pyvista add_mesh (color, opacity, line_width, show_edges …).
        """
        if not dataset.n_points:                                      # nothing left (a part cut away)
            return self
        q = as_quantity(quantity) if quantity is not None else None
        if scalars is None and dataset.point_data.keys() and "color" not in kwargs:
            scalars = dataset.point_data.active_scalars_name or list(dataset.point_data.keys())[0]
        if scalars is not None:
            cmap = cmap or style.CMAPS.get(q.kind if q else "plain", "viridis")
            vals = np.asarray(dataset.point_data[scalars])
            clim = tuple(clim) if clim is not None else (float(np.nanmin(vals)), float(np.nanmax(vals)))
            bar = (cmap, clim, label or (q.axis_label() if q else scalars), colorbar)
            if colorbar and not (colorbar == "shared" and any(b[:3] == bar[:3] for b in self.bars)):
                self.bars.append(bar)
        else:
            bar = None
        self.items.append((dataset, dict(scalars=scalars, cmap=cmap, clim=clim, **kwargs), bar))
        return self

    def label(self, points: ArrayLike, texts: Iterable[object]) -> View3D:
        """Names drawn at points (n, 3) (always visible, on a light box): the panels of walls, parts …"""
        pts = np.atleast_2d(np.asarray(points, float))
        texts = [str(x) for x in texts]
        if len(pts) != len(texts):
            raise ValueError(f"label: {len(pts)} points for {len(texts)} texts")
        if texts:
            self.labels.append((pts, texts))
        return self

    def camera(self, position: Sequence[float], focus: Sequence[float] = (0.0, 0.0, 0.0),
               up: Sequence[float] = (0.0, 0.0, 1.0), view_angle: float | None = None,
               parallel: float | None = None, zoom: float | None = None) -> View3D:
        """Camera position, focal point, view-up vector, view angle [°] (perspective) or parallel
        projection with `parallel` = half the visible height [m]; zoom: keep the direction but fit the
        scene to the view, then zoom by this factor."""
        self.cam = (tuple(position), tuple(focus), tuple(up), view_angle, parallel, zoom)
        return self

    def view(self, plane: str = "iso", azimuth: float = 0.0, elevation: float = 0.0, zoom: float = 1.0) -> View3D:
        """A standard view ("iso", "xy", "xz", "yz", …), then turned by azimuth / elevation [°] and zoomed."""
        self.cam = ("preset", plane, azimuth, elevation, zoom)
        return self

    def plotter(self, off_screen: bool = True, scalar_bars: bool = False) -> pv.Plotter:
        """The pyvista Plotter of this scene (datasets, camera); scalar_bars: pyvista's own bars (labelled as the
        colour bars of the figure) for interactive windows."""
        import pyvista as pv
        pl = pv.Plotter(off_screen=off_screen, window_size=list(self.size))
        pl.set_background(self.background)
        if self.smooth and off_screen:
            pl.enable_anti_aliasing("ssaa")
        shown: set = set()
        for ds, kw, bar in self.items:
            kw = {k: v for k, v in kw.items() if v is not None}
            if kw.get("scalars") is not None:
                kw.setdefault("interpolate_before_map", True)
            sb = bool(scalar_bars and bar is not None and bar[2] not in shown)
            if sb:
                assert bar is not None
                shown.add(bar[2])
                kw["scalar_bar_args"] = dict(title=_short(bar[2]), color="black", fmt="%.3g", title_font_size=13,
                                             label_font_size=11, vertical=True, position_x=0.84,
                                             position_y=0.08 + 0.46 * (len(shown) - 1), height=0.36, width=0.05)
            pl.add_mesh(ds, show_scalar_bar=sb, smooth_shading=kw.pop("smooth_shading", False), **kw)
        for pts, texts in self.labels:
            pl.add_point_labels(pts, texts, font_size=12, point_size=1, shape_opacity=0.65, always_visible=True,
                                show_points=False, text_color="#16202a", shape_color="white")
        if self.cam is not None and self.cam[0] == "preset":
            _, plane, az, el, zoom = self.cam
            if plane == "iso":
                pl.view_isometric()
            else:
                pl.camera_position = plane
            pl.camera.azimuth, pl.camera.elevation = az, el
            pl.reset_camera()
            pl.camera.zoom(zoom)
        elif self.cam is not None:
            pos, foc, up, ang, par, zoom = self.cam
            pl.camera_position = [pos, foc, up]
            if par is not None:
                pl.enable_parallel_projection()
                pl.camera.parallel_scale = par
            elif ang is not None:
                pl.camera.view_angle = ang
            if zoom is not None:
                pl.reset_camera()
                pl.camera.zoom(zoom)
        else:
            pl.view_isometric()
        return pl

    def image(self, scale: int = 1) -> np.ndarray:
        """The rendered RGB image (scale: × the size, for high-resolution images)."""
        pl = self.plotter()
        img = pl.screenshot(return_img=True, scale=scale)
        pl.close()
        return np.asarray(img)

    def interactive(self, title: str | None = None) -> None:
        """Open the scene in a window to turn, zoom and pan (in Jupyter: inline, with pyvista's notebook backend);
        returns when the window is closed."""
        pl = self.plotter(off_screen=False, scalar_bars=True)
        if title:
            pl.add_text(title, font_size=10, color="black")
        pl.show(title=title or "loudpy")

    def to_pyvista(self) -> pv.MultiBlock:
        """The datasets of the scene as one pyvista MultiBlock (with their point data)."""
        import pyvista as pv
        return pv.MultiBlock([ds for ds, *_ in self.items])

    def save(self, path: PathLike, title: str | None = None, scale: int = 2, dpi: int = 300) -> Path:
        """
        Save the scene by extension:
            .png .jpg .tif .pdf .svg   the figure: image (rendered at `scale` × size) + colour bars + title
            .html                      interactive viewer in one self-contained file (lp.plot.html's viewer)
            .gltf .glb                 3D model with the colours (Blender, PowerPoint, Windows 3D viewer, the web)
            .vtm                       the datasets and their values (ParaView: File > Open)
        Folders are created; returns the path.
        """
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf", ".svg", ".eps"):
            ax = self.show(title=title, scale=scale)
            return style.save(ax.figure, path, dpi=dpi)
        if ext == ".html":
            from loudpy.plot.html import html_view
            return html_view(self, path, title=title)
        if ext in (".gltf", ".glb"):
            pl = self.plotter()
            tmp = path.with_name(path.stem + ".tmp.gltf")
            import warnings
            with warnings.catch_warnings():                      # volumes are exported as their surfaces
                warnings.simplefilter("ignore", UserWarning)
                pl.export_gltf(str(tmp))
            pl.close()
            if ext == ".glb":
                _gltf_to_glb(tmp, path)
                tmp.unlink()
            else:
                tmp.replace(path)
            return path
        if ext in (".vtm", ".vtmb"):
            self.to_pyvista().save(str(path))
            return path
        raise ValueError(f"View3D.save: unknown extension {ext!r} (.png .jpg .pdf .svg .html .gltf .glb .vtm)")

    @style.styled
    def show(self, ax: Axes | None = None, title: str | None = None, colorbars: bool = True, scale: int = 1) -> Axes:
        """Draw the image (and its colour bars) into `ax` (a new figure without it); returns the axes.
        colorbars=False: no bars here (draw them once for several panels with colorbars(fig, axes, view.bars))."""
        if ax is None:
            _, ax = style.figure((self.size[0] / 140, self.size[1] / 140))
        ax.imshow(self.image(scale), interpolation="lanczos")
        ax.set_axis_off()
        if colorbars:
            colorbars_for(ax.figure, ax, self.bars)
        if title:
            ax.set_title(title, fontsize=9)
        return ax


def _short(label: str) -> str:
    """A colour-bar title for VTK: the symbol and unit of a loudpy label ("Sound pressure level $L_p$ [dB…]" →
    "L_p [dB…]"), without TeX markup."""
    if "$" in label:
        head = label[:label.index("$")].strip()
        label = label[label.index("$"):]
        if head and len(head) <= 12:                      # keep a short qualifier ("Driver")
            label = head + " " + label
    return style.plain_label(label).strip()


def _gltf_to_glb(src, dst) -> None:
    """A .gltf with embedded (base64) buffers → one binary .glb."""
    import base64
    import json
    import struct
    from pathlib import Path
    doc = json.loads(Path(src).read_text())
    blob = b""
    for b in doc.get("buffers", []):
        uri = b.pop("uri", "")
        if uri.startswith("data:"):
            data = base64.b64decode(uri.split(",", 1)[1])
        else:
            data = (Path(src).parent / uri).read_bytes()
        b["byteOffset_glb"] = len(blob)
        blob += data + b"\0" * (-len(data) % 4)
    offsets = [b.pop("byteOffset_glb") for b in doc.get("buffers", [])]
    for v in doc.get("bufferViews", []):                       # one buffer in a .glb
        v["byteOffset"] = v.get("byteOffset", 0) + offsets[v.get("buffer", 0)]
        v["buffer"] = 0
    doc["buffers"] = [{"byteLength": len(blob)}] if blob else []
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + (8 + len(blob) if blob else 0))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    if blob:
        out += struct.pack("<II", len(blob), 0x004E4942) + blob
    Path(dst).write_bytes(out)


def colorbars_for(fig, axes, bars, **kwargs) -> None:
    """Matplotlib colour bars (cmap, clim, label, …) for one axes or several (shared)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    kwargs = {"shrink": 0.75, "pad": 0.01, **kwargs}
    for cmap, clim, label, *_ in bars:
        fig.colorbar(ScalarMappable(Normalize(*clim), cmap), ax=axes, label=label, **kwargs)


def field_view(f, show=None, cut=None, cmap=None, vmin=None, vmax=None, colorbar=True, camera=None, size=(900, 700),
         range_db: float | None = 50.0, sweep: float = 2 * np.pi, deformation: float = 0.10, in3d: str = "whole",
         slices=None, outline: bool = True, **kwargs) -> View3D:
    """
    A View3D of a Field, to show, save (.png .pdf .html .gltf .vtm) or turn (interactive()):
    a 3D field coloured (SPL for a pressure) as in3d says (shown_3d: "whole" its domain's surface, "cut" by the plane
    cut=(normal, origin), "slices", "surfaces" of the cabinet and drivers, "auto"), the model's edges on it (outline);
    a 2D axisymmetric displacement: the structure revolved over `sweep` [rad] and deformed (Field.revolve),
    coloured by |u|. camera: (position, focus, up[, view angle]).
    """
    from loudpy.errors import ResultsError
    from loudpy.plot.fields import scalar_values
    component, phase = kwargs.pop("component", None), kwargs.pop("phase", None)
    v = View3D(size)
    if f.mesh.dim == 2:
        if np.ndim(f.values) != 2:
            raise ResultsError("a 3D view of a 2D result revolves a displacement field (\"u\"); a pressure is "
                               "shown on its r–z section (Field.plot) or in lp.plot.html(field, mirror=True)")
        v.add(f.revolve(sweep=sweep, deformation=deformation), scalars="|u|", clim=(0, 1), colorbar=colorbar,
              label=r"$|u|/|u|_{max}$", cmap=cmap or style.CMAPS["displacement"], smooth_shading=True, **kwargs)
        if camera is None:
            v.view("xz", azimuth=35, elevation=25, zoom=1.2)
        else:
            v.camera(*camera)
        return v
    vals, q, cm, symmetric = scalar_values(f, show, component, phase)
    if symmetric and vmin is None and vmax is None:
        vmax = float(np.nanmax(np.abs(vals))) or 1.0
        vmin = -vmax
    if q.name == "spl" and vmin is None and range_db is not None:
        top = float(np.nanpercentile(vals, 99.5)) if vmax is None else vmax
        vmin, vmax = top - range_db, top
    grid = tet_grid(f.mesh, vals, "v")
    shown, lines = shown_3d(grid, "cut" if cut is not None and in3d == "whole" else in3d, cut, slices)
    lo = vmin if vmin is not None else float(np.nanmin(vals))
    hi = vmax if vmax is not None else float(np.nanmax(vals))
    v.add(shown, scalars="v", quantity=q, cmap=cmap or cm, colorbar=colorbar, clim=(lo, hi), **kwargs)
    if outline and lines.n_points:
        v.add(lines, color="#202020", line_width=1.2)
    if camera is not None:
        v.camera(*camera)
    else:                                                             # a scene's frame: y up, z toward the front
        v.view("xy", azimuth=35, elevation=20)
    return v


@dataclass
class RevolvedLayers:
    """
    A resolved 2D axisymmetric displacement revolved in 3D, drawn (revolved_layers): the surface at the phase shown
    (pv.PolyData, point data "shown"), its frames at any phase (loudpy.plot.frames: points and values; not drawn at
    an instant: the shape at phase 0 only, the values as drawn), the colour
    range kept over the period, colormap, colour-bar label, the outline (pv.PolyData of lines on the surface's points:
    they move with it) and the arrows of component "vector" (Frames of their feet and vectors; None).
    """
    surface: Any
    frames: Frames
    clim: tuple[float, float]
    cmap: str
    label: str
    outline: Any
    arrows: Frames | None = None

    def arrow_glyphs(self, phase: float = 0.0) -> pv.PolyData | None:
        """The arrows at a phase as a pv.PolyData (glyphs), None without arrows."""
        if self.arrows is None:
            return None
        import pyvista as pv
        feet, vectors = self.arrows.at(phase)
        cloud = pv.PolyData(np.asarray(feet, float))
        cloud["vectors"] = np.asarray(vectors, float)
        return cloud.glyph(orient="vectors", scale="vectors", factor=1.0)


def revolved_layers(resolved: Any, n_arrows: int = 400) -> RevolvedLayers:
    """
    A resolved 2D axisymmetric displacement (lp.plot.PlotSpec, style revolve [°]) revolved in 3D and deformed with
    the field's own azimuthal order m (results.surfaces.revolved), coloured as the spec says — its component (r, z,
    theta, the magnitude; "vector": the magnitude with arrows) and show (loudpy.plot.fields.scalar_values: modulus,
    real, imaginary, phase, dB, the instant at the phase shown) — in a colour range kept over the period (style
    vmin / vmax / symmetric override it); deformed at the instant (show "instant"), else at the phase of the peak;
    the largest displacement over the period is deform_scale (default 0.10) of the size.
    """
    from loudpy.plot.fields import scalar_values
    from loudpy.results.data import Data
    from loudpy.results.surfaces import revolved
    u, s = resolved.deform, resolved.style
    rev = revolved(u, int(u.meta.get("order", 0) or 0), sweep=float(np.deg2rad(float(s["revolve"]))))
    U = np.asarray(u.values)
    instant = s.get("show") == "instant" and np.iscomplexobj(U)
    turn = 1.0 if instant or not np.iscomplexobj(U) else np.exp(-1j * np.angle(U.ravel()[np.argmax(np.abs(U))]))
    peak = float(np.linalg.norm(np.abs(rev.cartesian), axis=1).max()) or 1e-300
    moves = (float(s.get("deform_scale") or 0.10) * rev.size / peak) * rev.cartesian * turn
    phase = float(resolved.phase) if instant else 0.0
    rest = np.asarray(rev.surface.points, float)
    names = display.component_names(u)[:rev.cylindrical.shape[1]]
    data = Data(rev.cylindrical, {"point": np.arange(len(rest)), "component": np.array(names)}, u.quantity)
    comp = "magnitude" if resolved.component in (None, "", "vector") else resolved.component
    vals, q, cmap, symmetric = scalar_values(data, s.get("show") or "auto", comp, phase if instant else None)
    amp, norm = instant_amplitudes(data, comp)
    clim = instant_range(amp, norm) if instant else _range(vals, symmetric or bool(s.get("symmetric")))
    if s.get("vmin") is not None or s.get("vmax") is not None:
        clim = (float(s["vmin"]) if s.get("vmin") is not None else clim[0],
                float(s["vmax"]) if s.get("vmax") is not None else clim[1])
    frames = Frames(rest, moves, amp if instant else None, norm, clim)   # (not at an instant: its phase 0 only)
    points = rest + np.real(moves * np.exp(1j * np.deg2rad(phase)))
    surface = pv_polydata(points, rev.surface.faces)
    surface["shown"] = np.asarray(vals, float)
    outline = pv_polydata(points, lines=np.column_stack([np.full(len(rev.outline), 2), rev.outline]).ravel())
    arrows = None
    if resolved.component == "vector":                                # arrows: the longest 6 % of the size
        k = np.arange(0, len(rest), max(1, len(rest) // n_arrows))
        arrows = Frames(rest[k], moves[k], (0.06 * rev.size / peak) * rev.cartesian[k] * turn)
    return RevolvedLayers(surface, frames, clim, cmap, q.axis_label(), outline, arrows)


def _range(values: np.ndarray, symmetric: bool) -> tuple[float, float]:
    v = np.asarray(values, float)
    if symmetric:
        top = float(np.nanmax(np.abs(v))) or 1.0
        return -top, top
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def pv_polydata(points: np.ndarray, faces: np.ndarray | None = None, lines: np.ndarray | None = None) -> pv.PolyData:
    """A pv.PolyData of points with faces or lines (VTK's padded cell arrays)."""
    import pyvista as pv
    return pv.PolyData(np.asarray(points, float), faces=faces, lines=lines)


@style.styled
def revolved_view(resolved: Any, size: tuple[int, int] = (900, 700), colorbar: bool = True, cmap: str | None = None,
                  outline: bool = True) -> View3D:
    """
    A resolved 2D axisymmetric displacement (lp.plot.PlotSpec, style revolve [°]) as a View3D (revolved_layers): the
    structure revolved over that angle and deformed with the field's own azimuthal order m (u_r, u_z ∝ cos mθ,
    u_θ ∝ sin mθ), coloured by its component and show, its outline (corners, parts' borders, cut faces) and the
    arrows of component "vector".
    """
    layers = revolved_layers(resolved)
    v = View3D(size)
    v.add(layers.surface, scalars="shown", clim=layers.clim, colorbar=colorbar, label=layers.label,
          cmap=cmap or layers.cmap, smooth_shading=True)
    if outline and layers.outline.n_cells:
        v.add(layers.outline, color="#202020", line_width=1.0)
    glyphs = layers.arrow_glyphs(float(resolved.phase))
    if glyphs is not None and glyphs.n_points:
        v.add(glyphs, color="#303030")
    v.view("xz", azimuth=35, elevation=25, zoom=1.2)
    return v


def field3d(f, show=None, ax=None, cmap=None, vmin=None, vmax=None, title=None, colorbar=True, camera=None,
            cut=None, size=(900, 700), range_db: float | None = 50.0, in3d: str = "whole", slices=None,
            outline: bool = True, **kwargs):
    """A 3D Field drawn into matplotlib axes (see view)."""
    from loudpy.plot.fields import field_title
    v = field_view(f, show, cut, cmap, vmin, vmax, colorbar, camera, size, range_db, in3d=in3d, slices=slices,
                   outline=outline, **kwargs)
    return v.show(ax, title=field_title(f) if title is None else title)
