"""
loudpy.plot — scientific figures of loudpy results, one style for all of them.

One way to plot: every result object has .plot() — a figure in the loudpy style (lp.Data: curves, maps, polar;
lp.Field: a map on the mesh; a 3D scene result: cut-away views) — and the 3D ones .view() — a View3D to save as
an image, an interactive HTML page or a 3D model, or to turn in a window. The functions here compose figures
(several curves on one axes, grids of modes) and draw the composite plots:

    res.spl(at=(0, 0.3)).plot()                          a curve (frequency on a log axis)
    res.spl(at=lp.Arc(0.3, range(0, 91, 2))).plot()      a frequency × angle map
    res.field("p", f=1000).plot()                        SPL on the r–z section
    res.field("u", f=1000).plot(deformed=True)           |u| on the deformed structure

    fig, axes = lp.plot.figure("wide", 1, 2)              standard sizes, constrained layout
    lp.plot.line([d1, d2], ax=axes[0])                   several Data on one axes
    lp.plot.map(d), lp.plot.polar(d), lp.plot.field(f)   explicit kinds
    lp.plot.directivity(res, f=[500, 2000], radius=0.3)  polar SPL (2D or 3D results)
    lp.plot.bode(z), lp.plot.nyquist(z)                  modulus + phase over f; Im against Re (an impedance)
    lp.plot.balloon(d.sel(f=1000))                       a directivity over the angle revolved around the axis (3D)
    lp.plot.table(d)                                     Data drawn as a table
    lp.plot.modes(modes.order(0))                        grid of mode shapes
    lp.plot.coupled_modes(modes.set("fsi"), [0, 3, 7])   coupled modes: air pressure + structure
    lp.plot.mode_chart(modes, y="zeta" | "order")        modes as points: f against ζ or the order m
    lp.plot.boundary(field, res.boundary(name))          deformed boundary profile
    lp.plot.selection(model, selector)                   what a selector selects (2D model, 3D scene surfaces)
    lp.plot.html(field, "x.html")                        interactive viewer (one self-contained HTML file)
    field.view(cut=…)                                    a 3D view (View3D) of a field (3D, or a 2D displacement revolved)
    scene_res.plot(f)                                    cut-away views of a 3D scene result (SPL + drivers), default
                                                         cameras, cut through the driver axis, dashed outline
    scene_res.view(f, camera)                            one of them as a View3D (cut=("y", 0.2), surfaces=, points=,
                                                         arcs=)
    scene_res.wall_view(f), scene_res.balloon_view(f)    the elastic walls deformed; the directivity balloon
    view.save("x.png" | ".pdf" | ".html" | ".glb" | ".vtm"), view.interactive()   save / turn a 3D view
    lp.plot.View3D(…)                                    your own 3D scene (pyvista) in matplotlib axes
    lp.plot.default_cameras(bounds, drivers)             the default cameras of a scene
    lp.plot.animate(trans, "u.mp4")                      animations
    lp.plot.PlotSpec(quantity=…, where=…, axes=…, at=…)  a plot as plain data: .resolve(res) → the data and a control
                                                         per dimension not plotted (slider / player), .to_dict();
                                                         style={…}: how it is shown (lp.plot.options: log / linear
                                                         axes, line style, colours, colormap, range, contours …)
    lp.plot.save(fig, "plots/x.pdf")           folders created, safe on synced folders

Every lp.plot function draws in the loudpy style (loudpy.plot.style: serif fonts, Okabe–Ito colours,
one colormap per quantity, labels "Name $symbol$ [unit]") without changing your global matplotlib
settings; lp.plot.style.use() makes it the global style (for figures you draw yourself too), and
lp.plot.style.reset() restores matplotlib's defaults.
"""
from __future__ import annotations

import importlib
import sys
import types

from loudpy import hooks

# the data layer — PlotSpec, its catalog of quantities and places, presets, style options: no matplotlib (a
# document's plots are checked, exports written, the interface's forms filled without it)
from loudpy.plot.spec import PlotSpec, export_figure, export_spec, save_plots
from loudpy.plot.presets import presets
from loudpy.plot import options
from loudpy.plot import catalog, display, where

# the drawing — matplotlib, pyvista: imported on first use (lp.plot.field, lp.plot.style …)
_DRAWING = {"style": ("loudpy.plot.style", None), "animate": ("loudpy.plot.animate", "animate"),
            "data": ("loudpy.plot.curves", "data"), "line": ("loudpy.plot.curves", "line"),
            "map": ("loudpy.plot.curves", "map"), "polar": ("loudpy.plot.curves", "polar"),
            "directivity": ("loudpy.plot.curves", "directivity"),
            "boundary": ("loudpy.plot.fields", "boundary"), "coupled_modes": ("loudpy.plot.fields", "coupled_modes"),
            "field": ("loudpy.plot.fields", "field"), "mode_chart": ("loudpy.plot.fields", "mode_chart"),
            "modes": ("loudpy.plot.fields", "modes"), "Camera": ("loudpy.plot.scene3d", "Camera"),
            "default_cameras": ("loudpy.plot.scene3d", "default_cameras"),
            "selection": ("loudpy.plot.selection", "selection"), "html": ("loudpy.plot.html", "html"),
            "View3D": ("loudpy.plot.view3d", "View3D"), "balloon": ("loudpy.plot.draw", "balloon"),
            "bode": ("loudpy.plot.draw", "bode"), "nyquist": ("loudpy.plot.draw", "nyquist"),
            "table": ("loudpy.plot.draw", "table"), "figure": ("loudpy.plot.style", "figure"),
            "save": ("loudpy.plot.style", "save"), "pdf_pages": ("loudpy.plot.style", "pdf_pages"),
            "label_panels": ("loudpy.plot.style", "label_panels")}


# what lower layers draw (res.plot(), field.view(), a scene's views and cameras, figure and animation files): called
# by name through loudpy.hooks — they never import loudpy.plot (tests/test_layers) — the drawing imported on first use
FOR_RESULTS = {"plot.data": ("loudpy.plot.curves", "data"), "plot.field": ("loudpy.plot.fields", "field"),
               "plot.field_view": ("loudpy.plot.view3d", "field_view"),
               "plot.scene_figure": ("loudpy.plot.scene3d", "scene_figure"),
               "plot.scene_view": ("loudpy.plot.scene3d", "scene_view_one"),
               "plot.wall_view": ("loudpy.plot.scene3d", "wall_view"),
               "plot.balloon_view": ("loudpy.plot.scene3d", "balloon_view"), "plot.html": ("loudpy.plot.html", "html"),
               "plot.animate": ("loudpy.plot.animate", "animate"), "plot.save": ("loudpy.plot.style", "save"),
               "plot.default_cameras": ("loudpy.plot.scene3d", "default_cameras")}


def _drawing(module: str, attr: str):
    def draw(*args, **kwargs):
        try:
            import matplotlib  # noqa: F401
        except ImportError as e:                              # an optional dependency
            raise ImportError("lp.plot's drawing needs matplotlib: pip install 'loudpy[plot]'") from e
        return getattr(importlib.import_module(module), attr)(*args, **kwargs)
    draw.__name__ = attr
    return draw


for _name, (_module, _attr) in FOR_RESULTS.items():
    hooks.register(_name, _drawing(_module, _attr))


def __getattr__(name: str):
    """lp.plot's drawing functions, imported on first use (module docstring)."""
    if name not in _DRAWING:
        raise AttributeError(f"module 'loudpy.plot' has no attribute {name!r}")
    try:
        import matplotlib  # noqa: F401
    except ImportError as e:                              # an optional dependency
        raise ImportError("lp.plot's drawing needs matplotlib: pip install 'loudpy[plot]'") from e
    module, attr = _DRAWING[name]
    m = importlib.import_module(module)
    value = m if attr is None else getattr(m, attr)
    globals()[name] = value
    return value


class _Package(types.ModuleType):
    """loudpy.plot itself: lp.plot.selection, .html, .animate are functions, though modules of the same names exist
    (loudpy.plot.selection …) — the import system sets a submodule on its package when it is first imported, which
    would hide the function: the function is kept."""

    def __setattr__(self, name, value):
        attr = _DRAWING.get(name, (None, None))[1]
        if attr is not None and isinstance(value, types.ModuleType) and value.__name__ == f"{__name__}.{name}":
            value = getattr(value, attr)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package


def __dir__():
    return sorted(list(globals()) + list(_DRAWING))


__all__ = ["selection", "html", "style", "figure", "save", "pdf_pages", "label_panels", "data", "line", "map",
           "polar", "field", "boundary", "modes", "coupled_modes", "mode_chart", "directivity", "View3D",
           "Camera", "default_cameras", "animate", "PlotSpec", "save_plots", "export_spec", "export_figure", "presets", "options", "bode", "nyquist", "balloon", "table", "catalog", "display",
           "where"]
