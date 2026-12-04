"""
Plots of Data (loudpy.results.Data): curves, colour maps and polar diagrams.

    line(d)       y over the first coordinate; 2D data: one curve per value of the second
    map(d)        2D data as a colour map over both coordinates (e.g. frequency × angle)
    polar(d)      data over "angle" on a polar diagram (2D: one curve per value of the other coordinate)
    data(d)       picks one of them (Data.plot)

Conventions: frequency on a log axis (20, 50, 100 … 1k ticks); complex amplitudes shown as their
modulus; moduli of physical amplitudes (displacement, pressure, impedance …) on a log axis, levels
(dB), phases and ratios on a linear one; labels "Name $symbol$ [unit]" from the quantity.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from loudpy.plot import style
from loudpy.results.quantities import quantity

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Colormap
    from matplotlib.projections.polar import PolarAxes
    from numpy.typing import ArrayLike

    from loudpy.results.data import Data
    from loudpy.results.results import FrequencyResults
    from loudpy.results.selection import Vector

type Zero = Literal["N", "NW", "W", "SW", "S", "SE", "E", "NE"]     # where 0° is on a polar diagram

MAX_LINES = 12
REL_RANGE = (-40.0, 6.0)                  # default colour / radial range of relative levels [dB]


def _new_axes(ax: Axes | None, size: str = "wide", **kw: Any) -> Axes:
    if ax is None:
        _, ax = style.figure(size, **kw)
    return ax


def _shown(d):
    """The real data drawn for d (modulus of complex amplitudes)."""
    return d.abs() if np.iscomplexobj(d.values) else d


def auto_logx(dim: str, x) -> bool:
    """Log axis for a frequency axis spanning more than a factor 8 (the curves of loudpy and of the interface)."""
    x = np.asarray(x, float)
    return bool(dim == "f" and len(x) > 1 and np.all(x > 0) and x.max() / max(x.min(), 1e-30) > 8)


def auto_logy(d) -> bool:
    """Log axis for frequency-domain moduli spanning > 1.5 decades; linear for signals, levels, phases."""
    q = d.quantity
    if d.dims[0] != "f" or q.unit.startswith("dB") or q.kind in ("phase", "level") or q.unit in ("", "%", "°", "rad"):
        return False
    v = np.asarray(d.values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2 or np.any(v < 0):                     # signed signals stay linear
        return False
    v = v[v > 0]
    return len(v) > 1 and np.log10(v.max()) - np.log10(v.min()) > 1.5


def _coord_label(dim, value) -> str:
    """Legend text of one value of a coordinate: "θ = 30°", "m = 2", the point label …"""
    q = quantity(dim)
    if dim in ("point", "component"):
        return {"r": "$r$", "z": "$z$", "theta": r"$\theta$"}.get(str(value), str(value))
    if np.isscalar(value) and np.asarray(value).dtype.kind in "fiu":
        x = float(np.asarray(value))
        v = f"{x:.0f}" if abs(x) >= 1e4 else f"{x:.4g}"
    else:
        v = str(value)
    unit = "" if not q.unit else (q.unit if q.unit == "°" else f" {q.unit}")
    return f"${q.symbol}$ = {v}{unit}" if q.symbol else f"{v}{unit}"


def x_axis(ax, dim, x, logx) -> None:
    """Set the x axis of a curve plot over coordinate `dim` (log frequency axis when it spans more than a
    factor 8, unless logx says otherwise)."""
    if logx is None:
        logx = auto_logx(dim, x)
    if logx and dim == "f":
        style.frequency_axis(ax, label=False)
    elif logx:
        ax.set_xscale("log")
    ax.set_xlabel(quantity(dim).axis_label() if dim not in ("r", "z") else style.LABELS[dim])


@style.styled
def line(d: Data | list[Data] | tuple[Data, ...], ax: Axes | None = None, label: str | None = None,
         logx: bool | None = None, logy: bool | None = None, title: str | None = None, legend: bool | None = None,
         **kwargs: Any) -> Axes:
    """
    Curves of Data (or a list of Data on the same axes); returns the axes. 2D data draw one
    curve per value of their second coordinate (at most MAX_LINES; use .sel() first otherwise).
    label: legend of a 1D curve (default: the data label); kwargs go to matplotlib's plot.
    """
    if isinstance(d, (list, tuple)):
        ax = _new_axes(ax)
        for k in d:
            ax = line(k, ax=ax, logx=logx, logy=logy, legend=False, **kwargs)
        if any(k.label for k in d):
            ax.legend()
        if title:
            ax.set_title(title)
        return ax
    ax = _new_axes(ax)
    s = _shown(d)
    dims = list(s.coords)
    x = s.coords[dims[0]]
    if s.ndim == 1:
        ax.plot(x, s.values, label=label if label is not None else (d.label or None), **kwargs)
    elif s.ndim == 2:
        other = s.coords[dims[1]]
        if len(other) > MAX_LINES:
            raise ValueError(f"{len(other)} curves: select some first (.sel({dims[1]}=[…])) or plot a map")
        for j, v in enumerate(other):
            lab = _coord_label(dims[1], v)
            if d.label:
                lab = f"{d.label}, {lab}"
            ax.plot(x, s.values[:, j], label=lab, **kwargs)
    else:
        raise ValueError("line() takes 1D or 2D data")
    x_axis(ax, dims[0], x, logx)
    if logy if logy is not None else auto_logy(s):
        ax.set_yscale("log")
    ax.set_ylabel(s.quantity.axis_label())
    if legend if legend is not None else (s.ndim == 2 or bool(d.label or label)):
        ax.legend()
    if title:
        ax.set_title(title)
    return ax


@style.styled
def map(d: Data, ax: Axes | None = None, levels: int | ArrayLike | None = None, vmin: float | None = None,
        vmax: float | None = None, cmap: str | Colormap | None = None, logx: bool | None = None,
        colorbar: bool = True, title: str | None = None, contours: ArrayLike | None = None, **kwargs: Any) -> Axes:
    """
    2D data as a colour map (first coordinate on x, second on y); returns the axes.
    levels: filled contour levels (contourf) instead of a smooth map; contours: line levels drawn
    on top (e.g. [-6, -3] for a normalised directivity); vmin / vmax / cmap: colour scale.
    """
    ax = _new_axes(ax)
    s = _shown(d)
    if s.ndim != 2:
        raise ValueError("map() takes 2D data")
    dims = list(s.coords)
    x, y = s.coords[dims[0]].astype(float), s.coords[dims[1]].astype(float)
    cmap = cmap or style.CMAPS.get(s.quantity.kind, "viridis")
    if s.quantity.unit == "dB" and vmin is None and vmax is None:          # relative levels: −40 … +6 dB
        vmin, vmax = REL_RANGE
    Z = s.values.T
    cs: ScalarMappable                                                       # (filled contours, or a smooth map)
    if levels is not None:
        cs = ax.contourf(x, y, Z, levels=levels, cmap=cmap, vmin=vmin, vmax=vmax, extend="both", **kwargs)
        extend = None
    else:
        cs = ax.pcolormesh(x, y, Z, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud", rasterized=True, **kwargs)
        lo, hi = np.nanmin(Z), np.nanmax(Z)
        extend = {(True, True): "both", (True, False): "min", (False, True): "max"}.get(
            (vmin is not None and lo < vmin, vmax is not None and hi > vmax), "neither")
    if contours is not None:
        cl = ax.contour(x, y, Z, levels=contours, colors="k", linewidths=0.6, linestyles="solid")
        ax.clabel(cl, fmt="%g dB" if s.quantity.unit.startswith("dB") else "%g", fontsize=6.5)
    x_axis(ax, dims[0], x, logx)
    ax.set_ylabel(quantity(dims[1]).axis_label())
    if dims[1] == "angle" and y.min() < 0:                                  # both sides of the axis
        ticks = _angle_ticks(y)
        ax.set_yticks(ticks, [signed_angle(t) for t in ticks])
    ax.grid(False, which="both")
    if colorbar:
        bar: dict[str, Any] = {"extend": extend} if extend else {}
        ax.figure.colorbar(cs, ax=ax, label=s.quantity.axis_label(), pad=0.015, **bar)
    if title:
        ax.set_title(title)
    return ax


def signed_angle(t: float) -> str:
    """An angle tick on both sides of the axis: "0°", "+30°", "−30°", "±180°"."""
    return "±180°" if abs(t) == 180 else (f"{t:+g}°" if t else "0°").replace("-", "\u2212")


def _angle_ticks(a) -> np.ndarray:
    """Ticks every 30° (every 15° up to ±90°) within the range of the angles a."""
    a = np.asarray(a, float)
    step = 15.0 if a.max() - a.min() <= 180 else 30.0
    return np.arange(np.ceil(a.min() / step) * step, a.max() + 1e-9, step)


@style.styled
def polar(d: Data, ax: PolarAxes | None = None, rlim: tuple[float, float] | None = None, title: str | None = None,
          zero: Zero = "N", clockwise: bool = True, legend: bool = True, **kwargs: Any) -> PolarAxes:
    """
    Data over "angle" [°] on a polar diagram (2D: one curve per value of the other coordinate, e.g.
    d.sel(f=[100, 1000, 5000])); legend=False for an overlay. Angles on both sides of the axis (−θ … θ, e.g.
    res.directivity()): signed ticks, the front half circle only within ±90°. rlim: radial limits (default: −40 … +6 dB for relative levels, 40 dB
    below the maximum for absolute levels); values below the inner limit are not drawn.
    """
    if ax is None:
        _, ax = style.figure("square", subplot_kw=dict(projection="polar"))
    s = _shown(d)
    dims = list(s.coords)
    if "angle" not in dims:
        raise ValueError("polar() needs an 'angle' dimension")
    ia = dims.index("angle")
    ang = np.deg2rad(s.coords["angle"].astype(float))
    V = np.moveaxis(s.values, ia, 0)
    if rlim is None and s.quantity.unit.startswith("dB"):
        rlim = REL_RANGE if s.quantity.unit == "dB" else (np.nanmax(V) - 40, np.nanmax(V) + 3)
    if rlim is not None:
        V = np.where(rlim[0] > V, np.nan, V)             # below the inner limit: not drawn
    if V.ndim == 1:
        ax.plot(ang, V, label=d.label or None, **kwargs)
    else:
        other = [k for k in dims if k != "angle"][0]
        for j, v in enumerate(s.coords[other]):
            ax.plot(ang, V[:, j], label=_coord_label(other, v), **kwargs)
        if legend:
            ax.legend(loc="center left", bbox_to_anchor=(1.08, 0.5), fontsize=7)
    ax.set_theta_zero_location(zero)
    ax.set_theta_direction(-1 if clockwise else 1)
    a = s.coords["angle"].astype(float)
    if a.min() < 0:                         # both sides of the axis: signed ticks; within ±90°, the front half only
        half = a.min() >= -90 and a.max() <= 90
        ticks = np.arange(-90.0, 91.0, 30.0) if half else np.arange(-150.0, 181.0, 30.0)
        ax.set_thetagrids(ticks if half else ticks % 360, [signed_angle(t) for t in ticks])  # (the grid first: the
        if half:                                                                             # limits follow it)
            ax.set_thetamin(-90)
            ax.set_thetamax(90)
    if rlim is not None:
        ax.set_rlim(*rlim)
    place = _title_place(ax)
    if place is None:
        ax.set_title(title or s.quantity.axis_label(), fontsize=9)
    else:
        ax.set_title(title or s.quantity.axis_label(), fontsize=9, y=place[0], pad=place[1])
    return ax


def _title_place(ax: PolarAxes) -> tuple[float, float] | None:
    """Where a polar's title goes (set_title's y, pad): just above the wedge it draws and its angle labels —
    matplotlib centres a wedge in the square of its axes (half a circle above its centre: the square's middle half,
    its top at 0.75); None for a full circle (matplotlib's own place, above it)."""
    import matplotlib as mpl
    if ax.get_thetamax() - ax.get_thetamin() >= 360:
        return None
    theta = np.deg2rad(np.linspace(ax.get_thetamin(), ax.get_thetamax(), 181))
    phi = ax.get_theta_offset() + ax.get_theta_direction() * theta          # (the angle as drawn: counter-clockwise
    x, y = np.append(np.cos(phi), 0.0), np.append(np.sin(phi), 0.0)        # from the right, the centre included)
    size = float(ax.xaxis.get_major_ticks()[0].label1.get_fontsize())
    pad = float(mpl.rcParams["axes.titlepad"]) + 2 * float(mpl.rcParams["xtick.major.pad"]) + 1.5 * size
    return 0.5 + float(np.ptp(y)) / (2 * max(float(np.ptp(x)), float(np.ptp(y)))), pad


@style.styled
def data(d: Data, ax: Axes | None = None, kind: str | None = None, **kwargs: Any) -> Axes:
    """Plot Data with the natural kind: polar / map / line (see Data.plot)."""
    if kind is None:
        if d.ndim == 2:
            n_other = d.shape[1]
            kind = "line" if (n_other <= MAX_LINES and list(d.coords)[1] in ("point", "component", "order", "angle")) \
                or n_other <= 6 else "map"
        else:
            kind = "line"
    if kind == "line":
        return line(d, ax=ax, **kwargs)
    if kind == "map":
        return map(d, ax=ax, **kwargs)
    if kind == "polar":
        return polar(d, ax=cast("PolarAxes | None", ax), **kwargs)      # (kind "polar": the caller's polar axes)
    raise ValueError(f"unknown kind {kind!r}: 'line', 'map' or 'polar'")


@style.styled
def directivity(res: FrequencyResults, f: float | Sequence[float], radius: float | None = None,
                angles: ArrayLike | None = None, center: Vector | None = None, axis: str = "z", toward: str = "x",
                normalize: bool = True, mirror: bool | None = None, ax: PolarAxes | None = None,
                **kwargs: Any) -> PolarAxes:
    """
    Polar SPL at the frequencies f on an arc of `radius` around `center`, angles [°] from `axis`. 2D results
    (res.directivity): centre on the baffle and radius read from the mesh by default, mirrored to −θ … θ (both sides
    of the axis; mirror=False: 0 … θ only); 3D scenes: radius and centre needed, in the plane of `axis` and `toward`,
    default −180 … 180°. normalize: dB re the 0° direction. Returns the polar axes.
    """
    from loudpy.plot.where import is_scene
    if is_scene(res):
        d = res.directivity(radius, angles, center, mirror=bool(mirror), axis=axis, toward=toward)
    else:
        d = res.directivity(radius, angles, center, mirror=True if mirror is None else mirror)
    d = d.sel(f=list(np.atleast_1d(f)))
    if normalize:
        d = d.normalize(angle=0)
    return polar(d, ax=ax, **kwargs)
