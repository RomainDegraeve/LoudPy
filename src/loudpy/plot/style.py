"""
loudpy.plot.style — one figure style for the whole library (lp.plot and the examples).

    import loudpy as lp
    lp.plot.style.use()                         # the loudpy style for every figure that follows
    fig, ax = lp.plot.figure("wide")            # standard sizes: "single", "wide", "square", "tall", "field"
    lp.plot.style.frequency_axis(ax)            # log axis 20 Hz … with 20, 50, 100, 200, 500, 1k … ticks
    ax.set_ylabel(lp.plot.style.LABELS["spl"])  # labels of every quantity (loudpy.results.quantities)
    lp.plot.save(fig, "plots/spl.pdf")

Choices (journal-like, colour-blind safe):
  - serif text and maths (STIX), 9–10 pt, thin axes, ticks inside on all four sides, minor ticks
  - Okabe–Ito colour cycle
  - colormaps by quantity: CMAPS["spl"] (magma), ["pressure"] (signed, RdBu_r), ["displacement"]
    (viridis), ["phase"] (twilight, cyclic), ["level"] (directivity maps, viridis)
  - SPL is RMS, in dB re 20 µPa (lp.spl), everywhere; labels "Name $symbol$ [unit]" from the
    quantity registry (loudpy.results.quantities)
  - PDF with embedded TrueType fonts (editable text), 300 dpi rasters
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    from loudpy.results.data import PathLike

# Okabe & Ito (2008), colour-blind safe; yellow last (weak on white)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]

CMAPS = {
    "spl": "magma",
    "pressure": "RdBu_r",
    "displacement": "viridis",
    "phase": "twilight",
    "level": "viridis",
    "plain": "viridis",
}
DIVERGING = "RdBu_r"                   # signed fields (real / imaginary parts, mode shapes)

def _labels():
    from loudpy.results.quantities import QUANTITIES
    out = {k: q.axis_label() for k, q in QUANTITIES.items()}
    out.update({k: f"${k}$ [m]" for k in ("r", "z", "x", "y")})
    return out


LABELS = _labels()                     # axis label of every quantity: LABELS["spl"], LABELS["u_z"], LABELS["f"] …

SIZES = {                                     # inches (width, height)
    "single": (3.5, 2.6),                     # one journal column
    "wide": (7.2, 3.2),                       # full page width
    "square": (4.2, 4.0),
    "tall": (7.2, 6.0),
    "field": (4.5, 4.0),                      # 2D axisymmetric field (r, z)
}

RC = {
    "figure.dpi": 110,
    "figure.figsize": SIZES["wide"],
    "figure.constrained_layout.use": False,       # lp.plot passes layout="constrained" itself
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "STIX Two Text", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.8",
    "legend.fancybox": False,
    "axes.linewidth": 0.7,
    "axes.prop_cycle": mpl.cycler(color=COLORS),  # type: ignore[attr-defined]   # re-exported by matplotlib
    "axes.grid": True,
    "axes.grid.which": "major",
    "axes.axisbelow": True,
    "axes.formatter.use_mathtext": True,
    "axes.titleweight": "normal",
    "grid.color": "0.85",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.8,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "image.cmap": "viridis",
}


def use() -> None:
    """Apply the loudpy style to every figure created afterwards."""
    mpl.rcParams.update(RC)  # type: ignore   # newer matplotlib stubs type the keys as literals


def reset() -> None:
    """Back to the matplotlib defaults."""
    mpl.rcdefaults()


@contextmanager
def context() -> Iterator[None]:
    """with lp.plot.style.context(): … — the loudpy style inside the block only."""
    with mpl.rc_context(RC):  # type: ignore
        yield


def is_active() -> bool:
    """True when the loudpy style is the global matplotlib style (after use())."""
    return all(mpl.rcParams.get(k) == RC[k] for k in ("font.family", "axes.prop_cycle", "xtick.direction"))


def styled[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """
    Decorator of the lp.plot functions: draw in the loudpy style without changing the user's global
    matplotlib settings. The figure is laid out inside the style (texts, ticks), so it keeps the style
    when it is shown or saved later.
    """
    import functools

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if is_active():
            return fn(*args, **kwargs)
        with mpl.rc_context(RC):  # type: ignore
            out = fn(*args, **kwargs)
            fig = getattr(out, "figure", None) if not hasattr(out, "savefig") else out
            if isinstance(out, tuple) and out and hasattr(out[0], "savefig"):
                fig = out[0]
            if fig is not None and hasattr(fig, "draw_without_rendering"):
                fig.draw_without_rendering()             # create the ticks and texts with the loudpy style
            return out
    return wrapper


@styled
def figure(size: str | tuple = "wide", nrows: int = 1, ncols: int = 1, **kwargs: Any) -> tuple[Figure, Any]:
    """plt.subplots with a standard size (SIZES name, or (width, height) in inches), constrained layout."""
    # (the axes: one Axes, or an array of them — matplotlib's own type)
    import matplotlib.pyplot as plt
    figsize = SIZES[size] if isinstance(size, str) else size
    kwargs.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=figsize, **kwargs)


_HZ_TICKS = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5])


def _hz(x, _pos=None) -> str:
    return f"{x / 1e3:g}k" if x >= 1e3 else f"{x:g}"


def frequency_axis(ax, lo: float | None = None, hi: float | None = None, label: bool = True, axis: str = "x"):
    """Log frequency axis with readable ticks (20, 50, 100, 200, 500, 1k, 2k …)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    if lo is not None or hi is not None:
        (ax.set_xlim if axis == "x" else ax.set_ylim)(lo, hi)
    a.set_major_locator(FixedLocator(list(_HZ_TICKS)))
    a.set_major_formatter(FuncFormatter(_hz))
    a.set_minor_formatter(NullFormatter())
    ax.grid(True, which="minor", axis=axis, color="0.92", linewidth=0.4)
    if label:
        (ax.set_xlabel if axis == "x" else ax.set_ylabel)(LABELS["f"])
    return ax


def tidy(fig):
    """
    Bring a figure made with plain matplotlib to the loudpy look before saving (returns fig):
    readable Hz ticks on log frequency axes, the standard frequency label, no minor grid on
    linear-value axes, and text scaled up on figures wider than a page (so that the fonts keep
    their printed size relative to the page).
    """
    from matplotlib.text import Text
    for ax in fig.axes:
        if ax.name != "rectilinear":
            continue
        xl = ax.get_xlabel()
        if ax.get_xscale() == "log" and ("Hz" in xl or xl.startswith("f")):
            frequency_axis(ax, label=False)
        if xl.strip() in ("f [Hz]", "frequency [Hz]", "Frequency [Hz]"):
            ax.set_xlabel(LABELS["f"])
        if ax.get_yscale() != "log":
            ax.grid(False, which="minor", axis="y")
        ax.grid(True, which="major", color=RC["grid.color"], linewidth=RC["grid.linewidth"])
    k = min(fig.get_figwidth() / SIZES["wide"][0], 2.0) ** 0.6     # partial: long titles must still fit
    if k > 1.05 and not getattr(fig, "_loudpy_scaled", False):
        for t in fig.findobj(Text):
            if t is not fig._suptitle:                # long suptitles already span the figure
                t.set_fontsize(t.get_fontsize() * k)
        for ax in fig.axes:
            ax.tick_params(which="both", width=0.7 * k ** 0.5, length=3.5 * k ** 0.5)
            for line in ax.get_lines():
                line.set_linewidth(line.get_linewidth() * k ** 0.5)
        fig._loudpy_scaled = True
        engine = fig.get_layout_engine()
        if engine is not None:
            engine.execute(fig)
        else:
            try:
                fig.tight_layout(rect=(0, 0, 1, 0.95) if fig._suptitle is not None else (0, 0, 1, 1), w_pad=1.5)
            except Exception:                         # noqa: BLE001  (images / unusual layouts: kept as they are)
                pass
    return fig


def label_panels(axes: Axes | Iterable[Axes], x: float = -0.12, y: float = 1.04, start: str = "a") -> None:
    """(a), (b), … in the top-left corner of each axes."""
    for k, ax in enumerate(np.ravel(np.asarray(axes, dtype=object))):
        ax.text(x, y, f"({chr(ord(start) + k)})", transform=ax.transAxes, fontsize=10, va="bottom", ha="left")


def plain_label(label: str) -> str:
    """A label without its TeX markup (for text drawn outside matplotlib: VTK, HTML), e.g.
    "$|u|/|u|_{max}$" → "|u|/|u|_max", "$\\mathrm{Re}\\,u$" → "Re u" (TeX's spaces are spaces)."""
    import re
    s = re.sub(r"\\(mathrm|mathit|text)\{([^}]*)\}", r"\2", label)
    s = re.sub(r"\\(qquad|quad)\b|\\[,;: ]", " ", s).replace("\\!", "")
    s = s.replace("\\", "").replace("$", "").replace("{", "").replace("}", "")
    return re.sub(" {2,}", " ", s)


def save(fig: Figure, path: PathLike, close: bool = True, **kwargs: Any) -> Path:
    """Save a figure (folder created; written next to the target then renamed: safe on synced folders)."""
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    with mpl.rc_context(RC):  # type: ignore
        tidy(fig).savefig(tmp, **kwargs)
    Path(tmp).replace(path)
    if close:
        plt.close(fig)
    return path


class _Pages:
    """PdfPages whose savefig tidies the figure (loudpy look) and closes it (memory) by default."""

    def __init__(self, pdf: PdfPages) -> None:
        self.pdf = pdf

    def savefig(self, fig: Figure, close: bool = True, **kwargs: Any) -> None:
        import matplotlib.pyplot as plt
        with mpl.rc_context(RC):  # type: ignore
            self.pdf.savefig(tidy(fig), **kwargs)
        if close:
            plt.close(fig)


@contextmanager
def pdf_pages(path: PathLike) -> Iterator[_Pages]:
    """
    Multi-page PDF, written next to the target then renamed (safe on synced folders):
        with lp.plot.pdf_pages(path) as pdf:
            pdf.savefig(fig)            # tidied and closed
    """
    from matplotlib.backends.backend_pdf import PdfPages
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.pdf")
    with PdfPages(tmp) as pdf:
        yield _Pages(pdf)
    Path(tmp).replace(path)


__all__ = ["COLORS", "CMAPS", "DIVERGING", "LABELS", "SIZES", "RC", "use", "reset", "context", "is_active",
           "styled", "figure",
           "frequency_axis", "tidy", "label_panels", "save", "pdf_pages"]
