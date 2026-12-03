"""
Progress of long computations, for an interface (loudpy.ui) or your own monitor. Silent unless a callback is set.

    from loudpy import progress
    progress.set_callback(lambda what, i, n: print(f"{what} {i}/{n}"))
    lp.FrequencyResponse(model).solve(freqs)          # "frequency 1/200", "frequency 2/200", …
    progress.set_callback(None)

Reported: frequencies of a frequency response (a 3D scene's too, its rooms and cavities), time steps of a transient,
shifts of a modes search (n unknown: 0), the modes of an air found so far, runs of a sweep. The callback runs in the
computing thread; keep it short. It belongs to the thread (context) that set it: a computation in another thread
reports to that thread's own (contextvars), so two runs at once do not mix their counts.
"""
from __future__ import annotations

import contextvars
from collections.abc import Callable, Iterator
from contextlib import contextmanager

_callback: contextvars.ContextVar = contextvars.ContextVar("loudpy_progress", default=None)

__all__ = ["part", "set_callback", "step"]


def set_callback(fn: Callable[[str, int, int], None] | None) -> None:
    """Set (or clear, None) the function called as fn(what, i, n) at every step of a long computation run in this
    thread."""
    _callback.set(fn)


def step(what: str, i: int, n: int = 0) -> None:
    """Report step i of n (n = 0: unknown) of `what`; does nothing without a callback."""
    fn = _callback.get()
    if fn is not None:
        fn(what, int(i), int(n))


@contextmanager
def part(k: int, n_parts: int, label: str = "") -> Iterator[None]:
    """Steps reported inside count as part k (0-based) of n_parts: step i of n becomes step k·n + i of n_parts·n,
    `label` put before what is reported (the azimuthal orders of a modes search: one count over all of them)."""
    outer = _callback.get()
    if outer is None or n_parts <= 1:
        yield
        return

    def inner(what: str, i: int, n: int) -> None:
        outer(f"{label}{what}", k * n + i if n else i, n_parts * n)
    token = _callback.set(inner)
    try:
        yield
    finally:
        _callback.reset(token)
