"""
What is computed from results, kept while they live (weak references: a cache never keeps a result in memory) — the
last evaluations of a spec, a result's named places, whether its fit can be made.

    cache = ResultCache(16)
    hit = cache.get(res, key)          MISSING when absent
    cache.put(res, value, key)         kept (the oldest dropped past its size); returns value
"""
from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Any

MISSING = object()


class ResultCache:
    """What was computed from results, kept while they live — a weak reference: the cache never keeps a result in
    memory (a 3D result is gigabytes) — the last `size` entries, by result and key. get() → MISSING when absent."""

    def __init__(self, size: int) -> None:
        import collections
        self.size = size
        self._entries: collections.OrderedDict = collections.OrderedDict()

    def get(self, res: Any, key: Hashable = ()) -> Any:
        """What was kept for these results and key, MISSING when nothing (or a dead result's id reused)."""
        hit = self._entries.get((id(res), key))
        if hit is None or hit[0]() is not res:                         # (none, or a dead result's id reused)
            return MISSING
        self._entries.move_to_end((id(res), key))
        return hit[1]

    def put(self, res: Any, value: Any, key: Hashable = ()) -> Any:
        """Keep `value` for these results and key (the oldest entry dropped past `size`); returns value."""
        import weakref

        def held(kept: Any = res) -> Any:                             # (no weak reference: kept while cached)
            return kept
        ref: Callable[[], Any]
        try:
            ref = weakref.ref(res)
        except TypeError:
            ref = held
        self._entries[(id(res), key)] = (ref, value)
        self._entries.move_to_end((id(res), key))
        while len(self._entries) > self.size:
            self._entries.popitem(last=False)
        return value

    def __len__(self) -> int:
        return len(self._entries)


__all__ = ["ResultCache", "MISSING"]
