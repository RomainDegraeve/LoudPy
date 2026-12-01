"""
Files written whole or not at all: through a temporary file in the same folder, renamed over the target at the end
(an interrupted write — a crash, a full disk, a synced folder reading half a file — leaves the old file as it was,
and no temporary file behind).

    write_atomic(path, lambda tmp: np.savez(tmp, **arrays))       the path
"""
from __future__ import annotations

import os
from pathlib import Path


def write_atomic(path, write) -> Path:
    """Write a file through a temporary file renamed at the end (same folder, same suffix: a writer that reads the
    format from the suffix sees it); `write(tmp)` writes the temporary file. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


__all__ = ["write_atomic"]
