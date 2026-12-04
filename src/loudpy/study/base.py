"""Common base of the studies: a meshed Model (or a Scene) in, Results out."""
from __future__ import annotations

import datetime as _dt
import functools
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from loudpy.scene.scene import Scene


def timed[Solve: Callable[..., Any]](solve: Solve) -> Solve:
    """A study's solve that records in its results when it ran and how long it took: meta "solved_at" (the local
    date and time it started, ISO) and "solve_seconds" (the wall time of the solve, with the meshes a remeshed
    sweep makes; not the model's own mesh) — saved with them, read back by lp.load (a report's computation time)."""
    @functools.wraps(solve)
    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        start, t0 = _dt.datetime.now().astimezone(), time.perf_counter()
        out = solve(self, *args, **kwargs)
        took = round(time.perf_counter() - t0, 3)
        out.meta.update(solved_at=start.isoformat(timespec="seconds"), solve_seconds=took)
        return out
    return cast("Solve", run)


def finish(study, results):
    """results.model (the model description and its geometry files) and results.study (the settings)."""
    from loudpy.results.description import ModelDescription, describe, geometry_files, settings
    desc = describe(study.model)
    copy = getattr(study, "_meshed_copy", None)          # remeshed sweeps mesh copies, not the user's model
    if copy is not None and isinstance(desc, dict) and not desc.get("groups"):
        desc["groups"] = describe(copy)["groups"]
    results.model = ModelDescription(desc, geometry_files(study.model))
    results.study = settings(study)
    return results

from loudpy.errors import ModelError, StateError
from loudpy.model.model import Model


class Study:
    """Base of the studies: the model (lp.Model, or lp.Scene for the studies that accept one), the results
    and the settings recorded with them."""
    accepts_scene = False

    def __init__(self, model: Model | Scene) -> None:
        from loudpy.scene.scene import Scene
        self.is_scene = isinstance(model, Scene)
        if not isinstance(cast(object, model), Model) and not (self.is_scene and self.accepts_scene):   # (a scene:
            # for the studies that take one)
            kinds = "an lp.Model or an lp.Scene" if self.accepts_scene else "an lp.Model"
            raise ModelError(f"{type(self).__name__} takes {kinds}, got {type(model).__name__}")
        self.model = cast("Model", model)               # (a scene's studies read it as one: is_scene)
        self.results: Any = None

    def _parts(self) -> list:
        """The physics parts of the meshed model."""
        if self.model.meshed is None:
            raise StateError("mesh the model first: model.mesh(path)")
        return self.model.parts

    def _finish(self, results):
        """Attach what produced the results: the model description (with its geometry files) and the
        study settings (result format 3)."""
        return finish(self, results)

    def save(self, path, name: str | None = None, **metadata):
        """Write the last results (Results.save: the file `path`, or with name= the study's name into the simulation
        folder `path`, results/<simulation>/<name>_<stamp>.h5, stamped with what made them), with extra metadata
        (read back in .meta). Returns the path."""
        if self.results is None:
            raise StateError("nothing to save: call solve() first")
        self.results.meta.update(metadata)
        return self.results.save(path, name=name)
