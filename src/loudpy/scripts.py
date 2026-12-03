"""
loudpy.scripts — a model or a scene written back as Python code (Model.to_script, Scene.to_script, a result's
description; the document layer: it reads models, scenes and the schema, none of them imports it — they call it by
name through loudpy.hooks): the script builds the same object
when it runs — to keep, share or edit a model made or changed from Python or from the interface.

    text = model.to_script(folder="my_study")       paths relative to the script's folder (HERE / …)
    Path("my_study/model.py").write_text(text)

A 2D model: its geometry file (a Python builder cannot be written out), material library, parameters and items (only
the fields that differ from their defaults). A scene: an lp.cabinets.Box / Step cabinet, drivers made by
lp.Driver.from_modes (their modes file, orders, geometry, wet profiles), the air and parameters; a cabinet builder
defined at the top level of a module file is imported from that module.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np

from loudpy.codefmt import wrap_lines
from loudpy.errors import ModelError
from loudpy.geometry.sources import builder_module  # re-exported
from loudpy.model.materials import default_library  # re-exported

NAMES = ["Model", "Parameters", "P", "Material", "Solid", "Air", "PML", "Clamped", "Coil", "FluidStructure",
         "Radiation", "Selection", "DomainSelection", "MeshSize", "Rayleigh", "Hysteretic", "Undamped", "Group", "Box", "Near", "Interface",
         "BoundaryOf"]


def _path(p, folder, flat=None) -> str:
    """Code for a path: HERE / 'name' for a file stored next to the script (flat: the set of such files, a result
    file's embedded files), HERE / 'relative' when the script's folder is known, else the absolute path."""
    p = Path(p).resolve()
    if flat and p in flat:
        return f"HERE / {p.name!r}"
    if folder is None:
        return f"Path({str(p)!r})"
    return f"HERE / {Path(os.path.relpath(p, Path(folder).resolve())).as_posix()!r}"


def item_code(it) -> str:
    """An item as code with only the fields that differ from their defaults: Solid(name='cone', material='Paper')."""
    parts = []
    for f in dataclasses.fields(it):
        v = getattr(it, f.name)
        if f.default is not dataclasses.MISSING:
            default = f.default
        elif f.default_factory is not dataclasses.MISSING:          # type: ignore[misc]
            default = f.default_factory()                           # type: ignore[misc]
        else:
            parts.append(f"{f.name}={v!r}")
            continue
        if f.name == "name" or repr(v) != repr(default):
            parts.append(f"{f.name}={v!r}")
    return f"{type(it).__name__}({', '.join(parts)})"


def _geometry_code(g, folder, flat) -> str:
    """The code of a geometry: a file's path, or an lp.InBaffle with its driver's file relative to the script."""
    if hasattr(g, "code") and hasattr(g, "driver"):
        return g.code().replace(repr(str(g.driver)), _path(g.driver, folder, flat), 1)
    return _path(g, folder, flat)


def model_script(model, folder=None, title: str | None = None, flat=None) -> str:
    """The code of a 2D model (module docstring); folder: where the script will be (paths relative to it); flat: files
    stored next to the script (a result file's embedded files)."""
    m = model
    drawn = m.source.builder if m.source.path is None and hasattr(m.source.builder, "code") else None   # lp.InBaffle
    if m.source.path is None and drawn is None:
        raise ModelError("the geometry is a Python builder: it cannot be written out — keep your script, or save the "
                         "geometry as a .geo / STEP file")
    lines = ['"""', f"{title or m.source.name} — written by loudpy (Model.to_script).", '"""',
             "from pathlib import Path", "", "import loudpy as lp",
             f"from loudpy import ({', '.join(NAMES)})  # noqa: F401", "",
             "HERE = Path(__file__).resolve().parent", ""]
    if drawn is not None:                                              # its driver's file relative to the script
        args = [_geometry_code(drawn, folder, flat)]
    else:
        args = [_path(m.source.path, folder, flat)]
    if not default_library(m):
        args.append(f"materials={_path(m.materials.path, folder, flat)}")
    if len(m.parameters):
        args.append(f"parameters=Parameters({', '.join(f'{k}={float(v)!r}' for k, v in m.parameters.items())})")
    if m.mesh_order != 2:
        args.append(f"mesh_order={m.mesh_order!r}")
    if m.grading != 0.3:
        args.append(f"grading={m.grading!r}")
    lines.append(f"model = Model({', '.join(args)})")
    items = m.items()
    if items:
        lines.append("model.add(")
        lines += [f"    {item_code(it)}," for it in items]
        lines.append(")")
    lines.append("")
    return "\n".join(wrap_lines(lines))


def place_args(d) -> str:
    """The arguments of Driver.place that put a placed driver where it is (its lp.Mount, or its axis)."""
    if getattr(d, "mount", None) is not None:
        from loudpy import schema
        p = schema.describe(d.mount)["params"]
        args = ", ".join(f"{k}={tuple(v) if isinstance(v, list) else v!r}" for k, v in p.items())
        return f"{d.name!r}, mount=lp.Mount({args})"
    o = tuple(float(v) for v in np.asarray(d.frame.origin, float))
    R = np.asarray(d.frame.rotation, float)
    if np.allclose(R, np.eye(3), atol=1e-12):
        return f"{d.name!r}, at={o!r}"
    axis, ref = tuple(float(v) for v in R[:, 2]), tuple(float(v) for v in R[:, 0])
    return f"{d.name!r}, at={o!r}, axis={axis!r}, ref={ref!r}"


def _room_code(room, folder, flat) -> str:
    """lp.rooms.Box(…) / lp.rooms.Step(…) of a room (its walls' lp.Absorption too; a file relative to the script)."""
    from loudpy import schema
    return schema.code(schema.describe(room), None, lambda p: _path(p, folder, flat))


def scene_script(scene, folder=None, title: str | None = None, flat=None) -> str:
    """The code of a scene (module docstring); folder: where the script will be (paths relative to it); flat: files
    stored next to the script (a result file's embedded files). A cabinet builder defined at the top level of a
    module file is imported from it (the module is found next to the script when it is one of `flat`)."""
    from loudpy.scene.cabinets import Box, Step
    s = scene
    if isinstance(s.cabinet, (Box, Step)):
        cab = repr(s.cabinet)
        if isinstance(s.cabinet, Step):
            cab = cab.replace(repr(s.cabinet.path), _path(s.cabinet.path, folder, flat))
        cabinet_lines = [f"cabinet = {cab}"]
    else:
        mod = builder_module(s.cabinet)
        if mod is None:
            raise ModelError("the cabinet is a Python builder outside a module file (a lambda, a nested function, an "
                             "interactive session): it cannot be written out — keep your script")
        where = "HERE" if flat and mod in flat else f"str({_path(mod.parent, folder, flat)})"
        cabinet_lines = ["import sys", "", f"sys.path.insert(0, str({where}))",
                         f"from {mod.stem} import {s.cabinet.__name__} as cabinet  # noqa: E402"]
    lines = ['"""', f"{title or 'scene'} — a 3D scene written by loudpy (Scene.to_script).", '"""',
             "from pathlib import Path", "", "import loudpy as lp",
             "from loudpy import Profile, Group, Interface, BoundaryOf, Box as SelectBox, Near, P  # noqa: F401",
             "from loudpy.scene.cabinets import Box, Step, Port, Brace  # noqa: F401", "",
             "HERE = Path(__file__).resolve().parent", "", *cabinet_lines, ""]
    drivers: list[str] = []
    made: dict[int, str] = {}
    for d in s.drivers:
        src = d.driver.source or {}
        if not src.get("path") or src.get("rear") is None:
            raise ModelError(f"driver {d.name!r} was not made by lp.Driver.from_modes: it cannot be written out")
        key = id(d.driver)
        if key not in made:
            var = f"hp{len(made) + 1}"
            made[key] = var
            ref = src.get("newest")                                   # (lp.NewestResult: the study, not the file)
            first = f"lp.NewestResult({_path(ref.folder, folder)}, {ref.study!r})" if ref is not None else \
                _path(src["path"], folder, flat)
            args = [first, repr(list(src["orders"]))]
            if src.get("f_max") is not None:
                args.append(f"f_max={src['f_max']!r}")
            args += [f"geometry={_geometry_code(src['geometry'], folder, flat)}", f"rear={src['rear']!r}"]
            if src.get("front") is not None:
                args.append(f"front={src['front']!r}")
            if src.get("coil"):
                args.append(f"coil={src['coil']!r}")
            args.append(f"name={d.driver.name!r}")
            lines.append(f"{var} = lp.Driver.from_modes({', '.join(args)})")
        drivers.append(f"{made[key]}.place({place_args(d)})")
    params = f", parameters=lp.Parameters({', '.join(f'{k}={float(v)!r}' for k, v in s.parameters.items())})" \
        if len(s.parameters) else ""
    lines += ["", f"scene = lp.Scene(cabinet, [{', '.join(drivers)}], air={getattr(s.air, 'name', s.air)!r}{params})"]
    for attr, method in (("_cavity_spec", "cavity"), ("_open_spec", None), ("_walls_spec", "walls"),
                         ("_room_spec", "room")):
        spec = getattr(s, attr)
        if spec is None:
            continue
        if callable(getattr(spec, "fixed", None)):
            raise ModelError("the walls' clamped nodes are a Python function: it cannot be written out")
        fields = {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec)}
        name = method or fields.pop("kind")
        args = [f"{k}={_room_code(v, folder, flat) if k == 'room' else repr(v)}" for k, v in fields.items()]
        lines.append(f"scene.{name}({', '.join(args)})")
    for part, sz in getattr(s, "_sizes_spec", {}).items():         # (sizes on parts, then named places)
        near = f", near={tuple(sz.near)!r}" if sz.near is not None else ""
        lines.append(f"scene.mesh_size({part!r}, {sz.size!r}{near})")
    for name, sel in getattr(s, "_selections_spec", {}).items():
        from loudpy import schema
        args = [repr(name)] + ([f"box={schema.code(schema.describe(sel.box))}"] if sel.box is not None else []) + \
            ([f"of={sel.of!r}"] if sel.of != "surfaces" else []) + \
            ([f"surfaces={list(sel.surfaces)!r}"] if sel.surfaces else [])
        lines.append(f"scene.selection({', '.join(args)})")
    if getattr(s, "_keep", ()):
        lines.append(f"scene.keep({list(s._keep)!r})")
    lines.append("")
    return "\n".join(wrap_lines(lines))


from loudpy import hooks as _hooks  # noqa: E402

_hooks.register("model_script", model_script)                        # (Model.to_script)
_hooks.register("scene_script", scene_script)                        # (Scene.to_script)
