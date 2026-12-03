"""
Types where they matter: the public API (lp.* — its functions, its classes' __init__, public methods and properties)
is annotated, a count that may only go down to 0; a kernel module with every function annotated is checked by mypy
strictly (disallow_untyped_defs: the module list in pyproject.toml), and the list only grows — a module that becomes
clean must join it, so it stays clean.
"""
import inspect
import json
import subprocess
import sys
import tomllib
import types
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PUBLIC_AT_MOST = 0                      # 2026-12-03 (step 3, H5b): the public API is fully typed — kept so


def _missing(fn: Callable) -> list[str]:
    """The parameters of fn without a type, and "->" when it has no return type."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):                                   # (a builtin: no signature to read)
        return []
    out = [n for n, p in sig.parameters.items()
           if n not in ("self", "cls") and p.annotation is inspect.Parameter.empty]
    return [*out, "->"] if sig.return_annotation is inspect.Signature.empty else out


def public_gaps() -> dict[str, list[str]]:
    """{qualified name: what it misses} over lp.* (lp.X, and lp.module.X for its submodules' public names)."""
    import loudpy as lp
    seen: set[int] = set()
    out: dict[str, list[str]] = {}

    def visit(qual: str, obj: object) -> None:
        if id(obj) in seen or not str(getattr(obj, "__module__", "") or "").startswith("loudpy"):
            return
        seen.add(id(obj))
        if inspect.isclass(obj):
            for k, v in vars(obj).items():
                if k.startswith("_") and k != "__init__":
                    continue
                if isinstance(v, property):
                    if v.fget is not None and inspect.signature(v.fget).return_annotation is inspect.Signature.empty:
                        out[f"{qual}.{k}"] = ["->"]
                    continue
                f = v.__func__ if isinstance(v, classmethod | staticmethod) else v
                if inspect.isfunction(f) and (gaps := _missing(f)):
                    out[f"{qual}.{k}"] = gaps
        elif inspect.isfunction(obj) and (gaps := _missing(obj)):
            out[qual] = gaps

    for name in lp.__all__:
        obj = getattr(lp, name)
        if isinstance(obj, types.ModuleType):
            for k in getattr(obj, "__all__", [k for k in dir(obj) if not k.startswith("_")]):
                visit(f"{name}.{k}", getattr(obj, k, None))
        else:
            visit(name, obj)
    return out


def test_the_public_api_is_typed():
    gaps = public_gaps()
    n = sum(len(g) for g in gaps.values())
    where = "; ".join(f"{k} ({', '.join(g)})" for k, g in sorted(gaps.items())[-8:])
    assert n <= PUBLIC_AT_MOST, f"{n} annotations missing in lp.* > {PUBLIC_AT_MOST}: type the new ones ({where})"
    assert n == PUBLIC_AT_MOST, f"fewer now ({n}) — good: lower PUBLIC_AT_MOST in tests/test_typing.py to {n}"


def strict_modules() -> set[str]:
    """The modules mypy checks with disallow_untyped_defs (pyproject.toml's override)."""
    conf = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["mypy"]
    out: set[str] = set()
    for o in conf.get("overrides", []):
        if o.get("disallow_untyped_defs"):
            out |= set([o["module"]] if isinstance(o["module"], str) else o["module"])
    return out


def _module(path: str) -> str:
    return path.removeprefix("src/").removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def test_a_typed_module_is_checked_strictly():
    """Every kernel module whose functions are all annotated (ruff's ANN rules) is in the strict list — and every
    module of the list is one: mypy (tools/check.sh) then keeps it so."""
    pytest.importorskip("ruff")
    files = [f for f in subprocess.run(["git", "ls-files", "src/loudpy/*.py"], cwd=ROOT, capture_output=True,
                                       text=True, check=True).stdout.split() if not f.startswith("src/loudpy/ui/")]
    run = subprocess.run([sys.executable, "-m", "ruff", "check", "--output-format=json", "--no-cache", "--select",
                          "ANN", "--ignore", "ANN401", *files], cwd=ROOT, capture_output=True, text=True, check=False)
    untyped = {_module(Path(f["filename"]).resolve().relative_to(ROOT).as_posix()) for f in json.loads(run.stdout)}
    typed = {_module(f) for f in files} - untyped
    strict = strict_modules()
    assert not typed - strict, f"typed now — add to the strict list in pyproject.toml: {sorted(typed - strict)}"
    assert not strict & untyped, f"in the strict list but not typed: {sorted(strict & untyped)}"


def test_what_typing_the_api_showed_answers_in_kind():
    """Typing lp.* showed three calls whose answer was of the wrong kind: an empty list of curves gave None (not
    axes), a scene's dtn() before its hemisphere is set an AttributeError on None, lp.PerWavelength with a builder
    geometry (no file to put the meshes next to) a TypeError. Now: axes, a StateError, a ModelError — each says why."""
    from matplotlib.axes import Axes

    import loudpy as lp

    assert isinstance(lp.plot.line([]), Axes)

    def cabinet(occ: object) -> lp.Cabinet:
        box = occ.addBox(0.0, 0.0, -0.1, 0.1, 0.1, 0.1)               # type: ignore[attr-defined]
        return lp.Cabinet(inner=box, outer=box)

    with pytest.raises(lp.errors.StateError, match="hemisphere"):
        lp.Scene(cabinet, []).dtn()
    model = lp.Model(lambda occ: occ.addRectangle(0.0, 0.0, 0.0, 1.0, 1.0)).add(lp.Air("air", on=lp.Near((0.5, 0.5))))
    with pytest.raises(lp.errors.ModelError, match="builder function, not a file"):
        lp.PerWavelength().plan(model, [100.0, 1000.0])
