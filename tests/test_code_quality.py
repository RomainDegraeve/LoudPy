"""Code quality (phase L): no private name imported across modules, docstrings on the public objects, no function
of the kernel longer than LONGEST lines; the lint of each edit (tools/lint_file.py)."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "loudpy"
DOCSTRING_COVERAGE = 1.0             # every public module, class, function, method and property (inherited ok)
LONGEST = 120                        # lines of one function (REVIEW-2026-12-01 M5: split along its stages)


def _modules():
    for f in sorted(SRC.rglob("*.py")):
        yield f, ast.parse(f.read_text())


def test_no_private_cross_imports():
    """`from loudpy.x import _name` from another module: the private name must be made public first."""
    found = []
    for f, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("loudpy"):
                found += [f"{f.relative_to(SRC)}: from {node.module} import {a.name}" for a in node.names
                          if a.name.startswith("_") and not a.name.startswith("__")]
    assert not found, "\n".join(found)


def public_objects():
    """(module, qualified name, has a docstring) for every module and every public class, function, method and
    property defined in the package; a method overriding a documented one inherits its docstring (inspect.getdoc,
    as Sphinx does)."""
    import importlib
    import inspect
    out = []
    for f in sorted(SRC.rglob("*.py")):
        parts = f.relative_to(SRC.parent).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        mod = importlib.import_module(name)
        out.append((name, "<module>", bool(mod.__doc__ and mod.__doc__.strip())))
        for oname, obj in vars(mod).items():
            if oname.startswith("_") or getattr(obj, "__module__", None) != name:
                continue
            if inspect.isfunction(obj):
                out.append((name, oname, bool(inspect.getdoc(obj))))
            elif inspect.isclass(obj):
                doc = (obj.__doc__ or "").strip()
                auto = doc.startswith(obj.__name__ + "(")              # the signature a dataclass gets
                out.append((name, oname, bool(doc) and not auto))
                for mname, member in vars(obj).items():
                    if mname.startswith("_"):
                        continue
                    if isinstance(member, (staticmethod, classmethod)):
                        member = member.__func__
                    if inspect.isfunction(member) or isinstance(member, property):
                        doc = inspect.getdoc(getattr(obj, mname, member)) if not isinstance(member, property) \
                            else (member.__doc__ or next((inspect.getdoc(getattr(b, mname)) for b in obj.__mro__[1:]
                                                          if mname in vars(b)), None))
                        out.append((name, f"{oname}.{mname}", bool(doc)))
    return out


def test_public_docstrings():
    objs = public_objects()
    documented = sum(d for *_, d in objs)
    coverage = documented / len(objs)
    missing = [f"{m}: {n}" for m, n, d in objs if not d]
    assert coverage >= DOCSTRING_COVERAGE, (f"{coverage:.1%} of {len(objs)} public objects documented; "
                                            "missing:\n" + "\n".join(missing))


def test_no_long_function():
    """No function of the kernel (the interface left out) longer than LONGEST lines: a long one is split along its
    stages (the schema's catalog by section, a scene's solve by configuration …)."""
    long = []
    for f, tree in _modules():
        if "ui" in f.relative_to(SRC).parts:
            continue
        for node in ast.walk(tree):
            n = node.end_lineno - node.lineno + 1 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else 0
            if n > LONGEST:
                long.append(f"{f.relative_to(SRC)}:{node.lineno} {node.name} ({n} lines)")
    assert not long, "functions to split: " + ", ".join(long)


@pytest.mark.child_python
def test_an_edit_is_linted_by_the_rules_at_zero():
    """tools/lint_file.py (the lint of each edit): a finding of a rule at 0 is printed, one of a rule a ratchet holds
    above 0 (a long line: tests/test_ratchets.py) is left to the commit's count — and its `# noqa` is not called
    unused."""
    pytest.importorskip("ruff")
    root = SRC.parents[1]
    probe = root / "tests" / ".cache" / f"lint_probe_{os.getpid()}.py"      # (in the tree: the project's rules)
    probe.parent.mkdir(exist_ok=True)
    probe.write_text("def f(x=[]):\n    return x\n\n\nLONG = '" + "a" * 130 + "'\n"
                     "SAID = '" + "a" * 130 + "'  # noqa: E501\n")
    try:
        run = subprocess.run([sys.executable, "tools/lint_file.py", str(probe)], cwd=root, capture_output=True,
                             text=True, timeout=120, check=False)
    finally:
        probe.unlink()
    assert run.returncode == 0, run.stderr
    assert "B006" in run.stdout and "E501" not in run.stdout and "RUF100" not in run.stdout, run.stdout
