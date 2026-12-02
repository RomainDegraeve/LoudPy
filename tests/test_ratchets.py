"""
Ratchets: counts of what makes glue in the kernel — a broad except that may hide an error, a fallback that guesses
(getattr with a default, hasattr), a silenced checker (type: ignore, noqa), a function too branchy to read (McCabe
complexity over 15), a lint finding of the project's own rules (pyproject.toml). Each may only go down: a change that
adds one fails here and says where; when one goes down, it fails until its number is lowered, so it never climbs back.
Nothing has to be cleaned at once. (The interface has its own: test_ui_quality.)
"""
import ast
import json
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "loudpy"
LINTED = ["src", "tests", "examples"]
NOT_KERNEL = ["src/loudpy/ui/*", "tests/test_ui*.py", "tests/data/ui/*"]   # (the interface, its tests and their data:
#                                                                               its own checks — test_ui_quality)

AT_MOST = {                                                   # set 2026-12-02 from the counts of that day
    "broad except": 44,
    "getattr default": 223,
    "hasattr": 52,
    "type: ignore": 25,
    "noqa": 24,
    "complexity > 15": 18,
    "lint E501": 112,                                         # line longer than 120
    "lint B007": 15,                                          # loop variable not used
    "lint E731": 12,                                          # a lambda given a name
    "lint E402": 2,                                           # an import below code
    "lint B018": 2,                                           # an expression that does nothing
    "lint B008": 1,                                           # a call in an argument's default
}


def _tracked() -> list[str]:
    """The kernel's tracked Python files (what a commit holds: never a folder's untracked scripts), from the root."""
    run = subprocess.run(["git", "ls-files", "-z", "--", *[f"{d}/*.py" for d in LINTED]], capture_output=True,
                         text=True, cwd=ROOT)
    if run.returncode != 0:
        pytest.skip(f"not a git checkout: the ratchets count the tracked files ({run.stderr.strip()})")
    return [f for f in run.stdout.split("\0") if f and not any(fnmatch(f, p) for p in NOT_KERNEL)]


def _kernel_files():
    for f in _tracked():
        if f.startswith("src/loudpy/"):
            yield ROOT / f


def _source_counts() -> dict[str, list[str]]:
    """{what: [file:line, …]} of the kinds read from the kernel's source."""
    out: dict[str, list[str]] = {k: [] for k in ("broad except", "getattr default", "hasattr", "type: ignore",
                                                 "noqa")}
    for f in _kernel_files():
        text = f.read_text()
        rel = f.relative_to(ROOT)
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ExceptHandler) and (node.type is None or isinstance(node.type, ast.Name) and
                                                         node.type.id in ("Exception", "BaseException")):
                out["broad except"].append(f"{rel}:{node.lineno}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "getattr" and len(node.args) == 3:
                    out["getattr default"].append(f"{rel}:{node.lineno}")
                elif node.func.id == "hasattr":
                    out["hasattr"].append(f"{rel}:{node.lineno}")
        for i, line in enumerate(text.splitlines(), 1):
            if "type: ignore" in line:
                out["type: ignore"].append(f"{rel}:{i}")
            if re.search(r"#\s*noqa(?!: BLE001)", line):          # (a broad except is counted above)
                out["noqa"].append(f"{rel}:{i}")
    return out


def _ruff(*args: str) -> list[dict]:
    run = subprocess.run([sys.executable, "-m", "ruff", "check", *_tracked(), "--output-format=json", "--no-cache",
                          *args],
                         capture_output=True, text=True, cwd=ROOT)
    if run.returncode not in (0, 1):
        raise RuntimeError(run.stderr.strip() or run.stdout.strip())
    return json.loads(run.stdout or "[]")


def _lint_counts() -> dict[str, list[str]]:
    """{"lint <rule>": [file:line, …]} of the project's rules, and the functions above complexity 15."""
    out: dict[str, list[str]] = {}
    for f in _ruff():
        out.setdefault(f"lint {f['code']}", []).append(f"{Path(f['filename']).relative_to(ROOT)}:"
                                                       f"{f['location']['row']}")
    out["complexity > 15"] = [f"{Path(f['filename']).relative_to(ROOT)}:{f['location']['row']}"
                              for f in _ruff("--select", "C901", "--config", "lint.mccabe.max-complexity=15")]
    return out


def test_glue_only_goes_down():
    found = _source_counts()
    try:
        import ruff  # noqa: F401
    except ImportError:
        pytest.skip("ruff is not installed (pip install -e '.[dev]'): the lint counts are not checked")
    found |= _lint_counts()
    worse = {k: (len(v), AT_MOST.get(k, 0), v[-5:]) for k, v in found.items() if len(v) > AT_MOST.get(k, 0)}
    assert not worse, "more than before (count > allowed, the last ones) — fix the new ones, never raise a number: " \
        + "; ".join(f"{k}: {n} > {m} {where}" for k, (n, m, where) in worse.items())
    lower = {k: len(found.get(k, [])) for k in AT_MOST if len(found.get(k, [])) < AT_MOST[k]}
    assert not lower, f"fewer now — good: lower AT_MOST in tests/test_ratchets.py to {lower} (so they stay down)"
