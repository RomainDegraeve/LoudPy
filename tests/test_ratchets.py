"""
Ratchets: counts of what makes glue in the kernel — a broad except that may hide an error, a fallback that guesses
(getattr with a default, hasattr), a silenced checker (type: ignore, noqa), a function too branchy to read (McCabe
complexity over 15), a finding of the project's Python good-practice rules (pyproject.toml: bugbear, types,
simplifications, pathlib, pylint, ruff's own …). Each may only go down: a change that adds one fails here and says
where; when one goes down, it fails until its number is lowered, so it never climbs back. A rule not listed is at 0:
its first finding fails. Nothing has to be cleaned at once. (The interface has its own: test_ui_quality.)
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
    "noqa": 18,
    "complexity > 15": 17,
    # Python good practice (the rules in pyproject.toml; every other one is at 0)
    "lint ANN001": 3064,                                      # an argument without a type
    "lint ANN201": 437,                                       # a public function without a return type
    "lint ANN202": 393,                                       # a private function without a return type
    "lint ANN204": 240,                                       # __init__ and the like without -> None
    "lint ANN003": 74,                                        # **kwargs without a type
    "lint ANN002": 25,                                        # *args without a type
    "lint ANN205": 12,                                        # a static method without a return type
    "lint ANN206": 4,                                         # a class method without a return type
    "lint E501": 111,                                         # line longer than 120
    "lint B905": 106,                                         # zip() without strict= (lengths silently cut)
    "lint SLF001": 93,                                        # another object's private member
    "lint RUF005": 55,                                        # list + [x] rather than [*list, x]
    "lint ARG001": 31,                                        # a function argument never used
    "lint ARG005": 29,                                        # a lambda argument never used
    "lint ARG002": 6,                                         # a method argument never used
    "lint PLW2901": 21,                                       # a loop variable reassigned in the loop
    "lint G004": 20,                                          # a log message formatted before the call (f-string)
    "lint G003": 2,                                           # a log message built with +
    "lint RUF015": 14,                                        # list(x)[0] rather than next(iter(x))
    "lint E731": 12,                                          # a lambda given a name
    "lint PERF401": 11,                                       # a loop that appends: a comprehension
    "lint RUF043": 11,                                        # pytest.raises(match=) with unescaped regex signs
    "lint SIM108": 9,                                         # an if / else assigning one name: a conditional
    "lint PLW1510": 9,                                        # subprocess.run without check=
    "lint A002": 5,                                           # an argument named like a builtin (format=, help=)
    "lint A001": 1,                                           # a name like a builtin (lp.plot.map)
    "lint PLW0603": 2,                                        # a global statement
    "lint DTZ005": 2,                                         # datetime.now() without a time zone
    "lint DTZ006": 1,                                         # datetime.fromtimestamp() without a time zone
    "lint B007": 2,                                           # loop variable not used
    "lint E402": 2,                                           # an import below code
    "lint B018": 2,                                           # an expression that does nothing
    "lint B008": 1,                                           # a call in an argument's default
    "lint N801": 1,                                           # a class name not in CapWords
    "lint PTH207": 1,                                         # glob.glob rather than Path.glob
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
            if isinstance(node, ast.ExceptHandler) and (node.type is None or (isinstance(node.type, ast.Name) and
                                                         node.type.id in ("Exception", "BaseException"))):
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
