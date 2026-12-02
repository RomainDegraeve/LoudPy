"""
The layers of loudpy (docs/ARCHITECTURE.md): dependencies point down. Two packages that import each other — at module
level or inside a function, annotations only (typing.TYPE_CHECKING) left out — are a cycle; the ones left are listed
below with the responsibility that makes them, and the list only shrinks: a new cycle fails here.
"""
import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "loudpy"

# the cycles left, each with what makes it — a lower layer calls the one above by name (loudpy.hooks)
KNOWN: dict = {}                                     # (none left: 2026-12-02, REVIEW-2026-12-01 M1)


CORE = ("ui", "errors", "checks", "progress", "units", "atomic", "hooks", "__version__")   # imported by all, importing none


def _package(module: str):
    parts = module.split(".")
    if parts[0] != "loudpy" or len(parts) < 2:
        return None
    return parts[1] if (ROOT / parts[1]).is_dir() else parts[1]


def _runtime_imports(tree):
    """The import nodes of a module, those under `if TYPE_CHECKING:` left out."""
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and getattr(node.test, "id", getattr(node.test, "attr", None)) == "TYPE_CHECKING":
            skip |= {id(n) for b in node.body for n in ast.walk(b)}
    for node in ast.walk(tree):
        if id(node) not in skip and isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node


def graph() -> dict:
    """{(package, package it imports): [file:line, …]} of the kernel (the interface left out)."""
    edges: dict = defaultdict(list)
    for f in ROOT.rglob("*.py"):
        rel = f.relative_to(ROOT.parent)
        me = _package(".".join(rel.with_suffix("").parts).removesuffix(".__init__"))
        if me is None or me == "ui" or (ROOT / "__init__.py") == f:
            continue
        for node in _runtime_imports(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module == "loudpy" and not node.level:
                mods = [f"loudpy.{a.name}" for a in node.names]          # from loudpy import schema → loudpy.schema
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module] if node.module and not node.level else []
            else:
                mods = [a.name for a in node.names]
            for m in mods:
                other = _package(m)
                if other and other not in (me, *CORE):
                    edges[(me, other)].append(f"{rel}:{node.lineno}")
    return edges


def test_no_new_cycles_between_packages():
    edges = graph()
    cycles = {frozenset(e) for e in edges if (e[1], e[0]) in edges}
    new = [c for c in cycles if c not in KNOWN]
    assert not new, "new cycles between packages: " + "; ".join(
        f"{a} ↔ {b} ({edges[(a, b)][:3]} / {edges[(b, a)][:3]})" for a, b in (sorted(c) for c in new))
    gone = [c for c in KNOWN if c not in cycles]
    assert not gone, f"cycles gone (good): take them out of KNOWN: {[sorted(c) for c in gone]}"


def cycles(edges) -> list[list[str]]:
    """The groups of packages that import one another through any chain (strongly connected components larger than
    one package: a → b → c → a counts as much as a ↔ b)."""
    deps: dict = defaultdict(set)
    for a, b in edges:
        deps[a].add(b)
    index: dict = {}
    low: dict = {}
    stack: list = []
    out: list = []

    def visit(v):
        index[v] = low[v] = len(index)
        stack.append(v)
        for w in deps[v]:
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            group = []
            while True:
                w = stack.pop()
                group.append(w)
                if w == v:
                    break
            if len(group) > 1:
                out.append(sorted(group))
    for v in sorted({p for e in edges for p in e}):
        if v not in index:
            visit(v)
    return out


def test_no_cycle_of_any_length():
    """No chain of imports comes back to where it started (a → b → c → a), not only pairs: each package has its
    layer (docs/ARCHITECTURE.md); a lower one calls a higher one by name (loudpy.hooks)."""
    edges = graph()
    found = cycles(edges)
    assert not found, "packages importing one another through a chain: " + "; ".join(
        " → ".join(g) + " (" + ", ".join(f"{a}→{b} {edges[(a, b)][:2]}" for a in g for b in g if (a, b) in edges) + ")"
        for g in found)


def test_no_public_function_nothing_uses():
    """Every public function, class and method of the kernel is named somewhere else — the kernel, the tests, the
    examples or the docs (a decorated one is used through its registry): dead code is removed, not kept."""
    import ast
    import collections
    import re
    root = Path(__file__).resolve().parents[1]
    texts = [f.read_text() for d in ("src", "tests", "examples") for f in (root / d).rglob("*.py")]
    texts += [f.read_text() for f in (root / "docs").rglob("*.rst")
              if "_build" not in f.parts and "generated" not in f.parts]     # (the sources: what CI sees)
    words = collections.Counter(re.findall(r"\w+", "\n".join(texts)))
    unused = []
    for f in (root / "src" / "loudpy").rglob("*.py"):
        if "ui" in f.relative_to(root / "src" / "loudpy").parts:
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_") and \
                    not node.decorator_list and words[node.name] <= 1:
                unused.append(f"{f.relative_to(root)}:{node.lineno} {node.name}")
    assert not unused, "public functions nothing names (remove them, or use them): " + ", ".join(unused)


def test_plot_functions_not_hidden_by_their_modules():
    """lp.plot.selection, .html and .animate stay functions when their modules (loudpy.plot.selection …) were
    imported first — by another module, before lp.plot.selection was ever read."""
    import subprocess
    import sys
    code = """
import importlib
for m in ("selection", "html", "animate"):
    importlib.import_module("loudpy.plot." + m)
import loudpy as lp
import loudpy.plot.selection
from loudpy.plot.selection import selection
assert lp.plot.selection is selection and callable(lp.plot.html) and callable(lp.plot.animate)
assert type(lp.plot.style).__name__ == "module"
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]


def test_the_plot_data_layer_needs_no_matplotlib():
    """PlotSpec, its catalog, places, presets and ExportSpec load without matplotlib (an optional dependency): a
    document's plots are checked and exports written without it; drawing says what to install."""
    import subprocess
    import sys
    code = """
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("blocked")
sys.meta_path.insert(0, Block())
import loudpy as lp
from loudpy.plot import PlotSpec, presets, catalog, where
from loudpy.exports import ExportSpec
try:
    lp.plot.field
except ImportError as e:
    assert "matplotlib" in str(e)
else:
    raise SystemExit("drawing loaded without matplotlib?")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
