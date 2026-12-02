"""
The examples' simulation documents (REVIEW-2026-12-01 S3): each example writes <name>.loudpy.json next to its run.py
(one per model) and runs its studies from it; the committed ones — what the interface opens — say exactly what the
script builds (a script changed without its document fails here: run the example, or write its documents()).
"""
import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "examples"
COMMITTED = sorted(ROOT.glob("[0-9][0-9]_*/*.loudpy.json"))


@pytest.mark.parametrize("example", sorted({p.parent.name for p in COMMITTED}))
def test_an_example_document_is_what_its_script_builds(example):
    import logging

    import matplotlib as mpl
    here = ROOT / example
    before = dict(mpl.rcParams), logging.getLogger("loudpy").level
    built = {d.name: d for d in runpy.run_path(str(here / "run.py"), run_name="example")["documents"]()}
    assert (dict(mpl.rcParams), logging.getLogger("loudpy").level) == before      # (read: nothing global changed)
    committed = sorted(here.glob("*.loudpy.json"))
    assert sorted(f"{name}.loudpy.json" for name in built) == [p.name for p in committed]
    for path in committed:
        doc = built[path.name.removesuffix(".loudpy.json")]
        assert doc.check() == [], path.name
        assert doc.to_dict(here) == json.loads(path.read_text()), f"{path.name} differs from what run.py builds"


def test_reading_an_example_sets_nothing_global():
    """Reading an example (its documents(): what the interface and the test above do) changes neither matplotlib's
    settings nor loudpy's verbosity for the rest of the program: run.py sets them only when run, in its __main__
    block — every example, also those whose documents need another example's result."""
    import ast
    for run in sorted(ROOT.glob("[0-9][0-9]_*/run.py")):
        top = {ast.unparse(n.value.func) for n in ast.parse(run.read_text()).body
               if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)}
        assert not top & {"lp.set_verbosity", "lp.plot.style.use"}, f"{run.parent.name}: {top}"


def test_the_2d_examples_ship_their_documents():
    """01–04 (no other example's result needed) ship theirs; 05–07 write theirs when run (their drivers are example
    01's result)."""
    assert {p.parent.name for p in COMMITTED} >= {"01_driver_modes", "02_driver_transient", "03_driver_in_baffle",
                                                  "04_tweeter"}
