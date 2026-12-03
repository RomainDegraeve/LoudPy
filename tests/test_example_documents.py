"""
The examples' simulation documents (REVIEW-2026-12-01 S3): every example ships <name>.loudpy.json next to its run.py
(one per model) and runs its studies from it; the committed ones — what the interface opens — say exactly what the
script builds (a script changed without its document fails here: run the example, or write its documents()). An
example whose drivers are another example's modes (05–07) names them as that example's newest result
(lp.NewestResult), never a stamped file: its document stays the same when that example runs again; it is checked
where those results are (they are not committed: run 01 and 04 first), said as skipped elsewhere.
"""
import json
import re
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
    needs = [n for p in sorted(here.glob("*.loudpy.json")) for n in _results_read(json.loads(p.read_text()), here)
             if not n[2]]
    if needs:
        pytest.skip(f"{example} reads the newest {', '.join(f'{s!r} of {f}' for f, s, _ in needs)}: not here (run "
                    "those examples first)")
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


def _results_read(node, here: Path) -> list[tuple[str, str, bool]]:
    """(folder, study, found) of each other simulation's result a document reads (lp.NewestResult nodes)."""
    from loudpy.results.files import results_of
    if isinstance(node, list):
        return [r for x in node for r in _results_read(x, here)]
    if not isinstance(node, dict):
        return []
    if node.get("type") == "NewestResult":
        p = node["params"]
        return [(p["folder"], p["study"], bool(results_of(here / p["folder"], p["study"])))]
    return [r for v in node.values() for r in _results_read(v, here)]


def test_every_example_ships_its_documents():
    """Every example folder holds at least one committed document (what the interface opens: the Finder shows it),
    and none names a stamped result file (a driver's modes are another example's newest result: lp.NewestResult)."""
    examples = sorted(p.name for p in ROOT.glob("[0-9][0-9]_*") if (p / "run.py").is_file())
    assert examples and [e for e in examples if not list((ROOT / e).glob("*.loudpy.json"))] == []
    stamped = [p.name for p in COMMITTED if re.search(r"_\d{8}_\d{6}\.h5", p.read_text())]
    assert stamped == [], f"a stamped result file named in {stamped}: name the newest result (lp.NewestResult)"
    reads = {p.parent.name: _results_read(json.loads(p.read_text()), p.parent) for p in COMMITTED}
    assert {e for e, r in reads.items() if r} >= {"05_two_way_sphere", "06_two_way_room", "07_vented_box_shells"}
