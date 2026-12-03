"""
The suite in parallel (pytest -n, pytest-xdist: what tools/check.sh --full runs): a run in several processes keeps
what a run in one keeps — every verification record with its test's outcome, one annotation per failing test on
GitHub Actions — and its workers never share a scratch file. No test depends on the order they run in: --shuffle
SEED runs them in a random order, and a test that leaves the global state changed fails (tests/conftest.py).

The tests marked `inner` run only inside the pytest that test_a_parallel_run_keeps_every_record starts.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from support.verification import Recorder

INNER = os.environ.get("LOUDPY_INNER_RUN")              # the folder the inner run reports to
inner = pytest.mark.skipif(not INNER, reason="run by test_a_parallel_run_keeps_every_record, in its own pytest")
ROOT = Path(__file__).resolve().parents[1]


@inner
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_inner_records(verify, cache_dir, n):
    verify("Parallel runs", f"case {n}", "value", float(n), bound=10.0)
    (Path(INNER) / f"{n}.json").write_text(json.dumps({"worker": os.environ.get("PYTEST_XDIST_WORKER"),
                                                       "cache": str(cache_dir)}))
    assert n != 4, "the inner run's failing test"


def test_outcomes_known_before_their_records_are_kept():
    """The main process of a parallel run hears a test's outcome before it receives the records the test made
    (its worker sends them all at the end)."""
    rec = Recorder()
    rec.set_outcome("t::a", "passed")
    rec.set_outcome("t::b", "failed")
    worker = Recorder()
    worker.add("t::a", "area", "case", "q", 1.0, bound=(0.0, 2.0))
    worker.add("t::b", "area", "case", "q", 3.0, bound=2.0)
    rec.extend(worker.as_dicts())
    assert [(r.test, r.outcome, r.bound, r.kind) for r in rec.records] == [
        ("t::a", "passed", (0.0, 2.0), "range"), ("t::b", "failed", 2.0, "max")]


@pytest.mark.child_python
def test_a_parallel_run_keeps_every_record(tmp_path):
    """Four tests on two workers, the last one failing, as on GitHub Actions: the report holds the four records with
    their outcomes, the failure is annotated once (not once per process), each worker had its own cache folder."""
    pytest.importorskip("xdist")
    record = ROOT / "tests" / ".cache" / "verification.json"
    kept = record.read_bytes() if record.exists() else None          # (the inner run writes it: put back after)
    report = tmp_path / "report.rst"
    # (a run of its own: not a worker of the run this test may be in — xdist's variables left out)
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("PYTEST_XDIST")},
           "LOUDPY_INNER_RUN": str(tmp_path), "GITHUB_ACTIONS": "true"}
    try:
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2",
                              f"tests/{Path(__file__).name}::test_inner_records", "--verification-report",
                              str(report)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    finally:
        if kept is None:
            record.unlink(missing_ok=True)
        else:
            record.write_bytes(kept)
    assert "1 failed, 3 passed" in run.stdout, run.stdout + run.stderr
    assert run.stdout.count("::error file=") == 1, run.stdout
    text = report.read_text()
    assert "**4 measured quantities from 4 tests; 3 of the tests passed.**" in text, text
    assert "(test failed)" in text
    seen = [json.loads((tmp_path / f"{n}.json").read_text()) for n in range(1, 5)]
    workers = {s["worker"] for s in seen}
    assert None not in workers
    assert len({s["cache"] for s in seen}) == len(workers)
    assert all(Path(s["cache"]).name == s["worker"] for s in seen)


def test_the_order_is_shuffled_by_file_and_the_global_state_watched(monkeypatch):
    """--shuffle: one seed, one order; every test kept, each file's tests together (its module fixtures made once).
    The guard's state sees a module switch changed (a test leaving it so fails in its teardown)."""
    from conftest import _global_state, _shuffle
    from loudpy.plot import catalog

    class Item:
        def __init__(self, nodeid: str) -> None:
            self.nodeid = nodeid

    items = [Item(f"tests/test_{f}.py::test_{i}") for f in "abcd" for i in range(5)]
    first, again, other = list(items), list(items), list(items)
    _shuffle(first, 7)
    _shuffle(again, 7)
    _shuffle(other, 8)
    assert first == again and first not in (items, other)
    assert sorted(map(id, first)) == sorted(map(id, items))
    files = [x.nodeid.split("::")[0] for x in first]
    assert files == sorted(files, key=files.index), "a file's tests run together"
    before = _global_state()
    monkeypatch.setattr(catalog, "STRICT", [True])
    monkeypatch.setenv("LOUDPY_SOMETHING", "1")
    after = _global_state()
    assert {k for k in before if before[k] != after[k]} == {"plot.catalog.STRICT", "LOUDPY_ variables"}
