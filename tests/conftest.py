"""
Test harness of loudpy: regression tests (numbers frozen from the reference code, matched by node
coordinates and MAC), verification against analytical solutions (test_verification.py), and tests of
the model, results and plotting layers.

    pytest                        the fast tests (~10 s)
    pytest --slow                 all of them, with the 3D coupling (~30 s)
    pytest -m slow                only the slow ones
    pytest --browser tests/test_ui_browser.py      the interface in a real (headless) browser (needs Playwright
                                  and its Chromium: pip install playwright; playwright install chromium)
    pytest -n 4 --dist loadfile --slow
                                  the same, in 4 processes (pytest-xdist; each test file runs whole in one of them,
                                  its module fixtures computed once — the files of SPREAD by parameter): what
                                  tools/check.sh --full runs
    pytest --shuffle 7            the test files in a random order (seed 7), the tests in a random order inside
                                  each file (its module fixtures stay one): a test that needs another to run first
                                  fails; with the guard below (every test leaves the global state as it found it)
    pytest --update-reference     (re)write the reference files from the current code
    pytest --slow --verification-report docs/guide/verification_report.rst
                                  write the verification report from the numbers the tests measured

References live in tests/reference/<test name>.npz and are committed. Only update them on
purpose (a deliberate change of the numerics), never to make a failing test pass.
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = os.environ.get("PYTEST_XDIST_WORKER")      # "gw0", "gw1"… in a parallel run's worker (pytest -n), else None
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "loudpy_numba_cache"))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from support.reference import ReferenceStore  # noqa: E402
from support.verification import Recorder  # noqa: E402

RECORDER = Recorder()


def pytest_addoption(parser):
    parser.addoption("--update-reference", action="store_true", default=False,
                     help="write the reference files from the current code instead of comparing")
    parser.addoption("--slow", action="store_true", default=False,
                     help="also run the slow tests (3D coupling)")
    parser.addoption("--browser", action="store_true", default=False,
                     help="also run the browser tests (the interface in headless Chromium, Playwright)")
    parser.addoption("--shuffle", type=int, default=None, metavar="SEED",
                     help="run the test files, and the tests inside each, in a random order (this seed)")
    parser.addoption("--verification-report", default=None, metavar="PATH",
                     help="write the verification report (reStructuredText) from the measured numbers")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: longer cases (3D coupling); run with --slow or -m slow")
    config.addinivalue_line("markers", "browser: the interface driven in a headless browser; run with --browser")
    config.addinivalue_line("markers", "child_python: runs loudpy in a child Python, where pytest-testmon cannot see "
                            "what it runs: tools/check.sh --changed runs these tests every time")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--shuffle") is not None:
        _shuffle(items, config.getoption("--shuffle"))
    if not config.getoption("--browser"):
        skip_browser = pytest.mark.skip(reason="browser test: run with --browser")
        for item in items:
            if "browser" in item.keywords:
                item.add_marker(skip_browser)
    if config.getoption("--slow") or "slow" in (config.option.markexpr or ""):
        return
    skip = pytest.mark.skip(reason="slow test: run with --slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def _shuffle(items: list, seed: int) -> None:
    """The files in a random order, the tests of each file in a random order (in place; one seed: the same order)."""
    import random
    rng = random.Random(seed)
    files: dict = {}
    for item in items:
        files.setdefault(item.nodeid.split("::")[0], []).append(item)
    order = list(files)
    rng.shuffle(order)
    for name in order:
        rng.shuffle(files[name])
    items[:] = [item for name in order for item in files[name]]


def _global_state() -> dict:
    """What a test must leave as it found it: the working folder, loudpy's module switches (strict plotting, the
    lazy-reading threshold), the building blocks registered in lp.schema, numpy's error handling, LOUDPY_ variables."""
    import numpy as np

    from loudpy import schema
    from loudpy.plot import catalog
    from loudpy.results import schema as results_schema
    return {"working folder": Path.cwd(), "plot.catalog.STRICT": list(catalog.STRICT),
            "results.schema.LAZY_ELEMENTS": results_schema.LAZY_ELEMENTS,
            "schema blocks": sorted(schema._CATALOG) if schema._CATALOG is not None else None,
            "numpy error handling": np.geterr(),
            "LOUDPY_ variables": {k: v for k, v in os.environ.items() if k.startswith("LOUDPY_")}}


@pytest.fixture(autouse=True)
def _leaves_the_global_state():
    """A test that changes the global state and leaves it so makes the tests after it pass or fail by their order
    (monkeypatch, a context manager, or schema.unregister undo it)."""
    before = _global_state()
    yield
    after = _global_state()
    changed = [f"{k}: {before[k]!r} → {after[k]!r}" for k in before
               if before[k] != after[k] and not (k == "schema blocks" and before[k] is None)]
    assert not changed, "the test left the global state changed: " + "; ".join(changed)


@pytest.fixture(scope="session", autouse=True)
def _repo_root():
    """Run from the repository root: the example geometries use paths relative to it."""
    old = Path.cwd()
    os.chdir(ROOT)
    yield
    os.chdir(old)


MESH_DIR = ROOT / "tests" / "data" / "meshes"


def _mesh_digests() -> dict:
    import hashlib
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(MESH_DIR.glob("*.msh"))}


def pytest_sessionstart(session):
    # (a parallel run's main process checks the meshes: its session spans every worker's)
    session.config._mesh_digests = _mesh_digests() if MESH_DIR.exists() and not WORKER else {}


def pytest_sessionfinish(session, exitstatus):
    """A committed mesh rewritten by a test (its signature no longer matched) would silently change
    every regression number tied to it: fail the run instead. Also writes the verification record — once: a parallel
    run's workers hand their records to the main process (pytest_testnodedown), which writes them."""
    if WORKER:
        session.config.workeroutput["verification"] = RECORDER.as_dicts()
        return
    _write_verification(session)
    before = getattr(session.config, "_mesh_digests", {})
    changed = sorted(n for n, d in _mesh_digests().items() if n in before and before[n] != d) if before else []
    if changed:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print(f"\nERROR: committed meshes were rewritten during the tests: {changed}\n"
              f"(a model no longer matches the mesh signature). Restore them with "
              f"`git checkout tests/data/meshes` and fix the model or the signature.")


# Long test files whose parametrized tests a parallel run (--dist loadfile) spreads over its workers, one work unit per
# parameter (their module fixtures then computed where needed: make them lazy); every other test stays with its file.
SPREAD = ("tests/test_plot_contract.py",)


def work_unit(nodeid: str) -> str:
    """The work unit of a test in a parallel run: its file, or for a parametrized test of a SPREAD file, its file and
    parameter ("tests/test_plot_contract.py[modes]")."""
    file, _, rest = nodeid.partition("::")
    if file in SPREAD and rest.endswith("]") and "[" in rest:
        return f"{file}[{rest[rest.index('[') + 1:-1]}]"
    return file


@pytest.hookimpl(optionalhook=True)                 # (pytest-xdist's hook: absent when it is not installed)
def pytest_xdist_make_scheduler(config, log):
    """--dist loadfile with the SPREAD files split by parameter (work_unit); any other --dist: xdist's own."""
    if config.getvalue("dist") != "loadfile":
        return None
    from xdist.scheduler import LoadFileScheduling

    class Spread(LoadFileScheduling):
        def _split_scope(self, nodeid: str) -> str:
            return work_unit(nodeid)
    return Spread(config, log)


@pytest.hookimpl(optionalhook=True)                 # (pytest-xdist's hook: absent when it is not installed)
def pytest_testnodedown(node, error):
    """A parallel run's worker has finished: its verification records join the main process's. A worker that crashed
    sends none — its tests are reported failed, so the run fails anyway."""
    if error is None:
        RECORDER.extend(node.workeroutput["verification"])


@pytest.fixture(scope="session")
def mesh_dir():
    """
    Committed meshes (tests/data/meshes): fixed inputs, loaded instead of remeshed.

    gmsh meshes with several threads are not reproducible (the same .geo gives slightly
    different triangulations from run to run, ~1e-6 on the frequencies), so the regression
    numbers are tied to these files. They are written by the first run if missing; a run that
    rewrites one fails (pytest_sessionfinish).
    """
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    return MESH_DIR


@pytest.fixture(scope="session")
def cache_dir():
    """Scratch space for intermediate results (git-ignored); in a parallel run, one per worker (tests/.cache/gw0…):
    a file one worker writes (driver_modes.h5) is never read half-written, or rewritten, by another."""
    d = ROOT / "tests" / ".cache" / WORKER if WORKER else ROOT / "tests" / ".cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def reference(request):
    """ReferenceStore bound to this test: reference.check(key=array, ...)."""
    store = ReferenceStore(ROOT / "tests" / "reference", request.node.name,
                           update=request.config.getoption("--update-reference"))
    yield store
    store.finish()


@pytest.fixture
def verify(request):
    """verify(area, case, quantity, value, bound=None, kind="max", reference="", unit="", note=""): record a
    measured number for the verification report (support/verification.py)."""
    def record(*args, **kwargs):
        RECORDER.add(request.node.nodeid, *args, **kwargs)
    return record


def _write_verification(session):
    """The verification record of the run (tests/.cache/verification.json) and, on request, the report."""
    if not RECORDER.records:
        return
    RECORDER.save_json(ROOT / "tests" / ".cache" / "verification.json")
    out = session.config.getoption("--verification-report")
    if out:
        path = Path(out) if Path(out).is_absolute() else ROOT / out
        path.write_text(RECORDER.rst())


def pytest_runtest_logreport(report):
    """Keep each test's outcome for the verification report; on GitHub Actions, report each failing test as an
    annotation (readable without the job log) — once: in a parallel run the main process writes it (it receives
    every worker's reports)."""
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        RECORDER.set_outcome(report.nodeid, report.outcome)
    if WORKER or os.environ.get("GITHUB_ACTIONS") != "true" or not report.failed:
        return
    path, line, _ = report.location
    text = "\n".join(str(report.longrepr).splitlines()[-25:])
    text = text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    sys.__stdout__.write(f"\n::error file={path},line={(line or 0) + 1},title={report.nodeid}::{text}\n")
    sys.__stdout__.flush()
