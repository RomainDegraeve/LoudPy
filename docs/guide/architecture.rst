Architecture
============

loudpy is organised in layers; dependencies only point down — no package imports a higher one, and no chain of
imports comes back to where it started (``tests/test_layers.py``) — and each layer is importable and testable on
its own.

.. code-block:: text

   workspace      a project folder: its document, its results, what is out of date
   document       lp.Document (the JSON simulation), schema blocks, loudpy.scripts (a model or scene as code)
   exports        lp.ExportSpec → lp.Table → a file format
   study · plot   Modes, FrequencyResponse, Transient, Sweep, Adaptive · PlotSpec, its quantities and views
   results        Results, Data, Field, places, quantities, tables, the HDF5 format, lp.load
   scene          lp.Scene (3D): cabinets, rooms, drivers, mounts, walls, airs
   physics        parts and contributions, the SystemBuilder, modal bases, the exterior (DtN), rooms, shells
   circuit        lp.Circuit: amplifier, filters, R L C, coils with their motors (MNA)
   model          lp.Model, its items, materials, damping, drives, motors, parameters
   geometry       geometry sources, selectors, 2D / 3D meshing, Mesh, Frame
   fem            elements, quadrature, assembly, adaptivity
   solvers        linear, eigen, time — matrices in, vectors out
   core           errors, checks, units, progress, atomic writes, hooks, logging

A lower layer that needs a higher one calls it by name through ``loudpy.hooks`` — ``res.plot()`` draws through
``loudpy.plot``, ``lp.Driver.from_modes`` reads its file through ``loudpy.results``, ``Model.to_script`` writes
through ``loudpy.scripts`` — so the conveniences stay where they are looked for, without a cycle.

Rules
-----

* ``model`` imports nothing numerical; ``solvers`` know nothing about physics (matrices in,
  vectors out); ``physics`` never reads a result file; ``plot`` and ``exports`` only read results.
* **Composition, not inheritance**: a study holds a model, a drive and solver options.
* **Explicit selectors**: regions and boundaries select mesh groups by token rules
  (:doc:`conventions`); orientation and clamped directions are parameters.
* **A registry of roles**: each region / boundary type declares what it contributes to the system
  (see below); a new physics is one new contribution.
* **Values everywhere**: materials, damping and drives are small immutable objects.
* **One result model** and one versioned file format (:doc:`file_format`).
* **Reproducible**: fixed ARPACK start vectors, deterministic meshing by default, mesh reuse by
  signature.

Systems: fields, terms and contributions
----------------------------------------

Every study solves a system declared on a ``loudpy.physics.builder.SystemBuilder``;
no study assembles blocks itself.

* **Fields** are the unknowns: structural displacement ``u``, air pressure ``p``, coil current ``I``,
  the auxiliaries of the exact radiation ``phi``, driver modal coordinates ``q`` and cavity modes ``a``
  in 3D scenes.
* **Terms** are blocks f(s)·B between two fields, with s = jω: B times s⁰, s¹ or s², or any function of
  s (the semi-inductance sⁿ Le, a cavity eliminated through its modes), and ``LowRank`` operator blocks
  that are dense on a boundary only and never assembled (the 3D half-space DtN).
* **Contributions**: each role (solid, air, fluid–structure, radiation, coil, …) adds its own terms, in
  the frequency form (forced responses) or the symmetric form (coupled modes). A new physics is one
  contribution and its role; nothing else changes.

The builder gives A(s) for a frequency sweep, the polynomial form (K, C, M) for eigenproblems (refused if
a term is not polynomial), and a ``BlockSolver`` that eliminates
small dense fields exactly and runs GMRES on the Schur complement of the large one with a preconditioner
— the scheme of the 3D scenes (driver and cavity modes eliminated, exterior FE air iterated).

Results and plots
-----------------

Results are evaluated into labelled data — :class:`Data <loudpy.Data>` (values over named
coordinates) and :class:`Field <loudpy.Field>` (values on a mesh) — that carry their quantity
(:mod:`loudpy.results.quantities`: one name, label, symbol, unit and colormap per quantity). A plot is
plain data (:class:`lp.plot.PlotSpec <loudpy.plot.PlotSpec>`) resolved on results by one pipeline; the
plots read only Data and Field, so every figure gets the same labels, units and colormaps, and every
evaluated quantity exports the same way (NumPy, pandas, CSV, MATLAB, VTU). Where to evaluate is a
selection (point, points, arc, line), like the datasets of commercial FE software.

The 3D toolkit (:mod:`loudpy.physics.modal`, :mod:`loudpy.physics.exterior`) is importable from its
modules but is not part of the top-level namespace.

Tests
-----

``python3 -m pytest`` runs the fast tests; ``python3 -m pytest --slow`` adds the 3D and long
cases. References were frozen from the original code before the refactor (``tests/reference``),
matched by node coordinates and, for mode shapes, by MAC; meshes are committed
(``tests/data/meshes``) because gmsh's multithreaded meshing is not bit-reproducible.

The checks of a change are one script, ``tools/check.sh`` (``pip install -e ".[all,dev]"``):

- ``tools/check.sh``: lint, types, the architecture tests and the ratchets (seconds) — what a commit must pass
  (the git pre-commit hook, ``tools/check.sh --install-hooks``);
- ``tools/check.sh --changed``: those, and the tests the changes can reach (pytest-testmon keeps the Python lines
  each test ran, ``.testmondata``). It cannot follow a change to a compiled kernel (Numba) or to a data file (meshes,
  references, materials, geometries): then every test runs. The tests that run loudpy in a child Python (marker
  ``child_python``) run each time;
- ``tools/check.sh --full``: those, the docs and the whole suite with ``--slow``, on a committed tree — it stamps
  the commit, and the pre-push hook refuses a commit without the stamp;
- ``tools/check.sh --land BRANCH``: fast-forwards the branch checked out to ``BRANCH`` only when its tip has the
  stamp — how a branch that is never pushed lands, under the same rule as a push.

A tree with the interface (``src/loudpy/ui``) is checked the same way: its lint and mypy counts may only go down
(``tests/test_ui_quality.py``; ``tools/check.sh`` hands it the mypy count it measured), and ``--full`` runs its
browser tests too (``--browser``: Playwright and its Chromium are needed).

The suites run in parallel (pytest-xdist): ``pytest -n 4 --dist loadfile`` runs each test file whole in one of
four processes, so a module fixture is computed once — except the long files of ``SPREAD`` (``tests/conftest.py``),
whose parametrized tests go one parameter per work unit (their module fixtures made on first use) (``CHECK_WORKERS`` sets the count for ``tools/check.sh``; on
8 GB, more than four workers swap). A parallel run keeps what a single process keeps: each worker has its own
scratch folder (``tests/.cache/gw0`` …), the workers hand their verification records to the main process, which
writes the record and the GitHub annotations once.

No test depends on the order the tests run in: every test must leave the global state as it found it (the working
folder, loudpy's module switches, the blocks registered in ``lp.schema``, numpy's error handling, ``LOUDPY_``
variables — an autouse guard in ``tests/conftest.py`` fails the test that changed them), and ``pytest --shuffle SEED``
runs the files, and the tests inside each file, in a random order (the same seed, the same order).

Python good practice is enforced by ruff's rules in ``pyproject.toml`` — bugbear (likely bugs, ``zip`` without
``strict=``), type annotations, simplifications and comprehensions, pathlib rather than ``os.path``, pylint's errors
and warnings, a broad ``except`` that must say why (``# noqa: BLE001  (reason)``), ruff's own rules — with the noise
left out on purpose (math names ``K``, ``M``, ``C``; Unicode symbols; ``dict(a=…)`` calls). mypy checks the kernel
with ``strict_equality`` and ``warn_unreachable``; a module whose functions are all annotated is checked with
``disallow_untyped_defs`` (the list in ``pyproject.toml`` only grows), and the public API's missing annotations are a
count that may only go down (``tests/test_typing.py``). ``tests/test_ratchets.py`` counts every finding: a rule not listed
there is at 0, a listed one (missing annotations, long lines …) may only go down — a commit that adds one fails, and
a count that drops must be lowered in the same commit. ``tools/lint_file.py FILE`` prints the findings of the rules at
0 on one file (what the agents' hook runs after each edit).

The full design notes and the migration history are in ``docs/ARCHITECTURE.md``.
