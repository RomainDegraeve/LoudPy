# Changelog

All notable changes to loudpy. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/) (0.x: the API may still change between minor versions).

## [Unreleased]

- **Fixed: a process that had used gmsh died at its next write to a closed pipe or socket** (exit 141, no message:
  the interface whose page went away, in the middle of a report). gmsh's initialize sets the broken-pipe signal back
  to its default and keeps it so; `loudpy.geometry.gmsh_session.start_gmsh` — now the one place gmsh is started —
  puts it back to ignored, so the write raises BrokenPipeError as Python means it to.
- **A simulation's report.** `lp.report(doc_or_folder, path=None, frames=30, dpi=150)` writes one self-contained HTML
  file (`<folder>/exports/<name>_report.html`) from the document and each study's newest result: the key numbers
  (first mode of each order, impedance peak and minimum, mass), the model (the 2D section drawn: parts, boundaries,
  whole domain; parts, materials as used with their sources, boundaries, meshes per band), the drive, the studies
  (settings, result, computation time), the modes, and every kept plot — once, or at each stop of its sliders (the
  first modes, the 1/3-octave frequencies; a curve at an instant: its phase too, every 30°). Vector figures (SVG,
  cut to what they draw, a slider's frames alike; compressed, unpacked by the page), printable. `loudpy.reporting`: `newest_results`, `kept_plots`, `result_of`,
  `stops`, `masses`, `solve_seconds`.
- **A half polar's title just above the half it draws** (matplotlib centres half a circle in the square of its axes:
  the title stood above an empty quarter of it), a title the style names too.
- **The computation time with every result.** Each study's solve records `meta["solve_seconds"]` (its wall time, with
  the meshes a remeshed sweep makes) and `meta["solved_at"]` (when it started), saved in the file
  (`loudpy.study.base.timed`).
- **A curve at an instant keeps its range.** A curve shown with `"show": "instant"` is drawn between ± its largest
  modulus at every phase (`loudpy.plot.draw.instant_span`): played (a phase slider, an animation), the curve moves,
  not its axis. A range set (`ymin`, `ymax`), a log scale or a normalized curve keep their own.
- **A pressure-and-structure field drawn whole in a small domain.** A p+u drawn in 2D is still framed on the
  structure (twice its size around it: in a room, the driver), but never beyond its air: a domain smaller than that
  frame (a tweeter in a 10 cm half-space) fills the picture instead of sitting in an empty band.
- **A PDF of a plot at every value of a control.** `PlotSpec.pages(res, dim, path, per_page=1, every=None)`: each
  mode, frequency, time step or run (the phase: a page every 15°) drawn in turn, one a page or several in a grid
  (4: 2 × 2, 6: 3 × 2), each titled where it stands (`Resolved.heading`: a mode's frequency and order) — many mode
  shapes, fields, maps or polars in one document. A title says where it stands once (`Resolved.heading` leaves out
  what the title says already: a field's "mode 0 (93.2 Hz, m = 0)") and is wrapped to its column, broken between its
  parts.
- **Faster choices on large results.** A 2D result's named places are kept (`loudpy.plot.where.places`: a few hundred
  ms each time, asked by every choice); `ResultCache` and `MISSING` moved to `loudpy.plot.cache` (still importable
  from `loudpy.plot.catalog`).
- **A plot's kind kept through its choices.** `lp.plot.spec.options(res, spec, keep_view=True)` offers only the
  choices under which the spec's view still applies (a polar: the arc and quantities at places; a Bode plot: complex
  values over f — no SPL, no magnitude, no impulse response); `views_of(res, spec)` tells a spec's views without
  interpolating a field (its place's dimensions — new `Selection.along` —, the axis after its transform, the
  component; options() evaluates, seconds on large results) and `fit_view(res, spec)` moves a spec where its view
  applies (component, then transform, then kind of place). `Quantity.level`: values in dB (the SPL), real.
  `every_spec` lists a Bode or Nyquist plot once (not once per show: they draw their own parts).
- **A curve along a line: its parts, its direction and its title.** `lp.On` on a boundary keeps the parts the line
  runs over (`meta["parts_along"]`: `[s_start, s_end, name]` a run, named by the model's region item, from
  `loudpy.results.places.parts_along`); its curve draws dotted lines where the part changes and the names on top
  (`loudpy.plot.draw.part_marks`, matplotlib and the interface). Each piece of the line now starts at its end
  nearest the axis (it started at whichever end the edges were stored from). `Resolved.heading()`: the title with
  where its sliders stand; a mode slider on data at places is said like a field's ("684.2 Hz, m = 1": its
  frequency and azimuthal order — it said the mode's number).
- **Fixed: a label shown without its TeX kept a thin space as a comma.** `lp.plot.style.plain_label` (the text of
  VTK colour bars and HTML) turned a real part's symbol `$\mathrm{Re}\,u$` into "Re,u"; TeX's spaces (`\,` `\;`
  `\:` `\quad` …) are spaces now ("Re u").
- **The phase of an instant in 1° steps, and frames without resolving again.** The phase control of a field or curve
  drawn at one instant (`show="instant"`) has 360 values (it had 24, every 15°); a movie of it still takes a frame
  every 15° (`Control.every`, used by `PlotSpec.animate`). `Resolved.frames()` (new `loudpy.plot.frames`) keeps the
  drawing's complex amplitudes once and gives the points and values of any phase as cos φ · Re x − sin φ · Im x — the
  spec resolved at that phase, in a colour range kept over the period — so a player shows several frames a second
  (each frame re-read the result, rebuilt the grid and rescaled its colours, so a standing pattern looked still).
  `Resolved.deformation()`: the deformation as complex offsets (`deformed_points` is built on it).
- **A p+u's structure has its own colours.** Style options `structure_component`, `structure_show` (`instant`: the
  phase control moves the structure and its colours whatever the pressure shows), `structure_cmap`,
  `structure_colorbar`; `Resolved.structure_shown()` / `structure_frames()`. It was always the modulus |u| in
  viridis, without a colour bar.
- **The structure revolved in 3D is coloured as asked and drawn with its outline.** `view3d.revolved_layers` (used by
  `revolved_view` and the interface) colours it by the component (r, z, theta, the magnitude; `vector`: arrows) and
  show (modulus, real, imaginary, phase, dB, instant), in a range kept over the period; it draws a circle at each
  corner of the section and where two parts meet, and the outline of the cut faces. It was always |u| / |u|max (the
  colour rescaled at each phase, so an instant looked still), with no edges. `results.surfaces.revolved` keeps the
  revolved displacement as complex amplitudes; `revolve` is built on it (unchanged).

- **A study's `output=` field offers only `lp.Output`, its `remesh=` only `lp.PerWavelength`.** Both blocks were in
  one schema section (`study_options`), so a form's Output field offered PerWavelength (and Remesh offered Output):
  chosen, the run raised "output= takes an lp.Output, got PerWavelength". The sections are now `study_output` and
  `study_remesh`; a document holding the wrong type is refused by `lp.schema.check` with the field named.
- **A boundary picked near a point (`lp.Near`) is the curve as drawn, whatever the mesh size.** Its chain of mesh
  edges also ends at the geometry's vertices (the ends of its curves), not only at turns over 30°, junctions and
  changes of the adjacent domains: on a fine mesh a chain went on along curves joined smoothly (a tweeter's spider
  clamp at 0.2 mm took the whole spider face, 120 edges from r = 13.2 to 33 mm, and the coil rang at 3.7 kHz).
- **`model.selection(errors=[…])`: each wrong item says its own problem.** It selects nothing ([]) and its
  SelectionError goes in the list; the other items are still read (an interface's tables showed every row empty
  when one item was wrong). Without the list it raises as before.
- **`lp.InBaffle.at_rim(driver, edge=(r, z))`: the baffle on a flat edge chosen by hand** — the one drawn nearest
  that point, from the inner end of the flat edges joined to it; an edge that is not flat is refused.
- **`lp.InBaffle.at_rim(driver, …)`: the baffle on the driver's rim, found in the drawing.** Its front face on the
  flat lower edge of the part reaching farthest from the axis (a surround's clamped flange), from that edge's inner
  end (`loudpy.geometry.air2d.rim_seat`; a rim without a flat lower edge meets it at its outer side's lowest corner).
  The interface's default baffle took the part's lowest point and 95 % of its radius: on a tweeter whose surround
  dips below its flange (−0.38 mm, the flange at +1 mm from r = 40 to 45 mm) that left a gap under the flange, and
  meshing failed ("the front and rear air are joined"); that message now names `at_rim`.
- **Fix: a `.geo` that merges a STEP is read in metres in every process.** It came in millimetres in a new process
  (a compute's) but in metres in one that had read a STEP before (the interface: OpenCASCADE keeps a unit state
  across reads), so the regions clicked in the interface (`lp.Near`, in metres) all fell outside every surface and
  onto the nearest one — "surface 2 is selected by both 'solid3' and 'solid4'" at meshing — and a model selected by
  names would have been meshed in millimetres. A `.geo` is now opened like a CAD file, with gmsh's target unit set to
  metres (tests/test_geometry_sources.py reads it in a new process, before and after a STEP).
- **Every example ships its simulation document; a driver's modes named as another simulation's newest result.**
  `lp.NewestResult(folder, study)`: the newest result of a study in a simulation folder, found each time it is read
  (the file `lp.load(folder, study=…)` reads). `lp.Driver.from_modes(lp.NewestResult("../01_driver_modes", "modes"),
  …)` reads it now and keeps the file read in its source; a document names the study (its folder relative to the
  document's, a `NewestResult` node where the file path goes), not the stamped file, so it stays the same when that
  simulation runs again, and its fingerprint follows the file read (results made with older modes are no longer
  current); scripts write it too. Examples 05, 06 and 07 now ship their `.loudpy.json` (07: two) like 01–04 — their
  drivers are examples 01 and 04's newest modes (run those first); tests/test_example_documents.py checks every
  example ships one and none names a stamped file.
- **Fix: a balloon plays into an animation.** `PlotSpec.animate` drew every view but the polar on flat axes, so a
  balloon (drawn on 3D axes) stopped with a ValueError (GIF: an IndexError). The axes a resolved plot is drawn on are
  now said by `Resolved.projection` ("polar", "3d", or None), which the animation and the interface's figure export
  read (found by the interface's form crawler, tests/test_ui_crawl.py).
- **Tests: none depends on the order they run in (H4).** Every test must leave the global state as it found it — the
  working folder, loudpy's module switches (strict plotting, the lazy-reading threshold), the blocks registered in
  `lp.schema`, numpy's error handling, `LOUDPY_` variables: an autouse guard in `tests/conftest.py` fails the test
  that changed them; `pytest --shuffle SEED` runs the files, and the tests inside each file, in a random order.
- **3D scene views played over frequency: 15× faster a frame, a third less memory (V4).** A frame of a scene's 3D
  view read every driver's modes from the file again, evaluated each driver's motion three times (by an einsum
  that loops over modes × nodes × angles), rebuilt the outline of the cut (a line per dash) and the scene's bounds,
  and — in a room — converted the room's mode shapes ψ (79 152 × 407 in example 06) to float64 and to complex at
  each field it drew, twice a frame: 4.4 s and 1.28 GB peak a frame for example 06 (the interface froze while it
  played). Now a result keeps what does not change with the frequency (the drivers' modes, the mode shapes as
  stored, the bounds, the outline as one line set, the cabinet's corners), each driver's motion is evaluated once
  (`results.surfaces.driver_motion` / `motion_surface`, by matrix products), and a field of modes is summed by
  blocks of rows (`results.scene.combined`): 0.3 s and 0.86 GB a frame, the same picture.
- **3D scene views: the pressure and the displacement together, or either alone (V2).** The scene in layers (PlotSpec
  view "view3d") takes the style `layers`: "pressure and displacement" (as before), "pressure" (the air's SPL; the
  drivers grey at rest, the walls not coloured) or "displacement" (the drivers and elastic walls deformed and
  coloured, the air's cut and surfaces left out, its edges kept); `scene_view_one(..., pressure=, displacement=)`.
- **Fix: a saved model's script runs again when a selector is long.** A long `on=(a | b | …)` was wrapped as
  `on=(\n a | b …,\n)` — a tuple: the script stopped with a TypeError (seen on a 2D tweeter with eight `lp.Near`
  joined). An expression in brackets and a subscript are wrapped without a trailing comma (loudpy.codefmt;
  tests/test_codefmt.py).
- **Fix: the multishift modes no longer stall on a part with Rayleigh damping.** A part with Rayleigh damping βK has
  overdamped eigenvalues that pile at |s| = 1/β (a tweeter's rubber surround, β = 2.2e-5 s: 7.3 kHz); a shift whose
  wanted set reaches the pile never converges — the first shift of such a model ran for hours, in every version. A
  shift now stops after 30 ARPACK restarts and keeps the eigenvalues that converged (the nearest ones); each shift
  reaches as far as its farthest eigenvalue, and a shift whose stretch of the band is already reached is not solved
  again. Said: one ConvergenceWarning for the shifts that stopped short, one naming the parts whose eigenvalues pile
  and where, one per part of the band no shift reached (`res.meta["shift_problems"]`: "20 Hz: 27 of 40 eigenvalues,
  to 40 Hz", "1956–4000 Hz: no shift reached"). The tweeter: 38 s for its 10 modes to 20 kHz, the same as a dense
  solve. `solvers.eigen.multishift(..., band=)` returns `(s, phi, problems)`; `solve_gep` / `solve_qep` take
  `maxiter` and `partial`; `lp.study.modes.piles(parts)`.
- **Development: types where they matter, the interface checked like the kernel, a faster full check.** The public
  API (lp.*: functions, classes' constructors, public methods and properties) is fully annotated — 741 annotations
  were missing, now 0, and tests/test_typing.py keeps it so; every kernel module whose functions are all
  annotated is checked by mypy with `disallow_untyped_defs` (the list in pyproject.toml only grows: a module that
  becomes typed must join it). Return types added across the kernel (`-> None`, dunder methods): 45 type errors the
  newly checked bodies showed, fixed — a scene's meshing reads its settings through one check
  (`scene._given`), `GeometrySource.file` (a builder function has none), the cavity's modes arrays empty until
  solved, `Results.save(path)` returns a Path. lp.Sweep tells a frequency response by its class, not its name.
  `tools/check.sh` on a tree with the interface: its counts held by its own ratchets, `--full` runs its browser
  tests; `tools/check.sh --land BRANCH` fast-forwards to a branch whose tip passed `--full` (a branch never pushed).
  The parallel suite spreads tests/test_plot_contract.py by parameter over the workers (conftest.SPREAD; its results
  made on first use), the rest stays one file per worker. Typing the API showed a few answers that were
  wrong in kind, now right: `lp.plot.line([])` gives empty axes (was None); a scene's `dtn()` before meshing says
  so (StateError; was an AttributeError on None); `lp.PerWavelength` with a builder geometry and no folder says it
  needs one (ModelError; was a TypeError); `lp.load` is typed `Results | SweepResults`. Modules now checked strictly
  too: loudpy.model.motors, loudpy.progress, loudpy.results.sweep, loudpy.signals.
- **Fix: no silent wrong answers, part 2.** A multishift shift whose Lanczos stalls is said (the fix above). A part
  with `lp.Rayleigh()` whose material has only a loss factor gets
  α, β fitted to η at 100 Hz and 1 kHz — now said by a warning (η at 20 Hz and 10 kHz) and kept in the model's
  description (`rayleigh_fitted_to`). `lp.Modes(scene, physics="acoustic")` gives the rigid-wall modes of the scene's
  air (a block per cavity / room, each mode's pressure "p" on its mesh) — the coupled modes ran instead, without a
  word; `physics="structure"` on a scene is refused (its default is now "coupled", a model's stays "structure")
  (tests/test_no_silent_answers.py).
- **Development: Python good practice enforced.** ruff's rules in `pyproject.toml` now cover bugbear, type annotations, unused arguments, simplifications and comprehensions, pathlib, pylint (errors, warnings), a broad `except` without its reason, private members of other objects, print in the library, ruff's own rules; mypy adds `strict_equality` and `warn_unreachable`. `tests/test_ratchets.py` counts every finding — a rule not listed is at 0, a listed one may only go down — and `tools/lint_file.py` lints one edited file with the rules at 0. Fixed on the way: `os.path` and `open()` replaced by pathlib, `itertools.pairwise`, unused loop variables, unused `noqa`, reachability (`Results.model` typed `ModelDescription | None`; `lp.schema.check` takes any value).
- **Development: the suite in parallel, and the tests a change reaches.** `tools/check.sh --full` runs the suite in four processes (pytest-xdist, each test file whole in one; `CHECK_WORKERS` to change; the CI on every core); `tools/check.sh --changed` runs the tests the changes can reach (pytest-testmon; every test when a compiled kernel or a data file changed; the `child_python` tests each time). A parallel run keeps every verification record (the workers hand theirs to the main process — with two workers, half of them were lost) and annotates a failure once; each worker has its own scratch folder. `dev` extra: pytest-xdist, pytest-testmon (tests/test_parallel_runs.py).
- **Fix: a false "growing in time" warning on every model with a loss factor and Rayleigh damping together.** The partners of such modes, below the real axis, may have Re s > 0; the modes' filter counted them as growing eigenvalues and told to check the signs of M, C and K (18 on the test speaker below 3 kHz; no mode grew). Growth is now said above the real axis or on it only; the partners are left with the lower half-plane as before (tests/test_modal_superposition.py).
- **Exact modal superposition for any damping: `lp.Modes(model).solve(partners=True)`.** Every eigenpair of the band — each mode, its partner, a real s once — normalised φᵀ(2sM + C)φ = 1, each row with s, half, its partner's row and its coil force φᵀF (1 N on the coil, loudpy's own load; 0 for m ≥ 1): Σ φφᵀ/(jω − s_k) is the forced response for Rayleigh damping, a loss factor, both, or none (tests/test_modal_superposition.py: 0.1–1 % below 2 kHz against lp.FrequencyResponse). The partner is the conjugate with Rayleigh damping, (−s, jφ) without C, and solved with both (shifts at −jω: about twice the time). Every export of the modes has the same rows with s, half, partner and the coil force, and its header says the normalisation of the shapes (every modes export) and that every eigenpair is in; `ModeResults.table()` too; a scene reads the modes alone. `solvers.eigen.with_partners`, `solve_qep(half=−1)`, `multishift(half=−1)`.
- **Fix: a driver damped by a loss factor only, or not at all, entered a scene √(2ω) too strong.** Its modes are stored with φᵀMφ = 1, but a scene read every driver's modes file as φᵀ(2sM + C)φ = 1 (the Rayleigh case): its shapes came out ×38 to ×90 too large on the test speaker's first modes (modal mass 2ω instead of 1). The structure's modes now say their normalisation (block meta "normalisation") and `DriverModes.from_results` follows it; a file written before is read as before, with a warning saying so. Drivers with Rayleigh damping (the material library's default) or Rayleigh + loss factor were right.
- **One plotting system, part 1.** The mode table, the Thiele–Small parameters and the probes' signals are plottable
  quantities ("mode table", "thiele-small", "probe signal": tables of numbers, kept and exported like any plot), with
  ready-made plots, and "Structure revolved (3D)"; a quantity may name its own view (Quantity.view). The plot
  contract runs strict (`loudpy.plot.catalog.strict()`: an error while offering or evaluating a choice is raised —
  it left the choice out without a word) and checks the quantities each kind of result offers; it found two: the
  spectrum of a quantity on a line (time × points × components) failed (its window was shaped for one or two
  dimensions), and the Thiele–Small parameters were offered where their fit cannot be made. `lp.plot`'s data layer
  (PlotSpec, its catalog and places, presets, options) loads without matplotlib; the drawing is imported on first
  use (`lp.plot.directivity` lives in loudpy.plot.curves).
- Values with their unit as read in plot controls and titles (`loudpy.results.quantities.pretty`: 14.71 kHz, 250 µs).
- **Honest "out of date" marks.** The meshes of lp.InBaffle / lp.FreeAir no longer hash their module's source (a
  comment or a typing note made every mesh and every result on it stale): an explicit `air2d.DRAWING` version, and a
  test that fails when the drawing changes without it (tests/data/air2d_drawing.json). A result made by a study the
  simulation does not have is "orphan" (said as such), no longer "out of date". One code digest for 2D geometry
  builders and 3D cabinet builders (`geometry.sources.code_digest`: closure values, defaults, module constants, a
  partial's arguments). One folder layout: the examples write `results/<example>/`, `meshes/`, `plots/`, `exports/`
  — the interface's — and the docs say so (`Results/Files`, `Results/Figures` were a second spelling, one folder on
  macOS and two on Linux).
- **Exports, part 3: ParaView, presets, one export path.** PVD (a .vtu per entry and mesh, written one entry at a
  time) and VTKHDF (one file per mesh) are formats like the others (results.formats.mesh: fields on their meshes,
  every entry a time step, read back by lp.read_table); `Mesh.grid()` gives a mesh as linear VTK cells (exports,
  Field.to_pyvista, views). `lp.exports.presets(res)`: a frequency response (FRD), an impedance (ZMA), a directivity
  table, a mode table, every mode shape (ParaView), the whole result; `lp.exports.whole(res, format)`; an item
  `{"quantity": "entries"}` (each entry's keys alone: a mode table, a sweep's runs). `res.export(path)` writes every
  field at every entry through it (.mat / .npz: the entries, each mesh's nodes and coordinates, each component —
  no longer a struct per block; .pvd; .vtkhdf; .nc; .h5: res.save); every export's header says the result, its kind
  and study. The old export code is gone (results/export.py; plot.spec DATA_FILES, FIELD_FILES, SERIES_FILES,
  VALUES, ENTRIES, field_table): `lp.plot.export_spec` and `save_plots` write ExportSpecs (a plot kept with "export"
  is read as one; its former format names map to these).
- **No silent answers, part 2 (numbers).** Each fix has a test that failed before it (tests/test_no_silent_answers.py):
  a 3D vector field's components are x, y, z on every path (component "z" read u_y on a part or at a point, "x"
  raised; one helper names the components, 2D r, z, theta); a scene's exterior air uses the scene's speed of sound
  (its DtN was sized for 343 m/s: an air at another temperature failed near a band's top); a cached cavity basis is
  solved again when asked to a higher f_max (it was reused, shorter, and the band check passed), a cache solved
  further is cut to the f_max asked (the same numbers whatever was cached); lp.Modes on a scene above its cavity or
  wall basis is refused (it gave modes on a truncated basis); the acoustic modes are every mode of the band
  (n_modes: the first count looked for; a ConvergenceWarning when the band holds more than can be looked for); the
  spectrum's mean (and Nyquist bin) is no longer doubled; lp.Parameters(P=…, h=…) survive a document (the keys were
  read as tags); a coil drives along one direction ("rz" refused); the transient drives every coil edge (the first
  only) and starts consistently (M a₀ = F(0) when the signal does not start at zero); two scenes made from one
  driver list no longer move each other's drivers; a cabinet builder's closure values and defaults are in its
  mesh signature (make(0.3) and make(0.5) shared one mesh). Meshes and cavity caches are written whole or not at
  all (loudpy.atomic).
- **No silent answers, part 2 (files and inputs).** Result files are written whole then renamed (saving results over
  the file they were read from emptied their lazy fields); an interrupted run's file says so (`complete`, each
  block's `n_done`; `lp.load` warns that the rows after those are zeros; `schema.info` gives `complete`); result
  format 3.1 with `min_reader`, a newer format refused with what it needs (it was read as format 1); a result file
  that cannot be read is said when the results of a study are listed. Scene settings (cavity, walls, open air, room)
  and circuit values (R, L, C, R_out) are checked when given: out of range refused with the range (R = 0 raised a
  bare ZeroDivisionError), bands backwards or with a gap or an overlap refused (they failed deep in the solve). A
  first-order air mesh is refused (it was read as TET10), and an open air without its outer "dtn" surface (it was a
  rigid wall without a word).
- **Exports: any data, one file or several (lp.ExportSpec).** An export as plain data: items (quantities or FE
  fields) × places (any place, several parts, clicked curves) × entries (every one, a list, a range, the modes of one
  order, a sweep's runs; computed entries only, never interpolated), its values (as shown, re/im, abs/phase, dB/phase,
  complex), its layout (a row per entry and point, a row per point, a row per entry), what it includes, its format
  and file name, split into a file per place, entry or item. `lp.exports.options(res, spec)` gives the choices that
  work and why the others do not, `preview` the first rows; `every_export(res)` is what the tests write and read back
  on every kind of result. Documents keep exports (their generated scripts write them after each solve); an export
  kept before (a PlotSpec with "export") is read as one.
- **lp.Table and its formats.** What every table export writes — entries, a sheet per place and point set, columns
  read one entry at a time — in CSV, TSV, MAT, NumPy, HDF5 (any size) or netCDF, each format saying what it can
  take; `lp.read_table(path)` reads it back. FRD (f, SPL, phase) and ZMA (f, |Z|, phase) for crossover tools: a
  format may fix its values and layout (`Format.values`, `Format.fit`). An SPL written with its complex values is
  written from its pressure (dB and phase: the SPL and its phase). `Data.to_csv` / `to_mat`, a field's CSV, curves and rows (mode tables)
  go through it: the same rows, column names such as `u_z [m] re s=0.012` (the part before the point), a field's CSV
  with each node's tag and units, curves and rows with the same header as every other table.
- Plots: a vector on a plane (no map) gets the first view that applies instead of an error; a 2D model's driver
  quantities (its impedance) are offered without a place (every_spec yields them); exports evaluate data as a table.
- **Several parts as one place, clicked curves, the model's names.** `lp.On([a, b])`: the union of boundaries (or of
  regions), in 2D and in a 3D scene (air surfaces, room walls, parts of one driver). `lp.On(name, curves={name:
  segments})`: a curve no item names (clicked), the cell edges on it, on every band's mesh; `groups=` for domains.
  A model's region items are places by their names ("cone" for "surface_4": the selector read back from the result
  file, parsed and never run). A scene's drivers keep their coupled faces, "<driver> wet rear" and "<driver> wet
  front". `lp.plot.where.parts_at(res, field, point)`: the parts at a clicked point, nearest first.
- **Exports: the values and the coordinates asked.** An export's `"values"`: as shown, real and imaginary parts,
  modulus and phase, dB and phase (CSV, text, MAT); each point's coordinates written (on each row in the "rows"
  layout, in header lines above the columns otherwise); a field at every frequency, mode or time in one CSV ("CSV
  (one file)", rows or columns: a mode's f, ζ, Q and order m with it).
- **Any part of any study, plotted and exported.** A sweep meshed per frequency band is read node by node on a part
  (each band at the first band's nodes; it was refused); a scene in a room offers its walls ("room walls", "room
  floor" …: the pressure from the room's modes, the walls kept with the results); a scene keeps its drivers' parts
  ("woofer dustcap", "woofer coil" …: their displacement, velocity, acceleration over frequency and over the scene's
  modes, with each mode's f, ζ, Q); the modes of a scene's walls are read on the walls or a panel. The parts offered
  are the ones on every band's mesh. A 3D vector field's components are x, y, z (they were refused); a cut through
  the field of a scene's modes no longer fails. Checked on every example's results: 0 failures.
- **The scene in layers for every configuration.** In a room: the room's walls seen from inside (those between the
  camera and the scene hidden, whichever way the view turns; each wall shaded), its corners as lines, the cameras
  framing the room, the cabinet's faces apart from the room's even when it stands on the floor; elastic walls cut
  by the plane like the air, the inside seen.
- **lp.Selection: named curves for the results.** A boundary item that keeps its curves with the results (a place
  for plots and exports, `lp.On(name)`) and adds no physics — commercial FE software's named selections. A
  fluid–structure item in a model without air is said to couple nothing (`model.check()`); examples 01 and 02 name
  the woofer's front face with `lp.Selection` (it showed as a front-only coupling). The interface lists selections
  under Geometry ▸ Selections.
- A scene's field plot offers "p+u": the pressure with the drivers and the elastic walls moving (the scene in layers).

- **Exports of exactly what is chosen (phase C4).** An export spec's `"layout": "rows"` writes one row per entry and
  point with its coordinates (CSV, text); with modes, each mode's frequency, damping ratio and Q = 1/(2ζ) are written
  beside its values (CSV columns, MAT variables). A scene's walls: "wall displacement" (RMS normal displacement
  against frequency) on the walls or one panel. Physics no longer reads result files
  (`DriverModes.from_results`; `loudpy.results.files.driver_modes(path, orders, f_max)` reads them).

- **Layers checked (phase C5).** `tests/test_layers.py` computes the packages' import graph (in-function imports
  too, annotation-only ones left out) and fails on any new cycle; the cycles left are listed there with the
  responsibility that makes each (to move). Three are gone: the coil models (Semi, Leach, LR2, Wright) live in
  `loudpy.model.motors` (a drive's description; `loudpy.circuit` re-exports them), plain-data conversion is
  `loudpy.model.parameters.plain` (`schema.to_value` builds on it), plotting no longer imports the scene class.

- **A scene in layers as a plot (phase C4).** PlotSpec view `"view3d"` on a scene's pressure (kept with the
  results): the SPL on a cut through the air (`cut`: through the first driver, across x, y or z at `cut_at`, none)
  and on the air's surfaces (`surfaces`), the drivers deformed, the elastic walls deformed and coloured by their
  normal displacement (`walls`) — `lp.plot.scene3d.layered_view`, one View3D for the interface, the figures and the
  exports; the ready-made plot "3D view: a cut, the surfaces, the drivers and walls".

- **Places on a part in 3D (phase C4).** `lp.On` in a scene: a named surface of the air's FE mesh ("walls",
  "ground", "openings", a driver's wet faces) or a driver by its name — the pressure at the surface's nodes or
  reduced over its area (mean, integral, max); the nodes' coordinates in `Data.meta["positions"]`;
  `Data.to_csv(path, layout="rows")` writes one row per entry and node with x, y, z (r, z in 2D). The plot catalog
  offers them as places ("on").
- **A scene's parts as plot quantities (phase C4).** "coil current", "coil excursion" and "impedance" of a driver,
  "volume velocity" of the drivers, the walls or a panel — each on a part (`{"kind": "on", "name": "woofer"}`; none
  named: the first); ready-made plots Coil excursion, Coil current, Volume velocity; the interface's special views
  of these go.

- **How a study is solved, in words (phase C3).** `lp.how_solved(study, f_max=…)`: rows saying the unknowns and
  their elements, each modal basis and whether it reaches the top frequency, the air meshes per band and their bound,
  the sizes on parts, how the drive reaches the coil and the solver — read from the study and its model or scene,
  nothing meshed or solved (the interface's "How it is solved" node).
- `lp.Coil` belongs to the couplings (the Lorentz force between a circuit and the structure: `facts.physics =
  "coupling"`), with the fluid–structure items; the interface lists it under Multiphysics.
- A scene without outside air (cavity modes only) offers its default arc inside the cavity (it lay outside, where
  there is no air: all NaN).

- **Sizes on parts in 3D (phase C2).** `scene.mesh_size(on, size, near=…)`: the air's element size on the faces of
  one part — a driver (by name), the cabinet's `"walls"`, one panel (`"panel back"`: a Box's side, `"panel 0"`: a STEP
  wall solid, inner and outer faces), the `"openings"` or the `"ground"` — in every air mesh that has them (cavity,
  outside or merged air, room); it replaces the air's own size there and a mesh depends on it (built again).
  `scene.parts()`, `scene.mesh_sizes`; a `Scene.mesh_size` node in documents. Every air mesh is sized by one rule
  (`geometry.meshing3d.size_field`: a ramp per set of faces, the smallest wins) instead of three copies.
- **One source for a scene's settings (phase C2).** The settings as given (`cavity()`, `exterior()` / `merged()`,
  `walls()`, `room()`, `mesh_size()`) are the only state a scene keeps; their values (lp.P resolved) are derived from
  them and the parameters when read. A copy, `with_parameters()`, `restore()` and a changed parameter follow (a
  copy used to hold the unresolved settings until meshed; the meshers swapped resolved copies in and out).
- **3D coupled modes show their pressure.** `lp.Modes(scene)` keeps the cavity's modes with its results: each mode's
  cavity pressure is `res.field("p", index=k)` (P ψ), drawn by the ready-made "Pressure field" plot (these results
  had no mode shape plot left in the interface since the plotting rewrite).
- `Scene.vented_box` refuses a cabinet without openings at once (the scene's check refused it later).
- A scene's pressure along an arc, a line, a plane or a part that crosses no air (under the ground, through the
  cabinet) is NaN there; only points given one by one are refused (a vertical directivity arc was refused since C1).
- **The scene's air as two choices (phase C2).** `scene.set_air(inside, outside, f_max=…)`: inside `"modes"` /
  `"joined"` / `"none"` × outside `"none"` / `"open"` / `"room"` (`AIR_TABLE`: the six pairs offered and their
  configuration), with loudpy's presets for f_max, what was set on an air of the same kind kept, the walls kept where
  they can be, a refused pair leaving the scene as it was; `scene.air_choice`. The interface sets its Air node through
  it (its own copy of the presets is gone).

- **The motor is the drive's (phase C2).** A coil's motor (its blocked impedance and force factor: Semi, LR2, Leach,
  Wright) is given once, in what drives it: `lp.Voltage(U, motor=…)` (any coil model; or its Semi values Re, Bl, Le,
  n) or a circuit's `Coil(…, model=…)`. The structure's `lp.Coil` boundary says only where the force acts and a scene's
  driver has no motor: `lp.Coil(motor=)`, `lp.Driver(motor=)`, `Driver.from_modes(motor=)` refuse, saying where it
  goes; `Circuit.with_motors` and the driver's motor read from a modes file are gone. A study refuses a voltage or a
  circuit coil without its motor; results keep the motors they were driven with (`redrive` by an amplitude only).
  Documents written before move the motor of a coil item or a driver to the voltages and circuit coils that drive it
  (`Document.notes`). The examples give their motors to their drives (`speaker.WOOFER_MOTOR`, `TWEETER_MOTOR`).

- **No silent answers (phase C1).** Combinations that used to compute something else without a word now refuse, or
  say what they compute:
  - `lp.Modes(model, physics="coupled" | "acoustic").solve(orders=…)`: orders other than [0] refused (they gave the
    m = 0 modes); a scene's modes refuse `orders`; the interface offers orders for the structure only.
  - `lp.Modes(model, physics="acoustic")` on a model with a PML or `lp.Radiation`: refused (they were left out: the
    modes of a closed rigid cavity); on a model without air: said so (was an internal error).
  - A cabinet with ports or slots and `cavity()` (alone, + `exterior()`, + `room()`): refused (the openings were
    closed: a vented box solved as a sealed one); `merged()` on a cabinet with no opening: refused.
  - Every modal basis of a scene (the drivers', the cavity's, the walls', the room's) checked against the response's
    top frequency: refused above where it stops, a note below 1.5 × (`Scene.modal_bases()`).
  - `Scene.check()`: elastic walls in a room are reported (the problem was added after the check had passed).
  - Scene results: a point's pressure comes from the air it lies in — the FE field, else the cavity's modes, else
    the far field; a point in no air, or in the outside air of results that did not store its field, is refused
    (a point of the outside air was given the cavity's pressure; a point in the box, the nearest outside node's).
- **Fix: the infinite baffle in 3D** (`exterior(baffle="infinite")`, `merged(baffle="infinite")`): the drivers' front
  recesses (a cone below the front plane) are part of the outside air — they were left out, the cone radiating only
  through what stood above the plane (−16 dB at 100 Hz on the validation case below).
- **The 3D route checked against the 2D one** (tests/test_validation_2d_3d.py): a woofer on an infinite baffle with a
  closed cylindrical box behind it, solved fully coupled in 2D (`lp.InBaffle(box=(radius, depth))`, new) and as a 3D
  scene (driver modes, cavity modes, FE air with the exact DtN): coil excursion within 2.1 %, the pressure in the box,
  8 cm in front and at 0.5 m within 0.43 dB; the coupled modes (order 0, exact DtN) agree with the forced response.
- **Elastic walls joined at their folds** (`scene.walls(fixed="joined")`, the new default): one folded shell held at
  the cabinet's corners and where the walls end (the drivers' cut-outs, port tubes, the ground); `fixed="edges"`
  (every panel clamped, the former default) is the stiffest bound — first wall mode of a 18 mm MDF box 1083 Hz
  clamped, 698 Hz joined.
- Results stay current when their folder is copied or moved: large files enter a study's fingerprint by their content
  (size, first and last MiB) instead of their date; results written before are still recognised.
- `Circuit.loads()`: whether a source delivers a current (an amplifier into ideal filter blocks does not).
- The feature matrix covers every Modes physics and the frequency response on every kind of model (structure, air +
  PML, air + radiation, air only), and every scene air setting with a sealed or a ported cabinet and rigid or
  elastic walls — each combination runs or refuses by name (a combination with no declared outcome fails).

- **Example 07, `07_vented_box_shells`**: the woofer of 01 in a 7.5 L vented box (port tuned near 62 Hz) whose walls
  are shells — 9 mm MDF, a 6 mm plywood back (`lp.cabinets.Panel`) — in free space (one merged air, an exact-radiation
  sphere), against the same box with rigid walls: the wall modes (joined panels: 566, 620, 797 Hz …), the air each
  panel moves, and the SPL at 1 m (within 0.74 dB below 200 Hz, 1.1 dB lower at 952 Hz where the walls move 9.5 dB
  more air than the woofer).

- **Modes of every azimuthal order seen in 3D in a plot.** A field plot of a 2D displacement (u, v, a) takes style
  `revolve` [°]: the structure revolved over that angle and deformed with each mode's own order m (u_r, u_z ∝ cos mθ,
  u_θ ∝ sin mθ; `loudpy.plot.view3d.revolved_view`), at the instant shown or at the phase of the peak; the preset
  "Mode shapes in 3D" (270°). Style `order` keeps the modes of one azimuthal order, and the mode slider says each
  mode's order ("170.9 Hz, m = 1"). Before, a plot drew only the r–z section, and the modes of all orders were
  stepped through together, unlabelled.

- **The examples, redone**: six examples from one woofer to a two-way speaker in a room — `01_driver_modes`,
  `02_driver_transient`, `03_driver_in_baffle` (DtN against PML, 20 Hz – 20 kHz), `04_tweeter` (a new 25 mm dome
  tweeter), `05_two_way_sphere` (a two-way labyrinth speaker from a STEP cabinet, a sealed tweeter chamber, an LR4
  crossover, in an exact-radiation sphere) and `06_two_way_room` (the same in an L-shaped room under a sloped ceiling,
  from a STEP); `examples/geometries/` holds the CAD files and the scripts drawing them (the woofer's file now the
  driver alone). The former examples 01–19, `validation/`, `legacy/` are removed.
- **Fix: `lp.Radiation` in a frequency response.** The exact radiation arcs of a 2D model acted only in the coupled
  modes; a `FrequencyResponse` left them rigid walls (the SPL depended on where the arc was: 98 dB with the arc at
  0.2 m, 82 dB at 0.4 m, 100 Hz). Each arc now gets its exact DtN at each frequency (`physics.radiation.ArcDtN`:
  h_n^(2) kernels, orders up to kR + 10, a half circle on a baffle or a whole circle found from its nodes): the arc's
  radius no longer matters (1e-5 dB) and the SPL equals a converged PML's.
- `lp.InBaffle(driver, at=, inner_radius=, thickness=, truncation="dtn" | "pml", radius=)`: the air around a driver's
  2D section drawn by loudpy — an infinite baffle, the front and rear air (split by the driver and the baffle),
  closed by exact radiation half circles or by the straight edges a PML grows from; a geometry builder for lp.Model.
- A 3D field shown as style `in3d` says (`loudpy.plot.view3d.shown_3d`): `cut` (the half behind its plane), `slices`
  (planes at `slice_x`, `slice_y`, `slice_z`; none given: one through the drivers), `surfaces` (the pressure on the
  cabinet's and the drivers' faces, the outer bound left out), `whole` (the outer skin); `auto`: cut with a plane,
  else slices. The model's edges (cabinet, boards, drivers) are drawn on it (`outline`); the default camera has y up.
- `lp.FreeAir(driver, center=, truncation="dtn" | "pml", radius=)`: the air around a driver in free space (no
  baffle), closed by an exact radiation half circle from the axis to the axis (a whole sphere) or by a PML box; it
  agrees with a large PML within 0.5 dB. A PML layer with a corner at both ends (a box around the whole driver) names
  its second corner `_Corner_2` (it was refused). InBaffle and FreeAir are schema blocks a document holds.
- `lp.Solid(mesh_size=None)`: three elements across each part's thickness (2·area / perimeter), so the structure's
  mesh does not change when only the air follows the wavelength; a warning when a given size leaves fewer.
- `rotate=(rx, ry, rz)` (degrees about x, then y, then z, after the scale) on `lp.cabinets.Step` and `lp.rooms.Step`:
  a file drawn with z up stands up with `rotate=(-90, 0, 0)`.
- Several inside airs in a STEP cabinet: `inner=[point, point, …]` (a sealed chamber beside a line), meshed in one
  merged or room air. `lp.Driver(mesh_size=)` / `from_modes(mesh_size=)`: a driver's own air element size on its
  faces (a tweeter's 2 mm roll), the scene's applies when smaller. A driver whose front plane is its frame's z = 0 is
  plugged correctly in an open air.
- The transient's Newton test, once the load has vanished (free ringing), is measured against the internal and
  inertia forces (it compared a 1e-10 residual with a zero load and warned at every step).

- Example 19 (`19_room_listening`): the vented box in a 5 × 2.6 × 4 m room, the walls absorbing per band, the
  response at a seat and a map at ear height, the bare room for comparison (about a minute).
- Results of a scene in a room as one air (no cavity) offer their pressure, SPL and field (the plots saw none); the
  pressure of a modal air (room, cavity) at points is interpolated in its elements (it was the nearest node's: maps
  were blocky, and empty in a graded room mesh); the axis label of z is "Axial position" (a scene's y is up).
- Fixes: a scene in a room as one air with openings (a vented cabinet) no longer reads the openings after fusing
  them ("Unknown OpenCASCADE entity"); the room mesh is 4 mm near the drivers by default (their surround's details);
  plots of results in a room place their default point 1 m in front of the first driver (it was inside the cabinet)
  and their planes and arcs in the room. `rooms.Box / Step.wall_near(point)`: the wall a point lies on.
- STEP cabinets of faces or of curves: `lp.cabinets.Step` reads a surface model (its panels as faces, no thickness:
  the inside air is the volume they enclose) or a wireframe (the faces of its closed loops,
  `loudpy.geometry.loops.fill_loops`: per plane, holes for loops inside loops; filled surfaces for closed chains in
  no plane); its walls' panels are its faces by index, their thickness given (none measured). `Step.made_of_faces()`.
- `lp.Mount` on STEP cabinets: `Step.panels() / panel(name) / locate(point)` — the flat faces of a file of faces, the
  outer faces of wall solids (thickness measured); the panel opened for the driver as on a Box. A `"surface"` mount
  on a face of no thickness is allowed. `lp.cabinets.import_shapes` (solids, else faces, else filled loops).
- The open air's bound (`scene.exterior / merged`): `shape="sphere"` (free space, no ground: the DtN with every
  harmonic, `physics.exterior.SphereDtN`), `baffle="infinite"` (the ground on the drivers' front plane),
  `truncation="abc"` (the local absorbing condition instead of the exact DtN: cheaper, approximate). Results read
  the right expansion (`physics.exterior.dtn_of`).
- A cabinet in a room: `scene.room(lp.rooms.Box(…) | lp.rooms.Step("room.step"), f_max=…)` — the room's air as
  rigid-wall modes coupled to the drivers (with `cavity()`: the inside on their rear, the room on their front;
  without: inside, ports and room as one air), its walls absorbing (`lp.Absorption(alpha)` per band, or an
  impedance) as their admittance projected on the modes. Results: `res.pressure / spl` anywhere in the room,
  `res.room_field(f)`, `res.room_frequencies`. A STEP room: its largest solid the air, the others obstacles, its
  faces by index. One factorisation shared by a large air's modes and its static correction (`keep_factor=`).
  `lp.cabinets.import_solids` reads the solids of a CAD file (used by `lp.cabinets.Step` and `lp.rooms.Step`).
- `lp.plot.export_figure(res, spec, folder, name)`: a plot as `<name>.pdf` with `<name>.py`, a script that draws the
  same PDF again from the result file (loudpy's style, the axes to restyle: a figure for a paper).
- Drivers mounted on the panels of an `lp.cabinets.Box`: `driver.place(name, mount=lp.Mount(panel, at=(u, v),
  tilt, toward, type, depth, cutout, chamfer))` — any panel but the bottom (front, top, sides, the slanted back),
  tilted, `"flush"`, `"surface"`, `"recessed"` or `"rear"` (behind the panel, a bore through it, a chamfer); the box
  then has its own front panel (`front_wall`, else `wall`), opens each panel for its driver (the hole behind it is
  inside air up to its baffle, the bore outside air) and refuses a driver off its panel, two that overlap, a recess
  deeper than the panel — the message says where it may go. `at` is measured from `origin`: the panel's centre, an
  edge (`"top"`: the distance below the top edge, centred) or a corner (`"bottom left"`: the distances from its two
  edges). `Mount.allowed` / `range` (where its centre may be), `Box.locate(point)` (the panel and place of a point:
  a click) and `Mount.moved`. `Box.panel(name)` gives a panel's outer face, normal, axes and thickness. Mounts are nodes
  of the document (block `Mount`, `Driver.place` `mount`) and written by the scripts; lp.P in a mount is placed per
  run. A placement by `at=` with another axis is now kept by documents and scripts (its axis and rotation were
  lost).
- A driver's motor is defined once, with the driver (its lp.Coil item's `motor=`, or `Driver.from_modes(motor=)`):
  a circuit's `Coil` part and a `Voltage` drive take it; values given there are used only when the driver has
  none, and values that differ from the driver's motor are refused ("change it there"). A sweep's resolved
  motor values are kept per run.
- Plotting rebuilt as one pipeline (`lp.plot.spec`), the same for every kind of result, quantity, view and export:
  what (`lp.plot.catalog`: a quantity evaluated whole at a place, or an FE field) → transform (`"spectrum"` of a
  time signal, `"impulse"` response of a frequency response: PlotSpec `transform`) → component (`"r"`, `"z"`,
  `"theta"` / `"x"`, `"y"`, `"z"`, `"magnitude"`, `"vector"`) → show (`lp.plot.display`: abs, real, imag, phase,
  dB re 1 unit, SPL for a pressure only, instant with a phase control) → view (chosen among those the data's
  dimensions allow). `lp.plot.spec.options(res, spec)` gives the choices that work for every setting, read from the
  data, and `every_spec(res)` every combination; `tests/test_plot_contract.py` resolves, shows and exports all of
  them on results of every kind and checks for silent failures (before: 692 of 2953 combinations offered by the
  interface failed, 18 silently). Changed: the rolling phase is show `"instant"` (`"real"` is the real part, no
  phase control); `"db"` is dB re 1 unit (SPL only for a pressure); a field's component and the magnitude of a vector
  are a `component`, not a show (former specs still read); `Resolved.data` is the data as evaluated (complex
  values kept), `Resolved.shown()` as shown; a deformed field moves by `Resolved.deformed_points()` (one scale over
  the phases; v and a drawn on the shape u gives); arrows for a vector field.
- Faster probes at many points (planes, lines, arcs): each point is first tested against the straight cells of its
  candidates, Newton runs on that cell only (all candidates again for the others); the weights are applied as a
  sparse matrix — a 2D plane of 4800 points over 200 frequencies in 0.9 s (was 5 s).
- Ready-made plots: no sampled plane maps on 2D results (the field view draws the section itself, exactly); planes
  for the cuts through 3D scenes.
- Every example defines its plots and exports: a `PLOTS` list in its `run.py` (plain PlotSpec dicts, chosen among
  the presets of its result: SPL, directivity, maps on a plane, fields, pressure and structure, impedance, impulse
  responses, spectra, mode shapes … and CSV / netCDF / VTU exports), drawn and written after the solve and by its
  `plot.py` (`Results/Figures/kept`, `Results/Files/exports`); example 18's document keeps them in its study. All
  148 draw and write on the stored results.
- Fixed: `results_of(folder, study)` took a file named `<study>_<other>` (e.g. `coupled_modes.h5` for study
  `coupled`) as a result of that study when its provenance named none — example 10's `plot.py` read its modes
  instead of its response; only `<study>` and `<study>_<date>_<time>` match now.
- A plane through a 3D scene: 30 × 30 points by default (a cut through a large scene in seconds, not minutes).
- `lp.plot.presets(res)`: the ready-made plots of results (PlotSpec dicts, those that apply); `lp.plot.export_spec`
  writes an export spec (a quantity whole, a field at one or every entry); `save_plots` writes a study's exports too
  (`exports=` folder). The generated script draws a study's plots and writes its exports after it.
- Field `"p+u"`: the pressure in the air with the structure on top (coloured by |u|, deformed with `deform`, framed
  on the structure); a 3D field takes a plane place: its view cut by that plane.
- Plots kept with a study: a study of a document may hold `"plots"` (PlotSpec dicts, checked by the document); the
  generated script draws and saves them after the study (`lp.plot.save_plots(res, plots, folder)`: one file per plot,
  a plot that cannot be drawn said and skipped). Example 18 keeps five; examples 05 and 07 draw kept plots.
- A plane through a half-space scene: no air below the ground (NaN), the default plane starts at the ground.
- `lp.Plane(origin, u, v, n)` (and `Plane.through(center, normal, size)`): a grid of points — a pressure map in 2D, a
  cut through a 3D scene — evaluated like any place (NaN outside the mesh: `Mesh.interpolation(outside="nan")`);
  places offered per quantity (`lp.plot.where`): a region of the solid is no longer offered for an air pressure.
- 3D scenes with cavity modes only (no stored pressure field) offer the pressure, the SPL and the cavity pressure
  field (they offered nothing).
- Transients: velocity and acceleration at points (du/dt, d²u/dt²) and as fields (v, a); `Data.impulse_response`
  for data with other dimensions (a line, a plane), vectorised, resolution the lowest computed frequency by default.
- Renamed, without vendor names: the reader of reference results is `lp.read_reference` (its table
  `ReferenceTable`, module `loudpy.results.reference`): the same reader of text exports with `%` headers; the
  reference cases live in `tests/data/reference`.
- `lp.plot.spec.fields(res)`: the fields quantity "field" offers — the stored ones, and v and a (jω u, −ω² u) of a
  harmonic displacement. A deformed shape at one phase is scaled by the amplitude (meta "amplitude"), so it swings
  with the motion over the phases instead of being rescaled at each one.
- `lp.Document`: a kept plot may carry how it is exported (`"export": {"format", "file", "entries"}`, the
  interface's export nodes) besides its result.

- `res.probe` (displacement, velocity … at a point, a line, an arc) on mode results with several azimuthal orders:
  order 0 has no u_theta, the others do — the mode sets are put together with u_theta = 0 for m = 0 (it failed with
  mismatched shapes).

- Results on a named part of the model: `lp.On(name, reduce=None)` is a place for every `at=` (`res.probe`,
  `pressure`, `spl`, `displacement`, `velocity`, `acceleration`, PlotSpec `where={"kind": "on", …}`) — a boundary
  (the model's items, stored with the results) or a region (a name or a selector of domains): along the boundary in
  order (an "s" dimension, the distance; separate pieces one after the other) or over the region's nodes, or reduced
  per entry: `"mean"` / `"integral"` over the surface or volume of revolution (2πr dA), `"max"` (the largest modulus).
  `res.nodes_on(name)`: node tags, r, z, s and piece in the same order. Mode results offer the displacement to
  PlotSpec (their shapes).
- How a plot is shown: `lp.plot.options` declares the style options of a PlotSpec (show, normalize, axis scales and
  limits, grid, legend, line style, marker, width, colour, palette, colormap and reversed, colour range, symmetric, dB
  range, log colours, bands, isolines, colour bar, deformed shape, mesh edges, outlines, polar zero and direction,
  table digits) with their kind, choices, default and views; `spec.style` is checked against them (unknown or wrong
  options refused) and `Resolved.plot` applies them (`loudpy.plot.draw`). New views: `bode` (modulus and phase over
  f), `nyquist` (Im against Re), `balloon` (a directivity revolved around the axis); tables drawn and given as rows
  (`Resolved.table()`); `lp.plot.bode / nyquist / balloon / table` for Data.

- A solid with Rayleigh damping (the default) whose material has a loss factor but no Rayleigh fit takes the Rayleigh
  fit of that loss factor (`Rayleigh.from_loss_factor`, η matched at 100 Hz and 1 kHz, as the library's fits) instead
  of stopping; a material with neither says which region and the three ways out (a fit, a loss factor, the region's
  damping: Hysteretic or Undamped).
- Modes: `n_shifts` sets the number of multishift shifts (log-spaced over f_min … f_max; None: about one per octave,
  as before), stored with the results (`block.meta["n_shifts"]`); `method="arpack"` with `orders` is refused (orders
  are computed by multishift — it was silently ignored), and so is `n_shifts` outside structural multishift. Schema
  parameters say when they apply (`Param.when` / `Param.applies`): the interface shows each method's settings only.
- A geometry without named curves (a STEP sketch of lines only) gets its boundary suggestions all the same:
  `lp.suggest` adds its unnamed pieces — the curves two regions share (one row, selected by
  `lp.Interface(lp.Near(a point in each))`, valid before and after meshing and when regions are renamed) and each outer
  curve (`lp.Near` its middle; a solid's edge on the axis too, not the air's) — with the types that fit, the items
  holding each (`Suggestion.selector`, `Suggestion.items`); the coupling step reads them.
- STEP files read in metres whatever was read before in the process: OpenCASCADE keeps a unit state across reads, so a
  second STEP could come in millimetres (gmsh 4.x); loudpy compares with the file's own points and declared unit and
  corrects a clean factor of 1000 (`loudpy.geometry.gmsh_session.step_correction`). Reading a CAD file no longer
  leaves gmsh's `Geometry.OCCTargetUnit` set for the rest of the process.
- Saving results, one way: `study.save(folder, name="fr")` / `res.save(folder, name="fr")` write
  `<folder>/results/<simulation>/<study>_<stamp>.h5` stamped with what made them (study, simulation, and the
  fingerprint of the folder's document when it holds the study); `lp.result_path(folder, name, study)` for a scene's
  `store=` (the study stamped); `lp.load(folder, study="fr")` reads the newest. Scripts generated from a document save
  this way. `lp.results.schema.info(path)`: a result file's head (the one place besides read() that knows the
  layout; lp.Workspace uses it). Format 3 stays (formats 2 and 1 still read; a format-2 sample in the tests).
- `lp.export(obj, path)`: every export by suffix through one registry (`loudpy.results.exporters`: Data, curves, tables,
  fields, results, 3D views, figures, animations); `Data.export`, `Field.export`, `Results.export` call it.
  `Field.table()` / `Field.header()` public.

- Wall views name their panels: `View3D.label(points, texts)`; `wall_view(…, labels=True | {panel: name} | False)`
  (a STEP solid "solid 4", a Box side "left"; `res.wall_view(f, labels={"4": "back"})`).
- `lp.plot.PlotSpec`: a plot as plain data (quantity, where, axes, the values of the other dimensions, view,
  style), resolved on results by slicing named dimensions; every dimension not plotted is a control (slider / choice:
  frequency, time, mode, sweep run, the phase of a harmonic field), `.step()` moves one, `.animate(res, dim, path)`
  plays one into a GIF / MP4. `lp.Document(...).plots` keeps plot specs with a simulation.
- Tests: `pytest --browser` runs the interface's browser tests (marker `browser`, Playwright + Chromium).
- Item types declare their facts next to their classes (`lp.Solid.facts`: what they select, the medium they fill,
  their physics and role, their key parameter, where they fit — `loudpy.model.facts`); `lp.schema` shows them
  (`Block.facts`, `Block.key`, `Param.key`) and `lp.schema.register(cls, params)` makes a new item type known.
  `lp.suggest(model)`: per geometry group the item types that fit it, from the geometry only (the media on each side
  of its curves, the axis, straight lines and arcs). `lp.readiness` reads the declared roles, and its coupling step
  now names the groups between the structure and the air that are neither coupled nor held (a warning).
- Result files rebuild their model: the description stores the model or scene as a script using the files stored
  with it (now also a scene's cabinet — STEP file or the module of a cabinet builder — and its drivers' geometry,
  and a non-default material library); `res.model.rebuild(folder)` → the `lp.Model` / `lp.Scene` again,
  `res.model.rebuildable`. `Scene.to_script` writes a cabinet builder defined in a module file as an import.
- Examples: every `run.py` builds its model or scene at the top and meshes / solves only under
  `if __name__ == "__main__":` (an interface or a notebook can open it without computing); 05 and 06 give their
  PML a base thickness and tuning (the remeshed bands set their own, results unchanged); 03 radiates through
  `lp.Radiation("dtn")` (its label had kept the former group name). `enclosure.sealed_scene(mesh=False)` etc.
- `lp.cabinets.Box`: drivers checked against the front face when only the depth is a parameter.

### Changed (breaking)
- `SweepResults.save(folder)` no longer writes one file per run (one file, or `name=` into a simulation folder);
  `Document.to_script(results=…)` removed (results go where the convention puts them). Examples save their results
  in `results/<example>/<study>_<stamp>.h5` (their plot scripts read the newest, else the file of an earlier run).
- The examples folder is `examples/` (was `LoudPy_exemples/`).
- Readable group names in the example geometries: `cone` (was `submeca_membranne`), `dustcap`, `surround`, `former`,
  `coil`, `glue_1/2`, `spider`, `air_front` / `air_rear` (`subacou_*`), `wet_front` / `wet_rear`
  (`interface_acou_meca_*`), `axis`, `surround_rim`, `spider_rim` (`interface_constrained_*`), `coil_drive`
  (`interface_forced_z_1`), `PML_front_r` / `_z`, `PML_rear_r` / `_z`, `dtn_front` / `dtn_rear`; the plate:
  `plate`, `rim`, `axis`. Same meshes and results (checked bit for bit). Results stored before:
  `lp.load(path, rename={old: new})` (the examples' table: `examples/shared/names.py`). The tests use frozen copies
  of the original geometries (`tests/data/geometries`).
- One way to plot: `.plot()` on every result object, `.view()` for a 3D View3D. Removed: `lp.plot.scene_view`,
  `lp.plot.scene_view3d` (now `scene_res.plot(f)` / `scene_res.view(f)`, with six default cameras, the cut through
  the driver axis and the dashed outline of the removed part by default), `lp.plot.view` and `Field.view3d` (now
  `Field.view`).
- `lp.Driver.from_modes(…, coil=None)`: the coil is the model's `lp.Coil` item (from the file's model description),
  not a boundary named "interface_forced".
- Fail loudly: `Mesh.rows_of` / `coords_of` (and every internal node lookup) raise `MeshError` for a node tag that is
  not in the mesh, instead of mapping it to a neighbouring row; `rows_of(tags, missing="ignore")` gives −1 where a
  caller means it (`Field.at_nodes`).
- `lp.Output(every=n)` counts over the whole frequency / time list (it counted per mesh block: a remeshed sweep kept
  other frequencies than a one-mesh one); for modes, per mode set as before.

### Added
- `lp.progress`: a callback reporting the steps of long computations (frequencies, time steps, mode shifts, sweep
  runs), silent unless set.
- `lp.signals`: drive signals for lp.Transient — `sine`, `multitone` (Schroeder phases), `wav` (a WAV file).
- `Model.preview_mesh()` (a display mesh of a bare geometry, no region needed), `Model.geometry_size()`,
  `Model.uses(name)` (what refers to a parameter), `GeometrySource.geo_defaults` (DefineConstant defaults of a .geo),
  `MaterialLibrary.with_(*materials, path=…)`.
- `Model.to_script()` / `Scene.to_script()`: a model or a scene written back as Python code that builds it again;
  `lp.Driver.from_modes` keeps its profiles and coil in `driver.source` for that.
- `tests/test_feature_matrix.py`: features × studies (remeshed × drive × output control × save / load on boundary
  integrals, Thiele–Small, probes, derived fields; modes, transient and remeshed voltage sweeps × output / storage).
- `lp.load(path, rename={old: new})` / `loudpy.results.io.rename_groups`: group and item names renamed on read.
- `lp.cabinets`: `Box` (parametric: inner sizes, slanted back, walls, braces, ports), `Step` (your CAD file: the
  inside air found and checked, driver holes closed, port bores named), `Port` (with its Helmholtz tuning),
  `Brace`, `volume()`; ready-made scenes `lp.Scene.sealed_box(…, radiating=)` and `lp.Scene.vented_box(…)`
  (settings from `f_max`), `scene.cameras()` / `lp.plot.default_cameras` (six default views).
- Output control: `lp.Output(fields=…, every=n, probes={name: point})` on `solve(output=…)` of `lp.Modes`,
  `lp.FrequencyResponse` and `lp.Transient` (2D models): fields kept, every n-th entry, full-rate probe signals saved
  with the results (`res.probe_signal(name, field, component)`, `res.probe_names`). The multitone example uses it
  (its result file: 8.7 GB → about 70 MB).
- Multi-parameter sweeps: `lp.Sweep(study, {name: values, …}, combine="grid" | "zip")` (all combinations or pairs,
  as the parametric sweep of commercial FE software); geometry parameters from `DefineConstant[…]` of a `.geo` file (besides builders);
  `SweepResults.evaluate(fn)` → `lp.Data` over the parameters, `.table()`, `.at(**values)`, `.names`, `.runs`.
- `Model.mesh_reusable(path)`; a sweep run that changes no mesh input (a material value…) uses the model's mesh.
- Examples reorganised: one folder per example, numbered in reading order (`01_structure_modes` …
  `15_column_multi_driver`, `validation/`, `shared/` for the 3D box), each with `README.md`, `run.py`, `plot.py` (and
  `plot_3d.py`); paths relative to each script (run from anywhere); sweep examples `08_sweep_geometry` (parametric
  plate `.geo`) and `09_sweep_materials`; former scripts in `LoudPy_exemples/legacy/`.
- Exports: netCDF for labelled data (`data.export("x.nc")`, no extra package), `lp.load_data` (`.nc`, `.npz`);
  VTKHDF time series of fields (`res.export("x.vtkhdf")`, one HDF5 file for ParaView / VTK / pyvista).
- 3D views saved and turned: `View3D.save("x.png" | ".pdf" | ".svg" | ".html" | ".gltf" | ".glb" | ".vtm")` (figure,
  self-contained interactive viewer with every surface's own colours, glTF model with colours, ParaView multiblock),
  `View3D.interactive()` (window, or inline in Jupyter), `View3D.plotter()`, `View3D.image(scale=…)`;
  `field.view3d()` / `lp.plot.view(field, cut=…)` (a 3D field, or a 2D displacement revolved) and
  `lp.plot.scene_view3d(res, f, camera, cut=…)` (one view of a scene result) return a View3D. Examples 02, 06, 11
  save HTML (and glb) files; `--interactive` opens them in a window.
- Result blocks keep their own boundaries (`Block.boundaries`, `/blocks/<i>/boundaries` in result files;
  `res.boundaries_of(block)`).

### Fixed
- `Model.mesh()` without any region failed deep in the mesher (a NumPy error); it now says to add regions (or to
  use `model.preview_mesh()`).
- `lp.cabinets.Box` accepted drivers off its front face, overlapping each other or a port (found later as a broken
  mesh); `for_drivers` (called by lp.Scene) now refuses them with the reason.
- A scene cavity whose f_max is below its first acoustic mode (only the constant mode kept) crashed with an
  IndexError in the static correction of the driver coupling; it now raises a ModelError saying to raise the
  cavity's f_max.
- `res.thiele_small()`, `volume_velocity` and `radiated_power(on=…)` on sweeps remeshed per wavelength (one mesh per
  band): the boundaries were stored once (the last band's node tags) — the integrals failed and the coil velocity used
  for Sd was read at wrong nodes on the other bands. Result files written before are read correctly: each boundary is
  found again on every band's mesh from the geometry (example 06: fs = 111.5 Hz, Qts = 1.81, Sd = 78 cm², Vas = 1.0 L,
  no re-run).
- Remeshed sweeps stored no physical data of the mesh groups in their model description (`res.model.groups` empty):
  taken from a meshed band copy now; Vas falls back to the air region's material for older files.

## [0.2.0] — 2026-11-21

The API refresh (branch `api-refresh`, phases A–M of `docs/ROADMAP.md`): own generic FE core, physics on one
system builder, one model pattern in 2D and 3D, result format 3, error estimation and adaptivity, shells, plotting,
the verification pipeline, code quality; every example re-run with this version (comparison with the former outputs
in the phase M section of the roadmap).

### Added
- Type checking: `mypy` configuration in `pyproject.toml` and a CI job; the package passes it.
- `lp.read_reference(path)` (text exports of commercial FE software → `ReferenceTable`, `.data(x, y)`) and `lp.compare(ours, reference,
  rtol=…, metric=…)` (interpolated comparison, maximum error and where). Verification report generated from the
  tests' own measurements: `pytest --slow --verification-report docs/guide/verification_report.rst`.
- `lp.plot.selection(model | scene | mesh, selector)`: what a selector selects, on the mesh (2D domains and
  edges; 3D surface groups). `lp.plot.html(field(s), path)` / `Field.export("x.html")`: an interactive viewer in
  one self-contained HTML file (WebGL, frames with a slider). Image-comparison tests of the plots
  (`tests/reference/images`, `--update-reference`) and a test that no lp.plot function changes the global
  matplotlib settings.
- Shells (`loudpy.fem.shell`): flat Reissner–Mindlin MITC3 triangles and MITC4 quadrilaterals in 3D, six DOFs per
  node (drilling rotation tied to the in-plane rotation), warped quadrilaterals linked to their mean plane;
  `shell_matrices`, `modes` (symmetric-mode sparse LU), `fixed_dofs`, `feature_nodes`.
  `loudpy.physics.shell`: `ShellStructure` (material, thickness, damping, supports, in-vacuo modes),
  `wall_shells` (MITC3 cells on the TRI6 faces of a P2 air mesh, normals into the air), the conforming
  shell–air coupling and the direct coupled system (`direct_builder`, `direct_modes`, `direct_response`).
- Material library: MDF, Plywood, Aluminium, Steel (typical values, unverified).
- Elastic walls in scenes: `scene.walls(material, thickness, damping=…, fixed="edges", f_max=…)` (cavity
  configuration): shells on the cavity walls coupled through their in-vacuo modes; `lp.Modes(scene,
  physics="walls")`; `SceneResults.wall_frequencies`, `wall_field(f)`, `wall_mode(n)`, `wall_volume_velocity()`,
  `driver_volume_velocity()`. `physics.modal.static_correction` (function); `DriverCavityCoupling(walls=…)`.
  Example `Coupling_3D/Driver_in_cavity/Running_walls.py`; guide page "Elastic walls (shells)".
- `lp.Adaptive(study, target=…, max_iterations=…)`: a study on meshes adapted to its own error estimate (solids:
  energy norm of the strain recovery; air: pressure-gradient recovery; relative, largest over frequencies /
  modes); `lp.convergence(study, factors=…, quantity=…)`: a study on uniformly refined meshes with observed
  orders, Richardson extrapolation and the expected orders; `loudpy.study.adaptive.estimate_errors(res)`.
- `loudpy.fem.adapt`: element sizes from error indicators (equidistribution) written as a gmsh size view;
  `model.mesh(path, size_field="sizes.pos")` meshes with it (part of the mesh signature).
- `loudpy.fem.estimate`: a-posteriori error estimation — polynomial-preserving gradient recovery, recovery
  indicators (scalar, axisymmetric elastic energy) and an explicit residual indicator.
  The recovery is a sparse operator (`recovery_operator`) and falls back to a lower fit degree on patches one
  cell across a thin layer; `gradient_energy`, `elastic_energy`: the norms.
- Derived values: `res.volume_velocity(on=…)`, `res.radiated_power(on=… | radius=…)`, `res.thiele_small(on=…)`
  (voltage drive); ParaView series `res.export("x.pvd")`.
- Derived fields: `res.field("strain" | "stress" | "von_mises" | "v" | "a" | "particle_velocity" |
  "intensity", …)` (axisymmetric, from the element gradients and the material data stored with the results;
  `loudpy.results.derived`); strain / stress components `rr`, `zz`, `rz`, `tt`.
- `FrequencyResults.far_field(at, radius, center, baffle)`: pressure outside the 2D mesh by the
  Kirchhoff–Helmholtz integral over a sphere in the air (free field or infinite baffle), from the result
  file alone. `Results.arrays()`: the results as plain NumPy arrays.
- Result format 3: every result file holds the model description (tree, items, resolved physical data per
  mesh group, the geometry files or the builder's code) and the study settings (`res.model`, `res.study`,
  `res.model.extract(folder)`); a parametric sweep is one file (`SweepResults.save("x.h5")`, read by
  `lp.load`). Formats 2 and 1 are still read.

- One model pattern in 2D and 3D: `lp.Model(cabinet, dim=3, drivers=[…])` builds a scene; scenes have
  `print` / `tree()`, `check()`, `copy()`, parameters (`lp.P` in their settings, `cabinet(occ, p)`),
  `with_parameters()`, and run in `lp.Sweep`.

- Parameters and sweeps: `lp.Parameters(…)` on the model, `lp.P(name)` in any numeric field of an item,
  geometry builders `builder(occ, p)`, `model.with_parameters(…)`, and `lp.Sweep(study, name, values)` →
  `SweepResults` (values, one results object per value, `stack`, `save`).

- `print(model)` / `model.tree(selections=True)`: the model as a tree (geometry, materials, regions,
  boundaries, mesh controls, mesh); `model.check()` checks selections, materials and settings without
  meshing and lists every problem at once; `lp.MeshSize(on=…, size=…)`: element size by selection;
  `model.copy()`.
- Layered package (`model`, `geometry`, `fem`, `physics`, `solvers`, `study`, `scene`, `results`, `plot`)
  with one public namespace: `import loudpy as lp`.
- Studies `lp.Modes`, `lp.FrequencyResponse` (with `lp.PerWavelength` remeshing), `lp.Transient`;
  3D scenes `lp.Scene`, `lp.Driver`, `lp.Cabinet`.
- Evaluated results: `lp.Data` (labelled arrays) and `lp.Field` (values on a mesh) with units,
  selections (`lp.Point`, `lp.Points`, `lp.Polar`, `lp.Arc`, `lp.Line`), `.plot()` and exports
  (`.csv`, `.mat`, `.npz`, `.vtu`, pandas).
- `loudpy.plot`: curves, maps, polar plots, fields, mode grids, 3D views (`View3D`, `scene_view`),
  animations, one figure style.
- Result file format 2 (HDF5); format 1 files remain readable.
- `loudpy.errors`: exception hierarchy (`LoudpyError`, `ModelError`, `SelectionError`, `MeshError`,
  `StateError`, `SolverError`, `ResultsError` …) and warnings (`ConvergenceWarning`,
  `PlausibilityWarning`).
- `loudpy.checks`: SI plausibility checks of every physical input (errors for invalid values,
  warnings for values that are probably not in SI units).
- Verification tests against analytical solutions (clamped plate, rectangular cavity, pulsating
  sphere radiation).
- Continuous integration (GitHub Actions): lint, tests, documentation.
- `lp.air(temperature, pressure, humidity)`: air as an ideal-gas mixture of dry air and water vapour
  (speed of sound within 0.05 % of Cramer 1993 over 0–40 °C, 80–101 kPa, 0–100 % RH; verification test).
- Material library format 2 (`"format": "loudpy-materials/2"`): kinds `solid` / `fluid`, reference
  temperature and source of each material, damping fits grouped under `damping`;
  `MaterialLibrary.save`. Format-1 libraries are still read.
- `lp.Scene(…, air=…)`: the air of a scene, a library name or an `lp.Material`.
- `lp.Rayleigh.from_loss_factor(eta, band=(f1, f2))` and `Rayleigh.loss_factor(f)`.
- Selections: `lp.Group`, `lp.Box`, `lp.Near`, `lp.Interface`, `lp.BoundaryOf`, combined with `|`, `&`,
  `-`, given to any region or boundary as `on=` (the name stays its label). Boundaries are selected on
  the mesh: interfaces, clamps and the coil no longer need curves drawn in the `.geo`.
  `Model.select(selector)` shows what a selector selects; `Field.restrict` accepts selectors.
- Geometry sources: `lp.Model` takes a `.geo` of curve loops (as before) or of surfaces (Physical
  Surfaces), a CAD file (`.step`/`.stp`/`.iges`/`.igs` in their own unit, `.brep` in metres: its faces,
  or the closed regions of a sketch) or a builder function `builder(occ) → {label: surfaces}`. Surfaces
  are fragmented together (conforming mesh); unnamed surfaces are selected by position and take the
  region's name in the mesh. The HPNEW speaker can be built from its STEP sketch directly.
- `lp.Profile(selector, start=None, end=None)`: driver wet profiles selected on the curves of the 2D
  geometry (one chain, or the shortest way between two points) instead of gmsh curve tags (still
  accepted); `lp.Driver.from_modes(geometry=…)` also takes a builder or the driver's `lp.Model`.
- Regions and boundaries combine with `|`, `&`, `-` like selectors; a string naming a region of the model
  stands for that region in `lp.Interface` / `lp.BoundaryOf`.
- `lp.PML(…, on=selector)`: the base curves of the layers, selected on the curves of the geometry (no
  `PML_*` group needed). The geometry of the layers is stored with the mesh (`pml_layers` in
  `<mesh>.msh.json`), not in the surface names; meshes written before are still read.

### Changed
- Interpolation (`probe`, `pressure`, `spl`, `Field.at` …) uses the mesh's own elements: exact for the FE
  field in 2D (any order, quadrilaterals, curved cells) and in **tetrahedra** (3D was the nearest node,
  2D was linear on sub-triangles). `Mesh.interpolation(points, gradient=True)` also gives the gradient.

- Meshing is deterministic by default (`model.mesh(…, deterministic=True)`); the thread count no longer
  decides whether a saved mesh is reused. `FrequencyResponse(remesh=…)` meshes copies of the model and no
  longer changes the regions' sizes while it runs.

- Internal: every study solves a system declared on one builder (`loudpy.physics.builder`): fields
  (displacement, pressure, coil current, radiation auxiliaries, modal coordinates), terms as functions of
  s = jω, contributions by role. The voice-coil circuit is a physics like the others; the 3D scenes use
  the same builder with low-rank boundary blocks and a block-elimination solver. Same results (see
  ROADMAP, phase E).

- 3D scenes: P2 tetrahedra are curved (isoparametric). New 3D meshes place the mid-edge nodes on the
  CAD surfaces, and the 3D operators follow them: the pulsating-hemisphere radiation error falls from
  1.8 % to 0.011 % (h = 3.5 cm, 200 Hz). Meshes saved before keep their straight edges until rebuilt.
  Folded curved cells raise a `MeshError`.
- Internal: every finite-element operator (structure, Fourier orders, nonlinear, air with PML,
  coupling, coil force, DtN, 3D air) is assembled by one generic core (`loudpy.fem`: Lagrange P1–P3 /
  Q1–Q2 elements, quadrature, function spaces, Numba kernels). Same results (see ROADMAP, phase D).
- One air everywhere: the library's `Air` is computed by `lp.air()` at 20 °C, 101.325 kPa, dry
  (ρ = 1.2041 kg/m³, c = 343.24 m/s), and 2D models, 3D scenes and the 3D toolkit defaults
  (`RHO_AIR`, `C_AIR`) all use it. Before, 2D used 1.204 / 343.2 and 3D used 1.2 / 343.0: 2D results
  with air change by ~1e-4, 3D results by ~7e-4 in frequency (up to ~1 % in phase-sensitive far
  fields). The affected test references were regenerated on purpose (see `docs/ROADMAP.md`, phase B).
- `Material`: fields `kind` (`"solid"` / `"fluid"`, was `"elastic"` / `"acoustic"`), `rayleigh =
  (alpha, beta)` and `loss_factor` (were `alpha_ray`, `beta_ray`, `eta`), `temperature`, `pressure`,
  `humidity`, `source`. Library solid values are marked "typical value, unverified".
- PML settings belong to `lp.PML` (`strength=3.0`, `order=1.0` by default), no longer to the air material.
- `lp.Scene(cabinet, drivers, rho=…, c=…)` → `lp.Scene(cabinet, drivers, air=…)`.
- Names are labels only: `lp.Clamped(…, dofs="rz")` (default fully clamped; was read from `_r_` /
  `_rz_` in the group names: write `lp.Clamped("interface_constrained_r", dofs="r")` for a radial
  condition), `lp.Coil(…, direction="z")`; `lp.FluidStructure` / `lp.Radiation` lose `side=`.
- Mesh signature version 2 (`<mesh>.msh.json`): records the meshed groups, not the selector names.
  Meshes saved before are rebuilt once. A saved mesh that keeps more boundary groups than the model
  needs is reused.
- `Model.add` refuses two items with the same name (the name is the label of the results).
- PML surfaces of new meshes are named after their curve group or region (`PML_r+_1_front`, `absorber_1`,
  `…_Corner`), without the layer geometry (`__r0=…__t=…`). `Model.groups("domain")` lists the domains
  only; the `PML_*` groups are curve groups.
- Curve loops of a `.geo` are its closed physical curve groups, whatever their names (no `sub` prefix
  needed).
- `import loudpy` has no side effects: no environment variable, logging silent by default
  (`lp.set_verbosity("info")` to see progress), the plot style no longer changes matplotlib's
  global settings (`lp.plot.style.use()` to opt in).
- Non-convergence of Newton–Raphson, GMRES and ARPACK is reported as a `ConvergenceWarning`.
- Numba kernels compiled without `fastmath`: results reproducible across CPUs (IEEE arithmetic).
- Packaging: SPDX license expression, version read from `loudpy.__version__`, optional extras
  `loudpy[plot]`, `loudpy[3d]`, `loudpy[all]`; minimum dependency versions relaxed.

### Fixed

- 3D meshes with curved mid-edge nodes could contain folded cells near strongly curved surfaces (a driver
  cut-out on a coarse cavity mesh): their mid-edge nodes are moved back to straight edges when the mesh is
  read (`fem.tet10.untangle_p2`). The 3D mesh signatures record the node placement (old straight meshes are
  rebuilt once) and 3D meshing uses one thread.
- **2D fluid–structure coupling** (all coupled results change): (1) the coupling sign was set per
  boundary group while the edge normals follow the drawing direction of each curve, so the curves
  drawn the other way coupled with the wrong sign (HPNEW speaker: 38 % of the rear edges, 5 % of the
  front edges; swept volume 14–18 % low); (2) the front/rear convention (rear air matrices × −1) gave
  the front pressure the wrong sign and reversed the reaction of the rear air on the structure
  (energy not conserved by 0.2–4 %). The coupling now uses the outward normal of the adjacent air on
  every edge, from the mesh, and the same formulation in every air region: energy balance exact to
  1e-10, radiated powers positive, swept volume exact. Speaker response: up to ±2 dB in front, +6 dB
  behind. New verification tests.
- Library material `SolidGlue` (cured epoxy): its Rayleigh fit (α = 8e-5 1/s, β = 1.2e-7 s) gave a loss
  factor of 1e-4 – 8e-4 instead of its own 0.03; now the fit of η = 0.03 at 100 Hz and 1 kHz
  (α = 17.136 1/s, β = 4.34e-6 s). Results of models with Rayleigh-damped glue change (damping only).
- PML layers grow along the outward normal of the air they bound (from the geometry). The former rule
  pointed them away from the centroid of the drawing, which put a layer inside its air when the
  drawing extended beyond it (e.g. a structure above a top PML); the models of the examples were not
  affected (identical meshes and operators).
- Library materials `Rubber` and `PhenolicCloth`: their Rayleigh fits did not follow their own loss
  factor (Rubber fitted at 50 Hz–1 kHz, 0.086 instead of 0.15 at 100 Hz; PhenolicCloth about twice too
  damped everywhere). Now the fits of η at 100 Hz and 1 kHz like the other materials: Rubber (85.6798,
  2.1703e-5), PhenolicCloth (39.9839, 1.0128e-5). Damped results of models using `lp.Rayleigh()` on them
  change (speaker: lower modal damping where the spider works).
- `lp.Transient` ignored hysteretic damping (`lp.Hysteretic`, a loss factor that has no time-domain form):
  those regions ran undamped without a warning. It now raises an error pointing to `lp.Rayleigh`.
- `MultiDriver.surface` called a function that had moved (removed; use `DriverResponse.surface`).

### Removed
- The former packages (`Studies`, `Plotter`, `Files_Loader`, `Files_Saver`, `SubDomains`, `Interfaces`,
  `Meshing`, `assembly`, `SimObjects`, …) and the `KMP_DUPLICATE_LIB_OK` workaround.

## [0.0.11] and earlier

The former API (`Problem`, `DomainSpec*`, `EigenStudy`, `FreqStudy`, `TimeStudy`, `Plotter`).
