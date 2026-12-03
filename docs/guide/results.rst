Results
=======

Every study returns a :class:`Results <loudpy.Results>` object; ``lp.load`` reads the same object
back from a file (or a folder, a glob or a list of files of one sweep).

.. code-block:: python

   res = lp.load("results/sweep.h5")
   res                                  # summary: kind, entries, fields, blocks
   res.frequencies                      # NumPy array (res.times for transients)
   res.names                            # fields: "u" (displacement), "p" (pressure), "v", "a"

Evaluating results returns **labelled data**: the values with their coordinates, their
quantity and their unit. They plot themselves in the loudpy style and convert to NumPy, pandas
and files (:doc:`postprocessing`).

Where: points, arcs, lines, named parts
---------------------------------------

Every ``at=`` argument takes a point or a *selection* (like the cut points and cut lines of commercial FE software):

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - ``at=``
     - evaluates at
   * - ``(0.0, 0.3)``
     - one point, (r, z) in 2D or (x, y, z) in 3D
   * - ``lp.Points([(0, .3), (.1, .3)], labels=[...])``
     - several points: a ``point`` dimension
   * - ``lp.Polar(0.3, 30)``
     - 0.3 m from the origin, 30° from the axis
   * - ``lp.Arc(0.3, range(0, 91, 2))``
     - the same for several angles: an ``angle`` dimension [°]
   * - ``lp.Line((0, .05), (0, .5), n=100)``
     - along a segment: an ``s`` dimension (distance [m])
   * - ``lp.Plane(origin, u, v, n=(60, 60))``
     - a grid on a plane (``lp.Plane.through(center, normal="x", size=(0.6, 0.8))`` in 3D): two dimensions named
       after the axes they run along (``r``, ``z`` / ``x``, ``y``, ``z``), NaN outside the mesh — a pressure map, a
       cut through a 3D scene

In 3D, ``lp.Arc(R, angles, center=..., axis="z", toward="x")`` sets the plane of the angles (0° along
``axis``, 90° along ``toward``). Values are interpolated with the elements of the mesh themselves (any
order, triangles, quadrilaterals, tetrahedra, curved cells: exact for the FE field); a point outside
the mesh takes the value of the nearest node.

Evaluations
-----------

.. code-block:: python

   res.spl(at=(0.0, 0.3))                       # Data: SPL [dB re 20 µPa] over f (RMS)
   res.spl(at=lp.Arc(0.3, range(0, 91, 2)))     # Data over (f, angle): directivity
   res.baffle()                                 # z of the baffle's front face, from the mesh (None: free field)
   res.directivity(0.3, range(0, 91, 2))        # SPL over (f, angle) around (0, baffle), mirrored: −90 … 90°
   res.pressure(at=lp.Line((0, .05), (0, .5)))  # complex pressure over (f, s)
   res.displacement(at=(0, 0), component="z")   # u_z over f (complex amplitude)
   res.velocity(at=..., component="z")            # jω u (harmonic) or the stored v (transient)
   res.acceleration(at=..., component="z")        # −ω² u, or the stored a
   res.probe("u", at=...)                         # any field; vector fields: a "component" dimension
   res.impedance()                              # U / I_coil over f (voltage drive) [Ω]
   res.scalar("I_coil")                         # any per-entry quantity as Data
   res.arrays()                                 # plain NumPy arrays (values, fields, meshes, per-entry)

On a named boundary or region
-----------------------------

``lp.On(name)`` is a place too: a boundary of the model (its items: ``"coil1"``, ``"fluidstructure1"``, stored with
the results) or a region (``"cone"``, or a selector of domains) — the values there for every entry, as commercial FE software scopes a
result to a named selection, averages or integrates over a boundary:

.. code-block:: python

   res.probe("u", at=lp.On("fluidstructure1"))          # u over (mode | f, s, component): s along the boundary [m]
   res.displacement(at=lp.On("coil1", reduce="mean"), component="z")   # the coil's mean u_z per entry
   res.pressure(at=lp.On("front", reduce="integral"))   # ∫ p dA over the surface of revolution [Pa·m²]
   res.probe("u", at=lp.On("cone", reduce="max"))       # the largest |u| in the cone per entry
   res.probe("u", at=lp.On("cone"))                     # over the region's nodes ("node" dimension)
   res.nodes_on("fluidstructure1")                      # node_tags, r, z, s, piece: the same order

Along a boundary the nodes follow its edges from the end nearest the axis (the smaller ``r``: ``s`` runs outwards; a
boundary of several separate pieces: one after the other, in the order of their starts, ``piece`` tells them apart).
The data keeps the parts the line runs over: ``d.meta["parts_along"]`` = ``[[s_start, s_end, name], …]``, a run per
domain it lies on (named by the model's region item: ``"cone"``, ``"surround"``), and its curve draws them — dotted lines
where the part changes, the names on top (``loudpy.plot.draw.part_marks``). ``reduce`` is ``"mean"`` or ``"integral"`` over the surface (boundary) or volume (region)
of revolution, weight ``2πr dA`` (quadratic edges by Simpson's rule, quadratic triangles by their mid-edge nodes), or
``"max"`` (the largest modulus). Checked against the geometry: a boundary's surface ``2π∫r ds`` (0.2 %), a region's
volume by Pappus (0.5 %), a region's maximum against the field restricted to it. A sweep meshed per frequency band
(``remesh=lp.PerWavelength(bands=…)``) is read node by node at the first band's nodes, the other bands' fields
interpolated there (in their elements); reduced values are each band's own.

In a **3D scene**, ``lp.On`` names a surface of the air's FE mesh (``"walls"``, ``"ground"``, ``"openings"``, a
driver's wet faces; ``res.air_surfaces``) or a driver by its name (its wet faces there), the pressure kept with the
results (``solve(…, store=)``): the values at the surface's nodes (a ``"node"`` dimension), or reduced over its area
(``"mean"``, ``"integral"``: quadratic triangles by their mid-edge nodes; ``"max"``). Each node's coordinates come
with the values (``Data.meta["positions"]``) and ``Data.to_csv(path, layout="rows")`` writes one row per entry and
node — frequency, node, x, y, z, the value (re, im):

.. code-block:: python

   walls = res.pressure(at=lp.On("walls"))                            # over (f, node)
   res.pressure(at=lp.On("woofer", reduce="mean"))                    # the mean pressure on the woofer's faces
   walls.to_csv("walls.csv", layout="rows")                           # f, node, x, y, z, p re, p im

A scene in a **room** (its air as modes): the room's walls, ``"room walls"`` or one of them (``"room floor"``,
``"room front"`` …), the pressure there from the room's modes. A **driver's own parts** — its regions and boundaries
from its 2D model, ``"<driver> <part>"`` (``"woofer dustcap"``, ``"woofer coil"`` …, ``res.driver_parts()``) —
give its displacement, velocity and acceleration over frequency (``u_r, u_z, u_θ`` in the driver's frame at θ = 0),
and over the modes of a scene (``lp.Modes(scene)``: each mode's frequency, damping ratio and Q in the exports). The
modes of a scene's walls (``lp.Modes(scene, physics="walls")``) are read on the walls or one panel:

.. code-block:: python

   res.pressure(at=lp.On("room floor", reduce="mean"))               # the mean pressure on the room's floor
   res.displacement(at=lp.On("woofer dustcap", reduce="mean"), component="z")   # the dust cap's mean u_z
   lp.Modes(scene).solve(f_max=1500).displacement(at=lp.On("woofer coil", reduce="mean"))   # per mode

**Several parts, clicked curves, the model's names.** ``lp.On([a, b])`` is the union of several boundaries (or of
several regions; a boundary with a region is refused): its integral is the sum of theirs when they share no edge.
A curve no item names — clicked in the interface — is a place by its segments, ``lp.On("rim", curves={"rim":
segments})`` with ``segments`` an ``(m, 2, 2)`` array of ``(r, z)`` end points: the cell edges lying on it, on every
band's mesh. ``groups={"name": [mesh groups]}`` does the same for domains. A model's region items are places by
their names (``"cone"`` for its domain ``"surface_4"``: the item's selector read back from the result file, parsed and
never run). In a 3D scene, a driver's ``"<driver> wet rear"`` and ``"<driver> wet front"`` are the faces it couples
to the air (their area that of the coupled profiles; the rear without the piece along the rigid frame, which does
not move). Several air surfaces, room walls or parts of one driver form one place the same way.

.. code-block:: python

   res.displacement(at=lp.On(["cone", "dustcap"], reduce="integral"), component="z")
   res.displacement(at=lp.On("woofer wet front", reduce="mean"), component="z")      # a scene: the coupled face

A scene's parts are places of their own quantities too (:doc:`plotting`): the coil current, the electrical impedance
and the coil excursion of a driver (``{"kind": "on", "name": "woofer"}``; none named: the first driver), the volume
velocity of the drivers, the walls or one panel (``"drivers"``, ``"walls"``, ``"panel back"``), the walls' RMS
normal displacement (``"wall displacement"``, on the walls or one panel).

**Exporting only what is chosen.** An export writes what it names, nothing else — an ``lp.ExportSpec`` (below,
"Exports"), or a plot kept with ``"export"`` (read as one) — ``lp.plot.export_spec(res, spec, folder)`` (the
interface's Results ▸ Exports):

.. code-block:: python

   lp.plot.export_spec(modes, {"quantity": "displacement", "component": "z",       # each mode's mean u_z on a boundary
                               "where": {"kind": "on", "name": "coil1", "reduce": "mean"},
                               "export": {"format": "CSV", "file": "coil_modes"}}, "exports")
   lp.plot.export_spec(res, {"quantity": "displacement", "where": {"kind": "on", "name": "fluidstructure1"},
                             "export": {"format": "CSV", "file": "front", "layout": "rows"}}, "exports")

With modes, each mode's frequency, damping ratio ζ and quality factor Q = 1/(2ζ) are written beside its values (CSV
columns ``f [Hz]``, ``zeta``, ``Q``; MAT variables); ``layout="rows"`` writes one row per entry and node with the
node's coordinates (r, z; x, y, z) for CSV and text — what a spreadsheet or another program reads directly; the
default layout (a row per entry) writes each point's coordinates in header lines above its column. ``"values"``
says how complex values are written: ``"as shown"`` (the plot's display), ``"real and imaginary"``, ``"modulus and
phase"`` or ``"dB and phase"`` (phase in degrees; dB re 20 µPa RMS for a pressure). A field at every entry in one
file: ``{"quantity": "field", "field": "u", "export": {"format": "CSV (one file)", "entries": "every entry",
"layout": "rows" | "columns"}}`` — a row per entry and node, or a row per node with a column per entry (the entry's
frequency, or a mode's f, ζ, Q and order m, in header lines above the columns).

Derived fields
--------------

.. code-block:: python

   res.field("strain", f=200)        # (ε_rr, ε_zz, γ_rz, ε_θθ) at the nodes (axisymmetric, m = 0)
   res.field("stress", f=200)        # σ = D(E, ν) ε of each region [Pa]; .component("tt") hoop stress
   res.field("von_mises", f=200)     # [Pa]; harmonic: the maximum over the cycle
   res.field("v", f=200)             # jω u (harmonic); "a": −ω² u
   res.field("particle_velocity", f=500), res.field("intensity", f=500)   # −∇p/(jωρ), ½ Re(p v*) [W/m²]

Gradients come from the elements (isoparametric, any order), averaged at the nodes shared by several
elements. The material data (E, ν, ρ of each mesh group) are stored in the result file (format 3), so a
reloaded file is enough; ``loudpy.results.derived`` has the same functions for any Field. Checked against
analytical fields: uniform and quadratic displacements (exact strain and stress), rigid motion, a
quadratic pressure (exact velocity), a plane wave (intensity ``|p|²/(2ρc)`` within 0.2 % with P2, kh = 0.08).
Inside a PML the air quantities are not physical.

Derived values
--------------

.. code-block:: python

   res.volume_velocity(on="front")                      # Q = ∫ jω u·n dA [m³/s], n out of the structure
   res.radiated_power(on="front")                       # ½ Re ∫ p* jω u·n dA [W] through a boundary
   res.radiated_power(radius=0.15, center=(0, z_b), baffle=z_b)   # flux of ½ Re(p v*) through a sphere
   ts = res.thiele_small(on="front")                    # voltage drive: fs, Mms, Cms, Rms, Qms, Qes, Qts, Sd, Vas

Boundary integrals use the curved edges with ``dA = 2πr ds``. The Thiele–Small parameters fit the
motional impedance ``Z − (Re + (jω)ⁿ Le)`` as one moving mass (Mms, Cms by least squares of its inverse
around the peak, Rms at fs); ``Sd = |Q| / |v_coil|`` at fs, ``Vas = ρc² Sd² Cms``. Checked: a rigid
translation sweeps exactly π r_max²; the power through the front interface equals the coupling
operator's (10⁻¹¹) and the flux through a sphere in the air (10⁻⁴); a lumped driver's parameters are
recovered to round-off.

ParaView: ``res.export("series.pvd")`` writes one ``.vtu`` per entry and per mesh, with the frequency,
time or mode as the time step.

Far field
---------

A 2D model computes the air in a finite domain. ``res.far_field`` gives the pressure **outside** it,
radiated into free space (or in front of an infinite rigid baffle), from the result alone: the
Kirchhoff–Helmholtz integral of p and ∂p/∂n over a sphere around the loudspeaker (a meridian arc of
the air mesh, revolved).

.. code-block:: python

   ff = res.far_field(lp.Arc(1.0, range(0, 91, 5), center=(0, z_b)),   # 1 m, directivity
                      radius=0.2, center=(0, z_b), baffle=z_b)          # sphere in the air; baffle plane
   ff.spl()                                                            # Data over (f, angle)

The sphere must lie in the physical air (not in a PML) and enclose the loudspeaker; the points must be
outside it. Checked against analytical monopoles (free field and baffled: 3·10⁻⁴ at 1 kHz with 1 cm
P2 elements) and against the FE field inside the mesh. 3D scenes: ``res.far_field(at)`` uses the exact
DtN expansion stored in the file.

SPL is **RMS** everywhere in loudpy (``|p| / √2``; ``rms=False`` for peak amplitudes).
``lp.spl(p)`` converts any complex amplitudes.

Fields on the mesh
------------------

.. code-block:: python

   p = res.field("p", f=1000)           # Field: values on the mesh at the nearest frequency
   p.values, p.mesh, p.coordinate       # NumPy arrays, geometry.Mesh, 991.9 (Hz)
   p.spl(), p.magnitude(), p.real, p.phase()
   u = res.field("u", f=1000)
   u.component("z")                     # one component (r, z, theta)
   u.at_phase(0.3)                      # instantaneous real field Re(u e^{iφ})
   u.restrict("surround")               # the field on some regions
   u.at((0.0, 0.03)), u.at(lp.Line(...))  # values at a point / along a selection
   coords, values = u.at_nodes(res.boundary("wet_front"))

Modes
-----

.. code-block:: python

   modes = lp.load("modes.h5")
   modes.frequencies, modes.zeta        # NumPy arrays
   modes.table()                        # pandas DataFrame: set, order m, f, ζ
   modes.mode(3)                        # Field: the shape of mode 3
   modes.order(1)                       # the modes of azimuthal order 1 (Fourier modes)
   modes.set("fsi")                     # one mode set of a file holding several
   modes.mode(3).revolve()              # 3D surface (pyvista) of the mode, its order m applied

Saving
------

One convention for scripts and the interface: a simulation's results go to
``<folder>/results/<simulation>/<study>_<stamp>.h5``, stamped with what made them.

.. code-block:: python

   study.save(HERE, name="voltage_sweep")          # results/<simulation>/voltage_sweep_20261125_101500.h5
   res.save(HERE, name="voltage_sweep")            # the same for results in hand
   res = lp.load(HERE, study="voltage_sweep")      # the newest result of that study
   lp.NewestResult(HERE, "voltage_sweep").path()   # its file (found each time: what a document names)
   res.provenance                                  # {"study", "simulation", "fingerprint"}
   study.solve(freqs, store=lp.result_path(HERE, "fr", study))   # a scene streams its result there, stamped

The simulation is the folder's document name (``<name>.loudpy.json``), else the folder's name; when the document holds
the study, the stamp carries its fingerprint and the interface (or ``lp.Workspace``) says whether the result is
current. ``study.save(path, **metadata)`` / ``res.save(path)`` with a file path write that file. Both write the
:doc:`loudpy result format 3 <file_format>` (formats 2 and 1 are still read); the metadata come back in ``res.meta``.

Every export goes through one function, by the file's suffix: ``lp.export(obj, path)`` — Data (.csv .nc .mat
.npz), several curves (a column each), a table, a Field (.vtu .html .csv .mat .npz, .gif / .mp4 for a harmonic field),
results (.mat .npz .pvd .vtkhdf .h5), a 3D view, a matplotlib figure; ``lp.results.exporters.formats(obj)`` lists what
an object offers, and a new format is one ``register`` entry. Large 3D
fields are read lazily (only the rows asked for are read from disk).

Exports: any data, one file or several
--------------------------------------

An export is plain data, ``lp.ExportSpec`` — what (**items**: quantities or FE fields, each like a plot's "what"),
where (**places**: points, lines, arcs, planes, named parts, several parts together, clicked curves — a plot's
"where" each), at which **entries** (every frequency, mode, time step or sweep run, a list, a range, the modes of one
azimuthal order: only entries the study computed, never interpolated) — and how it is written:

.. code-block:: python

   spec = lp.ExportSpec(
       items=[{"quantity": "displacement", "component": "z"}, {"quantity": "velocity", "component": "z"}],
       places=[{"kind": "on", "name": ["cone", "dustcap"]}, {"kind": "on", "name": "wet front", "reduce": "mean"}],
       entries={"f": {"from": 100, "to": 2000}},
       values="db/phase",          # "as shown" · "re/im" · "abs/phase" · "db/phase" · "complex" (MAT, NumPy, HDF5)
       layout="long",              # a row per entry and point · "by point" · "by entry"
       format="CSV",               # CSV · TSV · MAT · NumPy · HDF5 · netCDF · FRD · ZMA · PVD · VTKHDF
       file="{result}_motion", split=[])          # split=["place"] · ["entry"] · ["item"]: a file each
   spec.write(res, "exports")      # the files
   spec.gather(res)                # what they hold: lp.Table(s)
   lp.exports.options(res, spec)   # the choices that work with the others, and why the others do not
   lp.exports.preview(res, spec)   # the first rows as written

Each item is evaluated on each place where it is defined, by the plot pipeline (the numbers a plot shows at each
entry); where it is not (a field on a part), it is left out and the file's header says so. Items over the same
entries share one table, a sheet per place; a field item is written on its whole mesh at every entry (a sweep meshed
per frequency band: each entry on its band's mesh). A sweep's runs come one after the other, each run's parameters
with its entries; modes carry their frequency, damping ratio ζ, Q = 1/(2ζ) and azimuthal order m.

**An SPL's phase.** An SPL item written with its complex values (re/im, abs/phase, dB/phase, complex) is written
from its pressure: dB and phase gives the SPL and the pressure's phase; "as shown" writes the SPL alone.

**FRD and ZMA** are the text files crossover and box design tools read: f [Hz], level [dB] (a pressure: its SPL re
20 µPa RMS), phase [°]; f [Hz], \|Z\| [Ω], phase [°]. One curve per file (one quantity at one point, a part reduced,
or an impedance): their values and layout are fixed, several places are split into a file each. Their ``*`` lines
are comments those tools skip; ``lp.read_table`` reads the file back.

**Fields and ParaView.** An item ``{"quantity": "field", "field": "u"}`` is the field on its whole mesh at every
entry (each component a column; fields on one mesh share a sheet, named by the mesh). PVD (a ``.vtu`` per entry and
mesh, listed by a ``.pvd``) and VTKHDF (one file per mesh) write it for ParaView, every entry a time step; values on a
line or at a point have no cells, and these formats say so. ``{"quantity": "entries"}`` is the entries alone: a mode
table (number, f, ζ, Q, m), the frequencies, a sweep's runs.

**Presets.** ``lp.exports.presets(res)`` — "Frequency response (FRD)", "Impedance (ZMA)", "Directivity (angle ×
frequency)", "Mode table", "Every mode shape (ParaView)", "Whole result (HDF5)" — are ExportSpecs with a name, those
that apply; ``lp.exports.whole(res, format)`` is every field at every entry, what ``res.export(path)`` writes by the
path's suffix (.mat, .npz, .nc, .pvd, .vtkhdf; .h5: ``res.save``).

**The layouts.** ``"long"``: a row per entry and point (the entry, its info, the place, the point's ids and
coordinates, the values) — any number of places, items and meshes. ``"by point"``: a row per point, a column per
entry (each column's entry in header lines above it). ``"by entry"``: a row per entry, a column per point (each
column's point, its ids and coordinates, in header lines above it). ``include`` drops the coordinates, the entry
info, the ids or the header.

**lp.Table and its formats.** What an export holds is an ``lp.Table`` — entries (their keys: the coordinate and its
info), sheets (a place's points: ids, coordinates, a mesh's cells; its columns, read one entry at a time when they
come from fields), the header's lines. ``Table.of(data)`` (also a Field, curves, rows) makes one of what exists;
``table.write(path, shape)`` writes it in any format of ``loudpy.results.formats``, each of which says what it can
take (complex numbers, several places, layouts, streaming: CSV, TSV and HDF5 write one entry at a time, any size), so
the choices offered are read from it. ``lp.read_table(path)`` reads a file loudpy wrote back to the same table (its
header holds the structure): the tests write every export offered and read it back to the same numbers.
