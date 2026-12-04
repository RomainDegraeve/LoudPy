Plotting
========

Figures come from the results themselves: every :class:`Data <loudpy.Data>` and
:class:`Field <loudpy.Field>` has a ``plot()`` method, and :mod:`lp.plot <loudpy.plot>` composes
them. The structure follows the results tree of commercial FE software — *where* (a selection: point, arc, line, the
mesh), *what* (a quantity with its unit), *how* (a plot kind) — with the brevity of xarray / pandas.

.. code-block:: python

   res.spl(at=(0, 0.3)).plot()                          # curve: SPL over frequency (log axis)
   res.spl(at=lp.Arc(0.3, [0, 30, 60])).plot()          # one curve per angle, legend "θ = 30°"
   res.spl(at=lp.Arc(0.3, range(0, 91, 2))).plot()      # frequency × angle colour map
   d.normalize(angle=0).plot(kind="map", contours=[-6, -3])   # re on axis, iso-lines
   d.sel(f=[500, 2000, 8000]).plot(kind="polar")        # polar diagram
   res.field("p", f=1000).plot()                        # SPL on the r–z section
   res.field("u", f=1000).plot(deformed=True)           # |u| on the deformed structure
   res.field("p", f=1000).plot(mirror=True)             # the full section −r ... r
   modes.mode(3).plot("z")                              # one component
   lp.plot.modes(modes.order(0), n=12)                  # grid of mode shapes
   lp.plot.mode_chart(modes, y="order")                 # f against the azimuthal order (colour ζ)
   lp.plot.coupled_modes(modes.set("fsi"), [0, 3, 7])   # pressure in the air + deformed structure
   lp.plot.directivity(res, f=[1000, 4000])             # polar SPL re on axis; 2D: around the baffle, ±θ
   lp.plot.boundary(field, res.boundary("wet_front"))   # deformed boundary profile
   lp.plot.animate(trans, "u.mp4")                      # animation (transient, or a harmonic field)

Every function draws on ``ax=`` when given (a new figure otherwise) and returns the axes; labels
come from the quantity (``"Sound pressure level $L_p$ [dB re 20 µPa]"``, ``"Frequency $f$ [Hz]"``),
so several Data on one axes stay consistent:

.. code-block:: python

   fig, ax = lp.plot.figure("tall", 2, 1, sharex=True)  # standard sizes, constrained layout
   res.spl(at=lp.Arc(0.3, [0, 30, 60])).plot(ax=ax[0])
   u = res.displacement(at=(0, 0), component="z")
   lp.plot.line([u.rename(label="u"), u.velocity().rename(label="v")], ax=ax[1])
   lp.plot.save(fig, "plots/response.pdf")

Plot conventions
----------------

* frequency on a log axis with 20, 50, 100 ... 1k ticks; complex amplitudes shown as moduli
* moduli of physical amplitudes (displacement, pressure, impedance...) over frequency on a log axis
  when they span more than 1.5 decades; levels (dB), phases, ratios and signals on a linear one
* relative levels (``normalize``) on a −40 ... +6 dB range
* fields: smooth shading on the P2 triangles split through their mid-side nodes, region outlines,
  equal aspect, colour bar with the quantity; SPL maps on the 50 dB below their top (``range_db``)
* signed fields (``"real"``, ``"imag"``, ``"instant"``) on a symmetric diverging map
* deformed shapes: the peak displacement 5 % of the mesh size (``scale``), the rest shape dashed

3D views
--------

3D figures are pyvista scenes rendered into matplotlib axes, so they share the fonts, colormaps
and colour bars of the 2D figures.

.. code-block:: python

   v = lp.plot.View3D(size=(900, 700))
   v.add(modes.mode(5).revolve(), scalars="|u|", clim=(0, 1))     # a mode revolved in 3D
   v.view("xz", azimuth=35, elevation=25).show()
   res.field("p", f=500).plot(cut=((-1, 0, 0), (0.1, 0, 0)))      # a 3D field, cut open
   scene_res.plot(470)                                             # a 3D scene result: six default views

A scene result (lp.Scene with an FE air domain) plots itself: ``scene_res.plot(f)`` shows the SPL on the
ground, the walls and a cut plane on one colour scale, iso-SPL lines, the dashed outline of the removed part
and the deformed drivers at one instant and one scale. By default it uses six cameras around the cabinet
(:func:`lp.plot.default_cameras <loudpy.plot.default_cameras>`: front left, front right, side, from above, rear,
close-up on the driver) and the vertical plane through the first driver's axis as the cut; choose with
``cameras=["from above", …]`` (default cameras by name) or ``{name: lp.plot.Camera(…)}``, and ``cut=None``
(the whole scene) or ``cut=(normal, origin)``. ``scene_res.view(f, camera)`` is one of them as a View3D; it
also takes ``cut=("y", 0.2)`` (the plane across x, y or z at a value: the half x < value, y > value or z > value
removed, "-y" the other half, the camera on the removed side), ``surfaces=`` (which of
``scene_res.air_surfaces`` carry the SPL: the ground, the walls, the openings by default) and ``points=``,
``arcs=`` (observation points and ``lp.Arc`` arcs drawn as spheres and tubes, the camera backing off to show
them). With elastic walls, ``scene_res.wall_view(f, panels=[…])`` draws the walls deformed and coloured by their
normal displacement (``loudpy.plot.scene3d.wall_mode_view(modes, k)``: a wall mode), and
``scene_res.balloon_view(f)`` the directivity balloon on the half sphere above the ground. The
building blocks (``view3d.tet_grid``, ``tri_surface``, ``clip``, ``isolines``, ``edges``, ``dashed``) are in
:mod:`loudpy.plot.view3d`.

Saving and turning 3D views
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Any 3D view is a :class:`lp.plot.View3D <loudpy.plot.View3D>`. ``.plot()`` draws a result into a figure;
``.view()`` gives the same 3D view as an object to save in the format the reader needs, or to turn in a window:
``field.view(cut=…)`` (a 3D field, or a 2D displacement revolved) and ``scene_res.view(f, camera)``; or build
one by hand.

.. code-block:: python

   v = res.field("u", f=1000).view(sweep=1.5 * np.pi)       # 2D result: the structure revolved, |u|
   v = scene_res.view(500)                                   # a scene result, cut open (default camera)

   v.save("view.png")      # .png .jpg .tif .pdf .svg: the figure (image at 2 × size, colour bars, title), 300 dpi
   v.save("view.html")     # interactive viewer in one self-contained file (any browser, no server, no package)
   v.save("view.glb")      # glTF 3D model with its colours (.gltf / .glb): Blender, PowerPoint, Windows 3D viewer,
                           # web viewers
   v.save("view.vtm")      # the datasets with their values (ParaView: File > Open)
   v.interactive()         # a window to turn, zoom and pan (in Jupyter: inline with pyvista's notebook backend)
   v.plotter()             # the pyvista Plotter itself, to go further

The HTML file shows every surface of the view with its own colours (SPL and the drivers' ``|u|`` side by side) and the
first colour bar; lines (iso-lines, edges) are left out. Any 3D view saves this way — a scene's
(``res.view(f)``, a ready-made "3D view" plot), a field's (``field.view()``) or the structure revolved
(``style={"revolve": 270}``).

A plot as plain data
--------------------

:class:`lp.plot.PlotSpec <loudpy.plot.PlotSpec>` describes a plot as plain data (JSON): a quantity, where it is
evaluated, the dimensions plotted, the values of the others and how it is shown. Resolved on results it slices the
named dimensions of the labelled data (as xarray does) and turns every dimension that is not plotted into a
*control* — a slider over the frequencies, the times, the modes, the runs of a sweep or the phase of a harmonic field;
a choice among names — that a program can step, play or show as a widget (the interface generates its sliders from
them):

.. code-block:: python

   spec = lp.plot.PlotSpec(quantity="spl", where={"kind": "arc", "radius": 0.5, "to": 180, "center": [0, 0.03]},
                           axes=["angle"], view="polar", at={"f": 1000.0})
   out = spec.resolve(res)             # out.data: Data over angle; out.controls: [Control f (index at 1000 Hz)]
   out.plot()                          # the same in matplotlib, loudpy's style
   spec.step(res, "f", +1)             # the next frequency (a player wraps round)
   spec.animate(res, "f", "polar.gif") # every frequency in turn (.gif, .mp4)
   lp.plot.PlotSpec(quantity="field", field="u", style={"show": "instant"}).animate(res, "phase", "u.mp4")
   spec.to_dict()                      # kept with a simulation: lp.Document(...).plots

One pipeline
~~~~~~~~~~~~

Every spec is resolved by the same steps, whatever the results (modes, frequency responses, transients, sweeps, 2D and
3D scenes), the quantity or the view — and exports reuse them, so what can be plotted can be exported:

1. **what** — a quantity (:mod:`loudpy.plot.catalog`: SPL, pressure, displacement, velocity, acceleration, impedance,
   a scene's coil current, coil excursion and volume velocity, or an FE field at one entry: u, v, a, p), evaluated
   whole at a place (:mod:`loudpy.plot.where`): a point, a line (dimension ``s``), an arc (``angle``), a plane (two
   dimensions: ``r``–``z`` in 2D, a cut ``y``–``z`` through a 3D scene; NaN outside the mesh), a named part
   (``{"kind": "on", "name": "coil1", "reduce": "mean"}``: a boundary or region in 2D, a surface of a scene's air
   or a driver in 3D, a driver or a panel for the quantities of a part — none named: the first; :doc:`results`);
2. **transform** (optional) — ``"spectrum"``: the FFT of a time signal; ``"impulse"``: the impulse response of a
   frequency response (resolution: the lowest computed frequency);
3. **component** of a vector — ``"r"``, ``"z"``, ``"theta"`` (``"x"``, ``"y"``, ``"z"`` in 3D), ``"magnitude"`` (its
   length) or ``"vector"`` (all of them: a curve each, arrows on a field);
4. **show** (:mod:`loudpy.plot.display`) — ``abs``, ``real``, ``imag``, ``phase``, ``db`` (dB re 1 unit), ``spl``
   (a pressure only), ``instant`` (Re(x e^{iφ}): a phase control 0…359° in 1° steps, the rolling phase; a movie of
   it takes a frame every 15°), ``auto``;
5. **view** — among those the data's dimensions allow (curve, table, map, polar, balloon, Bode, Nyquist, field; a
   scene's pressure also ``view3d``: the scene in layers — the SPL on a cut through the air and on its surfaces, the
   drivers deformed, the elastic walls deformed and coloured by their normal displacement, styles ``cut``
   (``"driver"``, ``"x"`` … ``"-z"``, ``"none"``), ``cut_at``, ``surfaces``, ``walls``, ``range_db``,
   ``deform_scale``, ``layers`` (``"pressure and displacement"``, ``"pressure"`` alone — the drivers grey at rest —
   or ``"displacement"`` alone — the air's edges kept) — one View3D for the interface, the figures and the
   exports); every other dimension becomes a control.

The choices are read from the data, never from a fixed list: :func:`lp.plot.spec.options(res, spec)
<loudpy.plot.spec.options>` gives, for every setting, the choices that work with the others (a real transient offers
no imaginary part, a displacement no SPL, a scalar no component, a frequency response Bode and Nyquist), and
:func:`lp.plot.spec.every_spec(res) <loudpy.plot.spec.every_spec>` every combination results offer. The tests resolve,
show and export every one of them on results of every kind (``tests/test_plot_contract.py``), so a program that offers
only these choices offers nothing that fails.

``spec.pages(res, dim, "modes.pdf", per_page=4)`` writes a PDF of the spec at every value of one of its controls —
each mode, frequency, time step or run (the phase: a page every 15°) — one drawing a page or several (a grid: 4 is
2 × 2, 6 is 3 × 2), each titled where it stands (a mode: its frequency and azimuthal order): many mode shapes, fields,
maps or polars in one document. A movie of the same walk: ``spec.animate(res, dim, "modes.mp4")``.

A plot whose kind is fixed (a curve stays a curve: the interface's plots) asks ``options(res, spec, keep_view=True)``:
only the choices under which its view still applies — a polar offers the arc among the places and only quantities
drawn at places, a Bode plot no SPL (a level is real), no magnitude and no impulse response.
:func:`lp.plot.spec.views_of(res, spec) <loudpy.plot.spec.views_of>` tells the views of a spec without interpolating a
field (from its place's dimensions, the solved axis after its transform, the component; options() evaluates the spec,
seconds on large results), and :func:`lp.plot.spec.fit_view(res, spec) <loudpy.plot.spec.fit_view>` changes a spec as
little as needed for its view to apply (the component, then the transform, then the kind of place) — after a change of
quantity.

.. code-block:: python

   P = lp.plot.PlotSpec
   P(quantity="pressure", where={"kind": "plane", "origin": [0, -0.05], "u": [0.15, 0], "v": [0, 0.25]},
     view="map", style={"show": "instant"})                     # a pressure map at a phase of the period
   P(quantity="displacement", where={"kind": "point", "point": [0, 0.01]}, transform="spectrum")    # transient
   P(quantity="impedance", transform="impulse")                 # impulse response of the impedance
   P(quantity="displacement", where={"kind": "point", "point": [0, 0.01]}, component="vector")     # u_r and u_z
   P(quantity="field", field="a", component="vector", style={"deform": True})   # arrows on the deformed shape
   P(quantity="field", field="p+u", style={"show": "instant", "deform": True})  # the pressure and the structure
   P(quantity="field", field="p", where={"kind": "plane", ...})  # a 3D scene's pressure field cut by a plane
   lp.plot.spec.options(res, {"quantity": "displacement"})     # {"where": [...], "component": [...], "show": [...]}

Field ``"p+u"`` (2D results with both fields) draws the pressure in the air with the structure on top, deformed with
``deform``; it is framed on the structure. The structure has its own colours: ``structure_component`` (``magnitude``,
``r``, ``z``), ``structure_show`` (``abs`` by default, ``real``, ``imag``, ``phase``, ``db``, ``instant``: the phase
control then moves it and its colours, whatever the pressure shows), ``structure_cmap`` and its own colour bar
(``structure_colorbar``). A plane place on a 3D field cuts its view.

The structure revolved in 3D (``style={"revolve": 270}``, a 2D displacement) is coloured by the component and show
asked (``"vector"``: the magnitude with arrows), with its outline drawn — a circle at each corner of the section and
where two parts meet, and the outline of the cut faces — so its shape reads even at rest.

Drawn at one instant, a field keeps its complex amplitudes: ``Resolved.frames()`` (and ``structure_frames()``,
``view3d.revolved_layers(…).frames``) give the points and values of any phase without resolving again
(:mod:`loudpy.plot.frames`: a frame is cos φ · Re x − sin φ · Im x) —
what a player needs to show several frames a second; the colour range is the one of the whole period.

Ready-made plots and exports
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`lp.plot.presets(res) <loudpy.plot.presets.presets>` gives the ready-made plots of results — SPL on the axis,
directivity (polar, map), SPL and instant pressure maps on a plane, the pressure field (rolling phase), pressure and
structure, the structure deformed (with arrows), displacement / velocity / acceleration at a point and along the
radiating surface, the impedance (Bode, Nyquist, impulse response), impulse responses, a transient's spectrum, mode
shapes … — those that apply, as PlotSpec dicts (a starting point: every setting can be changed). An export is an
``lp.ExportSpec`` (:doc:`results`, "Exports"); a plot's data is ``lp.ExportSpec.from_plot(spec)``, and
:func:`lp.plot.export_spec(res, spec, folder) <loudpy.plot.spec.export_spec>` writes either (a plot kept with
``"export": {"format", "file", "entries"}`` is read as an ExportSpec). ``lp.exports.presets(res)`` gives the
ready-made exports: a frequency response (FRD), an impedance (ZMA), a directivity table, a mode table, every mode
shape (ParaView), the whole result.

Plots kept with a study
~~~~~~~~~~~~~~~~~~~~~~~

A study of a simulation's document may keep its plots — plain PlotSpec dicts, the same as above — in its ``"plots"``
(``.loudpy.json``); the document checks them, and its generated script draws and saves them after the study runs
(``plots/<study>/<name>.png``; its exports in ``exports/``) with :func:`lp.plot.save_plots(res, plots, folder,
exports=…) <loudpy.plot.spec.save_plots>` (a plot that cannot be drawn on these results is said and skipped). The
interface does the same after each Compute of the study.

A figure for a paper: :func:`lp.plot.export_figure(res, spec, folder, name) <loudpy.plot.spec.export_figure>` writes
``<name>.pdf`` and ``<name>.py`` next to it, a short script that draws the same PDF again from the result file, the
matplotlib axes there to restyle (the interface: a plot node's *Export plot now*):

.. code-block:: python

   pdf, script = lp.plot.export_figure(res, lp.plot.presets(res)["SPL on the axis"], "figures", "spl_axis")

The kept plots of a study in the document:

.. code-block:: json

   {"name": "elastic", "type": "FrequencyResponse", "params": {"...": "..."},
    "plots": [{"name": "spl_map_cut", "quantity": "spl", "view": "map", "at": {"f": 300.0},
               "where": {"kind": "plane", "origin": [0.1, 0.0, -0.54], "u": [0, 0.46, 0], "v": [0, 0, 0.92]}}]}

Examples: the ``PLOTS`` of every ``examples/*/run.py`` — SPL on an axis, polar and map directivity, maps on a plane
through a cabinet and at ear height in a room, instant pressure fields, p+u, mode shapes with arrows, a spectrum of a
transient, and their exports (CSV, VTU).

A simulation's report
~~~~~~~~~~~~~~~~~~~~~

:func:`lp.report(doc) <loudpy.reporting.report>` writes a simulation's report: one HTML file, self-contained and
readable offline (``<folder>/exports/<name>_report.html``), from its document and the newest result of each study —

- the key numbers: each azimuthal order's first mode, the impedance's peak and the minimum above it, the mass of the
  parts;
- the model: its 2D section drawn three times (the parts, the boundaries, the whole domain with its air), the parts
  (material, damping, element size, elements, mass), the materials as the solve read them (ρ, E, ν, c, damping, the
  parts using each, the library's source), the boundaries, the meshes (per band of a remeshed sweep: the largest
  edge against the wavelength at the band's top);
- the drive (each circuit's parts and values), the studies (settings, result file, how long the solve took and when
  it ran: ``meta["solve_seconds"]``, ``meta["solved_at"]``, recorded by every study's solve), every mode found;
- every plot the document keeps, in its order: drawn once, or at each stop of its sliders — the first ``frames``
  modes, the frequencies nearest the 1/3-octave band centres, a time or a run evenly spread; a curve shown at an
  instant (``"show": "instant"``) has a second slider, its phase (every 30°), and keeps its range over the period.

The figures are fixed views (no 3D model in the page), each a vector image (SVG; a mesh, a field or a surface drawn
inside it as a picture at ``dpi``), cut to what it draws — a half polar's half, a balloon's surface, not the square
or the box of its axes; the pictures of a slider all cut alike, so the figure stays still while it plays —, compressed
in the file and unpacked by the page: a few MB for twenty plots with their sliders. Printed (the browser's *Save as PDF*), the sliders are unrolled into their pictures.

.. code-block:: python

   lp.report("sims/tweeter")                                      # the folder holding tweeter.loudpy.json
   lp.report(doc, "tweeter_report.html", frames=12, dpi=200)

How a plot is shown
-------------------

``spec.style`` holds how a plot is shown: the options of :mod:`loudpy.plot.options`, declared once (kind, choices,
default, the views they apply to, a hint) so a program builds its form from them; a spec with an unknown or wrong option
is refused. They cover what the plot settings of commercial FE software and ParaView's display properties offer:

.. list-table::
   :widths: 18 82

   * - data
     - ``show`` (modulus, real or imaginary part, phase, level dB, SPL; fields: instant, a component), ``normalize``
       (to the maximum, or to the first value — the axis of a directivity), ``unwrap``, ``mirror`` (both sides)
   * - axes
     - ``xscale`` / ``yscale`` (auto, linear, log), ``xmin`` … ``ymax``, ``grid`` (major, both, none), ``title``,
       ``legend`` (positions, outside, none)
   * - lines
     - ``line`` (solid, dashed, dotted, dash-dot, none: points), ``marker``, ``linewidth``, ``color``, ``palette``
       (loudpy's Okabe–Ito, tab10, Dark2, Set1, gray, viridis)
   * - colours
     - ``cmap`` (by quantity, or viridis, magma, inferno, plasma, cividis, turbo, jet, rainbow, coolwarm, RdBu_r …),
       ``reverse``, ``vmin`` / ``vmax``, ``symmetric``, ``range_db``, ``scale`` (log colours), ``levels`` (bands),
       ``contours`` (isolines), ``colorbar``
   * - fields
     - ``deform`` (+ ``deform_scale``), ``edges`` (the mesh), ``outline``
   * - polar, table
     - ``zero``, ``clockwise``; ``digits``

The views: ``curve``, ``map``, ``polar``, ``table``, ``field``, ``view3d``, and ``bode`` (modulus and phase over f),
``nyquist`` (imaginary against real part: an impedance), ``balloon`` (a directivity revolved around the axis, 3D):

.. code-block:: python

   arc = {"kind": "arc", "radius": 0.3, "to": 90, "center": [0, z_b]}
   lp.plot.PlotSpec(quantity="spl", where=arc, view="map",
                    style={"normalize": "first", "levels": 12, "contours": 3, "cmap": "jet", "mirror": True})
   lp.plot.PlotSpec(quantity="spl", where=arc, view="balloon", at={"f": 3000}, style={"range_db": 30})
   lp.plot.PlotSpec(quantity="impedance", view="bode", style={"yscale": "linear", "grid": "both"})
   lp.plot.PlotSpec(quantity="displacement", component="z", view="table",
                    where={"kind": "on", "name": "coil1", "reduce": "mean"})       # out.table(): header, rows
   lp.plot.PlotSpec(quantity="displacement", component="z", where={"kind": "on", "name": "fluidstructure1"},
                    axes=["s"], at={"mode": 3}, style={"show": "real", "line": "dashed", "marker": "."})

``Resolved.plot()`` draws with the style (:mod:`loudpy.plot.draw`), ``Resolved.shown()`` gives the data as the style
shows it and ``Resolved.table()`` the rows of a table; ``lp.plot.bode``, ``nyquist``, ``balloon`` and ``table`` draw
Data directly.

Selections
----------

``lp.plot.selection(model, selector)`` shows what a selector selects on the mesh, as the solver sees it: on a
meshed 2D model the selected domain groups are filled and the selected edges drawn thick (``kind="domain"`` or
``"boundary"`` for one of them); on a meshed ``lp.Scene`` the selector names surface groups of its meshes
(``"walls"``, ``"interface_driver_0"``, ``"dtn"``, ``"ground"``…; ``mesh="cavity"`` or the index of a band mesh); a
3D ``lp.Mesh`` works the same way. The 3D views use matplotlib's 3D axes (no OpenGL needed).

.. code-block:: python

    lp.plot.selection(model, lp.Interface("coil", "former"))
    lp.plot.selection(scene, ["walls", "interface_driver_0"])

Interactive viewer
------------------

``lp.plot.html(field, "x.html")`` (or ``field.export("x.html")``) writes one self-contained HTML file — no
server, no internet connection, no extra package: the surface of a 3D field (outer faces of the tetrahedra, shell
and wall groups) or the r–z section of a 2D one (``mirror=True`` for −r … r), coloured with the quantity's
colormap. Drag to rotate, wheel to zoom, shift-drag to pan, double-click to reset. A list of fields on one mesh
gives frames with a slider and one colour range:

.. code-block:: python

    lp.plot.html([res.field("p", f=f) for f in (200, 500, 1000)], "plots/p.html")

The loudpy style
----------------

:mod:`loudpy.plot.style` is the single place where figures are styled. Every ``lp.plot`` function
draws in that style without touching your global matplotlib settings; scripts that also draw with
matplotlib directly (titles, extra lines, their own figures) call ``lp.plot.style.use()`` once, as all
the examples do.

* serif text and mathematics (STIX), 8.5–10 pt, thin axes, ticks inside on four sides, minor ticks
* the Okabe–Ito colour cycle (colour-blind safe)
* one colormap per quantity — ``style.CMAPS``: ``"spl"`` magma, ``"displacement"`` viridis,
  ``"phase"`` twilight (cyclic), ``"level"`` viridis; ``style.DIVERGING`` (RdBu_r) for signed fields
* labels of every quantity — ``style.LABELS["spl"]``, ``["u_z"]``, ``["f"]``, ... (from
  :mod:`loudpy.results.quantities`)
* standard sizes — ``lp.plot.figure("single" | "wide" | "square" | "tall" | "field")``
* ``style.frequency_axis(ax)``: log axis with readable ticks; ``style.tidy(fig)`` brings a figure
  drawn with plain matplotlib to the same look
* ``lp.plot.save(fig, path)`` creates the folder and writes next to the target before renaming it
  (safe on synced folders); ``lp.plot.pdf_pages(path)`` for multi-page PDFs (each page tidied and
  closed); fonts embedded as TrueType (editable text)

Where figures go
----------------

Every example writes its result files to ``results/<example>/``, its figures to ``plots/`` and its exported data to
``exports/`` next to its script — the layout of the interface's simulation folders.
