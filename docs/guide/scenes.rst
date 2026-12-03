3D scenes: drivers in enclosures
================================

A driver is cheap in 2D (axisymmetric, a few thousand nodes) but its enclosure is not
axisymmetric. loudpy couples the driver's **azimuthal-order modes** (``m = 0 … M``, both
``cos`` and ``sin`` families, from :class:`lp.Modes(…, orders=…) <loudpy.Modes>`) to 3D air by
modal superposition. Only the air is 3D.

The pieces
----------

.. code-block:: python

   cone = lp.Group("cone", "dustcap", "surround")
   hp = lp.Driver.from_modes("eigen_fourier.h5", orders=[0, 1, 2, 3], f_max=10000,
                             geometry="HPNEW-Sketch.geo",
                             rear=lp.Profile(lp.BoundaryOf("air_rear"), start=(0.05435, 0.031),
                                             end=(0.00633, 0.0052)),
                             front=lp.Profile(lp.Interface(cone, "air_front")))

   def cabinet(occ):                     # gmsh OCC; called each time a mesh is built
       inner = occ.addBox(0, 0, -0.25, 0.2, 0.3, 0.281)
       outer = occ.addBox(0, 0, -0.25, 0.2, 0.3, 0.282)
       return lp.Cabinet(inner=inner, outer=outer)

   scene = lp.Scene(cabinet, [hp.place("main", at=(0.1, 0.18))])

A driver whose modes are another simulation's result names that study instead of one file:
``lp.Driver.from_modes(lp.NewestResult("../driver", "modes"), …)`` reads that folder's newest ``modes`` result
(the file ``lp.load("../driver", study="modes")`` reads). A document then holds the study, its folder relative to the
document's — not the stamped file — so it stays the same, and right, when that simulation runs again (examples 05–07
ship theirs this way); the file read is kept in the driver's source, and the document's fingerprint follows it (the
results computed with older modes are no longer current).

The air is the library's ``Air`` (20 °C, 101.325 kPa, dry: the same air as the 2D models); give
other conditions with ``lp.Scene(cabinet, drivers, air=lp.air(temperature=…, humidity=…))``
(see :doc:`models`). ``scene.rho`` and ``scene.c`` are its density and speed of sound.

* :class:`lp.Driver <loudpy.Driver>` — the modes, the coil (the ``coil_drive`` boundary of
  the modal file) and the wet **profiles** (:class:`lp.Profile <loudpy.Profile>`: chained curves
  of the 2D geometry, from the baffle towards the axis), which shape the cut-outs of the driver in
  the 3D air. A profile is selected like a boundary (see :doc:`models`), on the curves of the
  geometry: ``lp.Profile(selector)`` when the selected curves form one chain (it starts at the end
  farthest from the axis), ``lp.Profile(selector, start=…, end=…)`` for the shortest way along them
  between two points (e.g. the rear air's boundary from the baffle to the cone foot). ``geometry=``
  is a path, a builder or the driver's ``lp.Model`` (then its region names can be used). gmsh curve
  tags (``lp.Profile([14, 7, 8, 33, 32], start=…)``) are still accepted.
* :meth:`Driver.place(name, at, axis=None, mount=None) <loudpy.Driver.place>` — one placed copy (axis +z
  through ``at`` by default; any axis for slanted baffles; on a panel of a Box with ``mount=lp.Mount(…)``). Several placements of the same driver
  share its modal basis.
* the **cabinet builder** — a function of the gmsh OCC kernel returning an
  :class:`lp.Cabinet <loudpy.Cabinet>`: the inside air (``inner``), solids removed from it
  (``cuts``: braces, internal panels, port tube walls), the outer envelope (``outer``) and the
  solids joining inside and outside (``openings``: ports, slots; ``opening_size`` refines the
  mesh around them).

Ready-made cabinets and scenes
------------------------------

For a box, no builder is needed: :mod:`lp.cabinets <loudpy.scene.cabinets>` has a parametric box and an
import of your own CAD file, and ``lp.Scene.sealed_box`` / ``lp.Scene.vented_box`` choose the air
configuration and its settings from ``f_max``:

.. code-block:: python

   port = lp.cabinets.Port(at=(0.06, 0.06), radius=0.02, length=0.062)          # tube wall 3 mm inside
   box = lp.cabinets.Box(0.20, 0.30, 0.18, depth_top=0.11, wall=0.015,            # inner sizes, slanted back
                         braces=[lp.cabinets.Brace(y=0.08, thickness=0.015, depth=0.08)], ports=[port])
   scene = lp.Scene.vented_box(box, hp, at=(0.125, 0.19), f_max=3000)            # one air domain, 1 kHz bands
   scene.mesh("meshes")
   res = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve(freqs, store="vented.h5")

   sealed = lp.Scene.sealed_box(lp.cabinets.Box(0.2, 0.3, 0.18), hp, at=(0.1, 0.19))                 # cavity modes
   radiating = lp.Scene.sealed_box(lp.cabinets.Box(0.2, 0.3, 0.18), hp, at=(0.1, 0.19), radiating=True)
   lp.cabinets.volume(box, scene.drivers), port.tuning(lp.cabinets.volume(box, scene.drivers))

The frame is the one of the examples: the driver axis is +z, y is up and the box stands on the ground
``y = 0``. The driver sets the front (the inside ends on its rear baffle plane, the front face is its front
plane), so a box has no front coordinate. Sizes may be parameters (``lp.cabinets.Box(lp.P("w"), …)`` with
``lp.Scene(…, parameters=lp.Parameters(w=0.2))``).

**Drivers mounted on the panels.** ``place(name, mount=lp.Mount(…))`` puts a driver on any panel of a Box
(``"front"``, ``"top"``, ``"left"``, ``"right"``, ``"back"`` — slanted too), the panel seen from outside (to the
right, up; on the top "up" points to the back). ``at=(a, b)`` is where the driver's centre is, measured from
``origin``: the panel's centre (default, signed), an edge (``"top"``: ``b`` is the distance below the top edge, ``a``
from the vertical centre line) or a corner (``"bottom left"``: the distances from the left and the bottom edges).
It is tilted ``tilt`` degrees from the panel's normal toward the direction ``toward`` in the panel (0: up, 90: to
the right). The box then has its
own front panel (``front_wall``, else ``wall``) and opens each panel for its driver:

.. code-block:: python

   box = lp.cabinets.Box(0.26, 0.20, 0.15, wall=0.018, front_wall=0.018)
   lp.Mount("front", at=(0.0, 0.06), origin="top")            # centred, 6 cm below the top edge
   lp.Mount("front", at=(0.10, 0.10), origin="bottom left")   # 10 cm from the left edge and from the bottom
   scene = lp.Scene(box, [hp.place("woofer", mount=lp.Mount("front", at=(-0.06, 0.0))),
                          hp.place("rear", mount=lp.Mount("front", at=(0.065, 0.0), type="rear", chamfer=0.005)),
                          hp.place("top", mount=lp.Mount("top", tilt=15))])

``type`` says how the driver sits in its panel: ``"flush"`` (its front plane on the outer face, the flange let
in), ``"surface"`` (its baffle plane on the outer face, the flange on the panel), ``"recessed"`` (its front plane
``depth`` below the face, a bore of outside air in front of it) or ``"rear"`` (behind the panel, its front on the
inner face, a bore through the panel; ``chamfer``: a 45° chamfer on the bore's outer edge). A tilted driver sits
in a sloped recess (down until the highest point of its rim is on its plane). The hole behind the driver (inside
air up to its baffle plane) and the bore have the driver's radius plus a clearance of 2 mm (``cutout=`` for
another). Where a driver may go: ``mount.allowed(box.panel("front"), driver)`` (the polygon its centre may be in:
its flange on the outer face, its hole inside the inner face, off the other walls) and ``mount.range(…)`` in
words; ``box.locate(point)`` gives the panel and the place of a point on the box (a click in a 3D view), and
``mount.moved(box.panel(name), uv)`` the same mount there. Refused with a message that says where it may go: a driver off its panel or whose hole runs into another wall, two drivers that
overlap, a recess deeper than the panel, the bottom (the box stands on the ground). Tested: a flush mount on a
front panel as thick as the driver is the placement by ``at=`` exactly; on the top tilted 15°, on a side, behind
the front panel, the cone moves as on the front to 1.3 % at 100 Hz (the box's stiffness rules there).

**Your own CAD file.** ``lp.cabinets.Step("box.step")`` reads the cabinet as built (STEP, IGES or BREP, any
unit: read in metres): walls, panels, braces, port tubes, as one or several solids, in the frame above
(``translate=``, ``scale=`` otherwise). loudpy finds the inside air itself (the closed void enclosed by the
solids, and by the ground when the box has no bottom), closes the driver holes at the drivers' positions,
and you name the port bores:

.. code-block:: python

   cad = lp.cabinets.Step("my_box.step", openings=[lp.cabinets.Port(at=(0.06, 0.06), radius=0.02,
                                                                    length=0.062, wall=0)])
   scene = lp.Scene.vented_box(cad, hp, at=(0.125, 0.19))

It fails loudly rather than guessing: an unnamed port or slot ("no closed inside air — the cabinet is
open"), several separate inside voids (give ``inner=(x, y, z)``, a point of the right one), a driver whose
baffle is not on the inside air or whose front is inside a panel (the file is not where the drivers are).
Tested: a box written to STEP and read back has the inside volume of the parametric box to 1e-9 and the same
cavity modes and driver response (to the discretisation, 2e-3).

**A file of faces, or of curves.** The cabinet may be a surface model: its panels as faces, without thickness
(``lp.cabinets.Step("panels.step")`` reads them the same way, the inside air the volume they enclose), or only
curves — the faces of their closed loops are made (``loudpy.geometry.loops.fill_loops``: the loops of each plane,
a loop inside another a hole in it; a closed chain in no plane a filled surface). Its panels are then its faces,
by index: give them their thickness and material, none is measured
(``scene.walls("MDF", thickness=0.018, panels={3: lp.cabinets.Panel(thickness=0.025)})``). Tested: the same box
from a file of faces and from its wireframe has the parametric box's inside volume (1e-9), and its walls respond
as the Box's with the same walls (2e-3).

**Drivers on a STEP cabinet's panels.** ``lp.Mount`` works on a STEP cabinet too: its flat panels are
``Step(…).panels()`` — ``"face_<i>"`` (a file of faces) or ``"solid_<i>.<j>"`` (the outer face j of the wall solid
i, its thickness measured through it) — and ``Step(…).locate(point)`` gives the panel of a point of the cabinet (a
click in a view). On a face (no thickness) a driver mounts ``"surface"`` or ``"rear"``.

Air configurations
------------------

.. list-table::
   :header-rows: 1
   :widths: 22 58 20

   * - configuration
     - air
     - for
   * - ``scene.cavity(...)``
     - rigid-wall **cavity modes** of the inside air; the front in vacuo
     - "A": closed boxes, fast
   * - ``scene.cavity(...)`` + ``scene.exterior(...)``
     - cavity modes (rear) + **exterior** P2 FE with the exact half-space DtN on a hemisphere (front)
     - "B": closed box radiating
   * - ``scene.merged(...)``
     - **one air domain**: inside + openings + outside, FE + DtN; every driver wetted on both faces
     - "C": vented boxes, transmission lines
   * - ``scene.cavity(...)`` + ``scene.room(...)``, or ``scene.room(...)``
     - the cabinet in a closed **room**, its air as modes, its walls absorbing (below)
     - a speaker in a listening room

The same choice as two: the **inside** air (``"modes"``, ``"joined"`` to the outside through the openings, or
``"none"``) and the **outside** air (``"none"``, ``"open"`` or a ``"room"``). ``scene.set_air(inside, outside,
f_max=…)`` sets them with loudpy's presets for that top frequency (those of ``Scene.sealed_box`` / ``vented_box``:
cavity modes to 2 f_max, 1 kHz air bands), keeping what was set on an air of the same kind (its mesh sizes, files,
bound) and the elastic walls where they can stay; ``scene.air_choice`` gives the pair back and
``loudpy.scene.scene.AIR_TABLE`` lists the six pairs offered, with the configuration each one is. A pair the cabinet
cannot take (``"joined"`` air in a sealed box, cavity modes in a ported one) is refused and the scene left as it was.

.. code-block:: python

   scene.set_air("modes", "open", f_max=2000)      # "cavity+exterior": a sealed box radiating
   scene.set_air("joined", "open", f_max=1000)     # "merged": a vented box, one air inside and out

The exterior and merged air are meshed per frequency **band** (``bands=[(20, 1000), (1000, 2000)]``,
``points_per_wavelength``, ``max_size``, ``driver_size``); the ground is a rigid plane
(``ground="y"``, ``level``) and the DtN hemisphere is sized automatically (``margin``). Their bound:

* ``shape="hemisphere"`` on the rigid ground (default); ``baffle="infinite"`` puts the ground on the drivers' front
  plane (they all face +x, +y or +z, their fronts on one plane): an infinite baffle;
* ``shape="sphere"``: free space, no ground — a sphere around the cabinet and the drivers, its DtN with every
  spherical harmonic;
* ``truncation="dtn"`` (default): the exact radiation condition; ``truncation="abc"``: the local absorbing condition
  ∂p/∂r = −(ik + 1/R) p — a sparse term instead of the DtN's, cheaper and approximate (exact for a centred
  monopole; give it more ``margin``: it is weakest at low kR). The field outside the bound is the expansion of the
  pressure on it in both cases.

Tested against the exact radiation of a pulsating and an oscillating sphere: the DtN to 0.2 % (sphere and
hemisphere), the absorbing condition exact for the monopole, 12 % for the dipole at kR = 2.75; a box in free space
with the absorbing condition 0.6 m out: the DtN's SPL to 0.04 dB at 300 Hz, 0.6 dB at 100 Hz. The 2D models bound
their air with the same exact condition (``lp.Radiation`` on an arc) or a perfectly matched layer (``lp.PML``); a 3D
PML is not offered: in these frequency-domain scenes the air's bound is always a sphere, where the DtN is exact and
cheaper.

.. code-block:: python

   scene.merged(ground="y", bands=[(20, 1000)], points_per_wavelength=4, max_size=0.07, driver_size=0.004)
   scene.mesh("results")           # built once, reused while the scene is unchanged

   res = lp.FrequencyResponse(scene, drive=lp.Force(1.0)).solve(freqs, store="results/box.h5")

Each mesh is rebuilt only when what it depends on changes (the cabinet, the drivers, its own settings), and
``scene.mesh_files(folder)`` tells which are up to date without meshing. A mesh can be used as it is even when out
of date with ``scene.keep(["cavity"])`` (``"walls"``, ``"air"`` for every band, ``"air 2000"`` for one band,
``"all"``), for example a fine cavity mesh kept while the air bands change; ``scene.mesh(folder, only=["air 2000"])``
builds just the meshes named the same way.

**Sizes on parts.** ``scene.mesh_size("tweeter", 0.0015)`` sets the air's element size on the faces of one part, in
every air mesh that has them (the inside air's modes, the outside or merged air, the room): a driver (by its name),
``"walls"`` (the cabinet's faces), ``"openings"`` (around the ports and slots) or ``"ground"``. The size is held to
``near[0]`` from the faces and grows to that mesh's far size at ``near[1]`` (``near=(d_near, d_far)``; default: the
air's own ramp); it replaces the air's own size there (``driver_size``, a driver's ``mesh_size``, the cabinet's
``port_size``), and ``size=None`` gives it back. ``scene.parts()`` lists the parts of a scene, ``scene.mesh_sizes``
what is set; every air mesh is sized by the same rule (the smallest of the ramps wins).

.. code-block:: python

   scene.mesh_size("tweeter", 0.0015)                       # its dome's details, in every air
   scene.mesh_size("walls", 0.008, near=(0.0, 0.04))        # the cabinet's faces a little finer

With one merged air domain and elastic
walls, ``scene.walls(…, mesh_size=(near, far))`` sets the inside-air mesh the shells lie on. ``scene.settings``
gives the air, walls and kept meshes as given and ``scene.restore(settings)`` sets them back.
``scene.air_hemisphere()`` measures the outside air's hemisphere without meshing.

**Named places in the airs.** ``scene.selection(name, box, of=…, surfaces=…)`` names a part of the airs for plots and
exports — ``lp.On(name)``: its points, its mean or its integral over its area or volume — without physics and without
changing a mesh; it is found on whichever air mesh a field lies on (each band, the merged air). ``of="surfaces"``
(default): the faces inside ``box`` (``lp.Box(x=…, y=…, z=…)``: a range or a value each, a value being a plane), of
the named surfaces only when ``surfaces=`` gives some (``"walls"``, ``"openings"``, ``"ground"``, a driver's name);
``of="volume"``: the tetrahedra inside the box. ``scene.selections`` lists them; the name alone removes one.

.. code-block:: python

   scene.selection("front_panel", lp.Box(z=(0.249, 0.251)), surfaces=["walls"])        # the front wall's outer face
   scene.selection("in_front", lp.Box(x=(0, 0.3), y=(0, 0.4), z=(0.25, 0.3)), of="volume")
   res.pressure(at=lp.On("in_front", reduce="mean"))                                  # the air's mean pressure there

``store=`` streams the 3D pressure field to the result file frequency by frequency (the field
never has to fit in memory).

A scene is driven by a force on the coils (``lp.Force``), by a voltage (``lp.Voltage(U, Re=…, Bl=…, Le=…, n=…)``,
or ``{driver name: lp.Voltage}`` naming every driver) or by a circuit (``lp.Circuit``: amplifier, filters, passive
parts, coils — :doc:`circuits`). Each coil is solved once for a unit force on it (its unit response: the
modes, the air, the walls and the other drivers included); the voltage or circuit is then solved on top with the
coils' mobility — the coil force ``Bl·I`` on the driver, the back-EMF ``Bl·v_coil`` in its circuit,
``(Re + (jω)ⁿ Le) I + Bl v_coil = U`` — which is the coupled solution exactly (nothing is iterated).
``res.coil_current(driver)`` and ``res.impedance(driver)`` (U/I, the motional part, the air and the mutual coupling of
several drivers included) come with the results, and ``res.redrive(other_drive)`` changes the drive afterwards
without solving again. Several drivers are driven together or separately:
``drive={"top": lp.Force(1), "bottom": lp.Force(1j)}``. A force weights the unit responses too, so any drive can be
redriven afterwards (a force on several drivers keeps one response per coil: K times the solve of the outside air
and the file's pressure field, for K drivers). Each driver's wet surface in a mesh is ``interface_driver_<j>``
(one driver too; a mesh written when one driver's was plain ``interface_driver`` is read the same).

A cabinet in a room
-------------------

``scene.room(room, f_max=…)`` puts the cabinet in a closed room instead of the open air: the room's air as its
rigid-wall modes (P2 FE, computed once up to ``modes_to`` × ``f_max``), coupled to the drivers like the cavity of a
cabinet, its walls absorbing:

.. code-block:: python

   room = lp.rooms.Box(5.0, 2.5, 4.0, at=(-2.0, -3.0),                    # width (x), height (y), depth (z); its
                       walls={"default": lp.Absorption(0.05),                # corner (x, z): the floor on y = 0
                              "floor": lp.Absorption({125: 0.02, 250: 0.03, 500: 0.05}),
                              "ceiling": lp.Absorption(0.6)})
   sealed = lp.Scene(box, [hp.place("main", at=(0.13, 0.1))]).cavity().room(room, f_max=300)   # cavity + room
   vented = lp.Scene(vented_box, [hp.place("main", at=(0.16, 0.1))]).room(room, f_max=300)     # one air
   res = lp.FrequencyResponse(vented, drive=lp.Voltage(2.83)).solve(np.linspace(20, 300, 281))
   res.spl(lp.Point(0.1, 1.2, 2.0))                                           # at the listening position

With ``cavity()`` the inside of the box is its own modes on the drivers' rear and the room loads their front
(configuration ``"cavity+room"``); without, the inside, the openings (ports) and the room are one air, the drivers
wetted on both faces (``"room"``). The walls are named ``floor``, ``ceiling``, ``left`` (x min), ``right``,
``back`` (z min), ``front``; ``default`` covers the others; a wall not given is rigid. ``lp.Absorption(alpha)``:
the random-incidence absorption coefficient (a number or ``{frequency: α}`` per band, interpolated in log f), read
as a locally reacting wall of real impedance (Paris' formula, α ≤ 0.95); or ``impedance=`` Z / ρc. A room from
your CAD file: ``lp.rooms.Step("room.step", walls={"default": …, 3: …})`` — its largest solid is the air, any
other solid an obstacle (furniture) cut from it, its faces by index (``lp.rooms.Step(…).faces()``).

How it is solved: the walls' admittance β = ρc / Z projected on the modes, A(f) = Σ β_w ∫_wall ψ ψᵀ dS, adds
``i k A(f)`` to the modes' equations — one dense system of the size of the room's modes per frequency. It is light:
a vented box in a 3 × 2.5 × 4 m room to 150 Hz meshes in 11 s and solves (58 modes, the coupling, 66 frequencies)
in 22 s; changing the absorption or the listening position needs no new modes. It holds from the lowest room mode
to about 2–3 × the room's Schroeder frequency (``room.schroeder()``, 2000 √(T60 / V)); above, the room is a diffuse
field. Tested: an empty room's modes against the exact ones (1 %), the walls' integrals against their analytic
values (S/V, (S + 2A)/V), a rigid room below its first mode pressurised as ρc² ΔV / V (3 %), absorbing walls
lowering its peaks, a room from a STEP file as the same Box room (1e-4). Elastic walls in a room: not yet.

Scene results
-------------

``lp.load`` gives back a ``SceneResults``:

.. code-block:: python

   res = lp.load("results/box.h5")
   res.drivers                               # ["main"]
   d = res.driver("main")                    # DriverResponse
   d.excursion()                             # Data: axial displacement of the dust-cap centre over f
   d.coil_excursion(), d.displacement(at=(0.04, 0.026), theta=np.pi / 2)
   d.kinetic_energy(by_order=True)           # Data over (f, order): non-axisymmetric motion
   d.in_vacuo()                              # the same driver and drive without air (DriverResponse)
   d.surface(f=500)                          # deformed 3D surface (pyvista), placed in the scene
   res.driver_surfaces(f=500)                # every driver at one instant and one scale
   res.spl(at=(0.1, 0.2, 1.0))               # far field outside the hemisphere (exact DtN expansion),
                                             # FE field inside, cavity modes otherwise
   res.spl(at=lp.Arc(1.0, range(-180, 181, 5), center=c, axis="z", toward="x"))   # horizontal directivity
   res.far_field(at)                         # outside the hemisphere only
   res.field("p", f=500)                     # Field: FE pressure on the band mesh (read lazily)
   res.cavity_field(f=500), res.cavity_mode(3), res.cavity_frequencies   # cavity configurations

Plots: ``res.plot(f)`` (cut-away views of the SPL and the drivers, six default cameras), ``res.view(f)``
(one view to save as HTML / glTF or turn) and ``lp.plot.directivity(res, f, radius, center=…)`` (:doc:`plotting`).

Coupled modes of a cavity scene: ``lp.Modes(scene).solve(f_max=4500)`` (complex ``s``, driver and
cavity components in ``extra("q")``, ``extra("P")``). The rigid-wall modes of the scene's air alone:
``lp.Modes(scene, physics="acoustic").solve(f_max=300)`` — one block per air the scene has (``"cavity"``,
``"room"``), each mode's pressure shape ``"p"`` on the air's mesh (ψᵀMψ = 1), the frequencies of the basis the
scene's responses use. The in-vacuo modes of its elastic walls: ``physics="walls"`` (:doc:`shells`).
``physics="structure"`` is refused on a scene (a driver's structure alone: ``lp.Modes`` on its 2D model).

Low-level toolkit
-----------------

The scene layer is built on :mod:`loudpy.physics.modal` (``DriverModes``, ``MultiDriver``,
``CavityModes``, ``DriverCavityCoupling``) and :mod:`loudpy.physics.exterior` (``HalfSpaceDtN``,
``ExteriorFE``, ``coupled_sweep``), with the meshing helpers of
:mod:`loudpy.geometry.meshing3d`. Models outside the configurations — e.g. a hybrid vented box (modal inside + 1D
port + exterior FE) — use them directly.

The model pattern in 3D
-----------------------

A scene follows the pattern of :class:`lp.Model <loudpy.Model>`: ``lp.Model(cabinet, dim=3, drivers=[…])``
builds it, ``print(scene)`` shows its tree (parameters, air, drivers, cavity / exterior / merged settings,
meshes), ``scene.check()`` checks it without meshing, ``scene.copy()`` and ``scene.with_parameters(…)`` give
unmeshed copies. Its settings take ``lp.P(name)`` references, and a cabinet builder whose second argument
is named ``p`` receives the parameters, which then enter the mesh signatures:

.. code-block:: python

    def box(occ, p):
        inner = occ.addBox(0, 0, -p["depth"], 0.26, 0.20, p["depth"])
        return lp.Cabinet(inner=inner)

    scene = lp.Model(box, dim=3, drivers=[hp.place("main", at=(0.13, 0.10))],
                     parameters=lp.Parameters(depth=0.15, h=0.012))
    scene.cavity(mesh_size=(0.004, lp.P("h")), f_max=3000)
    scene.mesh("results/box")
    sweep = lp.Sweep(lp.Modes(scene), "depth", [0.12, 0.15, 0.20]).solve(f_max=1000)

Each value is meshed in ``<folder>/<name>_<value>/``. The 3D meshes are built on one thread
(reproducible) with the P2 mid-edge nodes on the CAD surfaces; the few cells a coarse mesh folds near a
strongly curved surface (det J changing sign inside) get their mid-edge nodes moved back to the straight
edges when the mesh is read. The signatures record the node placement: meshes saved before (straight
edges) are rebuilt once.
