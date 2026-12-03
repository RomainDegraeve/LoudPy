Studies
=======

A study takes a meshed model (or a 3D :doc:`scene <scenes>`) and returns results. All studies
share the same three steps:

.. code-block:: python

   study = lp.<Study>(model, ...)          # what to compute
   res = study.solve(...)                  # Results (FrequencyResults, ModeResults, TimeResults)
   study.save("results/name.h5", note="anything")   # loudpy result format 3 (+ metadata)

``lp.how_solved(study, f_max=…)`` says how a study will be solved before it runs — the unknowns and their elements,
each modal basis and whether it reaches the top frequency, the air meshes per band and their bound, how the drive
reaches the coil, the solver — read from the study and its model or scene (nothing is meshed or solved):

.. code-block:: python

   for row in lp.how_solved(lp.FrequencyResponse(scene, drive=lp.Force(1.0)), f_max=1000.0):
       print(f"{row['name']:>12}  {row['value']}")

Modes
-----

.. code-block:: python

   modes = lp.Modes(model).solve(f_max=20000)                       # structure (in vacuo)
   fourier = lp.Modes(model).solve(f_max=10000, orders=[0, 1, 2, 3])  # azimuthal orders m
   fsi = lp.Modes(model, physics="coupled").solve(f_max=5000, dtn_center=(0, 0), dtn_half=0.3)

``physics`` is ``"structure"`` (default), ``"acoustic"`` or ``"coupled"`` (structure + air, with
the exact radiation condition: complex modes). The structural band is covered by shift-invert
Lanczos at several shifts (``method="multishift"``) or one ARPACK call (``method="arpack"``);
the start vector is fixed, so the solves are reproducible. Each shift reaches as far as its farthest eigenvalue;
a shift whose stretch of the band (to the next shifts) is already reached by the ones before is not solved again.
A shift whose Lanczos does not converge in 30 restarts keeps the eigenvalues that did — the nearest ones. It
happens next to a pile of overdamped eigenvalues: a part with Rayleigh damping :math:`\beta K` has them accumulate
at :math:`|s| = 1/\beta` (the rubber surround of a tweeter, :math:`\beta = 2.2\cdot10^{-5}` s: 7.3 kHz), and a
wanted set that reaches the pile never converges. It is said (a ``ConvergenceWarning`` naming the parts and where
they pile, and ``res.meta["shift_problems"]``, e.g. ``"20 Hz: 27 of 40 eigenvalues, to 40 Hz"``), and so is a
part of the band no shift reached (``"1956–4000 Hz: no shift reached"``): more shifts or ``n_per_shift`` close it;
a loss factor (``lp.Hysteretic()``) on such a part has no pile. It no longer runs for hours without a word.

The structure's mode shapes say their normalisation (``res.blocks[k].meta["normalisation"]``):
:math:`\varphi^T(2sM + C)\varphi = 1` with viscous (Rayleigh) damping, :math:`\varphi^T M\varphi = 1` without it
(a loss factor only, or no damping). A scene reads a driver's modes file by it (real shapes of unit modal mass).

Exact modal superposition, any damping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The modes alone do not sum back into the forced response once the damping is complex. ``partners=True`` keeps every
eigenpair of the band of :math:`(s^2 M + sC + K)\varphi = 0`, all normalised :math:`\varphi^T(2sM + C)\varphi = 1`:

.. math::

   (s^2 M + sC + K)^{-1} = \sum_k \frac{\varphi_k \varphi_k^T}{s - s_k}

over each mode (Im s > 0), its partner (Im s < 0) and a real s once. With Rayleigh damping alone the partner is the
conjugate; with a loss factor alone (or no damping) it is :math:`(-s, j\varphi)`; with both (non-proportional: a
loss factor on some parts, Rayleigh on others) it is neither, and it is solved (shifts at :math:`-j\omega`, about
twice the time). Each row keeps ``s``, ``half`` (+1 a mode, −1 its partner, 0 a real s), ``partner_row`` and
``coil_force`` :math:`a_k = \varphi_k^T F` (F: 1 N on the coil, loudpy's own load; 0 for m ≥ 1):

.. code-block:: python

   modes = lp.Modes(model).solve(f_max=20000, partners=True)
   s, a = modes.extra("s"), modes.extra("coil_force")
   q = a / (2j * np.pi * f - s)                     # each row's amplitude for 1 N on the coil at f
   u = sum(q[k] * modes.mode(k).values for k in range(len(modes)))       # the displacement
   v_coil = 2j * np.pi * f * np.sum(a * q)          # the coil's velocity per newton

On the test speaker this is the forced response to 0.1–1 % below 2 kHz (modes to 20 kHz) for Rayleigh damping, a
loss factor, both, or none; the modes without their partners are off by 30–400 %, conjugate partners of a model
with both by 2–58 %. Every export of such a result has the same rows, each with ``s re [1/s]``, ``s im [rad/s]``,
``half``, ``partner`` (its partner's mode number) and ``coil force re`` / ``im``; ``modes.table()`` too; the
file's header says the shapes' normalisation (``# normalisation: phi^T (2 s M + C) phi = 1``) and that every
eigenpair is in (``# partners: …``). A scene reads the modes alone (half +1).

Frequency response
------------------

.. code-block:: python

   study = lp.FrequencyResponse(model, drive=lp.Force(0.1))
   res = study.solve(np.geomspace(20, 20000, 300))

With air, the problem is coupled automatically. For wide bands the air and PML meshes can follow
the wavelength:

.. code-block:: python

   remesh = lp.PerWavelength(every=30, air_elements=6, air_max_size=0.005,
                             pml_thickness=0.25, pml_elements=4, folder="results")
   res = study.solve(freqs, remesh=remesh)      # one result block per mesh

The air of each band has ``air_elements`` per wavelength at the band's top frequency (the next band's start, or
the band's last frequency), and the PML is ``pml_thickness`` wavelengths thick at the band's first frequency.
``size_at="start"`` sizes the air at the band's first frequency, as loudpy did before 0.2.2, so meshes built then
are reused. ``remesh.plan(model, freqs)`` lists the band meshes, and ``remesh.mesh_files(model, freqs)`` gives
their state without meshing. Only the air and PML are remeshed: the structure's mesh is the same in every band.

Transient
---------

.. code-block:: python

   study = lp.Transient(model, drive=lp.Force(signal, fs=48000), rho_inf=0.98)
   res = study.solve()                          # TimeResults: u, v, a over time

Generalised-α time integration (``rho_inf``: high-frequency damping), Newton–Raphson iterations
for the nonlinear coil (``nonlinear=True``).

What a study keeps: lp.Output
-----------------------------

By default a study keeps every field at every entry (time step, frequency, mode). ``output=lp.Output(…)`` on
``solve`` (2D models) chooses what the results and the file hold:

.. code-block:: python

   out = lp.Output(fields=["u"], every=40, probes={"tip": (0.0, 0.0)})
   res = lp.Transient(model, drive=lp.Force(signal, fs=48000)).solve(output=out)

   res.times                              # every 40th step: the stored fields
   res.probe_signal("tip", "u", "z")      # u_z at the tip at every step (full rate), an lp.Data
   res.probe_signal("tip", "a")           # every component ("component" dimension)
   res.probe_names                        # ["tip"]

``fields`` keeps only the named fields, ``every`` keeps every n-th entry (of the whole frequency or time list, so a
remeshed sweep keeps the same frequencies as a one-mesh one; for modes, every n-th mode of each mode set), and
``probes`` evaluates
every field at the given points for **every** entry before the fields are thinned (the probes are saved with the
results). The settings are recorded in ``res.meta["output"]``. The multitone example stores the cone tip at 48 kHz
and the displacement field at 1.2 kHz: about 70 MB instead of 8.7 GB. A 3D scene streams its field to a file
instead (``store=``).

Studies on a 3D scene
---------------------

``lp.FrequencyResponse(scene, drive=…)`` and ``lp.Modes(scene)`` accept an
:class:`lp.Scene <loudpy.Scene>`; see :doc:`scenes`.

Parameters and sweeps
---------------------

A model can carry named parameters (the global parameters of commercial FE software). ``lp.P(name)`` stands for a parameter
in any numeric field of an item — sizes, PML settings, material overrides, damping coefficients — and
``a * lp.P(name) + b`` is allowed. A geometry builder whose second argument is named ``p`` receives the
parameters; their values then enter the mesh signature.

.. code-block:: python

    def disc(occ, p):
        return {"plate": occ.addRectangle(0, 0, 0, 0.1, p["t"])}

    model = lp.Model(disc, parameters=lp.Parameters(t=2e-3, E=2.1e11))
    model.add(lp.Solid("plate", steel, E=lp.P("E"), mesh_size=0.5 * lp.P("t")), ...)
    model.mesh("disc.msh")

    sweep = lp.Sweep(lp.Modes(model), "t", [1.5e-3, 2e-3, 3e-3]).solve(f_max=4000)
    sweep.values                              # the parameter values
    sweep[2].frequencies                      # results of the third run
    sweep.evaluate(lambda r: r.frequencies[:3], name="f")   # lp.Data over t (× mode)
    sweep.save("results/sweep.h5")            # one result file; lp.load gives the sweep back

Several parameters, as the parametric sweep of commercial FE software: **all combinations** (``combine="grid"``, the default) or
**specified combinations** (``combine="zip"``, the lists taken pairwise):

.. code-block:: python

    sweep = lp.Sweep(lp.FrequencyResponse(model, drive=lp.Force(1.0)),
                     {"E": [1.9e11, 2.1e11], "t": [1.5e-3, 2e-3, 3e-3]}).solve(freqs)     # 6 runs
    sweep.table()                                       # the runs (pandas)
    spl = sweep.evaluate(lambda r: r.spl(at=(0.0, 0.3)))   # lp.Data over E × t × f
    spl.sel(E=2.1e11).plot()                            # one curve per t
    spl.export("spl_sweep.nc")                          # netCDF for xarray / MATLAB / ParaView
    sweep.at(E=2.1e11, t=2e-3)                          # the results of one run

``evaluate(fn)`` stacks what ``fn`` returns for every run: an ``lp.Data`` keeps its own axes after the parameter
axes; an array or a number becomes a quantity named ``name``. Zipped runs give a ``"run"`` axis, the parameter
values of every run in ``.meta["runs"]``.

**Geometry parameters**: the arguments of a builder ``builder(occ, p)``, and the ``DefineConstant[…]`` entries of a
``.geo`` file — a model parameter of the same name replaces the value given in the file:

.. code-block:: text

    // plate.geo
    SetFactory("OpenCASCADE");
    DefineConstant[ a = 0.1, h = 0.002 ];     // radius and thickness: model parameters may set them
    Point(2) = {a, 0, 0}; …

.. code-block:: python

    model = lp.Model("plate.geo", parameters=lp.Parameters(a=0.1))
    lp.Sweep(lp.Modes(model), "a", [0.08, 0.1, 0.12])

Each run is the study on ``model.with_parameters(…)``, a copy: the model itself is not changed. A run that changes
no mesh input (a material value, a damping coefficient …) uses the model's own mesh; the others are meshed next to
it (``disc_t_0.0015.msh``, ``plate_E_2.1e+11_a_0.08.msh`` …, reused while unchanged; the parameter values are part of
the mesh signature). A sweep gives exactly the results of the separate
runs. Runs are computed one after the other.

**Circuit parameters**: when every swept parameter is a value of the circuit driving a frequency response (a
crossover's ``fc``, an EQ's gain, a resistor: :doc:`circuits`) or of a coil's motor in the drive, the sweep solves the structure
and the air once and re-drives that result for the other runs (``Results.redrive``: the same numbers, in moments).
``Sweep(…, redrive=True)`` insists (it says which parameter also reaches the geometry, an item or the cabinet);
``redrive=False`` solves every run; ``sweep.electrical_only()`` tells whether it applies.

Adaptive meshing
----------------

``lp.Adaptive`` runs a study on meshes adapted to its own error estimate, on copies of the model:

.. code-block:: python

    ad = lp.Adaptive(lp.FrequencyResponse(model), target=0.03, max_iterations=4)
    res = ad.solve(freqs)            # the results on the last mesh
    print(ad)                        # per mesh: DOFs, cells, estimate (solid, air)

After each solve the error is estimated per cell from the results (``loudpy.fem.estimate``): in the solids
the energy norm of the difference between a recovered strain (polynomial-preserving recovery) and the FE
strain, in the air outside the PML the same for the pressure gradient, each relative to the norm of the
solution, for every frequency or mode; a cell keeps its largest value. While the estimate is above
``target`` (a relative error, e.g. 0.03), new element sizes are computed (equidistribution of the error) and
the model is remeshed with them as a gmsh size view (``<mesh>_adapt1.msh`` / ``.pos`` …, next to the
model's mesh). The regions' mesh sizes stay the coarsest sizes. The history is kept in
``res.meta["adaptive"]`` (JSON) and saved with the results. Axisymmetric (m = 0) Modes and
FrequencyResponse; not with ``remesh=lp.PerWavelength``.

Convergence studies
-------------------

``lp.convergence`` solves a study on meshes with every mesh size multiplied by each factor and tabulates
a quantity (default for ``lp.Modes``: the mode frequencies):

.. code-block:: python

    table = lp.convergence(lp.Modes(model), factors=(1, 0.7, 0.5, 0.35), f_max=4000)
    print(table)
    table.n_dofs, table.values       # per mesh
    table.order, table.extrapolated  # fit q ≈ q∞ + C h^r over all meshes (h = DOFs^(-1/2))
    table.errors                     # |q − q∞| / |q∞| per mesh
    table.expected                   # smooth-solution orders for the element order p

    lp.convergence(lp.FrequencyResponse(model), quantity=lambda r: abs(r.probe("p", lp.Point(0, 1)).values),
                   freqs=[1000.0])

For elements of order p the expected orders in h are 2p for eigenfrequencies, p for the energy norm and
p + 1 for the L2 norm and point values, on smooth solutions; re-entrant corners, clamped edges and
material corners lower them (the clamped plate converges at about 2 instead of 4 on fine meshes).
