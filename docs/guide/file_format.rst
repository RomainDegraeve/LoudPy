Result file format
==================

loudpy writes results as **format 3**, a self-describing, self-contained HDF5 layout that does not
depend on Python class names (any HDF5 reader can open it). Besides the fields it stores what produced
them: the model description (with the geometry files) and the study settings.

.. code-block:: text

   /                       attrs: loudpy_format = "3.1", min_reader (the oldest reader it needs: "3.1"),
                                  kind ("frequency" | "modes" | "time" | "sweep"), created, complete (False:
                                  an interrupted run), meta (JSON), results_class (optional, e.g. "SceneResults")
   /model/                 attrs: description (JSON): loudpy version, geometry (name, file digests),
                                  parameters, regions (material, damping, mesh size), boundaries, mesh
                                  controls, mesh (path, signature), the model tree, and "groups": the
                                  physical data of every mesh group (region, role, ρ, E, ν, c, damping,
                                  PML layer) — what derived quantities need
       files/<i>           the geometry files (uint8; attrs name: .geo and merged files, CAD file) or
                           the builder's code (up to 2 MB)
   /study/                 attrs: settings (JSON: study type, drive, options)
       arrays/<name>       large settings (e.g. the drive signal of a transient)
   /blocks/<i>/            attrs: label, meta (JSON)           one block per mesh or mode set
       values              (n,) coordinate of the entries (frequency [Hz] or time [s])
       meshes/<physics>/   physics = "solid" | "air"
           node_tags       (n_nodes,)
           coords          (n_nodes, dim)
           groups/<name>   (n_cells, k) node tags;  attrs: dim, cell_type
       fields/<name>       (n, n_nodes[, dpn]), real or complex     "u", "p", "v", "a"
       extra/<name>        (n, …) per-entry quantities (zeta, I_coil, q, dtn …)
       boundaries/<name>/  node_tags, edges of the boundaries on this block's meshes (a sweep remeshed per band)
   /boundaries/<name>/     node_tags, edges (on the last block's meshes when blocks have their own)
   /attachments/<name>/    arrays + attrs (JSON "meta"): data a result needs besides its fields
                           (driver modal bases, cavity modes, scene description, drive)

A **parametric sweep** (``lp.Sweep(…).solve().save("sweep.h5")``) is one file of kind ``"sweep"`` (attrs
``parameter``, ``values``) holding one complete result per value in ``/runs/<i>/``, with the layout of the
root above; ``lp.load`` returns a ``SweepResults``.

In Python, ``res.model`` is the description (``.tree``, ``.parameters``, ``.groups``, ``.files``,
``.extract(folder)`` writes the stored files back) and ``res.study`` the settings.

A result file also stores its model as a script (``res.model["script"]``: ``Model.to_script`` /
``Scene.to_script``, using the stored files: a 2D model's geometry files and material library; a scene's cabinet —
an ``lp.cabinets.Box``, a STEP file, or the module file of a cabinet builder — and its drivers' geometry), so the
file alone gives the model back:

.. code-block:: python

   res = lp.load("modes.h5")
   model = res.model.rebuild("rebuilt")        # files + model.py written to "rebuilt", run → lp.Model / lp.Scene
   model.mesh("rebuilt/mesh.msh")               # then mesh and solve as usual

The drivers of a scene read their modes file where it was (it is not stored). A 2D geometry made by a Python
builder cannot be rebuilt (``res.model.rebuildable`` is False, ``res.model["script_note"]`` says why).

* Field members keep their order (an ``order`` attribute: HDF5 sorts members alphabetically).
* Datasets larger than 5·10⁶ values are read **lazily**: 3D pressure fields stay on disk and only
  the rows asked for are read.
* 3D sweeps are written frequency by frequency (``StreamWriter``): an interrupted run keeps the
  fields of the frequencies already computed — its ``complete`` attribute stays False and each block's
  ``n_done`` says how many entries it holds; ``lp.load`` warns (the rows after those are zeros).
* Every file is written to a temporary file renamed at the end: an interrupted save keeps the old file,
  and results saved over the file they were read from (their fields read lazily from it) are safe.
* Unit responses: a field ``p@k`` is the response to a unit drive of coil k (``p`` that of coil 0), combined
  by the drive when read (format 3.1; a 3.0 reader would take ``p@1`` for a field of its own). A sweep
  of several parameters writes them in the ``sweep`` attribute (JSON: names, how they combine, the runs).
* ``lp.load`` refuses a file of a newer format than it reads (``min_reader`` above its own), saying so.
* Files of format 2 (the same without ``/model`` and ``/study``) and of the former format (version 1,
  ``ResultStore`` / ``StudySaver``) are still read by ``lp.load``.
