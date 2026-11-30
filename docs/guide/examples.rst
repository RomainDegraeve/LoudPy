Examples
========

``examples/`` holds seven examples in reading order, from one woofer to a two-way speaker in a room, then elastic
cabinet walls. Each folder has a
``README.md`` (what it shows, how to run it, the key results) and a ``run.py`` (the model or scene, its studies and
``PLOTS``, the figures and exports it draws from the stored results: ``results/<example>/<study>_<stamp>.h5``,
``Results/Figures/kept``, ``Results/Files/exports``). Paths are relative to each script, so they run from anywhere;
meshes are reused on the next run.

========================= ==========================================================================================
``01_driver_modes``       the woofer's modes in vacuo, azimuthal orders 0–3 (its parts three elements thick)
``02_driver_transient``   its transient response to a tone burst, then the ringing (``lp.Transient``, probes)
``03_driver_in_baffle``   in an infinite baffle, 20 Hz – 20 kHz, 2.83 V: the air drawn by loudpy (``lp.InBaffle``),
                          exact radiation arcs (DtN) against PML (they agree to 0.24 dB), remeshed per band
``04_tweeter``            a 25 mm dome tweeter: its modes, its response in a baffle to 20 kHz
``05_two_way_sphere``     a two-way labyrinth speaker — a STEP cabinet (a folded line, a sealed tweeter chamber: two
                          inside airs), both drivers mounted flush (``lp.Mount``), an active LR4 crossover
                          (``lp.Circuit``) — in free space inside an exact-radiation sphere (3D to 2 kHz), and the
                          full band from the 2D models
``06_two_way_room``       the same speaker in an L-shaped room under a sloped ceiling (a STEP drawn z up, read with
                          ``rotate=``), walls absorbing per band, 20 – 400 Hz on the room's modes
``07_vented_box_shells``  the woofer in a small vented box whose walls are shells (``scene.walls``: 9 mm MDF, a 6 mm
                          plywood back, ``lp.cabinets.Panel``) in free space: elastic against rigid walls, the air
                          each panel moves
========================= ==========================================================================================

``shared/speaker.py`` defines the two drivers, the cabinet and the crossover once; ``geometries/`` holds the CAD
files and the scripts that draw them. ``examples/README.md`` lists the run times.
