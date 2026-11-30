# loudpy examples

Seven examples, in reading order: one woofer from its modes to a two-way speaker in a room, then elastic cabinet
walls.

| # | Example | What it shows | Time |
|---|---|---|---|
| 01 | `01_driver_modes` | the woofer's modes in vacuo, azimuthal orders 0–3 (the woofer of 05, 06) | ~3 min |
| 02 | `02_driver_transient` | its transient response to a tone burst, then the ringing | ~4.5 min |
| 03 | `03_driver_in_baffle` | in an infinite baffle, 20 Hz – 20 kHz: the air drawn by loudpy (`lp.InBaffle`), exact radiation (DtN) against PML | ~6 min |
| 04 | `04_tweeter` | the 25 mm dome tweeter: its modes, its response in a baffle to 20 kHz (the tweeter of 05, 06) | ~2 min |
| 05 | `05_two_way_sphere` | the two-way labyrinth speaker (STEP cabinet, woofer on a folded line, tweeter on a sealed chamber, LR4 crossover at 2 kHz) in free space, inside an exact-radiation sphere: 3D to 2 kHz, the full band from 03 + 04 | ~7 min |
| 06 | `06_two_way_room` | the same speaker in a small L-shaped room under a sloped ceiling (STEP, read with `rotate=`), 20 – 400 Hz, the room's modes | ~4 min |
| 07 | `07_vented_box_shells` | the woofer in a small vented box whose walls are shells (9 mm MDF, a 6 mm plywood back), in free space: elastic against rigid walls, how much air each panel moves | ~7 min |

Run them in that order (05 and 06 need the modes of 01 and 04, 05 also the responses of 03 and 04; 07 the modes of 01):

```bash
python3 examples/01_driver_modes/run.py
```

Every example folder has the same layout:

```
NN_name/
  README.md     what it shows, how to run it, the key results
  run.py        the model or scene, its studies, PLOTS (the figures and exports it makes)
  results/      the results, results/<example>/<study>_<stamp>.h5 (loudpy's format; lp.load)
  meshes/       its meshes, reused on the next run
  Results/Figures/kept    the figures; Results/Files/exports: the exported data (CSV, VTU …)
```

`shared/speaker.py` defines the two drivers (their 2D models, their 3D modal drivers, their motors), the cabinet and
the crossover once; `geometries/` holds the CAD files and the scripts that draw them (see its README).

What the examples rely on:

- the parts of both drivers are meshed with three elements across their thickness (`lp.Solid(mesh_size=None)`), so
  the structure's mesh never changes: only the air follows the wavelength (`lp.PerWavelength`, `bands=`);
- the 2D air is drawn by loudpy around a driver-only geometry (`lp.InBaffle`: baffle, front and rear air, exact
  radiation arcs or PML edges);
- the 3D speaker is a STEP file of solids (`lp.cabinets.Step`): the line's mouth named by a point inside it, two
  inside airs (the line, the sealed tweeter chamber) named by a point in each, the drivers mounted flush on the front
  panel (`lp.Mount`); the room is a STEP solid drawn z up (`lp.rooms.Step(…, rotate=(-90, 0, 0))`).

Times are on an Apple M2 (8 GB). 3D sweeps stop at 2 kHz in free space and 400 Hz in the room: a 3D air mesh grows as
f³ and its direct factorisation is what fills the memory (05: 98 000 nodes at 2 kHz, 2.6 GB); the 2D models go to
20 kHz in seconds per frequency.
