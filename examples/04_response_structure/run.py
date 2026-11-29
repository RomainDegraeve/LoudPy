"""
run.py — structural harmonic sweep (structure only, no air).

The structural matrices (K, M, C) are assembled once and (−ω²M + jωC + K) u = F is solved at
every frequency (the factorisation is reused between close frequencies). Valid when the air
load on the cone is negligible, or handled separately.

What this produces
------------------
    results/04_response_structure/sweep_<stamp>.h5   — one entry per frequency (loudpy result format 3)

Then run plot.py.

The model is built at the top; meshing and solving run only when this file is run (python3 run.py), so the
interface opens it without computing (python -m loudpy.ui on this folder or file) and can run it in the background.
"""
from pathlib import Path
import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent               # this example's folder
EXAMPLES = HERE.parent                               # examples/

lp.set_verbosity("info")                 # progress messages (loudpy is silent by default)

# ── Paths ──────────────────────────────────────────────────────────────────────
geometry = str(EXAMPLES / "Geometries/Loudspeaker/HPNEW-Sketch.geo")
mesh_path = str(HERE / "Results/Files/mesh.msh")   # reused on reruns

# ── Sweep ──────────────────────────────────────────────────────────────────────
freqs = np.logspace(np.log10(10), np.log10(20000), 3000)   # [Hz]
force = 1.0                                                 # on the voice coil [N]

# ── Model ──────────────────────────────────────────────────────────────────────
size = 0.0005
model = lp.Model(geometry)
model.add(
    lp.Solid("cone", "Paper", mesh_size=size),
    lp.Solid("coil", "Copper", mesh_size=size),
    lp.Solid("surround", "Rubber", mesh_size=size),
    lp.Solid("spider", "PhenolicCloth", mesh_size=size),
    lp.Solid("former", "Kapton", mesh_size=size),
    lp.Solid("glue", "SolidGlue", mesh_size=size),
    lp.Solid("dustcap", "Polypropylene", mesh_size=size),
    lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim")), lp.Clamped("axis", dofs="r"),
    lp.Coil("coil_drive"),
    lp.FluidStructure("wet_front"),     # kept in the results for the plots
    lp.FluidStructure("wet_rear"),
)
# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'displacement_at_a_point',
  'quantity': 'displacement',
  'where': {'kind': 'point', 'point': [-0.0, 0.013]},
  'component': 'z',
  'style': {'xscale': 'log', 'yscale': 'log'},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'velocity_at_a_point',
  'quantity': 'velocity',
  'where': {'kind': 'point', 'point': [-0.0, 0.013]},
  'component': 'z',
  'style': {'xscale': 'log', 'yscale': 'log'},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'structure_deformed',
  'quantity': 'field',
  'field': 'u',
  'style': {'deform': True},
  'at': {'f': 999.9781200158551},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'displacement_along_the_radiating_surface',
  'quantity': 'displacement',
  'where': {'kind': 'on', 'name': 'wet_rear'},
  'component': 'z',
  'axes': ['s'],
  'style': {'show': 'abs'},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'displacement_at_a_point_table',
  'quantity': 'displacement',
  'where': {'kind': 'point', 'point': [-0.0, 0.013]},
  'component': 'z',
  'result': 'sweep',
  'study': 'sweep',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'displacement_at_a_point'}},
 {'name': 'structure_deformed_vtu',
  'quantity': 'field',
  'field': 'u',
  'at': {'f': 999.9781200158551},
  'result': 'sweep',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'structure_deformed', 'entries': 'this one'}}]

if __name__ == "__main__":
    model.mesh(mesh_path)

    # ── Solve ──────────────────────────────────────────────────────────────────────
    study = lp.FrequencyResponse(model, drive=lp.Force(force))
    res = study.solve(freqs)
    print(res)
    path = study.save(HERE, name='sweep')
    print(f"Saved → {path}")
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'sweep')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'sweep.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
