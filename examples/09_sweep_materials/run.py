"""
run.py — a MATERIAL sweep: the HPNEW driver in vacuo for every stiffness of its surround and spider.

The Young's moduli of the two suspension parts are model parameters (lp.P) and replace the library values of
Rubber and PhenolicCloth; the geometry and the mesh do not change, so every run reuses the same mesh.

  model    : the driver of 04_response_structure, E of the surround and of the spider = lp.P(...)
  sweep    : lp.Sweep(lp.FrequencyResponse(model, drive=lp.Force(1.0)), {…}) — all combinations (3 × 3 = 9 runs),
             20 Hz – 2 kHz, 1 N on the voice coil

What this produces (the results <study>.h5 below: results/09_sweep_materials/<study>_<stamp>.h5,
stamped — plot.py reads the newest; meshes and caches: Results/Files/)
----------------------------------------------------------------------
  speaker_sweep.h5           every run in one file (lp.load gives the SweepResults back)
Then run plot.py.

The model is built at the top; meshing and solving run only when this file is run (python3 run.py), so the
interface opens it without computing (python -m loudpy.ui on this folder or file) and can run it in the background.
"""
from pathlib import Path
import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent               # this example's folder
EXAMPLES = HERE.parent                               # examples/

lp.set_verbosity("info")

geometry = str(EXAMPLES / "Geometries/Loudspeaker/HPNEW-Sketch.geo")
files = str(HERE / "Results/Files")
E_RUBBER, E_PHENOLIC = lp.materials["Rubber"].E, lp.materials["PhenolicCloth"].E    # library values [Pa]
FACTORS = [0.5, 1.0, 2.0]                                                            # × the library value
FREQS = np.geomspace(20.0, 2000.0, 300)

size = 0.0005
model = lp.Model(geometry, parameters=lp.Parameters(E_surround=E_RUBBER, E_spider=E_PHENOLIC))
model.add(
    lp.Solid("cone", "Paper", mesh_size=size),
    lp.Solid("coil", "Copper", mesh_size=size),
    lp.Solid("surround", "Rubber", E=lp.P("E_surround"), mesh_size=size),
    lp.Solid("spider", "PhenolicCloth", E=lp.P("E_spider"), mesh_size=size),
    lp.Solid("former", "Kapton", mesh_size=size),
    lp.Solid("glue", "SolidGlue", mesh_size=size),
    lp.Solid("dustcap", "Polypropylene", mesh_size=size),
    lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim")), lp.Clamped("axis", dofs="r"),
    lp.Coil("coil_drive"),
)
# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'displacement_at_a_point',
  'quantity': 'displacement',
  'where': {'kind': 'point', 'point': [-0.0, 0.013]},
  'component': 'z',
  'style': {'xscale': 'log', 'yscale': 'log'},
  'result': 'speaker_sweep',
  'study': 'speaker_sweep'},
 {'name': 'velocity_at_a_point',
  'quantity': 'velocity',
  'where': {'kind': 'point', 'point': [-0.0, 0.013]},
  'component': 'z',
  'style': {'xscale': 'log', 'yscale': 'log'},
  'result': 'speaker_sweep',
  'study': 'speaker_sweep'},
 {'name': 'structure_deformed',
  'quantity': 'field',
  'field': 'u',
  'style': {'deform': True},
  'at': {'f': 1000.0613684982181},
  'result': 'speaker_sweep',
  'study': 'speaker_sweep'},
 {'name': 'displacement_along_the_radiating_surface',
  'quantity': 'displacement',
  'where': {'kind': 'on', 'name': 'rims'},
  'component': 'z',
  'axes': ['s'],
  'style': {'show': 'abs'},
  'result': 'speaker_sweep',
  'study': 'speaker_sweep'},
 {'name': 'displacement_at_a_point_table',
  'quantity': 'displacement',
  'where': {'kind': 'point', 'point': [-0.0, 0.013]},
  'component': 'z',
  'result': 'speaker_sweep',
  'study': 'speaker_sweep',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'displacement_at_a_point'}},
 {'name': 'structure_deformed_vtu',
  'quantity': 'field',
  'field': 'u',
  'at': {'f': 1000.0613684982181},
  'result': 'speaker_sweep',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'structure_deformed', 'entries': 'this one'}}]

if __name__ == "__main__":
    model.mesh(f"{files}/speaker.msh")

    study = lp.FrequencyResponse(model, drive=lp.Force(1.0))
    sweep = lp.Sweep(study, {"E_surround": [k * E_RUBBER for k in FACTORS],
                             "E_spider": [k * E_PHENOLIC for k in FACTORS]}).solve(FREQS)
    print(sweep)
    sweep.save(HERE, name='speaker_sweep')
    print(f"Saved → {files}/speaker_sweep.h5")
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'speaker_sweep')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'speaker_sweep.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
