"""
run.py — HPNEW in the vented (bass-reflex) enclosure on a rigid ground, 1 N on the voice coil.

  scene    : enclosure.vented_scene() — ONE air domain (inside of the box + port + outside, P2 FE with the exact
             half-space DtN on a hemisphere); the driver wetted on both faces; the walls around the port refined
  response : lp.FrequencyResponse, 20 Hz – 3 kHz (2 Hz steps below 300 Hz, then 10 Hz), the pressure field streamed
             to the result file as the sweep goes

    python3 examples/Coupling_3D/Driver_in_cavity/run.py              full sweep (~40 min)
    python3 examples/Coupling_3D/Driver_in_cavity/run.py 50,500       quick test (a few frequencies)

What this produces (the results <study>.h5 below: results/12_box_vented/<study>_<stamp>.h5,
stamped — plot.py reads the newest; meshes and caches: Results/Files/)
----------------------------------------------------------------------
  vented_merged.h5           (loudpy result format 3: driver modal amplitudes, DtN coefficients, the air field)
  vented_merged_<f>Hz.msh    one air mesh per band (built on the first run, reused afterwards)
Then run plot.py and plot_3d.py. (A faster hybrid model of the same box — modal inside, 1D port —
written with the low-level toolkit is kept in examples/legacy/vented_hybrid.)

The scene is built at the top (not meshed); meshing and solving run only when this file is run (python3 run.py),
so the interface opens it without computing (python -m loudpy.ui on this folder or file).
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

lp.set_verbosity("info")                 # progress messages (loudpy is silent by default)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))   # the shared box
from enclosure import MESHES, vented_scene  # noqa: E402

HERE = Path(__file__).resolve().parent
files = Path(__file__).resolve().parent / "Results/Files"     # this example's results
files.mkdir(parents=True, exist_ok=True)
FREQS = np.unique(np.concatenate([np.arange(20.0, 300.0, 2.0), np.arange(300.0, 3000.0 + 1e-9, 10.0)]))
tag = "vented_merged"
scene = vented_scene(mesh=False)                           # enclosure.py: cabinet, driver, merged air

# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'spl_on_the_axis',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.1, 0.0, 0.136367]},
  'view': 'curve',
  'style': {'xscale': 'log'},
  'result': 'vented_merged',
  'study': 'vented_merged'},
 {'name': 'directivity_polar',
  'quantity': 'spl',
  'where': {'kind': 'arc',
            'radius': 0.5978,
            'from': -90.0,
            'to': 90.0,
            'step': 2.0,
            'center': [0.1, 0.0, -0.06288398649974715],
            'axis': 'z',
            'toward': 'x'},
  'view': 'polar',
  'axes': ['angle'],
  'style': {},
  'at': {'f': 1000.0},
  'result': 'vented_merged',
  'study': 'vented_merged'},
 {'name': 'directivity_map',
  'quantity': 'spl',
  'where': {'kind': 'arc',
            'radius': 0.5978,
            'from': -90.0,
            'to': 90.0,
            'step': 2.0,
            'center': [0.1, 0.0, -0.06288398649974715],
            'axis': 'z',
            'toward': 'x'},
  'view': 'map',
  'style': {},
  'result': 'vented_merged',
  'study': 'vented_merged'},
 {'name': 'spl_map_on_a_plane',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.1, 0.0, -0.501235],
            'u': [0.0, 0.438162, 0.0],
            'v': [0.0, 0.0, 0.876702],
            'n': [30, 30]},
  'view': 'map',
  'at': {'f': 1000.0},
  'result': 'vented_merged',
  'study': 'vented_merged'},
 {'name': 'pressure_on_a_plane_rolling_phase',
  'quantity': 'pressure',
  'where': {'kind': 'plane',
            'origin': [0.1, 0.0, -0.501235],
            'u': [0.0, 0.438162, 0.0],
            'v': [0.0, 0.0, 0.876702],
            'n': [30, 30]},
  'view': 'map',
  'style': {'show': 'instant'},
  'at': {'f': 1000.0},
  'result': 'vented_merged',
  'study': 'vented_merged'},
 {'name': 'pressure_field_rolling_phase',
  'quantity': 'field',
  'field': 'p',
  'style': {'show': 'instant'},
  'at': {'f': 1000.0},
  'result': 'vented_merged',
  'study': 'vented_merged'},
 {'name': 'pressure_field_cut_by_a_plane',
  'quantity': 'field',
  'field': 'p',
  'where': {'kind': 'plane',
            'origin': [0.1, 0.0, -0.501235],
            'u': [0.0, 0.438162, 0.0],
            'v': [0.0, 0.0, 0.876702],
            'n': [30, 30]},
  'at': {'f': 1000.0},
  'result': 'vented_merged',
  'study': 'vented_merged'},
 {'name': 'impulse_response_on_the_axis',
  'quantity': 'pressure',
  'where': {'kind': 'point', 'point': [0.1, 0.0, 0.136367]},
  'transform': 'impulse',
  'result': 'vented_merged',
  'study': 'vented_merged'},
 {'name': 'spl_on_the_axis_table',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.1, 0.0, 0.136367]},
  'result': 'vented_merged',
  'study': 'vented_merged',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'spl_on_the_axis'}},
 {'name': 'spl_map_on_a_plane_data',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.1, 0.0, -0.501235],
            'u': [0.0, 0.438162, 0.0],
            'v': [0.0, 0.0, 0.876702],
            'n': [30, 30]},
  'result': 'vented_merged',
  'study': 'vented_merged',
  'view': 'table',
  'export': {'format': 'netCDF', 'file': 'spl_map_on_a_plane'}},
 {'name': 'pressure_field_rolling_phase_vtu',
  'quantity': 'field',
  'field': 'p',
  'at': {'f': 1000.0},
  'result': 'vented_merged',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'pressure_field_rolling_phase', 'entries': 'this one'}}]

if __name__ == "__main__":
    if len(sys.argv) > 1:                                  # quick test: a list of frequencies
        FREQS = np.array([float(x) for x in sys.argv[-1].split(",")])
        tag = "vented_merged_test"
    scene.mesh(MESHES)
    print(scene)
    study = lp.FrequencyResponse(scene, drive=lp.Force(1.0))
    res = study.solve(FREQS, store=lp.result_path(HERE, tag, study))
    print(res)
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'vented_merged')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'vented_merged.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
