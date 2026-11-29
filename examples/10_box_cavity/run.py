"""
run.py — HPNEW driver (azimuthal-order modes m = 0 … 3) coupled to the modes of a
non-axisymmetric 3D enclosure, forced by its voice coil (../02_azimuthal_modes/run.py
first). The front of the driver is in vacuo (only the enclosure loads it).

  scene    : enclosure.sealed_scene() — lp.Scene(sealed_cabinet, [driver at (X0, Y0)]).cavity(...)
             the cavity mesh (driver cut out with its revolved wet rear profile) is built on the
             first run, its rigid-wall modes are cached next to it (cavity_modes.h5)
  response : lp.FrequencyResponse — 1 N on the coil (axisymmetric: it drives m = 0 only; m ≥ 1
             are driven through the enclosure); coupling S_kn = ∫ (φ_k·n) ψ_n dS on the wet rear
             surface + static correction of the truncated cavity modes
  modes    : lp.Modes — coupled driver–enclosure modes

What this produces (the results <study>.h5 below: results/10_box_cavity/<study>_<stamp>.h5,
stamped — plot.py reads the newest; meshes and caches: Results/Files/)
----------------------------------------------------------------------
  - cavity.msh, cavity_modes.h5 : enclosure mesh and its modes (reused on reruns)
  - coupled.h5                  : forced response (driver modal amplitudes, modal pressures)
  - coupled_modes.h5            : coupled modes (complex s, driver and cavity components)
Then run plot.py and plot_3d.py.

The scene is built at the top (not meshed); meshing and solving run only when this file is run (python3 run.py),
so the interface opens it without computing (python -m loudpy.ui on this folder or file).
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

lp.set_verbosity("info")                 # progress messages (loudpy is silent by default)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))   # the shared box
from enclosure import MESHES, sealed_scene  # noqa: E402

HERE = Path(__file__).resolve().parent
files = Path(__file__).resolve().parent / "Results/Files"     # this example's results
files.mkdir(parents=True, exist_ok=True)
FREQS = np.geomspace(20.0, 3000.0, 700)        # forced response band [Hz]

scene = sealed_scene(mesh=False)               # enclosure.py: cabinet, driver, cavity settings

# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'spl_on_the_axis',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.1, 0.15, -0.055884]},
  'view': 'curve',
  'style': {'xscale': 'log'},
  'result': 'coupled',
  'study': 'coupled'},
 {'name': 'directivity_polar',
  'quantity': 'spl',
  'where': {'kind': 'arc',
            'radius': 0.1623,
            'from': -90.0,
            'to': 90.0,
            'step': 2.0,
            'center': [0.1, 0.15, -0.05588357380524765],
            'axis': 'z',
            'toward': 'x'},
  'view': 'polar',
  'axes': ['angle'],
  'style': {},
  'at': {'f': 1001.8655287563726},
  'result': 'coupled',
  'study': 'coupled'},
 {'name': 'directivity_map',
  'quantity': 'spl',
  'where': {'kind': 'arc',
            'radius': 0.1623,
            'from': -90.0,
            'to': 90.0,
            'step': 2.0,
            'center': [0.1, 0.15, -0.05588357380524765],
            'axis': 'z',
            'toward': 'x'},
  'view': 'map',
  'style': {},
  'result': 'coupled',
  'study': 'coupled'},
 {'name': 'spl_map_on_a_plane',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.1, -0.015, -0.158312],
            'u': [0.0, 0.33, 0.0],
            'v': [0.0, 0.0, 0.204856],
            'n': [30, 30]},
  'view': 'map',
  'at': {'f': 1001.8655287563726},
  'result': 'coupled',
  'study': 'coupled'},
 {'name': 'pressure_on_a_plane_rolling_phase',
  'quantity': 'pressure',
  'where': {'kind': 'plane',
            'origin': [0.1, -0.015, -0.158312],
            'u': [0.0, 0.33, 0.0],
            'v': [0.0, 0.0, 0.204856],
            'n': [30, 30]},
  'view': 'map',
  'style': {'show': 'instant'},
  'at': {'f': 1001.8655287563726},
  'result': 'coupled',
  'study': 'coupled'},
 {'name': 'pressure_field_rolling_phase',
  'quantity': 'field',
  'field': 'p',
  'style': {'show': 'instant'},
  'at': {'f': 1001.8655287563726},
  'result': 'coupled',
  'study': 'coupled'},
 {'name': 'pressure_field_cut_by_a_plane',
  'quantity': 'field',
  'field': 'p',
  'where': {'kind': 'plane',
            'origin': [0.1, -0.015, -0.158312],
            'u': [0.0, 0.33, 0.0],
            'v': [0.0, 0.0, 0.204856],
            'n': [30, 30]},
  'at': {'f': 1001.8655287563726},
  'result': 'coupled',
  'study': 'coupled'},
 {'name': 'impulse_response_on_the_axis',
  'quantity': 'pressure',
  'where': {'kind': 'point', 'point': [0.1, 0.15, -0.055884]},
  'transform': 'impulse',
  'result': 'coupled',
  'study': 'coupled'},
 {'name': 'spl_on_the_axis_table',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.1, 0.15, -0.055884]},
  'result': 'coupled',
  'study': 'coupled',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'spl_on_the_axis'}},
 {'name': 'spl_map_on_a_plane_data',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.1, -0.015, -0.158312],
            'u': [0.0, 0.33, 0.0],
            'v': [0.0, 0.0, 0.204856],
            'n': [30, 30]},
  'result': 'coupled',
  'study': 'coupled',
  'view': 'table',
  'export': {'format': 'netCDF', 'file': 'spl_map_on_a_plane'}},
 {'name': 'pressure_field_rolling_phase_vtu',
  'quantity': 'field',
  'field': 'p',
  'at': {'f': 1001.8655287563726},
  'result': 'coupled',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'pressure_field_rolling_phase', 'entries': 'this one'}}]

if __name__ == "__main__":
    scene.mesh(MESHES)
    print(scene)
    study = lp.FrequencyResponse(scene, drive=lp.Force(1.0))
    res = study.solve(FREQS, store=lp.result_path(HERE, 'coupled', study))
    print(res)
    modes = lp.Modes(scene).solve(f_max=FREQS[-1] * 1.5)
    modes.save(HERE, name='coupled_modes')
    print(f"{len(modes)} coupled modes ≤ {FREQS[-1] * 1.5:.0f} Hz")
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'coupled')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'coupled.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
