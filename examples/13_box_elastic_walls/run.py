"""
run.py — the sealed box of 10_box_cavity with ELASTIC walls: MDF shells (MITC3) on the walls of the cavity mesh,
panel edges clamped, coupled to the cavity air through their in-vacuo modes. The driver front and the outside of
the walls are in vacuo (cavity configuration). Needs 02_azimuthal_modes (driver modes).

  scene    : enclosure.sealed_scene() + scene.walls("MDF", thickness=WALL)
  walls    : lp.Modes(scene, physics="walls") — the in-vacuo wall (panel) modes
  response : lp.FrequencyResponse, 1 N on the coil, 20 Hz – 3 kHz (the band of 10_box_cavity)

    python3 examples/13_box_elastic_walls/run.py            full band (~8 min)
    python3 examples/13_box_elastic_walls/run.py --smoke    four frequencies

What this produces (the results <study>.h5 below: results/13_box_elastic_walls/<study>_<stamp>.h5,
stamped — plot.py reads the newest; meshes and caches: Results/Files/)
----------------------------------------------------------------------
  walls_modes.csv     the wall modes (frequency, damping ratio, volume displacement per unit modal amplitude)
  coupled_walls.h5    the response with elastic walls (driver and wall modal amplitudes)
Then run plot.py (it compares with the rigid box of 10_box_cavity).

The scene is built at the top (not meshed); meshing and solving run only when this file is run (python3 run.py),
so the interface opens it without computing (python -m loudpy.ui on this folder or file).
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))      # the shared box
from enclosure import MESHES, sealed_scene  # noqa: E402

lp.set_verbosity("info")
files = HERE / "Results/Files"
files.mkdir(parents=True, exist_ok=True)
WALL = 0.012                                         # MDF wall thickness [m] (thin, to show the panel modes)
FREQS = np.geomspace(20.0, 3000.0, 700)              # the band of 10_box_cavity [Hz]
scene = sealed_scene(mesh=False)
scene.walls("MDF", thickness=WALL)                   # lp.Rayleigh() damping of the MDF fit, panel edges clamped

# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'spl_on_the_axis',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.1, 0.15, -0.055884]},
  'view': 'curve',
  'style': {'xscale': 'log'},
  'result': 'coupled_walls',
  'study': 'coupled_walls'},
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
  'result': 'coupled_walls',
  'study': 'coupled_walls'},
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
  'result': 'coupled_walls',
  'study': 'coupled_walls'},
 {'name': 'spl_map_on_a_plane',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.1, -0.015, -0.158312],
            'u': [0.0, 0.33, 0.0],
            'v': [0.0, 0.0, 0.204856],
            'n': [30, 30]},
  'view': 'map',
  'at': {'f': 1001.8655287563726},
  'result': 'coupled_walls',
  'study': 'coupled_walls'},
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
  'result': 'coupled_walls',
  'study': 'coupled_walls'},
 {'name': 'pressure_field_rolling_phase',
  'quantity': 'field',
  'field': 'p',
  'style': {'show': 'instant'},
  'at': {'f': 1001.8655287563726},
  'result': 'coupled_walls',
  'study': 'coupled_walls'},
 {'name': 'pressure_field_cut_by_a_plane',
  'quantity': 'field',
  'field': 'p',
  'where': {'kind': 'plane',
            'origin': [0.1, -0.015, -0.158312],
            'u': [0.0, 0.33, 0.0],
            'v': [0.0, 0.0, 0.204856],
            'n': [30, 30]},
  'at': {'f': 1001.8655287563726},
  'result': 'coupled_walls',
  'study': 'coupled_walls'},
 {'name': 'impulse_response_on_the_axis',
  'quantity': 'pressure',
  'where': {'kind': 'point', 'point': [0.1, 0.15, -0.055884]},
  'transform': 'impulse',
  'result': 'coupled_walls',
  'study': 'coupled_walls'},
 {'name': 'spl_on_the_axis_table',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.1, 0.15, -0.055884]},
  'result': 'coupled_walls',
  'study': 'coupled_walls',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'spl_on_the_axis'}},
 {'name': 'spl_map_on_a_plane_data',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.1, -0.015, -0.158312],
            'u': [0.0, 0.33, 0.0],
            'v': [0.0, 0.0, 0.204856],
            'n': [30, 30]},
  'result': 'coupled_walls',
  'study': 'coupled_walls',
  'view': 'table',
  'export': {'format': 'netCDF', 'file': 'spl_map_on_a_plane'}},
 {'name': 'pressure_field_rolling_phase_vtu',
  'quantity': 'field',
  'field': 'p',
  'at': {'f': 1001.8655287563726},
  'result': 'coupled_walls',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'pressure_field_rolling_phase', 'entries': 'this one'}}]

if __name__ == "__main__":
    if "--smoke" in sys.argv:
        FREQS = np.array([50.0, 200.0, 800.0, 1500.0])
    scene.mesh(MESHES)
    print(scene)
    walls = lp.Modes(scene, physics="walls").solve(f_max=FREQS[-1] * 2)
    np.savetxt(files / "walls_modes.csv", np.column_stack([walls.frequencies, walls.extra("zeta"),
                                                           walls.extra("volume_disp")]),
               delimiter=",", header="f_Hz,zeta,volume_displacement_m3", comments="")
    print(f"{len(walls.frequencies)} wall modes, first {np.round(walls.frequencies[:6], 1)} Hz → walls_modes.csv")
    study = lp.FrequencyResponse(scene, drive=lp.Force(1.0))
    res = study.solve(FREQS, store=lp.result_path(HERE, 'coupled_walls', study))
    print(res)
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'coupled_walls')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'coupled_walls.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
