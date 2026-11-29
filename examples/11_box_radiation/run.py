"""
run.py — HPNEW in its enclosure, standing on a rigid ground, radiating into the
half-space: driver (Fourier modes m = 0 … 3) + enclosure (cavity modes, rear) + exterior air
(3D FE with the exact half-space DtN on a hemisphere, front), forced by 1 N on the voice coil.

  scene : enclosure.exterior_scene() — lp.Scene(sealed_cabinet, …).cavity(…).exterior(…);
          the exterior meshes (one per band, hemisphere minus the box and the driver front) are
          built on the first run and reused afterwards

What this produces (the results <study>.h5 below: results/11_box_radiation/<study>_<stamp>.h5,
stamped — plot.py reads the newest; meshes and caches: Results/Files/)
----------------------------------------------------------------------
  - exterior_<f>Hz.msh : the exterior mesh of each band
  - exterior.h5        : driver modal amplitudes, cavity modal pressures, DtN coefficients and the
                         exterior pressure at every node (streamed during the sweep)
Then run plot.py, plot_3d.py and plot_3d_views.py.

The scene is built at the top (not meshed); meshing and solving run only when this file is run (python3 run.py),
so the interface opens it without computing (python -m loudpy.ui on this folder or file).
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

lp.set_verbosity("info")                 # progress messages (loudpy is silent by default)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))   # the shared box
from enclosure import MESHES, X0, Y0, exterior_scene  # noqa: E402

HERE = Path(__file__).resolve().parent
files = Path(__file__).resolve().parent / "Results/Files"     # this example's results
files.mkdir(parents=True, exist_ok=True)
FREQS = np.arange(20.0, 3000.0 + 1e-9, 10.0)   # [Hz]
TAG = "exterior"
scene = exterior_scene(mesh=False)

# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'spl_on_the_axis',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.1, 0.0, 0.133656]},
  'view': 'curve',
  'style': {'xscale': 'log'},
  'result': 'exterior',
  'study': 'exterior'},
 {'name': 'directivity_polar',
  'quantity': 'spl',
  'where': {'kind': 'arc',
            'radius': 0.5671,
            'from': -90.0,
            'to': 90.0,
            'step': 2.0,
            'center': [0.1, 0.0, -0.055383986499747156],
            'axis': 'z',
            'toward': 'x'},
  'view': 'polar',
  'axes': ['angle'],
  'style': {},
  'at': {'f': 1000.0},
  'result': 'exterior',
  'study': 'exterior'},
 {'name': 'directivity_map',
  'quantity': 'spl',
  'where': {'kind': 'arc',
            'radius': 0.5671,
            'from': -90.0,
            'to': 90.0,
            'step': 2.0,
            'center': [0.1, 0.0, -0.055383986499747156],
            'axis': 'z',
            'toward': 'x'},
  'view': 'map',
  'style': {},
  'result': 'exterior',
  'study': 'exterior'},
 {'name': 'spl_map_on_a_plane',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.1, 0.0, -0.471271],
            'u': [0.0, 0.415819, 0.0],
            'v': [0.0, 0.0, 0.831774],
            'n': [30, 30]},
  'view': 'map',
  'at': {'f': 1000.0},
  'result': 'exterior',
  'study': 'exterior'},
 {'name': 'pressure_on_a_plane_rolling_phase',
  'quantity': 'pressure',
  'where': {'kind': 'plane',
            'origin': [0.1, 0.0, -0.471271],
            'u': [0.0, 0.415819, 0.0],
            'v': [0.0, 0.0, 0.831774],
            'n': [30, 30]},
  'view': 'map',
  'style': {'show': 'instant'},
  'at': {'f': 1000.0},
  'result': 'exterior',
  'study': 'exterior'},
 {'name': 'pressure_field_rolling_phase',
  'quantity': 'field',
  'field': 'p',
  'style': {'show': 'instant'},
  'at': {'f': 1000.0},
  'result': 'exterior',
  'study': 'exterior'},
 {'name': 'pressure_field_cut_by_a_plane',
  'quantity': 'field',
  'field': 'p',
  'where': {'kind': 'plane',
            'origin': [0.1, 0.0, -0.471271],
            'u': [0.0, 0.415819, 0.0],
            'v': [0.0, 0.0, 0.831774],
            'n': [30, 30]},
  'at': {'f': 1000.0},
  'result': 'exterior',
  'study': 'exterior'},
 {'name': 'impulse_response_on_the_axis',
  'quantity': 'pressure',
  'where': {'kind': 'point', 'point': [0.1, 0.0, 0.133656]},
  'transform': 'impulse',
  'result': 'exterior',
  'study': 'exterior'},
 {'name': 'spl_on_the_axis_table',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.1, 0.0, 0.133656]},
  'result': 'exterior',
  'study': 'exterior',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'spl_on_the_axis'}},
 {'name': 'spl_map_on_a_plane_data',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.1, 0.0, -0.471271],
            'u': [0.0, 0.415819, 0.0],
            'v': [0.0, 0.0, 0.831774],
            'n': [30, 30]},
  'result': 'exterior',
  'study': 'exterior',
  'view': 'table',
  'export': {'format': 'netCDF', 'file': 'spl_map_on_a_plane'}},
 {'name': 'pressure_field_rolling_phase_vtu',
  'quantity': 'field',
  'field': 'p',
  'at': {'f': 1000.0},
  'result': 'exterior',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'pressure_field_rolling_phase', 'entries': 'this one'}}]

if __name__ == "__main__":
    if len(sys.argv) > 1:                          # quick test: python3 run.py 50,500
        FREQS, TAG = np.array([float(x) for x in sys.argv[1].split(",")]), "exterior_test"
    scene.mesh(MESHES)
    print(scene, f"| hemisphere {np.round(scene.hemisphere['center'], 3)} m, radius {scene.hemisphere['radius']:.3f} m")
    study = lp.FrequencyResponse(scene, drive=lp.Force(1.0))
    res = study.solve(FREQS, store=lp.result_path(HERE, TAG, study))

    # check at low frequency: compact source on a rigid ground, far field p·r → ρω²|V_front| / 2π
    i0 = int(np.argmin(np.abs(FREQS - 50.0)))
    far = np.array([[X0 + 20 * np.sin(a), Y0, 20 * np.cos(a)] for a in np.deg2rad([0, 90, 180])])
    pr = np.abs(res.far_field(far)[i0]) * 20.0
    print(f"Far field at {FREQS[i0]:.0f} Hz, 20 m, 0/90/180°: p·r = {np.round(pr, 5)} Pa·m (omnidirectional: "
          f"spread {100 * (pr.max() / pr.min() - 1):.1f} %)")
    print(res)
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'exterior')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'exterior.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
