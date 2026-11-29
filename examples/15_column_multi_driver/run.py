"""
run.py — three identical HPNEW drivers in a column with a folded transmission line,
on a rigid ground, driven in phase (DRIVE, default 1 N on each voice coil).

  - drivers : the azimuthal-order modes of ../02_azimuthal_modes (m = 0 … 3), the same
              lp.Driver placed three times; their modal coordinates are stacked (top, middle,
              bottom), and they interact through the air
  - air     : ONE domain (lp.Scene.merged) — inside of the line + mouth + exterior half-space,
              P2 FE + exact half-space DtN on a hemisphere; every driver wetted on both faces
  - force   : 1 N on each coil (axisymmetric: drives m = 0); m ≥ 1 of the top and bottom drivers
              are driven by the non-symmetric air load

Run ../02_azimuthal_modes/run.py first (driver modes). The meshes are built on
the first run (one per band) and reused afterwards.

Quick check of a few frequencies (separate column_test.h5):  python3 run.py 40,100,300

Electrical side: the drivers' motor (column.driver: Re 8 Ω, Bl 7 T·m, Le 4 mH, n 0.8) and two circuits — `parallel`
(the three coils on one 2.83 V amplifier) and `two_way` (a Linkwitz–Riley 4 crossover at 300 Hz: the top driver
high-passed, the middle and bottom ones low-passed). python3 run.py circuit [40,100,300] solves the column driven by
`parallel` (column_circuit.h5: each coil solved on its own, so the result can then be driven by `two_way` — or any
circuit drawn in the interface — without solving again: res.redrive(two_way)); one force on the three coils at once
(the default run) is one response.

What this produces (the results <study>.h5 below: results/15_column_multi_driver/<study>_<stamp>.h5,
stamped — plot.py reads the newest; meshes and caches: Results/Files/)
----------------------------------------------------------------------
  - column.h5        : modal amplitudes, DtN coefficients and the pressure at every node, per
                       frequency (loudpy result format 3; the field is written as the sweep goes)
  - column_circuit.h5: the same driven by the circuit `parallel` (python3 run.py circuit)
  - air_<f>Hz.msh    : the air mesh of each band
Then run plot.py and plot_3d.py.

The scene is built at the top (not meshed); meshing and solving run only when this file is run (python3 run.py),
so the interface opens it without computing (python -m loudpy.ui on this folder or file).
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent               # this example's folder
EXAMPLES = HERE.parent                               # examples/

lp.set_verbosity("info")                 # progress messages (loudpy is silent by default)
from column import CENTERS, NAMES, cabinet, driver, line_length, quarter_wave

files = (HERE / "Results/Files")
F_MAX = 1000.0                                 # top of the sweep [Hz] (2 kHz: 169k nodes, > 8 GB RAM)
FREQS = np.unique(np.concatenate([np.arange(20.0, 300.0, 2.0), np.arange(300.0, F_MAX + 1e-9, 10.0)]))
DRIVE = {"top": lp.Force(1.0), "middle": lp.Force(1.0), "bottom": lp.Force(1.0)}
BANDS = [(20.0, 1000.0), (1000.0, 2000.0)]     # one mesh each [Hz]
TAG = "column"
hp = driver()
scene = lp.Scene(cabinet, [hp.place(name, at=c) for name, c in zip(NAMES, CENTERS)])
scene.merged(ground="y", bands=[b for b in BANDS if b[0] < FREQS.max()],
             points_per_wavelength=4.0, max_size=0.07, driver_size=0.004, margin=0.05)
C = lp.circuit                                       # the electrical side (the coils: the drivers' motors)
parallel = lp.Circuit(C.Source("amp", "in", U=2.83), *[C.Coil(f"coil_{n}", "in", "0", driver=n) for n in NAMES])
two_way = lp.Circuit(C.Source("amp", "in", U=2.83),
                     C.Filter("high", "in", "t", [C.linkwitz_riley(4, 300.0, "high")]),
                     C.Filter("low", "in", "w", [C.linkwitz_riley(4, 300.0, "low")]),
                     C.Coil("coil_top", "t", "0", driver="top"), C.Coil("coil_middle", "w", "0", driver="middle"),
                     C.Coil("coil_bottom", "w", "0", driver="bottom"))

# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'spl_on_the_axis',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.07, 0.0, 0.292658]},
  'view': 'curve',
  'style': {'xscale': 'log'},
  'result': 'column',
  'study': 'column'},
 {'name': 'directivity_polar',
  'quantity': 'spl',
  'where': {'kind': 'arc',
            'radius': 1.1101,
            'from': -90.0,
            'to': 90.0,
            'step': 2.0,
            'center': [0.07, 0.0, -0.07738398649974716],
            'axis': 'z',
            'toward': 'x'},
  'view': 'polar',
  'axes': ['angle'],
  'style': {},
  'at': {'f': 1000.0},
  'result': 'column',
  'study': 'column'},
 {'name': 'directivity_map',
  'quantity': 'spl',
  'where': {'kind': 'arc',
            'radius': 1.1101,
            'from': -90.0,
            'to': 90.0,
            'step': 2.0,
            'center': [0.07, 0.0, -0.07738398649974716],
            'axis': 'z',
            'toward': 'x'},
  'view': 'map',
  'style': {},
  'result': 'column',
  'study': 'column'},
 {'name': 'spl_map_on_a_plane',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.07, 0.0, -0.891477],
            'u': [0.0, 0.813906, 0.0],
            'v': [0.0, 0.0, 1.628187],
            'n': [30, 30]},
  'view': 'map',
  'at': {'f': 1000.0},
  'result': 'column',
  'study': 'column'},
 {'name': 'pressure_on_a_plane_rolling_phase',
  'quantity': 'pressure',
  'where': {'kind': 'plane',
            'origin': [0.07, 0.0, -0.891477],
            'u': [0.0, 0.813906, 0.0],
            'v': [0.0, 0.0, 1.628187],
            'n': [30, 30]},
  'view': 'map',
  'style': {'show': 'instant'},
  'at': {'f': 1000.0},
  'result': 'column',
  'study': 'column'},
 {'name': 'pressure_field_cut_by_a_plane',
  'quantity': 'field',
  'field': 'p',
  'where': {'kind': 'plane',
            'origin': [0.07, 0.0, -0.891477],
            'u': [0.0, 0.813906, 0.0],
            'v': [0.0, 0.0, 1.628187],
            'n': [30, 30]},
  'at': {'f': 1000.0},
  'result': 'column',
  'study': 'column'},
 {'name': 'impulse_response_on_the_axis',
  'quantity': 'pressure',
  'where': {'kind': 'point', 'point': [0.07, 0.0, 0.292658]},
  'transform': 'impulse',
  'result': 'column',
  'study': 'column'},
 {'name': 'spl_on_the_axis_table',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.07, 0.0, 0.292658]},
  'result': 'column',
  'study': 'column',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'spl_on_the_axis'}},
 {'name': 'spl_map_on_a_plane_data',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.07, 0.0, -0.891477],
            'u': [0.0, 0.813906, 0.0],
            'v': [0.0, 0.0, 1.628187],
            'n': [30, 30]},
  'result': 'column',
  'study': 'column',
  'view': 'table',
  'export': {'format': 'netCDF', 'file': 'spl_map_on_a_plane'}},
 {'name': 'pressure_field_cut_by_a_plane_vtu',
  'quantity': 'field',
  'field': 'p',
  'where': {'kind': 'plane',
            'origin': [0.07, 0.0, -0.891477],
            'u': [0.0, 0.813906, 0.0],
            'v': [0.0, 0.0, 1.628187],
            'n': [30, 30]},
  'at': {'f': 1000.0},
  'result': 'column',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'pressure_field_cut_by_a_plane', 'entries': 'this one'}}]

if __name__ == "__main__":
    args = sys.argv[1:]
    if "circuit" in args:                          # driven by the amplifier: python3 run.py circuit
        args.remove("circuit")
        DRIVE, TAG = parallel, "column_circuit"
    if args:                                       # quick test: python3 run.py 40,100,300
        FREQS = np.array([float(x) for x in args[0].split(",")])
        TAG += "_test"
        scene.merged(ground="y", bands=[b for b in BANDS if b[0] < FREQS.max()],
                     points_per_wavelength=4.0, max_size=0.07, driver_size=0.004, margin=0.05)
    scene.mesh(files)
    print(f"{hp} ×{len(NAMES)} | line {line_length():.3f} m, quarter-wave estimate {quarter_wave():.1f} Hz | "
          f"{len(FREQS)} frequencies ≤ {FREQS.max():.0f} Hz")
    study = lp.FrequencyResponse(scene, drive=DRIVE)
    res = study.solve(FREQS, store=lp.result_path(HERE, TAG, study))
    print(res)
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'column')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'column.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
