"""
run.py — coupled structure + air (FSI) frequency sweep driven by a voltage on the
voice coil (electrical circuit Ze = Re + (jω)^n Le, force factor Bl).

The air mesh follows the wavelength (lp.PerWavelength): a new mesh when the sweep crosses
one of REMESH_AT; the air element size, the PML thickness, element size and tuning follow
the wavelength at the first frequency of each band.

What this produces
------------------
    results/06_response_voltage/sweep_<stamp>.h5         — all frequencies, one block per mesh (loudpy result format 3),
                                     with the coil current I_coil per frequency
    Results/Files/mesh_<f>Hz.msh   — the mesh of each band (reused on reruns)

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
files = str(HERE / "Results/Files")

# ── Sweep and drive ────────────────────────────────────────────────────────────
# integer-valued frequencies avoid duplicate FFT bins against time-domain results
freqs = np.concatenate([
    np.array([20, 30, 40, 50, 60, 70, 80]),
    np.linspace(82, 150, 80),
    np.linspace(151, 300, 60),
    np.linspace(301, 1500, 60),
    np.linspace(1501, 20000, 140),
])
P, Re = 1.0, 8.0                                # 1 W into the coil resistance
drive = lp.Voltage(np.sqrt(P * Re), Re=Re, Le=4e-3, n=0.8, Bl=7.0)
REMESH_AT = [20, 40, 80, 160, 320, 640, 1280, 1810, 2560, 3620, 5120, 7240, 10240, 15000]   # [Hz]

# ── Model ──────────────────────────────────────────────────────────────────────
size = 0.0005
model = lp.Model(geometry)
model.add(
    lp.Solid("cone", "Paper", mesh_size=size),
    lp.Solid("coil", "Copper", mesh_size=0.0015),
    lp.Solid("surround", "Rubber", mesh_size=size),
    lp.Solid("spider", "PhenolicCloth", mesh_size=size),
    lp.Solid("former", "Kapton", mesh_size=size),
    lp.Solid("glue", "SolidGlue", mesh_size=size),
    lp.Solid("dustcap", "Polypropylene", mesh_size=size),
    lp.Air("air", mesh_size=0.005),
    lp.PML("PML", thickness=0.1, tuned_to=1000.0),   # strength / profile of the Air material; the remeshed bands
                                                     # set their own thickness and tuning
    lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim")), lp.Clamped("axis", dofs="r"),
    lp.Coil("coil_drive"),
    lp.FluidStructure("wet_front"),
    lp.FluidStructure("wet_rear"),
)

# air: λ/6 (at most 5 mm); PML: one wavelength thick, 8 elements across, tuned to the band start
remesh = lp.PerWavelength(bands=REMESH_AT, air_elements=6, air_max_size=0.005,
                          pml_thickness=1.0, pml_elements=8, c=344.0, folder=files)

# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'spl_on_the_axis',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.0, 0.153838]},
  'view': 'curve',
  'style': {'xscale': 'log'},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'impedance_bode', 'quantity': 'impedance', 'view': 'bode', 'result': 'sweep', 'study': 'sweep'},
 {'name': 'directivity_polar',
  'quantity': 'spl',
  'where': {'kind': 'arc', 'radius': 0.28675, 'from': 0.0, 'to': 180.0, 'step': 2.0, 'center': [0.0, 0.038233]},
  'view': 'polar',
  'axes': ['angle'],
  'style': {'mirror': True},
  'at': {'f': 991.9491525423729},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'directivity_map',
  'quantity': 'spl',
  'where': {'kind': 'arc', 'radius': 0.28675, 'from': 0.0, 'to': 180.0, 'step': 2.0, 'center': [0.0, 0.038233]},
  'view': 'map',
  'style': {'mirror': True},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'spl_map_on_a_plane',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.0, -0.133818],
            'u': [0.286751, 0.0],
            'v': [0.0, 0.458801],
            'n': [60, 80]},
  'view': 'map',
  'at': {'f': 991.9491525423729},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'pressure_on_a_plane_rolling_phase',
  'quantity': 'pressure',
  'where': {'kind': 'plane',
            'origin': [0.0, -0.133818],
            'u': [0.286751, 0.0],
            'v': [0.0, 0.458801],
            'n': [60, 80]},
  'view': 'map',
  'style': {'show': 'instant'},
  'at': {'f': 991.9491525423729},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'pressure_and_structure',
  'quantity': 'field',
  'field': 'p+u',
  'style': {'show': 'instant', 'deform': True},
  'at': {'f': 991.9491525423729},
  'result': 'sweep',
  'study': 'sweep'},
 {'name': 'spl_on_the_axis_table',
  'quantity': 'spl',
  'where': {'kind': 'point', 'point': [0.0, 0.153838]},
  'result': 'sweep',
  'study': 'sweep',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'spl_on_the_axis'}},
 {'name': 'spl_map_on_a_plane_data',
  'quantity': 'spl',
  'where': {'kind': 'plane',
            'origin': [0.0, -0.133818],
            'u': [0.286751, 0.0],
            'v': [0.0, 0.458801],
            'n': [60, 80]},
  'result': 'sweep',
  'study': 'sweep',
  'view': 'table',
  'export': {'format': 'netCDF', 'file': 'spl_map_on_a_plane'}}]

if __name__ == "__main__":
    # ── Solve ──────────────────────────────────────────────────────────────────────
    study = lp.FrequencyResponse(model, drive=drive)
    res = study.solve(freqs, remesh=remesh)
    print(res)
    path = study.save(HERE, name='sweep')
    print(f"Saved → {path}")
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'sweep')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'sweep.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
