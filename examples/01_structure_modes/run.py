"""
run.py — structural modal analysis of a loudspeaker.

Damped natural frequencies and mode shapes of the whole moving structure in vacuo
(Rayleigh damping per material), with shift-invert solves spread over the band. These
in-vacuo modes are also used to identify the air-loaded structural modes of the coupled
DtN study (../FSI_DtN).

What this produces
------------------
    results/01_structure_modes/modes_<stamp>.h5   — frequencies, damping ratios, mode shapes (loudpy result format 3)

Then run plot.py.

The model is built at the top; meshing and solving run only when this file is run (python3 run.py), so the
interface opens it without computing (python -m loudpy.ui on this folder or file) and can run it in the background.
"""
from pathlib import Path
import loudpy as lp

HERE = Path(__file__).resolve().parent               # this example's folder
EXAMPLES = HERE.parent                               # examples/

lp.set_verbosity("info")                 # progress messages (loudpy is silent by default)

# ── Paths ──────────────────────────────────────────────────────────────────────
geometry = str(EXAMPLES / "Geometries/Loudspeaker/HPNEW-Sketch.geo")
mesh_path = str(HERE / "Results/Files/mesh.msh")      # reused on reruns

# ── Model ──────────────────────────────────────────────────────────────────────
size = 0.0005                                   # structural element size [m]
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
)
# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'mode_shapes',
  'quantity': 'field',
  'field': 'u',
  'style': {'deform': True},
  'result': 'modes',
  'study': 'modes'},
 {'name': 'mode_shapes_with_arrows',
  'quantity': 'field',
  'field': 'u',
  'component': 'vector',
  'style': {'deform': True},
  'result': 'modes',
  'study': 'modes'},
 {'name': 'displacement_along_the_radiating_surface',
  'quantity': 'displacement',
  'where': {'kind': 'on', 'name': 'wet_front'},
  'component': 'z',
  'axes': ['s'],
  'style': {'show': 'real'},
  'result': 'modes',
  'study': 'modes'},
 {'name': 'displacement_along_the_radiating_surface_table',
  'quantity': 'displacement',
  'where': {'kind': 'on', 'name': 'wet_front'},
  'component': 'z',
  'result': 'modes',
  'study': 'modes',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'displacement_along_the_radiating_surface'}},
 {'name': 'mode_shapes_vtu',
  'quantity': 'field',
  'field': 'u',
  'result': 'modes',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'mode_shapes', 'entries': 'this one'}}]

if __name__ == "__main__":
    model.mesh(mesh_path)                           # reused when the geometry and settings are unchanged

    # ── Modes ──────────────────────────────────────────────────────────────────────
    study = lp.Modes(model)
    modes = study.solve(f_min=20.0, f_max=40000.0, n_per_shift=30)
    print(modes)
    path = study.save(HERE, name='modes')
    print(f"Saved → {path}")
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'modes')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'modes.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
