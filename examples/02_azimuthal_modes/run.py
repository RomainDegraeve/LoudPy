"""
run.py — non-axisymmetric (azimuthal order m) modes of the loudspeaker.

The structure is axisymmetric, so its 3D modes separate into azimuthal orders m:

    u_r = U_r(r,z) cos mθ,   u_z = U_z(r,z) cos mθ,   u_θ = U_θ(r,z) sin mθ

  m = 0 : axisymmetric modes (pistonic, breakup) — the only ones the voice coil drives
  m = 1 : rocking (tilting of the moving parts), excited by any asymmetric load
          (box, neighbouring drivers, off-axis mass, ...)
  m ≥ 2 : ovalisation and higher circumferential modes of the cone / surround

Each order is a 2D problem on the same meridian mesh (3 DOF per node for m ≥ 1, exact axis
conditions set automatically), solved with the same multishift solver, Rayleigh damping and
normalisation as the axisymmetric modes, so the modes of all orders can be combined in a
modal superposition (e.g. coupled to a 3D box: ../../Coupling_3D).

Clamped boundaries: "_rz_" also blocks the azimuthal displacement for m ≥ 1. The axis
condition ("_r_" on r = 0) is replaced automatically by the exact one of each m.

What this produces
------------------
    results/02_azimuthal_modes/eigen_fourier_<stamp>.h5   — one mode set per order m (loudpy result format 3)

Then run plot.py and plot_3d.py.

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
mesh_path = str(HERE / "Results/Files/mesh.msh")   # reused on reruns

# ── Settings ───────────────────────────────────────────────────────────────────
ORDERS = [0, 1, 2, 3, 4]       # azimuthal orders m
F_MIN, F_MAX = 20.0, 16000.0   # band of the mode search [Hz]
N_PER_SHIFT = 30               # eigenvalues requested per shift

# ── Model (same loudspeaker and materials as ../Meca) ──────────────────────────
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
    lp.Coil("coil_drive", motor=lp.circuit.Semi(Re=8.0, Bl=7.0, Le=4e-3, n=0.8)),   # its motor: kept in the modes file
    lp.FluidStructure("wet_front"),
)
# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve and by plot.py (lp.plot.save_plots), kept as plot / export nodes by the interface ─────────
PLOTS = [{'name': 'mode_shapes',
  'quantity': 'field',
  'field': 'u',
  'style': {'deform': True},
  'result': 'eigen_fourier',
  'study': 'eigen_fourier'},
 {'name': 'mode_shapes_with_arrows',
  'quantity': 'field',
  'field': 'u',
  'component': 'vector',
  'style': {'deform': True},
  'result': 'eigen_fourier',
  'study': 'eigen_fourier'},
 {'name': 'displacement_along_the_radiating_surface',
  'quantity': 'displacement',
  'where': {'kind': 'on', 'name': 'wet_front'},
  'component': 'z',
  'axes': ['s'],
  'style': {'show': 'real'},
  'result': 'eigen_fourier',
  'study': 'eigen_fourier'},
 {'name': 'displacement_along_the_radiating_surface_table',
  'quantity': 'displacement',
  'where': {'kind': 'on', 'name': 'wet_front'},
  'component': 'z',
  'result': 'eigen_fourier',
  'study': 'eigen_fourier',
  'view': 'table',
  'export': {'format': 'CSV', 'file': 'displacement_along_the_radiating_surface'}},
 {'name': 'mode_shapes_vtu',
  'quantity': 'field',
  'field': 'u',
  'result': 'eigen_fourier',
  'view': 'field',
  'export': {'format': 'VTU (ParaView)', 'file': 'mode_shapes', 'entries': 'this one'}}]

if __name__ == "__main__":
    model.mesh(mesh_path)

    # ── Modes, one azimuthal order at a time ───────────────────────────────────────
    study = lp.Modes(model)
    modes = study.solve(f_min=F_MIN, f_max=F_MAX, orders=ORDERS, n_per_shift=N_PER_SHIFT)
    print(modes, {m: len(modes.order(m)) for m in modes.orders})
    path = study.save(HERE, name='eigen_fourier')
    print(f"Saved → {path}")
    from loudpy.results.files import results_of            # its plots and exports, from the stored result
    found = results_of(HERE, 'eigen_fourier')
    stored = lp.load(found[-1] if found else HERE / "Results" / "Files" / 'eigen_fourier.h5')
    lp.plot.save_plots(stored, PLOTS, HERE / "Results" / "Figures" / "kept", exports=HERE / "Results" / "Files" / "exports")
