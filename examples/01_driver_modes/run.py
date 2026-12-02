"""
run.py — the woofer's modes in vacuo, azimuthal orders m = 0 … 3.

The HPNEW woofer alone (geometries/hpnew/HPNEW-driver.geo: its parts, no baffle or air), its rims clamped. Its
structure is axisymmetric, so its 3D modes separate into azimuthal orders m (u_r, u_z ∝ cos mθ, u_θ ∝ sin mθ):

  m = 0   the axisymmetric modes: the piston mode (the resonance in vacuo), then the cone's break-up — the only
          ones the coil drives;
  m = 1   rocking modes, driven by an asymmetric load (a cabinet, a second driver);
  m ≥ 2   ovalisation of the cone and the surround.

Each part has three elements across its thickness (mesh_size=None), so this mesh serves every band of the coupled
examples: only the air is remeshed there. The modes are what the 3D scenes of examples 05 and 06 use (the woofer
there is a modal driver).

    python3 examples/01_driver_modes/run.py          about 2 min

What this produces: 01_driver_modes.loudpy.json (the simulation: its model, study and plots — what the interface
opens), results/01_driver_modes/modes_<stamp>.h5 (the modes of each order), meshes/woofer.msh, and the plots and
exports of PLOTS (plots/, exports/).
"""
import sys
from pathlib import Path

import loudpy as lp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from speaker import woofer_model  # noqa: E402

ORDERS = [0, 1, 2, 3]                 # azimuthal orders m
F_MIN, F_MAX = 20.0, 12000.0          # band of the mode search [Hz]

model = woofer_model().add(lp.Selection("wet_front"))          # (its front face named in the results, for the plots)

PLOTS = [{"name": "mode_shapes", "quantity": "field", "field": "u", "style": {"deform": True},
          "result": "modes", "study": "modes"},
         {"name": "mode_shapes_with_arrows", "quantity": "field", "field": "u", "component": "vector",
          "style": {"deform": True}, "result": "modes", "study": "modes"},
         {"name": "displacement_along_the_cone", "quantity": "displacement",
          "where": {"kind": "on", "name": "wet_front"}, "component": "z", "axes": ["s"], "style": {"show": "real"},
          "result": "modes", "study": "modes"},
         {"name": "displacement_along_the_cone_table", "quantity": "displacement",
          "where": {"kind": "on", "name": "wet_front"}, "component": "z", "view": "table",
          "result": "modes", "study": "modes", "export": {"format": "CSV", "file": "displacement_along_the_cone"}},
         {"name": "mode_shapes_vtu", "quantity": "field", "field": "u", "view": "field", "result": "modes",
          "export": {"format": "VTU (ParaView)", "file": "mode_shapes", "entries": "this one"}}]



def documents() -> list:
    """The simulation as a document: the model, its study (its settings as data) and its plots — written next to this
    script when it runs; the study runs from it, so the document always says what was computed."""
    study = {"name": "modes", "type": "Modes",
             "params": {"f_min": F_MIN, "f_max": F_MAX, "orders": ORDERS, "n_per_shift": 30}}
    return [lp.Document.of(model, studies=[study], plots=PLOTS, name="01_driver_modes")]


if __name__ == "__main__":
    lp.set_verbosity("info")                          # (here, not on import: documents() has no side effects)
    (doc,) = documents()
    doc.save(HERE / f"{doc.name}.loudpy.json")
    model.mesh(str(HERE / "meshes" / "woofer.msh"))
    print(model)
    study, settings = doc.study("modes", model)
    modes = study.solve(**settings)
    print(modes, {m: len(modes.order(m)) for m in modes.orders})
    path = study.save(HERE, name="modes")
    print(f"saved → {path}")
    lp.plot.save_plots(lp.load(path), PLOTS, HERE / "plots",
                       exports=HERE / "exports")
