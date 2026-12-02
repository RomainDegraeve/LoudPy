"""
run.py — the woofer's transient response in vacuo: a tone burst of force on the coil, then the free ringing.

The model of example 01 (the woofer alone, its parts three elements thick), driven by 5 cycles of 600 Hz in a Hann
window (2 N peak on the coil), 30 ms at 48 kHz; integrated in time (lp.Transient: generalised-α, Newton iterations
for the large displacements of the suspension). The dustcap's centre is recorded at every step (a probe); the whole
structure every 4 steps (12 kHz, enough for the snapshots and an animation).

    python3 examples/02_driver_transient/run.py          about 5 min

What this produces: 02_driver_transient.loudpy.json (the simulation the interface opens), results/02_driver_transient/
burst_<stamp>.h5, meshes/woofer.msh, the plots and exports of PLOTS (plots/, exports/).
"""
import sys
from pathlib import Path


import loudpy as lp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from speaker import woofer_model  # noqa: E402

FS = 48_000                           # sampling rate [Hz]
F0, CYCLES, PEAK = 600.0, 5, 2.0      # the burst: frequency [Hz], cycles, peak force [N]
T_END = 0.030                         # [s]

BURST = {"type": "signals.burst", "params": {"f": F0, "cycles": CYCLES, "fs": FS, "amplitude": PEAK,
                                              "duration": T_END}}     # lp.signals.burst(F0, cycles=…): Hann window

model = woofer_model().add(lp.Selection("wet_front"))
DUSTCAP = {"kind": "point", "point": [0.0, 0.013]}
PLOTS = [{"name": "dustcap_displacement", "quantity": "displacement", "where": DUSTCAP, "component": "z",
          "result": "burst", "study": "burst"},
         {"name": "dustcap_velocity", "quantity": "velocity", "where": DUSTCAP, "component": "z",
          "result": "burst", "study": "burst"},
         {"name": "dustcap_spectrum", "quantity": "displacement", "where": DUSTCAP, "component": "z",
          "transform": "spectrum", "style": {"show": "db", "xscale": "log"}, "result": "burst", "study": "burst"},
         {"name": "structure_deformed", "quantity": "field", "field": "u", "style": {"deform": True},
          "at": {"t": 0.006}, "result": "burst", "study": "burst"},
         {"name": "acceleration_with_arrows", "quantity": "field", "field": "a", "component": "vector",
          "style": {"deform": True}, "at": {"t": 0.006}, "result": "burst", "study": "burst"},
         {"name": "dustcap_displacement_table", "quantity": "displacement", "where": DUSTCAP, "component": "z",
          "view": "table", "result": "burst", "study": "burst",
          "export": {"format": "CSV", "file": "dustcap_displacement"}},
         {"name": "structure_animation", "quantity": "field", "field": "u", "view": "field", "result": "burst",
          "study": "burst",
          "export": {"format": "PVD series (ParaView)", "file": "structure", "entries": "every entry"}}]



def documents() -> list:
    """The simulation as a document (the model, the study's settings as data, the plots), written next to this script
    when it runs; the study runs from it."""
    output = {"type": "Output", "params": {"fields": ["u", "v", "a"], "every": 4, "probes": {"dustcap": [0.0, 0.013]}}}
    study = {"name": "burst", "type": "Transient",
             "params": {"drive": {"type": "Force", "params": {"amplitude": BURST}}, "rho_inf": 0.9, "nr_tol": 1e-6,
                        "nr_max_iter": 10, "output": output}}
    return [lp.Document.of(model, studies=[study], plots=PLOTS, name="02_driver_transient")]


if __name__ == "__main__":
    lp.set_verbosity("info")                          # (here, not on import: documents() has no side effects)
    (doc,) = documents()
    doc.save(HERE / f"{doc.name}.loudpy.json")
    model.mesh(str(HERE / "meshes" / "woofer.msh"))
    study, settings = doc.study("burst", model)
    res = study.solve(**settings)
    print(res)
    path = study.save(HERE, name="burst", f0=F0, cycles=CYCLES, peak=PEAK)
    lp.plot.save_plots(lp.load(path), PLOTS, HERE / "plots",
                       exports=HERE / "exports")
