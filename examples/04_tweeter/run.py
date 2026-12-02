"""
run.py — the 25 mm dome tweeter: its modes in vacuo, then its response in an infinite baffle, 200 Hz – 20 kHz.

The tweeter (geometries/tweeter/dome25.geo, drawn by geometries/make_tweeter.py): a coated fabric dome and half-roll
surround in one piece, its flange on the baffle; the coil former glued under the dome's edge; the coil.

  modes    azimuthal orders m = 0 … 3, 200 Hz – 25 kHz (the dome's piston resonance, its break-up): what the 3D
           scenes of examples 05 and 06 use;
  baffle   driven by 2.83 V through its motor (Re 6 Ω, Bl 3 T·m), in an infinite baffle: the air drawn by loudpy
           (lp.InBaffle), closed by exact radiation arcs at 0.1 m; remeshed per band (lp.PerWavelength: 6 elements
           per wavelength at each band's top), the parts' mesh kept (three elements across each part).

    python3 examples/04_tweeter/run.py            about 3 min

What this produces: two simulations the interface opens, 04_tweeter_modes.loudpy.json and 04_tweeter_baffle.loudpy.json,
their results results/04_tweeter_modes/modes_<stamp>.h5 and results/04_tweeter_baffle/baffle_<stamp>.h5, meshes/ (the parts, each band's
air), the plots and exports of PLOTS (plots/, exports/), and spl_at_1m.csv (on the axis,
1 m from the baffle: the far field by the Kirchhoff–Helmholtz integral, res.far_field).
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from speaker import FREQS_2D, TWEETER_MOTOR, tweeter_in_baffle, tweeter_model  # noqa: E402

ORDERS = [0, 1, 2, 3]
FREQS = FREQS_2D[FREQS_2D >= 200.0]                                      # 200 Hz – 20 kHz [Hz]
BANDS = [200.0, 2000.0, 6000.0, 12000.0]                                  # a new air mesh at each [Hz]
VOLTS = 2.83

modes_model = tweeter_model()
baffle_model = tweeter_model(tweeter_in_baffle("dtn", radius=0.1))
model = baffle_model                                                      # (the one the interface opens)
remesh = lp.PerWavelength(bands=BANDS, air_elements=6, air_max_size=0.005, folder=HERE / "meshes")

ON_AXIS = {"kind": "point", "point": [0.0, 0.08]}                        # 8 cm in front of the baffle
PLOTS = [{"name": "mode_shapes", "quantity": "field", "field": "u", "style": {"deform": True},
          "result": "modes", "study": "modes"},
         {"name": "mode_shapes_vtu", "quantity": "field", "field": "u", "view": "field", "result": "modes",
          "study": "modes", "export": {"format": "VTU (ParaView)", "file": "mode_shapes", "entries": "this one"}},
         {"name": "spl_on_the_axis", "quantity": "spl", "where": ON_AXIS, "style": {"xscale": "log"},
          "result": "baffle", "study": "baffle"},
         {"name": "impedance", "quantity": "impedance", "style": {"xscale": "log"}, "result": "baffle",
          "study": "baffle"},
         {"name": "directivity_map", "quantity": "spl",
          "where": {"kind": "arc", "radius": 0.08, "from": 0.0, "to": 90.0, "step": 2.0, "center": [0.0, 0.0]},
          "view": "map", "style": {"mirror": True}, "result": "baffle", "study": "baffle"},
         {"name": "pressure_field_10kHz", "quantity": "field", "field": "p", "style": {"show": "instant"},
          "at": {"f": 10000.0}, "result": "baffle", "study": "baffle"},
         {"name": "dome_deformed_15kHz", "quantity": "field", "field": "p+u", "style": {"deform": True},
          "at": {"f": 15000.0}, "result": "baffle", "study": "baffle"},
         {"name": "spl_on_the_axis_table", "quantity": "spl", "where": ON_AXIS, "view": "table",
          "result": "baffle", "study": "baffle", "export": {"format": "CSV", "file": "spl_on_the_axis"}}]


def spl_at_1m(res):
    """SPL on the axis 1 m in front of the baffle [dB] (the far field from the arc at 7 cm)."""
    p = res.far_field([(0.0, 1.0)], radius=0.07, center=(0.0, 0.0), baffle=0.0)
    return 20 * np.log10(np.abs(np.asarray(p.values)).ravel() / np.sqrt(2) / 2e-5)


def documents() -> list:
    """The two simulations as documents — the tweeter's modes, the tweeter in its baffle — (each model, its study's
    settings as data, its plots), written next to this script when it runs; the studies run from them."""
    from loudpy import schema
    modes = {"name": "modes", "type": "Modes",
             "params": {"f_min": 200.0, "f_max": 25000.0, "orders": ORDERS, "n_per_shift": 10}}
    baffle = {"name": "baffle", "type": "FrequencyResponse",
              "params": {"drive": schema.describe(lp.Voltage(VOLTS, motor=TWEETER_MOTOR)),
                         "freqs": [float(f) for f in FREQS], "remesh": schema.describe(remesh)}}
    return [lp.Document.of(modes_model, studies=[modes], plots=PLOTS[:2], name="04_tweeter_modes"),
            lp.Document.of(baffle_model, studies=[baffle], plots=PLOTS[2:], name="04_tweeter_baffle")]


if __name__ == "__main__":
    lp.set_verbosity("info")                          # (here, not on import: documents() has no side effects)
    modes_doc, baffle_doc = documents()
    for doc in (modes_doc, baffle_doc):
        doc.save(HERE / f"{doc.name}.loudpy.json")
    modes_model.mesh(str(HERE / "meshes" / "tweeter.msh"))
    study, settings = modes_doc.study("modes", modes_model)
    modes = study.solve(**settings)
    print(modes, {m: len(modes.order(m)) for m in modes.orders})
    path = study.save(HERE, name="modes")
    lp.plot.save_plots(lp.load(path), PLOTS[:2], HERE / "plots",
                       exports=HERE / "exports")

    study, settings = baffle_doc.study("baffle", baffle_model)
    res = study.solve(**settings)
    path = study.save(HERE, name="baffle")
    stored = lp.load(path)
    lp.plot.save_plots(stored, PLOTS[2:], HERE / "plots",
                       exports=HERE / "exports")
    spl = spl_at_1m(stored)
    np.savetxt(HERE / "exports" / "spl_at_1m.csv", np.c_[stored.frequencies, spl],
               delimiter=",", header="f [Hz], SPL on the axis at 1 m [dB] (2.83 V)", comments="")
    print(f"SPL at 1 m, 2.83 V: {np.interp(1000, stored.frequencies, spl):.1f} dB at 1 kHz, "
          f"{np.interp(5000, stored.frequencies, spl):.1f} dB at 5 kHz")
