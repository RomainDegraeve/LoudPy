"""
run.py — the woofer in an infinite baffle, 20 Hz – 20 kHz, driven by 2.83 V: the open air closed by exact radiation
arcs (DtN) and, for comparison, by perfectly matched layers (PML).

The woofer's file holds the driver alone; loudpy draws the rest (lp.InBaffle): the baffle (1 mm thick, its front
face on the surround's flange), the air in front of it and behind it, and

  dtn   two half circles of 0.25 m (front and rear) with the exact non-reflecting condition (lp.Radiation);
  pml   two 0.25 m squares whose outer sides grow a PML (lp.PML), its thickness a quarter wavelength at each band's
        start, tuned there.

The air is remeshed per band (lp.PerWavelength: 6 elements per wavelength at the band's top); the parts keep one
mesh (three elements across each, mesh_size=None). The two give the same SPL wherever both are converged: the
comparison is written as a figure and a table.

    python3 examples/03_driver_in_baffle/run.py          about 6 min (both)

What this produces: two simulations the interface opens, 03_driver_in_baffle_dtn.loudpy.json and …_pml.loudpy.json,
their results results/03_driver_in_baffle_dtn/dtn_<stamp>.h5 and …_pml/pml_<stamp>.h5, meshes/<dtn|pml>/ (each band),
the plots and exports of PLOTS, and dtn_vs_pml.pdf / .csv (SPL on the axis at 20 cm and the difference) and
spl_at_1m.csv (the far field 1 m in front, for example 05).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from speaker import FREQS_2D, WOOFER_BAFFLE, WOOFER_MOTOR, woofer_in_baffle, woofer_model  # noqa: E402

FREQS = FREQS_2D                                                          # 20 Hz – 20 kHz, 181 [Hz]
BANDS = [20.0, 400.0, 1500.0, 4000.0, 8000.0, 14000.0]                    # a new air mesh at each [Hz]
VOLTS = 2.83
Z0 = WOOFER_BAFFLE["at"]                                                  # the baffle's front face [m]


def make_model(truncation):
    return woofer_model(woofer_in_baffle(truncation, radius=0.25), air_size=0.02)


def remesh(truncation):
    return lp.PerWavelength(bands=BANDS, air_elements=6, air_max_size=0.02, pml_thickness=0.25, pml_elements=4,
                            folder=HERE / "meshes" / truncation)


MODELS = {t: make_model(t) for t in ("dtn", "pml")}
model = MODELS["dtn"]                                                     # (the one the interface opens)
AXIS = {"kind": "point", "point": [0.0, Z0 + 0.2]}                       # 20 cm in front of the baffle
ARC = {"kind": "arc", "radius": 0.2, "from": 0.0, "to": 90.0, "step": 2.0, "center": [0.0, Z0]}
PLOTS = []
for t in MODELS:
    PLOTS += [{"name": f"spl_on_the_axis_{t}", "quantity": "spl", "where": AXIS, "style": {"xscale": "log"},
               "result": t, "study": t},
              {"name": f"pressure_field_2kHz_{t}", "quantity": "field", "field": "p", "style": {"show": "instant"},
               "at": {"f": 2000.0}, "result": t, "study": t}]
PLOTS += [{"name": "impedance", "quantity": "impedance", "style": {"xscale": "log"}, "result": "dtn",
           "study": "dtn"},
          {"name": "directivity_polar_5kHz", "quantity": "spl", "where": ARC, "view": "polar", "axes": ["angle"],
           "style": {"mirror": True}, "at": {"f": 5000.0}, "result": "dtn", "study": "dtn"},
          {"name": "directivity_map", "quantity": "spl", "where": ARC, "view": "map", "style": {"mirror": True},
           "result": "dtn", "study": "dtn"},
          {"name": "cone_and_air_deformed_3kHz", "quantity": "field", "field": "p+u",
           "style": {"show": "instant", "deform": True}, "at": {"f": 3000.0}, "result": "dtn", "study": "dtn"},
          {"name": "dustcap_velocity", "quantity": "velocity", "where": {"kind": "point", "point": [0.0, 0.013]},
           "component": "z", "style": {"xscale": "log", "yscale": "log"}, "result": "dtn", "study": "dtn"},
          {"name": "spl_on_the_axis_table", "quantity": "spl", "where": AXIS, "view": "table", "result": "dtn",
           "study": "dtn", "export": {"format": "CSV", "file": "spl_on_the_axis_dtn"}},
          {"name": "pressure_field_vtu", "quantity": "field", "field": "p", "view": "field", "at": {"f": 2000.0},
           "result": "dtn", "study": "dtn",
           "export": {"format": "VTU (ParaView)", "file": "pressure_field_2kHz", "entries": "this one"}}]


def spl_at_1m(res):
    """SPL on the axis 1 m in front of the baffle [dB] (the far field from the half circle at 0.2 m)."""
    p = res.far_field([(0.0, Z0 + 1.0)], radius=0.2, center=(0.0, Z0), baffle=Z0)
    return 20 * np.log10(np.abs(np.asarray(p.values)).ravel() / np.sqrt(2) / 2e-5)


def compare(results):
    """The SPL on the axis with both truncations and their difference: a figure and a table."""
    f = results["dtn"].frequencies
    spl = {t: np.asarray(r.spl(lp.Point(0.0, Z0 + 0.2)).values).ravel() for t, r in results.items()}
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for t, label in (("dtn", "exact radiation (DtN)"), ("pml", "PML")):
        a.semilogx(f, spl[t], label=label)
    a.set(ylabel="SPL at 20 cm [dB]", title="The woofer in an infinite baffle, 2.83 V")
    a.legend()
    b.semilogx(f, spl["pml"] - spl["dtn"])
    b.set(xlabel="Frequency [Hz]", ylabel="PML − DtN [dB]")
    out = HERE / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "dtn_vs_pml.pdf")
    np.savetxt(HERE / "exports" / "dtn_vs_pml.csv", np.c_[f, spl["dtn"], spl["pml"]],
               delimiter=",", header="f [Hz], SPL DtN [dB], SPL PML [dB] (on the axis, 20 cm)", comments="")
    return np.abs(spl["pml"] - spl["dtn"])


def documents() -> list:
    """The two simulations as documents (each model, its study's settings as data, its plots), written next to this
    script when it runs; the studies run from them."""
    from loudpy import schema
    drive = schema.describe(lp.Voltage(VOLTS, motor=WOOFER_MOTOR))
    return [lp.Document.of(m, studies=[{"name": t, "type": "FrequencyResponse",
                                        "params": {"drive": drive, "freqs": [float(f) for f in FREQS],
                                                   "remesh": schema.describe(remesh(t))}}],
                           plots=[p for p in PLOTS if p["study"] == t], name=f"03_driver_in_baffle_{t}")
            for t, m in MODELS.items()]


if __name__ == "__main__":
    lp.set_verbosity("info")                          # (here, not on import: documents() has no side effects)
    lp.plot.style.use()
    stored = {}
    for doc, (t, m) in zip(documents(), MODELS.items()):
        doc.save(HERE / f"{doc.name}.loudpy.json")
        study, settings = doc.study(t, m)
        study.solve(**settings)
        stored[t] = lp.load(study.save(HERE, name=t))
        lp.plot.save_plots(stored[t], [p for p in PLOTS if p["result"] == t], HERE / "plots",
                           exports=HERE / "exports")
    diff = compare(stored)
    spl = spl_at_1m(stored["dtn"])
    np.savetxt(HERE / "exports" / "spl_at_1m.csv", np.c_[stored["dtn"].frequencies, spl],
               delimiter=",", header="f [Hz], SPL on the axis at 1 m [dB] (2.83 V)", comments="")
    f = stored["dtn"].frequencies
    print(f"PML − DtN on the axis: median {np.median(diff):.2f} dB, max {diff.max():.2f} dB "
          f"(at {f[np.argmax(diff)]:.0f} Hz); SPL at 1 m: {np.interp(1000, f, spl):.1f} dB at 1 kHz")
