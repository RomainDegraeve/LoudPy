"""
run.py — the two-way labyrinth speaker in free space: the woofer on a folded line, the tweeter on its own sealed
chamber, an active Linkwitz–Riley crossover at 2 kHz; the open air inside a sphere closed by the exact radiation
condition (DtN). Needs examples 01, 03 and 04 (the drivers' modes, their baffled responses).

  cabinet   geometries/cabinets/two_way_labyrinth.step (drawn by geometries/make_labyrinth.py): a 20 × 46 × 26 cm
            box, the woofer's line folded twice to a slot in the back panel near the floor (about 0.75 m), the
            tweeter's 0.3 L sealed chamber; lp.cabinets.Step finds the two inside airs (inner= a point in each) and
            the mouth (openings=); both drivers mounted flush on the front panel (lp.Mount opens it)
  drivers   modal: the woofer's modes of orders 0–3 (01), the tweeter's (04); their motors in the crossover's coils
  air       ONE domain (scene.merged, shape="sphere"): the line, its mouth and the free air around, the sealed
            chamber a closed volume of its own; P2 elements, 4 per wavelength at each band's top, 4 mm on the
            drivers; the sphere's exact DtN
  drive     the crossover (speaker.crossover: 2.83 V, woofer low-passed, tweeter high-passed and padded)
  bands     20 Hz – 2 kHz in 3D (the air mesh grows as f³: at 2 kHz about 1e5 nodes, what an 8 GB machine
            factorises comfortably); the full band, 20 Hz – 20 kHz, from the two drivers' baffled 2D responses
            through the same crossover (two_way_full_band.pdf: the drivers on one baffle, their cabinet left out)

    python3 examples/05_two_way_sphere/run.py            the 3D sweep (about 7 min) and the full-band estimate
    python3 examples/05_two_way_sphere/run.py --smoke    five frequencies

What this produces: 05_two_way_sphere.loudpy.json (the simulation the interface opens, shipped; its drivers are the
newest modes of examples 01 and 04, run those first), results/05_two_way_sphere/sphere_<stamp>.h5, meshes/ (each
band, the inside airs), the plots
and exports of PLOTS (plots/, exports/), two_way_full_band.pdf / .csv.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from speaker import FC, TWEETER_PAD, cab, crossover, newest, placed

BANDS = [(20.0, 700.0), (700.0, 1300.0), (1300.0, 2000.0)]                 # one air mesh each [Hz]
FREQS = np.unique(np.round(np.geomspace(20.0, BANDS[-1][1], 90)))         # [Hz]

box, drivers = placed()
scene = lp.Scene(box, drivers)
scene.merged(shape="sphere", bands=BANDS, points_per_wavelength=4.0, max_size=0.06, driver_size=0.004, margin=0.05)
DRIVE = crossover()

MID = [cab.W / 2, (cab.WOOFER[1] + cab.TWEETER[1]) / 2]                  # between the drivers, on the front
AXIS = {"kind": "point", "point": [MID[0], MID[1], 1.0]}                 # 1 m in front
PLOTS = [{"name": "spl_at_1m", "quantity": "spl", "where": AXIS, "style": {"xscale": "log"},
          "result": "sphere", "study": "sphere"},
         {"name": "directivity_polar_1kHz", "quantity": "spl",
          "where": {"kind": "arc", "radius": 1.0, "from": -90.0, "to": 90.0, "step": 5.0,
                    "center": [MID[0], MID[1], 0.0], "plane": "xz"},
          "view": "polar", "axes": ["angle"], "at": {"f": 1000.0}, "result": "sphere", "study": "sphere"},
         {"name": "spl_map_vertical_plane", "quantity": "spl",
          "where": {"kind": "plane", "origin": [MID[0], -0.25, -0.45], "u": [0.0, 0.0, 0.9], "v": [0.0, 0.95, 0.0],
                    "n": [120, 127]},                                     # (depth across, height up: the side view)
          "view": "map", "at": {"f": 300.0}, "result": "sphere", "study": "sphere"},
         {"name": "pressure_field_rolling_phase", "quantity": "field", "field": "p", "style": {"show": "instant"},
          "at": {"f": 300.0}, "result": "sphere", "study": "sphere"},
         {"name": "spl_at_1m_30deg_aside", "quantity": "spl", "style": {"xscale": "log"},
          "where": {"kind": "point", "point": [MID[0] + 0.5, MID[1], 0.866]}, "result": "sphere", "study": "sphere"},
         {"name": "spl_at_1m_table", "quantity": "spl", "where": AXIS, "view": "table", "result": "sphere",
          "study": "sphere", "export": {"format": "CSV", "file": "spl_at_1m"}},
         {"name": "pressure_field_vtu", "quantity": "field", "field": "p", "view": "field", "at": {"f": 300.0},
          "result": "sphere", "study": "sphere",
          "export": {"format": "VTU (ParaView)", "file": "pressure_field_300Hz", "entries": "this one"}}]


def far(res, z0, radius):
    """Complex pressure on the axis 1 m in front of a 2D model's baffle (z0) [Pa]."""
    p = res.far_field([(0.0, z0 + 1.0)], radius=radius, center=(0.0, z0), baffle=z0)
    return np.asarray(p.values).ravel()


def full_band():
    """The two drivers' baffled responses (03, 04: 2.83 V) through the crossover, added on the axis at 1 m."""
    from loudpy.circuit import gain, linkwitz_riley
    w, t = lp.load(newest("03_driver_in_baffle", "dtn").path()), lp.load(newest("04_tweeter", "baffle").path())
    f = w.frequencies
    pw = far(w, 0.032, 0.2)
    pt = np.zeros_like(pw)
    pt[np.isin(f, t.frequencies)] = far(t, 0.0, 0.07)
    s = 2j * np.pi * f
    low = np.array([linkwitz_riley(4, FC, "low")(x) for x in s])
    high = np.array([(linkwitz_riley(4, FC, "high") * gain(TWEETER_PAD))(x) for x in s])
    db = (lambda p: 20 * np.log10(np.abs(p) / np.sqrt(2) / 2e-5 + 1e-30))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogx(f, db(low * pw), label="woofer, low-passed")
    ax.semilogx(f, db(high * pt), label=f"tweeter, high-passed, {TWEETER_PAD:+.0f} dB")
    ax.semilogx(f, db(low * pw + high * pt), "k", lw=2, label="sum")
    ax.set(xlabel="Frequency [Hz]", ylabel="SPL at 1 m [dB] (2.83 V)", ylim=(40, 105),
           title=f"Two-way, LR4 at {FC:.0f} Hz: the drivers in a baffle (2D, 03 and 04)")
    ax.legend()
    out = HERE / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "two_way_full_band.pdf")
    np.savetxt(HERE / "exports" / "two_way_full_band.csv",
               np.c_[f, db(low * pw), db(high * pt), db(low * pw + high * pt)], delimiter=",",
               header="f [Hz], woofer [dB], tweeter [dB], sum [dB] (1 m, 2.83 V)", comments="")


def documents() -> list:
    """The simulation as a document (the scene, the crossover named in it, the study's settings as data, the plots);
    its drivers' modes are examples 01 and 04's newest results (named so: the document stays the same when they run
    again); the study runs from it."""
    study = {"name": "sphere", "type": "FrequencyResponse",
             "params": {"drive": {"type": "CircuitRef", "params": {"name": "crossover"}},
                        "freqs": [float(f) for f in FREQS]}}
    return [lp.Document.of(scene, studies=[study], circuits={"crossover": DRIVE}, plots=PLOTS, name="05_two_way_sphere")]


if __name__ == "__main__":
    lp.set_verbosity("info")                          # (here, not on import: documents() has no side effects)
    lp.plot.style.use()
    if "--smoke" in sys.argv:
        FREQS = np.array([50.0, 150.0, 400.0, 900.0, 1800.0])
    (HERE / "exports").mkdir(parents=True, exist_ok=True)
    full_band()
    scene.mesh(HERE / "meshes")
    print(scene)
    (doc,) = documents()
    doc.save(HERE / f"{doc.name}.loudpy.json")
    study, settings = doc.study("sphere", scene)
    res = study.solve(**settings, store=lp.result_path(HERE, "sphere", study))
    print(res)
    lp.plot.save_plots(res, PLOTS, HERE / "plots",
                       exports=HERE / "exports")
