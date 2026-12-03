"""
run.py — elastic cabinet walls: the woofer of 01 in a small vented box whose walls are shells, in free space. The
same box with rigid walls is solved too, so the walls' part of the response stands out. Needs example 01 (the
woofer's modes).

  cabinet   lp.cabinets.Box: 16 × 26 × 18 cm inside (7.5 L), a round port (40 mm bore, 100 mm long, a 3 mm rigid
            tube) under the woofer, tuned near 62 Hz (Port.tuning); the woofer mounted flush on the front (lp.Mount)
  walls     scene.walls: shells (MITC3) on every wet face of the walls — 9 mm MDF, the back panel 6 mm plywood
            (lp.cabinets.Panel); the panels' edges clamped; their in-vacuo modes up to 2 kHz; each wall face moves with
            its shell (rigid through the thickness), inside and out
  air       ONE domain (scene.merged, shape="sphere"): the inside, the port, the free air around, closed by a sphere
            with the exact radiation condition (DtN); P2, 20 Hz – 1 kHz in one mesh
  drive     2.83 V on the woofer's coil (lp.Voltage with its motor)
  studies   the walls' in-vacuo modes; the response with elastic walls; the response with rigid walls

    python3 examples/07_vented_box_shells/run.py            the two sweeps
    python3 examples/07_vented_box_shells/run.py --smoke    five frequencies

What this produces: two simulations the interface opens (shipped; the woofer is example 01's newest modes, run it
first), 07_vented_box_shells_elastic.loudpy.json and …_rigid.loudpy.json, their results
results/07_vented_box_shells_elastic/{wall_modes, elastic}_<stamp>.h5 and …_rigid/rigid_<stamp>.h5, meshes/, the figures of
PLOTS and the comparisons below in plots/, their data in exports/.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from speaker import WOOFER_MOTOR, woofer

W, H, D, WALL = 0.16, 0.26, 0.18, 0.009              # inside width, height, depth; wall thickness [m]
PORT = lp.cabinets.Port(at=(W / 2, WALL + 0.05), radius=0.02, length=0.10)   # under the woofer, through the front
WOOFER_AT = (0.0, 0.045)                             # on the front panel, from its centre (seen from outside) [m]
OUTER_H = WALL + H + WALL                            # the box stands on y = 0 (its bottom wall 9 mm too)
BANDS = [(20.0, 1000.0)]                             # one air mesh [Hz]
FREQS = np.unique(np.round(np.geomspace(20.0, 1000.0, 80)))                 # [Hz]
DRIVE = lp.Voltage(2.83, motor=WOOFER_MOTOR)         # 2.83 V on the woofer's coil (its motor: Re, Bl, Le, n)
WALLS = dict(material="MDF", thickness=WALL, panels={"back": lp.cabinets.Panel("Plywood", 0.006)}, f_max=2000.0)


def make_scene(elastic: bool) -> lp.Scene:
    """The vented box in free space; elastic walls (shells) or rigid ones."""
    box = lp.cabinets.Box(W, H, D, wall=WALL, bottom=WALL, ports=[PORT])
    scene = lp.Scene(box, [woofer().place("woofer", mount=lp.Mount("front", at=WOOFER_AT))])
    scene.merged(shape="sphere", bands=BANDS, points_per_wavelength=4.0, max_size=0.06, driver_size=0.004,
                 margin=0.05)
    if elastic:
        scene.walls(**WALLS)
    return scene


scene = make_scene(elastic=True)
MID = [W / 2, OUTER_H / 2 + WOOFER_AT[1]]            # the woofer's axis (x, y)
AXIS = {"kind": "point", "point": [MID[0], MID[1], 1.0]}                    # 1 m in front of the box
SIDE = {"kind": "plane", "origin": [MID[0], -0.2, -0.5], "u": [0.0, 0.0, 1.0], "v": [0.0, 0.7, 0.0], "n": [120, 84]}
PLOTS = [{"name": "spl_at_1m", "quantity": "spl", "where": AXIS, "style": {"xscale": "log"}, "result": "elastic",
          "study": "elastic"},
         {"name": "impedance", "quantity": "impedance", "view": "bode", "result": "elastic", "study": "elastic"},
         {"name": "spl_map_side_view", "quantity": "spl", "where": SIDE, "view": "map", "at": {"f": 300.0},
          "result": "elastic", "study": "elastic"},
         {"name": "pressure_field_cut", "quantity": "field", "field": "p", "where": {**SIDE, "n": [30, 30]},
          "at": {"f": 300.0}, "result": "elastic", "study": "elastic"},
         {"name": "spl_at_1m_table", "quantity": "spl", "where": AXIS, "view": "table", "result": "elastic",
          "study": "elastic", "export": {"format": "CSV", "file": "spl_at_1m_elastic"}}]


def db(q):
    return 20 * np.log10(np.abs(np.asarray(q)) + 1e-300)


def compare(elastic, rigid, modes):
    """SPL at 1 m with elastic and rigid walls; the volume velocity of each panel against the woofer's; the walls
    at the frequency where they move the most air (against the woofer's)."""
    kept = HERE / "plots"
    out = HERE / "exports"
    pt = [AXIS["point"]]
    f = elastic.frequencies
    L_e, L_r = (np.asarray(r.spl(pt).values).ravel() for r in (elastic, rigid))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogx(f, L_r, label="rigid walls")
    ax.semilogx(f, L_e, label="elastic walls (9 mm MDF, 6 mm plywood back)")
    for fw in modes.frequencies[modes.frequencies <= f.max()]:
        ax.axvline(fw, color="0.85", lw=0.8, zorder=0)
    ax.set(xlabel="Frequency [Hz]", ylabel="SPL at 1 m [dB] (2.83 V)", title="Vented box: rigid against elastic walls")
    ax.legend()
    fig.savefig(kept / "spl_rigid_vs_elastic.pdf")
    Qd = np.asarray(elastic.driver_volume_velocity().values)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rows, still = [f, db(Qd)], []
    Qw = np.asarray(elastic.wall_volume_velocity().values)
    for p in elastic.wall_panels:
        Qp = np.asarray(elastic.wall_volume_velocity(p).values)
        rows.append(db(Qp))
        if np.abs(Qp).max() < 1e-9 * np.abs(Qw).max():              # (no mode of its own in the band: it stays still)
            still.append(p)
            continue
        ax.semilogx(f, db(Qp) - db(Qd), label=p)
    ax.semilogx(f, db(Qw) - db(Qd), "k", lw=2, label="all walls")
    note = f"\n({', '.join(still)}: no mode below {WALLS['f_max']:g} Hz between its clamped edges and holes — still)" \
        if still else ""
    ax.set(xlabel="Frequency [Hz]", ylabel="volume velocity re the woofer's [dB]",
           title="How much air the walls move, panel by panel" + note)
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(kept / "walls_volume_velocity.pdf")
    np.savetxt(out / "volume_velocity.csv", np.c_[tuple(rows) + (db(Qw),)], delimiter=",", comments="",
               header="f [Hz], woofer [dB re 1 m3/s], " + ", ".join(elastic.wall_panels) + ", all walls")
    np.savetxt(out / "spl_rigid_vs_elastic.csv", np.c_[f, L_r, L_e], delimiter=",", comments="",
               header="f [Hz], rigid walls [dB], elastic walls [dB] (1 m, 2.83 V)")
    worst = float(f[np.argmax(db(Qw) - db(Qd))])
    elastic.wall_view(worst).save(kept / "walls_at_their_loudest.png")
    np.savetxt(out / "wall_modes.csv", np.c_[modes.frequencies, np.asarray(modes.extra("zeta"))], delimiter=",",
               comments="", header="f [Hz], damping ratio")
    plt.close("all")
    return worst


def documents(rigid_scene=None) -> list:
    """The two simulations as documents — the box with elastic walls (their modes, its response), the same box rigid
    (its response) — each scene, its studies' settings as data, its plots; the woofer is example 01's newest modes
    (named so: the documents stay the same when it runs again); the studies run from them."""
    from loudpy import schema
    drive = schema.describe(DRIVE)
    freqs = [float(f) for f in FREQS]
    elastic = [{"name": "wall_modes", "type": "Modes", "params": {"physics": "walls", "f_max": WALLS["f_max"]}},
               {"name": "elastic", "type": "FrequencyResponse", "params": {"drive": drive, "freqs": freqs}}]
    rigid = [{"name": "rigid", "type": "FrequencyResponse", "params": {"drive": drive, "freqs": freqs}}]
    return [lp.Document.of(scene, studies=elastic, plots=PLOTS, name="07_vented_box_shells_elastic"),
            lp.Document.of(rigid_scene if rigid_scene is not None else make_scene(elastic=False), studies=rigid,
                           name="07_vented_box_shells_rigid")]


if __name__ == "__main__":
    lp.set_verbosity("info")                          # (here, not on import: documents() has no side effects)
    lp.plot.style.use()
    if "--smoke" in sys.argv:
        FREQS = np.array([40.0, 62.0, 150.0, 400.0, 900.0])
    for d in ("plots/", "exports/"):
        (HERE / d).mkdir(parents=True, exist_ok=True)
    print(f"port tuning (Helmholtz estimate): {PORT.tuning(W * H * D):.1f} Hz")
    scene.mesh(HERE / "meshes")
    print(scene)
    rigid_scene = make_scene(elastic=False)
    elastic_doc, rigid_doc = documents(rigid_scene)
    for doc in (elastic_doc, rigid_doc):
        doc.save(HERE / f"{doc.name}.loudpy.json")
    walls, settings = elastic_doc.study("wall_modes", scene)
    modes = walls.solve(**settings)
    modes.save(lp.result_path(HERE, "wall_modes", walls))
    print("wall modes [Hz]:", np.round(modes.frequencies[:12], 0))
    study, settings = elastic_doc.study("elastic", scene)
    elastic = study.solve(**settings, store=lp.result_path(HERE, "elastic", study))
    rigid_scene.mesh(HERE / "meshes")
    study_r, settings = rigid_doc.study("rigid", rigid_scene)
    rigid = study_r.solve(**settings, store=lp.result_path(HERE, "rigid", study_r))
    lp.plot.save_plots(elastic, PLOTS, HERE / "plots",
                       exports=HERE / "exports")
    worst = compare(elastic, rigid, modes)
    print(f"the walls move the most air at {worst:.0f} Hz")
