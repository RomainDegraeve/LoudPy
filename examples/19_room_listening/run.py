"""
run.py — the vented box of examples 10–13 in a listening room: the HPNEW driver in its box, standing on the floor
0.5 m from the back wall of a 5 × 2.6 × 4 m room; the inside of the box, its port and the room are ONE air, as the
room's modes (computed once), the walls absorbing; the response at a seat 2.5 m in front, at ear height. Needs
02_azimuthal_modes (driver modes).

  cabinet  : enclosure.VENTED (8.4 L, 15 mm walls, a port), the driver off-centre on the front
  room     : lp.rooms.Box(5.0, 2.6, 4.0) — the floor a carpet, the back wall curtains (α per octave band), the rest
             plaster; "bare": every wall α 0.03, for comparison
  air      : scene.room(room, f_max=200) — the room's rigid-wall modes to 300 Hz, the walls' admittance projected on
             them (lp.scene.rooms); the box's inside, its port and the room: one air (the driver wetted on both faces)
  studies  : the response to 1 N on the coil, 20 – 200 Hz, in the treated and in the bare room (the same modes:
             only the absorption changes, the second solve is seconds)

    python3 examples/19_room_listening/run.py            the full band (about a minute)
    python3 examples/19_room_listening/run.py --smoke    five frequencies

What this produces (the results <study>.h5 below: results/19_room_listening/<study>_<stamp>.h5, stamped; meshes
and the room's modes: meshes/)
----------------------------------------------------------------------
  treated.h5        driver modal amplitudes, the room's modal pressures (the pressure anywhere in the room)
  bare.h5           the same in the bare room
and the plots and exports of PLOTS below (Results/Figures/kept, Results/Files/exports).
19_room_listening.loudpy.json is the same simulation for the interface (python -m loudpy.ui examples/19_room_listening).

The scene is built at the top (not meshed); meshing and solving run only when this file is run (python3 run.py),
so the interface opens it without computing.
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))      # the box and the driver of examples 10–15
from enclosure import VENTED, X0, Y0, Z_F, driver  # noqa: E402

lp.set_verbosity("info")
MESHES = HERE / "meshes"
F_MAX = 200.0                                        # [Hz]: the room's modes to 1.5 × F_MAX
FREQS = np.arange(20.0, F_MAX + 1e-9, 1.0)           # [Hz]
SEAT = (X0, 1.0, Z_F + 2.5)                          # 2.5 m in front of the driver, at ear height [m]
SIZE = (5.0, 2.6, 4.0)                               # width (x), height (y), depth (z) [m]
CORNER = (0.1 - SIZE[0] / 2, -0.70)                  # the box centred across the room, 0.5 m from its back wall
TREATED = {"default": lp.Absorption(0.05),                                        # plaster
           "floor": lp.Absorption({125: 0.08, 250: 0.24, 500: 0.57}),            # carpet
           "back": lp.Absorption({125: 0.07, 250: 0.31, 500: 0.49})}             # curtains
BARE = {"default": lp.Absorption(0.03)}


def make_scene(walls=TREATED):
    """The vented box in the room, one air through its port; the walls absorbing as `walls` says."""
    scene = lp.Scene(VENTED, [driver().place("main", at=(X0, Y0))])
    return scene.room(lp.rooms.Box(*SIZE, at=CORNER, walls=walls), f_max=F_MAX)


scene = make_scene()

# ── what this example plots and exports: plain lp.plot.PlotSpec dicts (an "export" key: a file instead of a figure),
#    drawn after the solve (lp.plot.save_plots), kept as plot / export nodes by the interface ────────────────────────
EAR = {"kind": "plane", "origin": [CORNER[0], 1.0, CORNER[1]], "u": [SIZE[0], 0.0, 0.0], "v": [0.0, 0.0, SIZE[2]],
       "n": [50, 40]}                                # the whole room at ear height
PLOTS = [{"name": "spl_at_the_seat", "quantity": "spl", "where": {"kind": "point", "point": list(SEAT)},
          "view": "curve", "result": "treated", "study": "treated"},
         {"name": "spl_map_at_ear_height", "quantity": "spl", "where": EAR, "view": "map", "at": {"f": 60.0},
          "result": "treated", "study": "treated"},
         {"name": "pressure_at_ear_height_rolling_phase", "quantity": "pressure", "where": EAR, "view": "map",
          "style": {"show": "instant"}, "at": {"f": 60.0}, "result": "treated", "study": "treated"},
         {"name": "spl_at_the_seat_table", "quantity": "spl", "where": {"kind": "point", "point": list(SEAT)},
          "view": "table", "result": "treated", "study": "treated",
          "export": {"format": "CSV", "file": "spl_at_the_seat"}},
         {"name": "spl_at_the_seat_bare", "quantity": "spl", "where": {"kind": "point", "point": list(SEAT)},
          "view": "curve", "result": "bare", "study": "bare"}]

if __name__ == "__main__":
    if "--smoke" in sys.argv:
        FREQS = np.array([30.0, 60.0, 90.0, 120.0, 180.0])
    scene.mesh(MESHES)
    print(scene)
    for name, walls in (("treated", TREATED), ("bare", BARE)):
        s = scene if name == "treated" else make_scene(BARE).mesh(MESHES)      # (the same mesh and modes)
        study = lp.FrequencyResponse(s, drive=lp.Force(1.0))
        res = study.solve(FREQS, store=lp.result_path(HERE, name, study))
        print(name, res)
        mine = [p for p in PLOTS if p.get("study") == name]
        lp.plot.save_plots(res, mine, HERE / "Results" / "Figures" / "kept",
                           exports=HERE / "Results" / "Files" / "exports")
