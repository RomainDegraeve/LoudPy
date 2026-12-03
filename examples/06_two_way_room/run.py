"""
run.py — the two-way labyrinth speaker of example 05 in a small room: an L-shaped plan under a sloped ceiling, the
walls absorbing; 20 – 400 Hz, the room's response at the listening seat. Needs examples 01 and 04 (the drivers'
modes).

  room      geometries/rooms/l_room.step (drawn by geometries/make_room.py, as an architect would: z up): read with
            rotate=(-90, 0, 0) (its height along y, as the scenes have it) and moved so that the speaker stands
            0.5 m from the back wall, 0.9 m from the left one, on a 60 cm stand (the stand left out)
  walls     plaster (α 0.05), a carpet on the floor and curtains on the wall behind the seat (α per octave band),
            the sloped ceiling a little more absorbing (α 0.1) — by face index (lp.rooms.Step(…).faces())
  air       ONE air: the room's modes to 1.25 × 400 Hz (rigid walls, computed once), the walls' admittance on them;
            the cabinet's line and its mouth and the tweeter's sealed chamber are part of it (scene.room); P2
            elements of 0.2 m in the room (3.4 per wavelength at 500 Hz), 4 mm on the woofer (1.2 mm on the tweeter)
            held over 5 mm: about 80 000 nodes, what an 8 GB machine solves for the modes comfortably
  drive     the crossover of example 05 (2.83 V)

    python3 examples/06_two_way_room/run.py            about 10 min
    python3 examples/06_two_way_room/run.py --smoke    five frequencies

What this produces: 06_two_way_room.loudpy.json (the simulation the interface opens, shipped; its drivers are the
newest modes of examples 01 and 04, run those first), results/06_two_way_room/room_<stamp>.h5, meshes/ (the room's
air and its modes), the plots and
exports of PLOTS (plots/, exports/).
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
sys.path.insert(0, str(EXAMPLES / "shared"))
from speaker import cab, crossover, placed

F_MAX = 400.0                                                             # [Hz]
FREQS = np.arange(20.0, F_MAX + 1e-9, 2.0)                                # [Hz]
FLOOR = -0.6                                                              # the speaker on a 60 cm stand [m]
WALLS = {"default": lp.Absorption(0.05),                                                    # plaster
         1: lp.Absorption({125: 0.08, 250: 0.24, 500: 0.57}),                               # floor: carpet
         0: lp.Absorption({125: 0.07, 250: 0.31, 500: 0.49}),                               # behind the seat: curtains
         3: lp.Absorption(0.10)}                                                            # the sloped ceiling
ROOM = lp.rooms.Step(EXAMPLES / "geometries" / "rooms" / "l_room.step", walls=WALLS, rotate=(-90.0, 0.0, 0.0),
                     translate=(-0.9, FLOOR, 2.24))
SEAT = (cab.W / 2, FLOOR + 1.1, 1.9)                                      # ear height, 1.9 m in front [m]

box, drivers = placed()
scene = lp.Scene(box, drivers).room(ROOM, f_max=F_MAX, modes_to=1.25, mesh_size=(0.004, 0.2), near=(0.005, 0.12))
DRIVE = crossover()

EAR = {"kind": "plane", "origin": [-0.9, SEAT[1], -0.76], "u": [3.6, 0.0, 0.0], "v": [0.0, 0.0, 3.0], "n": [48, 40]}
PLOTS = [{"name": "spl_at_the_seat", "quantity": "spl", "where": {"kind": "point", "point": list(SEAT)},
          "result": "room", "study": "room"},
         {"name": "spl_map_at_ear_height_63Hz", "quantity": "spl", "where": EAR, "view": "map", "at": {"f": 64.0},
          "result": "room", "study": "room"},
         {"name": "spl_map_at_ear_height_200Hz", "quantity": "spl", "where": EAR, "view": "map", "at": {"f": 200.0},
          "result": "room", "study": "room"},
         {"name": "pressure_at_ear_height_rolling_phase", "quantity": "pressure", "where": EAR, "view": "map",
          "style": {"show": "instant"}, "at": {"f": 120.0}, "result": "room", "study": "room"},
         {"name": "spl_at_the_seat_table", "quantity": "spl", "where": {"kind": "point", "point": list(SEAT)},
          "view": "table", "result": "room", "study": "room", "export": {"format": "CSV", "file": "spl_at_the_seat"}},
         {"name": "spl_map_at_ear_height_data", "quantity": "spl", "where": EAR, "view": "table", "at": {"f": 64.0},
          "result": "room", "study": "room", "export": {"format": "CSV", "file": "spl_map_at_ear_height_63Hz"}}]

def documents() -> list:
    """The simulation as a document (the scene, the crossover named in it, the study's settings as data, the plots);
    its drivers' modes are examples 01 and 04's newest results (named so: the document stays the same when they run
    again); the study runs from it."""
    study = {"name": "room", "type": "FrequencyResponse",
             "params": {"drive": {"type": "CircuitRef", "params": {"name": "crossover"}},
                        "freqs": [float(f) for f in FREQS]}}
    return [lp.Document.of(scene, studies=[study], circuits={"crossover": DRIVE}, plots=PLOTS, name="06_two_way_room")]


if __name__ == "__main__":
    lp.set_verbosity("info")                          # (here, not on import: documents() has no side effects)
    if "--smoke" in sys.argv:
        FREQS = np.array([30.0, 60.0, 120.0, 250.0, 380.0])
    print(ROOM.faces())
    scene.mesh(HERE / "meshes")
    print(scene)
    (doc,) = documents()
    doc.save(HERE / f"{doc.name}.loudpy.json")
    study, settings = doc.study("room", scene)
    res = study.solve(**settings, store=lp.result_path(HERE, "room", study))
    print(res)
    lp.plot.save_plots(res, PLOTS, HERE / "plots",
                       exports=HERE / "exports")
