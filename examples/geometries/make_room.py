"""
make_room.py — the listening room of the examples, as an architect would draw it (a STEP solid, metres, z up):

    an L-shaped plan, 3.6 × 3.0 m with a 1.2 × 1.0 m corner taken out (an entrance recess), under a sloped ceiling
    rising from 2.3 m to 2.9 m across the width: about 25 m³ of air.

Plan in (x, y), height along z: loudpy's scenes have y up, so the examples read it with rotate=(-90, 0, 0) (x, y, z
→ x, z, −y) and move it with translate=.

    python3 examples/geometries/make_room.py          → rooms/l_room.step
"""
from pathlib import Path

import gmsh

OUT = Path(__file__).resolve().parent / "rooms"
X, Y = 3.6, 3.0                 # plan [m]
NOTCH = (1.2, 1.0)              # the corner taken out at (X, Y) [m]
LOW, HIGH = 2.3, 2.9            # ceiling height at x = 0 and x = X [m]


def draw(occ):
    """The room's air (one solid)."""
    nx, ny = NOTCH
    plan = [(0, 0), (X, 0), (X, Y - ny), (X - nx, Y - ny), (X - nx, Y), (0, Y)]
    pts = [occ.addPoint(x, y, 0) for x, y in plan]
    loop = occ.addCurveLoop([occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))])
    floor = occ.addPlaneSurface([loop])
    prism = occ.extrude([(2, floor)], 0, 0, HIGH + 1.0)
    vol = [t for d, t in prism if d == 3][0]
    slope = (HIGH - LOW) / X                                          # the part above the sloped ceiling
    m = 1.0
    above = [(-m, LOW - slope * m), (X + m, HIGH + slope * m), (X + m, HIGH + 5), (-m, HIGH + 5)]
    q = [occ.addPoint(x, -m, z) for x, z in above]
    cut_loop = occ.addCurveLoop([occ.addLine(q[i], q[(i + 1) % 4]) for i in range(4)])
    wedge = occ.extrude([(2, occ.addPlaneSurface([cut_loop]))], 0, Y + 2 * m, 0)
    room, _ = occ.cut([(3, vol)], [(d, t) for d, t in wedge if d == 3])
    occ.synchronize()
    return [t for d, t in room if d == 3]


def main():
    OUT.mkdir(exist_ok=True)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("l_room")
    (room,) = draw(gmsh.model.occ)
    volume = gmsh.model.occ.getMass(3, room)
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    gmsh.write(str(OUT / "l_room.step"))
    gmsh.finalize()
    print("written", OUT / "l_room.step", f"{volume:.2f} m³")


if __name__ == "__main__":
    main()
