"""
make_labyrinth.py — the two-way cabinet of the examples, as built (solids in a STEP file, metres):

    a 20 × 46 × 26 cm box of 15 mm walls, its outer edges rounded (10 mm);
    the woofer's line: the chamber behind the woofer, folded twice by two 12 mm boards (back, then forward, then back
      again along the bottom) to a mouth slot in the back panel, near the floor (about 0.75 m long);
    the tweeter's sealed chamber: a 12 mm walled box (7 × 7.3 × 6 cm inside, 0.3 L) behind the tweeter, at the top;
    the mouth: a solid filling the slot in the back panel — the air of the opening (named in the scene with
      openings=[a point inside it]).

The front panel has no holes: lp.Mount opens it for each driver. Frame: x across (0 … 0.20), y up from the floor
(0 … 0.46), z the depth (the front face z = 0, the back z = −0.26): the drivers fire along +z.

    python3 examples/geometries/make_labyrinth.py          → cabinets/two_way_labyrinth.step
"""
from pathlib import Path

import gmsh

OUT = Path(__file__).resolve().parent / "cabinets"
W, H, D = 0.20, 0.46, 0.26          # outer width (x), height (y), depth (z) [m]
T = 0.015                           # walls [m]
B = 0.012                           # inner boards and chamber walls [m]
ROUND = 0.010                       # outer edge radius [m]
WOOFER = (0.10, 0.24)               # driver centres (x, y) on the front [m]
TWEETER = (0.10, 0.395)
CHAMBER = (0.070, 0.073, 0.060)     # tweeter chamber inside: width, height, depth [m]
BOARD_1 = (0.150, 0.170)            # (y of its bottom, length from the front inner face) [m]
BOARD_2 = (0.080, 0.170)            # (y of its bottom, length from the back inner face) [m]
MOUTH = (0.140, 0.050, 0.025)       # slot in the back panel: width, height, y of its bottom [m]

# points the scenes use (inside each air, inside the mouth solid)
LINE_POINT = (0.10, 0.20, -0.20)
CHAMBER_POINT = (TWEETER[0], TWEETER[1], -0.04)
MOUTH_POINT = (0.10, MOUTH[2] + MOUTH[1] / 2, -D + T / 2)


def draw(occ):
    """The solids: walls (one piece), board 1, board 2, the tweeter chamber, the mouth (in that order)."""
    outer = occ.addBox(0, 0, -D, W, H, D)
    occ.synchronize()
    edges = sorted(t for _, t in gmsh.model.getEntities(1))
    outer = occ.fillet([outer], edges, [ROUND])[0][1]
    inner = occ.addBox(T, T, -D + T, W - 2 * T, H - 2 * T, D - 2 * T)
    walls = occ.cut([(3, outer)], [(3, inner)])[0]
    w_in = W - 2 * T
    board1 = occ.addBox(T, BOARD_1[0], -T - BOARD_1[1], w_in, B, BOARD_1[1])
    board2 = occ.addBox(T, BOARD_2[0], -D + T, w_in, B, BOARD_2[1])
    cw, ch, cd = CHAMBER
    x0, y0 = TWEETER[0] - cw / 2 - B, TWEETER[1] - ch / 2 - B
    box_o = occ.addBox(x0, y0, -T - cd - B, cw + 2 * B, ch + 2 * B, cd + B)
    box_i = occ.addBox(x0 + B, y0 + B, -T - cd, cw, ch, cd + T)          # (open at the front: the front panel)
    chamber = occ.cut([(3, box_o)], [(3, box_i)])[0]
    mw, mh, my = MOUTH
    slot = occ.addBox((W - mw) / 2, my, -D - 0.001, mw, mh, T + 0.002)
    walls = occ.cut(walls, [(3, slot)])[0]
    mouth = occ.addBox((W - mw) / 2, my, -D, mw, mh, T)
    occ.synchronize()
    return [t for _, t in walls], board1, board2, [t for _, t in chamber], mouth


def main():
    OUT.mkdir(exist_ok=True)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("two_way_labyrinth")
    walls, _b1, _b2, chamber, _mouth = draw(gmsh.model.occ)
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    gmsh.write(str(OUT / "two_way_labyrinth.step"))
    gmsh.finalize()
    print("written", OUT / "two_way_labyrinth.step", len(walls) + len(chamber) + 3, "solids")


if __name__ == "__main__":
    main()
