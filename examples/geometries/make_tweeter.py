"""
make_tweeter.py — the 25 mm dome tweeter of the examples, drawn in its axisymmetric section (r, z) [m]: a coated
fabric dome and half-roll surround (one piece, its flange on the baffle plane z = 0), the coil former glued under the
dome's edge, the coil, the glue bead. Writes, next to this file in tweeter/:

    dome25.brep   the parts as faces (gmsh / OpenCASCADE)
    dome25.geo    the parts and the curves the models refer to, as named groups (loudpy reads this one)
    dome25.step   the same faces, for CAD tools

    python3 examples/geometries/make_tweeter.py
"""
from pathlib import Path

import gmsh
import numpy as np

OUT = Path(__file__).resolve().parent / "tweeter"
A = 12.7e-3            # dome base radius = coil former radius (25.4 mm coil) [m]
H = 4.0e-3             # dome height [m]
T = 0.15e-3            # dome and surround thickness [m]
ROLL_R = 2.0e-3        # surround roll radius (mid-surface) [m]
FLANGE = 1.6e-3        # flange width on the baffle [m]
T_FORMER = 0.1e-3      # former wall [m]
L_FORMER = 4.5e-3      # former length below the baffle plane [m]
COIL = (0.3e-3, 2.0e-3, 2.3e-3)   # coil radial build, height, top below the plane [m]
GLUE = 0.6e-3          # glue bead leg [m]


def draw(occ):
    """The parts as surfaces {name: tag}."""
    zc = T / 2                                                       # mid-surface height of the dome base and roll
    rs = (A * A + H * H) / (2 * H)                                   # dome sphere radius
    z0 = zc + H - rs                                                 # its centre on the axis
    big = 10 * rs
    outer = occ.addDisk(0, z0, 0, rs + T / 2, rs + T / 2)
    inner = occ.addDisk(0, z0, 0, rs - T / 2, rs - T / 2)
    shell, _ = occ.cut([(2, outer)], [(2, inner)])
    keep = occ.addRectangle(0, zc - T, 0, big, big)                  # r ≥ 0, above the dome's base
    dome, _ = occ.intersect(shell, [(2, keep)])
    r_c = A + ROLL_R
    ring_o = occ.addDisk(r_c, zc, 0, ROLL_R + T / 2, ROLL_R + T / 2)
    ring_i = occ.addDisk(r_c, zc, 0, ROLL_R - T / 2, ROLL_R - T / 2)
    ring, _ = occ.cut([(2, ring_o)], [(2, ring_i)])
    upper = occ.addRectangle(A - T, zc, 0, 2 * ROLL_R + 2 * T, ROLL_R + T)
    roll, _ = occ.intersect(ring, [(2, upper)])
    r_f = r_c + ROLL_R - T / 2                                       # the flange's inner edge
    flange = occ.addRectangle(r_f, 0, 0, FLANGE, T)
    diaphragm, _ = occ.fuse(dome, roll + [(2, flange)])
    split = occ.addRectangle(0, -big, 0, A, 2 * big)                 # dome: r ≤ A, surround: beyond
    pieces, mp = occ.fragment(diaphragm, [(2, split)])
    occ.synchronize()
    dia = [t for d, t in pieces if d == 2]
    in_split = {t for d, t in mp[-1]}
    dome_t = [t for t in dia if t in in_split and gmsh.model.isInside(2, t, [1e-4, zc + H, 0])]
    sur_t = [t for t in dia if t not in in_split]
    occ.remove([(2, t) for t in dia if t not in dome_t + sur_t], recursive=True)
    former = occ.addRectangle(A - T_FORMER / 2, -L_FORMER, 0, T_FORMER, L_FORMER + T)
    former, _ = occ.cut([(2, former)], [(2, t) for t in dome_t + sur_t], removeTool=False)
    coil = occ.addRectangle(A + T_FORMER / 2, -COIL[2] - COIL[1], 0, COIL[0], COIL[1])
    p = [occ.addPoint(A + T_FORMER / 2, -GLUE, 0), occ.addPoint(A + T_FORMER / 2 + GLUE, T, 0),
         occ.addPoint(A + T_FORMER / 2, T, 0)]
    tri = occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(p[0], p[1]), occ.addLine(p[1], p[2]),
                                                 occ.addLine(p[2], p[0])])])
    glue, _ = occ.cut([(2, tri)], [(2, t) for t in dome_t + sur_t] + former, removeTool=False)
    parts = {"dome": [(2, t) for t in dome_t], "surround": [(2, t) for t in sur_t], "former": former,
             "coil": [(2, coil)], "glue": glue}
    order = [dt for v in parts.values() for dt in v]
    _, mp = occ.fragment(order[:1], order[1:])                       # one conforming set of faces
    occ.synchronize()
    out, k = {}, 0
    for name, v in parts.items():
        out[name] = sorted({t for dt in v for _, t in mp[order.index(dt)]})
        k += len(v)
    return out


def curves(parts):
    """The named curves: the axis, the clamped flange (on the baffle), the coil's inner face (driven)."""
    def on(c, test):
        lo, hi = gmsh.model.getParametrizationBounds(1, c)
        pts = np.asarray(gmsh.model.getValue(1, c, list(np.linspace(lo[0], hi[0], 7)))).reshape(-1, 3)
        return bool(test(pts[:, 0], pts[:, 1]))
    every = sorted({abs(c) for ts in parts.values() for _, c in
                    gmsh.model.getBoundary([(2, t) for t in ts], combined=False, oriented=False)})
    r_f = A + 2 * ROLL_R - T / 2
    tol = 1e-9
    return {"axis": [c for c in every if on(c, lambda r, z: np.all(np.abs(r) < tol))],
            "surround_rim": [c for c in every if on(c, lambda r, z: np.all(np.abs(z) < tol) & np.all(r >= r_f - tol))],
            "coil_drive": [c for c in every if on(c, lambda r, z: np.all(np.abs(r - A - T_FORMER / 2) < tol) &
                                                  np.all(z <= -COIL[2] + tol) & np.all(z >= -COIL[2] - COIL[1] - tol))]}


def main():
    OUT.mkdir(exist_ok=True)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("dome25")
    drawn = draw(gmsh.model.occ)
    centres = {n: [np.array(gmsh.model.occ.getCenterOfMass(2, t)) for t in ts] for n, ts in drawn.items()}
    gmsh.write(str(OUT / "dome25.brep"))
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    gmsh.write(str(OUT / "dome25.step"))
    gmsh.finalize()
    gmsh.initialize()                                                # the groups on the file as loudpy reads it
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.importShapes(str(OUT / "dome25.brep"))
    gmsh.model.occ.synchronize()
    faces = [t for _, t in gmsh.model.getEntities(2)]
    at = {t: np.array(gmsh.model.occ.getCenterOfMass(2, t)) for t in faces}
    parts = {n: sorted(min(faces, key=lambda t: np.linalg.norm(at[t] - c)) for c in cs) for n, cs in centres.items()}
    assert sorted(t for ts in parts.values() for t in ts) == sorted(faces)
    named = curves(parts)
    for n, t in named.items():
        assert t, n
    lines = ["// The 25 mm dome tweeter of the examples in its axisymmetric section (r, z) [m]: a coated fabric dome",
             "// and half-roll surround (its flange on the baffle plane z = 0), the coil former, the coil, the glue.",
             "// No baffle, air or absorbing layer: lp.InBaffle draws them. Made by make_tweeter.py (dome25.step: the",
             "// same faces, for CAD tools).",
             'SetFactory("OpenCASCADE");', 'Merge "dome25.brep";', ""]
    for k, (n, t) in enumerate(parts.items(), start=1):
        lines.append(f'Physical Surface("{n}", {k}) = {{{", ".join(map(str, t))}}};')
    lines.append("")
    for k, (n, t) in enumerate(named.items(), start=10):
        lines.append(f'Physical Curve("{n}", {k}) = {{{", ".join(map(str, t))}}};')
    (OUT / "dome25.geo").write_text("\n".join(lines) + "\n")
    area = {n: sum(gmsh.model.occ.getMass(2, t) for t in ts) * 1e6 for n, ts in parts.items()}
    gmsh.finalize()
    print("written", OUT, {n: round(a, 3) for n, a in area.items()}, "mm²")


if __name__ == "__main__":
    main()
