"""One-off: the HPNEW driver alone (no baffle, no air, no PML drawing) from HPNEW-Sketch.geo — a .brep of its curves,
its .geo (the parts and interfaces as physical curve groups) and a STEP of its faces (one face per part)."""
import sys
from pathlib import Path

import gmsh
import numpy as np

from loudpy.geometry.meshing2d import MeshManager

SRC = Path(sys.argv[1])            # the original sketch, HPNEW-Sketch.geo
OUT = Path(sys.argv[2])            # folder
PARTS = ["cone", "dustcap", "surround", "former", "coil", "glue_1", "spider", "glue_2"]
EDGES = ["axis", "spider_rim", "surround_rim", "coil_drive", "wet_front", "wet_rear"]


def samples(tag, n=5):
    lo, hi = gmsh.model.getParametrizationBounds(1, tag)
    return np.asarray(gmsh.model.getValue(1, tag, list(np.linspace(lo[0], hi[0], n)))).reshape(-1, 3)


gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.open(str(SRC))
groups = {}
for d, t in gmsh.model.getPhysicalGroups(1):
    groups[gmsh.model.getPhysicalName(d, t)] = [int(c) for c in gmsh.model.getEntitiesForPhysicalGroup(d, t)]
keep = sorted({c for n in PARTS + EDGES for c in groups[n]})
pts = {c: samples(c) for c in keep}
drop = [(1, c) for _, c in gmsh.model.getEntities(1) if c not in keep]
gmsh.model.occ.remove(drop, recursive=True)
gmsh.model.occ.synchronize()
OUT.mkdir(parents=True, exist_ok=True)
gmsh.write(str(OUT / "HPNEW-driver.brep"))
gmsh.finalize()

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.occ.importShapes(str(OUT / "HPNEW-driver.brep"))
gmsh.model.occ.synchronize()
new = {t: samples(t) for _, t in gmsh.model.getEntities(1)}
assert len(new) == len(keep), (len(new), len(keep))
mapping = {}
for c, p in pts.items():
    d = {t: min(np.abs(q - p).max(), np.abs(q[::-1] - p).max()) for t, q in new.items()}
    t = min(d, key=d.get)
    assert d[t] < 1e-9, (c, d[t])
    mapping[c] = t
assert len(set(mapping.values())) == len(mapping)

# faces of the parts (a STEP for CAD tools: one face per part)
faces = []
for n in PARTS:
    curves = MeshManager._build_ordered_loop(None, [mapping[c] for c in groups[n]])   # (its curves in order)
    faces.append(gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(curves)]))
gmsh.model.occ.synchronize()
gmsh.option.setString("Geometry.OCCTargetUnit", "M")
gmsh.write(str(OUT / "HPNEW-driver.step"))
gmsh.finalize()


def listing(tags):
    tags = sorted(mapping[c] for c in tags)
    rows = [", ".join(map(str, tags[i:i + 16])) for i in range(0, len(tags), 16)]
    return rows[0] if len(rows) == 1 else "\n  " + ",\n  ".join(rows) + "\n"


lines = ['// The HPNEW driver alone, in its axisymmetric section (r, z) [m]: the moving parts and their glue joints,',
         '// as closed groups of curves (each a domain), and the curves the model refers to. No baffle, air or',
         '// absorbing layer: lp.InBaffle draws them (examples/03_driver_in_baffle); the structure alone is the',
         '// in-vacuo model.',
         '// Made from HPNEW-Sketch.geo (examples/geometries/make_driver_geo.py); HPNEW-driver.step: the same parts as',
         '// faces, for CAD tools.',
         'SetFactory("OpenCASCADE");', 'Merge "HPNEW-driver.brep";', '', '// --- parts ---']
k = 1
for n in PARTS:
    lines.append(f'Physical Curve("{n}", {k}) = {{{listing(groups[n])}}};')
    k += 1
lines += ['', '// --- curves: the axis, the clamped rims, the coil (driven), the wetted faces (front, rear) ---']
for n in EDGES:
    lines.append(f'Physical Curve("{n}", {k}) = {{{listing(groups[n])}}};')
    k += 1
(OUT / "HPNEW-driver.geo").write_text("\n".join(lines) + "\n")
print("curves kept", len(keep), "→", OUT)
