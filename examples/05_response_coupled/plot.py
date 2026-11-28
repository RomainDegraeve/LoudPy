"""
plot.py — the coupled structure + air sweep, 1 N on the coil (run.py first).

The sweep has one result block per mesh (the air mesh follows the wavelength); lp.load returns
them as one result and every evaluation runs over all of them.

What this produces
------------------
Results/Figures/
  - spl_angles.pdf            : SPL and phase at R = 0.3 m for a few angles from the axis
  - directivity_map(_norm).pdf: SPL over frequency × angle at R = 0.3 m, absolute / re on axis
  - directivity_polar.pdf     : polar SPL (re on axis) at a few frequencies
  - cone_tip.pdf              : |u_z|, |v_z|, |a_z| at the cone tip
  - fields_<f>Hz.pdf          : SPL in the air and |u| on the deformed structure at a few frequencies
  - surround / interface_<f>Hz.pdf : the surround and the interface profile (last of them)
Results/Files/
  - directivity_0.3m.csv      : the directivity map as a table (frequency × angle)
"""
from pathlib import Path

import numpy as np

import loudpy as lp
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from names import stored  # noqa: E402  (results where run.py writes them, or stored earlier)
HERE = Path(__file__).resolve().parent               # this example's folder
EXAMPLES = HERE.parent                               # examples/

lp.plot.style.use()                       # the loudpy figure style for this script

here = HERE / "Results"
res = stored(HERE, "sweep")
print(res)
R = 0.3                                                   # [m] from the origin

# ── SPL and phase at R for a few angles ────────────────────────────────────────
few = lp.Arc(R, [0, 10, 30, 45, 60])
fig, ax = lp.plot.figure("tall", 2, 1, sharex=True)
res.spl(at=few).plot(ax=ax[0])
res.pressure(at=few).phase(deg=True).plot(ax=ax[1], legend=False)
ax[0].set_xlabel("")
lp.plot.save(fig, here / "Figures/spl_angles.pdf")

# ── directivity: frequency × angle ─────────────────────────────────────────────
directivity = res.spl(at=lp.Arc(R, np.linspace(0, 80, 41)))
directivity.export(here / "Files/directivity_0.3m.csv")
lp.plot.save(directivity.plot(kind="map").figure, here / "Figures/directivity_map.pdf")
lp.plot.save(directivity.normalize(angle=0).plot(kind="map", contours=[-12, -6, -3]).figure,
             here / "Figures/directivity_map_norm.pdf")
lp.plot.save(lp.plot.directivity(res, f=[1000, 3000, 6000, 12000], radius=R, angles=np.arange(0, 91, 2)).figure,
             here / "Figures/directivity_polar.pdf")

# ── cone tip: u, v = jωu, a = −ω²u ─────────────────────────────────────────────
u = res.displacement(at=(0.0, 0.0), component="z")
fig, ax = lp.plot.figure("tall", 3, 1, sharex=True)
for a, d in zip(ax, (u, u.velocity(), u.acceleration())):
    d.plot(ax=a)
    a.set_xlabel("")
ax[-1].set_xlabel(lp.plot.style.LABELS["f"])
lp.plot.save(fig, here / "Figures/cone_tip.pdf")

# ── fields at a few frequencies ────────────────────────────────────────────────
for f in (20, 1000, 5000, 15000):
    p, u = res.field("p", f=f), res.field("u", f=f)
    fig, ax = lp.plot.figure("wide", 1, 2)
    p.plot(ax=ax[0], xlim=(0, 0.3), ylim=(-0.1, 0.5))
    u.plot(ax=ax[1], deformed=True)
    lp.plot.save(fig, here / f"Figures/fields_{p.coordinate:.0f}Hz.pdf")

# ── surround and interface at the last of them ────────────────────────────────
lp.plot.save(u.restrict("surround").plot(deformed=True).figure, here / f"Figures/surround_{u.coordinate:.0f}Hz.pdf")
lp.plot.save(lp.plot.boundary(u, res.boundary("wet_front")).figure,
             here / f"Figures/interface_{u.coordinate:.0f}Hz.pdf")

# ── kept plots: plain data (lp.plot.PlotSpec dicts) — what a simulation's JSON keeps with a study ──────────────────
PLANE = {"kind": "plane", "origin": [0.0, -0.13], "u": [0.29, 0.0], "v": [0.0, 0.46], "n": [60, 80]}
TIP = {"kind": "point", "point": [0.0, 0.013]}
PLOTS = [
    {"name": "pressure_map_instant", "quantity": "pressure", "where": PLANE, "view": "map",
     "style": {"show": "instant"}, "at": {"f": 1000.0, "phase": 45.0}},          # the rolling phase, at 45°
    {"name": "spl_map", "quantity": "spl", "where": PLANE, "view": "map", "at": {"f": 5000.0}},
    {"name": "pressure_and_structure", "quantity": "field", "field": "p+u", "style": {"show": "instant", "deform": True},
     "at": {"f": 1000.0}},                                                        # mechanics and acoustics together
    {"name": "cone_tip_u_r_and_u_z", "quantity": "displacement", "where": TIP, "component": "vector",
     "style": {"show": "abs", "xscale": "log", "yscale": "log"}},
    {"name": "impulse_response_on_axis", "quantity": "pressure", "where": {"kind": "point", "point": [0.0, 0.3]},
     "transform": "impulse"},
]
lp.plot.save_plots(res, PLOTS, here / "Figures/kept", fmt="pdf")
print(f"✓ figures → {here / 'Figures'}")
