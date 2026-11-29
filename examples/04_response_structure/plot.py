"""
plot.py — the structural frequency sweep (run.py first).

What this produces
------------------
Results/Figures/
  - uva.pdf                    : |u_z|, |v_z|, |a_z| at the cone tip over frequency
  - impulse_response.pdf       : impulse response of u_z (inverse FFT of the sweep), waveform and decay
  - deformed_<f>Hz.pdf         : |u| on the deformed structure at 1 kHz
  - membrane / surround_<f>Hz  : the same on one part
  - interface_<f>Hz.pdf        : deformed profile of the fluid-structure interface
Results/Files/
  - tip_displacement.csv       : u_z at the cone tip (re, im) over frequency
"""
from pathlib import Path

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

# ── cone tip: u, v = jωu, a = −ω²u ─────────────────────────────────────────────
u = res.displacement(at=(0.0, 0.0), component="z")
u.export(here / "Files/tip_displacement.csv")
fig, ax = lp.plot.figure("tall", 3, 1, sharex=True)
u.plot(ax=ax[0])
u.velocity().plot(ax=ax[1])
u.acceleration().plot(ax=ax[2])
for a in ax[:2]:
    a.set_xlabel("")
lp.plot.save(fig, here / "Figures/uva.pdf")

h = u.impulse_response(df=1.0)
fig, ax = lp.plot.figure("wide", 1, 2)
h.sel(t=slice(0, 0.05)).plot(ax=ax[0])                        # waveform, first 50 ms
h.sel(t=slice(0, 0.6)).db(ref=abs(h.values).max()).plot(ax=ax[1])     # decay [dB re peak]
ax[1].set_ylim(-120, 5)
lp.plot.save(fig, here / "Figures/impulse_response.pdf")

# ── fields at 1 kHz ────────────────────────────────────────────────────────────
view = res.field("u", f=1000.0)
fk = view.coordinate
lp.plot.save(view.plot(deformed=True).figure, here / f"Figures/deformed_{fk:.0f}Hz.pdf")
for region, name in (("cone", "membrane"), ("surround", "surround")):
    lp.plot.save(view.restrict(region).plot(deformed=True).figure, here / f"Figures/{name}_{fk:.0f}Hz.pdf")
lp.plot.save(lp.plot.boundary(view, res.boundary("wet_front")).figure,
             here / f"Figures/interface_{fk:.0f}Hz.pdf")
print(f"✓ figures → {here / 'Figures'}")


# ── the example's plots and exports (PLOTS of run.py: plain lp.plot.PlotSpec dicts) ───────────────────────────────
from run import PLOTS  # noqa: E402  (run.py builds the model; it solves only under __main__)
lp.plot.save_plots(stored(HERE, 'sweep'), PLOTS, HERE / "Results" / "Figures" / "kept", fmt="pdf",
                   exports=HERE / "Results" / "Files" / "exports")
print(f"✓ kept plots → {HERE / 'Results' / 'Figures' / 'kept'}, exports → {HERE / 'Results' / 'Files' / 'exports'}")
