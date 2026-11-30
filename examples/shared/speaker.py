"""
speaker.py — the two drivers and the two-way speaker of the examples, defined once.

    woofer_model(geometry)     the HPNEW woofer's axisymmetric model (its parts, clamps, coil); with an lp.InBaffle
    tweeter_model(geometry)    geometry also the air and its truncation (the 25 mm dome tweeter the same way)
    woofer_in_baffle(...)      lp.InBaffle of each driver (the air drawn by loudpy)
    woofer() / tweeter()       the 3D drivers (lp.Driver: their modes from examples 01 and 04, wet profiles)
    WOOFER_MOTOR, TWEETER_MOTOR   their motors: what drives them takes them (lp.Voltage(…, motor=), the crossover)
    cabinet()                  the labyrinth cabinet (geometries/cabinets/two_way_labyrinth.step), drivers mounted
    crossover(...)             the active crossover: Linkwitz–Riley 4th order at FC, the tweeter padded

The parts are sized from their thickness (mesh_size=None: three elements across each part), so the structure's
mesh never changes: only the air follows the wavelength.
"""
import sys
from pathlib import Path

import numpy as np

import loudpy as lp

SHARED = Path(__file__).resolve().parent
EXAMPLES = SHARED.parent
GEOMETRIES = EXAMPLES / "geometries"
sys.path.insert(0, str(GEOMETRIES))
import make_labyrinth as cab  # noqa: E402  (the cabinet's dimensions and the points inside its airs)

WOOFER_GEO = GEOMETRIES / "hpnew" / "HPNEW-driver.geo"
TWEETER_GEO = GEOMETRIES / "tweeter" / "dome25.geo"

# ── the woofer (HPNEW, 4.5"): its rim on a baffle whose front face is z = 32 mm, from r = 54.35 mm ──────────────────
WOOFER_PARTS = [("cone", "Paper"), ("coil", "Copper"), ("surround", "Rubber"), ("spider", "PhenolicCloth"),
                ("former", "Kapton"), ("glue", "SolidGlue"), ("dustcap", "Polypropylene")]
WOOFER_BAFFLE = dict(at=0.032, inner_radius=0.05435)
WOOFER_MOTOR = lp.circuit.Semi(Re=8.0, Bl=7.0, Le=4e-3, n=0.8)

# ── the tweeter (25 mm coated fabric dome): its flange on the plane z = 0, from r = 16.625 mm ────────────────────────
FABRIC = lp.Material("CoatedFabric", rho=1100.0, E=1.2e9, nu=0.35, rayleigh=(226.0, 9.5e-7))   # ζ 3 % at 0.6, 10 kHz
TWEETER_PARTS = [("dome", FABRIC), ("surround", FABRIC), ("former", "Kapton"), ("coil", "Copper"),
                 ("glue", "SolidGlue")]
TWEETER_BAFFLE = dict(at=0.0, inner_radius=0.016625)
TWEETER_MOTOR = lp.circuit.Semi(Re=6.0, Bl=3.0, Le=5e-5, n=0.9)

FREQS_2D = np.unique(np.round(np.geomspace(20.0, 20000.0, 181)))     # the 2D sweeps' frequencies (03, 04) [Hz]
FC = 2000.0                                          # crossover frequency [Hz]
TWEETER_PAD = -2.0                                   # tweeter level [dB]: 2 dB more sensitive (03, 04 at 1 m)


def _items(parts, axis_dofs="r"):
    return [lp.Solid(n, m, mesh_size=None) for n, m in parts] + \
        [lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim")) if any(n == "spider" for n, _ in parts)
         else lp.Clamped("rim", on="surround_rim"), lp.Clamped("axis", dofs=axis_dofs)]


def _air_items(geometry, solids, air_size, pml):
    """The air, its coupling to the parts and its truncation, when the geometry draws them (lp.InBaffle)."""
    if not isinstance(geometry, lp.InBaffle):
        return []
    out = [lp.Air("air", mesh_size=air_size), lp.FluidStructure("wet", on=lp.Interface(solids, lp.Group("air")))]
    if geometry.truncation == "dtn":
        return out + [lp.Radiation("dtn")]
    return out + [lp.PML("pml", order=2, strength=1.5, thickness=0.1, tuned_to=1000.0, **(pml or {}))]


def woofer_model(geometry=WOOFER_GEO, air_size=0.01, pml=None):
    """The woofer's axisymmetric model on `geometry` (the driver alone, or an lp.InBaffle: then its air too)."""
    model = lp.Model(geometry)
    solids = lp.Group(*[n for n, _ in WOOFER_PARTS])
    model.add(*_items(WOOFER_PARTS), lp.Coil("coil_drive"),
              *_air_items(geometry, solids, air_size, pml))
    return model


def tweeter_model(geometry=TWEETER_GEO, air_size=0.005, pml=None):
    """The tweeter's axisymmetric model (as woofer_model)."""
    model = lp.Model(geometry)
    solids = lp.Group(*[n for n, _ in TWEETER_PARTS])
    model.add(*_items(TWEETER_PARTS), lp.Coil("coil_drive"),
              *_air_items(geometry, solids, air_size, pml))
    return model


def woofer_in_baffle(truncation="dtn", radius=0.2):
    """The woofer in an infinite baffle, its air closed by exact radiation arcs ("dtn") or a PML ("pml")."""
    return lp.InBaffle(WOOFER_GEO, truncation=truncation, radius=radius, **WOOFER_BAFFLE)


def tweeter_in_baffle(truncation="dtn", radius=0.1):
    """The tweeter in an infinite baffle (as woofer_in_baffle)."""
    return lp.InBaffle(TWEETER_GEO, truncation=truncation, radius=radius, **TWEETER_BAFFLE)


def newest(example: str, study: str) -> Path:
    """The newest result file of a study of an example (results/<example>/<study>_<stamp>.h5)."""
    from loudpy.results.files import results_of
    found = results_of(EXAMPLES / example, study)
    if not found:
        raise FileNotFoundError(f"no result {study!r} of {example}: run examples/{example}/run.py first")
    return found[-1]


def woofer(f_max=6000.0):
    """The 3D woofer: its modes of azimuthal orders 0–3 (example 01), its wet profiles (rear: from the baffle to the
    cone's foot, closed there by the motor; front: the radiating face). Its motor is the drive's: WOOFER_MOTOR."""
    solids = lp.Group(*[n for n, _ in WOOFER_PARTS])
    return lp.Driver.from_modes(newest("01_driver_modes", "modes"), [0, 1, 2, 3], f_max=f_max,
                                geometry=woofer_in_baffle(), name="woofer",
                                rear=lp.Profile(lp.BoundaryOf("air_rear"), start=(0.05435, 0.031),
                                                end=(0.00633, 0.0052)),
                                front=lp.Profile(lp.Interface(solids, "air_front"), start=(0.05735, 0.032)))


def tweeter(f_max=25000.0):
    """The 3D tweeter: its modes of orders 0–3 (example 04), its wet profiles (rear: from the baffle to the foot of
    the coil former, closed there by the motor); 1.2 mm air elements on its faces (its 2 mm roll). Its motor is the
    drive's: TWEETER_MOTOR."""
    solids = lp.Group(*[n for n, _ in TWEETER_PARTS])
    return lp.Driver.from_modes(newest("04_tweeter", "modes"), [0, 1, 2, 3], f_max=f_max,
                                geometry=tweeter_in_baffle(), name="tweeter", mesh_size=0.0012,
                                rear=lp.Profile(lp.BoundaryOf("air_rear"), start=(0.016625, -0.001),
                                                end=(0.01275, -0.0045)),
                                front=lp.Profile(lp.Interface(solids, "air_front"), start=(0.018225, 0.0)))


CABINET_STEP = GEOMETRIES / "cabinets" / "two_way_labyrinth.step"


def cabinet():
    """The labyrinth cabinet: the woofer's folded line (open through the mouth slot at the back) and the tweeter's
    sealed chamber, two inside airs."""
    return lp.cabinets.Step(CABINET_STEP, openings=[cab.MOUTH_POINT], inner=[cab.LINE_POINT, cab.CHAMBER_POINT],
                            ground=None)


def placed(w=None, t=None):
    """The two drivers mounted flush on the front panel (lp.Mount: the panel is opened for them)."""
    box = cabinet()
    front, at_w = box.locate((*cab.WOOFER, 0.0))
    _, at_t = box.locate((*cab.TWEETER, 0.0))
    return box, [(w or woofer()).place("woofer", mount=lp.Mount(front, at=at_w)),
                 (t or tweeter()).place("tweeter", mount=lp.Mount(front, at=at_t))]


def crossover(volts=2.83, fc=FC, pad=TWEETER_PAD):
    """The active two-way crossover: one amplifier (volts), Linkwitz–Riley 4th order at fc (woofer low-passed,
    tweeter high-passed and padded by pad dB), each driver's coil with its motor."""
    C = lp.circuit
    return lp.Circuit(C.Source("amp", "in", U=volts),
                      C.Filter("low", "in", "w", [C.linkwitz_riley(4, fc, "low")]),
                      C.Filter("high", "in", "t", [C.linkwitz_riley(4, fc, "high"), C.gain(pad)]),
                      C.Coil("coil_woofer", "w", "0", WOOFER_MOTOR, driver="woofer"),
                      C.Coil("coil_tweeter", "t", "0", TWEETER_MOTOR, driver="tweeter"))
