"""
How a study is solved, in words — the unknowns and their elements, the modal bases and how far they reach, the air
meshes per band and their bound, how the drive reaches the coil, the solver — read from the study, its model or scene
and their settings: nothing is meshed or solved (the interface's "How it is solved" node).

    for row in lp.how_solved(study, f_max=2000.0):
        print(f"{row['name']:>12}  {row['value']}")

Each row: {"name", "value"}; `f_max` (a response's top frequency, a modes study's band top) makes the rows say whether
each modal basis reaches it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from loudpy.errors import ModelError

if TYPE_CHECKING:
    from loudpy.study.base import Study
    from loudpy.study.frequency import PerWavelength


def how_solved(study: Study, f_max: float | None = None, remesh: PerWavelength | None = None) -> list[dict]:
    """The rows of how `study` (lp.Modes, lp.FrequencyResponse, lp.Transient; on a 2D model or a 3D scene) is solved
    (module docstring); remesh: the lp.PerWavelength rule its solve() is given (a 2D model's air meshed per band)."""
    rows: list[dict] = []

    def add(name: str, value: str) -> None:
        rows.append({"name": name, "value": value})

    kind = type(study).__name__
    if getattr(study, "is_scene", False):
        _scene(study, kind, f_max, add)
    else:
        _model(study, kind, add, remesh)
    return rows


# ── a 2D axisymmetric model ─────────────────────────────────────────────────────────────────────────────────────
def _names(items) -> str:
    return ", ".join(getattr(it, "name", "?") for it in items) or "none"


def _model(study, kind: str, add, remesh=None) -> None:
    import loudpy as lp
    m = study.model
    order = getattr(m, "mesh_order", 2)
    solids = [r for r in m.regions if isinstance(r, lp.Solid)]
    airs = [r for r in m.regions if isinstance(r, lp.Air)]
    pmls = [r for r in m.regions if isinstance(r, lp.PML)]
    rad = [b for b in m.boundaries if isinstance(b, lp.Radiation)]
    fsi = [b for b in m.boundaries if isinstance(b, lp.FluidStructure)]
    coils = [b for b in m.boundaries if isinstance(b, lp.Coil)]
    held = [b for b in m.boundaries if isinstance(b, lp.Clamped)]
    add("geometry", "axisymmetric (r, z): each field a Fourier series in the angle θ, one order m at a time")
    if solids:
        add("structure", f"displacement (u_r, u_θ, u_z), P{order} triangles — solids {_names(solids)}; held at "
                         f"{_names(held)}")
    if airs:
        add("air", f"pressure p, P{order} triangles — {_names(airs)}")
    if pmls:
        add("air's bound", f"perfectly matched layers {_names(pmls)} (complex stretching of r, z)")
    if airs and remesh is not None:
        bands = list(getattr(remesh, "bands", []) or [])
        how = f"{len(bands)} bands from {', '.join(f'{b:g}' for b in bands[:4])}{' …' if len(bands) > 4 else ''} Hz" \
            if bands else f"a new mesh every {remesh.every} frequencies" if getattr(remesh, "every", None) else "bands"
        add("air meshes", f"one per frequency band ({how}): {remesh.air_elements:g} elements per wavelength at each "
                          f"band's top" + (f", the PML {remesh.pml_thickness:g} λ thick" if pmls else "")
                          + "; the structure's mesh kept")
    if rad:
        add("air's bound", f"exact radiation condition (Dirichlet-to-Neumann) on {_names(rad)}: a rational "
                           "approximation in s = jω, its auxiliary unknowns added to the system")
    if fsi:
        add("coupling", f"fluid–structure on {_names(fsi)}: the air's pressure loads the structure and the structure's "
                        "normal velocity drives the air, in one system")
    if coils:
        add("coil", f"the coil force acts on {_names(coils)} (axial, spread over it)")
    if kind == "Modes":
        physics = getattr(study, "physics", "structure")
        what = {"structure": "the structure in vacuo, every Fourier order asked (orders=)",
                "acoustic": "the air in a rigid enclosure (m = 0)",
                "coupled": "the structure and the air together (m = 0; with the radiation condition: a quadratic "
                           "eigenproblem in s)"}.get(physics, physics)
        add("study", f"eigenmodes of {what}: shift-and-invert Lanczos, several shifts across [f_min, f_max]")
    elif kind == "FrequencyResponse":
        coupled = getattr(study, "coupled", False)
        add("study", "one linear system per frequency (" + ("structure and air" if coupled else "the structure")
                     + "), sparse direct LU, the factorization reused where the matrix pattern stays")
        add("drive", _drive_path(study.drive))
    elif kind == "Transient":
        add("study", f"time stepping of the structure alone (generalized-α, ρ∞ = {getattr(study, 'rho_inf', 0.8):g}, "
                     "Newton–Raphson for the geometric nonlinearity); the model's air is not part of it")
        add("drive", _drive_path(getattr(study, "drive", None)))


def _drive_path(drive) -> str:
    """How a drive reaches the coil, in words."""
    from loudpy.circuit import Circuit
    from loudpy.model.drives import Force, Voltage
    if isinstance(drive, dict):
        return "; ".join(f"{k}: {_drive_path(v)}" for k, v in drive.items())
    if isinstance(drive, Circuit):
        return ("each coil solved once for a unit force (its unit response); the circuit (modified nodal analysis: "
                "amplifier, filters, R L C, the coils with their motors) then solved with the coils' mobility — the "
                "coupled answer exactly; Results.redrive changes it afterwards")
    if isinstance(drive, Voltage):
        motor = type(drive.model).__name__ if drive.model is not None else "no motor"
        return (f"a voltage {abs(complex(drive.amplitude)):.3g} V on the coil, its motor {motor}: the unit response "
                f"to a force, then the coil current from (Z_e + Bl²·Y) I = U, the force Bl·I")
    if isinstance(drive, Force):
        return "a force on the coil: its amplitude times the unit response"
    return "none"


# ── a 3D scene ──────────────────────────────────────────────────────────────────────────────────────────────────
def _scene(study, kind: str, f_max, add) -> None:
    from loudpy.scene.scene import AIR_TABLE, CONFIGURATION_AIRS
    s = study.model
    try:
        config = s.configuration
    except Exception as e:                                           # noqa: BLE001  (not configured: say so)
        raise ModelError(f"how_solved: {e}") from None
    if kind == "Modes" and getattr(study, "physics", "") == "walls":
        w = s._walls
        add("study", f"in-vacuo modes of the elastic walls: shells (MITC3) on the inner faces, {w.fixed}; up to "
                     f"{s.walls_f_max():g} Hz")
        return
    inside, outside = CONFIGURATION_AIRS[config]
    add("air", f"{config}: {AIR_TABLE[(inside, outside)][1]}")
    for b in s.modal_bases():
        reach = "" if f_max is None else ("  — reaches the top" if b["cut_off"] >= 1.5 * f_max else
                                          "  — near the top: few modes above it" if b["cut_off"] >= f_max else
                                          "  — BELOW the top: refused")
        what = {"driver": "in-vacuo modes from its 2D model, revolved (each order m ≥ 1 with its cos and sin "
                          "families) on its wet faces",
                "cavity": "rigid-wall modes of the inside air (P2 tetrahedra), with the static correction",
                "walls": "shell modes of the walls (MITC3), each face moving with its shell",
                "room": "rigid-wall modes of the room's air, its walls absorbing"}.get(b["kind"], b["kind"])
        add(b["name"], f"{what}; up to {b['cut_off']:.0f} Hz{reach}")
    opn = s._open
    if opn is not None:
        bound = "a sphere (free space)" if opn.shape == "sphere" else \
            "a hemisphere on the rigid ground" + (" (an infinite baffle)" if opn.baffle == "infinite" else "")
        cond = "the exact radiation condition (DtN: spherical harmonics up to ⌈kR⌉ + 10)" \
            if opn.truncation == "dtn" else "the local absorbing condition ∂p/∂r = −(ik + 1/R) p"
        bands = ", ".join(f"{lo:g}–{hi:g} Hz (h ≤ {opn.element_size(hi, s.c) * 1e3:.0f} mm)" for lo, hi in opn.bands)
        add("outside air" if opn.kind == "exterior" else "one air",
            f"pressure p, P2 tetrahedra, one mesh per band: {bands}; bounded by {bound} with {cond}")
    if s._sizes:
        add("sizes on parts", "; ".join(f"{k}: {v.size:g} m" for k, v in s._sizes.items()))
    if kind == "Modes":
        add("study", "coupled modes of the drivers and the cavity: an eigenproblem of the modal system (the cavity "
                     "modes and the drivers' modes coupled through the wet faces)")
        return
    solver = {"cavity": "a small dense modal system per frequency (drivers' and cavity's modal coordinates)",
              "cavity+exterior": "per frequency: the modal coordinates eliminated exactly, GMRES on the FE air "
                                 "(LU-preconditioned, refactored by chunks of frequency)",
              "merged": "per frequency: the drivers' modal coordinates eliminated exactly, GMRES on the one FE air "
                        "(LU-preconditioned, refactored by chunks of frequency)",
              "cavity+room": "a modal system per frequency: the drivers', the cavity's and the room's modes, the "
                             "room's walls absorbing",
              "room": "a modal system per frequency: the drivers and the one air's modes"}[config]
    add("study", solver)
    add("drive", _drive_path(study.drive))


__all__ = ["how_solved"]
