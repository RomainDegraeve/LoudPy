"""
Boundaries: conditions on curve groups of the geometry. Names only select the groups; everything
physical is a parameter or comes from the mesh.

    lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim"))             both displacement components blocked (default)
    lp.Clamped("axis", dofs="r")    the radial component only
    lp.Coil("coil_drive")                        where the drive acts (axial by default)
    lp.FluidStructure("wet_front")     structure ↔ air coupling (normal from the mesh)
    lp.Radiation("dtn_boundary")                       exact non-reflecting (DtN) arc
    lp.FluidStructure("cone_front", on=lp.Interface("cone", "air_front"))

`on` selects the edges (loudpy.geometry.selectors), evaluated on the mesh: lp.Interface, lp.BoundaryOf,
lp.Box, lp.Near, lp.Group and their combinations. By default the name is the label that selects named
curve groups (rules of loudpy.geometry.naming). The name is the label of the boundary in the results.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loudpy.errors import ModelError
from loudpy.geometry.selectors import Combinable, Selector, as_selector
from loudpy.model.facts import Facts, Fit, register

COMPONENTS = {"r": (0,), "z": (1,), "rz": (0, 1)}       # displacement components (0 = r, 1 = z)


def _check_components(owner, value) -> None:
    if value not in COMPONENTS:
        raise ModelError(f"{owner}: components must be one of {sorted(COMPONENTS)}, got {value!r}")


@dataclass
class Boundary(Combinable):
    """Base of the boundary items (lp.Clamped, lp.Coil, lp.FluidStructure, lp.Radiation): a name and the
    selector of its edges (on=…, default: the name as a label)."""
    name: str
    on: Selector | str | None = field(default=None, kw_only=True)      # default: Group(name)
    facts = Facts(selects="curves", table=False)                         # (loudpy.model.facts)

    @property
    def selector(self) -> Selector:
        """What the boundary covers: `on`, or its name as a label."""
        return as_selector(self.name if self.on is None else self.on)


@dataclass
class Clamped(Boundary):
    """Fixed displacement on the selected curves: dofs "rz" (default, fully clamped), "r" or "z"."""
    dofs: str = "rz"
    facts = Facts(selects="curves", physics="structure", role="held", key="dofs", fits=(
        Fit("solid|-", "a free edge of the structure: clamped where it is held"),
        Fit("solid|axis", "the symmetry axis: no radial displacement there", params={"dofs": "r"})))

    def __post_init__(self):
        _check_components(f"Clamped({self.name!r}).dofs", self.dofs)


@dataclass
class Coil(Boundary):
    """Where the drive's force acts (lp.Force, lp.Voltage or an lp.Circuit), along `direction`: "z" (axial, default)
    or "r". The coil's motor (its blocked impedance and force factor) is the drive's: lp.Voltage(U, motor=…) or the
    circuit's Coil(…, model=…) — defined there only."""
    direction: str = "z"
    motor: Any = field(default=None, repr=False)        # (moved to the drive: refused, saying where)
    facts = Facts(selects="curves", physics="coupling", role="drive", key="direction", fits=(  # circuit ↔ structure
        Fit("solid|solid", "where the drive acts (the coil's edge)", usual=False),
        Fit("solid|-", "where the drive acts (the coil's edge)", usual=False)))

    def __post_init__(self):
        if self.direction not in ("r", "z"):
            raise ModelError(f"Coil({self.name!r}).direction: 'z' (axial) or 'r' (radial), got {self.direction!r} "
                             f"(a coil's force acts along one direction)")
        if self.motor is not None:
            raise ModelError(MOTOR_MOVED.format(where=f"lp.Coil({self.name!r})"))


MOTOR_MOVED = ("{where}: motor= moved — a coil's motor is defined where it is driven, once: lp.Voltage(U, motor=…) "
               "(or Re=, Bl=, Le=), or the circuit's Coil(…, model=…); the coil boundary says where the force acts")


@dataclass
class FluidStructure(Boundary):
    """Fluid–structure interface between a Solid and an Air; the normal is the outward normal of the air
    (computed from the mesh, on each edge)."""
    facts = Facts(selects="curves", physics="coupling", role="coupling",
                  fits=(Fit("solid|air", "between the structure and the air: a fluid–structure interface"),))


@dataclass
class Radiation(Boundary):
    """Exact radiation (Dirichlet-to-Neumann) condition on a spherical boundary of the air."""
    facts = Facts(selects="curves", physics="air", role="absorbing",
                  fits=(Fit("air|-", "an outer arc of the air: exact radiation on it", shape="arc"),))


@dataclass
class Selection(Boundary):
    """A named set of curves kept with the results — a place for plots and exports (lp.On(name)) — that adds no
    physics: commercial FE software's named selections. (A fluid–structure item is a coupling: in a model without air
    it couples nothing; name the curves with lp.Selection instead.)
        model.add(lp.Selection("wet_front"))                       # the front face, for its plots
        res.displacement(at=lp.On("wet_front", reduce="mean"))"""
    facts = Facts(selects="curves", role="selection", table=False)


for _cls in (Clamped, Coil, FluidStructure, Radiation, Selection):
    register(_cls)
