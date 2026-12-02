"""
Physics objects: one mesh group (composition, not inheritance) with its physical parameters
and its role (registry.py).

    regions     SolidPart (solid), AirPart (air), PMLPart (pml)
    boundaries  ClampedEdge (clamped), CoilEdge (coil), CouplingEdge (fluid_structure),
                RadiationEdge (radiation)

The mesh group is any object with node_tags, node_coords, a name and its cells (tri for a
region, edges for a boundary); the parts expose them unchanged for the assemblers.

A meshed lp.Model builds its parts with region_part / boundary_part (model.parts).
"""
from __future__ import annotations

import numpy as np

from loudpy.errors import ModelError
from loudpy.geometry.naming import pml_layer


class Part:
    """A physics part: one mesh group with a role (solid, air, pml, clamped, coil, fluid_structure,
    radiation) and the data its contribution needs."""
    role: str = ""

    def __init__(self, group) -> None:
        self.group = group

    @property
    def name(self) -> str:
        """Name of the mesh group."""
        return self.group.name

    @property
    def node_tags(self) -> np.ndarray:
        """Node tags of the group."""
        return self.group.node_tags

    @property
    def node_coords(self) -> np.ndarray:
        """Coordinates of the group's nodes."""
        return self.group.node_coords

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, role={self.role!r}, {len(self.node_tags)} nodes)"


class RegionPart(Part):
    """A part on 2D cells (a domain)."""
    @property
    def tri(self) -> np.ndarray:
        """Cells of the part (node tags)."""
        return self.group.tri


class EdgePart(Part):
    """A part on boundary edges."""
    @property
    def edges(self) -> np.ndarray:
        """Edges of the part (node tags)."""
        return self.group.edges


# ── regions ──────────────────────────────────────────────────────────────────
class SolidPart(RegionPart):
    """Axisymmetric solid: ρ, E, ν; Rayleigh (alpha_ray, beta_ray) and/or hysteretic (eta) damping; rayleigh_fitted_to:
    the loss factor alpha_ray, beta_ray were fitted to (None: given, or the material's own fit)."""
    role = "solid"
    dofs_per_node = 2

    def __init__(self, group, rho, E, nu, alpha_ray=0.0, beta_ray=0.0, eta=0.0,
                 rayleigh_fitted_to: float | None = None) -> None:
        super().__init__(group)
        self.rho, self.E, self.nu = rho, E, nu
        self.alpha_ray, self.beta_ray, self.eta = alpha_ray, beta_ray, eta
        self.rayleigh_fitted_to = rayleigh_fitted_to


class AirPart(RegionPart):
    """Air: ρ, c (the same formulation in every air region: no front / rear sign)."""
    role = "air"
    dofs_per_node = 1

    def __init__(self, group, rho, c) -> None:
        super().__init__(group)
        self.rho, self.c = rho, c


class PMLPart(AirPart):
    """PML layer: absorption strength alpha, profile order n, tuned to f_pml; its geometry in `layer` (a
    PMLLayer stored with the mesh; for meshes written before, read from the name of the surface)."""
    role = "pml"

    def __init__(self, group, rho, c, alpha, n, f_pml, layer=None) -> None:
        super().__init__(group, rho, c)
        self.alpha, self.n = alpha, n
        self.omega_pml = 2 * np.pi * f_pml
        self.layer = layer if layer is not None else pml_layer(self.name)


# ── boundaries ───────────────────────────────────────────────────────────────
class ClampedEdge(EdgePart):
    """Blocked displacement components `direction` (0 = r, 1 = z)."""
    role = "clamped"

    def __init__(self, group, direction) -> None:
        super().__init__(group)
        self.direction = direction


class CoilEdge(EdgePart):
    """Where the drive acts, along the components `direction`."""
    role = "coil"

    def __init__(self, group, direction) -> None:
        super().__init__(group)
        self.direction = direction


class CouplingEdge(EdgePart):
    """
    Fluid–structure coupling. `signs` (one per edge): +1 when the edge normal (dz, −dr) given by its
    node order points out of the adjacent air, −1 otherwise, so that every edge couples with the
    outward normal of the air. Set by the model from the mesh (geometry.topology), never from names.
    """
    role = "fluid_structure"

    def __init__(self, group, signs=None) -> None:
        super().__init__(group)
        self.signs = None if signs is None else np.asarray(signs, float)


class RadiationEdge(EdgePart):
    """Exact non-reflecting (DtN) arc closing an air region."""
    role = "radiation"


class SelectionEdge(EdgePart):
    """Named curves kept with the results (lp.Selection): no physics (no assembler selects its role)."""
    role = "selection"


# ── from the model description ───────────────────────────────────────────────
from loudpy.model.regions import region_parameters  # noqa: E402  (the model layer's: re-exported)


def region_part(region, group, lib, layer=None) -> RegionPart:
    """The part of a region on one mesh group (a PML: with the geometry `layer` of its surface)."""
    from loudpy.model.regions import PML, Solid
    p = region_parameters(region, lib)
    if isinstance(region, Solid):
        return SolidPart(group, **p)
    if isinstance(region, PML):
        return PMLPart(group, **p, layer=layer)
    return AirPart(group, **p)


def boundary_part(boundary, group) -> EdgePart:
    """The part of a boundary on one mesh group (components from the boundary's parameters)."""
    from loudpy.model.boundaries import COMPONENTS, Clamped, Coil, FluidStructure, Radiation, Selection
    if isinstance(boundary, Clamped):
        return ClampedEdge(group, COMPONENTS[boundary.dofs])
    if isinstance(boundary, Coil):
        return CoilEdge(group, COMPONENTS[boundary.direction])
    if isinstance(boundary, FluidStructure):
        return CouplingEdge(group)
    if isinstance(boundary, Radiation):
        return RadiationEdge(group)
    if isinstance(boundary, Selection):
        return SelectionEdge(group)
    raise ModelError(f"unknown boundary {boundary!r}")


def orient_couplings(parts) -> None:
    """Per-edge signs of the fluid–structure edges: the outward normal of the adjacent air (from the mesh)."""
    from loudpy.geometry.topology import EdgeSides
    airs = [p for p in parts if p.role in ("air", "pml")]
    couplings = [p for p in parts if p.role == "fluid_structure"]
    if not airs or not couplings:
        return
    sides = EdgeSides(airs)
    for p in couplings:
        rows = {int(t): i for i, t in enumerate(np.asarray(p.node_tags))}
        xy = np.asarray(p.node_coords)[:, :2]
        try:
            _, p.signs = sides.outward(p.edges, lambda t, xy=xy, rows=rows: xy[rows[int(t)]])
        except Exception as e:  # noqa: BLE001  (said as a ModelError)
            raise ModelError(f"fluid–structure boundary {p.name!r}: every edge must lie on exactly one air "
                             f"region ({e})") from None


from loudpy import hooks as _hooks  # noqa: E402

for _fn in (region_part, boundary_part, orient_couplings):               # (Model._parts: the model layer)
    _hooks.register(_fn.__name__, _fn)
