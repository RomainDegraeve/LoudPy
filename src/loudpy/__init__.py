"""
loudpy — fluid–structure finite elements for loudspeakers.

    import loudpy as lp
    model = lp.Model("speaker.geo")
    model.add(lp.Solid("cone", "Paper"), lp.Clamped("rims", on=lp.Group("surround_rim", "spider_rim")),
              lp.Clamped("axis", dofs="r"), lp.Coil("coil_drive"))
    model.mesh("mesh.msh")

    modes = lp.Modes(model).solve(f_max=5000)
    lp.plot.mode(modes, 0)

Layers (each importable on its own, dependencies point down): loudpy.model, loudpy.geometry,
loudpy.fem, loudpy.physics, loudpy.solvers, loudpy.study, loudpy.scene, loudpy.results, loudpy.plot.
The 3D coupling toolkit (loudpy.physics.modal, loudpy.physics.exterior) is importable from its
modules; it is not part of the top-level namespace. See docs/ (Sphinx) for the user guide and the
API reference.
"""

# ── public API ───────────────────────────────────────────────────────────────
from . import circuit, docpath, errors, exports, progress, schema, signals
from ._log import set_verbosity
from .circuit import Circuit
from .document import Document
from .exports import ExportSpec
from .geometry import BoundaryOf, Box, Frame, Group, Interface, Mesh, Near
from .geometry.air2d import FreeAir, InBaffle
from .geometry.mesh_files import mesh_info
from .model import (
    PML,
    Air,
    Clamped,
    Coil,
    DomainSelection,
    FluidStructure,
    Force,
    Hysteretic,
    Material,
    MaterialLibrary,
    MeshSize,
    Model,
    P,
    Parameters,
    Radiation,
    Rayleigh,
    Selection,
    Solid,
    Undamped,
    Voltage,
    air,
    load_materials,
    materials,
)
from .readiness import readiness, suggest
from .reporting import report
from .results import (
    Arc,
    Data,
    Field,
    FrequencyResults,
    Line,
    ModeResults,
    On,
    Output,
    Plane,
    Point,
    Points,
    Polar,
    Results,
    TimeResults,
    compare,
    load,
    load_data,
    read_reference,
    spl,
)
from .results.exporters import export
from .results.files import NewestResult, result_path
from .results.formats import read as read_table
from .results.table import Table
from .scene import Absorption, Cabinet, Driver, Mount, Profile, Scene, cabinets, rooms
from .study import (
    Adaptive,
    Convergence,
    FrequencyResponse,
    Modes,
    PerWavelength,
    Sweep,
    SweepResults,
    Transient,
    convergence,
)
from .study.describe import how_solved
from .workspace import Workspace

__version__ = "0.2.0"


def __getattr__(name):
    """lp.plot is imported on first use (keeps `import loudpy` free of matplotlib)."""
    if name == "plot":
        import importlib
        return importlib.import_module("loudpy.plot")
    raise AttributeError(f"module 'loudpy' has no attribute {name!r}")


__all__ = [
    # model
    "Model", "MeshSize", "Parameters", "P", "Solid", "Air", "PML", "Clamped", "Coil", "FluidStructure", "Radiation",
    "Selection", "DomainSelection",
    "Rayleigh", "Hysteretic", "Undamped", "Force", "Voltage",
    "Material", "MaterialLibrary", "air", "load_materials", "materials",
    # geometry and selections
    "Frame", "Mesh", "Group", "Box", "Near", "Interface", "BoundaryOf", "mesh_info",
    # studies
    "Modes", "FrequencyResponse", "PerWavelength", "Transient", "Sweep", "SweepResults", "Adaptive", "Convergence",
    "convergence",
    # 3D scenes
    "Driver", "Profile", "Mount", "Scene", "Cabinet", "cabinets", "rooms", "Absorption", "InBaffle", "FreeAir",
    # the electrical side: amplifier, filters, coils
    "Circuit", "circuit",
    # results and evaluation
    "load", "load_data", "spl", "compare", "read_reference", "Output", "Results", "FrequencyResults", "ModeResults", "TimeResults", "Data", "Field",
    "Point", "Points", "Polar", "Arc", "Line", "On", "Plane",
    # messages and errors, lazily imported plotting
    "set_verbosity", "errors", "progress", "schema", "signals", "plot",
    # a whole simulation as plain data, what it still needs
    "Document", "docpath", "readiness", "suggest", "Workspace", "export", "Table", "read_table", "exports",
    "ExportSpec", "result_path", "NewestResult", "how_solved", "report",
]
