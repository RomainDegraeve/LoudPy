"""
loudpy.model — what the user declares: geometry, regions, boundaries, materials, damping, drives.
No numerics here.
"""
from loudpy.model.boundaries import Boundary, Clamped, Coil, FluidStructure, Radiation, Selection
from loudpy.model.damping import Hysteretic, Rayleigh, Undamped
from loudpy.model.drives import Force, Voltage
from loudpy.model.materials import Material, MaterialLibrary, air, load_materials, materials
from loudpy.model.mesh_controls import MeshSize
from loudpy.model.parameters import P, Parameters
from loudpy.model.model import Model
from loudpy.model.regions import PML, Air, DomainSelection, Region, Solid

__all__ = [
    "Model", "MeshSize", "Parameters", "P",
    "Solid", "Air", "PML", "Region",
    "Clamped", "Coil", "FluidStructure", "Radiation", "Selection", "DomainSelection", "Boundary",
    "Rayleigh", "Hysteretic", "Undamped",
    "Force", "Voltage",
    "Material", "MaterialLibrary", "air", "load_materials", "materials",
]
