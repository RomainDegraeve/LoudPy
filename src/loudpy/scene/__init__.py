"""
loudpy.scene — 3D scenes: axisymmetric drivers (from their modes) placed in a cabinet, with the air.

  Driver, Profile      a driver from an eigen result file + its wet profiles; Driver.place(...)
  Scene, Cabinet       cabinet builder + placed drivers; cavity(), exterior(), merged(); mesh();
                       ready-made: Scene.sealed_box(...), Scene.vented_box(...)
  Mount                a driver on a panel of a Box: where, tilted, flush / surface / recessed / rear
  cabinets             lp.cabinets.Box (parametric), lp.cabinets.Step (your CAD file), Port, Brace
  rooms, Absorption    lp.rooms.Box / Step: a closed room around the cabinet (Scene.room), its walls' absorption

Solve with lp.FrequencyResponse(scene, drive=...) (lp.Modes(scene) for drivers + cavity modes).
"""
from loudpy.scene import cabinets, rooms
from loudpy.scene.driver import Driver, PlacedDriver, Profile
from loudpy.scene.mount import Mount
from loudpy.scene.rooms import Absorption
from loudpy.scene.scene import Cabinet, Scene

from loudpy import hooks as _hooks

_hooks.register("scene", Scene)                                      # (lp.Model(cabinet, dim=3): the model layer)

__all__ = ["Driver", "PlacedDriver", "Profile", "Mount", "Scene", "Cabinet", "cabinets", "rooms", "Absorption"]
