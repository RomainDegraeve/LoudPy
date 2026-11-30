# Geometries of the examples

Every file here is made by the script next to it (run it again after changing a dimension):

| Folder | Files | Made by | What |
|---|---|---|---|
| `hpnew/` | `HPNEW-driver.geo` + `.brep`, `HPNEW-driver.step` | `make_driver_geo.py` (from the original sketch) | the HPNEW woofer alone in its axisymmetric section: cone, dustcap, surround, spider, former, coil, glue joints; the named curves (axis, rims, coil, wetted faces). No baffle, air or absorbing layer: `lp.InBaffle` draws them |
| `tweeter/` | `dome25.geo` + `.brep`, `dome25.step` | `make_tweeter.py` | the 25 mm dome tweeter: dome and half-roll surround (coated fabric, 0.15 mm), coil former, coil, glue bead |
| `cabinets/` | `two_way_labyrinth.step` | `make_labyrinth.py` | the two-way cabinet as built (solids): 20 × 46 × 26 cm, 15 mm walls with rounded edges, the woofer's line folded by two boards to a slot in the back, the tweeter's sealed 0.3 L chamber, the solid filling the slot (the mouth's air) |
| `rooms/` | `l_room.step` | `make_room.py` | a small L-shaped room (3.6 × 3.0 m, a 1.2 × 1.0 m corner taken out) under a ceiling sloping from 2.3 to 2.9 m: 24.7 m³, drawn z up |

The `.geo` files are what loudpy reads (named groups); the `.step` files hold the same faces or solids for CAD
tools. The STEP files of the cabinet and the room are read by `lp.cabinets.Step` and `lp.rooms.Step`; the room is
drawn with its height along z, so the examples read it with `rotate=(-90, 0, 0)`.

    python3 examples/geometries/make_tweeter.py
    python3 examples/geometries/make_labyrinth.py
    python3 examples/geometries/make_room.py

(`make_driver_geo.py` needs the original sketch `HPNEW-Sketch.geo` and is kept as the record of how the woofer's
files were made.)
