# 19 — A speaker in a listening room

The vented box of examples 10–13 (the HPNEW driver, modes of `02_azimuthal_modes`) standing on the floor of a
5 × 2.6 × 4 m room, 0.5 m from its back wall. The inside of the box, its port and the room are one air, solved by the
room's modes (computed once, to 300 Hz); the walls absorb: a carpet on the floor and curtains at the back (α per
octave band), plaster elsewhere. The response at a seat 2.5 m in front at ear height, and a map of the room at ear
height. The same box in the bare room (every wall α 0.03) reuses the room's modes: only the absorption changes.

```
run.py                          the scene; python3 run.py meshes the room, solves the treated and the bare room
                                (20 – 200 Hz, 1 Hz steps) and draws PLOTS (Results/Figures/kept, Results/Files/exports)
19_room_listening.loudpy.json   the same simulation for the interface (python -m loudpy.ui on this folder)
```

```python
room = lp.rooms.Box(5.0, 2.6, 4.0, at=CORNER, walls={
    "default": lp.Absorption(0.05),                                  # plaster
    "floor": lp.Absorption({125: 0.08, 250: 0.24, 500: 0.57}),      # carpet
    "back": lp.Absorption({125: 0.07, 250: 0.31, 500: 0.49})})      # curtains
scene = lp.Scene(VENTED, [driver().place("main", at=(X0, Y0))]).room(room, f_max=200)
```

Timing (M2, 8 GB): the room's mesh (60 k nodes) and its 201 modes about a minute, each sweep of 181 frequencies
20 – 30 s; the whole run about a minute. Above about 2–3 × the room's Schroeder frequency the room is a diffuse
field: modes are the method for its low end (here to 200 Hz).
