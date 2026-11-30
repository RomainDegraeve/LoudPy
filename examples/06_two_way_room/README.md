# 06 — the two-way speaker in a small room

The speaker of 05 in an L-shaped room under a sloped ceiling (`geometries/rooms/l_room.step`, drawn by
`geometries/make_room.py` as an architect would: z up). Needs 01 and 04.

- `lp.rooms.Step(…, rotate=(-90, 0, 0), translate=…)`: the file stood up (its height along y) and moved so that the
  speaker stands 0.5 m from the back wall and 0.9 m from the left one, on a 60 cm stand (left out);
- walls by face index (`ROOM.faces()`): plaster (α 0.05), a carpet on the floor and curtains behind the seat (α per
  octave band), the sloped ceiling α 0.1;
- one air (`scene.room`): the room's rigid-wall modes to 1.25 × 400 Hz with the walls' admittance on them; the
  cabinet's line, its mouth and the tweeter's sealed chamber are part of that air; P2 elements of 0.2 m in the room,
  4 mm on the woofer and 1.2 mm on the tweeter held over 5 mm: 79 000 nodes, 407 modes;
- driven by the crossover of 05 (2.83 V), 20 – 400 Hz every 2 Hz.

    python3 examples/06_two_way_room/run.py            about 4 min (the modes 2 min, computed once and kept)
    python3 examples/06_two_way_room/run.py --smoke    five frequencies

**Result** (`spl_at_the_seat`, 1.9 m in front at ear height): the room's modes rule the response — the line and the
first modes give 100–105 dB around 60 Hz, then peaks and dips of ±10 dB up to 200 Hz and a 40 dB deep null at 255 Hz
where the seat sits on a pressure node; the maps at ear height (63 and 200 Hz) show the standing waves across the L.

Plots: SPL at the seat, the SPL maps at ear height at 63 and 200 Hz, the instant pressure at 120 Hz; exports: SPL at
the seat (CSV), the 63 Hz map (CSV).
