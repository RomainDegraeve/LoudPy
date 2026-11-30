# 05 — a two-way labyrinth speaker in free space

The woofer of 01 on a folded line, the tweeter of 04 on its own sealed chamber, in one cabinet drawn as built
(`geometries/cabinets/two_way_labyrinth.step`, by `geometries/make_labyrinth.py`): 20 × 46 × 26 cm, 15 mm walls with
rounded edges, the line folded twice by two boards to a slot in the back panel near the floor (about 0.75 m), the
tweeter's 0.3 L chamber at the top. Needs 01, 03 and 04.

- `lp.cabinets.Step(…, openings=[point in the mouth], inner=[point in the line, point in the chamber])`: two inside
  airs, the sealed chamber a closed volume of its own;
- both drivers mounted flush on the front panel (`lp.Mount`, the panel opened for them); the tweeter's faces meshed
  at 1.2 mm (`Driver.from_modes(mesh_size=)`: its 2 mm roll), the woofer's at 4 mm;
- one air (`scene.merged(shape="sphere")`): the line, its mouth, the free air around, inside a sphere of 0.33 m with
  the exact radiation condition;
- driven by an active crossover (`speaker.crossover()`: 2.83 V, Linkwitz–Riley 4th order at 2 kHz, the tweeter
  padded by 2 dB).

    python3 examples/05_two_way_sphere/run.py            about 7 min
    python3 examples/05_two_way_sphere/run.py --smoke    five frequencies, 3 min

**3D, 20 Hz – 2 kHz** (90 frequencies, three air meshes: 78 000, 78 000 and 98 000 nodes, 2.6 GB): the line's
peak at 66 Hz, its notches near 200 and 300 Hz, a flat 78–82 dB to 2 kHz (`spl_at_1m`); the side view at 300 Hz
(`spl_map_vertical_plane`) shows the pressure building up along the line and the quiet tweeter chamber (the
crossover keeps the tweeter out at 300 Hz).

**Full band, 20 Hz – 20 kHz** (`two_way_full_band.pdf`): the two drivers' baffled responses (03, 04) through the
same crossover, added on the axis at 1 m — the cabinet left out, the drivers on one plane. The sum is within about
±4 dB from 150 Hz to 7 kHz; the woofer's break-up at 2.1 kHz leaves a dip just above the crossover.

Why the 3D stops at 2 kHz: the air mesh grows as f³ and its direct factorisation is what fills the memory; most
nodes here are the fine mesh on and inside the cabinet, so 3 kHz would need about 4–5 GB and 10 kHz (27 times
the 3 kHz elements in the open air) is far beyond 8 GB.

Plots: SPL at 1 m on the axis and 30° aside, the polar directivity at 1 kHz, the side-view SPL map and the pressure
field at 300 Hz, the full-band estimate; exports: SPL at 1 m (CSV), the field at 300 Hz (VTU), the full band (CSV).
