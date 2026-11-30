# 07 — a vented box with elastic walls (shells), in free space

The woofer of 01 in a small vented box whose walls are shells, the same box with rigid walls for comparison. Needs 01.

- `lp.cabinets.Box(0.16, 0.26, 0.18, wall=0.009, bottom=0.009, ports=[lp.cabinets.Port(…)])`: 7.5 L inside, a round
  port under the woofer (40 mm bore, 100 mm long, a 3 mm rigid tube), tuned near 62 Hz (`Port.tuning`); the woofer
  mounted flush on the front (`lp.Mount("front", at=(0, 0.045))`);
- `scene.walls("MDF", thickness=0.009, panels={"back": lp.cabinets.Panel("Plywood", 0.006)}, f_max=2000)`: a shell
  (MITC3) on every wet face of the walls, the panels joined at their folds (`fixed="joined"`, the default: one folded
  shell held at the box's corners and where the walls end — around the woofer and the port), the walls' in-vacuo
  modes up to 2 kHz; each wall face moves with its shell, inside and out;
- one air (`scene.merged(shape="sphere")`): the inside, the port, the free air around, closed by a sphere of 0.244 m
  with the exact radiation condition — the only configuration where the port is open (with `cavity()` it is closed);
- 2.83 V on the woofer's motor (`lp.Voltage`), 80 frequencies from 20 Hz to 1 kHz.

    python3 examples/07_vented_box_shells/run.py            about 8 min, 1.7 GB
    python3 examples/07_vented_box_shells/run.py --smoke    five frequencies

**Wall modes** (in vacuo, joined; `wall_modes.csv`): 18 below 2 kHz — 566 Hz (the back and both sides together),
620 Hz (the sides), 797 Hz (the plywood back), 855 Hz (top and bottom), 967 Hz …; damping ratios 0.9–1.6 % (the
materials' Rayleigh damping). With every panel clamped instead (`fixed="edges"`, the stiffest bound) the first is
829 Hz: the folds turning is what brings them down.

**Response** (46 700 air nodes, 80 frequencies, 3.5 min with the walls, 2.5 min without): the port's peak at 59 Hz
(86 dB at 1 m for 2.83 V; the Helmholtz estimate says 62 Hz — the air has no viscous losses, so the peak is sharp).
Elastic and rigid walls agree within 0.74 dB below 200 Hz (at the port's peak) and within 0.06 dB from 200 to
500 Hz; above, the panels take over: at 952 Hz the walls move 9.5 dB more air than the woofer, and the SPL on the
axis is 1.1 dB lower (79.5 against 80.6 dB); `walls_at_their_loudest.png` shows where they move.

Plots: `spl_rigid_vs_elastic.pdf` (SPL at 1 m on the woofer's axis, the wall modes as grey lines),
`walls_volume_velocity.pdf` (each panel's volume velocity against the woofer's), `walls_at_their_loudest.png` (the
walls' normal displacement where they move the most air), `spl_at_1m`, `impedance` (Bode), `spl_map_side_view` and
`pressure_field_cut` at 300 Hz; exports: the SPL of both (CSV), the volume velocities (CSV), the wall modes (CSV).
