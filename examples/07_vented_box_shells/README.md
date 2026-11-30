# 07 — a vented box with elastic walls (shells), in free space

The woofer of 01 in a small vented box whose walls are shells, the same box with rigid walls for comparison. Needs 01.

- `lp.cabinets.Box(0.16, 0.26, 0.18, wall=0.009, bottom=0.009, ports=[lp.cabinets.Port(…)])`: 7.5 L inside, a round
  port under the woofer (40 mm bore, 100 mm long, a 3 mm rigid tube), tuned near 62 Hz (`Port.tuning`); the woofer
  mounted flush on the front (`lp.Mount("front", at=(0, 0.045))`);
- `scene.walls("MDF", thickness=0.009, panels={"back": lp.cabinets.Panel("Plywood", 0.006)}, f_max=2000)`: a shell
  (MITC3) on every wet face of the walls, each panel's edges clamped, the walls' in-vacuo modes up to 2 kHz; each
  wall face moves with its shell, inside and out;
- one air (`scene.merged(shape="sphere")`): the inside, the port, the free air around, closed by a sphere of 0.244 m
  with the exact radiation condition — the only configuration where the port is open (with `cavity()` it is closed);
- 2.83 V on the woofer's motor (`lp.Voltage`), 80 frequencies from 20 Hz to 1 kHz.

    python3 examples/07_vented_box_shells/run.py            about 7 min, 1.6 GB
    python3 examples/07_vented_box_shells/run.py --smoke    five frequencies

**Wall modes** (in vacuo, edges clamped; `wall_modes.csv`): the two side panels first, 829 Hz (the same mode on each),
the plywood back 948 Hz, top and bottom 1228 Hz, the sides' second mode 1311 Hz, the back's 1391 Hz; damping ratios
1–3 % (the materials' Rayleigh damping). The front, held at its edges and around the woofer's cut-out and the port,
has no mode below 2 kHz: it stays still.

**Response** (46 700 air nodes, 80 frequencies, 3.1 min with the walls, 2.0 min without): the port's peak at 59 Hz
(86 dB at 1 m for 2.83 V; the Helmholtz estimate says 62 Hz — the air has no viscous losses, so the peak is sharp).
Elastic and rigid walls agree within 0.6 dB below 200 Hz (0.4 dB less at the port's peak) and within 0.04 dB from 200
to 600 Hz; above, the panels take over: at 906 Hz, between the sides' mode and the back's, the walls move
6 dB more air than the woofer and the SPL on the axis drops by 3.7 dB (76.8 against 80.5 dB) —
`walls_at_their_loudest.png` shows a side panel bulging.

Plots: `spl_rigid_vs_elastic.pdf` (SPL at 1 m on the woofer's axis, the wall modes as grey lines),
`walls_volume_velocity.pdf` (each panel's volume velocity against the woofer's), `walls_at_their_loudest.png` (the
walls' normal displacement where they move the most air), `spl_at_1m`, `impedance` (Bode), `spl_map_side_view` and
`pressure_field_cut` at 300 Hz; exports: the SPL of both (CSV), the volume velocities (CSV), the wall modes (CSV).
