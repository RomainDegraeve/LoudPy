# 04 — the 25 mm dome tweeter

The tweeter drawn by `geometries/make_tweeter.py`: a coated fabric dome and half-roll surround in one piece (0.15 mm),
its flange on the baffle, the coil former glued under the dome's edge, the coil.

- **modes** in vacuo, orders m = 0 … 3, 200 Hz – 25 kHz: the piston mode at 620 Hz, the dome's break-up from about
  7 kHz (11–12 modes per order); what examples 05 and 06 use;
- **in an infinite baffle**, 2.83 V through its motor (Re 6 Ω, Bl 3 T·m), 200 Hz – 20 kHz: `lp.InBaffle` with exact
  radiation arcs at 0.1 m, the air remeshed in four bands.

    python3 examples/04_tweeter/run.py          about 2 min

SPL at 1 m: 82.2 dB at 1 kHz, 81.4 dB at 5 kHz — about 2 dB more than the woofer (the crossover pads it by 2 dB).
Plots: the mode shapes, SPL on the axis at 8 cm, the impedance, the directivity map, the pressure field at 10 kHz,
the dome and air at 15 kHz; exports: SPL (CSV), the mode shapes (VTU), `spl_at_1m.csv`.
