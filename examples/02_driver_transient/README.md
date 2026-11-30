# 02 — the woofer's transient response

The model of example 01 driven by a tone burst of force on the coil — 5 cycles of 600 Hz in a Hann window, 2 N peak
— then left ringing: 30 ms at 48 kHz (1 440 steps), integrated in time (`lp.Transient`, generalised-α with Newton
iterations). The dustcap's centre is recorded at every step (a probe), the whole structure every 4 steps.

    python3 examples/02_driver_transient/run.py          about 4.5 min

The burst drives the dustcap to ±12 µm; after it the motion rings down at about 700 Hz (period 1.4 ms: the energy
left in the modes the burst excited), losing half its amplitude in about 10 ms. Plots: displacement and velocity of the dustcap
against time, its spectrum, the deformed structure and its acceleration (arrows) at 6 ms; exports: the dustcap's
displacement (CSV), the structure at every stored step (VTU).
