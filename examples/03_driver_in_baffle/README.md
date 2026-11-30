# 03 — the woofer in an infinite baffle: exact radiation (DtN) and PML

The woofer driven by 2.83 V through its motor (Re 8 Ω, Bl 7 T·m), 20 Hz – 20 kHz (181 frequencies), in an infinite
baffle. The woofer's file holds the driver alone; **loudpy draws the rest** (`lp.InBaffle`): the 1 mm baffle under the
surround's flange, the air in front of it and behind it, closed by

- `dtn`: two half circles of 0.25 m with the exact non-reflecting condition (`lp.Radiation`);
- `pml`: two 0.25 m squares whose outer sides grow a PML, a quarter wavelength thick at each band's start.

The air is remeshed in six bands (`lp.PerWavelength`, 6 elements per wavelength at each band's top); the parts keep
their mesh (three elements across each).

    python3 examples/03_driver_in_baffle/run.py          about 6 min (both)

**Result**: the two agree on the axis at 20 cm to a median of 0.00 dB and at most 0.24 dB (3.7 kHz) over the whole
band (`dtn_vs_pml.pdf`). SPL at 1 m (far field, `res.far_field`): 78.1 dB at 1 kHz, the break-up peak at 2.1 kHz.

Plots: SPL on the axis (both), the pressure field at 2 kHz (both: the PML layers show), the electrical impedance,
the directivity (polar at 5 kHz, map), the cone and air at 3 kHz, the dustcap's velocity; exports: SPL on the axis
(CSV), the field at 2 kHz (VTU), `dtn_vs_pml.csv`, `spl_at_1m.csv` (for example 05).
