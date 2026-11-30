# 01 — the woofer's modes

The HPNEW woofer alone (`geometries/hpnew/HPNEW-driver.geo`), its rims clamped, in vacuo: its modes of azimuthal
orders m = 0 … 3 up to 12 kHz. Every part has three elements across its thickness (`mesh_size=None`): 18 100 nodes,
the mesh the coupled examples reuse (only their air is remeshed).

    python3 examples/01_driver_modes/run.py          about 3 min

| order | modes to 12 kHz | first |
|---|---|---|
| m = 0 | 61 | 114.9 Hz — the piston mode (the resonance in vacuo), then the cone's break-up |
| m = 1 | 79 | 170.9 Hz — rocking |
| m = 2 | 74 | 310.0 Hz |
| m = 3 | 71 | 528.6 Hz |

The modes file (`results/01_driver_modes/modes_<stamp>.h5`) is the woofer of examples 05 and 06 (`lp.Driver.from_modes`).
Plots: the mode shapes (deformed, with arrows), the axial displacement along the cone; exports: that displacement
(CSV), the mode shapes (VTU).
