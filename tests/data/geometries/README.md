# Test geometries (frozen)

Copies of the example geometries as they were when the committed meshes (`../meshes`) and the regression
references (`../../reference`) were made, with the original group names (`submeca_membranne`,
`interface_constrained_rz_1`, …). The tests use these, never the examples' geometries, so renaming or editing
an example cannot change a test input. The examples' copies (`examples/Geometries`) use readable names.

`Loudspeaker/HPNEW-driver.geo` (+ `.brep`): the driver alone (no baffle, air or absorbing layer drawn), with readable
names (`cone`, `glue_1`, `wet_front` …), as `examples/geometries/hpnew/` has it; lp.InBaffle draws the air around it
(tests/test_in_baffle.py).
