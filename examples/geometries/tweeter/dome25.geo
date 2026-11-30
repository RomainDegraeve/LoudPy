// The 25 mm dome tweeter of the examples in its axisymmetric section (r, z) [m]: a coated fabric dome
// and half-roll surround (its flange on the baffle plane z = 0), the coil former, the coil, the glue.
// No baffle, air or absorbing layer: lp.InBaffle draws them. Made by make_tweeter.py (dome25.step: the
// same faces, for CAD tools).
SetFactory("OpenCASCADE");
Merge "dome25.brep";

Physical Surface("dome", 1) = {2};
Physical Surface("surround", 2) = {1};
Physical Surface("former", 3) = {3};
Physical Surface("coil", 4) = {4};
Physical Surface("glue", 5) = {5};

Physical Curve("axis", 10) = {15};
Physical Curve("surround_rim", 11) = {7};
Physical Curve("coil_drive", 12) = {20};
