// The HPNEW driver alone, in its axisymmetric section (r, z) [m]: the moving parts and their glue joints, as
// closed groups of curves (each a domain), and the curves the model refers to. No baffle, air or absorbing
// layer: lp.InBaffle draws them (examples/03_driver_in_baffle); the structure alone is the in-vacuo model.
// Made from HPNEW-Sketch.geo (examples/geometries/make_driver_geo.py); HPNEW-driver.step: the same parts as
// faces, for CAD tools.
SetFactory("OpenCASCADE");
Merge "HPNEW-driver.brep";

// --- parts ---
Physical Curve("cone", 1) = {14, 15, 19, 20, 21, 22, 23, 24, 103, 104, 105};
Physical Curve("dustcap", 2) = {9, 10, 11, 12, 13, 105};
Physical Curve("surround", 3) = {1, 2, 3, 4, 5, 6, 7, 8, 103};
Physical Curve("former", 4) = {16, 17, 18, 19, 28, 106, 107, 108, 109, 110};
Physical Curve("coil", 5) = {25, 26, 27, 28};
Physical Curve("glue_1", 6) = {66, 102, 109, 111};
Physical Curve("spider", 7) = {
  29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
  45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
  61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76,
  77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92,
  93, 94, 95, 96, 97, 98, 99, 108, 111, 112, 113, 114
};
Physical Curve("glue_2", 8) = {100, 101, 114};

// --- curves: the axis, the clamped rims, the coil (driven), the faces wetted at the front and the rear ---
Physical Curve("axis", 9) = {10};
Physical Curve("spider_rim", 10) = {100};
Physical Curve("surround_rim", 11) = {6};
Physical Curve("coil_drive", 12) = {28};
Physical Curve("wet_front", 13) = {1, 2, 3, 4, 5, 11, 12, 13, 104};
Physical Curve("wet_rear", 14) = {
  7, 8, 9, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27,
  29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
  45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
  61, 62, 63, 64, 65, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,
  78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93,
  94, 95, 96, 97, 98, 99, 101, 102, 106, 107, 110, 112, 113
};
