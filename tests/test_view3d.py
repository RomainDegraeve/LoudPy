"""
How a 3D field is shown (loudpy.plot.view3d.shown_3d): a cut-away, slices, the inner surfaces (the cabinet's and the
drivers' faces), the outer skin; the model's edges drawn on it.
"""
import numpy as np
import pytest


def test_how_a_3d_field_is_shown():
    """loudpy.plot.view3d.shown_3d: a box of air around a cube (the cabinet): slices are planes, "surfaces" the
    cube's faces only (not the outer bound), the model's edges the cube's twelve edges; a cut needs its plane."""
    import pyvista as pv

    from loudpy.errors import ResultsError
    from loudpy.plot.view3d import inner_surface, shown_3d, slice_planes
    outer = pv.Box(bounds=(-1, 1, -1, 1, -1, 1)).triangulate()
    cube = pv.Box(bounds=(-0.2, 0.2, -0.2, 0.2, -0.2, 0.2)).triangulate()
    grid = (outer + cube).delaunay_3d()                                # (a filled volume with both surfaces)
    grid = grid.extract_cells(np.flatnonzero(np.max(np.abs(grid.cell_centers().points), axis=1) > 0.2))
    grid.point_data["v"] = np.linalg.norm(grid.points, axis=1)
    inner = inner_surface(grid)
    assert np.allclose(np.abs(np.asarray(inner.bounds)), 0.2, atol=1e-9)
    shown, lines = shown_3d(grid, "slices", slices=slice_planes(grid, x=0.5))
    assert np.allclose(shown.points[:, 0], 0.5) and np.allclose(np.abs(np.asarray(lines.bounds)), 0.2, atol=1e-9)
    assert shown_3d(grid, "surfaces")[0].n_cells == inner.n_cells
    with pytest.raises(ResultsError, match="takes a plane"):
        shown_3d(grid, "cut")
