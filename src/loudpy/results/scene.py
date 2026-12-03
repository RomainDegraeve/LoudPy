"""
SceneResults: the frequency response of a 3D scene (lp.FrequencyResponse on an lp.Scene).

Besides the FE pressure field "p" (one block per band mesh, read lazily from the file), it keeps
per frequency the stacked driver modal amplitudes ("q"), the coefficients of the exact DtN
expansion outside the hemisphere ("dtn") and, with cavity modes, the modal pressures
("P_cavity"); the attachments hold the driver modal bases and the cavity modes.

    res.drivers                               names of the drivers
    hp = res.driver("top")                    DriverResponse
    hp.excursion()                            Data: axial displacement of the dust-cap centre over f
    hp.displacement(at=(r, z), theta=0)       Data: (u_r, u_z, u_θ) at a meridian point
    hp.kinetic_energy(by_order=True)          Data over (f, order)
    hp.in_vacuo()                             the same driver and drive without air (DriverResponse)
    hp.surface(f=500)                         deformed 3D surface (pyvista)
    res.pressure(at), res.spl(at)             far field outside the hemisphere (exact DtN expansion),
                                              FE field inside, cavity modes in the cavity
    res.spl(at=lp.Arc(1.0, range(-180, 181, 5), center=c, axis="z", toward="x"))   directivity
    res.cavity_pressure(at)                   pressure in the cavity (cavity modes)
    res.wall_frequencies                      in-vacuo frequencies of the elastic walls (scene.walls)
    res.wall_field(f=200)                     Field: normal displacement of the walls (into the cavity)
    res.wall_mode(n)                          Field: in-vacuo wall mode n
    res.wall_volume_velocity()                Data: volume velocity of the walls into the cavity over f
    res.driver_volume_velocity()              Data: volume velocity of the drivers' rear surfaces into the cavity
"""
from __future__ import annotations

from typing import Any

import numpy as np

from loudpy.errors import ResultsError, SelectionError
from loudpy.results.data import Data
from loudpy.results.results import FrequencyResults
from loudpy.results.selection import Arc, as_selection, shaped


class DriverResponse:
    """One driver of a scene: its modal amplitudes q (n_f, n_modes) over frequency and its modal basis."""

    def __init__(self, name, modes, frame, q, freqs, coil_nodes, force=None, label="") -> None:
        self.name, self.modes, self.frame = name, modes, frame
        self.q, self.frequencies, self.coil_nodes = q, np.asarray(freqs), coil_nodes
        self.force = force                                     # modal force of the drive (or None)
        self.label = label or name

    def __repr__(self) -> str:
        return f"DriverResponse({self.label!r}, {len(self.modes)} modes, {len(self.frequencies)} frequencies)"

    def _data(self, values, coords, q, **meta):
        label = self.label if self.label != self.name else ""                # in-vacuo responses say so
        return Data(values, {"f": self.frequencies, **coords}, q, label, {"driver": self.name, **meta})

    def in_vacuo(self) -> DriverResponse:
        """The same driver under the same drive, without air (in vacuo modal response)."""
        if self.force is None:
            raise ResultsError("these results do not store the drive (re-run the study)")
        w = 2 * np.pi * self.frequencies[:, None]
        wk = 2 * np.pi * self.modes.freq[None, :]
        q0 = self.force[None, :] / (wk ** 2 + 2j * self.modes.zeta[None, :] * wk * w - w ** 2)
        return DriverResponse(self.name, self.modes, self.frame, q0, self.frequencies, self.coil_nodes, self.force,
                              f"{self.label} (in vacuo)")

    def kinetic_energy(self, by_order: bool = False) -> Data:
        """Kinetic energy ½ω²|q|² over frequency (mass-normalised modes) [J]; by_order: per azimuthal order m."""
        w2 = (2 * np.pi * self.frequencies) ** 2
        if not by_order:
            return self._data(0.5 * w2 * np.sum(np.abs(self.q) ** 2, axis=1), {}, "energy")
        orders = np.unique(self.modes.m)
        E = np.column_stack([0.5 * w2 * np.sum(np.abs(self.q[:, self.modes.m == m]) ** 2, axis=1) for m in orders])
        return self._data(E, {"order": orders}, "energy")

    def node(self, at=None) -> int:
        """Meridian node nearest `at` (r, z); default: on the axis at the top (dust-cap centre)."""
        xy = self.modes.xy
        if at is None:
            on_axis = np.where(xy[:, 0] < 1e-9)[0]
            return int(on_axis[np.argmax(xy[on_axis, 1])])
        return int(np.argmin(np.linalg.norm(xy - np.asarray(at, float), axis=1)))

    def _displacement(self, k, theta):
        U = self.modes.U[:, k, :]                                              # (n_modes, 3)
        a = self.modes.angular(theta)[:, 0]
        b = np.where(self.modes.family == "s", -np.cos(self.modes.m * theta), np.sin(self.modes.m * theta))
        b[self.modes.m == 0] = 1.0
        return np.column_stack([self.q @ (U[:, 0] * a), self.q @ (U[:, 1] * a), self.q @ (U[:, 2] * b)])

    def displacement(self, at=None, theta: float = 0.0, component: str | None = None) -> Data:
        """Displacement (u_r, u_z, u_θ) at a meridian point (r, z) of the driver, azimuth θ [rad] in its frame."""
        k = self.node(at)
        u = self._displacement(k, theta)
        where = dict(at=f"(r, z) = ({self.modes.xy[k, 0]:.4g}, {self.modes.xy[k, 1]:.4g}) m", theta=theta)
        if component is not None:
            return self._data(u[:, {"r": 0, "z": 1, "theta": 2}[component]], {}, f"u_{component}", **where)
        return self._data(u, {"component": np.array(["r", "z", "theta"])}, "u", **where)

    def excursion(self, at=None, theta: float = 0.0) -> Data:
        """Axial displacement u_z over frequency (default: dust-cap centre)."""
        return self.displacement(at, theta, "z")

    def coil_excursion(self) -> Data:
        """Mean axial displacement of the coil over frequency."""
        uz = np.mean([self._displacement(n, 0.0)[:, 1] for n in self.coil_nodes], axis=0)
        return self._data(uz, {}, "u_z", at="coil (mean)")

    def surface(self, f: float, local: bool = False, **kwargs):
        """
        Deformed 3D surface (pyvista) at the frequency nearest f, placed in the scene (or in the driver's
        own frame with local=True: axis along z). Keywords of results.surfaces.driver_surface
        (theta, n_theta, deformation, phase, u_max). Returns (surface, phase).
        """
        from loudpy.results.surfaces import driver_surface
        i = int(np.argmin(np.abs(self.frequencies - f)))
        return driver_surface(self.modes, self.q[i], (0.0, 0.0, 0.0) if local else self.frame, **kwargs)


def mode_shapes(res: Any, part: str) -> np.ndarray:
    """The shapes ψ (nodes × modes) of the room's or the cavity's modes of a result ("room" | "cavity"): read from
    the file once and kept as stored (float32: a room's ψ is ~10⁵ × 400, 130 MB) — a player draws a frame from them
    each time."""
    kept = res.__dict__.setdefault("_mode_shapes", {})
    if part not in kept:
        kept[part] = np.asarray(res.attachments[part]["psi"])
    return kept[part]


def combined(psi: np.ndarray, c: np.ndarray, rows: int = 16384) -> np.ndarray:
    """ψ @ c — the field of the amplitudes c (k,) on the real shapes ψ (n, k) — by blocks of rows in float64: no
    float64 nor complex copy of the whole ψ (a room's would be 0.26 and 0.5 GB, made again at each frame)."""
    c = np.asarray(c)
    out = np.empty(len(psi), np.result_type(c.dtype, float))
    for a in range(0, len(psi), rows):
        block = np.asarray(psi[a:a + rows], float)
        out[a:a + rows] = block @ c if np.isrealobj(c) else block @ c.real + 1j * (block @ c.imag)
    return out


def cavity_mesh(res, cavity=None):
    """The cavity mesh of results that keep the cavity's modes (a scene's response, its coupled modes): geometry.Mesh,
    TET10 group "air" — from the results, or from a CavityModes (physics.modal; files written before the cavity
    cells were stored). One Mesh object per result: plots reuse its grid."""
    from loudpy.geometry.mesh import Mesh, MeshGroup
    cache = res.__dict__.setdefault("_cavity_meshes", {})
    if id(cavity) in cache:
        return cache[id(cavity)][1]
    cav = (getattr(res, "attachments", None) or {}).get("cavity")
    if cavity is not None:
        nodes, tets = cavity.nodes, cavity.tets
    elif cav is not None and "tets" in cav:
        nodes, tets = np.asarray(cav["nodes"]), np.asarray(cav["tets"])
    else:
        raise ResultsError("no cavity cells in these results: pass cavity=CavityModes.load(…_modes.h5)")
    mesh = Mesh(np.arange(len(nodes)), np.asarray(nodes, float), {"air": MeshGroup("air", 3, "tet10", tets)})
    cache[id(cavity)] = (cavity, mesh)
    return mesh


class SceneResults(FrequencyResults):
    """Frequency response of a 3D scene: driver (and wall) modal amplitudes, cavity modal pressures, the
    exterior field and its DtN expansion (see the module docstring)."""
    @property
    def scene(self) -> dict:
        """The scene description stored with the results (drivers, configuration, air, hemisphere)."""
        return self.attachments.get("scene", {}).get("meta", {})

    def directivity(self, radius: float | None = None, angles=None, center=None,  # type: ignore[override]
                    mirror: bool = False, axis: str = "z", toward: str = "x") -> Data:
        """SPL [dB] over (f, angle) on an arc of `radius` [m] around `center` (x, y, z) in the plane of `axis` and
        `toward`, angles [°] from `axis` (default −180 … 180° every 2°); no symmetry to mirror in 3D."""
        if radius is None or center is None:
            raise ResultsError("3D scenes: give the arc's radius and centre (x, y, z)")
        if mirror:
            raise ResultsError("3D scenes have no axis of symmetry: nothing to mirror")
        angles = np.arange(-180.0, 181.0, 2.0) if angles is None else angles
        return self.spl(at=Arc(radius, angles, center, axis, toward))

    @property
    def drivers(self) -> list[str]:
        """Names of the drivers."""
        return [d["name"] for d in self.scene.get("drivers", [])]

    def _stacked(self, name):
        rows = [np.asarray(b.extra[name]) for b in self.blocks if name in b.extra]
        if not rows:
            raise ResultsError(f"no {name!r} in these results")
        n = max(r.shape[1] for r in rows)
        out = np.zeros((len(self), n), rows[0].dtype)
        i = 0
        for r in rows:
            out[i:i + len(r), :r.shape[1]] = r
            i += len(r)
        return out

    @property
    def q(self) -> np.ndarray:
        """Stacked driver modal amplitudes (n_f, n_modes of all drivers [+ extra coordinates])."""
        return self._stacked("q")

    def _coil(self, driver):
        """(index, its drive dict) of a driver's coil in a voltage-driven scene."""
        drive = self.attachments.get("drive", {})
        if "U" not in drive:
            raise ResultsError("these results were driven by a force: no coil current (drive the scene with "
                               "lp.Voltage)")
        names = self.drivers
        name = names[0] if driver is None else driver
        if name not in names:
            raise ResultsError(f"no driver {name!r} (drivers: {names})")
        if driver is None and len(names) > 1:
            raise ResultsError(f"several drivers: name one ({names})")
        return names.index(name), drive

    def _circuit_coil(self, driver):
        """A circuit-driven scene: the coil part of a driver (default: the only coil)."""
        coils = self.circuit.circuit.coils
        if driver is None and len(coils) > 1:
            raise ResultsError(f"several drivers: name one ({[c.driver for c in coils]})")
        name = driver if driver is not None else (coils[0].driver if len(coils) == 1 else None)
        c = next((c for c in coils if c.driver == name), None)
        if c is None:
            raise ResultsError(f"no coil for driver {driver!r} in the circuit (coils of {[c.driver for c in coils]}"
                               "; several: name the driver)")
        return c

    def coil_current(self, driver: str | None = None) -> Data:
        """The coil current I [A] of a voltage- or circuit-driven scene over frequency (driver: its name; default the
        only one)."""
        if "circuit" in self.attachments:
            return self.circuit.current(self._circuit_coil(driver).name)
        j, _ = self._coil(driver)
        return Data(self._stacked("I")[:, j], {"f": self.frequencies}, "I_coil", meta=self._meta(on=self.drivers[j]))

    def impedance(self, driver: str | None = None) -> Data:
        """The electrical input impedance U / I [Ω] of a driver's coil (voltage-driven scene): its blocked
        impedance Re + (jω)ⁿ Le plus the motional part, the air, the walls and the other drivers included; a
        circuit-driven scene: the coil's own)."""
        if "circuit" in self.attachments:
            return self.circuit.impedance(self._circuit_coil(driver).name)
        j, drive = self._coil(driver)
        U = complex(np.asarray(drive["U"]).reshape(-1)[j])
        return Data(U / self._stacked("I")[:, j], {"f": self.frequencies}, "Z", meta=self._meta(on=self.drivers[j]))

    def driver_parts(self) -> dict:
        """{"<driver> <part>": (driver, kind, rows, weights)}: the named parts of each driver (its regions and
        boundaries — "woofer cone", "woofer dustcap", "woofer coil" …) that lp.On reads the drivers' displacement on
        (results whose drivers keep them: lp.Driver.from_modes)."""
        from loudpy.results.places import driver_parts
        return driver_parts(self)

    def displacement(self, at, component: str | None = None) -> Data:
        """
        A driver's displacement on one of its parts, over frequency: lp.On("<driver> <part>") (driver_parts:
        "woofer dustcap", "woofer coil" …), (u_r, u_z, u_θ) in the driver's frame at θ = 0 — per node, or reduced
        (reduce= "mean", "integral" over the revolved part, "max"). velocity() and acceleration() follow (jω, −ω²).
        """
        from loudpy.results.places import evaluate
        from loudpy.results.selection import On
        sel = as_selection(at)
        parts = self.driver_parts()
        names = sel.name if isinstance(sel, On) and isinstance(sel.name, (list, tuple)) else \
            [getattr(sel, "name", None)]                              # (several parts of one driver: their union)
        if not isinstance(sel, On) or any(n not in parts for n in names):   # (a scene's modes: Results.displacement)
            raise ResultsError("a scene's displacement is read on a driver's part: lp.On(name), name in "
                               f"{list(parts) or '(none kept: results written before loudpy 0.3)'}")
        return evaluate(self, "u", sel.name, sel.reduce, component)

    def driver(self, name: str) -> DriverResponse:
        """The response of one driver (DriverResponse): its modes, frame, modal amplitudes and drive."""
        from loudpy.geometry.frame import Frame
        from loudpy.physics.modal import DriverModes
        d = next((d for d in self.scene["drivers"] if d["name"] == name), None)
        if d is None:
            raise ResultsError(f"no driver {name!r} (drivers: {self.drivers})")
        a = self.attachments[d["modes"]]
        kept = self.__dict__.setdefault("_driver_modes", {})          # (read from the file once: a loaded result
        if d["modes"] not in kept:                                    #  does not change; a player reads it per frame)
            kept[d["modes"]] = DriverModes(a["xy"], a["tris"], a["m"], np.asarray(a["family"]).astype(str),
                                           a["freq"], a["zeta"], np.asarray(a["U"]))
        modes = kept[d["modes"]]
        frame = Frame(d["origin"], np.asarray(d["rotation"]))
        sl = slice(d["offset"], d["offset"] + len(modes))
        q = self.q[:, sl]
        F = self.attachments.get("drive", {}).get("F")
        return DriverResponse(name, modes, frame, q, self.frequencies, np.asarray(a["coil_nodes"]),
                              None if F is None else np.asarray(F)[sl])

    def _far_at(self, pts, i: int) -> np.ndarray:
        """The DtN pressure at points (n, 3) at the frequency of index i only."""
        b0, k = 0, int(i)
        for b in self.blocks:                                         # the block of entry i
            if k < b0 + len(b.values):
                break
            b0 += len(b.values)
        C = np.asarray(b.extra["dtn"])[k - b0]
        n_h = int(np.asarray(b.extra["dtn_n"])[k - b0])
        return self._dtn().pressure(np.asarray(pts, float), C[:n_h], 2 * np.pi * self.frequencies[k] / self.scene["c"])

    def _far(self, pts) -> np.ndarray:
        dtn = self._dtn()
        C = self._stacked("dtn")
        n_h = np.concatenate([np.asarray(b.extra["dtn_n"]) for b in self.blocks]).astype(int)
        c = self.scene["c"]
        out = np.zeros((len(self), len(pts)), complex)
        for i, f in enumerate(self.frequencies):
            out[i] = dtn.pressure(pts, C[i, :n_h[i]], 2 * np.pi * f / c)
        return out

    def plot(self, f: float, cameras=None, cut="driver", **kwargs):
        """
        Cut-away views of the scene at the frequency nearest f (needs the FE air field: exterior / merged): the SPL
        on the ground, walls and cut plane, iso-SPL lines, the deformed drivers; one panel per camera. cameras:
        None (six default views), names of default cameras, or {name: lp.plot.Camera}; cut: "driver" (the plane
        through the first driver's axis), None (the whole scene) or (normal, origin). Other keywords: range_db,
        contour_db, near_field, deformation, outline ("auto" / None / a dataset), ground, keep, cavity, title, size,
        ncols. Returns the matplotlib figure.
            res.plot(470); res.plot(470, cameras=["from above"], cut=None)
        """
        from loudpy import hooks
        return hooks.call("plot.scene_figure", self, f, cameras=cameras, cut=cut, **kwargs)

    def view(self, f: float, camera=None, cut="driver", **kwargs):
        """One view of plot() as an lp.plot.View3D, to save (.png .pdf .html .glb .vtm) or turn (.interactive()):
        camera = a default camera's name (lp.plot.default_cameras) or an lp.plot.Camera; cut: "driver", None,
        ("x" | "y" | "z", value [m]) or (normal, origin); surfaces: the air surfaces coloured (air_surfaces);
        points, arcs: observation points and arcs (lp.Arc) drawn.
            res.view(470).save("box_470Hz.html")
            res.view(470, cut=("y", 0.2), surfaces=["ground", "walls"], points=[(0.1, 0.2, 1.0)])"""
        from loudpy import hooks
        return hooks.call("plot.scene_view", self, f, camera=camera, cut=cut, **kwargs)

    @property
    def air_surfaces(self) -> list[str]:
        """The named surfaces of the FE air mesh (of the first band) a view can colour by the SPL."""
        mesh = self.field("p", index=0).mesh
        return [n for n, g in mesh.groups.items() if g.cell_type in ("tri6", "tri3") and len(g.cells)]

    def wall_view(self, f: float, panels=None, show: str = "abs", deformation: float = 0.05, **kwargs):
        """The elastic walls deformed at the frequency nearest f, coloured by their normal displacement (lp.plot
        .scene3d.wall_view): panels = the panels drawn (wall_panels; None: all), show = "abs" (the amplitude) or
        "real" (one instant, signed); an lp.plot.View3D."""
        from loudpy import hooks
        w = self._walls()
        i = int(np.argmin(np.abs(self.frequencies - f)))
        q = self.wall_q()[i]
        u = np.einsum("knd,k->nd", np.asarray(w["U"], float), q)
        u_n = np.asarray(w["U_n"], float).T @ q
        mesh = self.wall_mesh()
        groups = None if panels is None else [f"panel {p}" if f"panel {p}" in mesh.groups else str(p) for p in panels]
        return hooks.call("plot.wall_view", mesh, u, u_n, groups, show, deformation, **kwargs)

    def balloon_view(self, f: float, radius: float | None = None, range_db: float = 40.0, **kwargs):
        """The directivity balloon at the frequency nearest f (lp.plot.scene3d.balloon_view): an lp.plot.View3D."""
        from loudpy import hooks
        return hooks.call("plot.balloon_view", self, f, radius=radius, range_db=range_db, **kwargs)

    def driver_surfaces(self, f: float, deformation: float = 0.10, n_theta: int = 97) -> dict:
        """
        Deformed 3D surfaces (pyvista) of every driver at the frequency nearest f, at one instant and
        one scale: the phase and the displacement of the driver that moves most set them (its largest
        displacement = deformation × its diameter). {name: surface with "|u|" (re that maximum)}.
        """
        from loudpy.results.surfaces import driver_motion, motion_surface, peak_phase, real_magnitude
        i = int(np.argmin(np.abs(self.frequencies - f)))
        drv = [self.driver(n) for n in self.drivers]
        motion = [driver_motion(d.modes, d.q[i], n_theta=n_theta) for d in drv]    # (each evaluated once)
        own = [peak_phase(m) for m in motion]
        big = int(np.argmax([real_magnitude(m, ph).max() for m, ph in zip(motion, own, strict=True)]))
        ph = own[big]
        u_max = max(real_magnitude(m, ph).max() for m in motion)
        return {d.name: motion_surface(m, d.frame, deformation, ph, u_max)[0] for d, m in zip(drv, motion, strict=True)}

    # ── pressure ───────────────────────────────────────────────────────────
    def _dtn(self):
        from loudpy.physics.exterior import dtn_of
        h = self.scene.get("hemisphere")
        if not h:
            raise ResultsError("these results have no exterior air (no DtN expansion)")
        return dtn_of(h)

    def far_field(self, at) -> Data:  # type: ignore[override]   # the scene's DtN expansion needs no sphere
        """Pressure outside the hemisphere (exact DtN expansion) at points / a selection [Pa]."""
        sel = as_selection(at)
        pts = sel.points(3)
        h = self.scene.get("hemisphere")
        if not h:
            raise ResultsError("these results have no exterior air (no DtN expansion)")
        r = np.linalg.norm(pts - np.asarray(h["center"]), axis=1)
        if np.any(r < h["radius"] * (1 - 1e-9)):
            raise SelectionError(f"far_field needs points outside the hemisphere (radius {h['radius']:.3f} m); "
                             f"use pressure() for points inside")
        return self._pressure_data(self._far(pts), sel)

    def _pressure_data(self, P, sel):
        from loudpy.results.selection import positions  # (each point's coordinates, for exports)
        coords = {"f": self.frequencies}
        P = shaped(P, sel, coords)
        return Data(P, coords, "p", meta=self._meta(at=sel.describe(), **positions(sel, 3)))

    # ── elastic walls ─────────────────────────────────────────────────────
    def _walls(self):
        w = self.attachments.get("walls")
        if w is None:
            raise ResultsError("these results have no elastic walls (scene.walls)")
        return w

    @property
    def wall_frequencies(self) -> np.ndarray:
        """In-vacuo frequencies of the wall modes [Hz]."""
        return np.asarray(self._walls()["freq"])

    def wall_mesh(self):
        """The shell mesh of the walls (geometry.Mesh, TRI3 group "walls"; and one group "panel <key>" per panel)."""
        from loudpy.geometry.mesh import Mesh, MeshGroup
        if "_wall_mesh" not in self.__dict__:
            w = self._walls()
            nodes = np.asarray(w["nodes"], float)
            cells = np.asarray(w["cells"])
            groups = {"walls": MeshGroup("walls", 2, "tri3", cells)}
            lab = self._wall_labels()
            for p in self.wall_panels:
                groups[f"panel {p}"] = MeshGroup(f"panel {p}", 2, "tri3", cells[lab == p])
            self._wall_mesh = Mesh(np.arange(len(nodes)), nodes, groups)
        return self._wall_mesh

    def _wall_labels(self) -> np.ndarray:
        w = self._walls()
        if "panel" not in w:
            return np.full(len(np.asarray(w["cells"])), "walls")
        return np.asarray(w["panel"]).astype(str)

    @property
    def wall_panels(self) -> list[str]:
        """The walls' panels (a STEP solid's index, a Box side; ["walls"] for uniform walls)."""
        return sorted(set(self._wall_labels().tolist()), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0, x))

    def _wall_cells(self, panel=None):
        """(cells, their areas, their unit normals) of the walls, or of one panel."""
        from loudpy.fem import shell as fe
        w = self._walls()
        nodes = np.asarray(w["nodes"], float)
        cells = np.asarray(w["cells"])
        if panel is not None:
            sel = self._wall_labels() == str(panel)
            if not sel.any():
                raise SelectionError(f"no wall panel {panel!r}; panels: {self.wall_panels}")
            cells = cells[sel]
        n, a = fe.cell_normals(nodes, cells)
        return cells, a, n

    def wall_displacement(self, panel=None) -> Data:
        """RMS normal displacement of the walls (or of one panel) over frequency [m]: √(∫ |u_n|² dS / S)."""
        w = self._walls()
        cells, a, _ = self._wall_cells(panel)
        un = self.wall_q() @ np.asarray(w["U_n"], float)               # (n_f, n_nodes)
        mean_sq = (np.abs(un[:, cells]) ** 2).mean(axis=2)             # per cell, P1 mean of the corners
        rms = np.sqrt(mean_sq @ a / a.sum())
        return Data(rms, {"f": self.frequencies}, "u", label=f"walls{'' if panel is None else f' {panel}'} (RMS)",
                    meta=self._meta(on="walls" if panel is None else f"panel {panel}"))

    def wall_q(self) -> np.ndarray:
        """Modal amplitudes of the wall modes (n_f, n_wall_modes)."""
        w = self._walls()
        off = int(w["meta"]["offset"])
        return self.q[:, off:off + len(w["freq"])]

    def wall_field(self, f: float, component: str = "n"):
        """Field: the wall displacement at the frequency nearest f: "n" normal (into the cavity, scalar) or
        "xyz" (translations, (n, 3))."""
        from loudpy.results.data import Field
        w = self._walls()
        i = int(np.argmin(np.abs(self.frequencies - f)))
        q = self.wall_q()[i]
        if component == "n":
            v = np.asarray(w["U_n"], float).T @ q
            name = "u_n"
        elif component == "xyz":
            v = np.einsum("knd,k->nd", np.asarray(w["U"], float), q)
            name = "u"
        else:
            raise SelectionError(f"component 'n' or 'xyz', not {component!r}")
        return Field(name, self.wall_mesh(), v, self.frequencies[i], "f", meta=self._meta(region="walls"))

    def wall_mode(self, n: int):
        """Field: the in-vacuo wall mode n (normal displacement, mass-normalised; coordinate = its frequency)."""
        from loudpy.results.data import Field
        w = self._walls()
        return Field("u_n", self.wall_mesh(), np.asarray(w["U_n"][n], float), float(w["freq"][n]), "f",
                     meta={"mode": n, "region": "walls"})

    def wall_volume_velocity(self, panel=None) -> Data:
        """Volume velocity of the walls into the inside air, jω Σ_k q_k ∫ φ_k·n dS [m³/s]; of one panel: from its
        shell (the normals averaged on its cells), on the shell's side — a board inside the air pushes as much the
        other way on its other side (the panels add up to the walls when there is no board)."""
        w = self._walls()
        if panel is None:
            dv = np.asarray(w["volume_disp"], float)
        else:
            cells, a, _ = self._wall_cells(panel)
            dv = np.asarray(w["U_n"], float)[:, cells].mean(axis=2) @ a
        Q = 2j * np.pi * self.frequencies * (self.wall_q() @ dv)
        return Data(Q, {"f": self.frequencies}, "Q", label="walls" if panel is None else f"panel {panel}",
                    meta=self._meta(on="walls" if panel is None else f"panel {panel}"))

    def driver_volume_velocity(self) -> Data:
        """Volume velocity of the drivers' wet rear surfaces into the cavity, jω Σ_k q_k ∫ φ_k·n dS [m³/s] (all
        drivers; results written from phase I on)."""
        cav = self.attachments.get("cavity", {})
        if "volume_disp" in cav:
            dv = np.asarray(cav["volume_disp"], float)
        elif "drive_volume_disp" in self.attachments:                 # merged air with walls
            dv = np.asarray(self.attachments["drive_volume_disp"]["V"], float)
        else:
            raise ResultsError("no volume displacements in these results (cavity results from phase I on)")
        n = int(self._walls()["meta"]["offset"]) if "walls" in self.attachments else len(dv)
        Q = 2j * np.pi * self.frequencies * (self.q[:, :n] @ dv[:n])
        return Data(Q, {"f": self.frequencies}, "Q", meta=self._meta(on="drivers"))

    @property
    def cavity_frequencies(self) -> np.ndarray:
        """Rigid-wall frequencies of the cavity modes [Hz]."""
        cav = self.attachments.get("cavity")
        if cav is None:
            raise ResultsError("these results have no cavity modes")
        return self.scene["c"] * np.sqrt(np.maximum(np.asarray(cav["kappa2"]), 0.0)) / (2 * np.pi)

    def _modes_mesh(self, which: str):
        """The mesh (TET10 group "air") of an air's modes ("cavity", "room"), made once."""
        from loudpy.geometry.mesh import Mesh, MeshGroup
        cache = self.__dict__.setdefault("_modes_meshes", {})
        if which not in cache:
            att = self.attachments[which]
            nodes = np.asarray(att["nodes"], float)
            cache[which] = Mesh(np.arange(len(nodes)), nodes, {"air": MeshGroup("air", 3, "tet10",
                                                                                 np.asarray(att["tets"]))})
        return cache[which]

    def _modal(self, pts, which: str, outside: str = "nearest"):
        """Pressure at points from an air's modes ("cavity" or "room"), interpolated in its elements (their shape
        functions); outside="nan": NaN at points in none of them, else the nearest node's (older results without
        the cells: the nearest node everywhere)."""
        att = self.attachments.get(which)
        if att is None:
            raise ResultsError(f"these results have no {which} modes")
        pts = np.asarray(pts, float)
        if "tets" in att:
            W = self._modes_mesh(which).interpolation(pts, outside=outside).tocsr()
        else:
            import scipy.sparse as sp
            from scipy.spatial import cKDTree
            rows = cKDTree(np.asarray(att["nodes"])).query(pts)[1]
            W = sp.csr_matrix((np.ones(len(pts)), (np.arange(len(pts)), rows)), shape=(len(pts), len(att["nodes"])))
        cols = np.unique(W.indices)                                    # (lazy datasets: only the nodes used)
        psi = np.asarray(att["psi"][cols], float)
        return self._stacked(f"P_{which}") @ (W[:, cols] @ psi).T

    def _cavity(self, pts, outside: str = "nearest"):
        """Cavity pressure at points (_modal)."""
        return self._modal(pts, "cavity", outside)

    def _in_room(self, pts, outside: str = "nearest"):
        """Pressure at points of a scene in a room: the room's modes in its air, the cavity's in the cabinet's; a
        point in neither: the room's nearest node (outside="nearest") or NaN."""
        P = self._modal(pts, "room", "nan")
        missing = np.isnan(P).any(axis=0)
        if missing.any() and "cavity" in self.attachments:
            P[:, missing] = self._modal(np.asarray(pts, float)[missing], "cavity", "nan")
            missing = np.isnan(P).any(axis=0)
        if missing.any() and outside != "nan":
            P[:, missing] = self._modal(np.asarray(pts, float)[missing], "room", "nearest")
        return P

    @property
    def room_frequencies(self) -> np.ndarray:
        """Rigid-wall frequencies of the room's modes [Hz]."""
        room = self.attachments.get("room")
        if room is None:
            raise ResultsError("these results have no room")
        return self.scene["c"] * np.sqrt(np.maximum(np.asarray(room["kappa2"]), 0.0)) / (2 * np.pi)

    def room_field(self, f: float):
        """Field: the pressure in the room (its modes) at the frequency nearest f."""
        from loudpy.geometry.mesh import Mesh, MeshGroup
        from loudpy.results.data import Field
        room = self.attachments["room"]
        mesh = self.__dict__.get("_room_mesh")
        if mesh is None:
            nodes = np.asarray(room["nodes"], float)
            mesh = self.__dict__["_room_mesh"] = Mesh(np.arange(len(nodes)), nodes, {
                "air": MeshGroup("air", 3, "tet10", np.asarray(room["tets"]))})
        i = int(np.argmin(np.abs(self.frequencies - f)))
        p = combined(mode_shapes(self, "room"), self._stacked("P_room")[i])
        return Field("p", mesh, p, self.frequencies[i], "f", meta=self._meta(region="room"))

    def cavity_mesh(self, cavity=None):
        """The cavity mesh (geometry.Mesh, TET10 group "air"): from the results, or from a CavityModes
        (physics.modal; for result files written before the cavity cells were stored)."""
        return cavity_mesh(self, cavity)

    def cavity_field(self, f: float, cavity=None):
        """Field: the pressure in the cavity (cavity modes) at the frequency nearest f."""
        from loudpy.results.data import Field
        i = int(np.argmin(np.abs(self.frequencies - f)))
        p = combined(mode_shapes(self, "cavity"), self._stacked("P_cavity")[i])
        return Field("p", self.cavity_mesh(cavity), p, self.frequencies[i], "f", meta=self._meta(region="cavity"))

    def cavity_mode(self, n: int, cavity=None):
        """Field: the rigid-wall cavity mode n (pressure shape, coordinate = its frequency)."""
        from loudpy.results.data import Field, Quantity
        psi = np.asarray(self.attachments["cavity"]["psi"][:, n] if cavity is None else cavity.psi[:, n], float)
        return Field("p", self.cavity_mesh(cavity), psi, float(self.cavity_frequencies[n]), "f",
                     quantity=Quantity("psi", "Cavity mode shape", r"\psi"), meta={"mode": n})

    def cavity_pressure(self, at) -> Data:
        """Pressure in the cavity (cavity modes, nearest node) at points / a selection [Pa]."""
        sel = as_selection(at)
        return self._pressure_data(self._cavity(sel.points(3)), sel)

    def pressure(self, at) -> Data:
        """
        Pressure at points / a selection, from the air each point lies in: beyond the open air's bound the far field
        (its DtN expansion); inside it the FE field (kept with solve(…, store=)); inside the cabinet the cavity's
        modes; in a room, its modes (the cavity's inside the cabinet). A point in no air (in a solid, below the ground,
        in the outside air of results that did not keep its field) is NaN along an arc, a line, a plane or a part,
        and refused for points (unless Points(…).outside = "nan") — never given the nearest node's value of another
        air.
        """
        from loudpy.results.selection import On, Point, Points
        sel = as_selection(at)
        if isinstance(sel, On):                                        # a named surface, a driver: the FE field there
            from loudpy.results.places import room_surfaces
            names = sel.name if isinstance(sel.name, (list, tuple)) else [sel.name]
            walls = room_surfaces(self)
            if "p" not in self.names and any(n not in walls for n in names):     # (a room's walls: its modes)
                raise ResultsError(f"pressure on {sel.name!r}: the air's field is not kept in these results — "
                                   "solve(…, store=path) streams it to the file")
            from loudpy.results.places import evaluate
            return evaluate(self, "p", sel.name, sel.reduce)
        pts = np.asarray(sel.points(3), float)
        outside = getattr(sel, "outside", "nearest") if isinstance(sel, (Point, Points)) else "nan"
        if "room" in self.attachments:                                # a scene in a room: its modes everywhere
            return self._pressure_data(self._in_room(pts, outside), sel)
        P = np.full((len(self), len(pts)), np.nan, complex)
        h = self.scene.get("hemisphere")
        far = np.zeros(len(pts), bool) if not h else \
            np.linalg.norm(pts - np.asarray(h["center"]), axis=1) >= h["radius"]
        below = np.zeros(len(pts), bool)
        if h and not h.get("full"):                                   # below a half space's ground (or baffle)
            up = int(h.get("up", 1))
            below = pts[:, up] < float(h["center"][up]) - 1e-9 * float(h["radius"])
        far &= ~below
        if far.any():
            P[:, far] = self._far(pts[far])
        todo = ~far
        if todo.any() and "p" in self.names:                          # the FE air (outside air, or merged)
            inner = Points(pts[todo])
            inner.outside = "nan"
            P[:, todo] = np.asarray(self.probe("p", inner))
        todo &= np.isnan(P).all(axis=0)
        if todo.any() and "cavity" in self.attachments:               # inside the cabinet: its cavity modes
            P[:, todo] = self._cavity(pts[todo], "nan")
        lost = todo & np.isnan(P).all(axis=0)
        if lost.any() and outside != "nan":
            first = np.round(pts[lost][0], 4).tolist()
            if h and "p" not in self.names and not below[lost][0]:
                why = ("it lies in the outside air, whose pressure field is not kept in these results — "
                       "solve(…, store=path) streams it to the file (lp.load reads it back); beyond the open air's "
                       "bound the far field gives it")
            elif not h and "p" not in self.names:
                why = (f"it lies in no air of this scene (configuration {self.meta.get('configuration')}: no outside "
                       f"air — the drivers' fronts radiate into vacuum)")
            else:
                why = "it lies in no air (in a solid — the cabinet, a driver — or below the ground)"
            raise ResultsError(f"pressure at {first} m: {why}")
        return self._pressure_data(P, sel)

    def spl(self, at, rms: bool = True) -> Data:
        """Sound pressure level [dB re 20 µPa] at points / a selection (see pressure)."""
        return self.pressure(at).spl(rms)
