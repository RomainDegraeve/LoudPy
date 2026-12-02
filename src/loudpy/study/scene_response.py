"""
Frequency response and coupled modes of a 3D scene (lp.FrequencyResponse / lp.Modes on lp.Scene).

  cavity            DriverCavityCoupling: drivers + cavity modes, the driver fronts in vacuo
  cavity+exterior   coupled_sweep: drivers + cavity modes (rear) + exterior FE / DtN (front)
  merged            coupled_sweep: drivers wetted on both faces by one FE air domain
  cavity+room       physics.room: drivers + cavity modes (rear) + the room's modes, its walls absorbing (front)
  room              physics.room: drivers wetted on both faces by the modes of one air (inside, openings, room)

The FE pressure field is streamed to the result file (store=path), one block per band mesh.

Each driven coil gets its unit response (a unit force on it: the modal amplitudes, the pressures, the field); the drive
weights them (loudpy.physics.electric): a Force by its amplitude, a Voltage or a Circuit by the coil forces Bl·I of the
circuit solved with the coils' mobility. The result keeps the unit responses: Results.redrive changes the drive after.
One Force on several drivers at once is solved as one response (not redrivable).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from loudpy.errors import ModelError, SelectionError, StateError
from loudpy.geometry.mesh import Mesh, MeshGroup
from loudpy.model.drives import Force

if TYPE_CHECKING:
    from loudpy.results.results import ModeResults
    from loudpy.scene.scene import Scene
    from loudpy.study.base import Study


def multidriver(scene):
    """The scene's drivers as one MultiDriver (stacked modal coordinates)."""
    from loudpy.physics.modal import MultiDriver
    return MultiDriver([d.driver.modes for d in scene.drivers], [d.frame for d in scene.drivers],
                       names=[d.name for d in scene.drivers])


def coil_force(scene, drivers, drive):
    """Stacked modal force from a Force (every driver) or {driver name: Force}."""
    names = [d.name for d in scene.drivers]
    if isinstance(drive, Force):
        amps = [drive.amplitude] * len(names)
    else:
        unknown = set(drive) - set(names)
        if unknown:
            raise SelectionError(f"no driver {sorted(unknown)} (drivers: {names})")
        amps = [drive[n].amplitude if n in drive else 0.0 for n in names]
    return drivers.coil_forces([d.driver.coil_nodes for d in scene.drivers], np.asarray(amps, complex))


def _log_info(message: str) -> None:
    from loudpy._log import info
    info(message)


def cavity_modes(scene):
    """Cavity modes of the scene's cavity mesh (cached next to it; solved again when the mesh is newer, or the cache
    was solved to a lower f_max — or one it does not say — or for another speed of sound)."""
    from loudpy.physics.modal import CavityModes
    msh = Path(scene.cavity_mesh)
    h5 = msh.with_name(msh.stem + "_modes.h5")
    if not scene._cavity.cache_modes:
        cav = CavityModes.from_msh(msh)
        cav.solve(scene._cavity.f_max, c=scene.c)
        return cav
    if h5.exists() and h5.stat().st_mtime > msh.stat().st_mtime:
        cav = CavityModes.load(h5)
        f_max = float(scene._cavity.f_max)
        if np.isclose(cav.freqs[-1], 0) or cav.c != scene.c or not cav.f_max >= f_max * (1 - 1e-9):
            cav = None                                                # (a shorter basis: solved again, not reused)
        elif cav.f_max > f_max:                                       # (one solved further: its modes to f_max, as
            keep = cav.freqs <= f_max * (1 + 1e-12)                   #  a fresh solve gives — the same numbers
            cav.kappa2, cav.psi, cav.f_max = cav.kappa2[keep], cav.psi[:, keep], f_max   # whatever was cached)
    else:
        cav = None
    if cav is None:
        cav = CavityModes.from_msh(msh)
        cav.solve(scene._cavity.f_max, c=scene.c)
        cav.save(h5)
    return cav


def scene_walls(scene, cav):
    """The scene's elastic walls (physics.shell.WallModes) on the "walls" faces of its cavity mesh, or None."""
    w = scene._walls
    if w is None:
        return None
    from loudpy.geometry.meshing3d import read_p2_mesh
    from loudpy.physics.shell import cavity_walls
    merged = scene.configuration == "merged"
    if merged:                                                   # the shells on a mesh of the inside air
        if scene.walls_mesh is None:
            raise StateError("mesh the scene first: scene.mesh(folder)")
        nodes, tets, faces = read_p2_mesh(scene.walls_mesh, ["walls"])
    else:
        nodes, tets, faces = read_p2_mesh(scene.cavity_mesh, ["walls"])
        if len(nodes) != len(cav.nodes) or not np.allclose(nodes, cav.nodes):
            raise StateError(f"the cavity modes do not belong to {scene.cavity_mesh}: remesh the scene")
    if not len(faces["walls"]):
        raise SelectionError("the inside air has no 'walls' faces")
    panels = wall_panels(scene, nodes, tets, faces["walls"]) if (w.panels or w.thickness is None or merged) \
        else None
    return cavity_walls(nodes, tets, faces["walls"], w.material, w.thickness, w.damping, w.fixed,
                        scene.walls_f_max(), w.angle, panels=panels)


def wall_panels(scene, nodes, tets, faces):
    """(panel of each wall face, {panel: (material, thickness, damping)}) of the scene's walls: the cabinet's panels
    (lp.cabinets.Box sides, lp.cabinets.Step solids) with their measured thickness, each Panel's own values over
    the walls' (faces on no panel: None, rigid)."""
    from loudpy._log import info as log
    from loudpy.fem import shell as fe
    from loudpy.physics.shell import wall_shells
    from loudpy.scene.cabinets import Box, Step
    w = scene._walls
    cab = scene._cabinet()
    if not isinstance(cab, (Box, Step)):
        raise ModelError("walls panels, measured thicknesses and walls in a merged air domain need an "
                         "lp.cabinets.Box or lp.cabinets.Step cabinet (a cabinet builder has no panels): give "
                         "thickness= (cavity air only)")
    ws = wall_shells(nodes, tets, faces)                         # the faces' order kept, normals into the air
    normals, _ = fe.cell_normals(ws.nodes, ws.cells)
    centres = ws.nodes[ws.cells].mean(axis=1)
    labels, measured = cab.wall_panels(centres, normals)
    own = {str(k): v for k, v in (w.panels or {}).items()}
    unknown = set(own) - {str(lab) for lab in set(labels) if lab is not None}
    if unknown:
        raise SelectionError(f"walls panels {sorted(unknown)}: not panels of the cabinet "
                             f"(its panels: {sorted({str(x) for x in labels if x is not None})})")
    table = {}
    for lab in sorted({x for x in labels if x is not None}, key=str):
        p = own.get(str(lab))
        material = p.material if p is not None and p.material is not None else w.material
        thickness = p.thickness if p is not None and p.thickness is not None else \
            (w.thickness if w.thickness is not None else measured.get(lab))
        if thickness is None:
            raise ModelError(f"walls panel {lab!r}: no thickness measured on the cabinet: give it "
                             "(lp.cabinets.Panel(thickness=…) or walls(thickness=…))")
        damping = p.damping if p is not None and p.damping is not None else w.damping
        table[lab] = (material, float(thickness), damping)
        log(f"  wall panel {lab}: {getattr(material, 'name', material)}, {float(thickness) * 1e3:.1f} mm"
            + (" (measured)" if (p is None or p.thickness is None) and w.thickness is None else ""))
    return labels, table


def room_modes(scene):
    """The room's rigid-wall modes up to modes_to × f_max on its mesh (cached next to it per top frequency)."""
    from loudpy.physics.modal import CavityModes
    r = scene._room
    f_top = r.modes_to * r.f_max
    msh = Path(scene.room_mesh)
    h5 = msh.with_name(f"{msh.stem}_modes_{f_top:.0f}Hz.h5")
    if r.cache_modes and h5.exists() and h5.stat().st_mtime > msh.stat().st_mtime:
        modes = CavityModes.load(h5)
        if modes.c == scene.c:
            return modes
    modes = CavityModes.from_msh(msh, surfaces=["room_*"])
    modes.solve(f_top, c=scene.c, keep_factor=True)                  # (its static correction: the same factor)
    if r.cache_modes:
        modes.save(h5)
    return modes


def room_air(scene, drivers, n_y: int):
    """The room as physics.room.AirModes coupled to the drivers (their fronts; both faces in one air with the inside),
    padded to the n_y structural coordinates, with its walls' absorption; and its modes and coupling."""
    from loudpy.physics.modal import DriverCavityCoupling
    from loudpy.physics.room import AirModes, wall_matrices
    modes = room_modes(scene)
    one_air = scene.configuration == "room"
    profiles = [(d.driver.front, d.driver.rear) if one_air else d.driver.front for d in scene.drivers]
    cpl = DriverCavityCoupling(modes, drivers, profiles, rho=scene.rho, c=scene.c, eta_air=scene._room.eta)
    n = cpl.S.shape[0]
    S = np.zeros((n_y, cpl.S.shape[1]))
    S[:n] = cpl.S
    R = np.zeros((n_y, n_y))
    R[:n, :n] = cpl.R
    walls = {name[len("room_"):]: m for name, m in wall_matrices(modes, modes.surfaces).items()}
    room = scene._room.room
    air = AirModes(S, R, modes.kappa2, scene._room.eta, walls, {w: room.absorption(w) for w in walls})
    return air, modes, cpl


def cavity_coupling(scene, drivers, cav):
    """The cavity coupling of the scene's drivers (and walls) with its cavity modes."""
    from loudpy.physics.modal import DriverCavityCoupling
    return DriverCavityCoupling(cav, drivers, [d.driver.rear for d in scene.drivers], rho=scene.rho, c=scene.c,
                                eta_air=scene._cavity.eta, walls=scene_walls(scene, cav))


def _wall_attachment(walls, offset):
    """What the results keep of the walls: shell mesh, modal basis (translations), offset in q."""
    extra = {}
    if walls.labels is not None:
        extra["panel"] = np.asarray(walls.labels).astype("S")
    if not isinstance(walls.shell.thickness, dict):
        extra["thickness"] = np.broadcast_to(np.asarray(walls.shell.thickness, float),
                                             (len(walls.walls.cells),)).copy()
    return dict(**extra, nodes=walls.walls.nodes, cells=walls.walls.cells, rows=walls.walls.rows, freq=walls.freq,
                zeta=walls.zeta, U=walls.translations().astype(np.float32),
                U_n=walls.normal().astype(np.float32), volume_disp=walls.volume_disp,
                meta=dict(offset=int(offset), material=walls.shell.material.name,
                          thickness=float(np.mean(extra["thickness"])) if "thickness" in extra else None))


def _attachments(scene, drivers, extra=None):
    """Driver modal bases (one per distinct DriverModes) and the scene description."""
    att, keys, desc = {}, {}, []
    for d, off in zip(scene.drivers, drivers.offsets[:-1]):
        m = d.driver.modes
        key = keys.setdefault(id(m), f"modes{len(keys)}")
        if key not in att:
            parts = getattr(m, "parts", None) or {}                   # its named parts (rows of xy, weights)
            att[key] = dict(xy=m.xy, tris=m.tris, U=m.U, m=m.m, family=np.asarray(m.family).astype("S1"),
                            freq=m.freq, zeta=m.zeta, coil_nodes=d.driver.coil_nodes,
                            meta=dict(source=d.driver.source, part_names=list(parts),
                                      part_kinds=[p[0] for p in parts.values()]),
                            **(dict(part_rows=np.concatenate([p[1] for p in parts.values()]),
                                    part_w=np.concatenate([p[2] for p in parts.values()]),
                                    part_ptr=np.cumsum([0] + [len(p[1]) for p in parts.values()])) if parts else {}))
        desc.append(dict(name=d.name, modes=key, offset=int(off), origin=d.frame.origin.tolist(),
                         rotation=d.frame.rotation.tolist()))
    att["scene"] = {"meta": dict(drivers=desc, configuration=scene.configuration, rho=scene.rho, c=scene.c,
                                 air=dict(name=scene.air.name, **scene.air.to_dict()),
                                 hemisphere=scene.hemisphere, selections=scene.selections, **(extra or {}))}
    return att


def _fe_mesh(ext) -> Mesh:
    """geometry.Mesh of an exterior FE domain (node tags = rows, faces as named groups)."""
    groups = {"air": MeshGroup("air", 3, "tet10", np.asarray(ext.tets))}
    for name, tris in ext.faces.items():
        if len(tris):
            groups[name] = MeshGroup(name, 2, "tri6", np.asarray(tris))
    return Mesh(np.arange(len(ext.nodes)), np.asarray(ext.nodes), groups)


def _driver_volume_disp(scene, drivers, mesh_path):
    """∫ φ·n dS of the driver modes on their rear patches of an inside-air mesh (merged air: the walls mesh)."""
    from loudpy.geometry.meshing3d import read_p2_mesh
    from loudpy.geometry.naming import DRIVER, driver_surfaces
    from loudpy.physics.modal import couple_drivers
    nodes, _, faces = read_p2_mesh(mesh_path, [DRIVER, f"{DRIVER}_*"])
    names = driver_surfaces([k for k, v in faces.items() if len(v)], len(scene.drivers))
    _, Bc, _, _ = couple_drivers(nodes, [faces[n] for n in names], drivers, [d.driver.rear for d in scene.drivers],
                                 5e-4)
    return np.asarray(Bc).sum(axis=0)


def _mesh_meta(path) -> dict:
    """A block's mesh: its file and the fingerprint of its signature (a result knows on which mesh it was computed)."""
    from loudpy.geometry.mesh_files import fingerprint
    return {"mesh": str(path), "mesh_fingerprint": fingerprint(path) or ""}


ENOUGH = 1.5                     # a modal basis should reach this many times the top frequency of a response


def check_bases(scene, freqs, log) -> None:
    """Refuse a response above a modal basis's cut-off (its modes are missing there); say when one reaches less than
    ENOUGH × the top frequency (the truncated modes' stiffness and mass are missing near the top)."""
    f_top = float(np.max(freqs))
    bases = scene.modal_bases()
    short = [b for b in bases if b["cut_off"] < f_top * (1 - 1e-9)]
    if short:
        raise ModelError(f"responses up to {f_top:g} Hz, above where these modal bases stop: " + "; ".join(
            f"{b['name']} (modes up to {b['cut_off']:g} Hz: {b['set_by']})" for b in short))
    for b in bases:
        if b["cut_off"] < ENOUGH * f_top and b["kind"] != "room":
            log(f"  note: the {b['name']} modes stop at {b['cut_off']:g} Hz, {b['cut_off'] / f_top:.2f} × the top "
                f"frequency (keep ≥ {ENOUGH:g} ×: {b['set_by']})")


def _check_frequencies(scene, freqs) -> None:
    """Every frequency below the room's f_max and on an air mesh made for it."""
    if scene._room is not None and freqs.max() > scene._room.f_max * (1 + 1e-9):
        raise ModelError(f"frequencies up to {freqs.max():g} Hz, above the room's f_max ({scene._room.f_max:g} Hz): "
                         f"give room(f_max=…) and mesh again")
    if scene.configuration != "cavity" and scene.band_meshes:        # every frequency on an air mesh made for it
        lo, hi = min(b["f_lo"] for b in scene.band_meshes), max(b["f_hi"] for b in scene.band_meshes)
        out = freqs[(freqs < lo * (1 - 1e-9)) | (freqs > hi * (1 + 1e-9))]
        if len(out):
            raise ModelError(f"{len(out)} frequencies ({out.min():g}–{out.max():g} Hz) outside the air's meshes "
                             f"({lo:g}–{hi:g} Hz): give the air bands up to {freqs.max():g} Hz "
                             f"(scene.merged / exterior(bands=lp.Scene.bands({freqs.max():g})), or f_max= of "
                             f"lp.Scene.sealed_box / vented_box) and mesh again")


class _Drive:
    """What drives the scene, as unit responses — one path for one driver and several (REVIEW-2026-12-01 M4): F
    (n_s, K) the unit coil forces solved for, one per coil (a circuit: the coils it drives; a Force or {driver:
    Force}: every driver's, weighted by its force — so any drive can be redriven afterwards), the circuit of a
    voltage / circuit drive, the modal force F_drive kept with the results; weights(q) combines them."""

    def __init__(self, scene, study, freqs, drivers) -> None:
        from loudpy.physics import electric
        self.drive, self.freqs = study.drive, freqs
        names = [d.name for d in scene.drivers]
        self.n_s = sum(len(d.driver.modes.freq) for d in scene.drivers)
        Fc = np.asarray(drivers.coil_forces([d.driver.coil_nodes for d in scene.drivers]), float).reshape(self.n_s, -1)
        self.circuit = electric.as_circuit(study.drive, names, scene.parameters)   # a Voltage / Circuit: one
        if self.circuit is not None:                                  # unit response per driven coil
            self.circuit.check(freqs)
            cols = electric.columns(self.circuit, names)
            self.coils = [names[k] for k in sorted(set(cols))]
            self.F_drive = np.zeros(self.n_s, complex)
        else:                                                         # a force: every coil's unit response
            self.coils, self.F_drive = list(names), coil_force(scene, drivers, study.drive)
        self.F = Fc[:, [names.index(n) for n in self.coils]]
        self.K = self.F.shape[1]

    def on(self, n_y: int) -> np.ndarray:
        """The unit forces on every modal coordinate (n_y, K): the drivers' modes, zero on the walls' and others."""
        return np.concatenate([self.F, np.zeros((n_y - len(self.F), self.K), complex)])

    def weights(self, q):
        """The coils' mobility (n_f, K, K) from the unit responses q (n_f, n_y, K), the weights W (n_f, K) of the
        drive and the circuit's unknowns."""
        from loudpy.physics import electric
        freqs = self.freqs
        Y = 2j * np.pi * freqs[:, None, None] * np.einsum("sj,fsk->fjk", self.F.real, q[:, :self.n_s, :])
        if self.circuit is None:
            return Y, electric.force_weights(self.drive, self.coils, len(freqs)), {}
        W, E = electric.solve(self.circuit, freqs, Y, self.coils)
        return Y, W, {"e": E}


def _air_attachments(scene, drivers, drive, cav, cpl, walls_m, log) -> dict:
    """What the results keep of the scene's airs and walls: drivers, walls, the drive, the circuit, the cavity."""
    attachments = _attachments(scene, drivers, {})
    if walls_m is not None:
        attachments["walls"] = _wall_attachment(walls_m, len(drivers))
        try:
            attachments["drive_volume_disp"] = dict(V=_driver_volume_disp(scene, drivers, scene.walls_mesh))
        except Exception as e:                                       # noqa: BLE001  (a diagnostic only)
            log(f"  (no driver volume displacement: {e})")
    attachments["drive"] = dict(F=np.asarray(drive.F_drive, complex))  # modal force, stacked drivers
    if drive.circuit is not None:                                     # a voltage / circuit: itself, as data
        attachments["circuit"] = dict(meta=drive.circuit.to_dict())
    if cav is not None:
        attachments["cavity"] = dict(nodes=cav.nodes, tets=cav.tets, psi=cav.psi.astype(np.float32), kappa2=cav.kappa2,
                                     meta=dict(f_max=scene._cavity.f_max, volume=float(cav.volume)))
        attachments["cavity"]["volume_disp"] = np.asarray(cpl.volume_disp)        # ∫ φ·n dS per coordinate
        if cpl.walls is not None:
            attachments["walls"] = _wall_attachment(cpl.walls, len(drivers))
            log(f"  walls: {len(cpl.walls.walls.nodes)} shell nodes, {len(cpl.walls)} modes up to "
                f"{cpl.walls.freq[-1] if len(cpl.walls) else 0:.0f} Hz")
    return attachments


def _one_block(study, freqs, drive, unit: dict, meta, attachments, store, extra_more=None):
    """Results of one block (no FE air: the modal airs only) from the unit responses {name: (n_f, n, K)}."""
    from loudpy.results.results import Block
    from loudpy.results.scene import SceneResults
    from loudpy.study.base import finish
    Y, W, more = drive.weights(unit["q"])
    extra = {**({"mobility": Y} if Y is not None else {}), **more}
    basis = {"fields": {}, "extra": {n: [v[:, :, k] for k in range(drive.K)] for n, v in unit.items()}}
    block = Block({}, freqs, {}, extra, {"configuration": meta["configuration"], "basis": {"coils": drive.coils}},
                  "", {}, basis).driven(W)
    res = finish(study, SceneResults([block], meta, {}))
    res.attachments = attachments
    if store:
        res.save(store)
    return res


def _solve_rooms(scene, study, freqs, drivers, drive, cpl, kappa2, eta, meta, attachments, store, t0, log):
    """A room's modes on the drivers' front (and a cavity's behind them): every air as modes, solved at once."""
    from loudpy.physics.room import AirModes
    from loudpy.physics.room import solve_forced as solve_airs
    w_s = cpl.w_s if cpl is not None else 2 * np.pi * drivers.freq
    zeta = cpl.zeta if cpl is not None else np.asarray(drivers.zeta, float)
    room, rmodes, rcpl = room_air(scene, drivers, len(w_s))
    log(f"  room: {len(rmodes.nodes)} nodes, {len(rmodes.kappa2)} modes up to {rmodes.freqs[-1]:.0f} Hz, wet "
        f"areas {np.round(np.array(rcpl.wet_areas) * 1e4, 1)} cm² ({time.time() - t0:.0f} s)")
    airs = [room] + ([AirModes(cpl.S, cpl.R, kappa2, eta)] if cpl is not None else [])
    q, P = solve_airs(freqs, drive.on(len(w_s)), w_s, zeta, airs, scene.rho, scene.c)
    named = sorted(k for k, v in rmodes.surfaces.items() if len(v))     # the room's walls (TRI6, rows of nodes)
    attachments["room"] = dict(nodes=rmodes.nodes, tets=rmodes.tets, psi=rmodes.psi.astype(np.float32),
                               kappa2=rmodes.kappa2, volume_disp=np.asarray(rcpl.volume_disp),   # ∫ φ·n dS
                               walls_tri=np.vstack([np.asarray(rmodes.surfaces[k]) for k in named]) if named
                               else np.zeros((0, 6), int),
                               walls_of=np.concatenate([np.full(len(rmodes.surfaces[k]), i) for i, k in
                                                        enumerate(named)]) if named else np.zeros(0, int),
                               meta=dict(f_max=scene._room.f_max, volume=float(rmodes.volume),
                                         walls=sorted(room.walls), wall_names=[k.removeprefix("room_") for k in named]))
    unit = {"q": q, "P_room": P[0], **({"P_cavity": P[1]} if cpl is not None else {})}
    res = _one_block(study, freqs, drive, unit, meta, attachments, None)
    log(f"  sweep: {len(freqs)} frequencies in {time.time() - t0:.0f} s")
    if store:
        res.save(store)
    return res


def _air_bands(scene, freqs, drivers, cpl, walls_m, log) -> tuple[list, list]:
    """The FE air of each band that holds frequencies (ExteriorFE coupled to the drivers and walls): bands
    [(f_lo, f_hi, ext)] and their (band index, frequency indices)."""
    from loudpy.geometry.naming import DRIVER, FRONT
    from loudpy.physics.exterior import ExteriorFE
    if scene.configuration == "merged":
        profiles = [(d.driver.front, d.driver.rear) for d in scene.drivers]
        front_name = DRIVER
    else:
        profiles = [d.driver.front for d in scene.drivers]
        front_name = FRONT
    dtn = scene.dtn()
    f_top = float(freqs.max())
    bands, bmap = [], []
    for bi, b in enumerate(scene.band_meshes):
        sel = [i for i, f in enumerate(freqs) if (b["f_lo"] if bi == 0 else b["f_lo"] + 1e-6) <= f <= b["f_hi"]]
        if not sel:
            continue
        ext = ExteriorFE(str(b["path"]), dtn, min(b["f_hi"], f_top), front=front_name, surfaces=["openings"],
                         c=scene.c, truncation=scene._open.truncation)      # (the scene's air: its c sizes G)
        ext.couple_driver(drivers, profiles)                          # (each driver's surface, old meshes too)
        wm = cpl.walls if cpl is not None else walls_m
        if wm is not None and len(wm):
            ext.couple_walls(wm)                                     # every wet face of the walls in this air
        bands.append((b["f_lo"] if bi == 0 else b["f_lo"] + 1e-6, b["f_hi"], ext))
        bmap.append((bi, sel))
        log(f"  band {b['f_lo']:.0f}–{b['f_hi']:.0f} Hz: {len(ext.nodes)} nodes, wet area per driver "
            f"{np.round(np.array(ext.wet_areas) * 1e4, 1)} cm²")
    return bands, bmap


def _solve_fe_air(scene, study, freqs, drivers, drive, cpl, walls_m, S, R, kappa2, eta, meta, attachments, store,
                  chunk_hz, rtol, t0, log):
    """B / C: an FE air per band (+ the cavity's modes for B), its pressure streamed to `store` when given."""
    from loudpy.physics.exterior import coupled_sweep
    from loudpy.results import load
    from loudpy.results.results import Block
    from loudpy.results.scene import SceneResults
    from loudpy.results.schema import StreamWriter
    from loudpy.study.base import finish
    K = drive.K
    bands, bmap = _air_bands(scene, freqs, drivers, cpl, walls_m, log)
    basis_meta = {"coils": drive.coils}
    stored = {**basis_meta, "fields": ["p"], "extra": ["q", "dtn"] + (["P_cavity"] if cpl is not None else []), "K": K}
    pname = ["p"] + [f"p@{k}" for k in range(1, K)]
    writer, wblocks = None, []
    if store:
        writer = StreamWriter(store, "frequency", meta, results_class="SceneResults")
        wblocks = [writer.block(f"{scene.band_meshes[bi]['f_hi']:.0f}Hz", freqs[sel], {"air": _fe_mesh(ext)},
                                {n: (len(ext.nodes),) for n in pname},
                                meta={**_mesh_meta(scene.band_meshes[bi]["path"]), "basis": stored})
                   for (bi, sel), (_, _, ext) in zip(bmap, bands)]
    row_of = {i: (k, j) for k, (_, sel) in enumerate(bmap) for j, i in enumerate(sel)}

    def on_frequency(i, b, p, c_h, q) -> None:
        if writer is not None:
            k, j = row_of[i]
            for kk, n in enumerate(pname):                           # each unit response
                writer.row(wblocks[k], n, j, p[:, kk].astype(np.complex64))

    w_s = cpl.w_s if cpl is not None else 2 * np.pi * drivers.freq        # driver (and wall) modes
    zeta = cpl.zeta if cpl is not None else np.asarray(drivers.zeta, float)
    if walls_m is not None and len(walls_m):
        w_s = np.concatenate([w_s, 2 * np.pi * walls_m.freq])
        zeta = np.concatenate([zeta, walls_m.zeta])
        S, R = np.zeros((len(w_s), 0)), np.zeros((len(w_s), len(w_s)))
    q, coefs, iters = coupled_sweep(bands, freqs, drive.on(len(w_s)), w_s, zeta, S, R, kappa2, eta, scene.rho,
                                    scene.c, chunk_hz, rtol, on_frequency, log=log)[:3]
    n_h = np.array([np.shape(c)[-1] for c in coefs])
    C = np.zeros((len(freqs), K, n_h.max()), complex)
    for i, c in enumerate(coefs):
        C[i, :, :n_h[i]] = c
    P = None
    if cpl is not None:                                               # cavity modal pressures (B)
        from loudpy.physics.room import modal_denominator
        D = 1.0 / modal_denominator(kappa2, 2 * np.pi * np.asarray(freqs, float) / scene.c, eta)
        P = -scene.rho * (2 * np.pi * freqs[:, None, None]) ** 2 * D[:, :, None] * \
            np.einsum("fsk,sa->fak", q[:, :S.shape[0], :], S)
    Y, W, more = drive.weights(q)
    blocks = []
    for k_, (bi, sel) in enumerate(bmap):
        basis = {"fields": {}, "extra": {"q": [q[sel][:, :, k] for k in range(K)],
                                         "dtn": [C[sel][:, k, :] for k in range(K)]}}
        if P is not None:
            basis["extra"]["P_cavity"] = [P[sel][:, :, k] for k in range(K)]
        extra = {"dtn_n": n_h[sel], "iters": iters[sel], **({"mobility": Y[sel]} if Y is not None else {}),
                 **{n: v[sel] for n, v in more.items()}}
        if writer is not None:
            for name, v in {**extra, "weights": W[sel]}.items():
                writer.extra(wblocks[k_], name, v)
            for name, arrays in basis["extra"].items():
                for kk, v in enumerate(arrays):
                    writer.extra(wblocks[k_], name if kk == 0 else f"{name}@{kk}", v)
        blocks.append(Block({"air": _fe_mesh(bands[k_][2])}, freqs[sel], {}, extra,
                            {**_mesh_meta(scene.band_meshes[bi]["path"]), "basis": basis_meta},
                            f"{scene.band_meshes[bi]['f_hi']:.0f}Hz", {}, basis).driven(W[sel]))
    log(f"  sweep: {len(freqs)} frequencies in {(time.time() - t0) / 60:.1f} min "
        f"(GMRES iterations: mean {iters.mean():.0f}, max {iters.max()})")
    if writer is not None:
        writer.close(attachments=attachments, meta=meta, described=finish(study, SceneResults([], meta, {})))
        return load(store)                                            # fields read lazily from the file
    res = finish(study, SceneResults(blocks, meta, {}))
    res.attachments = attachments
    return res


def solve(study, freqs, store=None, chunk_hz=50.0, rtol=1e-7, log=None):
    """Frequency response of a scene in its configuration (cavity, cavity + exterior, merged, a room); the 3D
    pressure field is streamed to `store` when given. Returns SceneResults."""
    if log is None:                                   # progress messages: logger "loudpy"
        from loudpy._log import info as log
    from loudpy.physics import electric
    scene = study.model
    if scene.folder is None:
        raise StateError("mesh the scene first: scene.mesh(folder)")
    freqs = np.atleast_1d(np.asarray(freqs, float))
    _check_frequencies(scene, freqs)
    check_bases(scene, freqs, log)
    drivers = multidriver(scene)
    drive = _Drive(scene, study, freqs, drivers)
    config = scene.configuration
    meta = dict(study="FrequencyResponse", scene=True, configuration=config, drive=repr(study.drive),
                motors=electric.motors_to_meta(electric.motors_of(drive.circuit)))
    t0 = time.time()
    S, R = np.zeros((len(drivers), 0)), np.zeros((len(drivers), len(drivers)))
    kappa2, eta, cav, cpl = np.zeros(0), 0.0, None, None
    if scene._cavity is not None:
        cav = cavity_modes(scene)
        cpl = cavity_coupling(scene, drivers, cav)
        S, R, kappa2, eta = cpl.S, cpl.R, cav.kappa2, scene._cavity.eta
        log(f"  cavity: {len(cav.nodes)} nodes, {len(kappa2)} modes, wet areas "
            f"{np.round(np.array(cpl.wet_areas) * 1e4, 1)} cm² ({time.time() - t0:.0f} s)")
    walls_m = None
    if config == "merged" and scene._walls is not None:             # walls in the one air domain (no cavity)
        walls_m = scene_walls(scene, None)
        log(f"  walls: {len(walls_m.walls.nodes)} shell nodes, {len(walls_m)} modes up to "
            f"{walls_m.freq[-1] if len(walls_m) else 0:.0f} Hz")
    attachments = _air_attachments(scene, drivers, drive, cav, cpl, walls_m, log)
    if config in ("cavity+room", "room"):                             # the room's modes on the drivers' front
        return _solve_rooms(scene, study, freqs, drivers, drive, cpl, kappa2, eta, meta, attachments, store, t0, log)
    if config == "cavity":                                          # A: no FE air
        q, P = cpl.forced(freqs, drive.F)                            # (n_f, n_y, K), (n_f, n_a, K)
        return _one_block(study, freqs, drive, {"q": q, "P_cavity": P}, meta, attachments, store)
    return _solve_fe_air(scene, study, freqs, drivers, drive, cpl, walls_m, S, R, kappa2, eta, meta, attachments,
                         store, chunk_hz, rtol, t0, log)


def coupled_modes(study, f_max=None):
    """Coupled driver + cavity modes (configuration cavity): ModeResults with q and P per mode."""
    from loudpy.results.results import Block, ModeResults
    scene = study.model
    if scene.configuration != "cavity":
        raise NotImplementedError("lp.Modes on a scene: the cavity configuration (drivers + cavity modes)")
    if f_max is not None:                                             # (modes above a basis's cut-off: refused)
        check_bases(scene, [f_max], _log_info)
    drivers = multidriver(scene)
    cav = cavity_modes(scene)
    cpl = cavity_coupling(scene, drivers, cav)
    s, Xq, XP = cpl.coupled_modes(f_max=f_max)
    f = s.imag / (2 * np.pi)
    zeta = -s.real / np.abs(s)
    block = Block({}, f, {}, {"zeta": zeta, "s": s, "q": Xq.T, "P": XP.T}, {"configuration": "cavity"}, "coupled")
    res = ModeResults([block], dict(study="Modes", scene=True), {})
    res.attachments = _attachments(scene, drivers)
    res.attachments["cavity"] = dict(nodes=cav.nodes, tets=cav.tets, psi=cav.psi.astype(np.float32),   # (each mode's
                                     kappa2=cav.kappa2, meta=dict(f_max=scene._cavity.f_max,          #  pressure: P ψ)
                                                                  volume=float(cav.volume)))
    if cpl.walls is not None:
        res.attachments["walls"] = _wall_attachment(cpl.walls, len(drivers))
    return res


def air_modes(study: Study, f_max: float | None = None) -> ModeResults:
    """The rigid-wall modes of the scene's air (physics "acoustic"): one block per air it has — "cavity" (its
    cavity basis) and "room" (the room's, to modes_to × f_max) — each mode's pressure shape "p" (ψ, ψᵀMψ = I) on the
    air's mesh (TET10), the modes up to f_max (None: the whole basis)."""
    from loudpy.results.results import Block, ModeResults
    scene = cast("Scene", study.model)                              # (a scene study: Modes checked it)
    inside, outside = scene.air_choice
    airs = [("cavity", cavity_modes)] * (inside == "modes") + [("room", room_modes)] * (outside == "room")
    if not airs:
        raise ModelError("lp.Modes(scene, physics='acoustic'): the rigid-wall modes of the scene's closed air — it has "
                         "neither a cavity nor a room (scene.cavity(…), scene.room(…))")
    if f_max is not None:                                             # (modes above a basis's cut-off: refused)
        check_bases(scene, [f_max], _log_info)
    blocks = []
    for name, get in airs:
        air = get(scene)
        keep = air.freqs <= (f_max * (1 + 1e-12) if f_max is not None else np.inf)
        mesh = Mesh(np.arange(len(air.nodes)), air.nodes, {name: MeshGroup(name, 3, "tet10", air.tets)})
        blocks.append(Block({name: mesh}, air.freqs[keep], {"p": air.psi[:, keep].T},
                            {"zeta": np.zeros(int(keep.sum()))}, {"physics": "acoustic", "air": name}, name))
    return ModeResults(blocks, dict(study="Modes", scene=True, physics="acoustic"), {})


def wall_modes(study, f_max=None):
    """In-vacuo modes of the scene's elastic walls: ModeResults with the normal displacement "u_n" and the
    translations "u" on the shell mesh (group "walls", TRI3)."""
    from loudpy.results.results import Block, ModeResults
    scene = study.model
    if scene._walls is None:
        raise ModelError("the scene has no elastic walls: call scene.walls(…)")
    cut = scene.walls_f_max()
    if f_max is not None and cut is not None and cut < f_max * (1 - 1e-9):
        raise ModelError(f"wall modes up to {f_max:g} Hz, above where the walls' modes stop ({cut:g} Hz): raise "
                         f"walls(f_max=…)")
    w = scene_walls(scene, cavity_modes(scene) if scene._cavity is not None else None)
    keep = w.freq <= (f_max if f_max is not None else np.inf)
    groups = {"walls": MeshGroup("walls", 2, "tri3", w.walls.cells)}
    if w.labels is not None:                                      # one group per panel
        lab = np.asarray(w.labels).astype(str)
        for p in sorted(set(lab.tolist()), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0, x)):
            groups[f"panel {p}"] = MeshGroup(f"panel {p}", 2, "tri3", w.walls.cells[lab == p])
    mesh = Mesh(np.arange(len(w.walls.nodes)), w.walls.nodes, groups)
    U = w.translations()[keep]
    block = Block({"walls": mesh}, w.freq[keep], {"u": U, "u_n": w.normal()[keep]},
                  {"zeta": w.zeta[keep], "volume_disp": w.volume_disp[keep]}, {"physics": "walls"}, "walls")
    return ModeResults([block], dict(study="Modes", scene=True, physics="walls"), {})
