"""
Scene: placed drivers in a 3D cabinet, with the air around them.

    def cabinet(occ):                                     # gmsh OCC, called once per mesh
        return lp.Cabinet(inner=add_box(occ, Z_B), cuts=[brace(occ)], outer=add_box(occ, Z_F))

    scene = lp.Scene(cabinet, drivers=[hp.place("main", at=(X0, Y0))])
    scene.cavity(mesh_size=(0.003, 0.012), f_max=6000)        # A: cabinet air as cavity modes
    scene.exterior(ground="y", bands=[(20, 1000), (1000, 2000)])   # + B: outside air, FE + exact DtN
    #  or  scene.merged(ground="y", bands=[…])                 # C: one air domain inside + outside
    scene.mesh("meshes")

Configurations
  A  cavity()                 cabinet air as rigid-wall cavity modes; the driver fronts in vacuo
  B  cavity() + exterior()    the same, plus the air outside (P2 FE, half-space DtN on a hemisphere
                              centred on the ground), loading the driver fronts
  C  merged()                 one FE air domain: inside of the cabinet + its openings + outside;
                              every driver wetted on both faces

The cabinet builder returns a Cabinet:
  inner     the inside air volume before the drivers are cut out (A, C)
  cuts      solids removed from the inside air (braces, panels, port tube walls)
  outer     the outer solid of the cabinet (B, C)
  openings  air volumes joining inside and outside (port bore, mouth slot) (C)
Scene adds the driver cut-outs (rear profiles, closed by a lid at the cone foot), the driver plugs
on the front (front profiles), the hemisphere, the classification of the wet surfaces per driver,
and the meshes (one per frequency band for the FE air, sized per wavelength).
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from loudpy.errors import MeshError, ModelError, StateError
from loudpy.geometry.gmsh_session import gmsh_module
from loudpy.geometry.mesh_files import same_signature, write_sidecar
from loudpy.geometry.naming import FRONT, driver_surface
from loudpy.model.materials import Material, materials

if TYPE_CHECKING:
    from loudpy.geometry.selectors import Box as SelectorBox
    from loudpy.model.damping import Damping
    from loudpy.model.parameters import Parameters
    from loudpy.physics.exterior import HalfSpaceDtN
    from loudpy.results.data import PathLike
    from loudpy.scene.cabinets import CabinetLike, Panel
    from loudpy.scene.driver import Driver, PlacedDriver
    from loudpy.scene.rooms import Box as RoomBox
    from loudpy.scene.rooms import Step as RoomStep

log = logging.getLogger("loudpy")

AXES = {"x": 0, "y": 1, "z": 2}


def _frames_of_mounted(occ, drivers) -> list:
    """The frames of the mounted drivers (lp.Mount) as solids cut from the inside air: a cylinder as wide as the
    hole, from the baffle plane out (the inside air ends on the baffle, as in front of an unmounted driver)."""
    out = []
    for d in drivers:
        m = getattr(d, "mount", None)
        if m is None:
            continue
        r = m.hole_radius(d.driver) if m.type != "rear" else float(d.driver.r_rear) + m.clearance(d.driver)
        a, o = np.asarray(d.frame.rotation, float)[:, 2], np.asarray(d.frame.origin, float)
        z0, z1 = float(d.driver.z_baffle), _z_top(d)
        out.append(occ.addCylinder(*(o + z0 * a), *((z1 - z0) * a), r))
    return out


def _z_top(d):
    """Up to where a driver's body is cut from the inside air: a mounted driver (lp.Mount) may sit inside the cavity
    (rear-mounted, tilted, a thin panel): the column in front of its rear profile, out through the panel (no cap
    of the cut-out meets the panel's inner face at a slant); else the default."""
    if getattr(d, "mount", None) is None:
        return None
    rear = np.vstack(d.driver.rear_cutout)
    r = max(d.driver.r_rear, d.driver.r_front)
    return float(max(rear[:, 1].max(), d.driver.z_front)) + 0.1 + 2 * r


def code_signature(fn) -> str:
    """What a cabinet builder (Python code) gives depends on (loudpy.geometry.sources.code_digest)."""
    from loudpy.geometry.sources import code_digest
    return code_digest(fn)


@dataclass
class Cabinet:
    """
    What a cabinet builder returns (OCC volume tags):
      inner         the air inside the cabinet (before the drivers are cut out)
      cuts          solids removed from the inside air (braces, panels, port tube walls…)
      outer         the outer envelope of the cabinet (exterior and merged air)
      openings      solids joining the inside air to the outside (ports, slots; merged air)
      opening_size  mesh size on the walls around the openings [m] (None: the default sizes);
                    those faces form the group "openings" (within opening_margin of an opening)
    """
    inner: int | list[int] | None = None    # (several inside voids: a list, one per sealed chamber)
    cuts: list = field(default_factory=list)
    outer: int | None = None
    openings: list = field(default_factory=list)
    opening_size: float | None = None
    opening_margin: float = 0.005


OPEN_WITH_CAVITY = ("the cabinet has {n} opening(s) (ports, slots): cavity modes are those of a closed inside air, "
                    "its openings would be closed — use merged() (one air: the inside, the openings, the outside) or "
                    "room() without cavity() (one air: the inside, the openings, the room)")


def known_openings(cabinet) -> list:
    """The openings a cabinet declares before it is built: an lp.cabinets.Box's ports, an lp.cabinets.Step's
    openings ([] for a builder function: its openings are known when it is built)."""
    return list(getattr(cabinet, "ports", ()) or ()) + list(getattr(cabinet, "openings", ()) or ())


def _n_voids(cab) -> int:
    """How many inside voids a cabinet has (several: sealed chambers beside the main inside air)."""
    return len(cab.inner) if isinstance(cab.inner, list) else 1


AIR_TABLE = {                                            # (inside, outside) → (configuration, what it is)
    ("modes", "none"): ("cavity", "the inside air as its modes, no outside air (the drivers' fronts in vacuo)"),
    ("modes", "open"): ("cavity+exterior", ("the inside air as its modes, the outside as FE air bounded by the exact "
                                           "radiation condition (sealed boxes)")),
    ("none", "open"): ("exterior", "the outside air only (FE + exact radiation), the inside not modelled"),
    ("joined", "open"): ("merged", "one FE air inside, through the openings and outside (vented boxes)"),
    ("modes", "room"): ("cavity+room", "the inside air as its modes, a closed room's air as its modes"),
    ("joined", "room"): ("room", "one air inside, through the openings and in a closed room, as the room's modes"),
}
CONFIGURATION_AIRS = {c: pair for pair, (c, _) in AIR_TABLE.items()}
INSIDE = ("modes", "joined", "none")                     # the inside air: its modes, one air with the outside, none
OUTSIDE = ("none", "open", "room")                       # the outside air: none, FE + exact radiation, a room's modes
WALLED = ("cavity", "cavity+exterior", "merged")         # the configurations elastic walls work in

PARTS = ("walls", "openings", "ground")                  # parts an air mesh is sized on, besides each driver


@dataclass
class _Selection:
    """A named place in the airs (Scene.selection): the faces (of="surfaces") or tetrahedra (of="volume") inside box
    (an lp.Box; None: everywhere), of the named surfaces only when given."""
    box: Any = None
    of: str = "surfaces"
    surfaces: tuple | None = None

    def __post_init__(self):
        from loudpy.geometry.selectors import Box
        if self.of not in ("surfaces", "volume"):
            raise ModelError(f"selection: of= 'surfaces' or 'volume', got {self.of!r}")
        if self.box is not None and not isinstance(self.box, Box):
            raise ModelError(f"selection: box= an lp.Box(x=…, y=…, z=…), got {self.box!r}")
        if self.box is not None and set(self.box.bounds) - {"x", "y", "z"}:
            raise ModelError(f"selection: a scene's box takes x=, y=, z= (got {sorted(self.box.bounds)})")
        if self.of == "volume" and self.box is None:
            raise ModelError("selection: of='volume' needs a box (the part of the air it names)")
        if self.of == "volume" and self.surfaces:
            raise ModelError("selection: surfaces= names faces: not with of='volume'")
        if self.box is None and not self.surfaces:
            raise ModelError("selection: give a box, surfaces, or both")

    def data(self) -> dict:
        """As plain data, kept with the results (its box: {axis: [min or None, max or None]})."""
        box = None if self.box is None else {k: [None if not np.isfinite(v) else float(v) for v in lohi]
                                             for k, lohi in self.box.bounds.items()}
        return {"of": self.of, "box": box, "surfaces": list(self.surfaces) if self.surfaces else None}


@dataclass
class _Size:
    """An air element size on a part's faces (Scene.mesh_size): size [m], near (d_near, d_far) [m] or None (the
    air's own)."""
    size: float                                          # (or an lp.P)
    near: tuple | None = None

    def __post_init__(self):
        if isinstance(self.size, (int, float)) and not self.size > 0:
            raise ModelError(f"mesh_size: size must be > 0 m, got {self.size!r}")
        if self.near is not None:
            self.near = tuple(self.near)
            if len(self.near) != 2:
                raise ModelError(f"mesh_size: near=(d_near, d_far) [m], got {self.near!r}")


def _checked(owner: str, **values) -> None:
    """Each value of a setting in its valid range (loudpy.checks: refused with the range, unusual ones warned):
    {name: (value, kind)}; a parameter (lp.P) is checked once resolved, a tuple element by element."""
    from loudpy.checks import check
    for name, (v, kind) in values.items():
        for x in (v if isinstance(v, (tuple, list)) else (v,)):
            if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
                check(x, kind, f"{owner}({name}=…)")


@dataclass
class _Cavity:
    mesh_size: tuple = (0.003, 0.012)      # (near the drivers, far) [m]
    near: tuple = (0.005, 0.06)            # size ramp distances from the drivers [m]
    f_max: float = 6000.0                  # cavity modes kept [Hz]
    eta: float = 0.0                       # modal loss factor of the cavity
    file: str = "cavity.msh"
    cache_modes: bool = True               # keep the cavity modes next to the mesh (<mesh>_modes.h5)

    def __post_init__(self):
        _checked("scene.cavity", mesh_size=(self.mesh_size, "mesh_size"), near=(self.near, "length"),
                 f_max=(self.f_max, "frequency_positive"), eta=(self.eta, "loss_factor"))


@dataclass
class _Walls:
    material: object = "MDF"               # library name or lp.Material (solid)
    thickness: float | None = 0.018        # [m] (None: each panel's measured on the cabinet)
    damping: object = None                 # lp.Rayleigh() (None), lp.Hysteretic(), lp.Undamped()
    fixed: object = "joined"               # "joined" (held where the walls end), "edges" (every panel clamped), f(pts)
    f_max: float | None = None             # wall modes kept [Hz] (None: the cavity's f_max)
    angle: float = 30.0                    # a fold sharper than this is a panel edge [deg]
    panels: dict | None = None             # {panel key: lp.cabinets.Panel} (a STEP solid's index, a Box side)
    mesh_size: tuple | None = None         # merged air: (near the drivers, far) [m] of the shells' inside-air mesh

    def __post_init__(self):
        _checked("scene.walls", thickness=(self.thickness, "thickness"), f_max=(self.f_max, "frequency_positive"),
                 mesh_size=(self.mesh_size, "mesh_size"), angle=(self.angle, "positive"))


OPEN_SHAPES = ("hemisphere", "sphere")
BAFFLES = ("none", "infinite")


@dataclass
class _OpenAir:
    kind: str                              # "exterior" or "merged"
    ground: str = "y"
    level: float = 0.0
    margin: float = 0.05                   # the bound's radius beyond the structure [m]
    bands: list = field(default_factory=lambda: [(20.0, 1000.0)])
    points_per_wavelength: float = 4.0
    max_size: float = 0.06
    driver_size: float = 0.003
    near: tuple = (0.004, 0.08)
    plug_from: float = 0.0                 # local z where the driver plug starts (exterior)
    file: str = "{kind}_{f_hi:.0f}Hz.msh"
    shape: str = "hemisphere"              # "hemisphere" on the rigid ground, or "sphere" (free space)
    truncation: str = "dtn"                # "dtn" (exact) or "abc" (local absorbing condition: cheaper, approximate)
    baffle: str = "none"                   # "infinite": the ground is the drivers' front plane (an infinite baffle)

    def element_size(self, f_hi: float, c: float) -> float:
        """The largest element of the band up to f_hi [m]: points_per_wavelength per wavelength at f_hi, at most
        max_size (the one place it is written: the meshes, the study's description, the interface's estimates)."""
        return min(self.max_size, c / f_hi / self.points_per_wavelength)

    def __post_init__(self):
        from loudpy.physics.exterior import TRUNCATIONS
        if self.shape not in OPEN_SHAPES:
            raise ModelError(f"the open air's shape: one of {OPEN_SHAPES}, got {self.shape!r}")
        if self.truncation not in TRUNCATIONS:
            raise ModelError(f"the open air's truncation: one of {TRUNCATIONS}, got {self.truncation!r}")
        if self.baffle not in BAFFLES:
            raise ModelError(f"baffle: one of {BAFFLES}, got {self.baffle!r}")
        if self.baffle != "none" and self.shape == "sphere":
            raise ModelError("an infinite baffle bounds a half space: shape 'hemisphere'")
        _checked(f"scene.{self.kind}", margin=(self.margin, "length"),
                 points_per_wavelength=(self.points_per_wavelength, "elements_per_wavelength"),
                 max_size=(self.max_size, "mesh_size"), driver_size=(self.driver_size, "mesh_size"),
                 near=(self.near, "length"))
        bands = [tuple(b) for b in self.bands]
        if not bands or any(len(b) != 2 for b in bands):
            raise ModelError(f"scene.{self.kind}(bands=…): a list of (f_lo, f_hi) [Hz], got {self.bands!r}")
        if all(isinstance(x, (int, float, np.integer, np.floating)) for b in bands for x in b):
            for lo, hi in bands:
                _checked(f"scene.{self.kind}", bands=((lo, hi), "frequency_positive"))
                if not lo < hi:
                    raise ModelError(f"scene.{self.kind}(bands=…): each band from its lower to its upper frequency, "
                                     f"got ({lo:g}, {hi:g})")
            for (_, hi), (lo, _) in itertools.pairwise(bands):
                if not np.isclose(hi, lo, rtol=1e-9):
                    raise ModelError(f"scene.{self.kind}(bands=…): each band starts where the one before ends, in "
                                     f"order — {hi:g} Hz then {lo:g} Hz leaves {'a gap' if lo > hi else 'an overlap'}")


@dataclass
class _RoomAir:
    room: RoomBox | RoomStep               # lp.rooms.Box / lp.rooms.Step
    f_max: float = 300.0                   # the top frequency of the responses [Hz]
    modes_to: float = 1.5                  # room modes kept up to modes_to × f_max
    eta: float = 0.0                       # modal loss factor of the room's air (besides its walls)
    mesh_size: tuple | None = None         # (near the drivers, far) [m]; None: (4 mm, a quarter of the top mode's λ)
    near: tuple = (0.01, 0.15)             # size ramp distances from the drivers [m]
    file: str = "room.msh"
    cache_modes: bool = True               # keep the room modes next to the mesh

    def __post_init__(self):
        _checked("scene.room", f_max=(self.f_max, "frequency_positive"), modes_to=(self.modes_to, "positive"),
                 eta=(self.eta, "loss_factor"), mesh_size=(self.mesh_size, "mesh_size"), near=(self.near, "length"))
        if isinstance(self.modes_to, (int, float)) and self.modes_to < 1.0:
            raise ModelError(f"scene.room(modes_to={self.modes_to:g}): the room modes are kept up to modes_to × f_max, "
                             f"at least f_max (≥ 1)")

    def sizes(self, c: float) -> tuple:
        """(near the drivers, far) mesh sizes [m]."""
        if self.mesh_size is not None:
            return tuple(float(x) for x in self.mesh_size)
        return 0.004, c / (self.modes_to * self.f_max) / 4.0



def _given[T](value: T | None, what: str) -> T:
    """A setting a meshing step needs — its caller checked the configuration, so a missing one is a bug: said."""
    if value is None:
        raise StateError(f"the scene has no {what} setting here (configure the scene first)")
    return value

class Scene:
    """Drivers placed in a 3D cabinet, with the air as cavity modes, exterior FE/DtN, or one merged domain.

        scene = lp.Scene(cabinet, [hp.place("main", at=(x0, y0))])
        scene.cavity(...) / scene.exterior(...) / scene.merged(...)
        scene.mesh(folder)"""
    def __init__(self, cabinet: CabinetLike, drivers: Iterable[PlacedDriver], air: str | Material = "Air",
                 parameters: Parameters | None = None) -> None:
        """cabinet: callable(occ) → Cabinet, or cabinet(occ, p) receiving the parameters;
        drivers: PlacedDriver list (Driver.place);
        air: a fluid of the material library or an lp.Material (lp.air(temperature=…, humidity=…));
        parameters: lp.Parameters referred to by lp.P(name) in the settings and by cabinet(occ, p)."""
        from loudpy.model.parameters import Parameters
        self.parameters = parameters if parameters is not None else Parameters()
        air = air if isinstance(air, Material) else materials[air]
        if air.kind != "fluid":
            raise ModelError(f"Scene air: {air.name!r} is a {air.kind}, not a fluid")
        air.require("rho", "c")
        self.air = air
        # (copies: a mount sets their frames, so two scenes of one driver list never move each other's drivers)
        self.drivers: list[PlacedDriver] = [copy.copy(d) for d in drivers]
        if hasattr(cabinet, "for_drivers"):                       # lp.cabinets: the drivers set the front
            cabinet = cabinet.for_drivers(self.drivers)
        elif any(getattr(d, "mount", None) is not None for d in self.drivers):
            raise ModelError("lp.Mount places a driver on a panel of an lp.cabinets.Box; with a cabinet builder or a "
                             "STEP cabinet, place it with at= / axis=")
        self.cabinet = cabinet
        names = [d.name for d in self.drivers]
        if len(set(names)) != len(names):
            raise ModelError(f"driver names must be unique: {names}")
        self._cavity_spec: _Cavity | None = None         # the settings as given — their one source (may hold lp.P):
        self._open_spec: _OpenAir | None = None          # _cavity, _open, _walls, _room are these resolved (the
        self._walls_spec: _Walls | None = None           # parameters' values), derived when read (_resolved)
        self._room_spec: _RoomAir | None = None
        self._sizes_spec: dict = {}                       # {part: _Size}: mesh_size(on=…), every air mesh
        self._selections_spec: dict = {}                  # {name: _Selection}: selection(…), places in the airs
        self._overrides: dict = {}                        # (a resolved setting replaced while a mesh is built)
        self.folder: Path | None = None
        self.room_mesh: Path | None = None
        self.cavity_mesh: Path | None = None
        self.walls_mesh: Path | None = None                               # the inside air for the shells (merged)
        self.band_meshes: list[dict] = []
        self.hemisphere: dict | None = None
        self._keep: tuple = ()                                            # meshes used as they are (keep())

    # ── the settings: as given (…_spec, the one source) and resolved (lp.P → values), derived and cached ─────────────
    def _resolved(self, key: str):
        """One setting with the parameters' values (lp.P resolved): "cavity", "open", "walls", "room" or "sizes" —
        derived from the setting as given, computed again when it or a parameter changes (never a second copy kept
        by hand); each on its own (a setting that cannot be resolved does not stop the others being read)."""
        if key in self._overrides:
            return self._overrides[key]
        from loudpy.model.parameters import resolve
        spec: Any = {"cavity": self._cavity_spec, "open": self._open_spec, "walls": self._walls_spec,
                     "room": self._room_spec, "sizes": self._sizes_spec}[key]
        params = tuple(sorted((k, repr(v)) for k, v in dict(self.parameters).items()))
        cache = self.__dict__.setdefault("_resolved_cache", {})
        hit = cache.get(key)
        if hit is None or hit[0] is not spec or hit[1] != params:
            value = {k: resolve(v, self.parameters) for k, v in spec.items()} if key == "sizes" else \
                resolve(spec, self.parameters)
            hit = cache[key] = (spec, params, value)
        return hit[2]

    @property
    def _sizes(self) -> dict:
        return self._resolved("sizes")

    @property
    def _cavity(self) -> _Cavity | None:
        return self._resolved("cavity")

    @property
    def _open(self) -> _OpenAir | None:
        return self._resolved("open")

    @property
    def _walls(self) -> _Walls | None:
        return self._resolved("walls")

    @property
    def _room(self) -> _RoomAir | None:
        return self._resolved("room")

    @property
    def rho(self) -> float:
        """Density of the air [kg/m³]."""
        return float(self.air.rho)  # type: ignore[arg-type]   # required at construction (air.require)

    @property
    def c(self) -> float:
        """Speed of sound in the air [m/s]."""
        return float(self.air.c)  # type: ignore[arg-type]

    # ── ready-made scenes ──────────────────────────────────────────────────
    @staticmethod
    def _placed(driver, at, name):
        from loudpy.scene.driver import PlacedDriver
        if isinstance(driver, PlacedDriver):
            return [driver]
        if isinstance(driver, (list, tuple)) and driver and all(isinstance(d, PlacedDriver) for d in driver):
            return list(driver)
        if at is None:
            raise ModelError("give the driver's position at=(x, y) on the front face (or placed drivers)")
        return [driver.place(name, at=at)]

    @staticmethod
    def bands(f_max: float, width: float = 1000.0, f_min: float = 20.0) -> list:
        """Frequency bands of the FE air meshes up to f_max: [(20, 1000), (1000, 2000), …] [Hz]."""
        edges = [f_min] + list(np.arange(width, f_max, width)) + [f_max]
        return [(float(a), float(b)) for a, b in itertools.pairwise(edges) if b > a]

    @classmethod
    def sealed_box(cls, cabinet: CabinetLike, driver: Driver | PlacedDriver | Sequence[PlacedDriver],
                   at: Sequence[float] | None = None, *, f_max: float = 3000.0, radiating: bool = False,
                   ground: str = "y", eta: float = 0.02, air: str | Material = "Air", name: str = "main",
                   cavity_file: str = "cavity.msh", air_file: str = "exterior_{f_hi:.0f}Hz.msh") -> Scene:
        """
        A driver in a closed cabinet: the inside air as cavity modes (to 2 f_max, loss factor eta); radiating=True
        adds the outside air on a rigid ground (FE + exact half-space DtN, 1 kHz bands to f_max). cabinet: an
        lp.cabinets.Box / Step or a builder; driver: an lp.Driver placed at `at` (x, y), or placed drivers. Mesh
        it with scene.mesh(folder).
            scene = lp.Scene.sealed_box(lp.cabinets.Box(0.2, 0.3, 0.18), hp, at=(0.1, 0.19), radiating=True)
        """
        scene = cls(cabinet, cls._placed(driver, at, name), air=air)
        scene.cavity(mesh_size=(0.003, 0.012), f_max=2 * f_max, eta=eta, file=cavity_file)
        if radiating:
            scene.exterior(ground=ground, bands=cls.bands(f_max), points_per_wavelength=4.5, max_size=0.06,
                           driver_size=0.003, margin=0.05, file=air_file)
        return scene

    @classmethod
    def vented_box(cls, cabinet: CabinetLike, driver: Driver | PlacedDriver | Sequence[PlacedDriver],
                   at: Sequence[float] | None = None, *, f_max: float = 3000.0, ground: str = "y",
                   air: str | Material = "Air", name: str = "main", air_file: str = "air_{f_hi:.0f}Hz.msh") -> Scene:
        """
        A driver in an open cabinet (ports, slots, a transmission line): one FE air domain inside, through the
        openings and outside on a rigid ground (exact half-space DtN), 1 kHz bands to f_max; every driver wetted
        on both faces. cabinet: an lp.cabinets.Box with ports / Step with openings, or a builder.
            scene = lp.Scene.vented_box(lp.cabinets.Box(0.2, 0.3, 0.18, wall=0.015, ports=[port]), hp, at=(0.1, 0.19))
        """
        if not known_openings(cabinet):
            raise ModelError("Scene.vented_box: this cabinet has no openings (ports, slots) — one air through them "
                             "needs some; a sealed box is Scene.sealed_box (its inside as modes)")
        scene = cls(cabinet, cls._placed(driver, at, name), air=air)
        scene.merged(ground=ground, bands=cls.bands(f_max), points_per_wavelength=4.0, max_size=0.06,
                     driver_size=0.003, margin=0.05, file=air_file)
        return scene

    # ── default views ──────────────────────────────────────────────────────
    def bounds(self) -> np.ndarray:
        """(2, 3) lower and upper corners of the cabinet's outer solid and the drivers [m]."""
        g, occ, cab = self._start("bounds")
        tag = cab.outer if cab.outer is not None else cab.inner
        b = np.array(occ.getBoundingBox(3, tag if not isinstance(tag, list) else tag[0])).reshape(2, 3)
        g.clear()
        pts = np.vstack([b] + [d.outline_points() for d in self.drivers])
        return np.array([pts.min(axis=0), pts.max(axis=0)])

    def cameras(self) -> dict:
        """Default cameras of the scene's 3D views (lp.plot.default_cameras of its bounds and drivers)."""
        from loudpy import hooks  # (loudpy.plot: called by name)
        return hooks.call("plot.default_cameras", self.bounds(), [d.frame.origin for d in self.drivers])

    def parts(self) -> list[str]:
        """The parts whose faces an air mesh can be sized on (mesh_size): each driver (by name), "walls" (the
        cabinet's faces), "openings" (the faces around ports and slots, an lp.cabinets cabinet that has some),
        "ground" (an outside air standing on the ground)."""
        out = [d.name for d in self.drivers] + ["walls"]
        from loudpy.scene.cabinets import Box
        if isinstance(self.cabinet, Box):                              # (a STEP cabinet: "panel <solid index>")
            out += [f"panel {p}" for p in ("front", "back", "left", "right", "top")] + \
                (["panel bottom"] if self.cabinet.bottom else [])
        if known_openings(self.cabinet):
            out.append("openings")
        if self._open_spec is not None and self._open_spec.shape == "hemisphere":
            out.append("ground")
        return out

    def mesh_size(self, on: str, size: float | None = None, near: Sequence[float] | None = None) -> Scene:
        """
        The air's element size on the faces of one part, in every air mesh that has them (the inside air's modes,
        the outside or merged air, the room): on = a driver's name, "walls" (the cabinet's faces), a panel of the
        cabinet ("panel back": a Box's side, "panel 0": a STEP wall solid — its inner and outer faces, as
        walls(panels=…) names them; with "walls" too, the smaller size wins), "openings" (the faces around ports and slots) or "ground";
        size [m] held to near[0] from the faces, then growing to that
        mesh's far size at near[1] (default: that air's near=). It replaces the air's own size there (driver_size,
        a driver's mesh_size, the cabinet's port_size); size=None: back to them. lp.P values welcome.
            scene.mesh_size("tweeter", 0.0015)                    # finer on the tweeter, in every air
            scene.mesh_size("walls", 0.008, near=(0.0, 0.04))
        """
        names = [d.name for d in self.drivers]
        if on not in names and on not in PARTS and not str(on).startswith("panel "):
            raise ModelError(f"mesh_size: on= a driver ({', '.join(names) or 'none placed'}), one of "
                             f"{', '.join(PARTS)} or a panel (\"panel back\", \"panel 0\"), got {on!r}")
        sizes = dict(self._sizes_spec)
        if size is None:
            sizes.pop(on, None)
        else:
            sizes[on] = _Size(size, None if near is None else tuple(near))
        self._sizes_spec = sizes
        return self

    def selection(self, name: str, box: SelectorBox | None = None, of: str = "surfaces",
                  surfaces: Sequence[str] | None = None) -> Scene:
        """
        A named place in the airs for plots and exports — lp.On(name): its points, its mean or its integral over its
        area or volume — with no physics and the meshes unchanged; found on whichever air mesh a field lies on (each
        band of the outside air, the cavity, the room). of="surfaces": the faces inside `box` (lp.Box(x=, y=, z=):
        a range (min, max) or a value each; a value is a plane), of the named surfaces only when given (surfaces=:
        "walls", "openings", "ground", a driver's name …); of="volume": the tetrahedra inside box. The name alone:
        the selection removed.
            scene.selection("port_mouth", lp.Box(x=(0.05, 0.10), y=(0.0, 0.05), z=0.25))
            scene.selection("around_the_woofer", lp.Box(x=(0.0, 0.3), y=(0.0, 0.3), z=(0.25, 0.4)), of="volume")
        """
        if not isinstance(name, str) or not name.strip():
            raise ModelError(f"selection: a name, got {name!r}")
        if name in [d.name for d in self.drivers] or name in PARTS:
            raise ModelError(f"selection: {name!r} already names a part of the scene: give it another name")
        chosen = dict(self._selections_spec)
        if box is None and not surfaces and of == "surfaces":         # (the name alone: removed)
            chosen.pop(name, None)
        else:
            chosen[name] = _Selection(box, of, tuple(surfaces) if surfaces else None)
        self._selections_spec = chosen
        return self

    @property
    def selections(self) -> dict:
        """What selection() named: {name: {"of", "box", "surfaces"}} (plain data)."""
        return {k: v.data() for k, v in self._selections_spec.items()}

    @property
    def mesh_sizes(self) -> dict:
        """What mesh_size() set on each part, as given — {part: (size, near or None)}."""
        return {k: (v.size, v.near) for k, v in self._sizes_spec.items()}

    def _panel_surfaces(self, vols) -> dict:
        """{"panel <key>": [surface tags]}: the faces of the air volumes on the cabinet's panels a size is set on
        (mesh_size), labelled by the cabinet itself (wall_panels: a Box's sides, a STEP wall solid's index; a Box's
        outer faces by locate) — sets of surfaces for the size field, not physical groups."""
        wanted = {p for p in self._sizes if str(p).startswith("panel ")}
        cab = self._cabinet()
        if not wanted or not hasattr(cab, "wall_panels"):
            return {}
        g = gmsh_module()
        g.model.occ.synchronize()
        faces = sorted({abs(t) for _, t in g.model.getBoundary([(3, v) for v in vols], combined=False,
                                                                 oriented=False)})
        centers, normals = [], []
        for t in faces:                                               # each face's centre, its normal into the air
            c = np.array(g.model.occ.getCenterOfMass(2, t), float)
            n = np.array(g.model.getNormal(t, g.model.getParametrization(2, t, c.tolist())), float)
            if not any(g.model.isInside(3, v, (c + 1e-5 * n).tolist()) for v in vols):
                n = -n
            centers.append(c)
            normals.append(n)
        labels, _ = cab.wall_panels(np.array(centers), np.array(normals))
        out: dict = {}
        for t, lab, c in zip(faces, labels, centers):
            if lab is None and hasattr(cab, "locate"):                # (a Box: its outer faces)
                hit = cab.locate(c)
                lab = hit[0] if hit else None
            if lab is not None and f"panel {lab}" in wanted:
                out.setdefault(f"panel {lab}", []).append(t)
        return out

    def _part_ramps(self, ramps: dict, drivers: list[str], near) -> dict:
        """ramps {surface name: (h, d_near, d_far)} of an air mesh with the sizes set on parts (mesh_size) in place
        of the air's own: drivers = this mesh's names of the drivers' faces, in order; near: the air's ramp."""
        out = dict(ramps)
        names = {d.name: drivers[j] for j, d in enumerate(self.drivers)}
        for part, s in self._sizes.items():
            n0, n1 = s.near if s.near is not None else near
            out[names.get(part, part)] = (float(s.size), float(n0), float(n1))
        return out

    def cavity(self, mesh_size: Sequence[float] = (0.003, 0.012), f_max: float = 6000.0, eta: float = 0.0,
               near: Sequence[float] = (0.005, 0.06), file: str = "cavity.msh", cache_modes: bool = True) -> Scene:
        """The cabinet air as rigid-wall cavity modes (configurations A and B)."""
        if self._open is not None and self._open.kind == "merged":
            raise ModelError("a merged air domain already contains the cabinet air")
        self._cavity_spec = _Cavity(tuple(mesh_size), tuple(near), f_max, eta, file, cache_modes)
        return self

    def walls(self, material: str | Material = "MDF", thickness: float | None = 0.018, damping: Damping | None = None,
              fixed: str | Callable[[np.ndarray], np.ndarray] = "joined", f_max: float | None = None,
              angle: float = 30.0, panels: Mapping[int | str, Panel] | None = None,
              mesh_size: Sequence[float] | None = None) -> Scene:
        """
        Elastic cabinet walls: shells (MITC3) on the walls of the cavity mesh, coupled to the cavity air through
        their in-vacuo modes (configuration cavity). material: library name or lp.Material; thickness [m] (or
        lp.P); damping: lp.Rayleigh() (default), lp.Hysteretic(), lp.Undamped(); fixed: "joined" (the panels
        joined at their folds — one folded shell — held where the walls end: the rims of the driver cut-outs, the
        port tubes, the ground), "edges" (every fold sharper than `angle` clamped too: each panel an independent
        clamped plate, the stiffest — an upper bound on the wall frequencies) or a function of the node coordinates
        (n, 3) returning a mask of clamped nodes; f_max: wall modes kept (default: the cavity's).
        The shells lie on the inner faces of the walls (no offset), one per panel (a board wet on both faces: one
        side). With the outside air (cavity() + exterior()) the outer face of each wall moves with its shell (rigid
        through the thickness) and radiates; else it is in vacuo. With one merged air domain (merged(), an lp.cabinets
        Box / Step: openings, a labyrinth's boards) every wet face of the walls moves with its shell in that air.

        Panels of their own (an lp.cabinets.Box / Step): thickness=None — each panel's thickness measured on the
        cabinet (a STEP solid through its wet face, a Box wall); panels={key: lp.cabinets.Panel(material, thickness,
        damping)} — a STEP solid by its index in the file (0, 1, …) or a Box side ("left", "right", "bottom", "top",
        "back", "front"); what a Panel leaves None is the walls' own. Faces on no panel (driver plugs, the ground,
        port tubes) stay rigid.

        mesh_size: with one merged air domain, the element sizes (near the drivers, far) [m] of the inside-air mesh
        the shells lie on (None: 3 mm, 12 mm); with cavity modes the shells lie on the cavity mesh: its own sizes.
        """
        from loudpy.scene.cabinets import Panel
        panels = {int(k) if isinstance(k, str) and k.isdigit() else k: v      # a STEP solid's index (JSON: text)
                  for k, v in (panels or {}).items()}
        for key, pnl in panels.items():
            if not isinstance(pnl, Panel):
                raise ModelError(f"walls panels: {key!r} → lp.cabinets.Panel(material, thickness, damping), "
                                 f"got {pnl!r}")
        self._walls_spec = _Walls(material, thickness, damping, fixed, f_max, angle,
                                                dict(panels) if panels else None,
                                                None if mesh_size is None else tuple(mesh_size))
        return self

    def exterior(self, ground: str = "y", level: float = 0.0, margin: float = 0.05,
                 bands: Sequence[Sequence[float]] = ((20.0, 1000.0),), points_per_wavelength: float = 4.0,
                 max_size: float = 0.06, driver_size: float = 0.003, near: Sequence[float] = (0.004, 0.08),
                 plug_from: float = 0.0, file: str = "exterior_{f_hi:.0f}Hz.msh", shape: str = "hemisphere",
                 truncation: str = "dtn", baffle: str = "none") -> Scene:
        """The air outside the cabinet: P2 FE, one mesh per band (configuration B), bounded by a hemisphere on the
        rigid ground (shape "hemisphere"; baffle="infinite": the ground is the drivers' front plane) or a sphere in
        free space ("sphere"), with the exact DtN on it (truncation "dtn") or the local absorbing condition ("abc":
        cheaper, approximate — give it more margin)."""
        self._no_room("exterior()")
        self._open_spec = _OpenAir("exterior", ground, level, margin, [tuple(b) for b in bands],
                                                points_per_wavelength, max_size, driver_size, tuple(near),
                                                plug_from, file, shape, truncation, baffle)
        return self

    def merged(self, ground: str = "y", level: float = 0.0, margin: float = 0.05,
               bands: Sequence[Sequence[float]] = ((20.0, 1000.0),), points_per_wavelength: float = 4.0,
               max_size: float = 0.06, driver_size: float = 0.003, near: Sequence[float] = (0.004, 0.08),
               plug_from: float = 0.0, file: str = "air_{f_hi:.0f}Hz.msh", shape: str = "hemisphere",
               truncation: str = "dtn", baffle: str = "none") -> Scene:
        """One air domain: inside + openings + outside (configuration C); its bound as exterior() says."""
        if self._cavity is not None:
            raise ModelError("a merged air domain replaces the cavity modes: remove cavity()")
        self._no_room("merged()")
        self._open_spec = _OpenAir("merged", ground, level, margin, [tuple(b) for b in bands],
                                                points_per_wavelength, max_size, driver_size, tuple(near),
                                                plug_from, file, shape, truncation, baffle)
        return self

    def room(self, room: RoomBox | RoomStep, f_max: float = 300.0, modes_to: float = 1.5, eta: float = 0.0,
             mesh_size: Sequence[float] | None = None, near: Sequence[float] = (0.01, 0.15), file: str = "room.msh",
             cache_modes: bool = True) -> Scene:
        """
        The cabinet in a closed room (lp.rooms.Box / Step): the room's air as rigid-wall modes up to modes_to × f_max,
        its walls absorbing as their lp.Absorption says (lp.scene.rooms). With cavity(): the inside air as its own
        modes on the drivers' rear, the room on their front ("cavity+room"); without: one air, the inside, the
        openings (ports) and the room ("room": drivers wetted on both faces). Responses up to f_max.
            scene = lp.Scene(box, drivers).cavity().room(lp.rooms.Box(5, 2.5, 4, at=(-2, -3)), f_max=300)
        """
        if self._open is not None:
            raise ModelError(f"a room replaces the open air ({self._open.kind}()): one or the other")
        self._room_spec = _RoomAir(room, f_max, modes_to, eta, None if mesh_size is None else
                                                tuple(mesh_size), tuple(near), file, cache_modes)
        return self

    def walls_f_max(self) -> float | None:
        """The frequency the walls' modes are kept up to [Hz]: walls(f_max=), else the cavity's f_max, else twice
        the top of the air bands (None: no elastic walls)."""
        w = self._walls
        if w is None:
            return None
        if w.f_max:
            return float(w.f_max)
        cav = self._cavity
        if cav is not None:
            return float(cav.f_max)
        opn = self._open
        return 2.0 * max(b[1] for b in opn.bands) if opn is not None and opn.bands else None

    def modal_bases(self) -> list[dict]:
        """
        The modal bases the scene's responses are built on and how far each reaches [Hz] — the drivers' in-vacuo modes
        (their highest mode), the cavity's, the walls', the room's (the frequencies they are kept up to):
        [{"name", "kind", "cut_off", "set_by"}]. A response above a basis's cut-off misses its modes there
        (FrequencyResponse refuses it; below 1.5 × it says so).
        """
        out = []
        for d in self.drivers:
            f = np.asarray(getattr(d.driver.modes, "freq", []), float)
            out.append(dict(name=f"driver {d.name!r}", kind="driver", cut_off=float(f.max()) if f.size else 0.0,
                            set_by="its modes' f_max (lp.Modes(model).solve(f_max=…), Driver.from_modes(f_max=…))"))
        cav = self._cavity
        if cav is not None:
            out.append(dict(name="cavity", kind="cavity", cut_off=float(cav.f_max), set_by="cavity(f_max=…)"))
        if self._walls_spec is not None and self.walls_f_max() is not None:
            out.append(dict(name="walls", kind="walls", cut_off=self.walls_f_max(), set_by="walls(f_max=…)"))
        room = self._room
        if room is not None:
            out.append(dict(name="room", kind="room", cut_off=float(room.modes_to * room.f_max),
                            set_by="room(modes_to=…, f_max=…)"))
        return out

    def _no_room(self, what: str) -> None:
        if self._room_spec is not None:
            raise ModelError(f"{what}: the scene is in a room (room()); the open air or the room, not both")

    def keep(self, meshes: str | Iterable[str] = ()) -> Scene:
        """
        Meshes used as they are while their file exists, even when their settings changed since (out of date):
        "cavity", "walls" (the inside air of the elastic walls), "air" (every air band), one band by its top
        frequency ("air 2000"), or "all". keep() or keep([]): none — a mesh out of date is built again. A mesh file
        made elsewhere can take the place of one this way (it must carry the groups loudpy writes).
            scene.keep(["cavity"])          # a fine cavity mesh kept while the bands are rebuilt
        """
        names = [meshes] if isinstance(meshes, str) else list(meshes)
        for n in names:
            band = n.startswith("air ") and n[4:].replace(".", "", 1).isdigit()
            ok = n in ("cavity", "walls", "air", "room", "all") or band
            if not ok:
                raise ModelError(f"keep: 'cavity', 'walls', 'air', 'air <top frequency>', 'room' or 'all', got {n!r}")
        self._keep = tuple(names)
        return self

    @property
    def settings(self) -> dict:
        """
        The air, the walls and the kept meshes as given (lp.P references kept): {"cavity", "air", "walls", "keep"}.
        "cavity", "air" (its kind: "exterior" or "merged") and "walls" are settings objects or None — read them, or
        copy one changed with dataclasses.replace and give it back with restore(). Made by cavity(), exterior(),
        merged(), walls() and keep().
            before = scene.settings;  …;  scene.restore(before)          # undo
        """
        return {"cavity": self._cavity_spec, "air": self._open_spec, "walls": self._walls_spec, "room": self._room_spec,
                "sizes": dict(self._sizes_spec), "selections": dict(self._selections_spec), "keep": self._keep}

    def restore(self, settings: dict) -> Scene:
        """Set the air, the walls and the kept meshes from a dict like scene.settings (a key left out: none)."""
        cav, air, walls = settings.get("cavity"), settings.get("air"), settings.get("walls")
        if cav is not None and air is not None and getattr(air, "kind", None) == "merged":
            raise ModelError("a merged air domain replaces the cavity modes: give cavity=None with it")
        self._cavity_spec, self._open_spec, self._walls_spec = cav, air, walls
        room = settings.get("room")
        if room is not None and air is not None:
            raise ModelError("a room replaces the open air: give air=None with it")
        self._room_spec = room
        self._sizes_spec = dict(settings.get("sizes") or {})
        self._selections_spec = dict(settings.get("selections") or {})
        self._keep = tuple(settings.get("keep", ()))
        return self

    def air_hemisphere(self) -> dict | None:
        """The hemisphere of the outside air's exact boundary {"center", "radius", "up"}: the meshed scene's, else
        measured on the cabinet and drivers as mesh() will (nothing meshed); None without an outside air."""
        if self._open_spec is None:
            return None
        if self.hemisphere:
            return dict(self.hemisphere)
        return dict(self._hemisphere())

    def _kept(self, what: str) -> bool:
        """keep() names this mesh ("cavity", "walls", or a band "<kind>_<f_hi>")."""
        return self._named(what, self._keep)

    @staticmethod
    def _named(what: str, names) -> bool:
        """`names` ("cavity", "walls", "air", "air <f_hi>", "all": keep() / mesh(only=)) include this mesh."""
        k = {names} if isinstance(names, str) else set(names)
        if "all" in k or what in k:
            return True
        _kind, _, f_hi = what.partition("_")
        return bool(f_hi) and ("air" in k or any(n.startswith("air ") and abs(float(n[4:]) - float(f_hi)) < 0.5
                                                 for n in k))

    @property
    def air_choice(self) -> tuple[str, str]:
        """The scene's air as its two choices (inside, outside) — AIR_TABLE says what each pair is."""
        return CONFIGURATION_AIRS[self.configuration]

    def set_air(self, inside: str, outside: str, f_max: float = 3000.0, eta: float = 0.02,
                room: RoomBox | RoomStep | None = None, walls: _Walls | Literal["keep"] | None = "keep") -> Scene:
        """
        The scene's air as two choices (AIR_TABLE: what combines, what each pair is): inside — "modes" (the cabinet's
        air as its rigid-wall modes, to 2 f_max), "joined" (one FE air with the outside, through the openings) or
        "none"; outside — "none", "open" (FE air on the ground, or in free space, its exact radiation condition, 1 kHz
        bands to f_max) or "room" (a closed room's modes up to f_max; room: an lp.rooms room, default the scene's
        room). loudpy's presets (Scene.sealed_box / vented_box); what was set on an air of the same kind is kept (its
        mesh sizes, files, bound, points per wavelength). walls: "keep" (the elastic walls stay where they can), None,
        or walls set before (scene.settings["walls"]). Each setting is then changed by its own call (cavity(), …).
            scene.set_air("modes", "open", f_max=2000)          # cavity modes + outside air ("cavity+exterior")
        """
        import dataclasses
        if (inside, outside) not in AIR_TABLE:
            raise ModelError(f"set_air: inside={inside!r} with outside={outside!r} is not offered; the pairs: "
                             + "; ".join(f"{i} + {o} ({c})" for (i, o), (c, _) in AIR_TABLE.items()))
        st = self.settings
        old_cav, old_open, old_room = st["cavity"], st["air"], st["room"]
        walls = st["walls"] if walls == "keep" else walls
        config = AIR_TABLE[(inside, outside)][0]
        cav = opn = new_room = None
        if inside == "modes":
            cav = _Cavity(mesh_size=(0.003, 0.012), f_max=2 * f_max, eta=eta)
            if old_cav is not None:
                cav = dataclasses.replace(cav, mesh_size=old_cav.mesh_size, near=old_cav.near, file=old_cav.file,
                                          cache_modes=old_cav.cache_modes)
        if outside == "open":
            kind = "merged" if inside == "joined" else "exterior"
            opn = _OpenAir(kind, bands=self.bands(f_max), points_per_wavelength=4.0 if kind == "merged" else 4.5,
                           max_size=0.06, driver_size=0.003, margin=0.05,
                           file="air_{f_hi:.0f}Hz.msh" if kind == "merged" else "exterior_{f_hi:.0f}Hz.msh")
            if old_open is not None:
                opn = dataclasses.replace(opn, points_per_wavelength=old_open.points_per_wavelength)
            if old_open is not None and old_open.kind == kind:
                opn = dataclasses.replace(opn, ground=old_open.ground, level=old_open.level,
                                          margin=old_open.margin, max_size=old_open.max_size,
                                          driver_size=old_open.driver_size, near=old_open.near,
                                          plug_from=old_open.plug_from, file=old_open.file, shape=old_open.shape,
                                          truncation=old_open.truncation, baffle=old_open.baffle)
        if outside == "room":
            if old_room is None:
                if room is None:
                    raise ModelError("set_air(…, \"room\"): give the room (lp.rooms.Box / Step)")
                new_room = _RoomAir(room, f_max)
            else:
                new_room = dataclasses.replace(old_room, f_max=f_max, **({} if room is None else {"room": room}))
        keep_walls = walls if config in WALLED else None
        before = self.settings
        self.restore({"cavity": cav, "air": opn, "walls": keep_walls, "room": new_room, "sizes": st["sizes"],
                      "keep": st["keep"]})
        try:
            self.check()
        except ModelError:
            self.restore(before)
            raise
        return self

    @property
    def configuration(self) -> str:
        """"cavity", "cavity+exterior", "exterior", "merged", "cavity+room" or "room", from the configured air."""
        if self._room is not None:
            return "cavity+room" if self._cavity is not None else "room"
        if self._open is not None and self._open.kind == "merged":
            return "merged"
        if self._cavity is not None and self._open is not None:
            return "cavity+exterior"
        if self._cavity is not None:
            return "cavity"
        if self._open is not None:
            return "exterior"
        raise StateError("configure the scene first: cavity(), exterior(), merged() or room()")

    # ── meshing ────────────────────────────────────────────────────────────
    def mesh(self, folder: PathLike, reuse: bool | Literal["always"] = True,
             only: str | Iterable[str] | None = None) -> Scene:
        """
        Build (or reuse) the meshes in `folder`. reuse=True: a mesh is kept when its signature
        (cabinet builder, drivers, settings) is unchanged; "always": an existing file is used as
        it is; False: rebuild. only: build (or reuse) just these meshes — "cavity", "walls", "air"
        (every band), "air <f_hi>" (one band), as keep() names them — and leave the others alone
        (a mesh-only run: the scene is then not ready to solve).
        """
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        config = self.configuration
        if self._room is not None and self._walls is not None:
            raise ModelError("elastic walls in a room: not yet (their outer faces do not load the room's modes) — "
                             "remove walls() or the room")
        if self._cavity is not None and known_openings(self.cabinet):
            raise ModelError(OPEN_WITH_CAVITY.format(n=len(known_openings(self.cabinet))))
        if self._walls is not None and self._walls.mesh_size is not None and self._cavity is not None:
            raise ModelError("walls(mesh_size=) is for one merged air domain: with cavity modes the shells lie on "
                             "the cavity mesh (set cavity(mesh_size=))")
        def wanted(what):
            return only is None or self._named(what, only)
        if self._cavity is not None and wanted("cavity"):
            self.cavity_mesh = self._build("cavity", self.folder / self._cavity.file, reuse, self._mesh_cavity,
                                           info=dict(role="cavity", mesh_size=list(self._cavity.mesh_size)))
        if self._walls is not None and self._open is not None and self._open.kind == "merged" and wanted("walls"):
            name = "walls_" + Path(self._open.file.format(kind="merged", f_hi=self._open.bands[0][1])).stem + ".msh"
            self.walls_mesh = self._build("walls", self.folder / name, reuse, self._mesh_walls,
                                          info=dict(role="inside air of the walls",
                                                    mesh_size=list(self._walls_sizes().mesh_size)))
        if self._room is not None and wanted("room"):
            self.room_mesh = self._build("room", self.folder / self._room.file, reuse, self._mesh_room,
                                         info=dict(role="room air", mesh_size=list(self._room.sizes(self.c))))
        if self._open is not None:
            self.hemisphere = self._hemisphere()
            self.band_meshes = []
            o = self._open
            for f_lo, f_hi in o.bands:
                if not wanted(f"{o.kind}_{f_hi:.0f}"):
                    continue
                h = o.element_size(f_hi, self.c)
                path = self.folder / o.file.format(kind=o.kind, f_hi=f_hi)
                built = self._build(f"{o.kind}_{f_hi:.0f}", path, reuse,
                                    lambda p, h=h: self._mesh_open(p, h), extra={"h": h},
                                    info=dict(role=f"{o.kind} air {f_lo:g}–{f_hi:g} Hz", band=[f_lo, f_hi], h=h))
                self.band_meshes.append(dict(f_lo=f_lo, f_hi=f_hi, path=built, h=h))
        log.info(f"Scene ({config}): {len(self.drivers)} driver(s)"
              + (f", cavity mesh {self.cavity_mesh.name}" if self.cavity_mesh else "")
              + (f", {len(self.band_meshes)} band mesh(es), "
                 f"{'sphere' if self.hemisphere.get('full') else 'hemisphere'} radius {self.hemisphere['radius']:.3f} m"
                 if self.band_meshes and self.hemisphere else "")
              + (f", room mesh {self.room_mesh.name}" if self.room_mesh else ""))
        return self

    def mesh_files(self, folder: PathLike | None = None) -> list[dict]:
        """
        The meshes mesh(folder) builds, named as it names them — the cavity, the inside air the walls sit on
        (merged air with walls), each air band, the room: [{"what", "title", "path", "state"}], state "built",
        "out of date" (its settings, cabinet or drivers changed since: mesh() builds it again), "kept" (out of date,
        but keep() names it: used as it is) or "missing". Nothing is meshed here. folder: the one the scene was
        meshed in by default.
        """
        folder = Path(folder) if folder is not None else self.folder
        if folder is None:
            raise StateError("give the folder of the meshes (or mesh the scene first)")
        cav, opn = self._cavity, self._open
        items: list[tuple] = []
        if cav is not None:
            items.append(("cavity", "cavity", folder / cav.file, None))
        if self._walls is not None and opn is not None and opn.kind == "merged":
            name = "walls_" + Path(opn.file.format(kind="merged", f_hi=opn.bands[0][1])).stem + ".msh"
            items.append(("walls", "inside air of the walls", folder / name, None))
        if opn is not None:
            for f_lo, f_hi in opn.bands:
                h = opn.element_size(f_hi, self.c)
                items.append((f"{opn.kind}_{f_hi:.0f}", f"{opn.kind} {f_lo:g}–{f_hi:g} Hz",
                              folder / opn.file.format(kind=opn.kind, f_hi=f_hi), {"h": h}))
        if self._room is not None:
            items.append(("room", f"room to {self._room.f_max:g} Hz", folder / self._room.file, None))
        out = []
        for what, title, path, extra in items:
            state = "missing"
            if path.exists():
                sig_path = Path(str(path) + ".json")
                try:
                    same = sig_path.exists() and same_signature(json.loads(sig_path.read_text()),
                                                                 self._signature(what, extra))
                except (OSError, ValueError):
                    same = False
                state = "built" if same else "kept" if self._kept(what) else "out of date"
            out.append(dict(what=what, title=title, path=path, state=state))
        return out

    # signature: what a mesh depends on
    def _signature(self, what, extra=None):
        if hasattr(self.cabinet, "signature"):                    # lp.cabinets.Box / Step (parameters resolved)
            src = self._cabinet().signature()
        else:
            src = code_signature(self.cabinet)
        drivers = []
        for d in self.drivers:
            prof = np.concatenate([np.vstack(d.driver.rear), np.vstack(d.driver.front or d.driver.rear)])
            drivers.append([d.name, d.frame.origin.round(12).tolist(), d.frame.rotation.round(12).tolist(),
                            hashlib.sha256(np.ascontiguousarray(prof).tobytes()).hexdigest()[:16]]
                           + ([d.driver.mesh_size] if getattr(d.driver, "mesh_size", None) is not None else []))
        mesh_keys = {"cavity": ("mesh_size", "near"),                 # only what changes the meshes
                     "open": ("kind", "ground", "level", "margin", "points_per_wavelength", "max_size",
                              "driver_size", "near", "plug_from", "shape", "baffle")}
        kind = "cavity" if what in ("cavity", "walls") else "open"  # a mesh depends on its own settings only
        if what == "room":
            r = self._room
            settings: dict = {"room": {"room": r.room.signature(), "sizes": r.sizes(self.c), "near": r.near,
                                       "one_air": self._cavity is None}}
        else:
            v = self._walls_sizes() if what == "walls" else (self._cavity or _Cavity()) if kind == "cavity" else \
                self._open
            settings = {kind: {n: getattr(v, n) for n in mesh_keys[kind]}}
        if self._sizes:                                               # sizes set on parts: in every air mesh
            settings["sizes"] = {k: [v.size, v.near] for k, v in sorted(self._sizes.items())}
        sig = dict(what=what, cabinet=hashlib.sha256(src.encode()).hexdigest()[:16], drivers=drivers,
                   settings=settings, extra=extra, p2_nodes="curved")           # mid-edge nodes on the surfaces
        if self._cabinet_takes_parameters:
            sig["parameters"] = {k: float(v) for k, v in sorted(self.parameters.items())}
        return json.loads(json.dumps(sig, default=str))

    @property
    def _cabinet_takes_parameters(self) -> bool:
        try:
            args = list(inspect.signature(self.cabinet).parameters)
        except (TypeError, ValueError):
            return False
        return len(args) >= 2 and args[1] in ("p", "params", "parameters")

    def _build(self, what, path, reuse, builder, extra=None, info=None):
        sig_path = Path(str(path) + ".json")
        sig = self._signature(what, extra)
        if path.exists() and (reuse and sig_path.exists() and same_signature(json.loads(sig_path.read_text()), sig)):
            log.info(f"  mesh reused: {path}")              # (a sidecar written before says what it is by "what")
            return path
        if path.exists() and reuse and (reuse == "always" or self._kept(what)):     # reuse=False: rebuilt
            log.info(f"  mesh kept as it is: {path}")
            return path
        builder(path)
        write_sidecar(path, sig, **(info or {}))
        return path

    def _start(self, name):
        g = gmsh_module()
        g.clear()
        g.model.add(name)
        g.option.setNumber("General.NumThreads", 1)                      # deterministic meshes
        occ = g.model.occ
        return g, occ, self.cabinet(occ, self.parameters) if self._cabinet_takes_parameters else self._cabinet()(occ)

    def resolved_cabinet(self) -> CabinetLike:
        """The cabinet as the mesh draws it: its lp.P references resolved with the scene's parameters (lp.cabinets
        dataclasses; a builder as it is), its mounted drivers placed."""
        return self._cabinet()

    def _cabinet(self):
        """The cabinet with its lp.P references resolved (lp.cabinets dataclasses; a builder as it is)."""
        from dataclasses import replace

        from loudpy.model.parameters import has_references, resolve
        cab = resolve(self.cabinet, self.parameters)
        mounted = [d for d in self.drivers if getattr(d, "mount", None) is not None]
        if mounted and hasattr(cab, "for_drivers") and (cab is not self.cabinet or
                                                         any(has_references(d.mount) for d in mounted)):
            run = [replace(d, mount=resolve(d.mount, self.parameters)) for d in self.drivers]
            cab = cab.for_drivers(run)                            # lp.Mount with lp.P: placed with this run's values
            for d, r in zip(self.drivers, run):
                d.frame = r.frame
        return cab

    @staticmethod
    def _keep_only(occ, keep) -> None:
        """Remove every volume of the model but `keep` (the builder may create unused solids)."""
        occ.synchronize()
        g = gmsh_module()
        other = [(3, t) for _, t in g.model.getEntities(3) if t not in set(keep)]
        if other:
            occ.remove(other, recursive=True)
            occ.synchronize()

    def _single(self):
        return len(self.drivers) == 1

    def _frames(self):
        return self.drivers[0].frame if self._single() else [d.frame for d in self.drivers]

    def _mesh_cavity(self, path) -> None:
        from loudpy.geometry.meshing3d import add_driver_cutout, carve_drivers, mesh_cavity
        g, occ, cab = self._start("cavity")
        if cab.openings and not self.__dict__.get("_walls_pass"):
            g.clear()
            raise MeshError(OPEN_WITH_CAVITY.format(n=len(cab.openings)))
        cuts = [add_driver_cutout(d.driver.rear_cutout, center=d.frame, z_top=_z_top(d)) for d in self.drivers]
        vols = carve_drivers(cab.inner, cuts, extra_cuts=list(cab.cuts) + _frames_of_mounted(occ, self.drivers))
        if len(vols) != 1:
            extra = " (a cabinet with sealed chambers: use merged() or room(), one air holding them)" \
                if _n_voids(cab) > 1 else ""
            raise MeshError(f"the cavity is {len(vols)} volumes (expected one){extra}")
        self._keep_only(occ, vols)
        r_c = [d.driver.r_rear for d in self.drivers]
        z_b = [d.driver.z_baffle for d in self.drivers]
        cv = _given(self._cavity, "cavity")
        names = [driver_surface(j) for j in range(len(self.drivers))]
        ramps = self._part_ramps({}, names, cv.near)
        mesh_cavity(path, vols[0], self._frames(), r_c[0] if self._single() else r_c,
                    z_b[0] if self._single() else z_b, cv.mesh_size[0], cv.mesh_size[1], cv.near[0], cv.near[1],
                    refine=ramps, parts=self._panel_surfaces(vols))
        g.clear()

    def _walls_sizes(self) -> _Cavity:
        """The sizes of the inside-air mesh the shells lie on in a merged air domain (walls(mesh_size=), else the
        cavity's defaults)."""
        w = self._walls
        return _Cavity(mesh_size=tuple(w.mesh_size)) if w is not None and w.mesh_size is not None else _Cavity()

    def _mesh_walls(self, path) -> None:
        """The inside air meshed for the shells of the elastic walls (a merged air domain has no cavity of its own):
        walls(mesh_size=), else the cavity's default sizes."""
        self._overrides, self._walls_pass = {"cavity": self._walls_sizes()}, True   # (the inside air: open)
        try:
            self._mesh_cavity(path)
        finally:
            self._overrides, self._walls_pass = {}, False

    def _vertices(self, occ, solids):
        g = gmsh_module()
        occ.synchronize()
        pts = g.model.getBoundary([(3, t) for t in solids], combined=False, oriented=False, recursive=True)
        return np.array([g.model.getValue(0, abs(p), []) for d, p in pts if d == 0])

    def _hemisphere(self):
        """The open air's bound: centre, radius, the ground's normal axis ("up") and whether it is a whole sphere
        ("full"). A hemisphere stands on the ground (or the drivers' front plane: an infinite baffle) below the
        middle of the structure; a sphere is centred on it."""
        o = self._open
        g, occ, cab = self._start("sizing")
        corners = self._vertices(occ, [cab.outer])
        g.clear()
        pts = np.vstack([corners] + [d.outline_points() for d in self.drivers])
        full = o.shape == "sphere"
        up, level = self._baffle_plane() if o.baffle == "infinite" else (AXES[o.ground], o.level)
        center = np.zeros(3)
        for ax in range(3):
            if ax == up and not full:
                center[ax] = level
            elif ax == 0 or full:
                center[ax] = 0.5 * (pts[:, ax].min() + pts[:, ax].max())
            else:
                center[ax] = 0.5 * (corners[:, ax].min() + max(corners[:, ax].max(), pts[:, ax].max()))
        radius = float(np.linalg.norm(pts - center, axis=1).max() + o.margin)
        return dict(center=center.tolist(), radius=radius, up=up, full=full)

    def _baffle_plane(self) -> tuple[int, float]:
        """The drivers' common front plane (the axis it is normal to, its coordinate): they all face +x, +y or +z,
        their fronts on one plane (an infinite baffle there)."""
        axes = {tuple(np.round(np.asarray(d.frame.rotation, float)[:, 2], 9)) for d in self.drivers}
        if len(axes) != 1 or max(next(iter(axes))) != 1.0:
            raise ModelError("an infinite baffle: every driver faces the same way, +x, +y or +z")
        up = int(np.argmax(next(iter(axes))))
        planes = {round(float((np.asarray(d.frame.origin, float) + d.driver.z_front *
                               np.asarray(d.frame.rotation, float)[:, 2])[up]), 9) for d in self.drivers}
        if len(planes) != 1:
            raise ModelError(f"an infinite baffle: the drivers' fronts on one plane (they are at {sorted(planes)})")
        return up, planes.pop()

    def dtn(self) -> HalfSpaceDtN:
        """The DtN on the scene's open-air bound (after meshing): the half space's, or free space's (a sphere)."""
        from loudpy.physics.exterior import dtn_of
        return dtn_of(_given(self.hemisphere, "hemisphere"))

    def _hemi(self, occ):
        h, R = self.hemisphere, self.hemisphere["radius"]
        c, up = np.array(h["center"]), h["up"]
        sph = occ.addSphere(*c, R)
        if h.get("full"):
            return [(3, sph)]
        lo = c - 2 * R
        lo[up] = c[up]
        ext = np.full(3, 4 * R)
        ext[up] = 2 * R
        half = occ.addBox(*lo, *ext)
        hemi, _ = occ.intersect([(3, sph)], [(3, half)])
        return hemi

    def _plugged(self, occ, cab, plug_from: float = 0.0):
        """The cabinet's outer solid with the drivers' fronts: what the outside air surrounds."""
        from loudpy.geometry.meshing3d import add_driver_front
        plugs = [add_driver_front(d.driver.front, d.frame, min(plug_from, d.driver.z_baffle))   # (a driver whose
                 for d in self.drivers]                                                           # front is z = 0)
        box, _ = occ.cut([(3, cab.outer)], [(3, p[1]) for p in plugs])
        solid, _ = occ.fuse(box, [(3, p[0]) for p in plugs])
        return solid

    def _exterior_air(self, occ, cab):
        hemi = self._hemi(occ)
        if self._open.baffle == "infinite" and not self.hemisphere.get("full"):
            hemi = self._with_recesses(occ, hemi)
        air, _ = occ.cut(hemi, self._plugged(occ, cab, self._open.plug_from))
        return air

    def _with_recesses(self, occ, hemi):
        """The half space in front of an infinite baffle with each driver's front recess added: the baffle is the
        drivers' front plane, and a cone lies below it — its front air (between the cone and that plane) is part of
        the outside air, as it is when the air surrounds the cabinet."""
        from loudpy.geometry.meshing3d import add_driver_front
        cyls = []
        for d in self.drivers:
            rev, cyl, _, _ = add_driver_front(d.driver.front, d.frame, min(self._open.plug_from, d.driver.z_baffle))
            occ.remove([(3, rev)], recursive=True)
            cyls.append((3, cyl))
        out, _ = occ.fuse(hemi, cyls)
        return out

    def _driver_size(self, j: int, size: float) -> float:
        """The air element size on driver j's faces: the scene's, or the driver's own mesh_size when smaller."""
        own = getattr(self.drivers[j].driver, "mesh_size", None)
        return float(size) if own is None else min(float(size), float(own))

    def _driver_ramp(self, j: int, size: float, near) -> tuple:
        """(size, d_near, d_far) of the mesh ramp from driver j's faces: the size held to d_near, then growing to the
        far size at d_far; a driver with a finer size of its own holds it over a proportionally thinner layer."""
        h = self._driver_size(j, size)
        return h, float(near[0]) * h / float(size), float(near[1])

    def _driver_face_classifier(self):
        """face tag → its driver's wet surface name ("interface_driver_<j>") or None (the drivers' front and rear
        faces in an air mesh)."""
        from loudpy.geometry.meshing3d import classify_driver_faces
        names = [driver_surface(j) for j in range(len(self.drivers))]
        frames = [d.frame for d in self.drivers]
        r_f = [d.driver.r_front for d in self.drivers]
        z_planes = [d.driver.z_front for d in self.drivers]
        z_bafs = sorted({d.driver.z_baffle for d in self.drivers})

        def driver_of(t) -> str | None:
            j = classify_driver_faces([t], frames, r_f, z_planes, atol=1e-6, extra_planes=z_bafs)[0]
            return names[j] if j >= 0 else None
        return names, driver_of

    def _mesh_room(self, path) -> None:
        """The room's air around the cabinet (with cavity(): outside it; else the inside and the openings too),
        its walls named "room_<wall>", the drivers' wet faces, the openings; P2, sized for the room's top mode."""
        from loudpy.geometry.meshing3d import add_driver_cutout, carve_drivers, mesh_volume
        r = _given(self._room, "room")
        g, occ, cab = self._start("room")
        occ.synchronize()                                              # (the openings' boxes before any boolean:
        boxes = [np.array(occ.getBoundingBox(3, t)).reshape(2, 3) for t in cab.openings]   # the fuse consumes them)
        room, obstacles, wall_of = r.room.solid(occ)
        if obstacles:
            room = [t for d, t in occ.cut([(3, room)], [(3, t) for t in obstacles])[0] if d == 3][0]
        air, _ = occ.cut([(3, room)], self._plugged(occ, cab))
        if self._cavity is None:                                       # one air: inside, openings, room
            cuts = [add_driver_cutout(d.driver.rear_cutout, center=d.frame, z_top=_z_top(d)) for d in self.drivers]
            inside = [(3, t) for t in carve_drivers(cab.inner, cuts,
                                                    extra_cuts=list(cab.cuts) + _frames_of_mounted(occ, self.drivers))]
            air, _ = occ.fuse(inside + list(air), [(3, t) for t in cab.openings]) if cab.openings else \
                occ.fuse(inside[:1], inside[1:] + list(air))
        occ.synchronize()
        vols = [t for d, t in air if d == 3]
        if len(vols) != 1 and not (self._cavity is None and 1 < len(vols) <= _n_voids(cab)):
            why = "the cabinet must stand inside the room" if self._cavity is not None else \
                "the inside must open into the room (a port), or use cavity() with the room"
            raise MeshError(f"the room's air is {len(vols)} volumes: {why}")
        self._keep_only(occ, vols)
        names, driver_of = self._driver_face_classifier()

        def classify(t):
            wall = wall_of(t)
            if wall is not None:
                return f"room_{wall}"
            name = driver_of(t)
            if name is not None:
                return name
            lo_hi = np.array(g.model.getBoundingBox(2, t)).reshape(2, 3)
            if cab.opening_size and any(np.all(lo_hi[0] >= lo - cab.opening_margin) and
                                        np.all(lo_hi[1] <= hi + cab.opening_margin) for lo, hi in boxes):
                return "openings"
            return "walls"
        near, far = r.sizes(self.c)
        refine = {n: self._driver_ramp(j, near, r.near) for j, n in enumerate(names)}
        if cab.opening_size:
            refine["openings"] = (cab.opening_size, r.near[0], r.near[1])
        mesh_volume(path, vols, classify, self._part_ramps(refine, names, r.near), far,
                    parts=self._panel_surfaces(vols))                 # (a sealed chamber: a volume of its own)
        g.clear()

    def _mesh_open(self, path, h_far) -> None:
        from loudpy.geometry.meshing3d import add_driver_cutout, carve_drivers, mesh_exterior, mesh_volume
        o = _given(self._open, "exterior")
        g, occ, cab = self._start(o.kind)
        if o.kind == "exterior":
            air = self._exterior_air(occ, cab)
            vols = [t for d, t in air if d == 3]
            self._keep_only(occ, vols)
            if len(vols) != 1:
                raise MeshError(f"the exterior air is {len(vols)} volumes (expected one)")
            r_f = [d.driver.r_front for d in self.drivers]
            z_f = [d.driver.z_front for d in self.drivers]
            fronts = [driver_surface(j, FRONT) for j in range(len(self.drivers))]
            ramps = self._part_ramps({n: self._driver_ramp(j, o.driver_size, o.near) for j, n in enumerate(fronts)},
                                     fronts, o.near)
            mesh_exterior(path, vols[0], self.dtn(), self._frames(), r_f[0] if self._single() else r_f,
                          z_f[0] if self._single() else z_f, o.driver_size, h_far, o.near[0], o.near[1],
                          refine=ramps, parts=self._panel_surfaces(vols))
        else:
            spans = [np.array(occ.getBoundingBox(3, t)).reshape(2, 3) for t in cab.openings]
            boxes = [(b[0] - cab.opening_margin, b[1] + cab.opening_margin) for b in spans]
            cuts = [add_driver_cutout(d.driver.rear_cutout, center=d.frame, z_top=_z_top(d)) for d in self.drivers]
            inside = [(3, t) for t in carve_drivers(cab.inner, cuts,
                                                    extra_cuts=list(cab.cuts) + _frames_of_mounted(occ, self.drivers))]
            ext = self._exterior_air(occ, cab)
            air, _ = occ.fuse(inside + ext, [(3, t) for t in cab.openings]) if cab.openings else \
                occ.fuse(inside[:1], inside[1:] + ext)
            occ.synchronize()
            vols = [t for d, t in air if d == 3]
            if len(vols) != 1 and not 1 < len(vols) <= _n_voids(cab):       # (sealed chambers: inner= points)
                raise MeshError(f"the air is {len(vols)} volumes: the inside must connect to the outside")
            self._keep_only(occ, vols)
            names, driver_of = self._driver_face_classifier()
            hemi = _given(self.hemisphere, "hemisphere")
            up = int(hemi["up"])                                      # (the ground, or an infinite baffle)
            level = float(hemi["center"][up])

            def classify(t):
                gm = gmsh_module()
                lo_hi = np.array(gm.model.getBoundingBox(2, t)).reshape(2, 3)
                if gm.model.getType(2, t) == "Sphere":
                    return "dtn"
                if not hemi.get("full") and abs(lo_hi[1, up] - level) < 1e-6 and \
                        abs(lo_hi[0, up] - level) < 1e-6:
                    return "ground"
                name = driver_of(t)
                if name is not None:
                    return name
                if cab.opening_size and any(np.all(lo_hi[0] >= lo) and np.all(lo_hi[1] <= hi) for lo, hi in boxes):
                    return "openings"
                return "walls"
            refine = {n: self._driver_ramp(j, o.driver_size, o.near) for j, n in enumerate(names)}
            if cab.opening_size:
                refine["openings"] = (cab.opening_size, o.near[0], o.near[1])
            mesh_volume(path, vols, classify, self._part_ramps(refine, names, o.near), h_far,
                        parts=self._panel_surfaces(vols))
        g.clear()

    # ── the model pattern (as lp.Model) ────────────────────────────────────
    def to_script(self, folder: PathLike | None = None, title: str | None = None) -> str:
        """The scene as Python code that builds it again (loudpy.scripts): an lp.cabinets.Box / Step cabinet and
        drivers made by lp.Driver.from_modes; folder: where the script will be (paths relative to it)."""
        from loudpy import hooks  # (loudpy.scripts: the document layer)
        return hooks.call("scene_script", self, folder, title)

    def copy(self) -> Scene:
        """A new, unmeshed scene with the same cabinet, drivers, air, parameters and settings."""
        import copy as _copy
        s = Scene(self.cabinet, self.drivers, self.air, self.parameters)
        s._cavity_spec, s._open_spec = _copy.copy(self._cavity_spec), _copy.copy(self._open_spec)
        s._walls_spec, s._room_spec = _copy.copy(self._walls_spec), _copy.copy(self._room_spec)
        s._sizes_spec = dict(self._sizes_spec)
        return s

    def with_parameters(self, **values: float) -> Scene:
        """A copy of the scene (unmeshed) with other parameter values."""
        s = self.copy()
        s.parameters = self.parameters.with_(**values)
        return s

    def check(self) -> list[str]:
        """Check the scene without meshing: configuration, drivers, air, parameters. Raises ModelError
        listing every problem; returns notes."""
        from loudpy.model.parameters import resolve
        problems, notes = [], []
        try:
            self.configuration
        except StateError as e:
            problems.append(str(e))
        if not self.drivers:
            problems.append("no driver (Driver.place)")
        if self._room_spec is not None and self._walls_spec is not None:
            problems.append("elastic walls in a room: not yet (their outer faces do not load the room's modes)")
        elif self._walls_spec is not None and self._cavity_spec is None and \
                (self._open_spec is None or self._open_spec.kind != "merged"):
            problems.append("elastic walls need the air: cavity() (+ exterior()) or merged()")
        for spec in (self._cavity_spec, self._open_spec, self._walls_spec, self._room_spec):
            try:
                resolve(spec, self.parameters)
            except ModelError as e:
                problems.append(str(e))
        if self._open_spec is not None and not self._open_spec.bands:
            problems.append("no frequency band for the FE air")
        if self._cavity_spec is not None and known_openings(self.cabinet):
            problems.append(OPEN_WITH_CAVITY.format(n=len(known_openings(self.cabinet))))
        if self._open_spec is not None and self._open_spec.kind == "merged" and \
                isinstance(getattr(self.cabinet, "ports", getattr(self.cabinet, "openings", None)), tuple) and \
                not known_openings(self.cabinet):
            problems.append("merged(): one air through the cabinet's openings — this cabinet has none (a sealed box: "
                            "cavity() + exterior(), its inside as modes and the outside as FE)")
        if problems:
            raise ModelError("the scene has problems:\n  - " + "\n  - ".join(problems))
        if self._cavity_spec is not None and self._open_spec is None and self._room_spec is None:
            notes.append("cavity only: the driver fronts radiate in vacuo")
        return notes

    def tree(self) -> str:
        """The scene as a tree (as print(model) for a 2D model)."""
        try:
            cfg = self.configuration
        except StateError:
            cfg = "not configured"
        name = self._cabinet().describe() if hasattr(self.cabinet, "describe") else \
            f"{getattr(self.cabinet, '__name__', 'cabinet')}()"
        lines = [f"Scene {name}  (3D, configuration {cfg}, P2 tetrahedra, curved)"]
        if len(self.parameters):
            lines.append(f"├─ Parameters: {', '.join(f'{k} = {v:g}' for k, v in self.parameters.items())}")
        lines.append(f"├─ Air: {self.air.name} (rho {self.air.rho:g} kg/m³, c {self.air.c:g} m/s)")
        lines.append(f"├─ Drivers ({len(self.drivers)})")
        for k, d in enumerate(self.drivers):
            lines.append(f"│  {'└' if k == len(self.drivers) - 1 else '├'}─ {d.name!r}: {d.driver.name}, at "
                         f"{np.round(d.frame.origin, 4).tolist()}")
        if self._cavity_spec is not None:
            c = self._cavity_spec
            lines.append(f"├─ Cavity: modes to {c.f_max} Hz, loss factor {c.eta}, mesh {c.mesh_size}")
        if self._walls_spec is not None:
            w = self._walls_spec
            name = getattr(w.material, "name", w.material)
            th = "measured" if w.thickness is None else f"{w.thickness} m"
            lines.append(f"├─ Walls: {name}, {th} shells (MITC3), fixed {w.fixed if isinstance(w.fixed, str) else 'by function'}"
                         f", modes to {w.f_max or 'the default (cavity f_max, or 2 × the air bands)'} Hz"
                         + (f", {len(w.panels)} panel(s) of their own" if w.panels else ""))
        if self._open_spec is not None:
            o = self._open_spec
            bound = "sphere (free space)" if o.shape == "sphere" else \
                "hemisphere on an infinite baffle" if o.baffle == "infinite" else f"hemisphere, ground {o.ground}"
            lines.append(f"├─ {o.kind.capitalize()} air: bands {o.bands}, {bound}, {o.truncation.upper()}, "
                         f"{o.points_per_wavelength} points per wavelength")
        if self._room_spec is not None:
            r = self._room_spec
            describe = r.room.describe() if hasattr(r.room, "describe") else repr(r.room)
            lines.append(f"├─ {describe}: modes to {r.modes_to:g} × {r.f_max:g} Hz, loss factor {r.eta}")
        meshes = ([self.cavity_mesh.name] if self.cavity_mesh else []) + [b["path"].name for b in self.band_meshes] \
            + ([self.room_mesh.name] if self.room_mesh else [])
        lines.append(f"└─ Meshes: {', '.join(meshes) if meshes else 'not meshed'}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.tree()

    def __repr__(self) -> str:
        try:
            cfg = self.configuration
        except ValueError:
            cfg = "not configured"
        return f"Scene({cfg}, drivers {[d.name for d in self.drivers]})"
