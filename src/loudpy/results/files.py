"""
Where results go, and what made them — one convention for scripts and the interface:

    <simulation folder>/results/<simulation>/<study>_<YYYYmmdd_HHMMSS>.h5

    path = lp.result_path(HERE, "voltage_sweep")        that path for a new result (not written); with the study
                                                        as third argument, the study is stamped (a scene's store=)
    study.save(HERE, name="voltage_sweep")              the study's results written there, stamped with what made them
    res.save(HERE, name="voltage_sweep")                (the same for results in hand)
    res = lp.load(HERE, study="voltage_sweep")          the newest result of that study in the folder
    lp.results.files.results_of(HERE)                   every result file of the folder, newest last
    lp.NewestResult(HERE.parent / "01_driver_modes", "modes")    the newest result of a study of another folder,
                                                        found each time it is read (a document names it: a driver's
                                                        modes stay right when that simulation runs again)

The stamp (Results.provenance) is {"study", "simulation", "fingerprint"}: the fingerprint is the simulation document's
(<folder>/<name>.loudpy.json, lp.Document.fingerprint("study:<name>")) when the folder has one holding that study — the
interface and lp.Workspace then know whether the result is current; a script without a document still records its
study and simulation. The simulation is the folder's document name, else the folder's name. A folder may hold
several simulations (<name>.loudpy.json each, results/<name>/ each): a study built from its document
(lp.Document.study) carries its stamp, and its results go to that simulation's folder.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loudpy.errors import ResultsError

if TYPE_CHECKING:
    from loudpy.results.data import PathLike

RESULTS = "results"
SUFFIX = ".h5"


def _document(folder: Path, name: str | None = None):
    """The simulation document of a folder (<name>.loudpy.json; no name: its only one), or None (loudpy.document's,
    by name)."""
    from loudpy import hooks
    return hooks.call("folder_document", folder, name)


def simulation_of(folder) -> str:
    """The simulation's name: its document's, else the folder's name."""
    doc = _document(Path(folder))
    return doc.name if doc is not None else Path(folder).resolve().name


# (study: any study object — a Study, a Sweep …: its stamp is an attribute set on it, which none of them declares)
def result_path(folder: PathLike, name: str, study: Any = None, simulation: str | None = None,
                stamp: str | None = None) -> Path:
    """The file a new result of the study `name` goes to: <folder>/results/<simulation>/<name>_<stamp>.h5 (a free
    name: a second result in the same second gets _2 …). Not written; the folder is made. study: the study object
    that will write it (a scene solve(store=…)): stamped with what made it (Results.provenance).

        res = lp.FrequencyResponse(scene, drive=…).solve(FREQS, store=lp.result_path(HERE, "fr", study))"""
    if not str(name).strip() or any(c in str(name) for c in "/\\"):
        raise ResultsError(f"a study name for the result file, got {name!r}")
    folder = Path(folder)
    made = getattr(study, "provenance", None) or {}
    own = made.get("study") == name and "fingerprint" in made           # (a study from its document: its stamp)
    sim = simulation or (made.get("simulation") if own else None) or simulation_of(folder)
    if study is not None and not own:
        study.provenance = provenance(folder, name, sim)
    base = folder / RESULTS / sim
    base.mkdir(parents=True, exist_ok=True)
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    path = base / f"{name}_{stamp}{SUFFIX}"
    k = 2
    while path.exists():
        path = base / f"{name}_{stamp}_{k}{SUFFIX}"
        k += 1
    return path


def provenance(folder, study: str, simulation: str | None = None) -> dict:
    """What a result of `study` saved in `folder` is stamped with: {"study", "simulation"} and, when the folder's
    document holds that study, its "fingerprint"."""
    folder = Path(folder)
    doc = _document(folder, simulation)
    out: dict = {"study": study, "simulation": simulation or (doc.name if doc is not None else folder.resolve().name)}
    if doc is not None and any(s.get("name") == study for s in doc.studies):
        try:
            out["fingerprint"] = doc.fingerprint(f"study:{study}")
        except Exception:                                            # noqa: BLE001  (a study it cannot describe)
            pass
    return out


def stamp(results, made: dict) -> None:
    """Record what made results (Results.provenance) in their study settings (and those of each run of a sweep)."""
    for r in [results, *getattr(results, "results", [])]:
        st = getattr(r, "study", None)
        if isinstance(st, dict):
            st["provenance"] = dict(made)
        elif hasattr(r, "study"):
            r.study = {"provenance": dict(made)}


def save(results, folder, name: str, simulation: str | None = None) -> Path:
    """Write results where the convention puts them, stamped (the module docstring); returns the path."""
    from loudpy.results.schema import write
    made = getattr(results, "provenance", None) or {}
    own = made.get("study") == name and "fingerprint" in made           # (stamped by its document: kept)
    simulation = simulation or (made.get("simulation") if own else None)
    path = result_path(folder, name, simulation=simulation)
    if not own:
        stamp(results, provenance(folder, name, simulation))
    write(results, path)
    return path


def _study_of_name(stem: str, study: str) -> str | None:
    """The study a file's name says it holds: "<study>" or "<study>_<YYYYmmdd>_<HHMMSS>" (another name: None —
    "coupled_modes" is not a result of "coupled")."""
    import re
    return study if re.fullmatch(rf"{re.escape(study)}(_\d{{8}}_\d{{6}})?", stem) else None


def results_of(folder, study: str | None = None, simulation: str | None = None) -> list[Path]:
    """The result files of a simulation folder (results/<simulation>/, every simulation when it has several), those
    of one study when given (by their stamp, else their name), oldest first."""
    from loudpy.results.schema import info
    folder = Path(folder)
    base = folder / RESULTS
    dirs = [base / simulation] if simulation else ([p for p in base.iterdir() if p.is_dir()] + [base]
                                                   if base.is_dir() else [])
    out = []
    for d in dirs:
        for p in sorted(d.glob(f"*{SUFFIX}")) if d.is_dir() else []:
            if study is not None:
                try:
                    made = info(p).get("provenance") or {}
                except Exception as e:                               # noqa: BLE001  (a file being written, broken)
                    import warnings

                    from loudpy.errors import LoudpyWarning
                    warnings.warn(f"{p.name} left out of the results of {study!r}: it cannot be read ({e})",
                                  LoudpyWarning, stacklevel=2)
                    continue
                if made.get("study", _study_of_name(p.stem, study)) != study:
                    continue
            out.append(p)
    return sorted(out, key=lambda p: (p.stat().st_mtime, p.name))


def latest(folder, study: str, simulation: str | None = None) -> Path:
    """The newest result file of a study in a simulation folder."""
    found = results_of(folder, study, simulation)
    if not found:
        raise FileNotFoundError(f"no result of study {study!r} in {Path(folder) / RESULTS} (save one with "
                                f"study.save(folder, name={study!r}))")
    return found[-1]


@dataclass(frozen=True)
class NewestResult:
    """The newest result of a study in a simulation folder, found each time it is read (the file lp.load(folder,
    study=…) reads): what a document names instead of one stamped file, so it stays right when that simulation runs
    again — a driver's modes from another simulation, lp.Driver.from_modes(lp.NewestResult(folder, "modes"), …).
    The folder is kept absolute (a relative one is read from the working folder); a document writes it relative to
    its own folder."""
    folder: str | Path
    study: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "folder", Path(self.folder).expanduser().resolve())

    def path(self) -> Path:
        """The newest result file of the study now (FileNotFoundError when it has none yet: run that simulation)."""
        return latest(self.folder, self.study)


def result_file(path: PathLike | NewestResult) -> tuple[PathLike, NewestResult | None]:
    """(the file to read, the lp.NewestResult it was found by or None) of a path given where a result file goes."""
    return (path.path(), path) if isinstance(path, NewestResult) else (path, None)


__all__ = ["RESULTS", "result_path", "provenance", "stamp", "save", "results_of", "latest", "NewestResult",
           "simulation_of"]


def driver_modes(path, orders, f_max=None):
    """A driver's modes (loudpy.physics.modal.DriverModes) of the azimuthal orders `orders` from the result file of
    its lp.Modes study (format 3 or 2, or format 1), up to f_max — what lp.Driver.from_modes reads."""
    from loudpy.physics.modal import DriverModes
    from loudpy.results import load
    return DriverModes.from_results(load(path), orders, f_max=f_max)

