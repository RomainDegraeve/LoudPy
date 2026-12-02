"""
The lint of one edit (run on each .py file an editor or an agent has just written; the agents' hook calls it):
ruff with the project's rules (pyproject.toml) on the files given, less the rules a ratchet holds above 0
(tests/test_ratchets.py; for the interface, tests/test_ui_quality.py) — those are judged at the commit, against their
count. Every other rule is at 0, so any finding printed here is new: fix it before going on.

    python3 tools/lint_file.py FILE …      prints the findings (nothing when clean); exit 2 when ruff itself fails
"""
import ast
import json
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTERFACE = ["src/loudpy/ui/*", "tests/test_ui*.py"]           # (judged by the interface's own ratchets)


def held(ratchets: Path) -> set[str]:
    """The rules a ratchet file holds above 0: the "lint <rule>" keys of its dicts named …AT_MOST."""
    if not ratchets.exists():                                      # (a branch without them: every rule judged)
        return set()
    out = set()
    for node in ast.parse(ratchets.read_text()).body:
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                and any(isinstance(t, ast.Name) and t.id.endswith("AT_MOST") for t in node.targets)):
            continue
        for key, most in ast.literal_eval(node.value).items():
            if isinstance(key, str) and key.startswith("lint ") and most > 0:
                out.add(key.removeprefix("lint "))
    return out


def lint(path: Path) -> str:
    """ruff's findings on one file, the held rules' left out (filtered, not ignored: an ignored rule would make its
    `# noqa` look unused)."""
    rel = path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else str(path)
    ratchets = "test_ui_quality.py" if any(fnmatch(rel, p) for p in INTERFACE) else "test_ratchets.py"
    skip = held(ROOT / "tests" / ratchets)
    run = subprocess.run([sys.executable, "-m", "ruff", "check", "--output-format=json", "--no-cache", str(path)],
                         capture_output=True, text=True, cwd=ROOT, check=False)
    if run.returncode not in (0, 1):
        raise RuntimeError(run.stderr.strip() or run.stdout.strip())
    return "\n".join(f"{rel}:{f['location']['row']}:{f['location']['column']}: {f['code']} {f['message']}"
                     for f in json.loads(run.stdout or "[]") if f["code"] not in skip)


def main(files: list[str]) -> int:
    try:
        found = [out for f in files if f.endswith(".py") and (out := lint(Path(f)))]
    except RuntimeError as e:
        sys.stderr.write(f"lint_file: ruff failed: {e}\n")
        return 2
    if found:
        sys.stdout.write("\n".join(found) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
