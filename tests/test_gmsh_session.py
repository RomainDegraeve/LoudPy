"""
gmsh started in one place (loudpy.geometry.gmsh_session.start_gmsh). gmsh's initialize sets the broken-pipe signal
(SIGPIPE) back to its default at the C level and leaves it so: a process that had used gmsh then died at its next
write to a closed pipe or socket instead of getting BrokenPipeError — the interface, its page gone, exit 141 in the
middle of a report. Every start puts the signal back to ignored, as Python leaves it.
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import loudpy

SRC = Path(loudpy.__file__).resolve().parent
WRITE_TO_A_CLOSED_PIPE = """
import os
from loudpy.geometry.gmsh_session import gmsh_module, gmsh_session
with gmsh_session() as gmsh:
    gmsh.model.add("a")
gmsh_module().finalize()
r, w = os.pipe()
os.close(r)
try:
    os.write(w, b"x")
except BrokenPipeError:
    print("BrokenPipeError")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="no SIGPIPE on Windows")
def test_a_process_that_used_gmsh_survives_a_closed_pipe():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(SRC.parent), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, "-c", WRITE_TO_A_CLOSED_PIPE], capture_output=True, text=True, env=env,
                         timeout=120, check=False)
    assert out.returncode == 0, f"killed by signal {-out.returncode}" if out.returncode < 0 else out.stderr
    assert out.stdout.strip() == "BrokenPipeError"


def test_gmsh_is_started_in_one_place():
    """No gmsh.initialize(...) call but start_gmsh's (the code of the package, the interface's too)."""
    found = [f"{f.relative_to(SRC)}:{node.lineno}" for f in sorted(SRC.rglob("*.py"))
             for node in ast.walk(ast.parse(f.read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "initialize"
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "gmsh"]
    assert [where.split(":")[0] for where in found] == ["geometry/gmsh_session.py"], found   # (start_gmsh's)
