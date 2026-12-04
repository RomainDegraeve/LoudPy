"""
A simulation's report (lp.report): one self-contained HTML file of a simulation folder — the key numbers, the model
(parts, materials as used, boundaries, mesh), the studies (settings, result, computation time), the modes, and every
plot the document keeps, drawn on its study's newest result: once, or at each stop of its sliders (the first modes,
the frequencies nearest the 1/3-octave bands, a phase every 30°); a plot that cannot be drawn says why in its place.
Each picture is cut to what it draws, every frame of a slider alike.
"""
import base64
import gzip
import re

import numpy as np
import pytest

import loudpy as lp
from loudpy.plot.spec import Control
from loudpy.reporting import PHASE_STOPS, kept_plots, stops
from support import current_api as api

FREQS = [200.0, 500.0, 1000.0]
FRONT = "interface_acou_meca_front"
PLOTS = [
    {"name": "shapes", "quantity": "field", "field": "u", "view": "field", "study": "modes"},
    {"name": "on the axis", "quantity": "spl", "where": {"kind": "point", "point": [0.0, 0.1]}, "study": "response"},
    {"name": "front at an instant", "quantity": "displacement", "view": "curve", "axes": ["s"],
     "where": {"kind": "on", "name": FRONT}, "style": {"show": "instant"}, "study": "response"},
    {"name": "directivity", "quantity": "spl", "view": "polar", "axes": ["angle"], "style": {"mirror": True},
     "where": {"kind": "arc", "radius": 0.08, "from": 0.0, "to": 90.0, "step": 15.0}, "study": "response"},
    {"name": "no coil here", "quantity": "impedance", "study": "response"},
    {"name": "not run", "quantity": "spl", "study": "later"},
    {"name": "a file", "quantity": "spl", "export": {"format": "csv"}, "study": "response"},
]


@pytest.fixture(scope="module")
def simulation(mesh_dir, tmp_path_factory):
    """A folder: the FSI speaker's document (three studies, one not run) and the newest result of two."""
    folder = tmp_path_factory.mktemp("spk")
    model = api._meshed(api.speaker_model(acoustic=True), mesh_dir, api._speaker_tag(1e-3, True, False))
    studies = [{"name": "modes", "type": "Modes", "params": {"f_max": 3000.0}},
               {"name": "response", "type": "FrequencyResponse", "params": {"freqs": FREQS}},
               {"name": "later", "type": "Modes", "params": {"f_max": 1000.0}}]
    doc = lp.Document.of(model, studies, name="spk", plots=PLOTS)
    doc.save(folder / "spk.loudpy.json")
    modes = lp.Modes(model)
    modes.solve(f_max=3000.0)
    modes.save(folder, name="modes")
    response = lp.FrequencyResponse(model, drive=lp.Force(1.0))
    response.solve(FREQS)
    response.save(folder, name="response")
    return folder


def _blocks(page: str) -> dict[str, str]:
    """{a plot's name: its block of the page}."""
    return {re.search(r"<h3>(.*?)</h3>", b).group(1): b for b in page.split('<div class="plot"')[1:]}


def _size(picture: str) -> tuple[float, float]:
    """(width, height) in pt of a picture of the page (an SVG, gzip-compressed, in base64)."""
    svg = gzip.decompress(base64.b64decode(picture)).decode("utf-8")
    w, h = re.search(r'<svg[^>]* width="([\d.]+)pt" height="([\d.]+)pt"', svg).groups()
    return float(w), float(h)


def test_a_report_of_a_simulation_folder(simulation):
    path = lp.report(simulation, frames=4, dpi=40)
    assert path == simulation / "exports" / "spk_report.html"
    page = path.read_text(encoding="utf-8")
    for section in ("numbers", "model", "studies", "modes", "plots"):
        assert f'id="{section}"' in page and f'href="#{section}"' in page
    assert "first mode, m = 0" in page and "computation time" in page
    assert len(re.findall(r"<td>computed</td><td>[^<]* s, started 20\d\d-", page)) == 2     # each study run
    assert "<td>later</td>" not in page and "not run yet" in page
    plots = _blocks(page)
    assert list(plots) == ["shapes", "on the axis", "front at an instant", "directivity", "no coil here",
                           "not run"]                     # (an
    # export is a file, not a picture: left out)
    assert plots["shapes"].count('<figure class="frame') == 4 and plots["shapes"].count('class="controls"') == 1
    assert "frame" not in plots["on the axis"] and plots["on the axis"].count("<img") == 1
    instant = plots["front at an instant"]                         # a frequency (a third of the stops) × a phase
    assert instant.count('class="controls"') == 2 and instant.count('<figure class="frame') == 2 * PHASE_STOPS
    assert instant.count('<figure class="frame later"') == 2 * PHASE_STOPS - 2      # printed: the first phase of each
    assert 'data-k="1,11"' in instant and "phase: 330" in instant
    sizes = {_size(p) for p in re.findall(r'data-z="([^"]+)"', plots["directivity"])}
    assert plots["directivity"].count('<figure class="frame') == len(FREQS) and len(sizes) == 1    # (each frame
    # cut alike: the picture does not jump on its slider)
    (w, h), = sizes
    assert w > 1.25 * h                         # a half polar: the half it draws, not the square of its axes
    assert "not drawn:" in plots["no coil here"] and "no result of later" in plots["not run"]
    assert path.stat().st_size < 2e6


def test_the_plots_a_report_draws(simulation):
    doc = lp.Document.load(simulation / "spk.loudpy.json")
    doc.studies[1]["plots"] = [{"name": "kept by the study", "quantity": "spl", "where": PLOTS[1]["where"]},
                               {"name": "an export", "items": []}]
    names = [(p["name"], p.get("study")) for p in kept_plots(doc)]
    assert names[-1] == ("kept by the study", "response") and ("an export", "response") not in names
    assert ("a file", "response") not in names


def test_the_stops_of_a_slider():
    f = Control("f", "frequency", list(np.geomspace(20.0, 20000.0, 300)))
    at = stops(f, 30)
    assert len(at) == 30 and at == sorted(set(at)) and at[0] == 0 and at[-1] == 299
    bands = stops(f, 40)                                            # every 1/3-octave band: 31 from 20 Hz to 20 kHz
    assert len(bands) == 31
    thirds = np.log2(np.asarray(f.values)[bands] / 1000.0) * 3
    assert np.allclose(thirds, np.arange(-17, 14), atol=0.1)          # (within one step of the grid)
    assert stops(Control("mode", "mode", list(range(167))), 30) == list(range(30))
    assert stops(Control("phase", "phase", [float(x) for x in range(360)]), PHASE_STOPS) == list(range(0, 360, 30))
    assert stops(Control("t", "time", list(range(100))), 5) == [0, 25, 50, 74, 99]
    assert stops(Control("run", "run", [0, 1, 2]), 30) == [0, 1, 2]
