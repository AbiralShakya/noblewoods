"""A viewer run in an environment that cannot run it answers with the command line's fix message, not a worker's stack
trace (web/server.py /api/run; no simulation starts)."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("web.server", reason="the front-end server package (web/) is not in this checkout")

import vlsr.mappers.base as mapper_base

REPO = Path(__file__).resolve().parents[1]
MODEL = "examples/chips/qwen4_35b_a3b_config.json"


@pytest.fixture(scope="module")
def srv():
    from web import server
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _run(base, chip, mode):
    body = dict(yaml=(REPO / chip).read_text(), source=chip, model=MODEL, mode=mode)
    req = urllib.request.Request(base + "/api/run", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def test_missing_accelforge_in_the_viewer(srv, monkeypatch, tmp_path):
    monkeypatch.setenv("VLSR_CACHE", str(tmp_path))          # nothing cached: the run would start
    available = mapper_base.is_available
    monkeypatch.setattr(mapper_base, "is_available", lambda name: name != "accelforge" and available(name))
    r = _run(srv, "examples/chips/nw45_final.yaml", "isothermal")
    assert r["state"] == "setup_error"
    assert "lock environment" in r["error"] and "options.mapper: analytic" in r["error"] and "Traceback" not in r["error"]


def test_missing_hotspot_in_the_viewers_thermal_mode(srv, monkeypatch, tmp_path):
    monkeypatch.setenv("VLSR_CACHE", str(tmp_path))
    monkeypatch.setenv("VLSR_HOTSPOT", str(tmp_path / "no_hotspot_here"))
    r = _run(srv, "examples/chips/nw45_final.yaml", "thermal")
    assert r["state"] == "setup_error"
    assert "scripts/setup_env.sh" in r["error"] and "thermal: {mode: fixed, junction_c: 25}" in r["error"]


def test_other_endpoints_answer_with_the_fix_not_a_trace(srv, monkeypatch, tmp_path):
    monkeypatch.setenv("VLSR_CACHE", str(tmp_path))
    available = mapper_base.is_available
    monkeypatch.setattr(mapper_base, "is_available", lambda name: name != "accelforge" and available(name))
    body = dict(yaml=(REPO / "examples/chips/nw45_final.yaml").read_text(), source="examples/chips/nw45_final.yaml",
                model=MODEL, mode="isothermal")
    req = urllib.request.Request(srv + "/api/result", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 409
    payload = json.load(e.value)
    assert payload["state"] == "setup_error" and "lock environment" in payload["error"] and "trace" not in payload
