"""MCP-to-browser UI bridge: SSE event delivery, vlsr_show_in_ui validation, and auto-sync."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from vlsr.ui_server import create_app, _sse_subscribers, _sse_lock, _sse_seq  # noqa: E402
from vlsr import mcp_server  # noqa: E402


LLAMA_HBM = ("hardware:\n  extends: fabric_hbm\nworkload:\n  model: tests/fixtures/hf_configs/qwen3_0p6b\n"
             "  phase: decode\n  batch: 1\n  context: 1024\n  parallelism:\n    tp: 4\n")


@pytest.fixture()
def client():
    app = create_app(warm=False)
    return TestClient(app)


# ---- SSE event bus ----

class TestSSEEventBus:
    def test_post_command_and_status(self, client):
        status = client.get("/api/ui/status").json()
        assert status["ok"] is True
        assert isinstance(status["subscribers"], int)
        assert isinstance(status["seq"], int)

        resp = client.post("/api/ui/command", json={"action": "inspect", "config_yaml": LLAMA_HBM})
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["seq"] > 0

    def test_invalid_action_rejected(self, client):
        resp = client.post("/api/ui/command", json={"action": "bogus"})
        assert resp.status_code == 400
        body = resp.json()
        assert body["ok"] is False

    def test_sse_delivers_event(self):
        import httpx
        import uvicorn

        app = create_app(warm=False)

        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
        server = uvicorn.Server(config)

        # uvicorn.Server doesn't expose the OS-assigned port until after
        # startup, so we run it in a background thread and wait for the
        # socket to be ready.
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        # Wait for the server to bind (it populates server.servers).
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if server.started:
                break
            time.sleep(0.05)
        assert server.started, "uvicorn did not start within 5 s"

        sockets = server.servers[0].sockets
        port = sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        received = []

        async def run():
            async with httpx.AsyncClient(base_url=base) as ac:
                async with ac.stream("GET", "/api/ui/events") as r:
                    assert r.status_code == 200
                    lines = r.aiter_lines()
                    first = await asyncio.wait_for(anext(lines), timeout=5)
                    assert first == ": connected"
                    post = await ac.post(
                        "/api/ui/command",
                        json={"action": "inspect", "config_yaml": "hw: test"},
                    )
                    assert post.status_code == 200
                    assert post.json()["subscribers"] >= 1
                    async for line in lines:
                        if line.startswith("data:"):
                            received.append(json.loads(line[len("data:"):]))
                            break

        try:
            asyncio.run(asyncio.wait_for(run(), timeout=5))
        finally:
            server.should_exit = True
            thread.join(timeout=3)

        assert len(received) == 1
        assert received[0]["action"] == "inspect"
        assert received[0]["config_yaml"] == "hw: test"
        assert "seq" in received[0]


# ---- vlsr_show_in_ui ----

class _FakeHandler(BaseHTTPRequestHandler):
    last_payload = None

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        _FakeHandler.last_payload = json.loads(self.rfile.read(length))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"ok": True, "subscribers": 1, "seq": 1}).encode())

    def log_message(self, *a):
        pass


class TestShowInUI:
    def test_invalid_mode(self):
        result = mcp_server.vlsr_show_in_ui(mode="bad")
        assert result["ok"] is False

    def test_compare_mode_builds_payload(self):
        server = HTTPServer(("127.0.0.1", 0), _FakeHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.handle_request, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{port}"
        with patch.dict(os.environ, {"VLSR_UI_URL": url}):
            mcp_server._ui_url_cache.update(url=None, ts=0)
            result = mcp_server.vlsr_show_in_ui(
                mode="compare", chips=["fabric_hbm"], model="qwen3_8b",
                phase="decode", context=4096, lens="performance",
            )
        t.join(timeout=3)
        server.server_close()
        assert result["ok"] is True
        assert result["mode"] == "compare"
        payload = _FakeHandler.last_payload
        assert payload["action"] == "compare"
        assert payload["chips"] == ["fabric_hbm"]
        assert payload["model"] == "qwen3_8b"

    def test_inspect_mode_with_sweep(self):
        server = HTTPServer(("127.0.0.1", 0), _FakeHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.handle_request, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{port}"
        with patch.dict(os.environ, {"VLSR_UI_URL": url}):
            mcp_server._ui_url_cache.update(url=None, ts=0)
            result = mcp_server.vlsr_show_in_ui(
                mode="inspect", config_yaml=LLAMA_HBM,
                stage_tab="sweep", sweep_param="workload.batch", sweep_values=[1, 2, 4],
            )
        t.join(timeout=3)
        server.server_close()
        assert result["ok"] is True
        payload = _FakeHandler.last_payload
        assert payload["action"] == "inspect"
        assert payload["sweep"]["param"] == "workload.batch"


# ---- Auto-sync from tools ----

class TestAutoSync:
    def test_design_syncs_without_failing_when_no_ui(self):
        with patch.dict(os.environ, {"VLSR_UI_URL": "http://127.0.0.1:19999"}):
            mcp_server._ui_url_cache.update(url=None, ts=0)
            result = mcp_server.vlsr_design(config_yaml=LLAMA_HBM)
        assert result["ok"] is True
        assert "ui_sync" not in result

    def test_sweep_syncs_without_failing_when_no_ui(self):
        with patch.dict(os.environ, {"VLSR_UI_URL": "http://127.0.0.1:19999"}):
            mcp_server._ui_url_cache.update(url=None, ts=0)
            result = mcp_server.vlsr_sweep(config_yaml=LLAMA_HBM, param="workload.batch", values=[1, 2])
        assert result["ok"] is True
        assert "ui_sync" not in result

    def test_design_attaches_ui_sync_when_server_up(self):
        server = HTTPServer(("127.0.0.1", 0), _FakeHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.handle_request, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{port}"
        with patch.dict(os.environ, {"VLSR_UI_URL": url}):
            mcp_server._ui_url_cache.update(url=None, ts=0)
            result = mcp_server.vlsr_design(config_yaml=LLAMA_HBM)
        t.join(timeout=3)
        server.server_close()
        assert result["ok"] is True
        assert result.get("ui_sync", {}).get("synced") is True


# ---- MCP summaries: PP > 1 keys, power/energy scope, structured refusals, inspect nulls ----

def _strict_json(value):
    return json.loads(json.dumps(value, allow_nan=False))


class TestSummaryKeys:
    def test_pipelined_result_maps_onto_single_rank_keys(self):
        # Shape of evaluate_routed_call / evaluate_pipeline output: no per-rank power, system ledger under
        # energy_by_component_j, critical path seconds in constraints, workload shape under "workload".
        result = {
            "kind": "inference",
            "hardware": {"name": "fabric_sram_mesh"},
            "workload": {"phase": "decode", "batch": 1, "context": 1024, "active_ranks": 8, "installed_ranks": 256,
                         "parallelism": {"tp": 4, "pp": 2, "dp": 1, "ep": 1, "microbatches": 1}},
            "results": {"feasible": True, "step_time_s": 0.01, "tokens_per_step_system": 1,
                        "system_energy_j": 4.0, "tokens_per_s": 100.0, "tokens_per_j": 0.25,
                        "energy_by_component_j": {"compute:mxu": 3.0, "static:leakage": 1.0},
                        "energy_scope": "assigned ranks over the request",
                        "pipeline": {"pp": 2}},
            "constraints": {"critical_path_seconds": {"compute:mxu": 0.008, "link:mesh": 0.002},
                            "infeasibility_reasons": [], "warnings": ["w"], "clock_limited_by": []},
        }
        out = mcp_server._summary(result)
        assert out["phase"] == "decode" and out["batch"] == 1 and out["seq_len"] == 1024 and out["chips"] == 8
        assert out["parallelism"]["pp"] == 2
        assert out["energy_by_component"] == {"compute:mxu": 3.0, "static:leakage": 1.0}
        assert out["time_by_component"] == {"compute:mxu": 0.008, "link:mesh": 0.002}
        assert out["j_per_token"] == pytest.approx(4.0)
        assert out["system_power_w"] == pytest.approx(400.0)
        assert out["power_w"] == pytest.approx(50.0)          # mean over the 8 active ranks
        assert "mean per active rank" in out["power_scope"]
        assert out["energy_scope"] == "assigned ranks over the request"
        assert out["installed_chips"] == 256
        assert out["warnings"] == ["w"]
        _strict_json(out)

    def test_single_rank_result_reports_system_power_and_scope(self):
        result = {
            "kind": "inference", "hardware": {"name": "fabric_hbm"},
            "comparison_scope": {"energy_boundary": "Model-priced dynamic and idle energy of the active ranks."},
            "results": {"feasible": True, "chips": 4, "power_w": 100.0, "j_per_token": 2.0,
                        "tokens_per_step_system": 8, "step_time_s": 0.1,
                        "time_by_component": {"compute": 0.1}, "energy_by_component": {"compute": 1.0},
                        "thermal_detail": {"installed_idle": {"installed_rank_slots": 8, "power_w": 40.0}}},
        }
        out = mcp_server._summary(result)
        assert out["power_w"] == 100.0
        assert out["system_power_w"] == pytest.approx(160.0)       # J/token x tokens per step / step time
        assert out["installed_idle_w"] == 40.0 and out["installed_chips"] == 8
        assert out["power_scope"].startswith("per active rank")
        assert out["energy_scope"].startswith("Model-priced")

    def test_infeasible_single_rank_result_still_reports_system_power(self):
        result = {"kind": "inference",
                  "results": {"feasible": False, "chips": 2, "power_w": 50.0, "j_per_token": None,
                              "thermal_detail": {"installed_idle": {"installed_rank_slots": 4, "power_w": 10.0}}}}
        out = mcp_server._summary(result)
        assert out["system_power_w"] == pytest.approx(110.0)
        assert out["power_w"] == 50.0

    def test_non_finite_power_is_not_propagated(self):
        out = _strict_json(mcp_server._json_safe(mcp_server._summary(
            {"kind": "design", "results": {"feasible": True, "power_w": float("nan")}})))
        assert out["power_w"] is None and "system_power_w" not in out


class TestStructuredRefusals:
    TEXT = "hardware: {extends: fabric_hbm}\nworkload: {model: llama3_2_1b, batch: 1}\n"

    def _design(self, monkeypatch, error):
        import vlsr.design

        def refuse(*args, **kwargs):
            raise error
        monkeypatch.setattr(vlsr.design, "evaluate_config", refuse)
        monkeypatch.setattr(mcp_server, "_push_to_ui", lambda payload: {"synced": False})
        return _strict_json(mcp_server.vlsr_design(self.TEXT))

    def test_capacity_error_is_an_infeasible_answer(self, monkeypatch):
        from vlsr.mappers.base import CapacityError

        answer = self._design(monkeypatch, CapacityError("weights exceed 'hbm' capacity", tensor="w",
                                                         required_resident_bytes=1e12, eligible_tiers=("hbm",)))
        assert answer["ok"] is True and answer["feasible"] is False and answer["status"] == "infeasible"
        assert answer["infeasibility_reasons"] == ["weights exceed 'hbm' capacity"]
        assert answer["error_type"] == "CapacityError" and answer["eligible_tiers"] == ["hbm"]

    def test_process_capability_error_is_unavailable(self, monkeypatch):
        from vlsr.process_nodes import ProcessCapabilityError

        answer = self._design(monkeypatch, ProcessCapabilityError("tech.node", "no SRAM macro at 3 nm"))
        assert answer["ok"] is True and answer["feasible"] is None and answer["status"] == "unavailable"
        assert answer["field"] == "tech.node" and answer["reason"] == "no SRAM macro at 3 nm"

    def test_missing_characterization_is_unavailable(self, monkeypatch):
        from vlsr.mappers.base import MemoryCharacterizationError

        answer = self._design(monkeypatch, MemoryCharacterizationError("memory.hbm: give random_access_efficiency"))
        assert answer["ok"] is True and answer["feasible"] is None and answer["status"] == "unavailable"
        assert "random_access_efficiency" in answer["reason"]

    def test_other_evaluator_errors_stay_errors(self, monkeypatch):
        answer = self._design(monkeypatch, ValueError("workload.batch must be positive"))
        assert answer["ok"] is False and "must be positive" in answer["error"]["message"]


class TestInspectNulls:
    def test_unstated_zero_area_and_leakage_become_null(self):
        rows = [{"name": "mxu", "area_mm2": 0.0, "leakage_w": 0.0},
                {"name": "vpu", "area_mm2": 12.5, "leakage_w": 0.0}]
        declared = [{"name": "mxu"}, {"name": "vpu", "area_mm2": 12.5, "leakage_w": 0}]
        cleaned = mcp_server._unstated_as_null(rows, declared)
        assert cleaned[0]["area_mm2"] is None and cleaned[0]["leakage_w"] is None
        assert cleaned[1]["area_mm2"] == 12.5 and cleaned[1]["leakage_w"] == 0.0      # a stated 0 is kept
        assert rows[0]["area_mm2"] == 0.0                                             # input untouched
        by_name = mcp_server._unstated_as_null({"hbm": {"area_mm2": 0.0}}, None)
        assert by_name["hbm"]["area_mm2"] is None

    @pytest.mark.parametrize("preset, area", [("amd_mi300x", 880), ("nvidia_b200", 1600)])
    def test_rate_preset_reports_name_and_package_area(self, preset, area):
        answer = _strict_json(mcp_server.vlsr_validate_and_inspect("hardware: {extends: %s}\n" % preset))
        assert answer["ok"] is True, answer
        assert answer["hardware"]
        assert answer["package_area_mm2"] == area

    def test_instructions_carry_the_configuration_schema(self):
        for text in (mcp_server.INSTRUCTIONS, mcp_server.vlsr_design.__doc__, mcp_server.vlsr_sweep.__doc__):
            assert "hardware: {extends:" in text
            assert "parallelism: {tp:" in text and "precision: {weights:" in text
