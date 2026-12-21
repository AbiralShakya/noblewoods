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
