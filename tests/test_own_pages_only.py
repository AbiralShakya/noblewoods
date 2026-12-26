"""The local workbench answers its own page, not another web site open in the same browser."""
import pytest
from fastapi.testclient import TestClient

from vlsr.ui_server import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(hosted=False), base_url="http://localhost:8000") as c:
        yield c


@pytest.mark.parametrize("host", ["evil.example:8000", "localhost.evil.example", "", "127.0.0.1.nip.io:8000"])
def test_a_name_that_is_not_this_machine_is_refused(client, host):
    answer = client.get("/api/presets", headers={"host": host})
    assert answer.status_code == 403 and "localhost" in answer.json()["error"]


@pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:8000", "[::1]:8000", "192.168.1.20:8000"])
def test_this_machine_is_answered(client, host):
    assert client.get("/api/presets", headers={"host": host}).status_code == 200


def test_another_site_cannot_write_a_preset(client, tmp_path, monkeypatch):
    body = {"name": "x", "kind": "model", "content": "{}"}
    for headers in ({"origin": "http://evil.example"}, {"origin": "null"}, {"origin": "http://localhost:9999"}):
        assert client.post("/api/local-presets", json=body, headers=headers).status_code == 403
    assert client.post("/api/compile-prompt", json={"prompt": "h100"}, headers={"origin": "http://localhost:8000"}).status_code == 200
    assert client.post("/api/compile-prompt", json={"prompt": "h100"}, headers={"origin": "http://localhost:5173"}).status_code == 200      # vite


def test_a_proxy_s_name_can_be_allowed(monkeypatch):
    monkeypatch.setenv("VLSR_ALLOWED_HOSTS", "vlsr.lab.example")
    with TestClient(create_app(hosted=False)) as c:
        assert c.get("/api/presets", headers={"host": "vlsr.lab.example"}).status_code == 200


def test_the_public_demo_keeps_its_own_name():
    with TestClient(create_app(hosted=True)) as c:
        assert c.get("/api/presets", headers={"host": "demo.example"}).status_code == 200
