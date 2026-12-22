"""Hostile input: uploads, API keys, file references, the event stream, and YAML/JSON that is built to break a parser.

Everything here must end in an answer the reader can act on: never a hang, a 500, a traceback, a local path or a key.
"""
import ast
import asyncio
import concurrent.futures as cf
import json
import logging
import os
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from vlsr import design, safe_yaml, spec, ui_compiler, ui_engine, ui_extract, ui_server  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ("hardware: {extends: fabric_hbm}\n"
          "workload: {model: llama3_2_1b, phase: decode, batch: 1, context: 4096, parallelism: {tp: 4}}\n")
KEY = "sk-ant-canary-0123456789"
SPEC = b"# Acme X1\nBF16 990 TFLOPS\nMemory 80 GB HBM3\nMemory Bandwidth 3.35 TB/s\nTDP 700 W\nDie 814 mm2\n"
HF = {"model_type": "acme", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 100}
JSON_HEADERS = {"content-type": "application/json"}


def stand_in_point(cfg, thermal_mode, root, *, memory_table=False, floorplan=False):
    """Replaces the evaluator in a worker: instant, except at one context."""
    if cfg["workload"].get("context") == 1111:
        time.sleep(3)
    return {"ok": True, "feasible": False, "error_type": "StandIn", "refusal_reason": "stand-in"}


@pytest.fixture(scope="module")
def engine():
    original, ui_engine.run_point = ui_engine.run_point, stand_in_point
    eng = ui_engine.Engine(workers=2)
    yield eng
    eng.shutdown()
    ui_engine.run_point = original


@pytest.fixture(autouse=True)
def no_operator_keys(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def static(tmp_path_factory):
    folder = tmp_path_factory.mktemp("static")
    (folder / "index.html").write_text("<html>workbench app</html>")
    (folder / "assets").mkdir()
    return folder


@pytest.fixture(scope="module")
def hosted(engine, static):
    with TestClient(ui_server.create_app(hosted=True, engine=engine, static_dir=static),
                    raise_server_exceptions=False) as client:
        yield client


@pytest.fixture(scope="module")
def presets(tmp_path_factory):
    return tmp_path_factory.mktemp("presets")


@pytest.fixture(scope="module")
def local(engine, static, presets):
    with TestClient(ui_server.create_app(hosted=False, engine=engine, static_dir=static, presets_dir=presets),
                    raise_server_exceptions=False) as client:
        yield client


def clean(response, *statuses):
    """The response is JSON with an expected status and gives nothing about the server or a key away."""
    text = response.text
    assert response.status_code in statuses, (response.status_code, text[:300])
    for secret in (KEY, "Traceback", "site-packages", str(ROOT), str(Path.home()), tempfile.gettempdir()):
        assert secret not in text, (secret, text[:300])
    answer = json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} in a response"))
    assert response.status_code == 200 or (answer["ok"] is False and answer["error"])
    return answer


def evaluate(client, config, **extra):
    return client.post("/api/evaluate", json={"config_yaml": config, "include_sensitivity": False, **extra})


def workload(settings):
    return f"hardware: {{extends: fabric_hbm}}\nworkload: {{model: llama3_2_1b, {settings}}}\n"


# ----------------------------------------------------------------------------------------------------------------
# Uploads
# ----------------------------------------------------------------------------------------------------------------

DOCUMENTS = {
    "empty": ("a.pdf", b""), "nulls": ("a.txt", b"\0" * 1000), "blank": ("a.txt", b" \n\t "),
    "truncated pdf": ("a.pdf", b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"),
    "pdf header only": ("a.pdf", b"%PDF-"), "random pdf": ("a.pdf", random.Random(1).randbytes(5000)),
    "text named pdf": ("a.pdf", SPEC), "pdf named text": ("a.txt", b"%PDF-1.7\nxref\n"),
    "elf named json": ("a.json", b"\x7fELF" + random.Random(2).randbytes(3000)),
    "deep json list": ("a.json", b"[" * 200_000), "deep json object": ("a.json", b'{"a":' * 100_000),
    "closed deep json": ("a.json", b'{"hidden_size":1,"a":' + b"[" * 900 + b"]" * 900 + b"}"),
    "nan json": ("a.json", b'{"hidden_size":NaN,"num_hidden_layers":2}'),
    "overflowing json": ("a.json", b'{"hidden_size":1e999,"num_hidden_layers":2}'),
    "long integer": ("a.json", b'{"hidden_size":' + b"9" * 5000 + b"}"),
    "large integer": ("a.json", b'{"hidden_size":' + b"9" * 4000 + b',"num_hidden_layers":2,"vocab_size":5}'),
    "text for numbers": ("a.json", b'{"hidden_size":"x","num_hidden_layers":[1],"num_attention_heads":{},"vocab_size":true}'),
    "zero shape": ("a.json", b'{"hidden_size":0,"num_hidden_layers":0,"num_attention_heads":0}'),
    "surrogate": ("a.json", b'{"ops":[{"name":"\\ud800","flops":1}]}'),
    "surrogate config": ("a.json", b'{"hidden_size":8,"num_hidden_layers":2,"model_type":"\\ud800"}'),
    "ops of anything": ("a.json", b'{"ops":[1,null,{"name":{"a":1},"kind":[]}],"name":5}'),
    "nan ops": ("a.json", b'{"ops":[{"name":"a","flops":NaN}]}'),
    "deep yaml": ("a.yaml", b"a: " + b"[" * 100_000), "yaml tag": ("a.yaml", b"!!python/object/apply:os.system ['id']"),
    "endless rate": ("a.txt", b"BF16 " + b"9" * 400 + b" TFLOPS\nTDP " + b"9" * 400 + b" W\nmemory 80 GB\n"),
    "zero rate": ("a.txt", b"BF16 0 TFLOPS\nTDP 700 W\nmemory 0 GB\nDie 0 mm2\nclock 0 GHz\n"),
    "endless constants": ("k.py", b"M = " + b"9" * 3000 + b"\nN = " + b"9" * 3000 + b"\nK = 7\ntl.dot(a, b)\n"),
    "control characters": ("a.txt", b"\x1b]0;x\x07BF16 5 TFLOPS HBM3\x00\x01\x02 memory 80 GB\n"),
    "nel in the name": ("a.md", "# x\u2028y: z\x85w\nBF16 5 TFLOPS\n".encode()),
    "not utf-8": ("a.txt", b"\xff\xfe\x00\x01" * 50),
}


@pytest.mark.parametrize("name, data", DOCUMENTS.values(), ids=DOCUMENTS)
def test_hostile_documents_get_an_answer(hosted, name, data):
    started = time.perf_counter()
    answer = clean(hosted.post("/api/extract-doc", files={"file": (name, data)}), 200, 422)
    assert time.perf_counter() - started < 20
    if answer.get("ok"):
        assert yaml.safe_load(answer["config_yaml"])


def test_mutated_documents_get_an_answer():
    rng = random.Random(7)
    seeds = [("a.md", SPEC), ("a.json", json.dumps(HF).encode()), ("k.py", b"M = 8\ndef f():\n  tl.dot(a, b)\n"),
             ("a.json", b'{"ops": [{"name": "a", "kind": "matmul", "flops": 5, "m": 2}]}')]
    tokens = [b"\0", b"\xff", b"{", b"[", b"NaN", b"-1", b"1e999", b"9" * 40, b"|", b"\n", b'"', b"\\ud800", b"%PDF-", b"<"]
    deadline = time.monotonic() + 15
    for _ in range(600):
        name, data = rng.choice(seeds)
        data = bytearray(data)
        for _ in range(rng.randint(1, 6)):
            at = rng.randrange(len(data) + 1)
            data[at:at + rng.choice((0, 0, 1, 5))] = rng.choice(tokens)
        if data[:5] == b"%PDF-":
            continue
        try:
            json.dumps(ui_extract.extract(bytes(data), name), allow_nan=False).encode()
        except ui_extract.ExtractError:
            pass
        assert time.monotonic() < deadline


@pytest.mark.parametrize("name", [
    "../../etc/passwd", "/etc/passwd", "..\\..\\windows\\system.ini", "a\0b.txt", "a\r\nX-Evil: 1.txt", "\x1b[31mred.txt",
    "\u202egnp.txt", "..", ".", "", " ", None, "a" * 5000 + ".txt", "x\nhardware: {extends: evil}\n"])
def test_uploaded_names_become_one_short_printable_component(name):
    safe = ui_extract.safe_filename(name)
    assert safe and len(safe) <= ui_extract.MAX_NAME_CHARS and safe.isprintable()
    assert not set(safe) & set("/\\") and safe not in (".", "..")
    config = yaml.safe_load(ui_extract.extract(SPEC, name)["config_yaml"])      # the name is quoted in a comment line
    assert config["format"] == "vlsr.rates/1" and "hardware" not in config


def test_a_path_in_an_upload_name_goes_nowhere(hosted):
    answer = clean(hosted.post("/api/extract-doc", files={"file": ("../../etc/passwd", SPEC)}), 200)
    assert answer["validation"]["ok"] is True and ".." not in answer["config_yaml"]


def test_size_limits_hold_for_every_way_to_send_a_document(hosted):
    big = b"x" * (ui_server.MAX_UPLOAD_BYTES + 1)
    clean(hosted.post("/api/extract-doc", files={"file": ("a.pdf", big)}), 413)
    clean(hosted.post("/api/extract-doc", files={"file": ("a.pdf", big * 2)}), 413)
    clean(hosted.post("/api/extract-doc", data={"text": "x" * (2 * 1024 * 1024)}), 400, 413, 422)


@pytest.mark.parametrize("body, kind", [
    (b"--x\r\ngarbage", "multipart/form-data; boundary=x"), (KEY.encode(), "multipart/form-data"),
    (b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\"\r\n\r\ncut", "multipart/form-data; boundary=x"),
    (b"{}", "application/json"), (b"", "text/plain")])
def test_malformed_uploads_are_refused(hosted, body, kind):
    clean(hosted.post("/api/extract-doc", content=body, headers={"content-type": kind}), 400, 422)


@pytest.fixture()
def scratch(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setitem(sys.modules, "pypdf", None)     # as if it were not installed
    monkeypatch.setattr(ui_extract.shutil, "which", lambda name: "/opt/bin/pdftotext")
    return tmp_path


@pytest.mark.parametrize("outcome, message", [("timeout", "took more than"), ("failure", "damaged"), ("text", None)])
def test_pdf_scratch_files_are_removed(scratch, monkeypatch, outcome, message):
    seen = []

    def run(command, **kwargs):
        seen.append(Path(command[-2]).is_file())
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return types.SimpleNamespace(returncode=outcome == "failure", stdout=SPEC, stderr=b"/private/input.pdf: bad")

    monkeypatch.setattr(ui_extract.subprocess, "run", run)
    if message:
        with pytest.raises(ui_extract.ExtractError, match=message) as error:
            ui_extract.extract(b"%PDF-1.4", "a.pdf")
        assert str(scratch) not in str(error.value) and "/private" not in str(error.value)
    else:
        assert ui_extract.extract(b"%PDF-1.4", "a.pdf")["ok"] is True
    assert seen == [True] and list(scratch.iterdir()) == []


@pytest.mark.parametrize("pages, message", [(ui_extract.MAX_PDF_PAGES + 1, "pages"), (1000, "characters of text")])
def test_a_pdf_that_expands_is_refused_early(monkeypatch, pages, message):
    read = []

    class Page:
        def extract_text(self):
            read.append(1)
            return "x" * 100_000

    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(
        PdfReader=lambda stream: types.SimpleNamespace(pages=[Page()] * pages)))
    with pytest.raises(ui_extract.ExtractError, match=message):
        ui_extract.extract(b"%PDF-1.4", "a.pdf")
    assert len(read) <= ui_extract.MAX_DOCUMENT_CHARS // 100_000 + 1


def test_a_pdf_library_error_is_not_quoted(monkeypatch):
    def reader(stream):
        raise RuntimeError("cannot open /srv/app/secret/input.pdf")

    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=reader))
    with pytest.raises(ui_extract.ExtractError) as error:
        ui_extract.extract(b"%PDF-1.4", "a.pdf")
    assert "RuntimeError" in str(error.value) and "/srv" not in str(error.value)


# ----------------------------------------------------------------------------------------------------------------
# API keys
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path, body", [
    ("/api/compile-prompt", json.dumps({"api_key": KEY})),
    ("/api/compile-prompt", json.dumps({"api_key": [KEY], "prompt": "x"})),
    ("/api/compile-prompt", json.dumps({"api_key": KEY, "prompt": 5})),
    ("/api/compile-prompt", json.dumps([KEY])), ("/api/compile-prompt", json.dumps(KEY)),
    ("/api/compile-prompt", '{"api_key": "%s", "prompt": ' % KEY), ("/api/compile-prompt", '{"api_key": "%s", "prompt": NaN}' % KEY),
    ("/api/evaluate", json.dumps({"api_key": KEY})), ("/api/frontier", json.dumps({"api_key": KEY, "tp": "x"})),
])
def test_an_invalid_request_does_not_echo_its_key(hosted, local, path, body):
    for client in (hosted, local):
        answer = clean(client.post(path, content=body, headers={**JSON_HEADERS, "X-API-Key": KEY}), 422)
        assert all(set(row) == {"type", "loc", "msg"} for row in answer["detail"])


class Provider:
    """Stands in for httpx.Client: records who called with which key, and answers or fails."""

    calls = []
    fail = None

    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, *, headers, json):
        Provider.calls.append((url, headers, json))
        time.sleep(0.02)
        if Provider.fail:
            raise Provider.fail
        question = json["messages"][0]["content"].rsplit("Question: ", 1)[-1]
        reply = '{"set": {"workload.batch": %s}, "explanation": {"not": "text"}}' % question.split()[-1]
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"content": [{"text": reply}]})


@pytest.fixture()
def provider(monkeypatch):
    monkeypatch.setattr(httpx, "Client", Provider)
    monkeypatch.setattr(Provider, "calls", [])
    monkeypatch.setattr(Provider, "fail", None)
    return Provider


def ask(client, number, key, **extra):
    return client.post("/api/compile-prompt", json={"prompt": f"batch {number}", "api_key": key, "provider": "anthropic",
                                                    "validate": False, **extra})


def test_concurrent_visitors_keep_their_own_keys(hosted, provider):
    with cf.ThreadPoolExecutor(12) as pool:
        answers = list(pool.map(lambda n: ask(hosted, n, f"{KEY}-{n}"), range(1, 37)))
    for number, response in enumerate(answers, 1):
        answer = clean(response, 200)
        assert answer["used_llm"] is True and yaml.safe_load(answer["config_yaml"])["workload"]["batch"] == number
        assert isinstance(answer["explanation"], str)
    assert len(provider.calls) == 36
    for _, headers, sent in provider.calls:
        number = sent["messages"][0]["content"].split()[-1]
        assert headers["x-api-key"] == f"{KEY}-{number}" and KEY not in json.dumps(sent)


def test_a_key_is_not_stored_logged_or_handed_to_a_worker(hosted, engine, provider, monkeypatch, caplog, tmp_path):
    handed = []
    start = engine._start
    monkeypatch.setattr(engine, "_start", lambda *a, **k: handed.append((a, k)) or start(*a, **k))
    for name in ("HOME", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    caplog.set_level(logging.DEBUG)
    ask(hosted, 3, KEY, validate=True)
    provider.fail = httpx.HTTPError(f"401 for key {KEY}")
    failed = clean(ask(hosted, 4, KEY, validate=True), 200)
    assert failed["used_llm"] is False and "HTTPError" in failed["explanation"]
    upload = hosted.post("/api/extract-doc", files={"file": ("a.md", SPEC)}, data={"api_key": KEY, "provider": "anthropic"})
    assert "HTTPError" in clean(upload, 200)["unmodeled_notes"][-1]
    assert len(provider.calls) == 3 and handed
    assert KEY not in repr(handed) and KEY not in repr(engine._cache) and KEY not in caplog.text
    assert [p for p in tmp_path.rglob("*") if p.is_file() and KEY.encode() in p.read_bytes()] == []


@pytest.mark.parametrize("model", ["../../v1/files?x=", "a/../b", "a b", "a\r\nX: 1", "x" * 500, "a?key=1", "a#b"])
def test_a_model_name_cannot_redirect_the_keyed_request(provider, model):
    with pytest.raises(ValueError, match="not a model name"):
        ui_compiler.llm_json("s", "u", "google", KEY, model)
    assert provider.calls == []


def test_the_operators_key_runs_only_the_operators_model(hosted, provider, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "operator")
    ask(hosted, 2, None, model="most-expensive-model")
    ask(hosted, 2, KEY, model="my-choice")
    assert [sent["model"] for _, _, sent in provider.calls] == [ui_compiler.LLM_DEFAULT_MODELS["anthropic"], "my-choice"]


# ----------------------------------------------------------------------------------------------------------------
# File references on the hosted workbench
# ----------------------------------------------------------------------------------------------------------------

REFERENCES = ["/etc/passwd", "../../../etc/passwd", "a/../../b.yaml", "~/.ssh/id_rsa", "~root", "//etc/passwd",
              "file:///etc/passwd", "file:/etc/passwd", "FILE:///etc/passwd", "C:\\x", "..\\..\\x",
              "http://169.254.169.254/latest", ".env", ".git/config", "data/.hidden.yaml"]
FIELDS = {
    "model": lambda ref: {"workload": {"model": ref}}, "extends": lambda ref: {"hardware": {"extends": ref}},
    "hardware": lambda ref: {"hardware": ref}, "floorplan": lambda ref: {"hardware": {"floorplan": ref}},
    "floorplan.file": lambda ref: {"hardware": {"floorplan": {"file": ref}}},
    "process": lambda ref: {"hardware": {"process": ref}}, "tech": lambda ref: {"hardware": {"tech": ref}},
    "thermal_stack": lambda ref: {"hardware": {"cooling": {"thermal_stack": ref}}},
    "characterization": lambda ref: {"hardware": {"thermal": {"characterization": {"memory:x": {"file": ref}}}}},
    "expert_probs": lambda ref: {"workload": {"build": {"expert_probs": ref}}},
    "expert_routing": lambda ref: {"workload": {"build": {"expert_routing": {"file": ref}}}},
    "stack": lambda ref: {"options": {"stack": ref}}, "in a list": lambda ref: {"x": [{"file": ref}]},
}


def configured(patch):
    config = yaml.safe_load(CONFIG)
    for section, value in patch.items():
        config[section] = {**config.get(section, {}), **value} if isinstance(value, dict) else value
    return yaml.safe_dump(config)


@pytest.mark.parametrize("field", FIELDS)
def test_hosted_refuses_files_outside_the_bundled_data(hosted, engine, monkeypatch, field):
    monkeypatch.setattr(engine, "submit", lambda *a, **k: pytest.fail("reached the evaluator"))
    monkeypatch.setattr(engine, "run", lambda *a, **k: pytest.fail("reached a worker"))
    for reference in REFERENCES:
        if field == "hardware" and reference in (".env", "~root"):
            continue
        config = configured(FIELDS[field](reference))
        assert "bundled data" in clean(evaluate(hosted, config), 400)["error"], reference


def test_every_hosted_entry_point_checks_references(hosted):
    bad = configured({"hardware": {"extends": "/etc/passwd"}})
    for path, body in (("/api/sensitivity", {"config_yaml": bad}), ("/api/verify", {"config_yaml": bad}),
                       ("/api/sweep", {"config_yaml": bad, "param": "workload.batch", "values": [1]}),
                       ("/api/sweep", {"config_yaml": CONFIG, "param": "hardware.extends", "values": ["/etc/passwd"]}),
                       ("/api/sweep", {"config_yaml": CONFIG, "param": "hardware.floorplan", "values": [{"file": "/etc/passwd"}]})):
        assert "bundled data" in clean(hosted.post(path, json=body), 400)["error"]
    for body in ({"chips": ["fabric_hbm"], "model": "/etc/passwd"}, {"chips": ["/etc/passwd"]},
                 {"chips": ["fabric_hbm"], "custom_chip_yaml": "extends: /etc/passwd"}):
        answer = clean(hosted.post("/api/frontier", json={"batches": [1], **body}), 200)
        assert "bundled data" in answer["series"][-1]["points"][0]["refusal_reason"]
    compiled = clean(hosted.post("/api/compile-prompt", json={"prompt": "batch 4", "current_config_yaml": bad}), 200)
    assert "bundled data" in compiled["validation"]["refusal_reason"]


@pytest.mark.parametrize("option", ["timeloop_cache_dir", "timeloop_keep_workdir", "timeloop_threads"])
def test_hosted_visitors_do_not_choose_where_the_server_writes(hosted, local, option):
    config = CONFIG + f"options: {{mapper_options: {{{option}: x}}}}\n"
    assert "not available on the hosted" in clean(evaluate(hosted, config), 400)["error"]
    clean(evaluate(local, config), 200)


def test_legitimate_references_still_work(hosted, local, tmp_path):
    cited = configured({"hardware": {"evidence": {"source": {"document": "https://example.com/a/b.pdf"},
                                                  "basis": "3.5 GB/s per pin, 1/2 rate"}}})
    for config in (CONFIG, cited, CONFIG.replace("llama3_2_1b", "Qwen/Qwen3-8B"),
                   CONFIG.replace("llama3_2_1b", "./data/models/x/config.json")):
        clean(evaluate(hosted, config), 200)
    mine = tmp_path / "mine.yaml"
    assert evaluate(local, CONFIG.replace("fabric_hbm", str(mine))).status_code == 200      # your own machine


def test_static_paths_stay_inside_the_app(hosted):
    for path in ("/%00", "/" + "a" * 3000, "/%2e%2e/%2e%2e/etc/passwd", "/..%2f..%2fetc/passwd", "/%ff", "/%ed%a0%80"):
        response = hosted.get(path)
        assert response.status_code == 200 and "workbench app" in response.text, path
    for path in ("/assets/%00", "/assets/..%2f..%2fui_server.py", "/assets/" + "a" * 3000, "/api/nope"):
        clean(hosted.get(path), 404)


# ----------------------------------------------------------------------------------------------------------------
# The event stream, disconnects and concurrent work
# ----------------------------------------------------------------------------------------------------------------

@contextmanager
def serving(app):
    uvicorn = pytest.importorskip("uvicorn")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical", lifespan="off",
                                           timeout_graceful_shutdown=2))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    until(lambda: server.started)
    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(20)


def until(condition, timeout=20):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out waiting"
        time.sleep(0.02)


def raw(port, head, body=b""):
    connection = socket.create_connection(("127.0.0.1", port), timeout=20)
    connection.sendall(f"{head} HTTP/1.1\r\nHost: localhost\r\n".encode() + body)
    return connection


def test_a_reader_that_never_starts_is_not_subscribed(local):
    """The response object exists, but the connection is gone before its first byte: nothing iterates it."""
    route = next(r.endpoint for r in local.app.routes if getattr(r, "path", "") == "/api/ui/events")
    before = len(ui_server._sse_subscribers)
    asyncio.run(route())
    assert len(ui_server._sse_subscribers) == before


def test_abrupt_disconnects_leave_nothing_behind(engine, static, presets):
    app = ui_server.create_app(hosted=False, engine=engine, static_dir=static, presets_dir=presets)
    with serving(app) as port:
        base = f"http://127.0.0.1:{port}"
        assert httpx.get(f"{base}/api/ui/status").json()["subscribers"] == 0
        descriptors = open_descriptors()
        for _ in range(3):
            readers = [raw(port, "GET /api/ui/events", b"\r\n") for _ in range(10)]
            until(lambda: len(ui_server._sse_subscribers) == 10)
            assert httpx.post(f"{base}/api/ui/command", json={"action": "inspect"}).json()["subscribers"] == 10
            for reader in readers:
                reader.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")     # reset, no goodbye
                reader.close()
            until(lambda: not ui_server._sse_subscribers)
        for _ in range(5):
            raw(port, "GET /api/ui/events", b"\r\n").close()
        body = json.dumps({"config_yaml": CONFIG.replace("4096", "1111"), "include_sensitivity": False}).encode()
        raw(port, "POST /api/evaluate", b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body
            ).close()
        raw(port, "POST /api/evaluate", b"Content-Length: 5000\r\n\r\n{").close()       # leaves in mid-body
        assert httpx.post(f"{base}/api/evaluate", json={"config_yaml": CONFIG}, timeout=30).status_code == 200
        until(lambda: not ui_server._sse_subscribers and not engine._inflight)
        until(lambda: open_descriptors() <= descriptors + 2)
    assert len(engine._slots) == engine.TASK_SLOTS


def open_descriptors():
    return len(os.listdir("/dev/fd")) if os.path.isdir("/dev/fd") else 0


def test_events_are_valid_json_whatever_was_sent(local):
    class Queue(list):
        put_nowait = list.append

    reader = Queue()
    ui_server._sse_subscribers.append(reader)
    try:
        body = '{"action":"inspect","title":"a\\n\\ndata: x \\ud800","sweep":{"values":[NaN,1e999]}}'
        assert local.post("/api/ui/command", content=body, headers=JSON_HEADERS).status_code == 200
    finally:
        ui_server._sse_subscribers.remove(reader)
    assert "\n" not in reader[0]        # one event stays one event
    event = json.loads(reader[0], parse_constant=pytest.fail)
    assert event["sweep"]["values"] == [None, None]
    clean(local.post("/api/ui/command", json={"action": "rm"}), 400)
    clean(local.post("/api/ui/command", content="{", headers=JSON_HEADERS), 422)


def test_a_body_that_trickles_in_is_refused(engine, static, monkeypatch):
    monkeypatch.setattr(ui_server, "HOSTED_BODY_TIMEOUT_S", 0.3)
    monkeypatch.setattr(ui_server, "HOSTED_BODY_BYTES_PER_S", 2 ** 30)
    with serving(ui_server.create_app(hosted=True, engine=engine, static_dir=static)) as port:
        with raw(port, "POST /api/evaluate", b"Content-Length: 5000\r\n\r\n{") as connection:
            assert b" 408 " in connection.recv(200)


def test_valid_and_invalid_requests_together(hosted, engine):
    bodies = [CONFIG.replace("4096", str(5000 + i)) if i % 2 else workload("batch: .nan") for i in range(40)]
    with cf.ThreadPoolExecutor(16) as pool:
        answers = list(pool.map(lambda text: evaluate(hosted, text).status_code, bodies))
    assert answers == [200 if i % 2 else 400 for i in range(40)]
    until(lambda: not engine._inflight)
    assert len(engine._slots) == engine.TASK_SLOTS and engine.health()["state"] == "ok"


def test_an_unexpected_error_says_nothing_about_the_server(hosted, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError(f"{ROOT}/secret {KEY}")

    monkeypatch.setattr(ui_server.E, "parse_config", broken)
    assert "unexpected" in clean(evaluate(hosted, CONFIG), 500)["error"]


# ----------------------------------------------------------------------------------------------------------------
# YAML and JSON
# ----------------------------------------------------------------------------------------------------------------

LAUGHS = "\n".join(["a0: &a0 [lol, lol]"] + [f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 9)}]" for i in range(1, 12)]) + "\n"
BAD_CONFIGS = {
    "billion laughs": CONFIG + LAUGHS, "nested": CONFIG + "x: " + "[" * 5000 + "]" * 5000, "cycle": CONFIG + "x: &x [*x]",
    "nan": workload("batch: .nan"), "infinity": workload("context: .inf"), "nan key": CONFIG + "x: {.nan: 1}",
    "long number": workload("batch: " + "9" * 5000), "large number": workload("batch: " + "9" * 300),
    "sexagesimal": workload("batch: 1" + ":1" * 60_000), "no such date": workload("batch: 2001-99-99"),
    "bad float": workload("batch: !!float abc"), "bad int": workload("batch: !!int ''"), "bad bool": workload("batch: !!bool zz"),
    "bad time": workload("batch: !!timestamp zz"), "python tag": CONFIG + "x: !!python/object/apply:os.system ['id']",
    "binary": workload("batch: !!binary aGk="), "set": CONFIG + "x: !!set {a, b}",
    "hidden in an omap": CONFIG + "options: !!omap [stack: /etc/passwd]", "list as a key": CONFIG + "? [a, b]\n: 4",
    "repeated key": CONFIG + "workload: {model: a}", "null byte": workload('phase: "a\\0b"'),
    "surrogate": workload('phase: "\\ud800"'), "raw control character": CONFIG + "x: \x01",
    "model list": workload("batch: 1").replace("llama3_2_1b", "[1]"),
    "model mapping": workload("batch: 1").replace("llama3_2_1b", "{a: 1}"), "two documents": CONFIG + "---\na: 1",
    "not a mapping": "[1, 2]", "blank": " ",
}


@pytest.mark.parametrize("config", BAD_CONFIGS.values(), ids=BAD_CONFIGS)
def test_hostile_configurations_are_bad_requests(hosted, config):
    started = time.perf_counter()
    clean(evaluate(hosted, config), 400)
    clean(hosted.post("/api/compile-prompt", json={"prompt": "batch 4", "current_config_yaml": config,
                                                   "validate": False}), 400, 200 if config == " " else 400)
    clean(evaluate(hosted, CONFIG, previous_config_yaml=config), 200)
    assert time.perf_counter() - started < 10


@pytest.mark.parametrize("config", [
    "hardware: []\nworkload: {model: llama3_2_1b}", "hardware: 5\nworkload: {model: llama3_2_1b}",
    "hardware:\nworkload: {model: llama3_2_1b}", "hardware: {extends: [a]}\nworkload: {model: llama3_2_1b}",
    workload("parallelism: [1]"), workload("precision: [1]"), workload("batch: -1"), workload("batch: 2001-01-01"), workload("batch: x"), workload("context: [1]"),
    CONFIG.replace("llama3_2_1b", "qwen4_35b_a3b") + "options: {weight_prefetch: {hit_rate: x}}",
    CONFIG + "options: hi", CONFIG + "1: 2\nnull: 3", workload("phase: " + "a" * 200_000)])
def test_values_of_the_wrong_type_never_break_a_response(hosted, config):
    clean(evaluate(hosted, config), 200, 400)
    clean(hosted.post("/api/sensitivity", json={"config_yaml": config}), 200, 400)
    clean(hosted.post("/api/sweep", json={"config_yaml": config, "param": "workload.batch", "values": [1]}), 200, 400)


@pytest.mark.parametrize("value, status", [
    ("NaN", 400), ("1e999", 400), ("9" * 4000, 400), ("9" * 5000, 400), ('"\\ud800"', 400), ('"a\\u0000"', 400),
    ("[" * 400 + "]" * 400, 400), ("[" * 50_000 + "]" * 50_000, 400), ("{}", 200), ("null", 200)])
def test_hostile_sweep_values(hosted, value, status):
    body = '{"config_yaml": %s, "param": "workload.batch", "values": [%s]}' % (json.dumps(CONFIG), value)
    clean(hosted.post("/api/sweep", content=body, headers=JSON_HEADERS), status)


def test_odd_text_is_echoed_safely(hosted):
    for path, body in (("/api/frontier", '{"chips": ["\\ud800"], "batches": [1]}'),
                       ("/api/compile-prompt", '{"prompt": "batch 4 \\ud800 77", "validate": false}'),
                       ("/api/evaluate", '{"config_yaml": %s, "field_origins": {"a": "\\ud800"}}' % json.dumps(CONFIG))):
        clean(hosted.post(path, content=body, headers=JSON_HEADERS), 200)


def test_hostile_local_presets_are_refused_and_leave_no_file(local, presets):
    for body in ({"yaml": LAUGHS}, {"yaml": "a: 2001-99-99"}, {"yaml": 'a: "\\ud800"'}, {"yaml": "a: 1\na: 2"},
                 {"kind": "model", "content": '{"hidden_size": NaN}'}, {"kind": "model", "content": "[" * 100_000},
                 {"kind": "model", "content": '{"name": "\\ud800"}'}):
        clean(local.post("/api/local-presets", json={"name": "evil", **body}), 400)
    assert list(presets.iterdir()) == []


def test_error_text_is_cleaned_in_bounded_time(hosted):
    """The message quotes the visitor's own key, and one pattern took cubic time: 14 KB held the server for 2.5 s."""
    key = "fabric fields missing [], unknown [" * 3000
    started = time.perf_counter()
    clean(evaluate(hosted, CONFIG + f"? '{key}'\n: 1\n? '{key}'\n: 2\n"), 400)
    ui_engine.infeasibility(key)
    assert time.perf_counter() - started < 3
    assert ui_engine.plain_error("x: fabric fields missing ['a'], unknown ['b'] in {'c': 1}") == \
        "x: unknown setting 'b'; missing setting 'a'"


@pytest.mark.parametrize("read", [lambda path: design._read_mapping(path), spec.load_yaml], ids=["design", "spec"])
def test_files_are_read_with_the_same_care(tmp_path, read):
    path = tmp_path / "x.yaml"
    for text in (LAUGHS, "a: " + "[" * 5000 + "]" * 5000, "a: " + "[" * 80 + "]" * 80, "a: &a [*a]", "a: 2001-99-99", "a: 1\na: 2",
                 "a: !!python/name:os.system", "a: \x01", "? [a]\n: 1", "a: " + "9" * 5000):
        path.write_text(text)
        started = time.perf_counter()
        with pytest.raises((ValueError, yaml.YAMLError)):
            read(path)
        assert time.perf_counter() - started < 5, text[:40]
    path.write_text("a: &a {b: 1}\nc: {<<: *a, d: 2024-05-01}\n1: x\n")
    assert read(path)["c"]["b"] == 1
    deep = tmp_path / "x.json"
    deep.write_text('{"a":' * 100_000)
    with pytest.raises(ValueError):
        read(deep)
    deep.write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="duplicate key"):
        read(deep)


def test_design_files_refuse_numbers_that_are_not_finite(tmp_path):
    path = tmp_path / "x.yaml"
    for value in (".nan", ".inf", "-.inf"):
        path.write_text(f"a: [{{b: {value}}}]")
        with pytest.raises(ValueError, match="must be finite"):
            design._read_mapping(path)


@pytest.mark.parametrize("value", ["1e999GB", "e", "-", "1..2", "", "9" * 400, 10 ** 400, float("nan"), float("inf"), None, [], {}])
def test_quantities_must_be_finite(value):
    for parse in (spec.parse_bytes, spec.parse_bandwidth):
        with pytest.raises(ValueError):
            parse(f"{value}/s" if parse is spec.parse_bandwidth and isinstance(value, str) else value)


def test_quantities_still_parse():
    assert spec.parse_bytes("128MiB") == 2 ** 27 and spec.parse_bytes(5) == 5 and spec.parse_bandwidth("1.6e3Gb/s") == 2e11


def test_every_bundled_yaml_file_passes_the_loader():
    folders = (ROOT / "vlsr" / "presets", ROOT / "examples", ROOT / "data" / "techpacks", ROOT / "vlsr" / "chipspec")
    files = [path for folder in folders for path in folder.rglob("*.yaml")]
    assert len(files) > 50
    for path in files:
        spec.load_yaml(path)
    assert max(path.stat().st_size for path in files) < safe_yaml.MAX_FILE_NODES


def test_no_code_path_executes_its_input():
    """No unsafe YAML loader, eval, exec, pickle, or shell anywhere in the packages."""
    found = []
    for package in ("vlsr", "workloads", "silicon"):
        for path in (ROOT / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Call):
                    names = [ast.unparse(node.func)] + [f"{k.arg}=True" for k in node.keywords
                                                        if isinstance(k.value, ast.Constant) and k.value.value is True]
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [f"import {alias.name}" for alias in node.names] + [f"import {getattr(node, 'module', None)}"]
                found += [f"{path.relative_to(ROOT)}:{node.lineno} {name}" for name in names if name in {
                    "eval", "exec", "yaml.load", "yaml.unsafe_load", "yaml.full_load", "yaml.load_all", "os.system",
                    "shell=True", "allow_pickle=True", "trust_remote_code=True", "import pickle", "import dill",
                    "import marshal", "import shelve"}]
    assert found == []
