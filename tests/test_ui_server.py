"""Workbench server: every endpoint, the starter scenes, sweeps, prompt compilation, document extraction and the
hosted guardrails, against the real evaluator and the bundled models (no network)."""
import json
import re
import shutil

import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from vlsr import ui_compiler, ui_engine, ui_server  # noqa: E402
from vlsr.ui_server import STARTER_SCENES, create_app  # noqa: E402

LLAMA_HBM = ("hardware:\n  extends: fabric_hbm\nworkload:\n  model: llama3_2_1b\n  phase: decode\n  batch: 1\n"
             "  context: 4096\n  parallelism:\n    tp: 4\n")
QWEN_SRAM = ("hardware:\n  extends: fabric_sram_mesh\nworkload:\n  model: qwen3_8b\n  phase: decode\n  batch: 1\n"
             "  context: 4096\n  parallelism:\n    tp: 4\n")

SPEC_MD = """# Acme X100 Accelerator Datasheet

| Specification | Value |
|---|---|
| BF16 Tensor Throughput (dense) | 990 TFLOPS |
| INT8 Tensor Throughput | 1979 TOPS |
| GPU Memory | 80 GB HBM3 |
| Memory Bandwidth | 3.35 TB/s |
| NVLink | 900 GB/s |
| Max TDP | 700 W |
| Process | TSMC 4 nm |
| Die size | 814 mm² |
| Streaming Multiprocessors | 132 SMs |
| Boost clock | 1980 MHz |
"""

TRITON = """import triton
import triton.language as tl

BLOCK_M = 128

@triton.jit
def attn_fwd(Q, K, V, Out):
    q = tl.load(Q)
    qk = tl.dot(q, tl.load(K))
    p = tl.exp(qk - tl.max(qk, 1)[:, None])
    acc = tl.dot(p.to(tl.bfloat16), tl.load(V))
    tl.store(Out, acc / tl.sum(p, 1)[:, None])
"""


@pytest.fixture(scope="module")
def engine():
    eng = ui_engine.Engine(workers=4)
    yield eng
    eng.shutdown()


@pytest.fixture(scope="module")
def presets_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("presets")


@pytest.fixture(scope="module")
def client(engine, presets_dir, tmp_path_factory):
    static = tmp_path_factory.mktemp("no_static")
    app = create_app(hosted=False, engine=engine, presets_dir=presets_dir, static_dir=static)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def warmed(engine):
    """Start every scene's evaluation at once so the suite's evaluations overlap in the worker pool."""
    futures = []
    for text in [s["config_yaml"] for s in STARTER_SCENES] + [LLAMA_HBM]:
        resolved = ui_engine.resolve(ui_engine.parse_config(text))[0]
        cfg = ui_engine.evaluation_config(resolved, hosted=False, local_dir=None)
        futures.append(engine.submit(ui_engine.cache_key(resolved, "fast"), cfg, "fast"))
    return futures


def test_health(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True and body["hosted"] is False
    assert body["backends"]["core"] is True
    assert set(body["backends"]) >= {"core", "hotspot", "accelforge", "ramulator", "ngspice"}
    assert isinstance(body["llm_configured"], bool) and body["version"]


def test_presets_lists_models_hardware_and_scenes(client):
    body = client.get("/api/presets").json()
    ids = {p["id"] for p in body["hardware_presets"]}
    assert {"fabric_hbm", "fabric_direct_dram", "fabric_sram_mesh", "nvidia_a100_sxm4_80gb"} <= ids
    assert {p["category"] for p in body["hardware_presets"]} == {"fabric", "real"}
    models = {m["id"]: m for m in body["models"]}
    assert len(models) == 16 and {"muse_glimmer_30b", "deepseek_v4_1_flash", "qwen3_8b", "qwen4_35b_a3b", "llama3_2_1b", "llama3_1_70b", "qwen3_5_2b"} <= set(models)
    assert sum(m["featured"] for m in models.values()) == 4 and all(m["aliases"] and m["kind"] for m in models.values())
    assert models["qwen4_35b_a3b"]["is_moe"] is True
    assert len(body["starter_scenes"]) == 4
    for scene in body["starter_scenes"]:
        assert {"id", "title", "prompt", "description", "config_yaml", "sweep_param", "sweep_values"} <= set(scene)
    assert body["local_presets"] == []


@pytest.mark.parametrize("scene", STARTER_SCENES, ids=[s["id"] for s in STARTER_SCENES])
def test_starter_scene_evaluates(client, warmed, scene):
    r = client.post("/api/evaluate", json={"config_yaml": scene["config_yaml"], "include_sensitivity": False,
                                           "include_floorplan": False, "include_memory_table": False})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] and body["feasible"], body.get("refusal_reason")
    head = body["headline"]
    assert head["tokens_per_s"] > 0 and head["energy_j_per_token"] > 0 and head["power_w"] > 0
    assert head["die_area_mm2"] > 0 and head["thermal_status"].startswith("fast_screen")
    assert body["binding_chain"] and abs(sum(b["share_pct"] for b in body["binding_chain"]) - 100) < 5
    assert body["energy_breakdown"]
    # The scene's own sweep parameter is a path the configuration can take.
    ui_engine.with_value(ui_engine.parse_config(scene["config_yaml"]), scene["sweep_param"], scene["sweep_values"][0])


def test_evaluate_full_response(client, warmed):
    r = client.post("/api/evaluate", json={"config_yaml": LLAMA_HBM, "field_origins": {"workload.batch": "inferred"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["cache_key"]) == 64 and body["feasible"]
    head = body["headline"]
    assert head["energy_mj_per_token"] == pytest.approx(head["energy_j_per_token"] * 1e3)
    assert head["cost_per_million_tokens_usd"] > 0
    assert "W/mm²" in head["thermal_label"]
    top = body["binding_chain"][0]
    assert top["category"] in ("compute", "memory", "network", "clock") and top["related_knobs"]
    knobs = {k for row in body["binding_chain"] for k in row["related_knobs"]}
    assert "hardware.logic.fold_pipelining" in knobs and "workload.batch" in knobs
    card = {row["path"]: row for row in body["assumptions_card"]}
    assert card["workload.batch"]["origin"] == "inferred" and card["workload.batch"]["impact_pct"] is not None
    assert card["workload.batch"]["sweepable"] and card["workload.batch"]["options"]
    assert card["hardware.logic.fold_pipelining"]["value"] == "none"
    impacts = [row["impact_pct"] for row in body["assumptions_card"] if row["impact_pct"] is not None]
    assert impacts == sorted(impacts, reverse=True)
    prov = {row["path"]: row for row in body["provenance"]}
    assert prov["hardware.logic.fold_pipelining"]["status"] == "characterized"
    assert {"characterized", "extrapolated"} & {row["status"] for row in body["provenance"]}
    assert body["floorplan_svg"].startswith("<svg") and "</svg>" in body["floorplan_svg"]
    tiers = {row["tier"]: row for row in body["memory_table"]}
    assert tiers["hbm"]["capacity_gb"] > 1 and tiers["hbm"]["bandwidth_gb_s"] > 100
    assert tiers["hbm"]["energy_pj_per_bit"] > 0
    assert "llama3_2_1b" in body["resolved_yaml"] and body["cli_command"].startswith("vlsr design")
    assert "Llama-3.2-1B.config.json" in body["cli_yaml"]
    again = client.post("/api/evaluate", json={"config_yaml": LLAMA_HBM}).json()
    assert again["cached"] and again["cache_key"] == body["cache_key"]
    assert again["headline"]["tokens_per_s"] == head["tokens_per_s"]


def test_evaluate_infeasible_returns_fixes(client):
    body = client.post("/api/evaluate", json={"config_yaml": QWEN_SRAM, "include_sensitivity": True}).json()
    assert body["ok"] and body["feasible"] is False
    assert "fits in no memory level" in body["refusal_reason"]
    assert body["feasibility_fixes"] and all("patch" in fix for fix in body["feasibility_fixes"])
    assert body["headline"] is None


@pytest.mark.parametrize("text", ["", "not: [valid", "- a list", "workload: {model: x}",
                                  "hardware: fabric_hbm\nworkload: {batch: 2}"])
def test_evaluate_rejects_bad_config(client, text):
    r = client.post("/api/evaluate", json={"config_yaml": text})
    assert r.status_code == 400 and r.json()["ok"] is False


def test_evaluate_rejects_unknown_thermal_mode(client):
    assert client.post("/api/evaluate", json={"config_yaml": LLAMA_HBM, "thermal_mode": "x"}).status_code == 400


def test_sweep_logic_knob_and_extrapolated_provenance(client):
    r = client.post("/api/sweep", json={"config_yaml": LLAMA_HBM, "param": "hardware.logic.fold_pipelining",
                                        "values": ["none", "pipelined"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["param_label"] == "Array fold pipelining"
    assert [p["value"] for p in body["points"]] == ["none", "pipelined"]
    assert all(p["feasible"] and p["tokens_per_s"] > 0 and p["binding_label"] for p in body["points"])
    pipelined = ui_engine.dump_yaml(ui_engine.with_value(ui_engine.parse_config(LLAMA_HBM),
                                                         "hardware.logic.fold_pipelining", "pipelined"))
    ev = client.post("/api/evaluate", json={"config_yaml": pipelined, "include_sensitivity": False,
                                            "include_floorplan": False, "include_memory_table": False}).json()
    assert ev["cached"]
    prov = {row["path"]: row for row in ev["provenance"]}
    assert prov["hardware.logic.fold_pipelining"]["status"] == "extrapolated"


def test_sweep_batch_with_compare(client):
    compare = LLAMA_HBM.replace("fabric_hbm", "fabric_direct_dram")
    body = client.post("/api/sweep", json={"config_yaml": LLAMA_HBM, "param": "workload.batch", "values": [1, 4],
                                           "compare_config_yaml": compare}).json()
    assert body["ok"] and len(body["points"]) == 2 and len(body["compare_points"]) == 2
    assert body["points"][1]["tokens_per_s"] > body["points"][0]["tokens_per_s"]
    assert body["crossover"] is None or {"at_value", "from", "to"} <= set(body["crossover"])


def test_sweep_limits(client):
    assert client.post("/api/sweep", json={"config_yaml": LLAMA_HBM, "param": "workload.batch",
                                           "values": list(range(1, 40))}).status_code == 400
    assert client.post("/api/sweep", json={"config_yaml": LLAMA_HBM, "param": "bad path!",
                                           "values": [1]}).status_code == 400
    assert client.post("/api/sweep", json={"config_yaml": LLAMA_HBM, "param": "workload.batch",
                                           "values": []}).status_code == 400


def test_crossover_detection():
    from vlsr.ui_server import _crossover

    pts = [{"value": 1, "feasible": True, "binding_label": "HBM3 pin rate"},
           {"value": 16, "feasible": True, "binding_label": "Matrix arrays"}]
    assert _crossover(pts) == {"at_value": 16, "from": "HBM3 pin rate", "to": "Matrix arrays"}
    named = [{**point, "value": value} for point, value in zip(pts, ("qwen3_8b", "llama3_2_1b"))]
    assert _crossover(named) is None, "models have no order for the bottleneck to change along"


# ---------------------------------------------------------------------------------------------------------------
# Prompt compilation
# ---------------------------------------------------------------------------------------------------------------

def test_compile_flagship_prompt_validates(client, warmed):
    scene = STARTER_SCENES[0]
    r = client.post("/api/compile-prompt", json={"prompt": scene["prompt"]})
    assert r.status_code == 200, r.text
    body = r.json()
    config = yaml.safe_load(body["config_yaml"])
    assert config["hardware"]["extends"] == "fabric_hbm" and config["workload"]["model"] == "qwen3_8b"
    assert body["sweep_spec"] == {"param": "workload.batch", "values": [1, 2, 4, 8, 16, 32, 64]}
    assert body["view_intent"] == "compare" and body["used_llm"] is False
    assert yaml.safe_load(body["compare_config_yaml"])["hardware"]["extends"] == "fabric_direct_dram"
    assert body["branch_alternatives"][0]["active"] and body["branch_alternatives"][1]["id"] == "fabric_direct_dram"
    assert "workload.context" in body["inferred_fields"] and body["field_origins"]["workload.model"] == "explicit"
    assert body["validation"]["checked"] and body["validation"]["feasible"]
    assert body["explanation"]


def test_compile_sram_prompt_flags_infeasible(client):
    body = client.post("/api/compile-prompt",
                       json={"prompt": "How fast is Qwen3-8B decode on a fast SRAM chip?"}).json()
    assert yaml.safe_load(body["config_yaml"])["hardware"]["extends"] == "fabric_sram_mesh"
    assert set(body["inferred_fields"]) >= {"workload.batch", "workload.context"}
    assert body["validation"]["feasible"] is False and body["validation"]["feasibility_fixes"]
    assert any(u["label"] == "Infeasible as compiled" for u in body["unmodeled_constraints"])
    assert {b["id"] for b in body["branch_alternatives"]} >= {"fabric_hbm"}


def test_compile_edits_current_config_never_silent(client):
    body = client.post("/api/compile-prompt", json={
        "prompt": "batch 16, 8k context, tp 8, pipelined folds, broadcast weight load, 2 vector banks, "
                  "split reduction, accumulator partial sums, 4 rows per cycle, frobnicate 37 widgets, nvfp4",
        "current_config_yaml": LLAMA_HBM, "validate": False}).json()
    config = yaml.safe_load(body["config_yaml"])
    assert config["workload"]["batch"] == 16 and config["workload"]["context"] == 8192
    assert config["workload"]["parallelism"]["tp"] == 8
    assert config["hardware"]["logic"] == {"fold_pipelining": "pipelined", "weight_load_mode": "broadcast",
                                           "weight_load_rows_per_cycle": 4, "partial_sum_unit": "accumulator",
                                           "vector_banks_per_array": 2, "split_reduction": True}
    assert "- workload.batch: 1" in body["yaml_diff"] and "+ workload.batch: 16" in body["yaml_diff"]
    assert body["field_origins"]["workload.batch"] == "explicit"
    texts = " ".join(u["text"] for u in body["unmodeled_constraints"])
    assert "37 widgets" in texts and "nvfp4" in texts
    assert body["validation"] == {"checked": False}


def test_compile_moe_prefetch_and_logic_on_product(client):
    body = client.post("/api/compile-prompt", json={
        "prompt": "Qwen4 MoE on HBM with speculative expert prefetch at hit rate 80%, batch 16", "validate": False}).json()
    config = yaml.safe_load(body["config_yaml"])
    assert config["workload"]["model"] == "qwen4_35b_a3b" and config["hardware"]["extends"] == "fabric_hbm"
    assert config["options"]["weight_prefetch"] == {"speculate_gathers": True, "hit_rate": 0.8}
    body = client.post("/api/compile-prompt", json={"prompt": "A100 with pipelined folds", "validate": False}).json()
    assert yaml.safe_load(body["config_yaml"])["hardware"] == {"extends": "nvidia_a100_sxm4_80gb"}
    assert any("fabric" in u["reason"] for u in body["unmodeled_constraints"])


def test_compile_context_sweep_and_prefill():
    out = ui_compiler.compile_prompt("Llama 1B prefill, sweep context from 1k to 16k on direct-bonded DRAM", None)
    assert out["config"]["workload"]["phase"] == "prefill"
    assert out["sweep_spec"]["param"] == "workload.context"
    assert out["sweep_spec"]["values"][0] == 1024 and out["sweep_spec"]["values"][-1] == 16384
    assert out["config"]["hardware"]["extends"] == "fabric_direct_dram" and out["view_intent"] == "sweep"


def test_compile_with_llm_patch(client, monkeypatch):
    seen = {}

    def fake(system, user, provider, key, model=None, timeout=30.0):
        seen.update(provider=provider, key=key)
        return {"set": {"workload.batch": 32, "hardware.extends": "fabric_direct_dram", "bogus.path": 1},
                "sweep": None, "view_intent": "evaluate", "unmodeled": [{"text": "p99", "reason": "SLO"}],
                "explanation": "Batch 32 on direct-bonded DRAM."}

    monkeypatch.setattr(ui_compiler, "llm_json", fake)
    body = client.post("/api/compile-prompt", json={"prompt": "something", "current_config_yaml": LLAMA_HBM,
                                                    "api_key": "sk-ant-test", "validate": False}).json()
    assert body["used_llm"] is True and seen == {"provider": "anthropic", "key": "sk-ant-test"}
    config = yaml.safe_load(body["config_yaml"])
    assert config["workload"]["batch"] == 32 and config["hardware"]["extends"] == "fabric_direct_dram"
    assert {u["text"] for u in body["unmodeled_constraints"]} >= {"p99", "bogus.path: 1"}
    assert "sk-ant-test" not in json.dumps(body)


def test_compile_llm_failure_falls_back_to_rules(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(ui_compiler, "llm_json", broken)
    body = client.post("/api/compile-prompt", json={"prompt": "batch 8", "current_config_yaml": LLAMA_HBM,
                                                    "provider": "openai", "api_key": "k", "validate": False}).json()
    assert body["used_llm"] is False and "rule-based" in body["explanation"]
    assert yaml.safe_load(body["config_yaml"])["workload"]["batch"] == 8


def test_compile_rejects_empty_prompt(client):
    assert client.post("/api/compile-prompt", json={"prompt": "  "}).status_code == 400
    with pytest.raises(ValueError):
        ui_compiler.compile_prompt("", None)


# ---------------------------------------------------------------------------------------------------------------
# Document extraction and local presets
# ---------------------------------------------------------------------------------------------------------------

def test_extract_hardware_markdown(client):
    r = client.post("/api/extract-doc", files={"file": ("x100.md", SPEC_MD.encode(), "text/markdown")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["detected_kind"] == "hardware" and body["suggested_name"].startswith("acme_x100")
    fields = {row["field"]: row for row in body["extractions"]}
    assert fields["compute[0].macs_per_s.bf16"]["value"] == "495TMAC/s"
    assert fields["compute[0].macs_per_s.bf16"]["status"] == "derived"
    assert "990 TFLOPS" in fields["compute[0].macs_per_s.bf16"]["citation"]
    assert fields["memory[0].bandwidth"]["value"] == "3.35TB/s" and fields["memory[0].capacity"]["value"] == "80GB"
    assert {g["field"] for g in body["gaps"]} >= {"memory[0].stream_efficiency", "memory[0].energy_pj_per_bit"}
    assert any("900 GB/s" in note for note in body["unmodeled_notes"])
    doc = yaml.safe_load(body["config_yaml"])
    assert doc["format"] == "vlsr.rates/1"
    assert doc["memory"][0]["evidence"]["bandwidth"]["kind"] == "published"
    assert "3.35 TB/s" in doc["memory"][0]["evidence"]["bandwidth"]["source"]["location"]
    assert body["validation"]["ok"] is True, body["validation"]


def test_extract_text_form_and_kind_override(client):
    body = client.post("/api/extract-doc", data={"text": SPEC_MD, "kind": "hardware"}).json()
    assert body["detected_kind"] == "hardware"
    assert client.post("/api/extract-doc", data={"text": SPEC_MD, "kind": "nope"}).status_code == 400
    assert client.post("/api/extract-doc", data={}).status_code == 400


def test_extract_hf_config(client):
    data = (ui_engine.model_path("qwen4_35b_a3b") / "config.json").read_bytes()
    body = client.post("/api/extract-doc", files={"file": ("config.json", data, "application/json")}).json()
    assert body["detected_kind"] == "kernel" and body["subkind"] == "hf_config" and body["is_moe"]
    assert {row["op"] for row in body["op_graph"]} >= {"attention", "experts", "lm_head"}
    assert body["validation"]["ok"]
    assert json.loads(body["config_yaml"])["model_type"]


def test_extract_triton_kernel(client):
    body = client.post("/api/extract-doc", files={"file": ("attn.py", TRITON.encode(), "text/x-python")}).json()
    assert body["detected_kind"] == "kernel" and body["subkind"] == "code"
    kinds = {row["kind"] for row in body["op_graph"]}
    assert {"matmul", "exp", "reduce"} <= kinds
    workload = json.loads(body["config_yaml"])
    assert workload["ops"] and workload["ops"][0]["kind"] == "matmul"
    assert any(g["field"] == "shapes.m_n_k" for g in body["gaps"])


def test_extract_pdf_when_reader_available(client):
    if not shutil.which("pdftotext"):
        pytest.importorskip("pypdf")
    pdf = _tiny_pdf("Acme X1 BF16 throughput 400 TFLOPS. Memory bandwidth 2 TB/s HBM3 80 GB.")
    r = client.post("/api/extract-doc", files={"file": ("x1.pdf", pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["detected_kind"] == "hardware"
    assert any(row["citation"].startswith("p.1") for row in body["extractions"])


def _tiny_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
               b"/Resources << /Font << /F1 5 0 R >> >> >>",
               b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return out


def test_local_presets_roundtrip(client, presets_dir):
    extracted = client.post("/api/extract-doc", data={"text": SPEC_MD}).json()
    r = client.post("/api/local-presets", json={"name": "acme_x100", "kind": "hardware",
                                                "yaml": extracted["config_yaml"]})
    assert r.status_code == 200, r.text
    assert r.json()["reference"] == "local:acme_x100" and (presets_dir / "acme_x100.yaml").is_file()
    model = (ui_engine.model_path("qwen3_8b") / "config.json").read_text()
    assert client.post("/api/local-presets", json={"name": "my_model", "kind": "model",
                                                   "content": model}).status_code == 200
    listed = {p["id"]: p for p in client.get("/api/presets").json()["local_presets"]}
    assert listed["acme_x100"]["kind"] == "hardware" and listed["my_model"]["kind"] == "model"
    resolved = ui_engine.evaluation_config(
        {"hardware": {"extends": "local:acme_x100"}, "workload": {"model": "local:my_model"}},
        hosted=False, local_dir=presets_dir)
    assert resolved["hardware"]["format"] == "vlsr.rates/1"
    assert resolved["workload"]["model"].endswith("my_model.config.json")


def test_local_presets_reject_bad_input(client):
    assert client.post("/api/local-presets", json={"name": "../x", "yaml": "a: 1"}).status_code == 400
    r = client.post("/api/local-presets", json={"name": "broken", "kind": "hardware",
                                                "yaml": "format: vlsr.rates/1\nname: x\n"})
    assert r.status_code == 422 and r.json()["ok"] is False
    assert client.post("/api/local-presets", json={"name": "k", "kind": "kernel", "content": "{"}).status_code == 400


# ---------------------------------------------------------------------------------------------------------------
# Verification stream
# ---------------------------------------------------------------------------------------------------------------

def _events(response):
    return [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_verify_streams_unavailable_without_hotspot(client):
    if client.get("/api/health").json()["backends"]["hotspot"]:
        pytest.skip("HotSpot is installed here")
    r = client.post("/api/verify", json={"config_yaml": LLAMA_HBM, "backend": "hotspot"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _events(r)
    assert events[-1]["stage"] == "unavailable" and "docker run" in events[-1]["message"]


def test_verify_unknown_backend_and_bad_config(client):
    events = _events(client.post("/api/verify", json={"config_yaml": LLAMA_HBM, "backend": "magic"}))
    assert events[-1]["stage"] == "unavailable"
    assert client.post("/api/verify", json={"config_yaml": "nope", "backend": "hotspot"}).status_code == 400


def test_verify_runs_when_backend_available(client, monkeypatch):
    state = client.app.state.vlsr
    monkeypatch.setattr(state, "_backends", {**state.backends(), "hotspot": True})
    r = client.post("/api/verify", json={"config_yaml": LLAMA_HBM, "backend": "hotspot"})
    events = _events(r)
    assert events[0]["stage"] == "started" and events[-1]["stage"] == "done", events[-1]
    assert events[-1]["result"]["headline"]["tokens_per_s"] > 0


# ---------------------------------------------------------------------------------------------------------------
# Hosted guardrails and static files
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture()
def hosted(engine, monkeypatch, tmp_path):
    app = create_app(hosted=True, engine=engine, static_dir=tmp_path)
    with TestClient(app) as c:
        yield c


def test_hosted_guardrails(hosted):
    assert hosted.get("/api/health").json()["hosted"] is True
    assert hosted.post("/api/local-presets", json={"name": "x", "yaml": "a: 1"}).status_code == 403
    assert hosted.get("/api/local-presets").status_code == 403
    assert hosted.get("/api/presets").json()["local_presets"] == []
    absolute = LLAMA_HBM.replace("llama3_2_1b", "/etc/passwd")
    r = hosted.post("/api/evaluate", json={"config_yaml": absolute})
    assert r.status_code == 400 and "hosted" in r.json()["error"]
    parent = LLAMA_HBM.replace("extends: fabric_hbm", "extends: ../../secret.yaml")
    assert hosted.post("/api/evaluate", json={"config_yaml": parent}).status_code == 400
    local = LLAMA_HBM.replace("extends: fabric_hbm", "extends: local:mine")
    assert hosted.post("/api/evaluate", json={"config_yaml": local}).status_code == 400
    assert hosted.post("/api/sweep", json={"config_yaml": LLAMA_HBM, "param": "workload.batch",
                                           "values": list(range(1, 14))}).status_code == 400


def test_hosted_verify_points_to_docker(hosted):
    if hosted.get("/api/health").json()["backends"]["hotspot"]:
        pytest.skip("HotSpot is installed here")
    events = _events(hosted.post("/api/verify", json={"config_yaml": LLAMA_HBM, "backend": "hotspot"}))
    assert events[-1]["stage"] == "unavailable"
    assert "hosted" in events[-1]["message"] and "docker run" in events[-1]["docker_command"]


def test_hosted_request_timeout(hosted):
    hosted.app.state.vlsr.request_timeout = 0.05
    slow = LLAMA_HBM.replace("context: 4096", "context: 3000")
    r = hosted.post("/api/evaluate", json={"config_yaml": slow, "include_sensitivity": False})
    assert r.status_code == 504 and "exceeded" in r.json()["error"]


def test_placeholder_page_without_build(client):
    r = client.get("/")
    assert r.status_code == 200 and "VLSR Workbench" in r.text and "npm run build" in r.text


def test_static_frontend_served(engine, tmp_path):
    (tmp_path / "index.html").write_text("<html><body>workbench app</body></html>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    with TestClient(create_app(hosted=False, engine=engine, static_dir=tmp_path, presets_dir=tmp_path)) as c:
        assert "workbench app" in c.get("/").text
        assert "workbench app" in c.get("/some/client/route").text
        assert c.get("/assets/app.js").text == "console.log(1)"
        assert c.get("/api/nope").status_code == 404


# ---------------------------------------------------------------------------------------------------------------
# Engine helpers
# ---------------------------------------------------------------------------------------------------------------

def test_cache_key_is_order_independent():
    a = yaml.safe_load(LLAMA_HBM)
    b = {"workload": dict(reversed(list(a["workload"].items()))), "hardware": a["hardware"]}
    assert ui_engine.cache_key(a, "fast") == ui_engine.cache_key(b, "fast")
    assert ui_engine.cache_key(a, "fast") != ui_engine.cache_key(a, "full")


def test_schematic_svg_without_floorplan():
    svg = ui_engine.schematic_svg({"dies": [{"name": "logic", "role": "logic", "area_mm2": 400, "count": 2}],
                                   "memory": {"hbm": {"technology": "hbm3", "attachment": "hbm_interposer",
                                                      "instances": 2}}})
    assert svg.startswith("<svg") and "400 mm²" in svg and "hbm3" in svg.lower()


def test_binding_component_mapping():
    cfg = yaml.safe_load(STARTER_SCENES[1]["config_yaml"])
    summary = {"memory": {"hbm": {"technology": "hbm3_12high"}}}
    row = ui_engine.binding_component("memory:hbm", summary, cfg)
    assert row["label"] == "HBM3 pin rate" and row["category"] == "memory"
    assert "options.weight_prefetch.speculate_gathers" in row["related_knobs"]
    vpu_div = ui_engine.binding_component("compute:vpu:div", summary, cfg)
    assert vpu_div["label"] == "Vector unit division" and vpu_div.get("detail")


def test_frontier_respects_workload_selection(client):
    r1 = client.post("/api/frontier", json={
        "model": "llama3_2_1b",
        "phase": "decode",
        "context": 2048,
        "tp": 4,
        "batches": [1],
        "chips": ["fabric_hbm"],
    })
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["model"] == "llama3_2_1b"
    assert b1["phase"] == "decode"
    assert b1["context"] == 2048
    pt1 = b1["series"][0]["points"][0]
    assert pt1["feasible"] is True
    assert pt1["freq_ghz"] and pt1["freq_ghz"] > 0
    assert pt1["area_breakdown"] and pt1["area_breakdown"]["total_die_mm2"]

    r2 = client.post("/api/frontier", json={
        "model": "llama3_2_1b",
        "phase": "prefill",
        "context": 1024,
        "tp": 4,
        "batches": [1],
        "chips": ["fabric_hbm"],
    })
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    assert b2["model"] == "llama3_2_1b"
    assert b2["phase"] == "prefill"
    assert b2["context"] == 1024
    pt2 = b2["series"][0]["points"][0]
    assert pt2["feasible"] is True
    assert pt2["throughput_tps"] != pt1["throughput_tps"]


def test_frontier_to_evaluate_cache_hit_and_sensitivity(client):
    """Drilling into a chip after /api/frontier must hit the server cache, and /api/sensitivity must work."""
    r_front = client.post("/api/frontier", json={
        "model": "qwen3_8b",
        "phase": "decode",
        "context": 4096,
        "tp": 4,
        "batches": [1],
        "chips": ["fabric_hbm"],
    })
    assert r_front.status_code == 200, r_front.text
    pt = r_front.json()["series"][0]["points"][0]
    assert pt["feasible"] is True

    r_eval = client.post("/api/evaluate", json={
        "config_yaml": pt["config_yaml"],
        "include_sensitivity": False,
        "include_floorplan": True,
        "include_memory_table": True,
        "thermal_mode": "fast",
    })
    assert r_eval.status_code == 200, r_eval.text
    ev = r_eval.json()
    assert ev["cached"] is True, f"Expected cache hit after /api/frontier, got elapsed_ms={ev.get('elapsed_ms')}"
    assert ev.get("floorplan_svg")

    r_sens = client.post("/api/sensitivity", json={
        "config_yaml": pt["config_yaml"],
        "thermal_mode": "fast",
    })
    assert r_sens.status_code == 200, r_sens.text
    sens = r_sens.json()
    assert sens["ok"] is True
    assert sens["cache_key"] == ev["cache_key"]
    assert isinstance(sens.get("assumptions_card"), list) and len(sens["assumptions_card"]) > 0


def test_preset_defaults_respect_2d_mesh_bounds(client):
    """2D mesh presets like fabric_sram_mesh (16x16) must not advertise default_tp exceeding mesh width."""
    r = client.get("/api/presets")
    assert r.status_code == 200
    presets = {p["id"]: p for p in r.json()["hardware_presets"]}
    sram_mesh = presets["fabric_sram_mesh"]
    assert sram_mesh["installed_chips"] == 256
    assert sram_mesh["default_tp"] <= 16
    assert sram_mesh["default_pp"] == 16
    # Verify that the advertised default_tp/default_pp is feasible on llama3_2_1b without mesh-width error
    wl = (
        "hardware:\n  extends: fabric_sram_mesh\nworkload:\n  model: llama3_2_1b\n  phase: decode\n"
        f"  batch: 1\n  context: 1024\n  parallelism:\n    tp: {sram_mesh['default_tp']}\n    pp: {sram_mesh['default_pp']}\n"
        "  precision: {weights: int8, activations: int8, kv_cache: bf16, compute: int8}\n"          # two-byte weights do not fit its SRAM
    )
    ev = client.post("/api/evaluate", json={"config_yaml": wl, "include_sensitivity": False, "include_floorplan": False, "include_memory_table": False})
    assert ev.status_code == 200
    assert ev.json()["feasible"] is True


# ---------------------------------------------------------------------------------------------------------------
# Die area fallback, preset cache and event-loop responsiveness
# ---------------------------------------------------------------------------------------------------------------

def test_die_area_falls_back_to_declared_package_area():
    # Dies and a thermal area win when present.
    assert ui_engine.die_area({"dies": [{"role": "logic", "area_mm2": 400, "count": 2}],
                               "package_area_mm2": 880}) == 800
    assert ui_engine.die_area({"dies": [], "thermal": {"area_mm2": 500}, "package_area_mm2": 880}) == 500
    # Rate presets state only package.area_mm2 (MI300X 880, B200 1600).
    assert ui_engine.die_area({"dies": [], "thermal": {}, "package_area_mm2": 880}) == 880
    assert ui_engine.die_area({"hardware": {"package": {"area_mm2": 1600}}}) == 1600
    assert ui_engine.die_area({"dies": [], "evidence": {"package.area_mm2": {"value": 1600}}}) == 1600
    # Nothing declared: no fabricated area.
    assert ui_engine.die_area({"dies": [], "thermal": {}}) is None
    assert ui_engine.die_area({"dies": [], "thermal": {"area_mm2": None}, "package_area_mm2": 0}) is None
    assert ui_engine._package_area({"package": {"area_mm2": 880}}) == 880
    assert ui_engine._package_area({"package": {}}) is None


def test_hardware_presets_are_cached_until_a_preset_file_changes(tmp_path, monkeypatch):
    preset = tmp_path / "fabric_probe.yaml"
    preset.write_text("name: fabric_probe\nsource: First probe. More text.\n")
    monkeypatch.setattr(ui_engine, "_PRESETS_ROOT", tmp_path)
    ui_engine.clear_hardware_presets_cache()
    first = ui_engine.hardware_presets()
    assert [row["id"] for row in first] == ["fabric_probe"] and first[0]["summary"] == "First probe."

    calls = []
    real_meta = ui_engine._preset_meta
    monkeypatch.setattr(ui_engine, "_preset_meta", lambda *a, **k: calls.append(a) or real_meta(*a, **k))
    first[0]["summary"] = "mutated by a caller"
    again = ui_engine.hardware_presets()
    assert calls == [] and again[0]["summary"] == "First probe."          # served from the cache, unmutated

    preset.write_text("name: fabric_probe\nsource: Second probe, now longer. More text.\n")
    changed = ui_engine.hardware_presets()
    assert len(calls) == 1 and changed[0]["summary"] == "Second probe, now longer."
    ui_engine.clear_hardware_presets_cache()


def test_ui_status_stays_responsive_while_an_evaluation_is_prepared(engine, tmp_path, monkeypatch):
    """Synchronous preparation runs off the event loop, so the bridge endpoints answer meanwhile."""
    import threading
    import time

    from vlsr import ui_server

    entered, release = threading.Event(), threading.Event()

    def slow_prepare(state, config_yaml):
        entered.set()
        release.wait(timeout=10)
        raise ui_engine.ConfigError("slow preparation finished")
    monkeypatch.setattr(ui_server, "_prepare", slow_prepare)

    app = create_app(hosted=False, engine=engine, presets_dir=tmp_path, static_dir=tmp_path)
    with TestClient(app) as c:
        outcome = {}
        worker = threading.Thread(target=lambda: outcome.update(
            r=c.post("/api/evaluate", json={"config_yaml": LLAMA_HBM, "include_sensitivity": False})))
        worker.start()
        try:
            assert entered.wait(timeout=10), "evaluation never started"
            started = time.perf_counter()
            status = c.get("/api/ui/status")
            command = c.post("/api/ui/command", json={"action": "compare", "chips": ["fabric_hbm"]})
            elapsed = time.perf_counter() - started
            assert status.status_code == 200 and command.status_code == 200
            assert not outcome, "the evaluation should still be blocked"
            assert elapsed < 5
        finally:
            release.set()
            worker.join(timeout=10)
    assert outcome["r"].status_code == 400 and "slow preparation" in outcome["r"].json()["error"]


# ---- thermal status on the default Compare chips: plain English, never a raw input path ---------------------------

RAW_INPUT_PATH = re.compile(r"\b[a-z_]+\.[a-z_]+\.[a-z_]+|\bmissing [a-z_]+\.|\bunpublished\.")


def test_plain_thermal_reason_names_vendor_gaps_without_paths():
    unpublished = {"meta.thermal_attribution.link_die_fraction": {"classification": "not published by the vendor",
                                                                  "scope": "AMD describes the chiplets without it."}}
    why = ui_engine.plain_thermal_reason("missing meta.thermal_attribution.link_die_fraction",
                                         ["meta.thermal_attribution.link_die_fraction"], unpublished)
    assert why.startswith("the vendor does not publish") and "compute dies" in why
    assert not RAW_INPUT_PATH.search(why)
    # Without the structured list the raw reason string is translated too.
    assert not RAW_INPUT_PATH.search(ui_engine.plain_thermal_reason("missing memory.hbm3.leakage_w, package.area_mm2"))
    assert "not installed" in ui_engine.plain_thermal_reason(
        "thermal unchecked: HotSpot not installed (run third_party/hotspot/install.sh)")


def test_thermal_status_falls_back_to_the_checked_board_limit():
    thermal = {"status": "unchecked", "reason": "missing meta.thermal_attribution.link_die_fraction",
               "missing": ["meta.thermal_attribution.link_die_fraction"], "max_w_per_mm2": 0.85,
               "board_limit_w": 750.0, "board_limit_status": "checked"}
    status, label = ui_engine.thermal_status(thermal, {"power_w": 420.0}, "fast")
    assert status == "board_power_ok" and "420 W of 750 W" in label and not RAW_INPUT_PATH.search(label)
    # No checked board limit: still a sentence, not a path.
    status, label = ui_engine.thermal_status({**thermal, "board_limit_status": None}, {"power_w": 420.0}, "fast")
    assert status == "unchecked" and label.startswith("Thermal screen not run") and not RAW_INPUT_PATH.search(label)
    # A density screen that ran in place of a missing HotSpot solve is reported as the screen it is.
    status, label = ui_engine.thermal_status(
        {"status": "unchecked", "reason": "thermal unchecked: HotSpot not installed", "w_per_mm2": 0.2,
         "max_w_per_mm2": 0.5}, {}, "full")
    assert status == "power_density_ok"
    # Throttled with no stated density limit must not crash.
    status, _ = ui_engine.thermal_status({"w_per_mm2": 0.2}, {"throttle_factor": 0.8}, "fast")
    assert status == "fast_screen_over"


def test_default_compare_chips_report_thermal_in_plain_english(client):
    r = client.post("/api/frontier", json={"batches": [1]})
    assert r.status_code == 200, r.text
    series = {s["id"]: s for s in r.json()["series"]}
    assert set(series) == {c["id"] for c in ui_server.DEFAULT_FRONTIER_CHIPS}
    for cid, s in series.items():
        point = s["points"][0]
        if not point["feasible"]:
            assert point["refusal_reason"], cid
            continue
        assert point["thermal_label"] and not RAW_INPUT_PATH.search(point["thermal_label"]), (cid, point["thermal_label"])
        # Only a junction limit the hardware states; never the old 85 °C placeholder on density screens.
        if point["thermal_status"].startswith(("fast_screen", "board_power")):
            assert point["cooling_limit_c"] is None, cid
    mi300x = series["amd_mi300x"]["points"][0]
    # AMD does not publish the on-die share of Infinity Fabric energy: the published 750 W board limit is screened.
    assert mi300x["thermal_status"].startswith("board_power"), mi300x["thermal_label"]
    assert "750 W" in mi300x["thermal_label"] and "vendor does not publish" in mi300x["thermal_label"]
    assert mi300x["max_w_per_mm2"] == pytest.approx(750 / 880)


def test_memory_table_reports_tier_placement(client):
    cfg = ("hardware:\n  extends: amd_mi300x\nworkload:\n  model: qwen3_8b\n  phase: decode\n  batch: 1\n"
           "  context: 4096\n  parallelism:\n    tp: 1\n")
    r = client.post("/api/evaluate", json={"config_yaml": cfg, "include_sensitivity": False})
    assert r.status_code == 200, r.text
    body = r.json()
    tiers = {row["tier"]: row for row in body["memory_table"]}
    # The 3D view labels the HBM stacks from placement, so the on-die LDS must say it is on the die.
    assert tiers["lds"]["location"] == "on_die" and tiers["hbm3"]["location"] == "package_25d"
    thermal = body["raw_summary"]["thermal"]
    assert thermal["board_limit_w"] == pytest.approx(750) and thermal["board_limit_status"] == "checked"
    assert thermal["unchecked_detail"] and not RAW_INPUT_PATH.search(thermal["unchecked_reason"])


# ---------------------------------------------------------------------------------------------------------------
# Die-area regions and fast-mode thermal honesty
# ---------------------------------------------------------------------------------------------------------------

def _area_breakdown(memory, evidence, dies):
    summary = {"dies": dies, "memory": memory, "evidence": {k: {"value": v} for k, v in evidence.items()}}
    return ui_engine.design_snapshot(summary)["area_breakdown"]


def test_area_breakdown_counts_only_the_compute_die():
    logic = {"name": "logic", "role": "logic", "area_mm2": 840, "count": 1}
    ab = _area_breakdown(
        {"sram": {"attachment": "on_die", "host": "logic"}, "hbm": {"attachment": "hbm_rdl", "host": "logic"}},
        {"compute.mxu.area_mm2": 450, "memory.sram.area_mm2": 200, "memory.hbm.area_mm2": 312.4,
         "memory.hbm.per_instance.area_mm2": 156.2}, [logic])
    assert (ab["compute_mm2"], ab["sram_mm2"], ab["other_mm2"]) == (450, 200, 190)
    assert ab["off_die_memory_mm2"] == 312.4      # both stacks once, without the per-stack footprint
    # SRAM on a separate carrier die is not a region of the compute die.
    ab = _area_breakdown(
        {"local": {"attachment": "on_die", "host": "logic"}, "sram": {"attachment": "on_die", "host": "carrier"}},
        {"compute.mxu.area_mm2": 450, "memory.local.area_mm2": 25, "memory.sram.area_mm2": 196},
        [{**logic, "area_mm2": 500}, {"name": "carrier", "role": "io", "area_mm2": 400, "count": 1}])
    assert (ab["sram_mm2"], ab["other_mm2"], ab["off_die_memory_mm2"]) == (25, 25, 196)


@pytest.mark.parametrize("hardware", ["chip:nw45_final", "fabric_direct_dram", "fabric_hbm_hybrid_cache"])
def test_area_regions_sum_to_the_die(client, hardware):
    workload = {"model": "llama3_2_1b", "phase": "decode", "batch": 1, "context": 2048}
    if not hardware.startswith("chip:"):
        workload["parallelism"] = {"tp": 4}
    r = client.post("/api/evaluate", json={"config_yaml": yaml.safe_dump({"hardware": {"extends": hardware},
                                                                          "workload": workload})})
    assert r.status_code == 200, r.text
    ab = r.json()["raw_summary"]["snapshot"]["area_breakdown"]
    assert ab["compute_mm2"] + ab["sram_mm2"] + ab["other_mm2"] == pytest.approx(ab["total_die_mm2"], abs=0.2)


def test_fast_mode_reports_no_solver_and_no_temperature_map(client):
    cfg = {"hardware": {"extends": "chip:nw45_final"},
           "workload": {"model": "llama3_2_1b", "phase": "decode", "batch": 1, "context": 2048}}
    r = client.post("/api/evaluate", json={"config_yaml": yaml.safe_dump(cfg), "thermal_mode": "fast"})
    assert r.status_code == 200, r.text
    body = r.json()
    thermal = body["raw_summary"]["thermal"]
    assert thermal["model"] == "fixed_junction" and thermal["peak_temp_c"] is None
    assert thermal["block_temperature_c"] == {} and body["thermal_svg"] is None
    assert body["headline"]["peak_temp_c"] is None


def test_thermal_svg_draws_only_solved_temperatures():
    summary = {"dies": [{"name": "logic", "area_mm2": 840}],
               "memory": {"hbm": {"technology": "hbm3", "attachment": "hbm_interposer", "instances": 2}},
               "thermal": {"w_per_mm2": 0.2, "ambient_c": 35, "limit_c": 85}}
    assert ui_engine.thermal_svg(summary) is None
    summary["thermal"].update(peak_temp_c=71.0, block_temperature_c={"mxu0": 71.0})
    svg = ui_engine.thermal_svg(summary)
    assert re.findall(r"(\d+\.\d) °C", svg) == ["71.0"]      # nothing invented for the SRAM or the stacks


def test_every_solved_block_temperature_reaches_the_page():
    solved = {f"block{i}": 40 + i / 10 for i in range(64)}      # more blocks than a nine-array floorplan has
    temps = ui_engine._extract_block_temps({"solution": {"block_temperature_c": solved}}, {"block_temperature_c": {"block0": 90}})
    assert temps == {**solved, "block0": 90} and list(temps)[:2] == ["block0", "block63"]


# ---------------------------------------------------------------------------------------------------------------
# Messages, metric scopes and offered fixes
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,where", [
    ("hardware:\n\textends: fabric_hbm\n", "line 2, column 1: a tab"),
    (LLAMA_HBM.rstrip("\n") + "\n  batch: 7\n", "'batch' is set twice"),
])
def test_yaml_errors_are_one_line_with_a_position(client, text, where):
    r = client.post("/api/evaluate", json={"config_yaml": text})
    error = r.json()["error"]
    assert r.status_code == 400 and where in error and re.search(r"line \d+, column \d+", error)
    assert "\n" not in error and "unicode string" not in error


def test_refusals_hide_server_paths_and_config_dumps(client):
    def refusal(change):
        config = yaml.safe_load(LLAMA_HBM)
        config["workload"].update(change)
        return client.post("/api/evaluate", json={"config_yaml": yaml.safe_dump(config), "include_sensitivity": False,
                                                  "check_fixes": True}).json()

    unknown = refusal({"bogus": 3})
    assert unknown["refusal_reason"] == "unknown setting 'bogus'" and unknown["feasibility_fixes"] == []
    too_long = refusal({"context": 9_999_999})["refusal_reason"]
    assert "9999999" in too_long and str(ui_engine.repo_root()) not in too_long and "/" not in too_long
    assert ui_engine.plain_error("0.4 W/mm² at 3 tok/s") == "0.4 W/mm² at 3 tok/s"
    assert ui_engine.plain_error("model file 'x' does not exist at <local file>") == "model file 'x' does not exist"


def test_power_and_area_metrics_cover_the_installed_system(client):
    body = client.post("/api/frontier", json={"model": "llama3_2_1b", "phase": "decode", "context": 2048, "tp": 4,
                                              "batches": [1], "chips": ["fabric_hbm"]}).json()
    pt = body["series"][0]["points"][0]
    assert pt["installed_chips"] == 4 and pt["system_area_mm2"] == pytest.approx(4 * pt["die_area_mm2"])
    assert pt["tok_s_per_mm2"] == pytest.approx(pt["throughput_tps"] / pt["system_area_mm2"])
    sweep = client.post("/api/sweep", json={"config_yaml": pt["config_yaml"], "param": "workload.batch",
                                            "values": [1]}).json()["points"][0]
    assert sweep["system_power_w"] == pytest.approx(sweep["energy_mj_per_token"] / 1e3 * sweep["tokens_per_s"], rel=0.02)
    assert sweep["system_power_w"] > sweep["power_w"]


def test_cost_uses_system_electricity():
    summary = {"tokens_per_s": 10.0, "power_w": 50.0, "system_power_w": 200.0, "cost_usd": {"central": 0.0}}
    assert ui_engine.cost_per_million(summary) == pytest.approx(200 * ui_engine.USD_PER_KWH / 3.6e6 / 10 * 1e6)


def test_checked_fixes_make_the_design_run(client):
    body = client.post("/api/evaluate", json={"config_yaml": QWEN_SRAM, "include_sensitivity": False,
                                              "check_fixes": True}).json()
    assert body["feasible"] is False and body["feasibility_fixes"]
    for fix in body["feasibility_fixes"]:
        fixed = ui_engine.with_patch(ui_engine.parse_config(QWEN_SRAM), fix["patch"])
        again = client.post("/api/evaluate", json={"config_yaml": ui_engine.dump_yaml(fixed),
                                                   "include_sensitivity": False}).json()
        assert again["feasible"] is True, fix["label"]


def test_switching_a_reference_chip_to_a_fabric_states_its_chip_count():
    chip = ui_engine.parse_config("hardware: {extends: 'chip:nw45_vlsr'}\nworkload: {model: qwen3_8b, batch: 64}\n")
    refused = {"feasible": False, "refusal_reason": "tensor 'kv' fits in no memory level of 'x'"}
    fixes = {f["label"]: f["patch"] for f in ui_engine.feasibility_fixes(chip, refused)}
    assert fixes["Switch to the HBM3 fabric (4 chips)"] == {"hardware.extends": "fabric_hbm",
                                                            "workload.parallelism.tp": 4}
    assert not any("Shard" in label or "INT8" in label for label in fixes)


@pytest.mark.parametrize("text,expected", [
    ("hardware: {extends: 'chip:nw45_vlsr'}", None),
    ("a:\n\tb: 1", "not valid YAML"),
    ("workload: {batch: 1}", "needs a hardware section"),
])
def test_custom_chip_runs_or_says_why_not(client, text, expected):
    body = client.post("/api/frontier", json={"model": "llama3_2_1b", "context": 2048, "batches": [1],
                                              "chips": ["fabric_hbm"], "custom_chip_name": "Mine",
                                              "custom_chip_yaml": text}).json()
    custom = {s["id"]: s for s in body["series"]}["__custom"]["points"][0]
    if expected:
        assert custom["feasible"] is False and expected in custom["refusal_reason"]
    else:
        assert custom["feasible"] is True or "not a setting" not in custom["refusal_reason"]
        assert "parallelism" not in custom["config_yaml"]


# ---------------------------------------------------------------------------------------------------------------
# Prompts: settings in either order, bundled models, formats
# ---------------------------------------------------------------------------------------------------------------

def _compiled(prompt, hardware="nvidia_b200"):
    current = {"hardware": {"extends": hardware}, "workload": {"model": "qwen3_8b", "phase": "decode", "batch": 1,
                                                               "context": 4096, "parallelism": {"tp": 1}}}
    out = ui_compiler.compile_prompt(prompt, current, provider="none")
    return out["config"]["workload"], out


@pytest.mark.parametrize("prompt,batch,context", [
    ("batch 16 context 4096", 16, 4096), ("context 4096 batch 16", 16, 4096), ("4k context 16 batch", 16, 4096),
    ("batch 32, context 8k", 32, 8192), ("tp 4 context 8192", 1, 8192), ("batch 16, 8k context, tp 8", 16, 8192),
    ("llama 70b batch 16 context 4096", 16, 4096), ("qwen 3 context 8192", 1, 8192), ("64 users", 64, 4096),
])
def test_batch_and_context_read_in_either_order(prompt, batch, context):
    workload, out = _compiled(prompt)
    assert (workload["batch"], workload["context"]) == (batch, context)
    assert out["unmodeled_constraints"] == []


def test_out_of_range_settings_are_reported_not_applied():
    workload, out = _compiled("batch 0")
    assert workload["batch"] == 1 and "between 1 and 1,024" in out["unmodeled_constraints"][0]["reason"]


@pytest.mark.parametrize("prompt,model", [
    ("llama 70b", "llama3_1_70b"), ("llama 3.1 8b", "llama3_1_8b"), ("Llama 1B decode", "llama3_2_1b"),
    ("qwen3 0.6b", "qwen3_0p6b"), ("Qwen3-8B", "qwen3_8b"), ("qwen4 moe", "qwen4_35b_a3b"), ("mixtral", "mixtral_8x7b"),
    ("run qwen3_5_2b at batch 4", "qwen3_5_2b"), ("LLAMA3_1_70B prefill", "llama3_1_70b"),
])
def test_prompt_names_the_bundled_model_it_says(prompt, model):
    assert _compiled(prompt)[0]["model"] == model


@pytest.mark.parametrize("prompt", ["llama 405b", "llama 3.3 70b", "mixtral 8x22b", "deepseek moe", "llama3_3_70b"])
def test_unbundled_model_is_never_substituted(prompt):
    workload, out = _compiled(prompt)
    assert workload["model"] == "qwen3_8b"
    assert [u["label"] for u in out["unmodeled_constraints"]] == ["Model not bundled"]


def test_every_model_name_and_alias_resolves_to_its_own_model():
    for model in ui_engine.MODELS:
        assert ui_engine.model_path(model["id"]).exists()
        for alias in [model["id"], re.sub(r"\s*\(.*\)", "", model["name"]), *model["aliases"]]:
            assert ui_compiler.find_model(alias)[0] == model["id"], alias


def test_formats_follow_the_hardware():
    assert _compiled("fp8")[0]["precision"] == dict.fromkeys(ui_engine.PRECISION_ROLES, "fp8_e4m3")
    assert _compiled("kv int8")[0]["precision"] == {"kv_cache": "int8"}
    workload, out = _compiled("nvfp4", "fabric_hbm")
    assert "precision" not in workload and "INT8" in out["unmodeled_constraints"][0]["reason"]


# ---------------------------------------------------------------------------------------------------------------
# Energy by subsystem, precision control, bundled hybrid models, cold start
# ---------------------------------------------------------------------------------------------------------------

def _b200(tp, fmt=None, model="llama3_2_1b"):
    workload = {"model": model, "phase": "decode", "batch": 16, "context": 1024, "parallelism": {"tp": tp}}
    if fmt:
        workload["precision"] = dict.fromkeys(ui_engine.PRECISION_ROLES, fmt)
    return {"config_yaml": yaml.safe_dump({"hardware": {"extends": "nvidia_b200"}, "workload": workload}),
            "include_sensitivity": False, "include_floorplan": False, "include_memory_table": False}


def test_energy_rows_are_the_running_gpus_and_scale_with_precision(client):
    def rows(tp, fmt):
        body = client.post("/api/evaluate", json=_b200(tp, fmt)).json()
        assert body["feasible"], body["refusal_reason"]
        found = {r["label"]: r for r in body["energy_breakdown"]}
        assert sum(r["mj_per_token"] for r in found.values()) == pytest.approx(body["headline"]["energy_mj_per_token"])
        return found, body

    one, single = rows(1, "bf16")
    box, body = rows(8, "bf16")
    # One GPU is one GPU: the seven the preset installs beside it are in no row, and are said next to the power.
    assert not any(r["kind"] in ("idle", "other") for r in (*one.values(), *box.values()))
    h = single["headline"]
    assert h["chips"] == 1 and h["installed_chips"] == 8 and h["system_power_w"] == pytest.approx(h["power_w"])
    assert h["energy_j_per_token"] == pytest.approx(h["power_w"] / h["tokens_per_s"]) and h["installed_power_w"] > 2 * h["system_power_w"]
    assert body["headline"]["installed_power_w"] is None and body["headline"]["system_power_w"] == pytest.approx(8 * body["headline"]["power_w"])
    for key in ("bytes_per_token", "mj_per_token"):
        assert one["HBM3e devices"][key] == pytest.approx(box["HBM3e devices"][key], rel=0.15)
    assert "NVLink" not in one and box["NVLink"]["kind"] == "network" and box["On-die wires"]["kind"] == "link"
    assert "Matrix arrays" in one and "Memory interface (PHY)" in one
    quantized, _ = rows(8, "fp8")      # the shorthand name is accepted
    for label in ("HBM3e devices", "NVLink"):
        assert quantized[label]["bytes_per_token"] < box[label]["bytes_per_token"]
        assert quantized[label]["mj_per_token"] < box[label]["mj_per_token"]
    assert body["precision"]["values"] == dict.fromkeys(ui_engine.PRECISION_ROLES, "bf16")


def test_energy_breakdown_arithmetic():
    summary = {"energy_by_component": {"memory:hbm": 2.0, "link:l2_crossbar": 1.0, "interconnect": 1.0}, "chips": 2,
               "installed_chips": 8, "step_time_s": 0.5, "tokens_per_s": 16.0, "j_per_token": 1.0,
               "traffic": {"memory": {"hbm": 4e6}, "network": 8e6}}
    rows = {r["label"]: r for r in ui_engine.energy_breakdown(summary, {"hardware": {"extends": "nvidia_b200"}})}
    assert {k: r["mj_per_token"] for k, r in rows.items()} == pytest.approx(
        {"HBM devices": 500.0, "On-die wires": 250.0, "NVLink": 250.0})
    assert rows["NVLink"]["bytes_per_token"] == pytest.approx(2e6)


def test_precision_card_offers_what_the_hardware_supports():
    def card(hardware):
        return ui_engine.precision_card({"hardware": {"extends": hardware}, "workload": {}}, {})

    b200, fabric, chip = card("nvidia_b200"), card("fabric_hbm"), card("chip:nw45_vlsr")
    assert {"bf16", "fp16", "fp8_e4m3", "int8", "nvfp4"} <= set(b200["options"]["compute"])
    assert fabric["options"]["compute"] == ["bf16", "int8"] and "nvfp4" not in fabric["options"]["weights"]
    assert set(b200["values"].values()) == {"bf16"} and chip["fixed"] and not chip["presets"]


@pytest.mark.parametrize("hardware, products", [("nvidia_a100_sxm4_80gb", "bf16"), ("chip:nw45_vlsr_realistic", "int8")])
def test_the_app_shows_the_formats_the_evaluator_priced(client, hardware, products):
    from vlsr import bundled
    from vlsr.roofline import roofline_report

    config = {"hardware": {"extends": hardware}, "workload": {"model": "smollm2_135m", "phase": "decode", "batch": 1, "context": 512}}
    body = client.post("/api/evaluate", json={"config_yaml": yaml.safe_dump(config), "include_sensitivity": False,
                                              "include_floorplan": False, "include_memory_table": False}).json()
    assert body["feasible"], body["refusal_reason"]
    priced = roofline_report(bundled.model("smollm2_135m"), bundled.chip(hardware.removeprefix("chip:")), batch=1, context=512)["hooks"]["precision"]
    shown = body["precision"]["values"]
    assert shown["compute"] == priced["compute"] == products
    assert {role: shown[role] for role in ("activations", "kv_cache")} == {role: priced[role] for role in ("activations", "kv_cache")}


def test_hybrid_model_prefill_states_its_chunk_length(client):
    config = {"hardware": {"extends": "amd_mi300x"}, "workload": {"model": "qwen3_5_2b", "phase": "prefill", "batch": 1,
                                                                  "context": 1024}}
    body = client.post("/api/evaluate", json={"config_yaml": yaml.safe_dump(config), "include_sensitivity": False,
                                              "include_floorplan": False, "include_memory_table": False}).json()
    assert body["feasible"], body["refusal_reason"]
    assert body["field_origins"][ui_engine.GDN_CHUNK_PATH] == "inferred"
    assert yaml.safe_load(body["resolved_yaml"])["workload"]["build"] == {"gdn_chunk_size": 64}


def test_fast_reference_chips_skip_the_range_analysis(monkeypatch):
    from vlsr.chipspec import runner

    seen = {}

    def evaluate(*args, options=None, **kwargs):
        seen["options"] = options
        return {"feasible": False, "error": "stop here"}

    monkeypatch.setattr(runner, "evaluate", evaluate)
    # run_point sets this for the life of its worker process; here it must not reach the other tests.
    monkeypatch.setattr(ui_engine, "_set_thermal_mode", lambda mode: None)
    config = ui_engine.resolve({"hardware": {"extends": "chip:nw45_final"}, "workload": {"model": "llama3_2_1b"}})[0]
    cfg = ui_engine.evaluation_config(config, hosted=False, local_dir=None)
    ui_engine.run_point(cfg, "fast", str(ui_engine.repo_root()))
    assert seen["options"] == {"estimate_range": False}
    ui_engine.run_point(cfg, "full", str(ui_engine.repo_root()))
    assert seen["options"] == {}


def test_shutdown_during_an_evaluation_does_not_deadlock(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(ui_engine, "run_point", lambda *a, **k: time.sleep(0.2) or {"feasible": True})
    engine = ui_engine.Engine(workers=1)
    engine._pool = ThreadPoolExecutor(1)
    engine.submit("k", {}, "fast")
    stop = threading.Thread(target=engine.shutdown, daemon=True)
    stop.start()
    stop.join(timeout=10)
    assert not stop.is_alive() and engine.cached("k:00") == {"feasible": True}


# ---- discovery file (~/.vlsr/ui_server.json) ---------------------------------------------------------------------
SERVE = """
import sys
from fastapi import FastAPI
from vlsr import ui_server
ui_server.create_app = lambda **options: FastAPI()       # the real main() and uvicorn, without the engine
sys.exit(ui_server.main(["--no-browser", "--port", sys.argv[1]]))
"""


@pytest.fixture
def serve(tmp_path):
    """Start a workbench process whose home directory is ``tmp_path``; returns it once its port answers."""
    import os
    import socket
    import subprocess
    import sys
    import time

    started = []

    def start(**env):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        process = subprocess.Popen([sys.executable, "-c", SERVE, str(port)], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   env={**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(ui_engine.repo_root()),
                                        "PYTHONUNBUFFERED": "1", "VLSR_NO_DISCOVERY": "", "VLSR_HOSTED": "", **env})
        started.append(process)
        deadline = time.monotonic() + 60
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                return process, port
            except OSError:
                assert process.poll() is None and time.monotonic() < deadline, process.communicate()[0]
                time.sleep(0.05)
    yield start
    for process in started:
        if process.poll() is None:
            process.kill()
        process.communicate()


@pytest.mark.skipif(__import__("os").name != "posix", reason="POSIX signals")
@pytest.mark.parametrize("name, code", [("SIGTERM", -15), ("SIGINT", 0)])
def test_discovery_file_is_removed_when_the_server_is_stopped(serve, tmp_path, name, code):
    import signal

    path = tmp_path / ".vlsr" / "ui_server.json"
    process, port = serve()
    assert json.loads(path.read_text()) == {"url": f"http://127.0.0.1:{port}", "pid": process.pid}
    process.send_signal(getattr(signal, name))
    assert process.wait(30) == code         # SIGTERM still ends the process as a signal, for whatever supervises it
    assert not list(path.parent.iterdir())


@pytest.mark.skipif(__import__("os").name != "posix", reason="POSIX signals")
def test_ctrl_c_ends_the_real_server_with_a_page_open(tmp_path):
    """An open page holds its event stream for as long as it is open, and the server must not wait for it."""
    import os
    import signal
    import socket
    import subprocess
    import sys
    import time

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    env = {**os.environ, "HOME": str(tmp_path), "VLSR_WORKERS": "1", "VLSR_NO_DISCOVERY": "1"}
    process = subprocess.Popen([sys.executable, "-m", "vlsr", "ui", "--port", str(port), "--no-browser"], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
    try:
        end = time.monotonic() + 90
        while True:
            try:
                page = socket.create_connection(("127.0.0.1", port), timeout=5)
                break
            except OSError:
                assert time.monotonic() < end and process.poll() is None
                time.sleep(0.2)
        page.sendall(f"GET /api/ui/events HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
        assert b"200" in page.recv(200)
        process.send_signal(signal.SIGINT)
        assert process.wait(30) == 0
        assert "Traceback" not in process.stdout.read()
    finally:
        process.kill()


@pytest.mark.skipif(__import__("os").name != "posix", reason="POSIX signals")
def test_a_second_server_leaves_a_live_one_discoverable(serve, tmp_path):
    path = tmp_path / ".vlsr" / "ui_server.json"
    first, port = serve()
    announced = path.read_text()
    second, other_port = serve()
    assert path.read_text() == announced
    second.terminate()
    output = second.communicate(timeout=30)[0]
    assert path.read_text() == announced        # not the second server's to remove
    assert f"http://127.0.0.1:{port}" in output and f"VLSR_UI_URL=http://127.0.0.1:{other_port}" in output
    first.kill()                                # no chance to clean up: the next server takes the file over
    first.wait(30)
    assert path.read_text() == announced
    third, port = serve()
    assert json.loads(path.read_text()) == {"url": f"http://127.0.0.1:{port}", "pid": third.pid}


def test_no_discovery_writes_nothing(serve, tmp_path):
    serve(VLSR_NO_DISCOVERY="1")
    assert not (tmp_path / ".vlsr").exists()


def test_a_recycled_pid_does_not_hold_the_discovery_file(tmp_path, monkeypatch):
    import os
    import socket

    path = tmp_path / "ui_server.json"
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        record = {"url": f"http://127.0.0.1:{server.getsockname()[1]}", "pid": os.getppid()}
        path.write_text(json.dumps(record))
        os.utime(path, (0, 0))
        assert ui_server._live_server(path) == record
    assert ui_server._live_server(path) is None             # the process lives, but nothing serves that port
    for text in ("", "[]", '{"pid": "x"}', '{"pid": 1, "url": 5}', '{"pid": -1, "url": "http://127.0.0.1:1"}'):
        path.write_text(text)
        assert ui_server._live_server(path) is None
    url = "http://127.0.0.1:1"
    assert ui_server._claim_discovery(path, url) is None and json.loads(path.read_text())["pid"] == os.getpid()
    ui_server._release_discovery(path)
    assert not path.exists()


# ---- why a design is infeasible, in a form the page does not have to guess from ----

KV_REFUSAL = ("tensor 'L0.kv' (kv_cache, 2.6e+14 B) fits in no memory level "
              "(sram: 3.9e+08/3.9e+08 B free, hbm: 5.15e+10/5.15e+10 B free)")


@pytest.mark.parametrize("reason, error_type, category, short", [
    (KV_REFUSAL, "CapacityError", "memory", "Does not fit: KV cache L0.kv (260 TB) alone is more than the chip's 51.5 GB "
                                            "of HBM"),
    (KV_REFUSAL, None, "memory", None),
    ("static power alone exceeds the thermal budget (0.6 W/mm2 against 0.5)", None, "thermal", None),
    ("logic needs 900 mm2 but the die has 800 mm2 available", None, "geometry", None),
    ("num_attention_heads=32 cannot be split over tp=3", None, "topology",
     "Tensor parallel 3 does not divide the model's 32 attention heads"),
    ("no matmul unit supports it: the workload computes in 'nvfp4'", None, "precision", None),
    ("HotSpot binary not found", None, "unavailable", None),
    ("something nobody has seen before", None, "other", "Something nobody has seen before"),
])
def test_infeasible_reasons_are_categorized(reason, error_type, category, short):
    out = ui_engine.infeasibility(reason, error_type)
    assert out["infeasible_category"] == category and category in ui_engine.INFEASIBLE_CATEGORIES
    assert short is None or out["infeasible_reason"] == short
    assert 0 < len(out["infeasible_reason"]) <= 200
    assert ("Does not fit" in out["infeasible_reason"]) is (category == "memory")


def test_a_design_that_runs_has_no_infeasible_reason(client, warmed):
    assert ui_engine.infeasibility(None) == {"infeasible_reason": None, "infeasible_category": None}
    body = client.post("/api/evaluate", json={"config_yaml": LLAMA_HBM, "include_sensitivity": False}).json()
    assert body["feasible"] and body["infeasible_reason"] is None and body["infeasible_category"] is None


@pytest.mark.parametrize("text, category", [
    (QWEN_SRAM, "memory"), (LLAMA_HBM.replace("tp: 4", "tp: 3"), "topology"),
    (LLAMA_HBM.replace("extends: fabric_hbm", "extends: fabric_hbm\n  thermal: {max_w_per_mm2: 0.0001}"), "thermal"),
    (LLAMA_HBM.replace("extends: fabric_hbm", "extends: fabric_hbm\n  logic: {array_count: 10000}"), "geometry"),
])
def test_the_evaluate_payload_says_which_limit_was_hit(client, text, category):
    body = client.post("/api/evaluate", json={"config_yaml": text, "include_sensitivity": False}).json()
    assert body["ok"] and body["feasible"] is False and body["infeasible_category"] == category
    assert body["refusal_reason"] and ("Does not fit" in body["infeasible_reason"]) is (category == "memory")


def test_sweeps_and_frontiers_say_which_limit_was_hit(client):
    points = client.post("/api/sweep", json={"config_yaml": LLAMA_HBM, "param": "workload.parallelism.tp",
                                             "values": [4, 3]}).json()["points"]
    assert [p.get("infeasible_category") for p in points] == [None, "topology"] and points[1]["infeasible_reason"]
    points = client.post("/api/sweep", json={"config_yaml": LLAMA_HBM, "param": "workload.batch",
                                             "values": [10**8]}).json()["points"]
    assert points[0]["infeasible_category"] == "memory"
    series = client.post("/api/frontier", json={"model": "qwen3_8b", "phase": "decode", "context": 4096, "tp": 4,
                                                "batches": [1], "chips": ["fabric_sram_mesh"]}).json()["series"]
    point = series[0]["points"][0]
    assert point["feasible"] is False and point["infeasible_category"] == "memory" and point["infeasible_reason"]


def test_sensitivity_calls_only_memory_failures_out_of_memory():
    assert ui_engine.impact(1.0, None, False, "memory")[1] == "becomes infeasible: out of memory"
    assert ui_engine.impact(1.0, None, False, "thermal")[1] == ui_engine.impact(1.0, None, False)[1] == "becomes infeasible"
    assert ui_engine.impact(1.0, None, False, "unavailable")[1] == "not evaluated"


# ---- links are named for what they join ----

@pytest.mark.parametrize("preset, label", [
    ("nvidia_b200", "NVLink"), ("amd_mi300x", "Infinity Fabric links"), ("google_tpu_v5p", "ICI links"),
    ("aws_trainium2", "NeuronLink"), ("intel_gaudi3", "Ethernet (RoCE) links"), ("groq_tsp", "C2C links"),
    ("fabric_hbm", "Chip-to-chip links"), ("chip:nw45_vlsr", "Chip-to-chip links"),
])
def test_chip_to_chip_links_carry_the_products_own_name(preset, label):
    assert ui_engine._chip_link_name({"hardware": {"extends": preset}}) == label
    assert ui_engine._chip_link_name({"hardware": preset}) == label
    replaced = {"hardware": {"extends": preset, "system": {"interconnect": {"links": 1}}}}
    assert ui_engine._chip_link_name(replaced) == "Chip-to-chip links"


@pytest.mark.parametrize("name, scope", [
    ("hbm_phy", "memory"), ("reticle_stitch", "wafer"), ("nvlink", "chip"), ("optics", "chip"), ("hybrid_bond", "die"),
    ("d2d", "die"), ("noc", "on_die"), ("crossbar", "on_die"),
])
def test_named_links_are_told_apart(name, scope):
    assert ui_engine._link_scope(name) == scope
    row = ui_engine.binding_component(f"link:{name}", {}, {"hardware": {"extends": "nvidia_b200"}})
    assert row["category"] == ("memory" if scope == "memory" else "network")
    assert ("collective" in row["detail"]) is (scope == "chip")


# ---- prompts: the memory and chips named, and no design the question did not ask about ----

def _asked(prompt, current=None):
    out = ui_compiler.compile_prompt(prompt, current, provider="none")
    return out["config"], [row["label"] for row in out["unmodeled_constraints"]], out


@pytest.mark.parametrize("prompt, preset", [
    ("B200 with HBM3e Qwen3-8B decode", "nvidia_b200"), ("MI300X HBM3 bandwidth", "amd_mi300x"),
    ("TPU v5p HBM bandwidth", "google_tpu_v5p"), ("Groq TSP on-chip SRAM decode", "groq_tsp"),
    ("HBM3 + hybrid cache", "fabric_hbm_hybrid_cache"), ("in-package HBM", "fabric_hbm_in_package"),
    ("nw45_vlsr with HBM", "chip:nw45_vlsr"), ("LPDDR5 chip Qwen3-8B", "fabric_edge"),
])
def test_a_chips_memory_is_not_a_second_design(prompt, preset):
    config, _, out = _asked(prompt)
    assert config["hardware"]["extends"] == preset
    assert out["view_intent"] == "evaluate" and out["compare_patch"] is None
    offered = [row["id"] for row in out["branch_alternatives"]]
    assert offered[0] == preset and len(offered) == len(set(offered)) > 1
    if not preset.startswith("fabric_"):
        assert not [pid for pid in offered if pid.startswith("fabric_")]


@pytest.mark.parametrize("prompt, first, second", [
    ("A100 vs HBM3 fabric", "nvidia_a100_sxm4_80gb", "fabric_hbm"), ("HBM vs SRAM", "fabric_hbm", "fabric_sram_mesh"),
    ("Compare HBM3 vs direct-bonded DRAM for Qwen3-8B", "fabric_hbm", "fabric_direct_dram"),
])
def test_memories_still_name_designs_in_a_comparison(prompt, first, second):
    config, _, out = _asked(prompt)
    assert config["hardware"]["extends"] == first and out["view_intent"] == "compare"
    assert out["compare_patch"]["hardware.extends"] == second


@pytest.mark.parametrize("prompt, label", [
    ("H200 Qwen3-8B decode", "Chip not bundled"), ("MI300A decode", "Chip not bundled"),
    ("Trainium 3 decode", "Chip not bundled"), ("Gaudi 2 decode", "Chip not bundled"), ("WSE-2 decode", "Chip not bundled"),
    ("Qwen3-8B on HBM4", "Memory not applied"), ("GDDR7 accelerator Qwen3-8B", "Memory not applied"),
])
def test_unbundled_chips_and_memories_are_reported(prompt, label):
    config, labels, _ = _asked(prompt)
    assert config["hardware"]["extends"] == "fabric_hbm" and label in labels


def test_a_chip_count_is_not_a_chip_version():
    config, labels, _ = _asked("Trainium 2 chips Qwen3-8B")
    assert config["hardware"]["extends"] == "aws_trainium2" and "Chip not bundled" not in labels
    config, labels, _ = _asked("gaudi 2 chips Qwen3-8B")
    assert config["hardware"]["extends"] == "intel_gaudi3" and "Chip not bundled" not in labels


def test_weight_prefetch_names_levels_the_design_has():
    config, _, _ = _asked("direct-bonded DRAM with weight prefetch")
    assert config["options"]["weight_prefetch"]["source"] == "dram"
    config, labels, _ = _asked("wafer-scale SRAM with weight prefetch")
    assert "options" not in config and "Not applied" in labels
    current = {"hardware": {"extends": "fabric_hbm"}, "workload": {"model": "qwen3_8b", "parallelism": {"tp": 4}},
               "options": {"weight_prefetch": {"source": "hbm", "staging": "sram"}}}
    assert _asked("use LPDDR5", current)[0]["options"]["weight_prefetch"]["source"] == "lpddr"
    assert _asked("batch 16", current)[0]["options"] == current["options"]
    switched = ui_engine.with_value(current, "hardware.extends", "fabric_wafer_sram")
    assert "weight_prefetch" not in switched.get("options", {})


def test_the_same_prompt_compiles_the_same_way_every_time():
    for prompt in ("B200 with HBM3e Qwen3-8B batch 16", "HBM vs SRAM tp 8", "wafer-scale SRAM with weight prefetch"):
        first = json.dumps(ui_compiler.compile_prompt(prompt, None, provider="none"), sort_keys=True, default=str)
        assert all(json.dumps(ui_compiler.compile_prompt(prompt, None, provider="none"), sort_keys=True, default=str) == first
                   for _ in range(3))


# ---- models and phases are swept like any other setting ----

WORKLOAD_KNOBS = ["workload.model", "workload.phase", "workload.batch", "workload.context"]
SMOLLM_CHIP = ("hardware:\n  extends: chip:nw45_vlsr\nworkload:\n  model: smollm2_135m\n  phase: decode\n  batch: 1\n"
               "  context: 1024\n")
FEATURED = [m["id"] for m in ui_engine.MODELS if m.get("featured")]


def _swept(client, text, param, values):
    return client.post("/api/sweep", json={"config_yaml": text, "param": param, "values": values})


@pytest.mark.parametrize("text", [SMOLLM_CHIP, LLAMA_HBM])
def test_the_workload_is_sweepable_on_a_chip_and_on_a_fabric(client, warmed, text):
    knobs = ui_engine.sweepable_knobs(ui_engine.parse_config(text))
    assert knobs[:4] == WORKLOAD_KNOBS and (len(knobs) == 4) is ("chip:" in text)
    card = client.post("/api/evaluate", json={"config_yaml": text, "include_sensitivity": False,
                                              "include_floorplan": False}).json()["assumptions_card"]
    assert {row["path"] for row in card if row["sweepable"]} >= set(WORKLOAD_KNOBS)


def test_a_model_sweep_says_why_a_model_does_not_run(client):
    values = ["smollm2_135m", "kimi_k3_1_pro", "nope", "https://example.com/x"]
    body = _swept(client, SMOLLM_CHIP, "workload.model", values).json()
    assert body["ok"] and body["param_label"] == "Model" and body["crossover"] is None
    runs, too_big, unknown, elsewhere = body["points"]
    assert [p["value"] for p in body["points"]] == values
    assert runs["feasible"] and runs["tokens_per_s"] > 0 and runs["energy_mj_per_token"] > 0 and runs["binding_label"]
    assert not any(p["feasible"] for p in (too_big, unknown, elsewhere))
    assert too_big["infeasible_category"] == "memory" and "Does not fit" in too_big["infeasible_reason"]
    # A name nobody knows and an address that is not a model leave the other models standing.
    assert unknown["infeasible_category"] == elsewhere["infeasible_category"] == "configuration"
    assert "'nope' does not exist" in unknown["infeasible_reason"] and "/" not in unknown["infeasible_reason"]
    assert "huggingface.co" in elsewhere["infeasible_reason"]
    alone = _swept(client, SMOLLM_CHIP, "workload.model", values[3:])
    assert alone.status_code == 400 and "huggingface.co" in alone.json()["error"]


def test_a_phase_sweep_carries_the_time_of_a_step(client):
    decode, prefill = _swept(client, SMOLLM_CHIP, "workload.phase", ["decode", "prefill"]).json()["points"]
    assert (decode["value"], prefill["value"]) == ("decode", "prefill") and decode["feasible"] and prefill["feasible"]
    # One token a step while decoding; the whole prompt in the pass that yields the first token.
    assert decode["tokens_per_s"] * decode["step_time_ms"] / 1e3 == pytest.approx(1, rel=1e-3)
    assert prefill["tokens_per_s"] * prefill["step_time_ms"] / 1e3 == pytest.approx(1024, rel=1e-3)


def test_a_setting_says_which_limit_its_next_step_hits():
    config = ui_engine.resolve(ui_engine.parse_config(LLAMA_HBM))[0]
    sensitivity = {"workload.batch": (12.0, "1→2: +12% tok/s", None),
                   "workload.parallelism.tp": (None, "4→8: becomes infeasible", "topology")}
    card = {row["path"]: row for row in ui_engine.assumptions_card(config, {}, {}, sensitivity, [])}
    assert card["workload.batch"]["impact_pct"] == 12.0 and card["workload.batch"]["impact_category"] is None
    assert card["workload.parallelism.tp"]["impact_category"] == "topology"
    assert card["workload.context"]["impact_category"] is None and card["workload.context"]["impact_label"] is None


@pytest.mark.parametrize("prompt", ["compare decode vs prefill", "prefill and decode on MI300X", "sweep the phase",
                                    "Qwen4 on B200, both phases", "compare decode with prefill"])
def test_both_phases_are_a_sweep(prompt):
    _, labels, out = _asked(prompt)
    assert out["sweep_spec"] == {"param": "workload.phase", "values": ["decode", "prefill"]}
    assert out["view_intent"] == "sweep" and out["compare_patch"] is None and labels == []


@pytest.mark.parametrize("prompt, models", [
    ("Compare Muse-Glimmer-1.5-30B, DeepSeek-V4.1-Flash, Qwen4-35B-A3B, and Inkling-2-Mini on MI300X",
     ["muse_glimmer_30b", "deepseek_v4_1_flash", "qwen4_35b_a3b", "inkling_2_mini"]),
    ("Qwen4 vs Muse-Glimmer prefill", ["qwen4_35b_a3b", "muse_glimmer_30b"]),
    ("compare qwen4 with inkling", ["qwen4_35b_a3b", "inkling_2_mini"]),
    ("sweep models", FEATURED), ("compare all featured models", FEATURED),
    ("compare all models", [m["id"] for m in ui_engine.MODELS]),
])
def test_several_models_are_a_sweep(prompt, models):
    config, labels, out = _asked(prompt)
    assert out["sweep_spec"] == {"param": "workload.model", "values": models} and labels == []
    assert out["view_intent"] == "sweep" and out["compare_patch"] is None
    assert config["workload"]["phase"] == ("prefill" if "prefill" in prompt else "decode")


@pytest.mark.parametrize("prompt, model", [
    ("Qwen3-8B with Qwen3-0.6B as its draft model", "qwen3_8b"),
    ("speculative decoding of llama 70b using llama 1b", "llama3_1_70b"),
    ("compare A100 vs B200 for Qwen4", "qwen4_35b_a3b"), ("compare Qwen9 vs Muse-Glimmer", "qwen3_8b"),
    ("Qwen4 decode, then batch 8", "qwen4_35b_a3b"),
])
def test_a_second_name_is_not_always_a_second_model_to_compare(prompt, model):
    config, labels, out = _asked(prompt)
    assert config["workload"]["model"] == model and out["sweep_spec"] is None
    assert labels == (["Model not bundled"] if "Qwen9" in prompt else [])


def test_one_setting_is_swept_at_a_time():
    config, labels, out = _asked("Qwen4 vs Muse-Glimmer, sweep batch from 1 to 16")
    assert out["sweep_spec"] == {"param": "workload.batch", "values": [1, 2, 4, 8, 16]}
    assert config["workload"]["model"] == "qwen4_35b_a3b" and labels == ["One setting is swept at a time"]
    assert "model keeps one value" in out["unmodeled_constraints"][0]["reason"]


@pytest.mark.parametrize("config", [SMOLLM_CHIP, "hardware:\n  extends: amd_mi300x\nworkload:\n  model: smollm2_135m\n  phase: decode\n  batch: 2\n  context: 512\n"],
                         ids=["reference_chip", "gpu"])
def test_the_data_button_gives_the_step_on_the_page(client, config):
    import csv
    import io
    import zipfile

    page = client.post("/api/evaluate", json={"config_yaml": config, "include_sensitivity": False}).json()["headline"]
    answer = client.post("/api/data", json={"config_yaml": config})
    assert answer.status_code == 200 and answer.headers["content-type"] == "application/zip"
    held = zipfile.ZipFile(io.BytesIO(answer.content))
    tables = json.loads(held.read("tables.json"))
    assert {f"{name}.csv" for name in tables} | {"tables.json", "report.json", "configuration.yaml"} == set(held.namelist())
    operations = list(csv.DictReader(io.StringIO(held.read("operations.csv").decode())))
    assert len(operations) == len(tables["operations"])
    assert sum(float(row["time_s"]) for row in operations) == pytest.approx(page["step_time_ms"] / 1e3, rel=1e-6)
    summary = json.loads(held.read("report.json"))["summary"]
    assert summary["tokens_per_s"] == pytest.approx(page["tokens_per_s"], rel=1e-9)
    assert summary["j_per_token"] == pytest.approx(page["energy_j_per_token"], rel=1e-9)


def test_a_step_that_does_not_run_has_no_data(client):
    answer = client.post("/api/data", json={"config_yaml": "hardware: {extends: groq_tsp}\nworkload: {model: qwen3_8b, batch: 1, context: 4096}\n"})
    assert answer.status_code == 422 and answer.json()["error"]


def test_replaced_reference_chips_still_run_but_are_not_listed(client):
    listed = {row["id"] for row in client.get("/api/presets").json()["hardware_presets"]}
    assert {"chip:nw45_vlsr_realistic", "chip:nw45_vlsr2"} <= listed and not {"chip:nw45_vlsr", "chip:nw45_final"} & listed
    assert "chip:nw45_final" in ui_engine.preset_ids()
    assert client.get("/api/presets").json()["default_compare_chips"] == ["chip:nw45_vlsr_realistic", "chip:nw45_vlsr2", "chip:nw45_vlsr3", "amd_mi300x"]


def test_a_chip_with_two_srams_says_which_one_sets_the_time():
    """Both rows read "SRAM bandwidth", and the drawing gave the shared SRAM's size and speed for a step the local one binds."""
    from vlsr import ui_engine
    sram = {"technology": "sram", "attachment": "on_die"}
    summary = {"time_by_component": {"memory:local": 0.182, "memory:sram": 0.0523}, "memory": {"local": sram, "sram": sram, "hbm": {"technology": "hbm4"}}}
    assert [row["label"] for row in ui_engine.binding_chain(summary, {})] == ["Local SRAM bandwidth", "Shared SRAM bandwidth"]
    assert ui_engine.binding_component("memory:hbm", summary, {})["label"] == "HBM4 pin rate"
    assert ui_engine.binding_component("memory:sram", {"memory": {"sram": sram}}, {})["label"] == "SRAM bandwidth"
