"""Ask VLSR: realistic prompts through the rule-based compiler. No language model, network or evaluation."""
import json

import pytest

from vlsr import ui_compiler, ui_engine
from vlsr.ui_engine import get_path

BLOCKS = {"fp8": "fp8_e4m3", "fp4": "nvfp4"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(ui_compiler, "llm_json", lambda *a, **k: pytest.fail("a language model was called"))


def design(hardware="nvidia_b200", tp=1, **workload):
    return {"hardware": {"extends": hardware}, "workload": {
        "model": "qwen3_8b", "phase": "decode", "batch": 8, "context": 4096, "parallelism": {"tp": tp}, **workload}}


def ask(prompt, base_yaml=None):
    out = ui_compiler.compile_prompt(prompt, base_yaml)
    assert out["used_llm"] is False
    return out


def value(out, path):
    path = {"tp": "parallelism.tp", "pp": "parallelism.pp"}.get(path, path)
    return get_path(out["config"], path if path.startswith("hardware") else f"workload.{path}")


def reasons(out):
    return " | ".join(f"{u['label']}: {u['text']}: {u['reason']}" for u in out["unmodeled_constraints"])


def check(out, expected):
    assert {path: value(out, path) for path in expected} == expected
    assert out["unmodeled_constraints"] == []


# ---- models ----

@pytest.mark.parametrize("prompt, model, hardware, tp", [
    ("muse glimmer on b200", "muse_glimmer_30b", "nvidia_b200", 2),
    ("run deepseek v4.1 flash on 8 b200s", "deepseek_v4_1_flash", "nvidia_b200", 8),
    ("deepseek v4 pro", "deepseek_v4_pro", "fabric_hbm", 4),
    ("nemotron cascade on h100", "nemotron_cascade3_30b_a3b", "nvidia_h100_sxm", 2),
    ("kimi k3.1 pro", "kimi_k3_1_pro", "fabric_hbm", 4),
    ("glm 5.3 flash", "glm5_3_flash", "fabric_hbm", 4),
    ("qwen4 35b a3b", "qwen4_35b_a3b", "fabric_hbm", 4),
    ("inkling 2 mini", "inkling_2_mini", "fabric_hbm", 4),
    ("nemotron-labs-cascade-3-30b-a3b on h100s", "nemotron_cascade3_30b_a3b", "nvidia_h100_sxm", 2),
    ("DeepSeek-V4.1-Flash on an 8-GPU B200 box", "deepseek_v4_1_flash", "nvidia_b200", 8),
    ("llama 3.1 8b on mi300x", "llama3_1_8b", "amd_mi300x", 1),
])
def test_models_by_the_names_people_type(prompt, model, hardware, tp):
    out = ask(prompt)
    check(out, {"model": model, "hardware.extends": hardware, "tp": tp})
    assert out["field_origins"]["workload.model"] == "explicit"


@pytest.mark.parametrize("prompt, named", [
    ("deepseek v4.1 pro on b200", "deepseek v4.1 pro"), ("kimi k3.1 flash", "kimi k3.1 flash"),
    ("glm 5.3 air", "glm 5.3 air"), ("muse spark", "muse spark"), ("inkling 2 ultra", "inkling 2 ultra"),
])
def test_a_variant_that_is_not_bundled_is_not_answered_with_its_sibling(prompt, named):
    out = ask(prompt, design())
    assert value(out, "model") == "qwen3_8b"
    assert [(u["label"], u["text"]) for u in out["unmodeled_constraints"]] == [("Model not bundled", named)]


def test_flash_memory_is_not_a_model_variant():
    out = ask("qwen3 8b with flash memory")
    assert value(out, "model") == "qwen3_8b" and "Model not bundled" not in reasons(out)


@pytest.mark.parametrize("prompt, model, other, hardware", [
    ("compare muse glimmer vs qwen4 on b200", "muse_glimmer_30b", "qwen4_35b_a3b", "nvidia_b200"),
    ("glimmer vs qwen4 on b200", "muse_glimmer_30b", "qwen4_35b_a3b", "nvidia_b200"),
    ("llama 8b vs 70b on b200", "llama3_1_8b", "llama3_1_70b", "nvidia_b200"),
])
def test_two_models_are_compared(prompt, model, other, hardware):
    out = ask(prompt)
    check(out, {"model": model, "hardware.extends": hardware, "tp": 2})      # enough chips for either
    assert out["view_intent"] == "compare" and out["compare_patch"] == {"workload.model": other}
    assert [(b["id"], b["active"], b["patch"]) for b in out["branch_alternatives"]] == [
        (model, True, {"workload.model": model}), (other, False, {"workload.model": other})]
    assert next(m["name"] for m in ui_engine.MODELS if m["id"] == other) in out["explanation"]


def test_what_a_comparison_leaves_out_is_reported():
    out = ask("qwen4 vs muse glimmer on b200 vs h100")
    assert out["compare_patch"] == {"hardware.extends": "nvidia_h100_sxm"}
    assert "Not compared: Muse-Glimmer" in reasons(out)
    out = ask("muse glimmer vs qwen4 vs glm 5.3 flash on b200")
    assert out["compare_patch"] == {"workload.model": "qwen4_35b_a3b"} and "Not compared: GLM-5.3" in reasons(out)
    out = ask("gemma 3 vs qwen4 on b200")
    assert value(out, "model") == "qwen4_35b_a3b" and "Model not bundled: gemma 3" in reasons(out)
    assert ask("mixtral moe on b200")["compare_patch"] is None


def test_the_server_returns_the_compared_model():
    from fastapi.testclient import TestClient
    import yaml
    from vlsr.ui_server import create_app

    with TestClient(create_app()) as client:
        body = client.post("/api/compile-prompt", json={"prompt": "compare muse glimmer vs qwen4 on b200",
                                                        "provider": "none", "validate": False}).json()
    main, other = (yaml.safe_load(body[key]) for key in ("config_yaml", "compare_config_yaml"))
    assert main["workload"].pop("model") == "muse_glimmer_30b" and other["workload"].pop("model") == "qwen4_35b_a3b"
    assert main == other


@pytest.mark.parametrize("model, tp", [("qwen3_8b", 1), ("qwen4_35b_a3b", 2), ("deepseek_v4_1_flash", 4),
                                       ("kimi_k3_1_pro", 8)])
def test_inferred_chips_hold_the_weights_or_fill_the_box(model, tp):
    out = ask(f"{model} on b200")
    assert value(out, "tp") == tp and "workload.parallelism.tp" in out["inferred_fields"]


# ---- workload, chip counts and sweeps ----

@pytest.mark.parametrize("prompt, expected", [
    ("batch 16 context 4096 decode", {"batch": 16, "context": 4096, "phase": "decode"}),
    ("prefill batch 4 context 16k", {"batch": 4, "context": 16384, "phase": "prefill"}),
    ("qwen4 b200 bs 32 ctx 128k tp 4", {"batch": 32, "context": 131072, "tp": 4, "model": "qwen4_35b_a3b"}),
    ("decode instead of prefill", {"phase": "decode"}), ("switch from prefill to decode", {"phase": "decode"}),
    ("8 chips tp 8", {"tp": 8}), ("tp 8 on 8 gpus", {"tp": 8}), ("8 chips tp 4 pp 2", {"tp": 4, "pp": 2}),
    ("16 chips pp 4", {"tp": 4, "pp": 4}), ("72 chips", {"tp": 72}), ("8x b200", {"tp": 8}), ("b200 x8", {"tp": 8}),
    ("8-gpu b200", {"tp": 8}), ("2 h100s", {"tp": 2, "hardware.extends": "nvidia_h100_sxm"}),
    ("4 nvidia b200s", {"tp": 4}), ("batch 8 b200", {"batch": 8, "tp": 1}), ("number of chips to 4", {"tp": 4}),
])
def test_workload_and_chip_counts(prompt, expected):
    check(ask(prompt), expected)


def test_a_rack_sets_its_chip_count_and_is_reported():
    out = ask("72 chip nvl72")
    assert value(out, "tp") == 72 and [u["label"] for u in out["unmodeled_constraints"]] == ["Rack not bundled"]


@pytest.mark.parametrize("prompt, tp, said", [
    ("8 chips tp 4", 4, "4 ranks"), ("0 chips", 4, "between 1 and 1,024"), ("100000 chips", 4, "between 1 and 1,024"),
    ("8 b200 vs 4 h100", 8, "one chip count"), ("6 chips pp 4", 4, "pipeline stages"), ("qwen3 3 prefill", 4, "'3 prefill'"),
])
def test_a_count_that_is_not_applied_is_reported(prompt, tp, said):
    out = ask(prompt)
    assert value(out, "tp") == tp and said in reasons(out)


@pytest.mark.parametrize("prompt, param, values", [
    ("sweep context from 2k to 128k", "context", [2048 << i for i in range(7)]),
    ("sweep batch 1 to 64", "batch", [1, 2, 4, 8, 16, 32, 64]),
    ("sweep batch between 1 and 16, 8k context", "batch", [1, 2, 4, 8, 16]),
    ("sweep batch up to 32", "batch", [1, 2, 4, 8, 16, 32]),
    ("sweep batch 1, 4, 16", "batch", [1, 4, 16]), ("sweep context 2k 8k and 32k", "context", [2048, 8192, 32768]),
    ("sweep gpus 1 to 8 on b200", "parallelism.tp", [1, 2, 4, 8]),
])
def test_sweeps(prompt, param, values):
    out = ask(prompt)
    assert out["sweep_spec"] == {"param": f"workload.{param}", "values": values} and out["view_intent"] == "sweep"
    check(out, {param: values[0]})


def test_a_sweep_out_of_range_is_reported():
    out = ask("sweep batch 0 to 64")
    assert out["sweep_spec"] is None and value(out, "batch") == 1 and "between 1 and 1,024" in reasons(out)


# ---- precision ----

@pytest.mark.parametrize("prompt, weights, kv, compute", [
    ("use fp4 weights and fp8 kv cache", "fp4", "fp8", "fp8"), ("weights fp4 kv cache fp8", "fp4", "fp8", "fp8"),
    ("fp4 weights, kv cache fp8", "fp4", "fp8", "fp8"), ("kv cache at fp8 and weights at fp4", "fp4", "fp8", "fp8"),
    ("weights and kv cache in fp8", "fp8", "fp8", "fp8"), ("fp8 for the kv cache", None, "fp8", "bf16"),
    ("bf16", "bf16", "bf16", "bf16"), ("fp4", "fp4", "fp4", "fp4"), ("fp8 instead of bf16", "fp8", "fp8", "fp8"),
    ("switch from bf16 to fp8", "fp8", "fp8", "fp8"), ("int4", "int4", None, None), ("kv int8", None, "int8", None),
    ("compute in fp8", "fp8", "fp8", "fp8"),
])
def test_precision_on_a_product(prompt, weights, kv, compute):
    out = ask(prompt, design())
    roles = {"weights": weights, "kv_cache": kv, "compute": compute, "activations": compute}
    check(out, {f"precision.{role}": BLOCKS.get(name, name) for role, name in roles.items()})


def test_a_compute_format_chosen_for_the_question_is_flagged():
    out = ask("use fp4 weights and fp8 kv cache", design())
    origins = out["field_origins"]
    assert origins["workload.precision.weights"] == origins["workload.precision.kv_cache"] == "explicit"
    assert {"workload.precision.compute", "workload.precision.activations"} <= set(out["inferred_fields"])
    stated = design(precision={"compute": "bf16", "activations": "bf16"})
    assert value(ask("fp8 weights and fp8 kv cache", stated), "precision.compute") == "bf16"


def test_precision_on_a_fabric():
    check(ask("bf16"), {"precision.weights": "bf16"})
    check(ask("int4"), {"precision": {"weights": "int4"}})
    out = ask("use fp4 weights and fp8 kv cache")            # neither has a converter on the 45 nm fabrics
    assert value(out, "precision") is None and [u["text"] for u in out["unmodeled_constraints"]] == [
        "fp4 weights", "fp8 kv cache"]


@pytest.mark.parametrize("prompt, left", [("bf16 vs fp8", "fp8"), ("fp6", "fp6"), ("int2 weights", "int2"),
                                          ("6-bit", "6-bit")])
def test_a_format_that_is_not_applied_is_reported(prompt, left):
    assert f"Precision: {left}" in reasons(ask(prompt, design()))


# ---- follow-up edits of the design in hand ----

@pytest.mark.parametrize("prompt, changed", [
    ("switch to prefill", {"phase": "prefill"}), ("set batch to 32", {"batch": 32}),
    ("change context to 32k", {"context": 32768}), ("make it 8 chips", {"tp": 8}),
    ("use fp4", {"precision": dict.fromkeys(ui_engine.PRECISION_ROLES, "nvfp4")}),
    ("double the batch", {"batch": 16}), ("halve the context", {"context": 2048}), ("cut the batch in half", {"batch": 4}),
    ("quadruple the context and halve the batch", {"context": 16384, "batch": 4}), ("triple batch", {"batch": 24}),
    ("use 2x the chips", {"tp": 4}), ("what if I use half the chips", {"tp": 1}),
    ("bump the context up to 64k", {"context": 65536}), ("raise context from 4k to 32k", {"context": 32768}),
    ("change batch from 8 to 32", {"batch": 32}), ("double the batch on b200", {"batch": 16}),
    ("don't use prefill", {}),
])
def test_an_edit_changes_what_it_names_and_nothing_else(prompt, changed):
    base = design(tp=2)
    before = json.dumps(base)
    out = ask(prompt, base)
    expected = design(tp=changed.pop("tp", 2), **changed)
    assert out["config"] == expected and out["sweep_spec"] is None and out["unmodeled_constraints"] == []
    assert json.dumps(base) == before


def test_sram_capacity_is_edited_in_place():
    base = design("fabric_hbm", tp=4)
    def tiers(prompt, current=base):
        out = ask(prompt, current)
        assert out["unmodeled_constraints"] == [] and out["config"]["workload"] == current["workload"]
        assert out["config"]["hardware"]["extends"] == "fabric_hbm"
        return out["config"]["hardware"]["tiers"], out
    doubled, out = tiers("double the SRAM")
    assert doubled == [{"name": "sram", "size": "32MiB"}]
    assert out["field_origins"]["hardware.tiers"] == "explicit" and out["compare_patch"] is None
    assert tiers("double the SRAM", out["config"])[0] == [{"name": "sram", "size": "64MiB"}]
    assert tiers("halve the on-chip sram")[0] == [{"name": "sram", "size": "8MiB"}]
    for prompt in ("SRAM to 24 MB", "24 MB SRAM", "24MiB of on-chip sram"):
        assert tiers(prompt)[0] == [{"name": "sram", "size": "24MiB"}]
    staged = design("fabric_hbm", tp=4)
    staged["hardware"]["tiers"] = [{"name": "hbm", "staged_through": ["sram"]}]
    assert tiers("double the SRAM", staged)[0] == [*staged["hardware"]["tiers"], {"name": "sram", "size": "32MiB"}]
    assert ask("double the SRAM", {**base, "hardware": "fabric_hbm"})["config"]["hardware"]["tiers"] == doubled


@pytest.mark.parametrize("prompt, hardware", [
    ("double the SRAM", "nvidia_b200"), ("64 MB SRAM", "nvidia_b200"), ("double the HBM bandwidth", "nvidia_b200"),
    ("double the HBM bandwidth", "fabric_hbm"), ("more sram", "fabric_hbm"), ("double the power budget", "fabric_hbm"),
    ("SRAM to 10 KB", "fabric_hbm"), ("half the power", "fabric_hbm"), ("double the batch", "fabric_hbm"),
])
def test_an_edit_that_cannot_be_made_keeps_the_design_and_says_so(prompt, hardware):
    base = design(hardware, tp=4, batch=1024)
    out = ask(prompt, base)
    assert out["config"] == base and len(out["unmodeled_constraints"]) == 1


def test_sram_still_names_a_design_of_its_own():
    base = design()
    for prompt in ("switch to SRAM", "what about a faster SRAM chip", "replace hbm with sram"):
        out = ask(prompt, base)
        assert value(out, "hardware.extends") == "fabric_sram_mesh" and out["compare_patch"] is None


def test_a_conversation_builds_one_design():
    config = None
    for prompt in ("run deepseek v4.1 flash on 8 b200s", "switch to prefill", "set batch to 4", "use fp8",
                   "change context to 32k", "now on mi300x", "double the batch", "try glm 5.3 flash instead"):
        out = ask(prompt, config)
        assert out["unmodeled_constraints"] == [], prompt
        config = out["config"]
    assert config["hardware"] == {"extends": "amd_mi300x"}
    workload = {k: config["workload"][k] for k in ("model", "phase", "batch", "context", "parallelism", "precision")}
    assert workload == {"model": "glm5_3_flash", "phase": "prefill", "batch": 8, "context": 32768,
                        "parallelism": {"tp": 8}, "precision": dict.fromkeys(ui_engine.PRECISION_ROLES, "fp8_e4m3")}


def test_switching_and_comparing_are_told_apart():
    out = ask("switch from b200 to h100", design())
    assert value(out, "hardware.extends") == "nvidia_h100_sxm" and out["view_intent"] == "evaluate"
    out = ask("glm 5.3 flash instead of qwen4", design())
    assert value(out, "model") == "glm5_3_flash" and out["compare_patch"] is None
    out = ask("compare prefill vs decode on b200")
    assert value(out, "phase") == "prefill" and out["compare_patch"] == {"workload.phase": "decode"}
    assert "One phase at a time" in reasons(ask("prefill and decode on b200"))


@pytest.mark.parametrize("unit", ["9 chips tp 4 ", "fp6 ", "double the sram ", "double the power ", "qwen4 vs glm ",
                                  "sweep batch 1, 2, ", "8x b200 ", "kv cache, weights, ", "64 mb sram "])
def test_long_repetitive_prompts_stay_quick_and_reports_short(unit):
    import time

    prompt = (unit * ui_compiler.MAX_PROMPT_BYTES)[:ui_compiler.MAX_PROMPT_BYTES]
    start = time.process_time()
    assert len(ask(prompt, design("fabric_hbm", tp=4))["unmodeled_constraints"]) <= 2 * ui_compiler.MAX_LEFTOVERS + 3
    assert time.process_time() - start < 5
