"""Number-format recipes (workloads/format_recipes.py): what each lowers to, by hand, and that both entry points mean the same by them."""
import json
from pathlib import Path

import pytest

from vlsr.run import make_scenario, run
from workloads.builders import BuildOptions, build_workload
from workloads.format_recipes import RECIPES
from workloads.hf import config_from_dict

ROOT = Path(__file__).resolve().parents[1]
RAW = {**json.loads((ROOT / "data/models/qwen3_8b/config.json").read_text()), "num_hidden_layers": 1}
D, FF, V, KV = 4096, 12288, 151936, 8 * 128
WEIGHTS = {"qkv": D * (4096 + 2 * KV), "o": 4096 * D, "gate_up": 2 * D * FF, "down": FF * D}


def ops(recipe, batch=4, **kw):
    wl = build_workload(config_from_dict(RAW), make_scenario("decode", batch, 1024, **kw), BuildOptions(sampling_implementation="gumbel_max", format_recipe=recipe))
    return wl, {op.name: op for op in wl.ops}


def weight_bytes(wl):
    return sum(a.read_bytes for op in wl.ops for a in op.accesses if a.tensor.cls == "weight" and "proj" in a.tensor.name or a.tensor.name.startswith("L0.mlp."))


@pytest.mark.parametrize("recipe,bits", [("bf16", 16), ("fp8", 8), ("int8", 8), ("nvfp4", 4.5), ("mxfp4", 4.25), ("mxfp8", 8.25), ("int4-awq", 4), ("fp32", 32)])
def test_the_linear_layers_are_narrow_and_the_head_is_not(recipe, bits):
    wl, by = ops(recipe)
    assert weight_bytes(wl) == pytest.approx(sum(WEIGHTS.values()) * bits / 8)
    head = next(a.tensor for a in by["lm_head"].accesses if a.tensor.cls in ("weight", "embedding_table"))
    assert head.fmt == by["lm_head"].compute_fmt == ("fp32" if recipe == "fp32" else "fp16" if recipe == "int4-awq" else "bf16")


def test_nvfp4_quantizes_each_distinct_input_once_and_widens_nothing():
    wl, by = ops("nvfp4")
    quantize = {n: op for n, op in by.items() if n.endswith("quantize_input")}
    assert sorted(quantize) == ["L0.mlp.down.quantize_input", "L0.mlp.gate_up.quantize_input", "L0.o_proj.quantize_input", "L0.q_proj.quantize_input"]
    n = 4 * D                                                # 4 users: a maximum, a scaling and a cast an element, a scale and its cast for every 16
    assert quantize["L0.q_proj.quantize_input"].vector_ops == {"compare": n, "mul": n, "convert": n + n / 16, "div": n / 16}
    assert not [n for n in by if n.endswith(("dequant", "widen"))] and by["L0.q_proj"].compute_fmt == "nvfp4"
    assert {a.tensor.fmt for a in by["L0.k_proj"].accesses if a.read_bytes} == {"nvfp4"}          # k reads what q's kernel wrote


def test_awq_widens_in_the_matrix_kernel():
    wl, by = ops("int4-awq")
    widen, product = by["L0.o_proj.widen"], by["L0.o_proj"]
    assert widen.fusion_group == product.fusion_group == "L0.o_proj.library_gemm" and product.compute_fmt == "fp16"
    assert widen.vector_ops == {"int_shift_left": WEIGHTS["o"] / 8, "int_and": WEIGHTS["o"] / 2, "fma": 3 * WEIGHTS["o"]}       # dequantize.cuh and gemm_kernels.cu, 17 instructions for 8
    assert ops("int4-awq", batch=200)[1]["L0.o_proj.widen"].vector_ops["fma"] == 6 * WEIGHTS["o"]                                 # a second tile of 128 rows widens again


def test_an_fp8_cache_makes_attention_multiply_in_fp8():
    _, narrow = ops("nvfp4-kv8")
    _, wide = ops("nvfp4")
    assert narrow["L0.qk"].compute_fmt == "fp8_e4m3" and wide["L0.qk"].compute_fmt == "bf16"
    assert {a.tensor.fmt for a in narrow["L0.qk"].accesses if a.tensor.cls == "kv_cache"} == {"fp8_e4m3"}


def test_a_role_beside_a_recipe_is_refused():
    with pytest.raises(ValueError, match="do not state weights"):
        ops("nvfp4", precision={"weights": "int8"})
    with pytest.raises(ValueError, match="one of fp32"):
        ops("nvfp5")


def test_every_recipe_says_where_it_comes_from():
    assert all(r.source and r.what for r in RECIPES.values())


def config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(RAW))
    return path


def test_a_gpu_without_the_format_refuses(tmp_path):
    out = run("nvidia_a100_sxm4_80gb", str(config(tmp_path)), [make_scenario("decode", 1, 512)], build={"format_recipe": "fp8", "sampling_implementation": "gumbel_max"},
              options={"mapper": "analytic"})
    assert "do not multiply fp8_e4m3" in out["results"][0]["error"]


@pytest.mark.parametrize("stated", [{}, {"format": "nvfp4"}, {"precision": {"weights": "nvfp4"}}])
def test_both_entry_points_agree(tmp_path, stated):
    import vlsr
    build = {"sampling_implementation": "gumbel_max"}
    path = config(tmp_path)
    card = vlsr.run(path, "nvidia_b200", batch=4, context=512, build=build, **stated)
    recipe = {"format_recipe": stated["format"]} if "format" in stated else {}
    out = run("nvidia_b200", str(path), [make_scenario("decode", 4, 512, stated.get("precision"))], build={**build, **recipe})["results"][0]["report"]
    assert card.step_time_s == pytest.approx(out["step_time_s"], rel=1e-9)


def test_the_note_names_widening_kernels(tmp_path):
    from vlsr.format_notes import note
    go = lambda precision, build: run("nvidia_b200", str(config(tmp_path)), [make_scenario("decode", 4, 512, precision)], options={"mapper": "analytic"},      # noqa: E731
                                      build={"sampling_implementation": "gumbel_max", **build})["_reports"][0]
    assert "widen weights" in note(go({"weights": "nvfp4"}, {}).ops) and note(go(None, {"format_recipe": "nvfp4"}).ops) is None


@pytest.mark.parametrize("model", sorted(p.parent.name for p in (Path(__file__).resolve().parents[1] / "data/models").glob("*/config.json")))
@pytest.mark.parametrize("recipe", ["fp8", "nvfp4", "int4-awq"])
def test_no_fused_kernel_waits_for_a_kernel_that_waits_for_it(model, recipe):
    """Qwen4 fuses the gate on attention's output with the product after it. The kernel that quantizes that product's input runs between them, so the gate has to leave."""
    from vlsr.run import ModelSource
    path = Path(__file__).resolve().parents[1] / "data/models" / model / "config.json"
    try:
        built = ModelSource(str(path), None, {"format_recipe": recipe, "sampling_implementation": "gumbel_max"}).workload(make_scenario("decode", 2, 256)).ops
    except ValueError as refused:
        pytest.skip(str(refused)[:80])            # a checkpoint that is already quantized
    kernel = [o.fusion_group or o.name for o in built]
    for i, group in enumerate(kernel):
        if built[i].name.endswith(".quantize_input"):
            assert not set(kernel[:i]) & set(kernel[i + 1:]), built[i].name
