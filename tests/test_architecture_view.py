"""The per-operation data behind the architecture view (docs/design/architecture_view.md): the document's examples, sums, and who feeds whom."""
import json
from collections import defaultdict
from pathlib import Path

import pytest

from vlsr.stack import finite, point

ROOT = Path(__file__).resolve().parents[1]


def ask(**q):
    base = {"spec": "", "batch": 16, "context": 4096, "phase": "decode", "architecture": True}
    if "chip" not in q:
        base["spec"] = (ROOT / "examples/chips/nw45_vlsr.yaml").read_text()
    answer = finite(point.answer({**base, **q}))
    json.dumps(answer)
    return answer


@pytest.fixture(scope="module")
def decode():
    return ask(model="qwen3_8b")


@pytest.fixture(scope="module")
def train():
    return ask(model="qwen3_8b", phase="train", batch=1, context=1024)


@pytest.fixture(scope="module")
def kimi():
    return ask(model="kimi_k3_1_pro", chip="nvidia_b200", formats="native")


def rows(a, kind=0):
    return {a["operations"][i]["name"]: a["operations"][i] for i in a["layer_kinds"][kind]["operations"]}


def adds_up(answer):
    a = answer["architecture"]
    seconds = sum(a["layer_kinds"][layer["kind"]]["time_s"] for layer in a["layers"]) + sum(e["time_s"] for e in a["outside_layers"].values())
    assert seconds == pytest.approx(a["step_time_s"], rel=1e-9) and a["step_time_s"] == answer["summary"]["step_time_s"]
    for kind in a["layer_kinds"]:
        kernels = {}
        for i in kind["operations"]:
            price = a["operations"][i]["price"]
            assert price, a["operations"][i]["name"]
            kernels[tuple(price["kernels"])] = price
        assert sum(p["time_s"] for p in kernels.values()) == pytest.approx(kind["time_s"], rel=1e-9)
        assert sum(kind["waited_on_s"].values()) == pytest.approx(kind["time_s"], rel=1e-9)


def test_qwen3_8b_by_hand(decode):
    a = decode["architecture"]
    adds_up(decode)
    assert len(a["layers"]) == 36 and len(a["layer_kinds"]) == 1 and not a["memory"]["enlarged"] and a["memory"]["note"] is None
    op = rows(a)
    q = op["q_proj"]
    assert (q["m"], q["k"], q["n"], q["copies"]) == (16, 4096, 32 * 128, 1) and q["flops"] == 2 * 16 * 4096 * 4096
    assert q["weight_bytes"] == 4096 * 4096 and q["weight_format"] == "int8"
    assert q["price"]["boundaries"]["memory:hbm"]["read_bytes"] == 4096 * 4096
    assert q["price"]["waited_on"] == "compute:mxu" and q["outputs"][0]["to"] == ["qk_norm"]
    cache = next(i for i in op["qk"]["inputs"] if i["class"] == "kv_cache")
    assert cache["bytes"] == 16 * 4096 * 8 * 128 * 2
    assert op["qk"]["price"]["kernels"] == op["pv"]["price"]["kernels"] == ["attention"]
    assert set(op["qk"]["price"]["shared_by"]) == {"attn_operand_convert", "qk", "softmax", "pv"}
    assert {i["from"] for i in op["mlp.down"]["inputs"]} == {"weights", "mlp.act"}


def test_a_model_too_large_says_so(kimi):
    a = kimi["architecture"]
    adds_up(kimi)
    assert a["memory"]["enlarged"] and "enough memory" in a["memory"]["note"] and a["memory"]["needed_bytes"] == pytest.approx(1570.1e9, rel=1e-3)
    assert a["formats"]["choice"] == "native" and a["formats"]["stored"]["mxfp4"] == pytest.approx(0.927, abs=1e-3)
    assert len({k["family"] for k in a["layer_kinds"]}) == 3 and len(a["layers"]) == 93
    expert = next(rows(a, k["id"]) for k in a["layer_kinds"] if k["feed_forward"]["kind"] == "moe")
    chosen = 896 * (1 - (1 - 16 / 896) ** 16)                       # distinct experts 16 tokens touch
    assert expert["experts.select"]["weight_bytes"] == pytest.approx(chosen * 3 * 3584 * 3072 * 4.25 / 8, rel=1e-6)
    lone, pair = expert["experts.gate_up.rest"], expert["experts.gate_up"]
    assert lone["m"] * lone["copies"] + pair["m"] * pair["copies"] == 16 * 16 and lone["copies"] + pair["copies"] == round(chosen)


def test_backward_operations(train):
    a = train["architecture"]
    adds_up(train)
    op = rows(a, 1)
    s, d, heads = 1024, 4096, 4096
    dx, dw = op["q_proj.bwd_dx"], op["q_proj.bwd_dw"]
    assert (dx["direction"], dx["forward_op"], dx["formula"]) == ("backward", "q_proj", "dX = dY W^T")
    assert (dx["m"], dx["k"], dx["n"]) == (s, heads, d) and (dw["m"], dw["k"], dw["n"]) == (d, s, heads)
    assert dx["flops"] == dw["flops"] == op["q_proj"]["flops"] == 2 * s * d * heads
    assert dw["outputs"][0]["bytes"] == d * heads * 4 and dw["outputs"][0]["to"] == ["opt.attn.q_proj.adamw"]
    first, second = op["pv.bwd_d0"], op["pv.bwd_d1"]
    assert first["formula"] == "dA = dC B^T" and second["formula"] == "dB = A^T dC"
    adam = op["opt.attn.q_proj.adamw"]
    assert sum(i["bytes"] for i in adam["inputs"]) == 4 * 4 * d * heads                          # weight, two moments, gradient, FP32
    assert sum(o["bytes"] for o in adam["outputs"]) == (3 * 4 + 2) * d * heads                   # and the BF16 copy


def test_activations_kept(train):
    """One layer of Qwen3-8B, 1,024 tokens of BF16: each value once, the two rewritten in place twice."""
    a = train["architecture"]
    op, s = rows(a, 1), 1024
    kept = {(name, k["tensor"]): (k["bytes"], k["until"]) for name, row in op.items() for k in row["activations_kept"]}
    d, q, kv, ff = 4096, 4096, 1024, 12288
    want = {("input_norm", "block_in"): (s * d * 2, "q_proj.bwd_dw"), ("q_proj", "attn_q"): (s * q * 2, "qk_norm.bwd"), ("k_proj", "attn_k"): (s * kv * 2, "qk_norm.bwd"),
            ("v_proj", "attn_v"): (s * kv * 2, "pv.bwd_d0"), ("rope", "attn_q"): (s * q * 2, "qk.bwd_d1"), ("rope", "attn_k"): (s * kv * 2, "qk.bwd_d0"),
            ("pv", "attn_out"): (s * q * 2, "o_proj.bwd_dw"), ("attn_residual_add", "attn_residual_add"): (s * d * 2, "post_attn_norm.bwd"),
            ("post_attn_norm", "mlp_in"): (s * d * 2, "mlp.gate_up.bwd_dw"), ("mlp.gate_up", "mlp_up"): (s * 2 * ff * 2, "mlp.act.bwd"),
            ("mlp.act", "mlp_act"): (s * ff * 2, "mlp.down.bwd_dw")}
    for key, value in want.items():
        assert kept[key] == value, key
    released = defaultdict(float)
    for row in op.values():
        released["bytes"] += sum(k["bytes"] for k in row["activations_released"])
    assert released["bytes"] == pytest.approx(sum(size for size, _ in kept.values()))
