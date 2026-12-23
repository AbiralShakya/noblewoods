"""The Circuits tab, the "Model on the chip" and "One token" steps: every headline number against a count by hand or the document it quotes."""
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from vlsr.stack.steps import model as step
from vlsr.stack.steps import token as token_step

ROOT = Path(__file__).resolve().parents[1]
TABLE = json.loads(step.TABLE.read_text())
L, B, S = TABLE["lengths"], 16, 4096


def config(name):
    c = json.loads((ROOT / "data/models" / name / "config.json").read_text())
    return c.get("text_config", c)


def per_token(name, phase, context):
    m, i = TABLE["models"][name], L.index(context)
    rows = [r for t in m["layers"] for r in m["types"][t][phase].values()] + list(m["head"][phase].values())
    return sum(r[0][i] if isinstance(r[0], list) else r[0] for r in rows)


def engine(phase, batch, context):
    spec = (ROOT / "examples/chips/nw45_vlsr.yaml").read_text()
    q = {"spec": spec, "model": "qwen3_0p6b", "phase": phase, "batch": batch, "context": context}
    out = subprocess.run([sys.executable, "-m", "vlsr.stack.point"], input=json.dumps(q), capture_output=True, text=True, cwd=ROOT,
                         env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT)})
    answer = json.loads(out.stdout.strip().splitlines()[-1])
    assert answer["ok"], answer
    return answer


@pytest.fixture(scope="module")
def decode():
    return engine("decode", B, S)


@pytest.mark.parametrize("name", ["qwen3_0p6b", "qwen3_8b", "llama3_2_1b"])
@pytest.mark.parametrize("context", [1024, 4096, 32768])
def test_dense_flops_by_hand(name, context):
    c = config(name)
    d, h, kv, ff = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["intermediate_size"]
    head = c.get("head_dim") or d // h
    projections = d * h * head + 2 * d * kv * head + h * head * d
    attention = 2 * h * head * context                 # scores, then values, against every key
    hand = 2 * (c["num_hidden_layers"] * (projections + attention + 3 * d * ff) + d * c["vocab_size"])
    assert per_token(name, "decode", context) == hand


def test_qwen4_flops_by_hand():
    c, context = config("qwen4_35b_a3b"), 4096
    d, streams, rank = c["hidden_size"], c["hc_count"], c["hc_lowrank"]
    hyper = 2 * (streams * d * rank + rank * streams * d + streams * d * streams)
    k, qk, v = c["linear_key_head_dim"], c["linear_num_key_heads"], c["linear_num_value_heads"]
    value = v * c["linear_value_head_dim"]
    delta = d * (2 * qk * k + value) + d * value + d * 2 * v + value * d       # q, k, v; gate; alpha and beta; out
    h, kv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    ih, ik = c["indexer_n_heads"], c["indexer_head_dim"]
    index = d * (ih + c["indexer_kv_heads"]) * ik + ih * ik * math.ceil(context / c["indexer_compress_ratio"])
    sparse = d * 2 * h * hd + 2 * d * kv * hd + h * hd * d + index + 2 * h * hd * c["indexer_budget"]
    e = c["moe_intermediate_size"]
    experts = d * c["num_experts"] + (c["num_experts_per_tok"] + 1) * 3 * d * e + d                    # router, 8 and the shared one, its gate
    full = c["layer_types"].count("full_attention")
    layers = c["num_hidden_layers"] * (hyper + experts) + (c["num_hidden_layers"] - full) * delta + full * sparse
    ngram = c["ple_embed_dim"] * (streams * d + d)                                                    # key and value projections, one layer
    last = streams * d * rank + rank * streams * d
    assert per_token("qwen4_35b_a3b", "decode", context) == 2 * (layers + ngram + last + d * c["vocab_size"])


def test_engine_flops_are_the_table_plus_the_softmax(decode):
    run = next(u for u in decode["compute"] if u["unit"] == "mxu")["flops_per_step"]
    table = B * per_token("qwen3_0p6b", "decode", S)
    softmax = run - table                      # the engine counts a fused attention's few element operations with its products
    assert 0 < softmax < 0.01 * table


def test_hbm_bytes_by_hand(decode):
    c = config("qwen3_0p6b")
    n, d, h, kv, hd, ff = (c[k] for k in ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size"))
    weights = n * (2 * d * h * hd + 2 * d * kv * hd + 3 * d * ff) + d * c["vocab_size"]              # int8, read once a step
    row = 2 * kv * hd * 2                                                                            # K and V, bf16
    cache = n * B * row * (S + 1)                                                                    # read S rows, write one
    norms = 2 * (n * (2 * d + 2 * hd) + d)
    embedding = B * d                                                                                # one int8 row a token
    rotary = n * B * (h + kv) * hd * 8                                                               # a cosine and a sine in fp32 for every value turned
    got = next(b for b in decode["boundaries"] if b["name"] == "hbm")["bytes_per_step"]
    assert got == weights + cache + norms + embedding + rotary


def test_operation_times_sum_to_the_step(decode):
    ops = decode["operations"]
    assert sum(r["time_s"] for r in ops["by_name"]) == pytest.approx(decode["summary"]["step_time_s"], rel=1e-9)
    assert sum(r["time_s"] for r in ops["layers"]) == pytest.approx(decode["summary"]["step_time_s"], rel=1e-9)
    shown = sum(b["actual_energy_j"] or 0 for b in decode["boundaries"]) + sum(u["actual_energy_j"] or 0 for u in decode["compute"])
    watts = sum(decode["background"]["by_component_w"].values()) * decode["summary"]["step_time_s"]
    assert shown + watts == pytest.approx(decode["summary"]["step_energy_j"], rel=1e-6)
    assert decode["summary"]["time_floor_s"] <= decode["summary"]["step_time_s"]


def test_kept_activations_and_weights_fill_the_hbm_the_engine_reports():
    tokens = 1024
    run, saved, c = engine("train_fwd", 1, tokens), TABLE["models"]["qwen3_0p6b"]["saved"], config("qwen3_0p6b")
    kept = saved["layers"][0][0] * c["num_hidden_layers"] + saved["rest"][0]
    parameters = json.loads((ROOT / "data/models/qwen3_0p6b/checkpoint_totals.json").read_text())
    count = c["num_hidden_layers"] * (3 * 1024 * 3072 + 2 * 1024 * 2048 + 2 * 1024 * 1024 + 2 * 1024 + 2 * 128) + 1024 * c["vocab_size"] + 1024
    assert str(count) in json.dumps(parameters)
    used = next(v for v in run["levels"] if v["name"] == "hbm")["used_bytes"]
    scratch = c["num_attention_heads"] * tokens**2 * (4 + 2)         # one layer's fp32 scores and bf16 weights, worked out again going back
    assert kept + 2 * count + scratch == pytest.approx(used, rel=0.001)


def test_kept_activations_grow_with_tokens_by_hand():
    layer = [row[0] for row in TABLE["models"]["qwen3_0p6b"]["saved"]["layers"]]
    # d + 2 d for q, k and v + 2 d for the attention output + d four times (residuals, norm outputs) ... in bf16, and two fp32 norm scales a token
    values = 1024 + 2048 + 1024 + 1024 + 2048 + 1024 + 1024 + 6144 + 3072 + 1024
    assert layer == [t * (2 * values + 8) for t in TABLE["saved_lengths"]]


@pytest.mark.parametrize("rows,cols", [(1024, 3072), (2048, 2048)])
def test_muon_cost_and_break_even(rows, cols):
    from vlsr.ir import Tensor
    from workloads.training import muon_polynomial
    make = lambda name, cls, size, fmt, **k: Tensor(name, cls, size, fmt, transient=True)
    ops = muon_polynomial("w", ((rows, cols, 1),), make("x", "activation", rows * cols * 4, "fp32"), 5, 0, make)
    m, n = min(rows, cols), max(rows, cols)
    products = sum(o.flops for o in ops if o.kind == "matmul")
    assert products == 5 * (4 * m * m * n + 2 * m**3) == 5 * 2 * (2 * n * m * m + m**3)        # Jordan 2024, "Runtime analysis"
    assert products / (6 * m * n) == pytest.approx(10 / 3 * m * (1 + m / (2 * n)))


def test_mixer_bytes_by_hand():
    for i, tokens in enumerate(TABLE["mixer_lengths"]):
        rows = {k: v["context_bytes"][i] if isinstance(v["context_bytes"], list) else v["context_bytes"] for k, v in TABLE["mixers"].items()}
        assert rows["gqa"] == 2048 * (tokens + 1)                                              # read S rows, write one
        assert rows["mla"] == 1152 * (tokens + 1)
        assert rows["dsa"] == 1152 * (min(tokens, 2048) + 1) + 256 * (tokens + 1)
        assert rows["gdn"] == rows["kda"] and rows["gdn"] >= 2 * 4 * 11 * 128 * 128            # an fp32 state read and written, and the convolution's


def test_quoted_tables_match_their_documents():
    number = r"([\d.]+) / ([\d.]+)"
    lines = [x for x in (ROOT / "docs/results/a100_muon_whole_steps.md").read_text().splitlines() if re.search(number, x)]
    assert [[[float(a), float(b)] for a, b in re.findall(number, x)] for x in lines] == [[r["forward"], r["backward"], r["adamw"], r["muon"]] for r in step.A100_STEPS]
    text = (ROOT / "docs/results/arch_models.md").read_text()
    names = {"gqa": "GQA,", "mla": "MLA,", "dsa": "DSA,", "gdn": "Gated DeltaNet", "kda": "KDA", "mamba2": "Mamba-2"}
    for key, start in names.items():
        cells = next(x for x in text.splitlines() if x.startswith(f"| {start}")).split("|")
        first = lambda s: int(re.search(r"[\d,]+", s).group().replace(",", ""))
        assert step.MIXER_RUNS[key] == {"nw45": [first(cells[3]), first(cells[4])], "a100": [first(cells[6]), first(cells[7])]}


def test_a100_decode_check_is_the_documented_one():
    a = token_step.data()["a100"]
    assert (a["points"], round(100 * a["median"], 1), round(100 * a["worst"], 1)) == (6, 2.5, 7.2)


def test_the_stored_table_is_what_the_builder_gives_today():
    from vlsr import ui_engine
    from workloads.hf import load_config
    assert list(TABLE["models"]) == [m["id"] for m in ui_engine.MODELS]
    fresh = json.loads(json.dumps(step.describe(load_config(str(ROOT / "data/models/qwen3_5_2b/config.json")))))
    assert fresh == {k: TABLE["models"]["qwen3_5_2b"][k] for k in fresh}


def test_every_published_figure_has_its_source():
    rows = [r for group in step.PUBLISHED.values() for r in group] + token_step.PUBLISHED
    assert all(r["cite"] and r["quote"] and r["who"] and re.search(r"20\d\d", r["cite"]) for r in rows)


def test_mixer_speeds_shown_are_the_realistic_chips():
    """The page's 45 nm column is docs/results/arch_models/nw45_vlsr_realistic.json, made on the chip file the page opens on, not the older chip's."""
    import json
    from pathlib import Path
    d, root = step.data(), Path(__file__).resolve().parents[1]
    stored = json.loads((root / "docs/results/arch_models/nw45_vlsr_realistic.json").read_text())
    assert d["mixer_runs_made"]["chip"] == "examples/chips/nw45_vlsr_realistic.yaml" and d["mixer_runs_made"]["command"] and d["mixer_runs_made"]["date"]
    for key, row in d["mixer_runs"].items():
        assert "nw45" not in row and row["realistic"] == [round(stored["runs"][key][c]["tokens_per_s"]) for c in ("4096", "32768")]
        assert row["realistic"][0] < step.MIXER_RUNS[key]["nw45"][0]                      # one slow corner and a loader that fits
