"""``vlsr layer``: counts of layers written in plain PyTorch against counts worked out by hand, and against VLSR's own builder. No GPU, no weights."""
import json

import pytest

torch = pytest.importorskip("torch")

from vlsr import layer_answer as la
from vlsr.cli import main
from vlsr.layer_price import counts, groups
from vlsr.layer_trace import LayerError, build, trace

S, B = 32768, 16


@pytest.fixture(scope="module")
def pair():
    return {n: la.Layer(*la.load(n, 2048, {}), 2048) for n in ("gqa", "mla")}


def products(layer, step, batch, length):
    """{(m, n, k, count): FLOP} summed over the products of a step."""
    out = {}
    for k in layer.trace(step, batch, length).kernels:
        for p in k.products:
            out[p[:4]] = out.get(p[:4], 0) + p[4]
    return out


def test_gqa_decodes_with_the_counts_of_the_hand(pair):
    row = pair["gqa"].at("decode", B, S, time=False)
    weights = 2048 * (8 * 256 + 2 * 256 * 2 + 8 * 256)                   # q, k, v, o
    assert row["weights kept"] == row["weights read"] == 2 * weights
    assert row["products"] == B * (2 * weights + 2 * 2 * 8 * 256 * S)    # each projection once; every head against every key, scores and values
    assert row["state kept"] == B * 2048 * S == row["state read"]        # 2 KV heads x 256 x (K, V) x 2 B, once though 8 heads use them
    assert row["state written"] == B * 2048                              # the new token's row


def test_mla_decodes_with_the_counts_of_the_hand(pair):
    row = pair["mla"].at("decode", B, S, time=False)
    weights = 2048 * 1408 + 1408 * 16 * (128 + 64) + 2048 * (512 + 64) + 2 * 16 * 512 * 128 + 16 * 128 * 2048
    assert row["weights read"] == 2 * (weights + 1408 + 512)             # and the two norms' scales
    assert row["products"] == B * (2 * weights + 2 * 16 * (576 + 512) * S)
    assert row["state read"] == row["state kept"] == B * 576 * 2 * S     # scores and values share the latent row: read once
    assert row["state written"] == B * 576 * 2


@pytest.mark.parametrize("name, ours", [
    ("gqa", {"k_proj": (1, 512, 2048, 1), "o_proj": (1, 2048, 2048, 1), "qk": (1, S, 256, 8), "pv": (1, 256, S, 8)}),
    ("mla", {"q_a_proj": (1, 1408, 2048, 1), "q_b_proj": (1, 3072, 1408, 1), "kv_a_proj": (1, 576, 2048, 1), "q_absorb": (1, 512, 128, 16), "qk": (16, S, 576, 1), "pv": (16, 512, S, 1),
             "v_absorb": (1, 128, 512, 16), "o_proj": (1, 2048, 2048, 1)})])
def test_the_builder_counts_the_same_products(pair, name, ours):
    """workloads/arch_blocks.py and builders.py, written separately from the PyTorch. GQA's k_proj and v_proj have one shape. The study's GQA also has an output gate, so its q_proj is
    left out here."""
    from test_arch_models import layer0
    theirs, _ = layer0(name)
    got = products(pair[name], "decode", 1, S)
    for op, shape in ours.items():
        assert got[shape] == theirs[op].flops * (2 if op == "k_proj" or (name, op) == ("gqa", "o_proj") else 1), op


def test_passes_over_many_tokens(pair):
    n = 1024
    row = pair["gqa"].at("train_fwd", 1, n, time=False)
    weights, attention = 2048 * 2048 * 2 + 2048 * 512 * 2, 2 * 2 * 8 * 256 * n * (n + 1) / 2                 # causal: query i sees i keys
    assert row["products"] == 2 * weights * n + attention
    back = pair["gqa"].at("train_bwd", 1, n, time=False)
    assert back["products"] == 2 * 2 * weights * n + 2.5 * attention     # each projection twice, for x and for W; attention's scores again and four gradient products
    assert back["weights written"] == 2 * weights
    mla = pair["mla"].at("train_fwd", 1, n, time=False)
    up = 1408 * 16 * 192 + 2048 * (1408 + 576 + 2048) + 2 * 512 * 16 * 128
    assert mla["products"] == 2 * up * n + 2 * 16 * (192 + 128) * n * (n + 1) / 2                             # keys and values expanded for each head
    assert pair["mla"].at("train_bwd", 1, n, time=False)["weights written"] == mla["weights kept"]


def test_gqa_and_mla_cross_at_17_operations_a_byte(pair):
    """By hand: 16 heads x (576 + 512) x 2 = 34,816 operations over GQA's 2,048 bytes is 17.0. The softmax adds 5 operations a head and key: 17.04."""
    a, b = (la.growth(pair[n], B, S) for n in ("mla", "gqa"))
    assert (a["bytes"], b["bytes"]) == (1152, 2048)
    level, above = la.crossover(a, b)
    assert level == pytest.approx((34816 + 16 * 5) / 2048) and round(level) == 17 and above == "a"
    assert la.crossover(b, a) == (level, "b")
    assert la.crossover(b, {"operations": 1e9, "bytes": 1e9}) == (None, "a")


def test_one_kernel_between_two_products_with_weights(pair):
    launched = [sorted({k.name for k in g}) for g in groups(pair["gqa"].trace("decode", 1, 64), "forward")]
    assert [g for g in launched if g != ["product"]] == [["add", "attention", "cat", "copy", "mul", "sub"]] and len(launched) == 5


def layer(forward, **extra):
    class Made(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(64, 64, bias=False)
    Made.forward = forward
    for k, v in extra.items():
        setattr(Made, k, v)
    return Made


def test_an_operation_without_a_count_is_named():
    t = trace(build(layer(lambda self, x: torch.special.i0e(self.a(x)))), 64, 1, 8)
    assert dict(t.unknown) == {"aten::special_i0e": 1} and counts(t)["values written"] == 2 * 64 * 8 * 2       # its bytes are there
    assert not trace(build(layer(lambda self, x: torch.tanh(self.a(x)))), 64, 1, 8).unknown


def test_a_cache_that_is_copied_is_charged_for_the_copy():
    """torch.cat makes a new cache for every token. Writing into the old one moves one row."""
    state = lambda self, batch, context: torch.empty(batch, context - 1, 64)
    step = lambda self, x, kept: self.a(torch.cat((kept, x), 1)).sum(1)
    row = counts(trace(build(layer(None, state=state, step=step)), 64, 1, 1, context=100))
    assert row["state read"] == 99 * 64 * 4 and row["values written"] >= 100 * 64 * 4


def test_the_command(capsys, tmp_path):
    f = tmp_path / "mine.py"
    f.write_text("import torch\nclass Mine(torch.nn.Module):\n    def __init__(self, width):\n        super().__init__()\n        self.a = torch.nn.Linear(width, width)\n"
                 "    def forward(self, x):\n        return torch.special.i0e(self.a(x))\n")
    assert main(["layer", f"{f}:Mine", "--tokens", "512"]) == 0
    said = capsys.readouterr().out
    assert "NOT COUNTED in Mine: aten::special_i0e" in said and "Mine has no state(batch, context)" in said and "operations missing from the count" in said
    assert main(["layer", f"{f}:Nope"]) == 2 and "no class or function Nope" in capsys.readouterr().err
    assert main(["layer", "mla", "--set", "latnt=3"]) == 2 and "takes no latnt" in capsys.readouterr().err


def test_the_answer_for_mla_against_gqa(capsys):
    assert main(["layer", "mla", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["steps"]["decode"]["speed"] > 1 > found["steps"]["train_fwd"]["speed"]          # fewer bytes win where memory is the limit, more operations lose where it is not
    assert 150 < found["balance"] < 156                                                          # 312 TFLOP/s over 2.04 TB/s
    said = la.text(found)
    assert "MLA wins above 17 FLOP a byte" in said and len(said.splitlines()) <= 40


def test_nothing_else_moves():
    """Pricing a layer leaves the engine as it was."""
    from vlsr.ideas import operation, price
    one = lambda: price("nvidia_a100_sxm4_80gb", [operation("gemm", m=2048, n=2048, k=2048)]).time_s
    before = one()
    la.Layer(*la.load("mla", 2048, {}), 2048).at("decode", 16, 4096)
    assert one() == before and "open_core" not in __import__("vlsr.spec", fromlist=["x"]).load_hardware(la.CHIP).fusion.patterns


@pytest.mark.parametrize("name", ["gqa", "mla"])
@pytest.mark.parametrize("step", ["decode", "train_fwd", "train_bwd"])
def test_putting_calls_in_one_kernel_loses_no_operation(pair, name, step):
    t = pair[name].trace(step, 1, 256)
    for phase in {"decode": ("forward",), "train_fwd": ("forward",), "train_bwd": ("forward", "backward")}[step]:
        assert counts(t, phase)["operations"] == counts(t, phase, eager=True)["operations"] == sum(k.operations for k in t.kernels if k.phase == phase)


def test_eager_launches_every_call(pair):
    slow = la.Layer(*la.load("gqa", 2048, {}), 2048, eager=True)
    x, y = slow.at("train_fwd", 1, 1024), pair["gqa"].at("train_fwd", 1, 1024)
    assert x["products"] == y["products"] and x["kernels"] == 20 and y["kernels"] == 5 and x["time_s"] > y["time_s"] and x["bytes"] > y["bytes"]


def test_the_blind_predictions_are_what_the_page_says():
    """docs/predictions/layer_ssm_bench.md. Committed before the measurements were opened: predictions.json does not change."""
    import importlib.util
    import statistics
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("score", Path(__file__).resolve().parents[1] / "repro/layer_blind/score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    off = {m: [max(r[-1], 1 / r[-1]) for r in rows] for m, rows in module.table().items()}
    assert {m: (round(statistics.median(v), 2), round(max(v), 2)) for m, v in off.items()} == {"ssm_recurrent": (1.12, 1.18), "ssm_scan": (1.01, 1.33), "attention": (1.79, 1.99)}
