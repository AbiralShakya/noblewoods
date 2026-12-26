"""``vlsr layer``: counts of layers written in plain PyTorch against counts worked out by hand, and against VLSR's own builder. No GPU, no weights."""
import json
import math

import pytest

torch = pytest.importorskip("torch")

from vlsr import layer_answer as la
from vlsr.cli import main
from vlsr.layer_price import counts, covered
from vlsr.layer_trace import View, build, trace

S = 32768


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


def test_gqa_makes_a_token_with_the_counts_of_the_hand(pair):
    row = pair["gqa"].count("decode", S)
    weights = 2048 * (8 * 256 + 2 * 256 * 2 + 8 * 256)                   # q, k, v, o
    assert row["weights kept"] == row["weights read"] == 2 * weights
    assert row["in products"] == 2 * weights + 2 * 2 * 8 * 256 * S       # each projection once; every head against every key, scores and values
    softmax, rotary = 5 * 8 * S, 6 * 256 // 2 * (8 + 2)                  # 5 operations a score; 4 multiplies and 2 adds for each pair of a query's or key's values
    assert row["operations"] == row["in products"] + softmax + rotary and row["shared operations"] == 0
    assert row["state kept"] == 2048 * S == row["state read"]            # 2 KV heads x 256 x (K, V) x 2 B, once though 8 heads use them
    assert row["state written"] == 2048                                  # the new token's row


def test_mla_makes_a_token_with_the_counts_of_the_hand(pair):
    row = pair["mla"].count("decode", S)
    weights = 2048 * 1408 + 1408 * 16 * (128 + 64) + 2048 * (512 + 64) + 2 * 16 * 512 * 128 + 16 * 128 * 2048
    assert row["weights read"] == 2 * (weights + 1408 + 512)             # and the two norms' scales
    assert row["in products"] == 2 * weights + 2 * 16 * (576 + 512) * S
    assert row["state read"] == row["state kept"] == 576 * 2 * S         # scores and values share the latent row: read once
    assert row["state written"] == 576 * 2


@pytest.mark.parametrize("name, ours", [
    ("gqa", {"k_proj": (1, 512, 2048, 1), "o_proj": (1, 2048, 2048, 1), "qk": (1, S, 256, 8), "pv": (1, 256, S, 8)}),
    ("mla", {"q_a_proj": (1, 1408, 2048, 1), "q_b_proj": (1, 3072, 1408, 1), "kv_a_proj": (1, 576, 2048, 1), "q_absorb": (1, 512, 128, 16), "qk": (16, S, 576, 1), "pv": (16, 512, S, 1),
             "v_absorb": (1, 128, 512, 16), "o_proj": (1, 2048, 2048, 1)})])
def test_the_builder_counts_the_same_products(pair, name, ours):
    """workloads/arch_blocks.py and builders.py, written separately from the PyTorch. GQA's k_proj and v_proj have one shape, and so do its q_proj and o_proj. (The study's GQA also has
    an output gate, which doubles its q_proj.)"""
    from test_arch_models import layer0
    theirs, _ = layer0(name)
    got = products(pair[name], "decode", 1, S)
    for op, shape in ours.items():
        assert got[shape] == theirs[op].flops * (2 if op == "k_proj" or (name, op) == ("gqa", "o_proj") else 1), op


def study(name, phase, context):
    """The mixer study's own count of one layer (tests/test_arch_models.py has its hand counts), without the norms and the feed-forward block around it."""
    from test_arch_models import layer0
    ops, _ = layer0(name, phase, context)
    return {n: o for n, o in ops.items() if not any(w in n for w in ("mlp", "input_norm", "post_attn", "residual"))}


def bytes_of(ops, cls, way):
    return sum(getattr(a, f"{way}_bytes") for o in ops.values() for a in o.accesses if a.tensor.cls == cls)


def test_gated_deltanet_makes_a_token_with_the_counts_of_the_study():
    row, theirs = la.Layer(*la.load("gdn", 2048, {}), 2048).count("decode", 4096), study("gdn", "decode", 4096)
    cells, values = 11 * 128 * 128, 11 * 128
    assert row["weights kept"] == row["weights read"] == bytes_of(theirs, "weight", "read") == 28960044
    # Decay, S^T k, the outer product and its addition, S^T q: 1 + 2 + 2 + 2 operations a cell. By hand and in both counts.
    assert sum(o.flops for n, o in theirs.items() if n == "state_fused") == pytest.approx(7 * cells, rel=0.02)
    # Ours is 5,665 operations more, 0.02%: the conversions between BF16 and FP32, which the study leaves out (6 of 1,408 values and 2 of 11), 11 additions of the norm's epsilon,
    # less the study's second scaling of q and k (3 multiplies a value where F.normalize has a square and a division).
    assert row["operations"] - sum(o.flops for o in theirs.values()) == (6 * values + 2 * 11) + 11 - 2 * values == 5665
    assert row["shared operations"] == 2 * 11                            # the exponential and the sign of a weight, for all users together
    state, columns = 4 * cells, 2 * 3 * values                           # an FP32 state, and a BF16 row of the convolution's inputs
    assert row["state kept"] == row["state written"] == state + 4 * columns == bytes_of(theirs, "recurrent_state", "write")
    assert row["state read"] == state + 3 * columns == bytes_of(theirs, "recurrent_state", "read") - columns          # the oldest of the 4 rows is dropped unread


def test_mamba2_makes_a_token_with_the_counts_of_the_study():
    row, theirs = la.Layer(*la.load("mamba2", 2048, {}), 2048).count("decode", 4096), study("mamba2", "decode", 4096)
    inner = 36 * 64
    cells = inner * 128
    assert row["weights kept"] == row["weights read"] == bytes_of(theirs, "weight", "read") == 29538008
    assert theirs["ssm_update"].flops == 5 * cells + 3 * inner           # decay, input times B, the addition, S C at 2; the step size, D x and its addition
    # Ours is 9,545 more, 0.03%: conversions (4 of 2,304 values, B and C, 2 of 36) and one epsilon.
    assert row["operations"] - sum(o.flops for o in theirs.values()) == 4 * inner + 2 * 128 + 2 * 36 + 1 == 9545
    assert row["shared operations"] == 2 * 36
    state, columns = 4 * cells, 2 * (inner + 256)
    assert row["state kept"] == row["state written"] == state + 4 * columns == bytes_of(theirs, "recurrent_state", "write")
    assert row["state read"] == state + 3 * columns == bytes_of(theirs, "recurrent_state", "read") - columns


@pytest.mark.parametrize("name, core, loop, chunk", [
    # By hand, operations a token in the recurrence. The chunk kernels: Gated DeltaNet in chunks of 64, products K K^T and Q K^T, a triangular solve, two reads of the state, one inside the
    # chunk, one update. Mamba-2 in chunks of 128: B C^T for the layer, its product with x, the state of the chunk and its readout, and element work on both.
    ("gdn", "chunk_", 7 * 11 * 128 * 128, 11 * (4 * 64 * 128 + 63 * 256 + 2 * 64 * 128 + 6 * 128 * 128 + 3 * 64)),
    ("mamba2", "ssm_chunk", 5 * 36 * 64 * 128, 2 * 128 * 128 + 36 * 2 * 64 * (128 + 128 + 128) + 36 * 3 * 129 / 2 + 36 * (1 + 2 * 64 * 128) / 128 + 36 * (1 + 4 * 64))])
def test_the_forward_pass_of_the_study_is_a_chunk_kernel_and_ours_the_loop(name, core, loop, chunk):
    n = 4096
    row, theirs = la.Layer(*la.load(name, 2048, {}), 2048).count("train_fwd", n), study(name, "prefill", n)
    kernel = sum(o.flops for k, o in theirs.items() if k.startswith(core))
    assert kernel == pytest.approx(n * chunk, rel=1e-9) and kernel > n * loop
    around = sum(o.flops for o in theirs.values()) - kernel
    assert row["operations"] == pytest.approx(around + n * loop, rel=2e-3)                     # and the 0.02 to 0.1% of the tests above


def test_passes_over_many_tokens(pair):
    n = 1024
    row = pair["gqa"].count("train_fwd", n)
    weights, attention = 2048 * 2048 * 2 + 2048 * 512 * 2, 2 * 2 * 8 * 256 * n * (n + 1) / 2                 # causal: query i sees i keys
    assert row["in products"] == 2 * weights * n + attention
    back = pair["gqa"].count("train_bwd", n)
    assert back["in products"] == 2 * 2 * weights * n + 2.5 * attention  # each projection twice, for x and for W; attention's scores again and four gradient products
    assert back["weights read"] == back["gradients written"] == 2 * weights
    mla = pair["mla"].count("train_fwd", n)
    up = 1408 * 16 * 192 + 2048 * (1408 + 576 + 2048) + 2 * 512 * 16 * 128
    assert mla["in products"] == 2 * up * n + 2 * 16 * (192 + 128) * n * (n + 1) / 2                          # keys and values expanded for each head
    assert pair["mla"].count("train_bwd", n)["gradients written"] == mla["weights kept"]


def test_gqa_and_mla_cross_at_17_operations_a_byte():
    """By hand: 16 heads x (576 + 512) x 2 = 34,816 operations over GQA's 2,048 bytes is 17.0. The softmax adds 5 operations a head and key: 17.04."""
    found = la.answer("mla", tokens=256)
    per = found["per_token_of_context"]
    assert (per["a"]["bytes"], per["b"]["bytes"]) == (1152, 2048) and per["b"]["operations"] == 8192 + 40
    assert per["same_at"] == pytest.approx((34816 + 16 * 5) / 2048) and round(per["same_at"]) == 17 and per["wins_above"] == "a"
    assert [c["decode"] for c in found["chips"]] == [("b" if c["operations_a_byte"] < 17 else "a") for c in found["chips"]]
    # On a GPU both wait for bytes: 1,152 (S + 1) + 29.4 MB / 16 = 2,048 (S + 1) + 21.0 MB / 16, the 1 being the row written. S = 584.4, so MLA wins from 585.
    a100 = next(c for c in found["chips"] if "A100" in c["chip"])
    assert a100["context"] == [(256, "b"), (585, "a")]
    assert (29363968 - 20971520) / 16 / (2048 - 1152) - 1 == pytest.approx(584.4, abs=0.1)
    said = la.text(found)
    assert "MLA wins on a chip with more than 17.0 operations a byte" in said and "Counted, not timed" in said and "Times on" not in said and len(said.splitlines()) <= 42


def test_two_limits():
    assert la.crossover((4, 1), (1, 2)) == (2, "a") and la.crossover((1, 2), (4, 1)) == (2, "b")
    assert la.crossover((1, 1), (2, 2)) == (None, "a") and la.crossover((1, 1), (1, 1)) == (None, None)
    assert [la.winner((4, 1), (1, 2), r) for r in (1.9, 2, 2.1)] == ["b", None, "a"]
    assert la._turns(lambda n: "a" if 37 <= n < 300 else "b", [1, 16, 64, 256, 1024]) == [(1, "b"), (37, "a"), (300, "b")]


def test_a_byte_that_two_slices_share_counts_once():
    whole, part = View(0, (4, 10), (10, 1)), View(0, (4, 6), (10, 1))
    assert covered([whole, part, part]) == 40 and covered([part, View(6, (4, 4), (10, 1))]) == 40 and covered([part, View(3, (4, 5), (10, 1))]) == 32
    assert covered([View(0, (4, 8, 10), (10, 0, 1))]) == 40              # heads that share a row


def test_the_chips_are_those_of_our_files():
    from vlsr.ideas.memory import hardware
    from vlsr.spec import hardware_from_dict
    files = {"A100": "nvidia_a100_sxm4_80gb", "v5p": "google_tpu_v5p", "MI300X": "amd_mi300x", "B200": "nvidia_b200", "H100": "nvidia_h100_sxm", "v6e": "google_tpu_v6e"}
    for word, file in files.items():
        chip = next(c for c in la.CHIPS if word in c.name)
        hw = hardware_from_dict(hardware({"extends": file}))
        unit = next(u for u in hw.compute if "bf16" in (u.macs_per_pe_per_cycle or u.macs_per_s))
        assert 2 * unit.peak_macs_per_s("bf16") == pytest.approx(chip.flops, rel=1e-3), file
        assert max(hw.memory, key=lambda m: m.capacity_bytes).bandwidth_bytes_per_s == pytest.approx(chip.bytes, rel=1e-3), file


def test_our_own_chip_s_two_numbers(monkeypatch):
    """Asked of the engine while it prices a step: the arrays do BF16 at half their INT8 rate, and the bus that all of HBM's bytes cross is slower than the HBM."""
    from vlsr import bundled
    from vlsr.export import capture
    from vlsr.spec import ComputeUnit
    seen, rate = {}, ComputeUnit.peak_macs_per_s
    monkeypatch.setattr(ComputeUnit, "peak_macs_per_s", lambda self, fmt: seen.setdefault((self.name, fmt), rate(self, fmt)))
    report, _ = capture(bundled.model("smollm2_135m"), bundled.chip("nw45_vlsr_realistic"), phase="decode", batch=1, context=16)
    paths = {b["name"]: b for b in report["boundaries"]}
    bus, hbm = paths["logic_controller_to_bank"], paths["hbm"]
    chip = next(c for c in la.CHIPS if "45 nm" in c.name)
    assert bus["bytes_per_step"] == hbm["bytes_per_step"] and bus["bandwidth_bytes_per_s"] < hbm["bandwidth_bytes_per_s"]
    assert (chip.flops, chip.bytes) == (pytest.approx(2 * seen["mxu", "bf16"], rel=1e-3), pytest.approx(bus["bandwidth_bytes_per_s"], rel=1e-3))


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
    odd = build(layer(lambda self, x: torch.special.i0e(self.a(x))))
    t = trace(odd, 64, 1, 8)
    assert dict(t.unknown) == {"special_i0e": 1}
    told = trace(odd, 64, 1, 8, given={"special_i0e": 12})
    assert not told.unknown and counts(told)["operations"] == counts(t)["operations"] + 12 * 64 * 8
    assert not trace(build(layer(lambda self, x: torch.tanh(self.a(x)))), 64, 1, 8).unknown


def test_a_transform_and_complex_numbers():
    """A long convolution: two real transforms of 16 values of 64 channels, a complex product and one transform back, 2.5 n log2 n each and 6 for a complex product."""
    def forward(self, x):
        f = torch.fft.rfft(x.float(), n=16, dim=1)
        return torch.fft.irfft(f * f, n=16, dim=1)[:, :8].to(x.dtype)
    t = trace(build(layer(forward)), 64, 1, 8)
    assert not t.unknown
    casts = 2 * 8 * 64
    assert counts(t)["operations"] == 2 * 2.5 * 16 * 64 * math.log2(16) + 6 * 9 * 64 + casts


def test_a_new_state_and_a_copied_cache():
    """A step may return its state. A cache made anew by torch.cat is written whole for every token."""
    state = lambda self, batch, context: torch.empty(batch, context - 1, 64)

    def step(self, x, kept):
        kept = torch.cat((kept, x), 1)
        return self.a(kept).sum(1, keepdim=True), kept
    row = counts(trace(build(layer(None, state=state, step=step)), 64, 1, 1, context=100))
    assert row["state read"] == 99 * 64 * 4 and row["state written"] == 100 * 64 * 4          # the test's cache is fp32


MINE = '''
import torch
from torch import nn
from beside import gate

class Cells(nn.Module):
    """A recurrence with four decaying cells a channel, one token after another."""
    def __init__(self, d_model, cells=4):
        super().__init__()
        self.cells, self.a, self.o = cells, nn.Linear(d_model, d_model, bias=False), nn.Linear(d_model, d_model, bias=False)
        self.decay = nn.Parameter(torch.zeros(d_model, cells))
    def cell(self, u, s):
        s = torch.sigmoid(self.decay) * s + u[..., None]
        return gate(s.sum(-1)), s
    def forward(self, x):
        u, s, ys = self.a(x), x.new_zeros(x.shape[0], x.shape[2], self.cells), []
        for t in range(x.shape[1]):
            y, s = self.cell(u[:, t], s)
            ys.append(y)
        return self.o(torch.stack(ys, 1))
    def state(self, batch, context):
        return torch.zeros(batch, self.a.in_features, self.cells, dtype=self.decay.dtype)
    def step(self, x, s):
        y, s = self.cell(self.a(x[:, 0]), s)
        return self.o(y)[:, None], s

class Shapes(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.b = nn.Linear(width, width // 2), nn.Linear(width, width)
    def forward(self, x):
        return self.b(self.a(x))

class Looks(Shapes):
    def forward(self, x):
        return x / 2 if x.max() > 1 else x

class Forgets(Shapes):
    def forward(self, x):
        return self.b(x)
    def state(self, batch, context):
        return torch.zeros(batch, self.b.in_features, dtype=self.b.weight.dtype)
    def step(self, x, s):
        return (self.b(x[:, 0]) + s)[:, None]

class Narrow(Shapes):
    def __init__(self, width, heads):
        super().__init__(width)
    def forward(self, x):
        return self.a(x)
'''


@pytest.fixture
def mine(tmp_path):
    (tmp_path / "mine.py").write_text(MINE)
    (tmp_path / "beside.py").write_text("import torch\ndef gate(x):\n    return torch.special.i0e(x)\n")
    return str(tmp_path / "mine.py")


def test_a_loop_over_tokens_is_carried_on_exactly(mine):
    cells = la.Layer(*la.load(f"{mine}:Cells", 64, {}), 64)
    for step in ("train_fwd", "train_bwd"):
        direct = cells._count(step, 136)
        assert cells.count(step, 136) == pytest.approx(direct, rel=1e-12) and direct["calls"] > 136 * 5
    assert cells.loops["train_fwd"] == 5
    row = cells.count("decode", 1024)
    assert row["shared operations"] == 3 * 64 * 4                        # the sigmoid of a weight, once for all the users
    assert row["state read"] == row["state written"] == row["state kept"] == 64 * 4 * 2
    assert row["operations"] == 2 * 2 * 64 * 64 + 2 * 64 * 4 + 64 * 4    # two projections, the cells, their sum


@pytest.mark.parametrize("args, says", [
    (["Shapes"], ("same reduction dim", "mine.py:", "return self.b(self.a(x))")), (["Looks"], ("looks at a value", "if x.max() > 1")), (["Narrow"], ("needs heads: add --set heads=VALUE",)),
    (["Narrow", "--set", "heads=2"], ("forward returns a tensor of [1, 16, 1024], where x was [1, 16, 2048]",)), (["Nope"], ("has no Nope; it has Cells, Shapes",)),
    (["Shapes", "--set", "heds=2"], ("takes no heds; it takes width",)), (["Shapes", "--op", "x"], ("give CALL=N",))])
def test_a_mistake_is_said_with_its_line(mine, capsys, args, says):
    assert main(["layer", f"{mine}:{args[0]}", *args[1:]]) == 2
    err = capsys.readouterr().err
    assert all(s in err for s in says) and len(err.strip().splitlines()) <= 2


def test_mistakes_that_pytorch_lets_pass(mine, capsys):
    assert main(["layer", f"{mine}:Forgets", "--tokens", "64", "--context", "1024"]) == 0
    said = " ".join(capsys.readouterr().out.split())
    assert "forward never uses a.weight, a.bias" in said and "step writes nothing into its state" in said


def test_what_is_not_counted_is_on_the_screen(mine, capsys):
    assert main(["layer", f"{mine}:Cells", "--tokens", "64", "--context", "1024"]) == 0
    said = capsys.readouterr().out
    assert "NOT COUNTED: special_i0e in Cells (mine.py:14)" in said and "--op special_i0e=N" in said and "if what is not counted is small" in said
    assert main(["layer", f"{mine}:Cells", "--tokens", "64", "--context", "1024", "--op", "special_i0e=12", "--op", "sgn=1", "--op", "special_i1e=12", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["not_counted"] == {}


def test_without_pytorch_it_says_how_to_get_it(monkeypatch, capsys):
    import sys
    monkeypatch.setitem(sys.modules, "torch", None)
    assert main(["layer", "mla"]) == 2 and "pip install torch" in capsys.readouterr().err


def test_times_only_when_asked_and_marked_rough(capsys):
    assert main(["layer", "mla", "--time", "--tokens", "256"]) == 0
    said = " ".join(capsys.readouterr().out.split())
    assert "ROUGH, do not choose a layer on these" in said and "1.6 to 2 times too fast" in said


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


def test_the_softmax_kernel_against_published_timings():
    """docs/results/layer_attention_miss.md. LLMCompass's A100, less the 13.1 us of its smallest call. The kernel is counted from PyTorch's source and fitted to nothing."""
    from vlsr.ir import Access, Op, Tensor
    from vlsr.layer_time import run
    launch = 16.9
    for length, measured in ((1024, 14.3), (2048, 37.0), (4096, 68.9), (8192, 141.9), (16384, 264.2)):
        n = 4096.0 * length
        op = Op("a.softmax", "vector", "train_fwd", 5 * n, "fp32", (Access(Tensor("heap", "activation", 4 * n, "fp16", shared_across_batch=False), 2 * n, 2 * n),), m=4096, n=length, vector_ops={"exp": n})
        assert 0.65 < (run([op], "train_fwd", 1) * 1e6 - launch) / measured < 1.25, length


def test_nothing_else_moves():
    """Counting and timing a layer leaves the engine as it was."""
    from vlsr.ideas import operation, price
    from vlsr.layer_time import seconds
    one = lambda: price("nvidia_a100_sxm4_80gb", [operation("gemm", m=2048, n=2048, k=2048)]).time_s
    before = one()
    seconds(la.Layer(*la.load("mla", 2048, {}), 2048), "decode", 16, 4096)
    assert one() == before
