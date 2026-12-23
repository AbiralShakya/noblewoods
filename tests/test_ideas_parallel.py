"""One step on many chips (vlsr/ideas/schedule.py, vlsr/ideas/parallel.py): exact counts by hand, the builder's own answer where it has one, and errors that say what is wrong."""
import math
import random

import pytest

from vlsr import bundled, cli_input
from vlsr.ideas import Idea, compare, each, touch
from vlsr.ideas.library.parallel_context import METHODS, all_gather, all_to_all, long, point_to_point, ring, short
from vlsr.ideas.library.parallel_heads_in_node import heads_in_node
from vlsr.ideas.library.parallel_mirrored import mirrored_ring
from vlsr.ideas.library.parallel_travelling_queries import travelling_queries
from vlsr.ideas.parallel import communicate, split
from vlsr.ideas.schedule import Attend, Attention, Cluster, Phase, Schedule, Send, Wire, _meet
from vlsr.ir import CallShape, Precision, Scenario

P, S = 4, 4096
N = S // P
QWEN = cli_input.check_model(bundled.model("qwen3_0p6b"))              # 28 layers, 16 query and 8 key-value heads of 128, width 1,024
BOARD = "examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml"
striped = lambda layer, machine: ring(layer, machine, striped=True)
CONTEXT = {"all-gather": all_gather, "ring": ring, "striped ring": striped, "mirrored ring": mirrored_ring, "all-to-all": all_to_all, "heads in node": heads_in_node, "point-to-point": point_to_point,
           "travelling queries": travelling_queries}


def step(phase="train_fwd", tokens=S, batch=1, call=None):
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import load_config
    options = BuildOptions(hybrid_training=True, gdn_chunk_size=64) if phase.startswith("train") else BuildOptions()
    return build_workload(load_config(QWEN), Scenario(phase, batch, tokens, Precision(*["bf16"] * 4), optimizer="adamw" if phase.startswith("train") else None, call=call), options)


def attention(workload):
    return [op for op in workload.ops if op.kind == "matmul" and "attention" in (op.fusion_group or "")]


# ---------------------------------------------------------------- schedules

def test_a_schedule_counts_the_same_as_a_formula():
    layer, machine = Attention(S, 16, 8, 128), Cluster(1, P, link=Wire(1e9))
    last = [w for p in ring(layer, machine).phases for w in p.work if w.rank == P - 1]
    assert sum(layer.pairs(w.queries, w.keys) for w in last) == N * N * (P - 1) + N * (N + 1) // 2
    last = [w for p in striped(layer, machine).phases for w in p.work if w.rank == P - 1]
    assert sum(layer.pairs(w.queries, w.keys) for w in last) == S * (N + 1) // 2
    for name, method in CONTEXT.items():                               # whoever computes them, the visible pairs are S (S + 1) / 2 for each head
        plan = method(layer, machine).check()
        done = sum(layer.pairs(w.queries, w.keys) * (len(w.heads) if w.heads else 16) for p in plan.phases for w in p.work)
        assert done == 16 * S * (S + 1) // 2, name


def test_all_pairs_of_a_window_and_the_bytes_that_cross():
    n, W = 64, 128
    layer, machine = Attention(16 * n, 16, 8, 128, window=W), Cluster(2, 8, link=Wire(9.0), nic=Wire(1.0))
    block = 2 * 8 * 128 * 2 * n                                        # keys and values, 8 heads of 128, 2 bytes
    pairs = sum(min(q, W) + 1 for q in range(16 * n))
    for name in ("ring", "all-gather", "point-to-point", "short", "long", "all-to-all"):
        plan = METHODS[name](layer, machine).check()
        assert sum(layer.pairs(w.queries, w.keys) * (len(w.heads) if w.heads else 16) for p in plan.phases for w in p.work) == 16 * pairs, name
        plan.backward().check(), plan.backward(reuse=False).check()
    # Node 1's first two GPUs read GPUs 6 and 7 between them: three blocks sent point to point, of which one is a second copy.
    assert point_to_point(layer, machine).crossings(machine) == {"bytes": 3 * block, "sent_again_to_the_same_node": block}
    assert short(layer, machine).crossings(machine) == {"bytes": 2 * block, "sent_again_to_the_same_node": 0.0}
    assert long(layer, machine).crossings(machine) == {"bytes": 2 * block, "sent_again_to_the_same_node": 0.0}
    assert max(short(layer, machine).loads(machine, short(layer, machine).phases[1])[("nic", i, "out")] for i in range(8)) == 2 * block / 8


def test_the_backward_pass_moves_every_byte_the_other_way():
    layer, machine = Attention(16 * 64, 16, 8, 128, window=128), Cluster(2, 8, link=Wire(9.0), nic=Wire(1.0))
    turn = {"out": "in", "in": "out"}
    for name in ("all-gather", "point-to-point", "short", "long", "all-to-all"):
        plan = METHODS[name](layer, machine)
        back = plan.backward()
        for p, q in zip(plan.phases, reversed(back.phases)):
            there, home = plan.loads(machine, p), back.loads(machine, q)
            assert sum(there.values()) == sum(home.values())
            # A cross-rail hop goes through the helper on the sender's side, so only its ports may differ.
            if name != "point-to-point":
                assert {(kind, chip, turn[way]): b for (kind, chip, way), b in there.items()} == home, name


def test_the_roofline_of_the_sliding_window_article():
    """learningmachine.ai/blog/cross-node-context-parallelism, Figure 8, 64 GPUs. Where ours differs, the hand count that says why."""
    peak = Cluster(8, 8, link=Wire(450e9), nic=Wire(50e9))
    at = lambda name, w: METHODS[name](Attention(64 * 8192, 64, 8, 128, window=w), peak).intensity(peak)
    for name, w, value in (("point-to-point", 8192, 65536), ("point-to-point", 131072, 65536), ("all-gather", 8192, 9362), ("all-gather", 32768, 37449), ("long", 8192, 58982), ("long", 32768, 181484),
                           ("short", 8192, 205156)):
        assert at(name, w) == pytest.approx(value, rel=3e-4), (name, w)
    # Two of a rank's sixteen blocks arrive on its own rail, so fourteen cross its link, not sixteen.
    assert at("long", 131072) == pytest.approx(65536 * 16 / (2 + 14 / 9), rel=3e-4)
    # An all-to-all rank computes the start of the sequence too, where the window is not full yet.
    assert at("all-to-all", 131072) == pytest.approx(65536 * 16 / 14 * (1 - 131072 / (2 * 524288)), rel=3e-4)


def test_when_short_beats_long():
    """By hand, for a window of u < 8 blocks and a link r times as fast as a card: Short takes 7/8r + max(u/8, u/r) + 7u/8r of a block's time on a card and Long 1 + u/r, so for r up to 8
    Short is faster while u < 8r/7 - 1, and past that always."""
    for r in (1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 9.0, 30.0):
        machine = Cluster(4, 8, link=Wire(r), nic=Wire(1.0))
        block = 2 * 8 * 128 * 2 * 64
        wire = lambda method, u: sum(p.wire_s for p in method(Attention(32 * 64, 16, 8, 128, window=u * 64), machine).cost(machine, math.inf).phases) / block
        for u in range(1, 8):
            assert (wire(short, u) < wire(long, u)) == (u < 8 * r / 7 - 1), (r, u)
            assert wire(long, u) == pytest.approx(1 + u / r)


def test_memory_is_what_is_held_at_once():
    layer, machine = Attention(S, 16, 8, 128), Cluster(1, P, link=Wire(1e9))
    block = layer.size("kv", N)
    assert max(all_gather(layer, machine).memory()) == (P - 1) * block
    assert max(ring(layer, machine).memory()) == 2 * block             # the block in use and the one arriving, however many ranks
    assert max(ring(Attention(2 * S, 16, 8, 128), Cluster(1, 2 * P, link=Wire(1e9))).memory()) == 2 * block


def _plan(phases, owners=None, **k):
    return Schedule("mine", Attention(4 * 16, 4, 4, 8, **k), owners or [range(16 * r, 16 * r + 16) for r in range(4)], phases)


def test_a_wrong_schedule_says_what_is_wrong():
    own = [range(16 * r, 16 * r + 16) for r in range(4)]
    fetch = [Send(a, b, "kv", own[a]) for b in range(4) for a in range(b)]
    work = [Attend(r, own[r], range(0, 16 * r + 16)) for r in range(4)]
    _plan([Phase("fetch", fetch), Phase("attend", work=work)]).check()
    with pytest.raises(ValueError, match="rank 3 reads kv of token 0, which has not arrived"):
        _plan([Phase("fetch", [s for s in fetch if (s.src, s.dst) != (0, 3)]), Phase("attend", work=work)]).check()
    with pytest.raises(ValueError, match="has not arrived"):          # in the same phase is not yet
        _plan([Phase("both", fetch, work)]).check()
    with pytest.raises(ValueError, match="already holds"):
        _plan([Phase("fetch", [*fetch, fetch[0]]), Phase("attend", work=work)]).check()
    with pytest.raises(ValueError, match="sender does not hold it"):
        _plan([Phase("fetch", [*fetch[:-1], Send(1, 3, "kv", own[2])]), Phase("attend", work=work)]).check()
    with pytest.raises(ValueError, match="meet key 0 0 times"):
        _plan([Phase("fetch", fetch), Phase("attend", work=[*work[:3], Attend(3, own[3], range(16, 64))])]).check()
    with pytest.raises(ValueError, match="meet key 0 2 times"):
        _plan([Phase("fetch", fetch), Phase("attend", work=[*work, Attend(3, own[3], range(0, 16))])]).check()
    with pytest.raises(ValueError, match="query 48 is computed by 0"):
        _plan([Phase("fetch", fetch), Phase("attend", work=work[:3])]).check()
    with pytest.raises(ValueError, match="token 63 has 0 owners"):
        _plan([], owners=[*own[:3], range(48, 63)]).check()
    other = [Attend(0, own[3], range(0, 64), range(0, 4))]            # rank 0 computes rank 3's outputs and keeps them
    with pytest.raises(ValueError, match="rank 3 owns out of token 48 and never receives the part rank 0"):
        _plan([Phase("fetch", [Send(3, 0, "q", own[3]), *[Send(a, 0, "kv", own[a]) for a in (1, 2, 3)], *[s for s in fetch if s.dst in (1, 2)]]), Phase("attend", work=[*work[:3], *other])]).check()
    machine = Cluster(2, 2, link=Wire(9.0), nic=Wire(1.0))
    with pytest.raises(ValueError, match="different rails"):
        machine.route(Send(0, 3, "kv", own[0], over="rail"))
    with pytest.raises(ValueError, match="no link joins them"):
        machine.route(Send(0, 3, "kv", own[0], over="link"))


def test_sets_of_tokens_with_strides_meet_only_where_they_do():
    random.seed(0)
    for _ in range(3000):
        a, b = (range(random.randrange(40), random.randrange(90), random.randrange(1, 9)) for _ in "ab")
        assert _meet(a, b) == bool(set(a) & set(b)), (a, b)


# ---------------------------------------------------------------- the split step

def test_one_chip_is_the_step_itself():
    s = step()
    assert split(s) is s


def test_the_last_rank_is_the_builders_own_cached_prefill():
    """The builder can process the last N tokens of a prompt whose first S - N are cached. That is a contiguous rank's work, derived without this module."""
    ours = split(step("prefill"), context=P, how=all_gather)
    theirs = {op.name: op for op in step("prefill", call=CallShape(S - N, N, True)).ops}
    same = [op for op in ours.ops if op.kind != "collective"]
    assert [op.name for op in same] == list(theirs)
    for op in same:
        other = theirs[op.name]
        assert (op.flops, op.m, op.n, op.k, op.count, dict(op.vector_ops)) == (other.flops, other.m, other.n, other.k, other.count, dict(other.vector_ops)), op.name
        assert (op.read_bytes, op.write_bytes) == (other.read_bytes, other.write_bytes), op.name
        assert op.softmax_reduction == other.softmax_reduction, op.name


@pytest.mark.parametrize("phase", ["train_fwd", "train", "prefill"])
def test_the_ranks_together_do_the_whole_step(phase):
    whole = step(phase)
    for name, how in CONTEXT.items():
        parts = [split(whole, context=P, how=how, rank=r) for r in range(P)]
        done = sum(op.flops for part in parts for op in attention(part))
        assert done == pytest.approx(sum(op.flops for op in attention(whole)), rel=1e-12), name
        dense = lambda w: sum(op.flops for op in w.ops if op.kind == "matmul" and "attention" not in (op.fusion_group or "") and "lm_head" not in op.name and "sample" not in op.name)
        assert sum(map(dense, parts)) == pytest.approx(dense(whole), rel=1e-12), name


def test_the_split_takes_the_busiest_rank():
    whole = step()
    for name, how in CONTEXT.items():
        loads = [sum(op.flops for op in attention(split(whole, context=P, how=how, rank=r))) for r in range(P)]
        assert sum(op.flops for op in attention(split(whole, context=P, how=how))) == max(loads), name


@pytest.mark.parametrize("phase", ["train_fwd", "train", "prefill"])
def test_every_buffer_a_rank_reads_was_filled(phase):
    """Each byte of a buffer of the split arrives, is copied or is computed before it is read, and no kernel writes over a result that nothing has read yet."""
    whole = step(phase)
    for name, how in CONTEXT.items():
        for r in range(P):
            put, unread = {}, {}
            for op in split(whole, context=P, how=how, rank=r).ops:
                for a in op.accesses:
                    if a.read_bytes and ".context." in a.tensor.name:
                        assert put.get(a.tensor.name, 0.0) >= min(a.read_bytes, a.tensor.bytes / 2) * (1 - 1e-9), (name, r, op.name, a.tensor.name)
                for a in op.accesses:
                    if a.read_bytes:
                        unread.pop(a.tensor.name, None)
                for a in op.accesses:
                    if a.write_bytes and op.kind != "collective" and "attn_" in a.tensor.name and not a.tensor.transient:
                        assert a.tensor.name not in unread, f"{name}, rank {r}: {op.name} writes over what {unread[a.tensor.name]} left in {a.tensor.name}"
                        unread[a.tensor.name] = op.name
                for a in op.accesses:
                    if a.write_bytes and ".context." in a.tensor.name:
                        assert a.write_bytes <= a.tensor.bytes * (1 + 1e-9) or op.kind == "collective", (name, r, op.name, a.tensor.name)
                        put[a.tensor.name] = a.write_bytes if a.write_bytes >= a.tensor.bytes else put.get(a.tensor.name, 0.0) + a.write_bytes


def test_bytes_on_the_wire_by_hand():
    whole = step("train")
    kv, q = 2 * 8 * 128 * 2, 16 * 128 * 2                              # bytes a token: keys and values; queries, and outputs
    def wire(how):
        part, out = split(whole, context=P, how=how), {}
        for op in part.ops:
            if op.kind == "collective" and op.layer == 5 and ".attention" in op.name:
                out.setdefault((op.phase, op.collective), []).append(op.collective_bytes)
        return out
    assert wire(all_gather) == {("train_fwd", "all_gather"): [S * kv], ("train_bwd", "reduce_scatter"): [S * kv]}
    assert wire(ring) == {("train_fwd", "p2p"): [N * kv] * (P - 1), ("train_bwd", "p2p"): [N * kv] * (P - 1)}
    assert wire(all_to_all) == {("train_fwd", "all_to_all"): [N * (q + kv), N * q], ("train_bwd", "all_to_all"): [N * q, N * (q + kv)]}
    sums = [op for op in split(whole, context=P, how=all_gather).ops if op.name.startswith("L5.attention.bwd") and ".add" in op.name]
    assert sum(op.vector_ops["add"] for op in sums) == (P - 1) * N * kv / 2      # three parts arrive for each of the rank's own numbers
    weights = [op for op in split(whole, context=P, how=all_gather).ops if op.kind == "collective" and "attention" not in op.name]
    assert sum(op.collective_bytes for op in weights) > 0                        # and the ranks' weight gradients are summed, as data-parallel ranks' are


def test_every_part_of_a_sum_is_added_once():
    """P ranks compute parts of the gradient of a rank's own keys, whoever sends them: P - 1 additions for each number, summed over the ranks. So for queries that travel, and for their outputs."""
    whole, numbers = step("train"), S * 2 * 8 * 128                    # keys and values of the whole sequence, a layer
    for name in ("striped ring", "mirrored ring", "travelling queries"):
        parts = [split(whole, context=P, how=CONTEXT[name], rank=r) for r in range(P)]
        done = lambda phase, kind: sum(op.vector_ops.get(kind, 0.0) for part in parts for op in part.ops if op.layer == 5 and op.phase == phase and (".merge" in op.name or ".add" in op.name) and "accumulate" not in op.name)
        assert done("train_bwd", "add") == (P - 1) * (numbers + S * 16 * 128), name       # keys and values, and queries
        assert done("train_fwd", "fma") == (P - 1) * S * 16 * 128, name                   # outputs


def test_the_books_of_one_transfer():
    s = step()
    added = communicate(s, r"L\d+\.mlp\.down", "all_gather", 4 * 1024.0, 4, sends=["L5.mlp_out"], into="copy")
    new = [op for op in added.ops if op.kind == "collective"]
    assert len(new) == 28 and new[5].read_bytes == new[5].write_bytes == 3 * 1024
    assert added.meta["collectives"][new[5].name] == {"axis": "idea", "group_size": 4, "payload_bytes": 4096.0}
    with pytest.raises(ValueError, match="no operation matches 'mlp.dwn'"):
        communicate(s, "mlp.dwn", "all_gather", 1.0, 4)
    with pytest.raises(ValueError, match="no tensor 'mlp_out'"):
        communicate(s, r"L5\.mlp\.down", "all_gather", 1.0, 4, sends=["mlp_out"])
    with pytest.raises(ValueError, match="beside needs into"):
        communicate(s, r"L5\.mlp\.down", "all_gather", 1.0, 4, beside=True)


def test_an_impossible_split_says_why():
    s = step()
    for kwargs, why in (({"context": 4}, "context needs how"), ({"context": 3, "how": ring}, "do not divide over 3 ranks"), ({"tensor": 0}, "1 or more"), ({"how": ring}, "give context"),
                        ({"context": 4, "how": ring, "pipeline": 2}, "without a pipeline"), ({"context": 32, "how": all_to_all}, "16 query heads do not divide over 32 ranks"),
                        ({"context": 4, "how": ring, "machine": Cluster(1, 8)}, "wires 8 chips and context asks for 4"), ({"context": 4, "how": lambda layer, machine: None}, "returns a Schedule"),
                        ({"expert": 4}, "sequences do not divide")):
        with pytest.raises(ValueError if "returns" not in why else TypeError, match=why):
            split(s, **kwargs)
    with pytest.raises(ValueError, match="put split before other edits"):
        split(each(s, lambda op: touch(op, "mlp_in", read=0.5)), tensor=2)
    with pytest.raises(ValueError, match="already split"):
        split(split(s, tensor=2), tensor=2)


# ---------------------------------------------------------------- priced

def test_priced_on_four_gpus():
    """Contiguous against balanced attention is 2 - 1/P in time as in work, and a ring's transfers hide behind attention that lasts longer."""
    run = lambda name, how: compare(Idea(name, step=lambda s: split(s, context=P, how=how)), QWEN, BOARD, phase="train_fwd", batch=1, context=32768).after
    def parts(side):
        ops = side.tables()["operations"]
        return (side.report["summary"]["step_time_s"], sum(o["time_s"] for o in ops if "attention" in o["operation"] and o["kind"] != "collective"), sum(o["time_s"] for o in ops if o["kind"] == "collective"))
    one, heads = parts(run("ring", ring)), parts(run("heads", all_to_all))
    alone = parts(run("alone", lambda layer, machine: ring(layer, machine).apart()))
    assert one[1] / heads[1] == pytest.approx(2 - 1 / P, rel=2e-3)
    assert alone[0] - one[0] == pytest.approx(alone[2], rel=1e-3)


def test_two_nodes_cost_the_same_in_the_engine_and_on_paper(tmp_path):
    """Sixteen H100s on two nodes, a window of two blocks: each phase of the schedule takes the engine as long as the busiest wire takes by hand."""
    import json
    import yaml
    from vlsr import export
    from vlsr.evaluate import without_assertion_replays
    from vlsr.ideas import applied
    from vlsr.ideas.parallel import networked
    n = 8192
    config = dict(architectures=["MistralForCausalLM"], model_type="mistral", hidden_act="silu", hidden_size=2048, intermediate_size=5504, num_hidden_layers=2, num_attention_heads=16,
                  num_key_value_heads=8, vocab_size=32000, max_position_embeddings=2**20, rms_norm_eps=1e-6, rope_theta=1e4, sliding_window=2 * n + 1, tie_word_embeddings=False, torch_dtype="bfloat16")
    (tmp_path / "config.json").write_text(json.dumps(config))
    chip = networked({"hardware": {"extends": "nvidia_h100_sxm"}}, 2, 50e9, 20.0)
    (tmp_path / "chip.yaml").write_text(yaml.safe_dump(chip))
    machine = Cluster(2, 8, link=Wire(450e9, 0.822e-6), nic=Wire(50e9, 20e-6))        # the preset's own link and latency, and the card given above
    block = n * 2 * 8 * 128 * 2
    link, card = (lambda b: 0.822e-6 + b / 450e9), (lambda b: 20e-6 + b / 50e9)
    hand = {"short": [link(7 / 8 * block), card(2 * block / 8), link(2 * 7 / 8 * block)], "long": [card(block), link(2 * block)], "point-to-point": [card(2 * block)]}
    for name, seconds in hand.items():
        with applied(lambda s: split(s, context=16, how=METHODS[name], machine=machine)), without_assertion_replays():
            _, result = export.capture(str(tmp_path / "config.json"), str(tmp_path / "chip.yaml"), phase="train_fwd", batch=1, context=16 * n)
        took = [op["time_s"] for op in result["report"]["ops"] if op["kind"] == "collective" and op["name"].startswith("L1.")]
        assert took == pytest.approx(seconds, rel=1e-9), name


def test_an_expert_split_deals_the_experts_and_the_sequences():
    from workloads.builders import build_workload
    from workloads.hf import load_config
    s = build_workload(load_config(cli_input.check_model(bundled.model("mixtral_8x7b"))), Scenario("decode", 16, S))
    eighth = split(s, expert=8)
    experts = lambda w: sum(op.flops for op in w.ops if op.kind == "matmul" and "moe" in op.name)
    assert (eighth.meta["chips"], eighth.batch, eighth.tokens_per_step) == (8, 2, 16)
    assert 8 * experts(eighth) == pytest.approx(experts(s), rel=1e-9)


def test_a_training_step_in_the_default_formats_splits_too():
    """Its score gradient is cast to bf16 before the backward product: one more operation, whose elements go with queries times keys."""
    from vlsr import bundled, export
    from vlsr.ideas import applied
    from vlsr.ideas.library import parallel_context
    seen = []
    with applied(lambda s: seen.append(s) or s):
        export.capture(bundled.model("smollm2_135m"), "examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml", phase="train", batch=1, context=1024)
    whole = seen[-1]
    casts = lambda w: [op for op in w.ops if ".qk.bwd" in op.name and op.name.endswith(".cast")]
    assert len(casts(whole)) == 30
    for name in ("ring", "all_gather"):                          # 9 query heads do not divide over 4 ranks, so no all-to-all here
        how = getattr(parallel_context, name)
        parts = [split(whole, context=4, how=how, rank=r) for r in range(4)]
        assert sum(op.flops for part in parts for op in attention(part) if op.kind == "matmul") == pytest.approx(sum(op.flops for op in attention(whole) if op.kind == "matmul"), rel=1e-12), name
        for part in parts:                                      # each cast writes exactly the scores its product reads
            by = {op.name: op for op in part.ops}
            for op in casts(part):
                out = next(a for a in op.accesses if a.write_bytes)
                reads = [a.read_bytes for o in by.values() if o.kind == "matmul" for a in o.accesses if a.tensor.name == out.tensor.name]
                assert reads and all(r == out.write_bytes for r in reads), (name, op.name)
