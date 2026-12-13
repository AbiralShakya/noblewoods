"""Ordered cache coverage of mapped operation groups, checked by explicit replay."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from noblewoods import cache_traffic
from noblewoods.design import _read_mapping, evaluate_config

from cache_reference import byte_reads, replay


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "examples/design/on_die_tagged_cache.yaml"
TINY = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128, "max_position_embeddings": 1024,
        "tie_word_embeddings": False, "torch_dtype": "bfloat16"}


@pytest.fixture
def recorded(monkeypatch):
    """Replace the external counter with the explicit replay and keep each program."""
    programs = []

    def count(program, extents, **options):
        programs.append((program, extents))
        return replay(program, extents, **options)

    monkeypatch.setattr(cache_traffic, "count_affine", count)
    return programs


def decoder(tmp_path, *, context=64, phase="decode", model=TINY, size="32KiB", ways=8):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    tagged = deepcopy(_read_mapping(REFERENCE)["hardware"]["tiers"][1])
    tagged.update(host="logic", size=size)
    tagged["cache"].update(ways=ways, indexing="modulo", next_tier="hbm")
    tagged["arrays"]["address_bits"] = 52
    hardware = _read_mapping(ROOT / "noblewoods/presets/hw/fabric_hbm.yaml")
    hardware["tiers"].insert(2, tagged)
    return {"hardware": hardware, "options": {"estimate_range": False},
            "workload": {"model": str(path), "phase": phase, "batch": 1, "context": context}}


@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_joined_gated_projection_streams_each_weight_line_in_panel_order(tmp_path, recorded, phase):
    result = evaluate_config(decoder(tmp_path, phase=phase))
    cache = result["constraints"]["hardware_cache"]["tagged"]
    weights = cache["by_tensor_class"]["weight"]
    assert weights["uncovered_read_bytes"] == 0
    assert weights["read_requests"] and weights["covered_read_bytes"]
    joined = [(program, extents) for program, extents in recorded
              if any("gate_up" in name for name in extents)]
    assert joined
    program, extents = joined[0]
    name, = (name for name in extents if "gate_up" in name)
    # Every byte of the packed gate/up weight is read once per row panel and
    # every activated output byte is written once.
    reads = byte_reads(program, name)
    assert set(reads) == set(range(extents[name])) and len(set(reads.values())) == 1
    outputs = [other for other in extents if other != name and byte_reads(program, other, write=True)]
    for output in outputs:
        assert set(byte_reads(program, output, write=True).values()) == {1}


def serving(tmp_path, *, decode_tokens, size="32KiB"):
    config = decoder(tmp_path, size=size)
    stages = [{"name": phase, "pool": "one", "workload": {**config["workload"], "phase": phase, "context": 16}}
              for phase in ("prefill", "decode")]
    return {"pools": {"one": {"hardware": config["hardware"], "parallelism": {"tp": 1}}}, "stages": stages,
            "schedule": {"policy": "sequential", "requests": {"decode_tokens": decode_tokens}},
            "options": config["options"]}


def test_repeated_decode_calls_start_from_the_steady_cache_state(tmp_path, recorded):
    result = evaluate_config(serving(tmp_path, decode_tokens=3, size="256KiB"))
    prefill, decode = (next(stage for stage in result["stages"] if stage["phase"] == phase)
                       for phase in ("prefill", "decode"))
    state = decode["cache_call_state"]
    first, steady = state["first_call"]["hardware_cache"]["tagged"], decode["constraints"]["hardware_cache"]["tagged"]
    assert state["repeated_calls"] == 2
    assert decode["first_decode_seconds"] == state["first_call"]["seconds"]
    assert decode["service_seconds_per_request"] == pytest.approx(
        state["first_call"]["seconds"] + 2 * decode["seconds_per_call"])
    # The prompt fills every weight line once. The bounded embedding-row
    # displacement keeps them resident for the first and every later call.
    cold = prefill["constraints"]["hardware_cache"]["tagged"]["by_tensor_class"]["weight"]
    assert cold["fill_reads"] > 0
    for counts in (first, steady):
        weights = counts["by_tensor_class"]["weight"]
        assert weights["read_requests"] == cold["read_requests"] and weights["fill_reads"] == 0
    total = result["hardware_cache"]["one"]["tagged"]
    for cls, row in total.items():
        expected = sum(calls * stage["by_tensor_class"].get(cls, {}).get("read_requests", 0)
                       for calls, stage in ((1, prefill["constraints"]["hardware_cache"]["tagged"]),
                                            (1, first), (2, steady)))
        assert row["read_requests"] == expected


def _random_program(rng, tensors, scans):
    from noblewoods.cache_stream import Affine, Repeat, Scan

    nodes = []
    for _ in range(scans):
        name = rng.choice(sorted(tensors))
        size = rng.randrange(1, 64)
        start = rng.randrange(0, tensors[name] - size + 1)
        node = Scan(name, Affine(start), size, write=rng.random() < 0.3)
        nodes.append(Repeat(rng.randrange(1, 3), (node,)) if rng.random() < 0.3 else node)
    return tuple(nodes)


@pytest.mark.parametrize("sets", (1, 4))
def test_one_more_identical_call_reproduces_the_steady_lru_state(sets):
    import random

    rng = random.Random(sets)
    tensors = {"a": 512, "b": 256, "c": 1024}
    for _ in range(40):
        before, call = _random_program(rng, tensors, 6), _random_program(rng, tensors, 8)
        options = dict(capacity=sets * 4 * 16, line_bytes=16, sets=sets)
        second = replay(call, tensors, warmup=before + call, **options)
        later = replay(call, tensors, warmup=before + call + call + call, **options)
        assert second == later


@pytest.mark.parametrize("sets", (1, 4))
@pytest.mark.parametrize("gather", (False, True))
def test_unaddressed_displacement_never_overstates_retained_hits(sets, gather):
    """The fresh-line pass bounds every possible set of unaddressed requests."""
    import random
    from types import SimpleNamespace

    from noblewoods.cache_stream import Affine, Scan
    from noblewoods.cache_traffic import CacheAccounting, CacheWindow
    from noblewoods.ir import Tensor
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.spec import MemoryLevel

    rng = random.Random(7 * sets + gather)
    line, ways = 16, 4
    tensors = {"a": 256, "b": 128, "t": (64 if gather else 3) * line}
    backing = MemoryLevel("backing", 1 << 20, 32e9, 2)
    tagged = MemoryLevel("tagged", sets * ways * line, 32e9, 2, kind="cache", access_granularity_bytes=line,
                         cache=dict(line_bytes=line, ways=ways, banks=1, slices=1, next_tier="backing",
                                    replacement="lru", inclusivity="non_inclusive", write_policy="write_back",
                                    write_allocate=True))
    rows, row_bytes = 1, 2 * line
    kept = 0
    for _ in range(30):
        window = CacheWindow()
        ledger = CacheAccounting(SimpleNamespace(memory=[tagged, backing]),
                                 {name: Tensor(name, "activation", size, "int8") for name, size in tensors.items()},
                                 window=window)
        history = _random_program(rng, {"a": 256, "b": 128}, 8)
        prior = (history, frozenset(("a", "b")))
        op = SimpleNamespace(kind="gather" if gather else "vector", gather_rows=rows, gather_row_bytes=row_bytes)
        touched = rows * row_bytes if gather else rng.randrange(1, tensors["t"])
        disturbed = ledger._opaque_disturbance(
            "tagged", ledger.tiers["tagged"][2], op, {"t": LevelTraffic(read_bytes=touched)}, prior)
        if disturbed is None:
            continue
        kept += 1
        modeled, _ = disturbed
        if gather:
            starts = [rng.randrange(0, tensors["t"] // row_bytes) * row_bytes for _ in range(rows)]
            actual = tuple(Scan("t", Affine(start), row_bytes) for start in starts)
        else:
            actual = tuple(Scan("t", Affine(rng.randrange(0, tensors["t"])), 1) for _ in range(touched))
        follow = _random_program(rng, {"a": 256, "b": 128}, 6)
        bases = {name: address for name, (_, address) in window.allocations["tagged"].items()}
        extents = {name: extent for name, (extent, _) in window.allocations["tagged"].items()}
        options = dict(capacity=sets * ways * line, line_bytes=line, sets=sets, allocation_bases=bases)
        bound = replay(follow, extents, warmup=modeled, **options)
        real = replay(follow, extents, warmup=history + actual, **options)
        assert sum(row.compulsory + row.capacity for row in bound) >= sum(
            row.compulsory + row.capacity for row in real)
    assert kept


def test_a_lone_decode_stage_warms_its_later_calls(tmp_path, recorded):
    config = serving(tmp_path, decode_tokens=4, size="256KiB")
    config["stages"] = [stage for stage in config["stages"] if stage["name"] == "decode"]
    decode, = evaluate_config(config)["stages"]
    state = decode["cache_call_state"]
    first = state["first_call"]["hardware_cache"]["tagged"]["by_tensor_class"]["weight"]
    steady = decode["constraints"]["hardware_cache"]["tagged"]["by_tensor_class"]["weight"]
    assert first["fill_reads"] > 0 and steady["fill_reads"] == 0
    assert decode["seconds_per_call"] < decode["first_decode_seconds"]
    assert decode["service_seconds_per_request"] == pytest.approx(
        decode["first_decode_seconds"] + 3 * decode["seconds_per_call"])


def test_console_and_json_agree_on_first_and_repeated_calls(tmp_path, recorded, capsys):
    from noblewoods.cli import main

    config = serving(tmp_path, decode_tokens=3, size="256KiB")
    design, output = tmp_path / "serving.json", tmp_path / "result.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    printed = capsys.readouterr().out
    decode = next(stage for stage in json.loads(output.read_text())["stages"] if stage["phase"] == "decode")
    state = decode["cache_call_state"]
    assert (f"first call {state['first_call']['seconds']:g} s, then 2 repeated calls at "
            f"{decode['seconds_per_call']:g} s each") in printed
    assert "First call cache counts per rank" in printed and "Repeated call cache counts per rank" in printed


@pytest.mark.parametrize("sets", (1, 4))
def test_retained_history_drops_only_lines_the_cache_cannot_still_hold(sets):
    """Exact under full associativity; set-indexed counts can only lose hits."""
    import random
    from types import SimpleNamespace

    from noblewoods.cache_traffic import CacheAccounting, CacheWindow
    from noblewoods.ir import Tensor
    from noblewoods.spec import MemoryLevel

    rng = random.Random(11 + sets)
    line, ways = 16, 4 // sets + 1
    tensors = {"a": 512, "b": 256, "c": 1024}
    backing = MemoryLevel("backing", 1 << 20, 32e9, 2)
    tagged = MemoryLevel("tagged", sets * ways * line, 32e9, 2, kind="cache", access_granularity_bytes=line,
                         cache=dict(line_bytes=line, ways=ways, banks=1, slices=1, next_tier="backing",
                                    replacement="lru", inclusivity="non_inclusive", write_policy="write_back",
                                    write_allocate=True))
    truncated = 0
    for _ in range(60):
        window = CacheWindow()
        ledger = CacheAccounting(SimpleNamespace(memory=[tagged, backing]),
                                 {name: Tensor(name, "activation", size, "int8") for name, size in tensors.items()},
                                 window=window)
        history = _random_program(rng, tensors, rng.randrange(2, 14))
        kept, names = ledger._retain("tagged", ledger.tiers["tagged"][2], history)
        assert kept == history[len(history) - len(kept):] and names <= set(tensors)
        truncated += len(kept) < len(history)
        follow = _random_program(rng, tensors, 6)
        bases = {name: address for name, (_, address) in window.allocations["tagged"].items()}
        options = dict(capacity=sets * ways * line, line_bytes=line, sets=sets, allocation_bases=bases)
        full, short = (sum(row.compulsory + row.capacity for row in replay(follow, tensors, warmup=warm, **options))
                       for warm in (history, kept))
        assert short >= full
        if sets == 1:
            assert short == full
    assert truncated
