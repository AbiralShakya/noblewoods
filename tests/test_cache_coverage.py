"""Ordered cache coverage of mapped operation groups, checked by explicit replay."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vlsr import cache_traffic
from vlsr.cache_stream import Affine, Scan
from vlsr.cache_tier import CacheGeometry
from vlsr.design import _read_mapping, evaluate_config
from vlsr.mappers.accelforge import accelforge_available

from cache_reference import byte_reads, expand, replay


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
    hardware = _read_mapping(ROOT / "vlsr/presets/hw/fabric_hbm.yaml")
    hardware["tiers"].insert(2, tagged)
    return {"hardware": hardware, "options": {"estimate_range": False},
            "workload": {"model": str(path), "phase": phase, "batch": 1, "context": context}}


def test_warmup_only_allocation_address_changes_window_outcome(recorded):
    line = 16
    geometry = CacheGeometry(line, 1, 1, 1, "lru", "write_back", True, "non_inclusive", "backing")
    tier = SimpleNamespace(capacity_bytes=2 * line)
    hw = SimpleNamespace(memory=[])
    demand = (Scan("requested", Affine(0), line),)
    prior = cache_traffic.CacheHistory(demand + (Scan("competitor", Affine(0), line),),
                                      frozenset(("requested", "competitor")))

    def estimate(competitor_base):
        ledger = cache_traffic.CacheAccounting(hw, {})
        allocations = {"requested": (line, 0), "competitor": (line, competitor_base)}
        counts, method, _ = ledger._estimate_window(
            "tagged", tier, geometry, demand, prior, {"requested": "requested"}, True, allocations)
        assert method == "symbolic"
        return counts["requested"].replacement_misses

    with cache_traffic.window_outcome_scope():
        assert estimate(line) == 0
        assert len(recorded) == 2
        assert estimate(line) == 0
        assert len(recorded) == 2
        assert estimate(2 * line) == 1
        assert len(recorded) == 4


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_joined_gated_projection_streams_each_weight_line_in_panel_order(tmp_path, recorded, monkeypatch, phase):
    apply = cache_traffic.CacheAccounting.apply
    uncovered = defaultdict(Counter)
    selected = []
    replayed_windows = {}

    def observe(accounting, op, accesses, program=(), *, record, **options):
        first_replay = len(recorded)
        original_capture = accounting.capture_windows
        captured = original_capture if original_capture is not None else {}
        if record:
            accounting.capture_windows = captured
        try:
            mapped, circuit = apply(accounting, op, accesses, program, record=record, **options)
        finally:
            accounting.capture_windows = original_capture
        if record:
            _, backing, geometry = accounting.tiers["tagged"]
            cached = mapped.get("tagged", {})
            for name, traffic in accesses.get(backing.name, {}).items():
                tensor = accounting.tensors.get(name)
                if (tensor and tensor.cls == "weight" and not traffic.staged
                        and traffic.read_bytes and name not in cached):
                    uncovered[accounting][name] += cache_traffic.logical_access_bytes(backing, traffic).read_bytes
            for name in cached:
                if "gate_up" in name:
                    key, = (key for key in captured if key[:2] == ("tagged", accounting.sequence))
                    indexing, counts, method, _, provenance = captured[key]
                    _, replayed, _ = provenance
                    physical = accounting.producers["tagged"][0][name]
                    assert method == "symbolic"
                    # Window history can contain mutable sets of physical names.
                    replay_key = cache_traffic._frozen((key[0], key[2:], indexing, provenance))
                    if len(recorded) == first_replay:
                        nominal = (accounting.comparison_windows or {}).get(key)
                        if nominal is not None and nominal[1] is counts:
                            assert nominal[0] == indexing and nominal[4] == provenance
                            assert any(stream == replayed for stream, _ in recorded[:first_replay])
                        else:
                            # Repricing can reuse a copy of a previously queried window.
                            assert counts == replayed_windows[replay_key]
                    else:
                        fully_associative, indexed = recorded[first_replay:first_replay + 2]
                        assert fully_associative[0] == indexed[0] == replayed
                        replayed_windows[replay_key] = deepcopy(counts)
                    selected.append((accounting, name, program, replayed, physical, geometry.line_bytes, cached))
        return mapped, circuit

    monkeypatch.setattr(cache_traffic.CacheAccounting, "apply", observe)
    config = decoder(tmp_path, phase=phase)
    result = evaluate_config(config)
    cache = result["constraints"]["hardware_cache"]["tagged"]
    weights = cache["by_tensor_class"]["weight"]
    # The characterized vector bank rotates q and k by reading two FP32 words (sine and cosine) per
    # rotated element from the model's coefficient table. Without a bound per-position table this
    # read has no declared address order, so it bypasses the cache with no locality credit. Every
    # other weight byte, including each line of the joined projection, is covered.
    tokens = config["workload"]["context"] if phase == "prefill" else 1
    heads = TINY["num_attention_heads"] + TINY["num_key_value_heads"]
    head_dim = TINY["hidden_size"] // TINY["num_attention_heads"]
    coefficient_bytes = tokens * heads * head_dim * 2 * 4
    assert weights["uncovered_read_bytes"] == coefficient_bytes
    assert weights["read_requests"] and weights["covered_read_bytes"]

    # The fixture fits all activation rows in one row panel. Within each column
    # panel the array streams every input row for gate, then for up.
    assert selected and {ledger for ledger, *_ in selected} == uncovered.keys()
    for ledger, name, program, replayed, physical, line_bytes, cached in selected:
        assert uncovered[ledger] == {f"rope_coefficients.{head_dim}": coefficient_bytes}
        weight = ledger.tensors[name]
        width, depth = TINY["intermediate_size"], TINY["hidden_size"]
        word_bytes = int(weight.bytes) // (2 * depth * width)
        columns = ledger.hw.unit("mxu").physical_columns(weight.fmt)
        row_lines = 2 * width * word_bytes // line_bytes
        expected = []
        for column in range(0, width, columns):
            panel_lines = min(columns, width - column) * word_bytes // line_bytes
            for half in (0, width):
                offset = (half + column) * word_bytes // line_bytes
                for row in range(depth):
                    first = row * row_lines + offset
                    expected.extend(range(first, first + panel_lines))
        for stream, tensor in ((program, name), (replayed, physical)):
            lines = [line for scan, line in expand(stream, line_bytes) if scan.tensor == tensor and not scan.write]
            assert lines == expected
            assert byte_reads(stream, tensor) == dict.fromkeys(range(int(weight.bytes)), 1)
        outputs = {scan.tensor for scan, _ in expand(program, line_bytes) if scan.write}
        output, = outputs
        output_bytes = dict.fromkeys(range(tokens * width * word_bytes), 1)
        assert byte_reads(program, output, write=True) == output_bytes
        physical_outputs = {scan.tensor for scan, _ in expand(replayed, line_bytes) if scan.write}
        expected_outputs = {ledger.producers["tagged"][0][output]} if output in cached else set()
        assert physical_outputs == expected_outputs
        for physical_output in physical_outputs:
            assert byte_reads(replayed, physical_output, write=True) == output_bytes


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
    from vlsr.cache_stream import Affine, Repeat, Scan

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

    from vlsr.cache_stream import Affine, Scan
    from vlsr.cache_traffic import CacheAccounting, CacheWindow
    from vlsr.ir import Tensor
    from vlsr.mappers.base import LevelTraffic
    from vlsr.spec import MemoryLevel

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
    from vlsr.cli import main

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

    from vlsr.cache_traffic import CacheAccounting, CacheWindow
    from vlsr.ir import Tensor
    from vlsr.spec import MemoryLevel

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
