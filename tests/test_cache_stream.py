from collections import Counter
from itertools import product
import os

import pytest

from noblewoods.cache_stream import Affine, Repeat, Scan, compile_program, count_affine, scan_bits


@pytest.fixture
def tiled_scans():
    return (Repeat(2, (
        Scan("weight", Affine(0), 64),
        Scan("activation", Affine(0, (32,)), 32, write=True),
    )),)


def test_affine_lowering_preserves_order_and_byte_extent(tiled_scans):
    source, refs = compile_program(tiled_scans, {"weight": 64, "activation": 64}, 32)
    assert "i0 < 2" in source
    assert source.index("sink = a0[") < source.index("a1[0 + q * 32] = 0;")
    assert {ref.tensor: (ref.write, ref.useful_bytes) for ref in refs} == {
        "weight": (False, 128), "activation": (True, 64)}
    with pytest.raises(ValueError, match="activation.*outside its allocation"):
        compile_program(tiled_scans, {"weight": 64, "activation": 32}, 32)


@pytest.mark.skipif(not os.environ.get("NOBLEWOODS_HAYSTACK"), reason="requires the pinned HayStack executable")
def test_affine_symbolic_cold_and_capacity_misses(tiled_scans):
    extents = {"weight": 64, "activation": 64}
    # W0 W1 A0 W0 W1 A1. Three ways retain both weights across A0.
    expected = {"weight": (4, 2, 0), "activation": (2, 2, 0)}
    assert {row.tensor: (row.requests, row.compulsory, row.capacity) for row in
            count_affine(tiled_scans, extents, capacity=96, line_bytes=32)} == expected
    expected["weight"] = (4, 2, 2)
    assert {row.tensor: (row.requests, row.compulsory, row.capacity) for row in
            count_affine(tiled_scans, extents, capacity=64, line_bytes=32)} == expected


@pytest.mark.skipif(not os.environ.get("NOBLEWOODS_HAYSTACK"), reason="requires the pinned HayStack executable")
def test_symbolic_modulo_sets_and_warm_window():
    def scan(line):
        return Scan("a", Affine(line * 32), 1)

    for addresses, capacity_misses in (((0, 4, 8, 0), 1), ((0, 1, 2, 0), 0)):
        warmup = tuple(map(scan, addresses[:-1]))
        demands = count_affine((scan(addresses[-1]),), {"a": 288}, capacity=256,
                               line_bytes=32, sets=4, warmup=warmup)
        assert [(item.requests, item.compulsory, item.capacity) for item in demands] == [(1, 0, capacity_misses)]

    # An equal-capacity fully associative cache misses on the final load.
    # The two-set direct mapped cache keeps this line in its separate set.
    program = tuple(map(scan, (0, 1, 3, 0)))
    for sets, expected in ((1, 1), (2, 0)):
        *_, last = count_affine(program, {"a": 128}, capacity=64, line_bytes=32, sets=sets)
        assert (last.compulsory, last.capacity) == (0, expected)


    # Check a non-power-of-two geometry, signed warmup placement, and
    # scans that cross line boundaries at affine bit and byte offsets.
    from cache_reference import replay

    extents = {"a": 96, "b": 128, "warm": 96}
    bases = {"a": 384, "b": 704, "warm": -160}
    warmup = (Scan("a", Affine(0), 96), Scan("warm", Affine(0), 96))
    program = (Repeat(3, (
        scan_bits("b", 242, (121,), 319, write=True),
        Scan("a", Affine(64, (-17,)), 32),
    )), Scan("b", Affine(76), 5))
    for ways in (1, 2):
        options = dict(capacity=3 * ways * 32, line_bytes=32, sets=3,
                       allocation_bases=bases, warmup=warmup)
        assert tuple(count_affine(program, extents, **options)) == replay(program, extents, **options)


def test_native_modulo_replay_matches_symbolic_and_physical_counts(monkeypatch):
    import noblewoods.cache_stream as stream
    from cache_reference import replay

    extents = {"data": 256, "warm": 64}
    bases = {"data": 512, "warm": -96}
    warmup = (Scan("warm", Affine(0), 64), Scan("data", Affine(192), 64))
    program = (Repeat(3, (
        Scan("data", Affine(190, (-16,)), 42, write=True),
        Repeat(4, (scan_bits("data", 111, (13, 127), 277),)),
        Scan("data", Affine(64, (0,)), 96),
    )),)
    options = dict(capacity=3 * 2 * 32, line_bytes=32, sets=3, warmup=warmup,
                   allocation_bases=bases)
    expected = replay(program, extents, **options)

    def unexpected_symbolic_call(*args, **kwargs):
        pytest.fail("the bounded modulo trace must take the native path")

    with monkeypatch.context() as native:
        native.setattr(stream, "_engine", lambda: "unused")
        native.setattr(stream, "_count_affine", unexpected_symbolic_call)
        assert count_affine(program, extents, **options) == expected

    if os.environ.get("NOBLEWOODS_HAYSTACK"):
        monkeypatch.setattr(stream, "_modulo_counts", lambda *args: None)
        assert count_affine(program, extents, **options) == expected


@pytest.mark.skipif(not os.environ.get("NW_CACHE_REPLAY"), reason="requires the pinned offline replay environment")
def test_pinned_trace_replay_per_tensor_class():
    from importlib.metadata import version

    from cachesim import Cache, CacheSimulator, MainMemory

    assert version("pycachesim") == "0.3.1"
    # Distinct, independently specified line identities and directions.
    events = [
        ("weight", 0, False), ("weight", 1, False), ("weight", 2, False),
        ("activation", 3, True), ("activation", 4, True),
        ("weight", 1, False), ("weight", 2, False),
        ("kv_cache", 5, True), ("kv_cache", 6, True),
        ("activation", 3, False), ("weight", 0, False), ("weight", 1, False),
        ("kv_cache", 6, False),
    ]
    line_size = 32

    def replay(sets, ways, locations, stream=events):
        memory = MainMemory()
        cache = Cache("test", sets, ways, line_size, "LRU")
        memory.load_to(cache)
        memory.store_from(cache)
        simulator = CacheSimulator(cache, memory)
        outcome = Counter()

        for tensor, line, write in stream:
            address = locations[line] * line_size
            before = cache.stats()["MISS_count"]
            # A partial store forces read-for-ownership.
            (simulator.store if write else simulator.load)(address, length=1)
            outcome[tensor] += cache.stats()["MISS_count"] - before
        dirty_evictions = cache.stats()["EVICT_count"]
        simulator.force_write_back()
        return dict(outcome), dirty_evictions, cache.stats()["EVICT_count"] - dirty_evictions

    for ways, expected in (
        (2, ({"weight": 7, "activation": 3, "kv_cache": 3}, 4, 0)),
        (5, ({"weight": 5, "activation": 3, "kv_cache": 2}, 2, 2)),
        (8, ({"weight": 3, "activation": 2, "kv_cache": 2}, 0, 4)),
    ):
        actual = replay(1, ways, range(7))
        print("fully associative", ways, actual)
        assert actual == expected
        if os.environ.get("NOBLEWOODS_HAYSTACK"):
            programs = (
                Scan("weight", Affine(0), 96),
                Scan("activation", Affine(0), 64, write=True),
                Scan("weight", Affine(32), 64),
                Scan("kv_cache", Affine(0), 64, write=True),
                Scan("activation", Affine(0), 32),
                Scan("weight", Affine(0), 64),
                Scan("kv_cache", Affine(32), 32),
            )
            symbolic = Counter()
            extent = {"weight": 96, "activation": 64, "kv_cache": 64}
            for count in count_affine(programs, extent, capacity=ways * line_size, line_bytes=line_size):
                symbolic[count.tensor] += count.compulsory + count.capacity
            assert symbolic == actual[0]

    # Exhaust the preregistered independent uniform placements. This is
    # independent simulation evidence, without a probability fitted to it.
    allocations = tuple(product(range(2), repeat=7))
    observed = Counter()
    for allocation in allocations:
        misses, _, _ = replay(2, 2, [2 * i + slot for i, slot in enumerate(allocation)])
        observed.update(misses)
    print("two sets, two ways, 128 placements", {name: misses / len(allocations)
                                                  for name, misses in observed.items()})
    collides = [("weight", i, False) for i in (0, 4, 8, 0)]
    fits = [("weight", i, False) for i in (0, 1, 2, 0)]
    assert replay(4, 2, range(9), collides)[0] == {"weight": 4}
    assert replay(4, 2, range(9), fits)[0] == {"weight": 3}


def test_cache_ledger_charges_partial_stores_and_preserves_backing_allocation(monkeypatch):
    from dataclasses import replace

    from noblewoods.cache_stream import Demand
    from noblewoods.cache_traffic import CacheAccounting
    from noblewoods.evaluate import CapacityError, plan_residency
    from noblewoods.ir import Access, Op, Tensor, Workload
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

    organization = dict(line_bytes=32, ways=2, banks=1, slices=1, replacement="lru",
                        write_policy="write_back", write_allocate=True, inclusivity="non_inclusive",
                        next_tier="far")
    cache = MemoryLevel("near", 64, 32e9, 2, kind="cache", cache=organization, access_granularity_bytes=32)
    backing = MemoryLevel("far", 64, 32e9, 4, staged_through=())
    hw = HardwareSpec("local memory", [ComputeUnit("lane", "vector", 1, 1, flops_per_cycle=1)], [cache, backing])
    hw.validate()
    with pytest.raises(ValueError, match=r"hardware\.memory\.near\.scope:"):
        replace(hw, memory=[replace(cache, scope="per_package"), backing]).validate()
    x = Tensor("x", "activation", bytes=20, fmt="int8")
    op = Op("update", "vector", "decode", 20, "int8", accesses=(Access(x, write_bytes=20),))
    work = Workload("update", "decode", 1, 1, 1, [op])
    home, _, _ = plan_residency(hw, work)
    assert home == {"x": "far"}
    with pytest.raises(CapacityError, match="hardware-managed"):
        plan_residency(hw, work, pin={"x": "near"})
    with pytest.raises(CapacityError, match="fits in no memory level"):
        plan_residency(replace(hw, memory=[cache, replace(backing, capacity_bytes=19)]), work)

    def one_cold_store(program, extents, *, capacity, line_bytes):
        assert program == (Scan("x", Affine(0), 20, write=True),)
        assert extents == {"x": 20}
        assert (capacity, line_bytes) == (64, 32)
        return (Demand("x", True, 1, 1, 0, 20),)

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", one_cold_store)
    ledger = CacheAccounting(hw, {"x": x})
    traffic, _ = ledger.apply(op, {"far": {"x": LevelTraffic(write_bytes=20)}}, record=True)
    assert traffic["near"]["x"] == LevelTraffic(read_bytes=32, write_bytes=64)
    assert traffic["far"]["x"] == LevelTraffic(read_bytes=32, write_bytes=32, independent_lines=((32, 1, 1),))
    row = ledger.report()["near"]["by_tensor_class"]["activation"]
    assert row["fill_for_store"] == row["writebacks"] == 1
    assert row["traffic_saved_bytes"] == 20 - 64
    assert row["write_hit_rate"] == 0


def test_short_warmup_preserves_misses_and_trial_displacement_stays_private(monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    from cache_reference import replay
    from noblewoods.cache_traffic import CacheAccounting
    from noblewoods.fixed_plan import EvaluationPlan, PlanUse
    from noblewoods.ir import Tensor
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.spec import MemoryLevel

    line = 32
    geometry = dict(line_bytes=line, ways=2, banks=1, slices=1, replacement="lru",
                    write_policy="write_back", write_allocate=True, inclusivity="non_inclusive",
                    next_tier="backing", indexing="modulo")
    tagged = MemoryLevel("tagged", 4 * line, 32e9, 2, kind="cache", cache=geometry)
    backing = MemoryLevel("backing", 16 * line, 4e9, 4)
    tensors = {name: Tensor(name, "weight", lines * line, "int8")
               for name, lines in (("prefix", 2), ("x", 2), ("opaque", 3))}
    hw = SimpleNamespace(memory=[tagged, backing])
    plan = EvaluationPlan(hw, None, {})
    ledger = CacheAccounting(hw, tensors, plan=PlanUse(plan, "policy_resolved", False))
    seen = []

    def counted(program, extents, **options):
        rows = replay(program, extents, **options)
        seen.append((tuple(extents), options, rows))
        return rows

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", counted)

    def read(name, size=line, **options):
        traffic = {"backing": {name: LevelTraffic(read_bytes=size)}}
        return ledger.apply(None, traffic, (Scan(name, Affine(0), size),), **options)[0]

    read("prefix", 2 * line, record=True)
    read("x", record=True)
    selected = deepcopy(ledger.window)
    trial = ledger.window.fork()
    read("opaque", record=False, run_affine=False, trial_window=trial)
    assert ledger.window == selected
    full = trial.history["tagged"].program
    assert len(full) == 3
    read("x", record=False, trial_window=trial)

    # The opaque disturbance places two fresh lines in x's modulo set.
    # Its three total lines fit beside x in the fully associative reference.
    extents = {name: size for name, (size, _) in trial.allocations["tagged"].items()}
    bases = {name: base for name, (_, base) in trial.allocations["tagged"].items()}
    for (used, options, rows), expected_misses in zip(seen[-2:], (0, 1), strict=True):
        assert "prefix" not in used
        assert options["warmup"] == full[1:]
        comparator = {**options, "warmup": full}
        if "allocation_bases" in comparator:
            comparator["allocation_bases"] = bases
        assert rows == replay((Scan("x", Affine(0), line),), extents, **comparator)
        row, = rows
        assert (row.requests, row.compulsory, row.capacity) == (1, 0, expected_misses)

    untouched = ledger.window.fork()
    assert read("x", record=False, trial_window=untouched)["backing"]["x"].read_bytes == 0
    read("opaque", record=True, run_affine=False)
    assert ledger.window.history["tagged"].program == full
    assert read("x", record=True)["backing"]["x"].read_bytes == line

    # Repricing the selected trace does not run mapping candidates. It can
    # reuse every matching count certificate and bill the same backing reads.
    nominal = ledger.report()
    counter_calls = len(seen)
    ledger = CacheAccounting(hw, tensors, plan=PlanUse(plan, "policy_resolved", True, cache_comparison=True))
    read("prefix", 2 * line, record=True)
    read("x", record=True)
    read("opaque", record=True, run_affine=False)
    assert read("x", record=True)["backing"]["x"].read_bytes == line
    assert ledger.report() == nominal
    assert len(seen) == counter_calls


@pytest.mark.skipif(not os.environ.get("NW_CACHE_LAYER_CONDITIONS"),
                    reason="requires the pinned offline layer-condition environment")
def test_kerncraft_layer_condition_for_streaming_stencil():
    from importlib.metadata import version
    from types import SimpleNamespace

    from cachesim import Cache, CacheSimulator, MainMemory
    from kerncraft.cacheprediction import LayerConditionPredictor
    from kerncraft.kernel import KernelCode

    assert version("kerncraft") == "0.8.18"
    memory = MainMemory()
    cache = Cache("L1", 1, 4, 64, "LRU")
    memory.load_to(cache)
    memory.store_from(cache)
    sim = CacheSimulator(cache, memory)
    machine = SimpleNamespace(get_cachesim=lambda cores: sim)
    stencil = KernelCode(
        "double a[1024], b[1024]; "
        "for (int i = 1; i < 1023; ++i) b[i] = a[i-1] + a[i] + a[i+1];",
        machine, keep_intermediates=False)
    result = LayerConditionPredictor(stencil, machine).get_infos()
    print("streaming stencil layer condition", result["cache"])
    # Each iteration advances the two streams. Two of the three source
    # values are already in the layer and one destination is written.
    assert result["cache"][0]["hits"] == 2
    assert result["cache"][0]["misses"] == 2
    assert result["cache"][0]["evicts"] == 1


@pytest.mark.parametrize("field,value", [("line_bytes", 24), ("ways", 1.5), ("banks", True),
                                        ("write_allocate", 1), ("next_tier", [])])
def test_cache_geometry_names_malformed_field(field, value):
    from noblewoods.cache_tier import geometry

    config = dict(line_bytes=32, ways=2, banks=1, slices=1, replacement="lru", write_policy="write_back",
                  write_allocate=True, inclusivity="non_inclusive", next_tier="physical backing")
    config[field] = value
    with pytest.raises(ValueError, match=rf"hardware\.memory\.tagged\.cache\.{field}:"):
        geometry(config, 64, "hardware.memory.tagged.cache")


def test_fabric_cache_uses_its_array_clock_for_request_crossing():
    from dataclasses import replace
    from pathlib import Path

    from noblewoods.clock_domains import _clockable
    from noblewoods.design import _hardware_config, _read_design
    from noblewoods.spec import hardware_from_dict

    example = Path(__file__).resolve().parents[1] / "examples/design/on_die_tagged_cache.yaml"
    declaration, directory = _read_design(example)
    hw = hardware_from_dict(_hardware_config(declaration, directory))
    cache = next(level for level in hw.memory if level.kind == "cache")
    near = next(level for level in hw.memory if level.name == "scratch")
    clocks = hw.meta["_clock_domains"]
    assert cache.controller_pipeline["clock_ghz"] == 0.2
    assert clocks["controller:tagged"].ghz == 0.2
    assert near.controller_pipeline["clock_ghz"] == clocks["memory:scratch"].ceiling > 0.5

    fabric = hw.meta["fabric"]
    placed_tiers = {**fabric["memory"], "tagged": {**fabric["memory"]["tagged"], "bank_regions": 1}}
    placed = replace(hw, meta={**hw.meta, "fabric": {**fabric, "memory": placed_tiers}})
    ports = dict(_clockable(placed))
    assert ports["controller:tagged"][:2] == (0.2, 0.2)
    assert "memory:tagged" not in ports

    declaration["hardware"]["clock_domains"] = {"mode": "shared"}
    shared = hardware_from_dict(_hardware_config(declaration, directory))
    assert next(level for level in shared.memory if level.name == "scratch").controller_pipeline["clock_ghz"] == 0.5
    assert next(level for level in shared.memory if level.kind == "cache").controller_pipeline["clock_ghz"] == 0.2

    tagged = next(tier for tier in declaration["hardware"]["tiers"] if tier.get("kind") == "cache")
    tagged["arrays"]["address_bits"] = 17
    with pytest.raises(ValueError, match=r"hardware.memory.tagged.cache_array.address_bits"):
        hardware_from_dict(_hardware_config(declaration, directory))


@pytest.mark.skipif(not os.environ.get("NOBLEWOODS_HAYSTACK"), reason="requires the pinned HayStack executable")
def test_cache_window_carries_a_shared_allocation_and_opaque_access_clears_it():
    from noblewoods.cache_traffic import CacheAccounting, CacheWindow
    from noblewoods.ir import Access, AddressSpan, Op, Tensor
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

    organization = dict(line_bytes=32, ways=1, banks=1, slices=1, replacement="lru",
                        write_policy="write_back", write_allocate=True, inclusivity="non_inclusive",
                        next_tier="far")
    cache = MemoryLevel("near", 64, 32e9, 2, kind="cache", cache=organization, access_granularity_bytes=32)
    far = MemoryLevel("far", 256, 32e9, 4, staged_through=())
    hw = HardwareSpec("shared", [ComputeUnit("lane", "vector", 1, 1, flops_per_cycle=1)], [cache, far])
    window = CacheWindow()

    def run(name, direction, *, owner, spans=True, record=True):
        tensor = Tensor(name, "weight", 128, "int8")
        accounting = CacheAccounting(hw, {name: tensor}, window=window, shared_allocations={name: (owner, 128)})
        arguments = {f"{direction}_bytes": 4}
        op = Op(name, "gather", "decode", 0, "int8", accesses=(Access(tensor, **arguments),),
                ordered_spans=(AddressSpan(name, 0, 2, direction, count=2, stride_bytes=2),) if spans else ())
        output, _ = accounting.apply(op, {"far": {name: LevelTraffic(**arguments, random=True, row_bytes=2)}},
                                    record=record)
        return output

    assert run("before", "read", owner="same")["far"]["before"].read_bytes == 32
    # Renaming within the same compiled pool does not allocate a new line.
    assert run("after", "write", owner="same")["far"]["after"].read_bytes == 0
    assert run("after", "write", owner="same")["far"]["after"].write_bytes == 32
    # Candidate trials and writes to private copies do not change the selected history.
    assert run("private", "read", owner="other", spans=False, record=False)["far"]["private"].read_bytes == 4
    assert run("again", "read", owner="same")["far"]["again"].read_bytes == 0
    run("private", "read", owner="other", spans=False)
    assert run("again", "read", owner="same")["far"]["again"].read_bytes == 32


def test_ordered_spans_round_trip_and_rejects_an_out_of_range_access():
    from noblewoods.ir import Access, AddressSpan, Op, Tensor, Workload
    from noblewoods.run import workload_from_dict, workload_to_dict

    tensor = Tensor("rows", "embedding_table", 128, "int8")
    op = Op("gather", "gather", "decode", 0, "int8", accesses=(Access(tensor, read_bytes=4),),
            ordered_spans=(AddressSpan(tensor.name, 4, 2, "read", 2, 8),))
    workload = Workload("order", "decode", 1, 1, 1, [op])
    data = workload_to_dict(workload)
    assert workload_from_dict(data).ops[0].ordered_spans == op.ordered_spans
    data["ops"][0]["ordered_spans"][0]["stride_bytes"] = 128
    with pytest.raises(ValueError, match="ordered_spans.*exceeds"):
        workload_from_dict(data)


@pytest.mark.skipif(not os.environ.get("NOBLEWOODS_HAYSTACK"), reason="requires the pinned HayStack executable")
def test_placed_tagged_cache_pays_the_installed_data_branch():
    from pathlib import Path

    from noblewoods.design import _read_design, evaluate_config

    example = Path(__file__).resolve().parents[1] / "examples/design/on_die_tagged_cache.yaml"
    declaration, _ = _read_design(example)
    declaration["workload"]["model"] = str(example.with_suffix(".json"))

    def rect(x, y, width, height):
        return dict(x_mm=x, y_mm=y, width_mm=width, height_mm=height)

    placement = {"tagged": rect(6, 0, 4, 4), "scratch": rect(6, 4, 2, 2), "backing": rect(6, 6, 3, 2)}
    declaration["hardware"]["floorplan"] = {"dies": {"compute": {
        "width_mm": 10, "height_mm": 10, "blocks": {
            "array/0": rect(0, 0, 6, 10), **{f"sram/{name}/0/0": block for name, block in placement.items()},
        },
    }}}
    result = evaluate_config(declaration, detail=True)
    constraints = result["constraints"]
    assert constraints["hardware_cache"]["tagged"]["coverage"] == "modeled"
    assert constraints["energy_j_per_rank"]["link:tagged_sram_gap"] > 0
    assert result["results"]["step_time_s"] >= constraints["physical_floor"]["seconds"]


@pytest.mark.skipif(not os.environ.get("NOBLEWOODS_HAYSTACK"), reason="requires the pinned HayStack executable")
def test_package_cache_merges_rank_traffic_and_charges_the_shared_link():
    from noblewoods.cache_traffic import CacheAccounting
    from noblewoods.ir import Access, AddressSpan, Op, Tensor
    from noblewoods.mappers.base import LevelTraffic, transfer_times
    from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, SystemSpec

    organization = dict(line_bytes=32, ways=1, banks=1, slices=1, replacement="lru",
                        write_policy="write_back", write_allocate=True, inclusivity="non_inclusive",
                        next_tier="far")
    far = MemoryLevel("far", 256, 32e9, 4, staged_through=())
    tensor = Tensor("rows", "weight", 64, "int8")
    op = Op("read", "vector", "decode", 0, "int8", accesses=(Access(tensor, read_bytes=1),),
            ordered_spans=(AddressSpan("rows", 0, 1, "read"),))
    path = LinkModel("path", kind="interposer_25d", lanes=8, lane_rate_gbps=8, energy_pj_per_bit=1,
                     activity=0.5, wires_per_bit=1)
    for gap, hits in ((0, 0), (1, 1)):
        config = {**organization, "allocation_gap_lines": gap}
        cache = MemoryLevel("shared", 64, 32e9, 2, kind="cache", cache=config, scope="per_package",
                            access_granularity_bytes=32, location="package_25d", link="path",
                            stream_efficiency=1.0, io_included=False, staged_through=())
        hw = HardwareSpec("package cache", [ComputeUnit("lane", "vector", 1, 1, flops_per_cycle=1)], [cache, far],
                          links={"path": path}, system=SystemSpec(chips=2), meta={"chips_per_package": 2})
        hw.validate()
        ledger = CacheAccounting(hw, {"rows": tensor}, ranks=2)
        demands = {"far": {"rows": LevelTraffic(read_bytes=1)}}
        traffic, _ = ledger.apply(op, demands, record=True)
        assert transfer_times(hw, {"shared": traffic["shared"]}, 1.0)["link:path"] == (
            2 * traffic["shared"]["rows"].bytes / path.bandwidth_bytes_per_s)
        ledger.apply(op, demands, record=True)
        report = ledger.report()["shared"]
        assert report["merged_rank_streams"] == 2
        assert report["by_tensor_class"]["weight"]["read_hits"] == hits


@pytest.mark.skipif(not os.environ.get("NOBLEWOODS_HAYSTACK"), reason="requires the pinned HayStack executable")
def test_fixed_plan_reprices_cache_geometry_and_preserves_the_floor():
    from copy import deepcopy
    from pathlib import Path

    from noblewoods.design import _hardware_config, _read_design
    from noblewoods.evaluate import evaluate
    from noblewoods.fixed_plan import ReplayUnavailable, capture_plan
    from noblewoods.ir import Access, Op, Tensor, Workload
    from noblewoods.spec import hardware_from_dict

    example = Path(__file__).resolve().parents[1] / "examples/design/on_die_tagged_cache.yaml"
    declaration, directory = _read_design(example)
    large = hardware_from_dict(_hardware_config(declaration, directory))
    smaller = deepcopy(declaration)
    tagged = next(tier for tier in smaller["hardware"]["tiers"] if tier.get("kind") == "cache")
    tagged["size"] = tagged["cache"]["line_bytes"]
    tagged["cache"]["ways"] = 1
    small = hardware_from_dict(_hardware_config(smaller, directory))
    tensor = Tensor("shared", "weight", 128, "bf16")
    ops = [Op(name, "vector", "decode", 64, "bf16", accesses=(Access(tensor, read_bytes=128),),
              vector_ops={"add": 64}) for name in ("first", "second")]
    workload = Workload("repeat", "decode", 1, 1, 1, ops)

    base, plan = capture_plan(large, workload, pin={"shared": "backing"}, include_latency=True, floor_boundary={})
    trial = plan.replay(small, _pricing_only=True)
    assert trial.hardware_cache["tagged"]["by_tensor_class"]["weight"]["read_hits"] == 0
    assert base.hardware_cache["tagged"]["by_tensor_class"]["weight"]["read_hits"] == 2
    assert trial.step_time_s > base.step_time_s
    assert trial.step_time_s >= trial.physical_floor["seconds"]

    short_line = deepcopy(declaration)
    tagged = next(tier for tier in short_line["hardware"]["tiers"] if tier.get("kind") == "cache")
    tagged["cache"]["line_bytes"] //= 2
    short_line_hw = hardware_from_dict(_hardware_config(short_line, directory))
    with pytest.raises(ReplayUnavailable, match="clock handoffs"):
        plan.replay(short_line_hw, _pricing_only=True)
    short_line_result = evaluate(
        short_line_hw, workload, pin={"shared": "backing"}, include_latency=True, floor_boundary={}
    )
    events = short_line_result.hardware_cache["tagged"]["by_tensor_class"]["weight"]
    assert events["read_requests"] == 8
    assert events["read_hits"] == events["fill_reads"] == 4
    assert short_line_result.step_time_s >= short_line_result.physical_floor["seconds"]


def test_tagged_route_preserves_copy_staging_and_refuses_a_cache_as_workspace(monkeypatch):
    from dataclasses import replace

    from noblewoods.cache_stream import Demand
    from noblewoods.cache_traffic import CacheAccounting
    from noblewoods.evaluate import with_staging
    from noblewoods.ir import Access, Op, Tensor
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

    scratch = MemoryLevel("near", 64, 8e9, 2)
    tagged = MemoryLevel("tagged", 64, 8e9, 2, kind="cache", staged_through=(), access_granularity_bytes=32,
                         cache=dict(line_bytes=32, ways=2, banks=1, slices=1, next_tier="far",
                                    replacement="lru", write_allocate=True, write_policy="write_back",
                                    inclusivity="non_inclusive"))
    far = MemoryLevel("far", 128, 8e9, 2, staged_through=("near",), staging_buffer_bytes={"near": 32})
    hardware = HardwareSpec("cache and copy", [ComputeUnit("v", "vector", 1, 1, flops_per_cycle=1)],
                            [scratch, tagged, far])
    hardware.validate()
    bad = replace(far, staged_through=("tagged",), staging_buffer_bytes={"tagged": 32})
    with pytest.raises(ValueError, match="tagged"):
        replace(hardware, memory=[scratch, tagged, bad]).validate()
    included = replace(tagged, cache={**tagged.cache, "inclusivity": "inclusive"})
    with pytest.raises(ValueError, match="hardware.memory.tagged.cache.inclusivity"):
        replace(hardware, memory=[scratch, included, far]).validate()

    tensor = Tensor("data", "activation", 20, "int8")
    op = Op("read", "vector", "decode", 20, "int8", accesses=(Access(tensor, read_bytes=20),))
    traffic = with_staging(hardware, {"far": {tensor.name: LevelTraffic(read_bytes=20)}})
    monkeypatch.setattr("noblewoods.cache_traffic.count_affine",
                        lambda *_args, **_kwargs: (Demand(tensor.name, False, 1, 1, 0, 20),))
    modeled, _ = CacheAccounting(hardware, {tensor.name: tensor}).apply(op, traffic, record=True)
    assert modeled["near"] == {"data@far": LevelTraffic(read_bytes=20, write_bytes=20, staged=True,
                                                      staging_source=("data", "far"))}
    assert modeled["far"] == {"data": LevelTraffic(read_bytes=32, independent_lines=((32, 1, 0),))}
    assert modeled["tagged"] == {"data": LevelTraffic(read_bytes=32, write_bytes=32)}
