"""Memory reservations, traffic energy, and link accounting for fabric evaluation."""

import dataclasses

import pytest

from noblewoods.evaluate import evaluate, plan_residency
from noblewoods.fabric_collectives import register
from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers import CapacityError
from noblewoods.spec import Interconnect, MemoryLevel, SystemSpec

from test_evaluate_helpers import toy_hw, wl_of


def fabric_hw(local: MemoryLevel, bulk: MemoryLevel, *, classes=None):
    base = toy_hw()
    matrix, vector = base.compute
    meta = {
        **base.meta,
        "fabric": {"name": "fabric fixture"},
        "residency": {"bank_stripe_bytes": {"sram": 8}, "allowed_classes": classes or {}},
    }
    return dataclasses.replace(base, memory=[dataclasses.replace(local, technology="sram"), bulk], meta=meta,
                               compute=[dataclasses.replace(matrix, count=2, shape=(2, 2)), vector]).validate()


def test_staging_reserves_storage_before_resident_kv():
    base = toy_hw()
    local, bulk = base.memory
    hw = fabric_hw(dataclasses.replace(local, capacity_bytes=64), dataclasses.replace(
        bulk, staged_through=("sram",), staging_buffer_bytes={"sram": 16}))
    kv = Tensor("cache", "kv_cache", 56, "int8")
    w = Tensor("weight", "weight", 128, "int8")
    wl = wl_of([Op("fetch", "vector", "decode", 1, "int8", (Access(kv, 56), Access(w, 128)),
                   vector_ops={"add": 1})])

    report = evaluate(hw, wl)
    assert report.levels[0].used_bytes == 0
    assert report.levels[0].reserved_staging_bytes == 16
    assert report.levels[0].bytes_moved == 2 * (56 + 128)
    assert report.levels[1].used_bytes == 56 + 128
    assert {r.tensor: r.level for r in report.residency} == {"cache": "dram", "weight": "dram"}
    with pytest.raises(CapacityError, match="48 B free after reserving 16 B"):
        evaluate(hw, wl, pin={"cache": "sram"})
    unpriced = evaluate(hw, wl, exclude_terms=["staging"])
    assert unpriced.levels[0].reserved_staging_bytes == 16
    assert unpriced.levels[0].bytes_moved == 0
    assert unpriced.residency == report.residency


def test_fused_scratch_reserves_peak_overlapping_tiles():
    base = toy_hw()
    local, bulk = base.memory
    hw = fabric_hw(dataclasses.replace(local, capacity_bytes=80), bulk)
    cache = Tensor("cache", "kv_cache", 24, "int8")
    scores = Tensor("scores", "activation", 64, "fp32", transient=True)
    probs = Tensor("probs", "activation", 64, "fp32", transient=True)
    wl = wl_of([
        Op("scores", "vector", "decode", 1, "fp32", (Access(cache, 24), Access(scores, write_bytes=64)),
           vector_ops={"add": 1}, fusion_group="L0.attention"),
        Op("softmax", "vector", "decode", 1, "fp32", (Access(scores, 64), Access(probs, write_bytes=64)),
           vector_ops={"exp": 1}, fusion_group="L0.attention"),
        Op("consume", "vector", "decode", 1, "fp32", (Access(probs, 64),),
           vector_ops={"add": 1}, fusion_group="L0.attention"),
    ])

    report = evaluate(hw, wl)
    # Two 2x2 arrays give eight FP32 elements/tile. Scores and probabilities
    # are both live during softmax, so this kernel needs 64 B in local SRAM.
    assert report.levels[0].reserved_scratch_bytes == 2 * (2 * 2 * 2 * 4)
    assert report.levels[0].used_bytes == 0
    assert report.levels[1].used_bytes == 24
    assert {r.tensor for r in report.residency if r.is_transient} == {"scores", "probs"}
    invalid = dataclasses.replace(hw, memory=[dataclasses.replace(hw.memory[0], location="off_package"), bulk])
    with pytest.raises(ValueError, match="compute-local on-die SRAM"):
        evaluate(invalid, wl)


def test_class_restrictions_apply_to_pins_preferences_and_caller():
    base = toy_hw()
    hw = fabric_hw(*base.memory, classes={"sram": ["activation"]})
    weight = Tensor("weight", "weight", 8, "int8")
    wl = wl_of([Op("read", "vector", "decode", 1, "int8", (Access(weight, 8),), vector_ops={"add": 1})])
    with pytest.raises(CapacityError, match="class 'weight', which tier 'sram' excludes"):
        plan_residency(hw, wl, pin={"weight": "sram"}, allowed_classes={"sram": ["weight"]})
    assert plan_residency(hw, wl, preferred={"weight": ["sram", "dram"]})[0] == {"weight": "dram"}


def test_read_write_and_gather_use_their_actual_energy_boundaries():
    # The access has three 300 B rows. Each rounds to 320 B and crosses two
    # 256 B channel stripes. Each stripe opens a 2048 B page.
    base = toy_hw()
    local, bulk = base.memory
    hw = fabric_hw(dataclasses.replace(local, energy_pj_per_bit=0.1, write_energy_pj_per_bit=0.2),
                   dataclasses.replace(bulk, energy_pj_per_bit=0.5, write_energy_pj_per_bit=0.8,
                                       activation_energy_pj_per_page=1000, activation_page_bytes=2048,
                                       channel_interleave_bytes=256),
                   classes={"sram": ["activation"]})
    table = Tensor("table", "embedding_table", 8192, "int8")
    act = Tensor("activation", "activation", 900, "int8")
    read = Op("gather", "gather", "decode", 0, "int8", (Access(table, 900), Access(act, write_bytes=900)),
              gather_rows=3, gather_row_bytes=300)
    wl = wl_of([read])
    result = evaluate(hw, wl)
    assert result.energy_by_component["memory:dram"] == pytest.approx(
        (3 * 320 * 8 * 0.5 + 3 * 2 * 1000) * 1e-12)
    assert result.energy_by_component["memory:sram"] == pytest.approx(900 * 8 * 0.2e-12)


def test_single_path_collective_accounting_and_system_default():
    ic = Interconnect(topology="ring", link_bandwidth_bytes_per_s=10e9, links_per_chip=1,
                      energy_pj_per_bit=2, latency_us=1)
    system = SystemSpec(2, ic, "specified", {"chips": "two ranks"})
    assert system.source == "specified"
    assert not system.collective_hierarchy
    a, b = toy_hw(), toy_hw()
    assert a.system.collective_hierarchy is not b.system.collective_hierarchy
    hw = dataclasses.replace(a, system=system)
    op = Op("reduce", "collective", "decode", 0, "bf16", collective="all_reduce", collective_bytes=1000)
    result = evaluate(hw, wl_of([op], parallelism={"tp": 2}))
    path = result.ops[0].collective_by_link["ring"]
    assert path["wire_bytes"] == pytest.approx(1000)
    assert path["seconds"] == pytest.approx(2e-6 + 1000 / 10e9)
    assert path["energy_j"] == pytest.approx(1000 * 8 * 2e-12)


def test_two_package_collective_separates_each_physical_path():
    register()
    inside = Interconnect(topology="ring", link_bandwidth_bytes_per_s=100e9, links_per_chip=1,
                          energy_pj_per_bit=0.5, latency_us=0.1)
    outside = Interconnect(topology="ring", link_bandwidth_bytes_per_s=25e9, links_per_chip=1,
                           energy_pj_per_bit=2, latency_us=1)
    system = SystemSpec(4, outside, collective_hierarchy={
        "ranks_per_package": 2, "within": dataclasses.asdict(inside)})
    hw = dataclasses.replace(toy_hw(), system=system)
    op = Op("reduce", "collective", "decode", 0, "bf16", collective="all_reduce", collective_bytes=1024)
    result = evaluate(hw, wl_of([op], parallelism={"tp": 4}), backends={"collective": "fabric_hierarchy"})
    paths = result.ops[0].collective_by_link
    assert paths["within"]["wire_bytes"] == 1024
    assert paths["within"]["seconds"] == pytest.approx(2 * (0.1e-6 + 512 / 100e9))
    assert paths["within"]["energy_j"] == pytest.approx(1024 * 8 * 0.5e-12)
    assert paths["between"]["wire_bytes"] == 512
    assert paths["between"]["seconds"] == pytest.approx(2e-6 + 512 / 25e9)
    assert paths["between"]["energy_j"] == pytest.approx(512 * 8 * 2e-12)
    assert result.step_time_s == pytest.approx(sum(p["seconds"] for p in paths.values()))


def test_unplaced_pipeline_and_partial_torus_groups_refuse_fabric_rates():
    base = toy_hw()
    hw = fabric_hw(*base.memory)
    op = Op("reduce", "collective", "decode", 0, "bf16", collective="all_reduce", collective_bytes=1000)
    torus = Interconnect(topology="torus2d", link_bandwidth_bytes_per_s=10e9, links_per_chip=4,
                         energy_pj_per_bit=2, latency_us=1, dims=(16, 16))
    hw = dataclasses.replace(hw, system=SystemSpec(256, torus))
    with pytest.raises(ValueError, match="every pipeline stage"):
        evaluate(hw, wl_of([op], parallelism={"tp": 3, "pp": 2}))
    with pytest.raises(ValueError, match="3 collective ranks on a torus2d with 256 installed ranks"):
        evaluate(hw, wl_of([op], parallelism={"tp": 3}))
