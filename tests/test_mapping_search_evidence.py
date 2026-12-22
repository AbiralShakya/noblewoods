from dataclasses import replace
from types import SimpleNamespace

import pytest

from vlsr.mappers.accelforge import accelforge_available
from vlsr.mappers.schedule_search import evaluate_schedules
from vlsr.run import run_point
from test_design_accelforge import _hardware, _pin_to_external
from test_evaluate_helpers import gemm, wl_of
from test_floorplan_regressions import design


def test_final_search_explores_a_joint_change_even_when_both_single_changes_lose():
    # The table is a complete two-stage objective. Take its minimum independently
    # of discovery order, including the pair that cannot be found by greedy descent.
    times = {(1, 1): 8, (1, 2): 9, (2, 1): 9, (2, 2): 4}
    program = wl_of([gemm(name, 1, 1, 1) for name in ("left", "right")])
    visited = []

    def price(hw, wl, *, mapper_options, _mapping_selection):
        choices = tuple(SimpleNamespace(tile={"m": tile}, loop_order=("m",), reserved_bytes={})
                        for tile in (1, 2))
        key = tuple(_mapping_selection.choose(op.name, choices, lambda plan: plan.tile["m"]).tile["m"]
                    for op in wl.ops)
        visited.append(key)
        return SimpleNamespace(feasible=True, step_time_s=times[key], system_energy_j=1, ops=[],
                               physical_floor=None, provenance={}, levels=[])

    result = evaluate_schedules(price, _hardware(), program, {"mapper_options": {"schedule_trials": 3}})
    assert set(visited) == set(times)
    assert result.step_time_s == min(times.values())
    assert set(result.provenance["mapping_search"]["selected_overrides"]) == {"left", "right"}


def test_final_trial_budget_is_independent_of_operation_names():
    def run(names):
        program = wl_of([gemm(name, 1, 1, 1) for name in names])

        def price(hw, wl, *, mapper_options, _mapping_selection):
            choices = tuple(SimpleNamespace(tile={"m": tile}, loop_order=("m",), reserved_bytes={})
                            for tile in (1, 2))
            first, second = [_mapping_selection.choose(op.name, choices, lambda plan: plan.tile["m"]).tile["m"]
                             for op in wl.ops]
            return SimpleNamespace(feasible=True, step_time_s=8 - (first - 1) * 4 + (second - 1),
                                   system_energy_j=1, physical_floor=None, levels=[], provenance={})

        return evaluate_schedules(price, _hardware(), program, {"mapper_options": {"schedule_trials": 1}})

    original, renamed = run(("a", "z")), run(("z", "a"))
    assert original.step_time_s == renamed.step_time_s == 4


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_serial_array_pin_adds_useful_mac_obligations_across_the_whole_step():
    hw = _hardware(count=2, shape=(1, 1))
    matrix = replace(hw.compute[0], rate_ceiling_ghz=1)
    hw = replace(hw, compute=[matrix, hw.compute[1]])
    first, second = [gemm(name, 1, 1, 2) for name in ("first", "second")]
    second = replace(second, deps=(first.name,))
    pin = {**_pin_to_external(first), **_pin_to_external(second)}
    constraints = [{"op": op.name, "array": "array/1", "tile": {"m": 1, "n": 1, "k": 1}}
                   for op in (first, second)]
    options = {"mapper": "accelforge", "mapper_options": {"schedule_search": "final",
                "constraints": constraints}, "pin": pin, "include_latency": False}
    report, _ = run_point(hw, wl_of([first, second]), options)
    for record in report.ops:
        plan = record.tile_plans[record.name]
        assert plan.array_slot == 1
        assert sum(a.count for a in plan.native_actions if a.component == "Mac") == 2
    # Two independent 1×1×2 products have four useful MACs. At 1 GHz each
    # 1×1 array issues one MAC/cycle. Two arrays supply 2 MAC/ns, but both
    # products target one array. The bound excludes fill and register loads.
    for trial in report.provenance["mapping_search"]["evaluated"]:
        floor = trial["physical_floor"]
        resources = floor["arithmetic"]
        assert resources["compute:mxu:mac"]["seconds"] == pytest.approx(2e-9)
        assert resources["compute:mxu:array/1:mac"]["required_work"] == 4
        assert resources["compute:mxu:array/1:mac"]["seconds"] == pytest.approx(4e-9)
        assert floor["seconds"] == pytest.approx(4e-9)
        assert trial["step_seconds"] >= floor["seconds"]


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_matrix_constraints_and_scoped_issues_are_stable_through_capture_and_replay():
    from vlsr.fixed_plan import capture_product
    from vlsr.mappers.native_plan_cache import native_plan_scope

    hw = _hardware(count=2, shape=(4, 4))
    matrix = replace(hw.compute[0], rate_ceiling_ghz=1, output_drain_rows_per_cycle=1,
                     dataflows=("weight_stationary", "output_stationary"),
                     dataflow_setup_cycles=0, dataflow_setup_energy_pj=0)
    hw = replace(hw, compute=[matrix, hw.compute[1]])
    first, second = [gemm(name, 2, 3, 5) for name in ("left", "right")]
    rules = [{"op": first.name, "array": "array/0", "dataflow": "weight_stationary",
              "tile": {"m": 2, "n": 3, "k": 4}, "loop_order": ["n", "m", "k"]},
             {"op": second.name, "array": "array/1", "dataflow": "output_stationary",
              "tile": {"m": 2, "n": 3, "k": 5}, "loop_order": ["m", "n", "k"]}]
    homes = {**_pin_to_external(first), **_pin_to_external(second)}
    options = {"mapper": "accelforge", "include_latency": False, "pin": homes,
               "mapper_options": {"coverage": "all", "schedule_search": "final", "constraints": rules}}

    def ledger(report):
        return {op.name: (op.tile_plans[op.name], op.terms_s, op.mapped_traffic, op.energy_by_component)
                for op in report.ops}

    with native_plan_scope():
        before, _ = run_point(hw, wl_of([first, second]), options)
        backward, _ = run_point(hw, wl_of([second, first]), options)
        (captured, _), product = capture_product(run_point, hw, wl_of([first, second]), options)
        replayed, _ = product.replay()
    assert ledger(before) == ledger(backward) == ledger(captured) == ledger(replayed)
    for op, rule in zip(before.ops, rules):
        plan = op.tile_plans[op.name]
        assert plan.array_slot == int(rule["array"].split("/")[-1])
        assert plan.dataflow == rule["dataflow"]
        assert plan.loop_order == tuple(rule["loop_order"])
        assert op.bytes_by_level["dram"] == (2 * 5 + 5 * 3 + 2 * 3) * 2
        assert sum(a.count for a in plan.native_actions if a.component == "Mac") == 30

    # Intervene on the one declared issue clock with names and geometry fixed.
    changed = replace(hw, compute=[replace(matrix, freq_ghz=0.5), hw.compute[1]])
    slow = product.evaluations[0].replay(changed)
    for original, repriced in zip(captured.ops, slow.ops):
        assert original.tile_plans == repriced.tile_plans
        assert original.mapped_traffic == repriced.mapped_traffic
        assert original.energy_by_component == repriced.energy_by_component
        assert repriced.terms_s["compute:mxu"] == pytest.approx(2 * original.terms_s["compute:mxu"])


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("reverse", [False, True])
def test_addressed_copy_tape_and_burst_counts_survive_fixed_replay(reverse):
    from vlsr.fixed_plan import capture_product
    from vlsr.ir import Access, Op, Tensor, VectorAccess
    from vlsr.run import load_hw

    hw = load_hw("fabric_hbm")
    copies = []
    placement = []
    for i, (read_pc, write_pc) in enumerate(((2, 0), (0, 2))):
        source = Tensor(f"source{i}", "activation", 64, "bf16")
        target = replace(source, name=f"target{i}")
        copies.append(Op(f"copy{i}", "vector", "decode", 0, "bf16",
                         (Access(source, 32), Access(target, write_bytes=32)), m=1, n=16,
                         vector_schedule="copy", vector_accesses=(
                             VectorAccess(0, "read", "mn", offset_bytes=32),
                             VectorAccess(1, "write", "mn"))))
        for tensor, pc in ((source, read_pc), (target, write_pc)):
            placement.append({"tensor": tensor.name, "level": "hbm", "slices": [
                {"start_bytes": 0, "stop_bytes": 64, "stripe_bytes": 64, "pseudochannels": [pc]}]})
    if reverse:
        copies.reverse()
        placement.reverse()
    options = {"mapper": "accelforge", "placement": placement,
               "mapper_options": {"coverage": "all", "schedule_search": "final", "schedule_trials": 2}}
    (report, _), product = capture_product(run_point, hw, wl_of(copies), options)
    replayed, _ = product.replay()
    assert replayed.dram_timing == report.dram_timing
    assert replayed.step_time_s == report.step_time_s
    assert replayed.system_energy_j == report.system_energy_j
    assert report.dram_timing["hbm"]["addressed_commands"]["counts"]["read"] == 2
    assert report.dram_timing["hbm"]["addressed_commands"]["counts"]["write"] == 2
    for selected, priced in zip(report.ops, replayed.ops):
        assert selected.vector_search_members == (selected.name,)
        assert selected.mapped_traffic == priced.mapped_traffic
        assert selected.addressed_request_order == priced.addressed_request_order
        tier = selected.mapped_traffic["hbm"]
        i = int(selected.name[-1])
        read, write = tier[f"source{i}"], tier[f"target{i}"]
        assert (read.read_bytes, write.write_bytes) == (32, 32)
        assert tuple(row[0] for row in read.dram_extents) == ((2, 0)[i],)
        assert tuple(row[0] for row in write.dram_extents) == ((0, 2)[i],)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_addressed_matrix_shapes_reprice_each_region_layout_in_both_orders():
    from vlsr.ir import AddressSpan

    hw = _hardware(count=2, shape=(8, 8))
    local = replace(hw.memory[0], addressable_regions=2, bandwidth_bytes_per_s=4e9, access_granularity_bytes=2)
    hw = replace(hw, memory=[local, hw.memory[1]])
    ops = []
    for name in ("packed", "split"):
        op = gemm(name, 2, 3, 5)
        ops.append(replace(op, ordered_spans=tuple(
            AddressSpan(a.tensor.name, 0, a.tensor.bytes, "read" if a.read_bytes else "write")
            for a in op.accesses
        )))
    placement = [{"tensor": a.tensor.name, "level": "sram", "slices": [{
        "start_bytes": 0, "stop_bytes": a.tensor.bytes, "stripe_bytes": a.tensor.bytes,
        "regions": [i % 2 if op.name == "split" else 0],
    }]} for op in ops for i, a in enumerate(op.accesses)]
    expected = {}
    for op in ops:
        rules = [row for row in placement if row["tensor"] in {a.tensor.name for a in op.accesses}]
        alone, _ = run_point(hw, wl_of([op]), {"mapper": "accelforge", "include_latency": False, "placement": rules})
        expected[op.name], = alone.ops
    for ordered in (ops, list(reversed(ops))):
        report, _ = run_point(hw, wl_of(ordered), {
            "mapper": "accelforge", "include_latency": False, "placement": placement})
        assert report.options["mapping_cache"] == {"hits": 0, "misses": 2}
        for item in report.ops:
            reference = expected[item.name]
            assert item.tile_plans == reference.tile_plans
            assert item.bytes_by_level == reference.bytes_by_level == {"sram": 62}
            assert item.terms_s == reference.terms_s
            assert item.energy_by_component == reference.energy_by_component

    # An addressed tensor does not change the candidate pricing of GEMMs
    # whose operands have no address rules and do not use a hardware cache.
    ordinary = [gemm(f"ordinary{i}", 2, 3, 5) for i in range(2)]
    combined, _ = run_point(hw, wl_of([*ops, *ordinary]), {
        "mapper": "accelforge", "include_latency": False, "placement": placement})
    assert combined.options["mapping_cache"] == {"hits": 1, "misses": 3}


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_detailed_design_displays_the_same_final_trial_as_json(design, tmp_path):
    from vlsr.run import save_workload

    program = wl_of([gemm("projection", 2, 3, 5)])
    path = tmp_path / "schedule.json"
    save_workload(program, path)
    point, console = design({"hardware": "fabric_hbm", "workload": {"model": path.name},
                             "options": {"mapper_options": {"schedule_search": "final", "schedule_trials": 2}}},
                            args=("--detail",))
    assert point["constraints"]["mapping"]["native_gemms"] == 1
    search = point["constraints"]["mapping"]["schedule_search"]
    assert f"{len(search['evaluated']) - 1} of 2 alternate trials" in console
    for trial in search["evaluated"]:
        assert trial["feasible"]
        assert f"{trial['step_seconds']:.9g} s" in console
        assert f"floor {trial['physical_floor']['seconds']:.9g} s" in console
