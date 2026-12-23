"""Physical and public-entry-point regressions for rated installations."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest
import yaml

from vlsr.backends import hotspot
from vlsr.cli import main
from vlsr.design import evaluate_config, inspect_config
from vlsr.ir import Access, Op, Tensor, Workload
from vlsr.mappers.accelforge import accelforge_available
from vlsr.run import load_hw, save_workload
from vlsr.serving_thermal import ASSUMED_BOUNDARY
from vlsr.spec import hardware_from_dict
from test_rate_hardware import _bare, _rates


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "design"
GPU = ROOT / "validation" / "gpu" / "design"
ASSUMPTION = "Declared independent ports of the hypothetical device."


@pytest.mark.parametrize(("card", "external"), [("a100_pcie_80gb", "hbm"), ("rtx3070", "dram")])
@pytest.mark.parametrize("asserted", [False, True])
def test_rated_controller_discloses_the_priced_fifo(tmp_path, capsys, card, external, asserted):
    hardware = yaml.safe_load((GPU / f"{card}.yaml").read_text())
    field = f"memory.{external}.controller_pipeline.clock_crossing.receiving_cycles"
    if asserted:
        hardware["asserted"][field] = {"value": 2, "scope": external, "source": "Declared FIFO phase"}
    design = {"hardware": hardware, "workload": {"model": str(EXAMPLES / "causal_attention.json")},
              "placement": [{"class": "kv_cache", "level": external}]}
    point = tmp_path / "fifo.json"
    point.write_text(json.dumps(design))
    inspected = inspect_config(point)
    result = evaluate_config(point, detail=True)
    tier, = (row for row in inspected["memory"] if row["name"] == external)
    expected = tier["controller_pipeline"]["clock_crossing"]
    assert inspected["fabric"]["memory"][external]["controller_pipeline"]["clock_crossing"] == expected
    assert result["hardware"]["memory"][external]["controller_pipeline"]["clock_crossing"] == expected
    cycles = 2 if asserted or card == "a100_pcie_80gb" else 2.5
    assert expected["receiving_cycles"] == cycles
    if asserted:
        assert expected["source"] == "asserted (user): Declared FIFO phase"
    for args in (["--inspect"], []):
        assert main(["design", str(point), *args]) == 0
        assert f"FIFO crossing {cycles:g} receiving cycles. {expected['source']}" in capsys.readouterr().out
    trace = next(path["stages"] for op in result["report"]["ops"]
                 for path in op["memory_completion"]["paths"]
                 if path["tier"] == external and path["direction"] == "read")
    index = next(i for i, row in enumerate(trace) if row["component"] == f"{external} request clock crossing")
    prior = trace[index - 1]["first_beat_s"] if index else 0
    assert (trace[index]["first_beat_s"] - prior) * trace[index]["clock_ghz"] * 1e9 == pytest.approx(cycles)


def _vector_hardware():
    hw = _rates(_bare())
    hw["compute"] = [{"name": "lanes", "kind": "vector", "freq_ghz": 1, "vector_rates": {"add": 16},
                      "energy_pj_per_vector_op": {"add": 1000}, "leakage_w": 0, "assertion": ASSUMPTION}]
    hw["memory"][0].update(bandwidth="512GB/s", energy_pj_per_bit=0)
    return hw


def _table(tmp_path, *, writes=0, classes=None, untyped=False):
    data = Tensor("data", "activation", 64, "bf16")
    ops = {} if untyped else (classes or {"add": 16})
    op = Op("update", "vector", "decode", sum(ops.values()) or 16, "bf16",
            (Access(data, 64, writes),), vector_ops=ops)
    path = tmp_path / "ops.json"
    save_workload(Workload("port", "decode", 1, 1, 1, [op]), path)
    return str(path)


def _evaluate(hw, table, **cfg):
    return evaluate_config({"hardware": hw, "workload": {"model": table}, **cfg}, detail=True)


def _link():
    return {"kind": "wire_2d", "lanes": 64, "lane_rate_gbps": 8, "wires_per_bit": 1,
            "assertion": ASSUMPTION}


def test_marginal_value_of_asserted_gpu_l2_rate(tmp_path, capsys):
    hw = yaml.safe_load((GPU / "a100_pcie_80gb.yaml").read_text())
    field = "memory.l2.bandwidth"
    assertion = hw["asserted"][field]
    assertion.update(value="10GB/s", source="Deliberately constrained L2 port for the rate comparison.")
    design = {"hardware": hw, "workload": {"model": str(EXAMPLES / "causal_attention.json")},
              "options": {"include_latency": False}}
    path, output = tmp_path / "design.yaml", tmp_path / "result.json"
    path.write_text(yaml.safe_dump(design))
    assert main(["design", str(path), "--marginal", "--detail", "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())

    base = evaluate_config(path, detail=True)
    assert result["results"] == json.loads(json.dumps(base["results"]))
    asserted = result["results"]["asserted"][field]
    assert asserted["classification"] == "asserted (user)" and asserted["scope"] == "memory.l2"
    assert asserted["sensitivity"]["tokens_per_s"] > 0
    payload = result["constraints"]["bytes_moved_by_tier"]
    assert payload["l2"] == 2 * payload["hbm"] == 4096
    assert result["results"]["host_issue_s"] == pytest.approx(3.76e-6)

    row = next(row for row in result["marginal_value"]["rows"] if row["physical_id"] == "l2")
    assert row["knob"] == asserted["field"] and row["installed"] == 10
    outcomes = row["views"]["policy_resolved"]["increase"]["objectives"]
    throughput = outcomes["throughput"]
    assert throughput["status"] == "exact" and "memory:l2" in throughput["binding_path"]
    assert throughput["d_seconds_d_unit"] == pytest.approx(-payload["l2"] / (1e9 * row["installed"]**2))
    endpoint = throughput["endpoint"]
    assertion["value"] = f"{endpoint['installed']}GB/s"
    faster = _evaluate(hw, design["workload"]["model"], options=design["options"])
    assert faster["results"]["step_time_s"] == pytest.approx(endpoint["seconds"], abs=0)
    assert faster["constraints"]["bytes_moved_by_tier"] == payload
    console = capsys.readouterr().out
    assert "asserted (user)" in console and "SRAM service rate (l2)" in console


# The decode digests charge the attention softmax one reciprocal per query row, not a divide per score
# (workloads/builders.py).
@pytest.mark.parametrize(("card", "attention", "decode"), [
    ("a100_pcie_80gb", "989c2ade5c15f1f962786a20344eb25849cb6d6058f3e9f2430f4194125518b8",
     "a9f025afb51c0b703b758bfe7f53f58ef83031fa1c014d021c691f3b3d5523ba"),
    ("rtx3070", "2032a60d1f01d7ed3ef687c828cb461b074d6149fdad9c1415750ba2a35a9980",
     "4018fbaf9e3c7ac99fe509cae904c5a278c565d05d25f3e49bff81c24bd724e4"),
])
@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_gpu_prediction_ledger_replays_compatibility_reference(tmp_path, card, attention, decode):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "llama", "hidden_size": 128, "intermediate_size": 256,
                                 "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                                 "vocab_size": 128, "max_position_embeddings": 256, "tie_word_embeddings": False}))
    reference = yaml.safe_load((GPU / f"{card}.yaml").read_text())
    # Compare the direct-DRAM, device-only operating point to the fixed reference.
    reference["memory"] = [tier for tier in reference["memory"] if tier["name"] != "l2"]
    external = reference["memory"][-1]
    external["staged_through"] = []
    external.pop("staging_buffer_bytes")
    external["assumptions"].pop("staging_buffer_bytes.l2")
    reference["meta"]["residency"]["allowed_classes"].pop("l2")
    reference["asserted"].pop("memory.l2.bandwidth")
    reference["asserted"].pop("dispatch.host_submit_time")
    reference["fusion"].pop("analytical_attention", None)
    if "hbm_attachment" in reference.get("links", {}):
        reference.pop("links")
        for field in ("link", "io_included", "request_path", "initial_row_state", "controller_scenarios"):
            external.pop(field)
        # The reference keeps the device's recorded timing table without the later source citation.
        external["dram_timing_overrides"] = {"device_record": external["dram_timing_overrides"]["device_record"]}
        external["assumptions"].pop("initial_row_state")
        for field in ("initial_row_state", "controller_scenarios.fast.descriptor_bytes",
                      "controller_scenarios.fast.gear_ck"):
            external["evidence"].pop(field)
        for field in ("latency_ns", "write_latency_ns"):
            reference["memory"][0].pop(field)
            reference["memory"][0]["evidence"].pop(field)
    workload = {"model": str(model), "phase": "decode", "context": 77, "batch": 1,
                "build": {"sampling_implementation": "streaming"},           # the sampler of the recorded reference
                "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
    options = {"mapper_options": {"coverage": "contractions"}}
    # Both cards share the same workload reads for each replay mode.
    attention_reads = "d9bd7e5d6a75dc8997115f7d4f6af1a06c9bc1daf2b151380b62608d673f3a17"
    decode_reads = "ca02c6fd93340d2b93ac12c1cf5c5b7487ba83eb84e3f62a1d7fe6256c9b20e2"
    for mode, expected in (("attention", attention), ("decode", decode), ("graph", decode)):
        if mode == "graph":
            result = evaluate_config({"pools": {"card": {"hardware": reference}},
                                      "stages": [{"name": "forward", "pool": "card", "workload": workload}],
                                      "schedule": {"policy": "sequential", "requests": {"decode_tokens": 1}},
                                      "options": options},
                                     detail=True)
            report, constraints = result["detail"]["forward"], result["stages"][0]["constraints"]
        else:
            call = {"model": str(EXAMPLES / "causal_attention.json")} if mode == "attention" else workload
            result = evaluate_config({"hardware": reference, "workload": call, "options": options}, detail=True)
            report, constraints = result["report"], result["constraints"]
        # Preserve the original residency schema in the compatibility digest.
        residency = report["residency"]
        placement = [{key: value for key, value in entry.items() if key != "read_bytes"} for entry in residency]
        read_bytes = {entry["tensor"]: entry["read_bytes"] for entry in residency}
        assert len(read_bytes) == len(residency)
        read_digest = sha256(json.dumps(read_bytes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert read_digest == (attention_reads if mode == "attention" else decode_reads)
        # Indexed reads report the vector datapath intake that takes the delivered rows: one FP32 value per
        # lane per cycle, the unit's widest stated rate at its clock. It is a reported upper-bound term that the
        # memory service dominates here, so it is checked on its own and kept out of the frozen digest.
        terms = [{key: value for key, value in op["terms_s"].items() if not key.startswith("logic_ingress:")}
                 for op in report["ops"]]
        intake = {op["name"]: op["terms_s"]["logic_ingress:cuda_cores"] for op in report["ops"]
                  if "logic_ingress:cuda_cores" in op["terms_s"]}
        assert all(len(op["terms_s"]) - len(kept) == (op["name"] in intake) for op, kept in zip(report["ops"], terms))
        assert set(intake) == (set() if mode == "attention" else {
            "embed", "sample.max.0.load", "sample.sum.0.load", "sample.sum.0.accumulate", "sample.select.0.load"})
        lanes = next(unit for unit in reference["compute"] if unit["name"] == "cuda_cores")
        lane_bytes_per_s = lanes["count"] * max(lanes["vector_rates"].values()) * 4 * lanes["freq_ghz"] * 1e9
        for op in report["ops"]:
            if op["name"] in intake:
                delivered = intake[op["name"]] * lane_bytes_per_s
                assert delivered == pytest.approx(round(delivered / 4) * 4) and 4 <= delivered <= sum(
                    op["bytes_by_level"].values())
                assert intake[op["name"]] < op["time_s"] == max(terms[report["ops"].index(op)].values())
        # Where a controller's physical qualification is unresolved, its routed stages are charged and the item
        # is disclosed as an estimate rather than missing. The frozen digest records the union as missing.
        completion = dict(constraints["memory_completion"])
        estimated = completion.pop("estimated", [])
        tier = next(tier for tier in hardware_from_dict(deepcopy(reference)).memory if tier.name == external["name"])
        assert estimated == ([f"memory.{tier.name}.controller_physical_implementation"]
                             if tier.controller_pipeline.get("qualification") == "unresolved" else [])
        assert completion["status"] == "incomplete" and not set(estimated) & set(completion["missing"])
        completion["missing"] = sorted({*completion["missing"], *estimated})
        signature = {
            "ops": [{key: (kept if key == "terms_s" else op.get(key))
                     for key in ("name", "ops", "time_s", "terms_s", "bytes_by_level", "model", "physical_floor")}
                    for op, kept in zip(report["ops"], terms)],
            "coverage": {key: completion if key == "memory_completion" else constraints.get(key) for key in
                         ("capacity_bytes", "dram_timing", "resident_bytes_by_class", "critical_path_seconds",
                          "mapping", "physical_floor", "clock_limited_by", "memory_completion")},
            "placement": placement, "steps": report["step_time_s"], "clocks": report["effective_clock_ghz"],
        }
        assert sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == expected
        assert result["results"]["tokens_per_j"] is None


@pytest.mark.parametrize(("card", "external", "capacity", "rate", "read_ceiling", "submit_us"), [
    ("a100_pcie_80gb", "hbm", 40 * 2**20, 3.87e12, 7.2192e12, 3.76),
    ("rtx3070", "dram", 4 * 2**20, 8.96e11, None, 2.618),
])
def test_product_global_tier_and_host_submission_use_common_ledger(
        card, external, capacity, rate, read_ceiling, submit_us):
    profile = str(GPU / f"{card}.yaml")
    hw = load_hw(profile)
    tier = hw.memory[1]
    assert [level.name for level in hw.memory] == ["smem", "l2", external]
    assert hw.memory[-1].staged_through == (tier.name,)
    assert tier.capacity_bytes == capacity
    assert tier.read_ceiling_bytes_per_s == read_ceiling
    assert tier.bandwidth_bytes_per_s == rate

    result = _evaluate(profile, str(EXAMPLES / "causal_attention.json"))
    constraints, report = result["constraints"], result["report"]
    assert constraints["capacity_bytes"]["l2"]["reserved_staging"] == capacity
    assert "l2" not in constraints["resident_bytes_by_class"]
    for kernel in report["ops"]:
        ledger = kernel["bytes_by_level"]
        if ledger.get(external):
            assert ledger["l2"] == 2 * ledger[external]
            assert kernel["terms_s"]["memory:l2"] == pytest.approx(ledger["l2"] / rate, abs=0)
            assert "memory.l2.energy_pj_per_bit" in kernel["missing_energy"]
    assert report["host_issue_s"] == pytest.approx(submit_us * 1e-6)
    assert report["step_time_s"] >= report["host_issue_s"]
    assert result["results"]["tokens_per_j"] is None
    assertions = result["results"]["asserted"]
    assert assertions["memory.l2.bandwidth"]["scope"] == "memory.l2"
    launch = assertions["dispatch.host_submit_time"]
    assert launch["source"] and launch["sensitivity"]["tokens_per_s"] < 0
    assert launch["reference"]["step_time_s"] < report["step_time_s"]


@pytest.mark.parametrize("field", ["lanes", "lane_rate_gbps", "wires_per_bit"])
@pytest.mark.parametrize("value", [-1, 0, float("inf"), float("nan")])
@pytest.mark.parametrize("canonical", [True, False])
def test_serial_link_rejects_invalid_physical_values(field, value, canonical):
    hw = _vector_hardware()
    hw["links"] = {"wire": {**_link(), "energy_pj_per_bit": None, field: value}}
    hw["memory"][0].update(link="wire", io_included=False)
    if not canonical:
        for key in ("format", "limitations"):
            hw.pop(key)
        hw["compute"][0].pop("assertion")
        hw["memory"][0].pop("attachment")
        hw["links"]["wire"].pop("assertion")
    with pytest.raises(ValueError, match=rf"hardware.links.wire.*{field}"):
        hardware_from_dict(hw)


@pytest.mark.parametrize("value", [0, -1, 1.5, float("nan")])
@pytest.mark.parametrize("canonical", [True, False])
@pytest.mark.parametrize("location", ["system", "meta"])
def test_installed_counts_never_coerce(location, value, canonical):
    bare = _bare()
    field = "chips_per_package" if location == "meta" else "chips"
    hw = _rates(bare) if canonical else bare
    hw[location] = {field: value, **({"assertion": ASSUMPTION} if canonical else {})}
    with pytest.raises(ValueError, match=rf"hardware.{location}.{field}"):
        hardware_from_dict(hw)


def test_duplex_and_shared_hops_charge_the_declared_directions(tmp_path):
    hw = _vector_hardware()
    hw["compute"][0]["vector_rates"]["add"] = 64
    hw["memory"][0].update(link="wire", io_included=False)
    hw["links"] = {"wire": _link()}
    table = _table(tmp_path, writes=64)
    for shared, elapsed in ((False, 1e-9), (True, 2e-9)):
        hw["links"]["wire"]["shared_directions"] = shared
        result = _evaluate(hw, table)
        assert result["report"]["ops"][0]["terms_s"]["link:wire"] == elapsed
        assert result["constraints"]["physical_floor"]["seconds"] == elapsed
    del hw["links"]["wire"]["lane_rate_gbps"]
    with pytest.raises(ValueError, match=r"hardware.links.wire.lane_rate_gbps"):
        _evaluate(hw, table)


def test_staging_reserves_the_receiving_tier(tmp_path):
    hw = _vector_hardware()
    near = hw["memory"][0]
    far = {**near, "name": "far", "staged_through": ["store"]}
    hw["memory"].append(far)
    table = _table(tmp_path)
    placement = [{"class": "activation", "level": "far"}]
    with pytest.raises(ValueError, match=r"hardware.memory.far.staging_buffer_bytes.store"):
        _evaluate(hw, table, placement=placement)
    far["staging_buffer_bytes"] = {"store": 128}
    result = _evaluate(hw, table, placement=placement)
    assert result["constraints"]["capacity_bytes"]["store"]["reserved_staging"] == 128
    assert result["report"]["ops"][0]["bytes_by_level"]["store"] == 128


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("hotspot_default")
def test_routed_sparse_stage_withholds_partial_energy(tmp_path):
    width, vocabulary, tp, pp = 96, 96, 3, 4
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "llama", "hidden_size": width, "intermediate_size": 2 * width,
                                 "num_hidden_layers": pp, "num_attention_heads": 2 * tp, "num_key_value_heads": tp,
                                 "vocab_size": vocabulary, "max_position_embeddings": 128,
                                 "tie_word_embeddings": True}))
    # The rate-only SRAM has no physical macro port or controller in the core domain.
    hardware = {
        "extends": "fabric_sram_mesh",
        "system": {"packages": 16},
        "clock_domains": {"domains": {"core": {
            "members": ["compute:mxu", "compute:vpu", "memory:local", "controller:local"]}}},
        "tiers": [{"name": "sram", "size": None, "regions": None, "active_banks_per_region": None,
                   "rates": {"capacity": "16MiB", "bandwidth": "32GB/s", "stream_efficiency": 1, "area_mm2": 100,
                             "latency_ns": 8, "access_granularity_bytes": 32, "random_access_efficiency": 1,
                             "assertion": ASSUMPTION}}],
    }
    workload = {"model": str(model), "phase": "decode", "batch": 1, "context": 2,
                "precision": {"activations": "bf16"}, "build": {"sampling_implementation": "materialized"},
                "parallelism": {"tp": tp, "pp": pp}}
    priced = evaluate_config({"hardware": hardware, "workload": workload})
    unpriced_hardware = {**hardware, "system": {**hardware["system"], "between": {"price_energy": False}}}
    unpriced = evaluate_config({"hardware": unpriced_hardware, "workload": workload})

    # A three-rank ring uses the middle column to close its return path on the
    # four-column torus. Each row has one layer with attention and MLP reductions.
    nodes = {(row, col): f"mesh_rank_{col}_{row}" for row in range(pp) for col in range(tp)}
    activation_bytes = width * 2  # one token, BF16
    expected = {}
    for row in range(pp):
        rounds = 2 * (tp - 1) * (2 + (row == 0))  # embedding adds a reduction on the first row
        wire_bytes = rounds * (activation_bytes // tp)
        if row == pp - 1:  # final all-gather moves FP32 logits in two rounds
            rounds += tp - 1
            wire_bytes += (tp - 1) * (vocabulary * 4 // tp)
        for src, dst in ((0, 1), (1, 2), (2, 1), (1, 0)):
            ports = (0, 1) if src < dst else (1, 0)
            expected["mesh_tensor_collective", (row, src), (row, dst)] = rounds, wire_bytes, ports
    for row in range(pp - 1):
        for col in range(tp):
            expected["mesh_pipeline_send", (row, col), (row + 1, col)] = 1, activation_bytes, (2, 3)

    memory_price = "memory.sram.energy_pj_per_bit"
    link_price = "links.fabric_between.energy_pj_per_bit"
    # Each 40GBASE-KR4 hop carries 40 Gb/s of MAC data on four lanes. One-way latency is the 38.4 ns
    # registered endpoint, three 66-bit alignment blocks, 2 ns DMA and 3.2 ns XLGMII tail, plus 250 mm of flight
    # at half the speed of light.
    latency_ns = 38.4 + 3 * 66 / 10.3125 + 2.0 + 3.2 + 250 / (299.792458 / 2)
    mac_rate = 40e9 / 8
    # Each round sends one untagged frame with a 14 B header, 4 B FCS and 8 B preamble/SFD; the 12 B
    # interframe gap separates sustained full frames.
    frame_bytes = 14 + 4 + 8
    rate = mac_rate * 1500 / (1500 + frame_bytes + 12)
    sram_prices = ["memory.sram.energy_pj_per_bit", "memory.sram.leakage_w"]
    for point, link_priced in ((priced, True), (unpriced, False)):
        results, constraints = point["results"], point["constraints"]
        # The assumed thermal boundary cannot verify a declared board cap without SRAM energy.
        assert results["feasible"] is constraints["feasible"] is None
        assert results["feasibility_status"] == "unverified"
        assert results["metrics_scope"] == "unverified board power"
        thermal = constraints["thermal"]
        assert thermal["model"] == "hotspot" and thermal["assumed"] is True
        assert thermal["status"] == "assumed package boundary"
        assert thermal["scope"] == "Layer, transfer and idle heat are not solved jointly. Assumed standard package boundary."
        assert thermal["conditions"] == {**ASSUMED_BOUNDARY["conditions"], "package": ASSUMED_BOUNDARY["unsolved_package"]}
        # The KR4 lane standby is the labeled complete-link estimate either way. Its traffic energy fills
        # only where the link is priced; the unpriced declaration keeps that price unknown and named.
        estimate = point["hardware"]["link_circuits"]["fabric_between"]["complete_link_estimate"]
        assert estimate["classification"] == "engineering estimate"
        assert set(estimate["applied"]) == (
            {"leakage_w_per_lane", "energy_pj_per_bit"} if link_priced else {"leakage_w_per_lane"})
        missing_prices = sram_prices if link_priced else [link_price, *sram_prices]
        unchecked = "missing " + ", ".join(missing_prices)
        assert all(row["constraints"]["thermal"]["status"] == "unchecked"
                   and row["constraints"]["thermal"]["reason"] == unchecked for row in constraints["stage_constraints"])
        assert thermal["unsolved_package_reasons"] == [unchecked]
        assert [ref.split(",")[0] for ref in thermal["references"]] == [
            "JEDEC JESD51-2A", "JEDEC JESD51-7", "JEDEC JESD51"]
        assert thermal["effect"] == ASSUMED_BOUNDARY["effect"]
        assert "min_stage_margin_c" not in thermal
        assert results["tokens_per_step_system"] == 1
        assert results["step_time_s"] > 0
        assert results["tokens_per_s"] is None
        assert "nominal_tokens_per_s" not in results and "nominal_tokens_per_j" not in results
        assert all(results[field] is None for field in ("system_energy_j", "energy_by_component_j", "tokens_per_j"))
        assert constraints["energy_j_per_rank"] is constraints["energy_j_system"] is None
        missing = constraints["metric_coverage"]["step_energy"]
        assert missing == missing_prices
        assert results["unchecked_constraints"] == constraints["unchecked_constraints"]
        board = results["unchecked_constraints"]["pipeline"]["board_power_constraint"]
        assert board["field"] == "package.power_limit_w" and board["missing"] == missing

        assert point["hardware"]["physical_nodes"] == list(nodes.values())
        stages = constraints["stage_constraints"]
        assert len(stages) == pp
        for row, stage in enumerate(stages):
            assert stage["stage"] == row
            assert stage["ranks"] == [nodes[row, col] for col in range(tp)]
            assert stage["rank_ids"] == tuple(row * 4 + col for col in range(tp))
            assert stage["energy_j_per_request"] is stage["energy_by_component_j"] is None
            dynamic = stage["constraints"]["metric_coverage"]["dynamic_energy"]
            assert dynamic == ([memory_price] if link_priced else [link_price, memory_price])

        paths = constraints["path_costs"]
        assert len(paths) == len(expected) == 25
        for (label, src, dst), (rounds, wire_bytes, ports) in expected.items():
            left, right = nodes[src], nodes[dst]
            path = paths[f"{label}:{left}>{right}"]
            assert (path["from"], path["to"], path["stage"], path["level"]) == (left, right, src[0], "between")
            assert (path["from_rank"], path["to_rank"]) == (src[0] * 4 + src[1], dst[0] * 4 + dst[1])
            assert (path["from_port"], path["to_port"]) == ports
            assert path["wire_bytes"] == wire_bytes
            assert path["effective_bytes_per_s"] == rate
            # The route sums per-round latency and wire time; the expectation adds them in another order.
            assert path["seconds"] == pytest.approx(
                rounds * latency_ns * 1e-9 + (wire_bytes + rounds * frame_bytes) / mac_rate, rel=1e-12)
            if link_priced:
                # Traffic energy is the labeled estimate per payload bit; framing is inside the estimate.
                assert path["energy_j"] == pytest.approx(
                    wire_bytes * 8 * estimate["applied"]["energy_pj_per_bit"] * 1e-12, rel=1e-12)
            else:
                assert path["energy_j"] is None

    assert {key: (path["seconds"], path["wire_bytes"]) for key, path in unpriced["constraints"]["path_costs"].items()} == {
        key: (path["seconds"], path["wire_bytes"]) for key, path in priced["constraints"]["path_costs"].items()}
    abstract = _vector_hardware()
    abstract["system"] = {"chips": 4, "assertion": ASSUMPTION, "interconnect": {
        "topology": "mesh2d", "dims": [2, 2], "links_per_chip": 2, "link_bandwidth": "16GB/s", "latency_us": 1,
        "assertion": ASSUMPTION}}
    with pytest.raises(ValueError, match=r"hardware.system.interconnect.*physical rank endpoints"):
        evaluate_config({"hardware": abstract, "workload": {**workload, "parallelism": {"tp": 2, "pp": 2}}})


def test_run_sensitivity_and_sweep_render_missing_values(tmp_path, capsys):
    hardware = yaml.safe_load((EXAMPLES / "rate_attention.yaml").read_text())
    hardware.pop("workload")
    # Retain a real unknown-energy input even when the reference has a priced SRAM.
    store = next(row for row in hardware["memory"] if row["name"] == "store")
    assert store.pop("energy_pj_per_bit") > 0
    store["evidence"].pop("energy_pj_per_bit")
    path = tmp_path / "hardware.yaml"
    path.write_text(yaml.safe_dump(hardware))
    model = str(EXAMPLES / "causal_attention.json")
    output = tmp_path / "run.json"
    assert main(["run", "--hw", str(path), "--model", model, "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    assert "tokens/J unavailable" in console and "power unavailable" in console
    assert "tokens/J inf" not in console and "0.0 W/chip" not in console
    metrics = json.loads(output.read_text())["results"][0]["report"]
    assert all(metrics[field] is None for field in ("tokens_per_j", "power_w", "system_energy_j"))
    assert main(["run", "--hw", str(GPU / "a100_pcie_80gb.yaml"), "--model", model, "--sensitivity",
                 "--json-out", str(output)]) == 0
    assert "sensitivity d log" in capsys.readouterr().out
    sensitivity = json.loads(output.read_text())["results"][0]["sensitivity"]
    assert any(row.get("tokens_per_s") is not None and row.get("tokens_per_j") is None
               for name, row in sensitivity.items() if not name.startswith("_"))
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text(yaml.safe_dump({"name": "port", "hardware": ["./hardware.yaml"], "models": [model],
                                     "sweep": {"memory.store.bandwidth": ["32GB/s", "16GB/s"]}}))
    assert main(["sweep", str(sweep), "--output-dir", str(tmp_path)]) == 0
    assert "2 points (0 errors)" in capsys.readouterr().out
    records = json.loads((tmp_path / "port.json").read_text())["records"]
    assert records[0]["summary"]["step_time_s"] < records[1]["summary"]["step_time_s"]
    for point in records:
        assert point["summary"]["tokens_per_j"] is None
        assert point["input_evidence"]["fields"]["memory.store.bandwidth"]["reason"].startswith("Explicit perturbation")


def test_dram_port_limit_and_initial_row_state(tmp_path):
    profile = yaml.safe_load((GPU / "a100_pcie_80gb.yaml").read_text())
    table = str(EXAMPLES / "causal_attention.json")
    external = profile["memory"][-1]
    external["initial_row_state"] = "precharged"
    nominal = _evaluate(profile, table)["constraints"]["dram_timing"]["hbm"]
    external["shared_ceiling_bytes_per_s"] = "1GB/s"
    external["assumptions"]["shared_ceiling_bytes_per_s"] = ASSUMPTION
    constrained = _evaluate(profile, table)["constraints"]["dram_timing"]["hbm"]
    assert constrained["wire_bytes"] == nominal["wire_bytes"] == 2048
    assert constrained["charged_service_s"] == 2048e-9
    assert constrained["binding"] == "shared port ceiling"
    assert constrained["charged_service_s"] > nominal["charged_service_s"]
    band = inspect_config({"hardware": profile})["fabric"]["memory"]["hbm"]
    assert band["port_ceilings_bytes_per_s"]["shared"] == 1e9


def test_layered_evidence_rebinds_mixed_overrides_and_document_paths(tmp_path):
    base = yaml.safe_load((EXAMPLES / "rate_mixed_attention.yaml").read_text())["hardware"]
    path = tmp_path / "mixed.yaml"
    path.write_text(yaml.safe_dump(base))
    change = {"name": "products", "operand_ingress_bytes_per_s": "8GB/s"}
    patch = {"logic": {"compute": [change]}}
    with pytest.raises(ValueError, match=r"hardware.logic.compute.products.operand_ingress_bytes_per_s: override"):
        load_hw(path, patch=patch)
    hw = load_hw(path, overrides={"logic.compute.products.operand_ingress_bytes_per_s": "8GB/s"})
    assert hw.unit("products").operand_ingress_bytes_per_s == 8e9
    from vlsr.hardware_provenance import evidence_for

    entry = evidence_for(hw)["fields"]["compute.products.operand_ingress_bytes_per_s"]
    assert entry["reason"].startswith("Explicit perturbation")
    plain = _rates(_bare())
    base_path = tmp_path / "plain.yaml"
    base_path.write_text(yaml.safe_dump(plain))
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(yaml.safe_dump({"hardware": {"extends": "plain.yaml", "compute": [{
        "name": "matrix", "source": {"document": "manual.pdf", "location": "Table 3"}}]}}))
    evidence = inspect_config(overlay)["fabric"]["input_evidence"]["fields"]
    assert evidence["compute.matrix.freq_ghz"]["source"] == "manual.pdf, Table 3"


def test_operation_classes_only_route_to_eligible_units(tmp_path):
    hw = _vector_hardware()
    hw["compute"] = [{"name": name, "kind": "vector", "vector_ops_per_s": {op: "1Gop/s"},
                      "executes": [role], "assertion": ASSUMPTION}
                     for name, op, role in (("plus", "add", "vector"), ("times", "mul", "gather"))]
    with pytest.raises(ValueError, match=r"needs 'mul' element-ops"):
        _evaluate(hw, _table(tmp_path, classes={"add": 16, "mul": 16}))
    hw["compute"][1] = {"name": "floats", "kind": "vector", "flops_per_s": "16GFLOP/s", "assertion": ASSUMPTION}
    result = _evaluate(hw, _table(tmp_path, untyped=True))
    assert result["report"]["ops"][0]["terms_s"]["compute:floats"] == 1e-9


def test_malformed_residency_is_a_field_error():
    hw = _vector_hardware()
    hw["meta"] = {"residency": []}
    with pytest.raises(ValueError, match=r"hardware.meta.residency: expected a mapping"):
        hardware_from_dict(hw)


def test_published_and_derived_inputs_are_attributed():
    hw = _vector_hardware()
    hw["compute"][0].pop("assertion")
    hw["compute"][0]["source"] = "trust me"
    with pytest.raises(ValueError, match=r"hardware.compute.lanes.source: give a URL"):
        hardware_from_dict(hw)
    evidence = inspect_config({"hardware": str(GPU / "a100_pcie_80gb.yaml")})["fabric"]["input_evidence"]["fields"]
    assert evidence["memory.hbm.lane_rate_gbps"]["kind"] == "derived"
    assert evidence["memory.smem.bandwidth"]["kind"] == "derived"
    assert evidence["compute.tensor_core.freq_ghz"]["kind"] == "published"
    assert "datasheet" in evidence["package.board_power_rating_w"]["source"]
    from vlsr.design import reference_catalog

    catalog = reference_catalog()["input_evidence"]["fields"]
    assert catalog["logic.banked_45nm.rows"]["kind"] == "asserted"
    assert any(key.startswith("rate_presets.nvidia_h100_sxm.compute.") for key in catalog)


def test_vector_role_and_unchecked_board_cap_in_console_and_json(tmp_path, capsys):
    hw = _vector_hardware()
    hw["compute"][0]["name"] = "mxu"
    hw["package"] = {"power_limit_w": 1, "assertion": ASSUMPTION}
    table = _table(tmp_path)
    result = _evaluate(hw, table)
    assert result["results"]["step_time_s"] == 1e-9
    assert result["results"]["board_power_constraint"] == {"status": "unchecked", "field": "package.power_limit_w",
                                                          "limit_w_per_rank": 1, "scope": "step",
                                                          "scope_is_default": True,
                                                          "missing": ["memory.store.leakage_w"]}
    config = tmp_path / "design.yaml"
    config.write_text(yaml.safe_dump({"hardware": hw, "workload": {"model": table}}))
    assert main(["design", str(config)]) == 0
    output = capsys.readouterr().out
    assert "vector compute [mxu]" in output and "matrix compute" not in output
    assert "package.power_limit_w (1 W/chip) unchecked" in output
    assert "Board power budget basis  step average [default]" in output
    hw["memory"][0]["leakage_w"] = 0
    assert _evaluate(hw, table)["results"]["step_time_s"] == pytest.approx(16e-9, rel=1e-8, abs=0)


def test_invalid_yield_is_refused_even_without_inventory(tmp_path):
    with pytest.raises(ValueError, match=r"cost.wafer_saleable_yield"):
        _evaluate(_vector_hardware(), _table(tmp_path), cost={"wafer_saleable_yield": [1.5, 2, 3]})


def test_mixed_memory_evidence_preserves_per_stack_values():
    hardware = {"extends": "fabric_hbm", "tiers": [
        {"name": "hbm", "rates": {"capacity": "24GiB", "bandwidth": "665.6GB/s", "data_io_bits": 1024,
                                  "device_io_bits": 1024, "lane_rate_gbps": 5.2, "area_mm2": 100,
                                  "io_included": False, "latency_ns": 6, "assertion": ASSUMPTION}}]}
    fields = inspect_config({"hardware": hardware})["fabric"]["input_evidence"]["fields"]
    assert fields["memory.hbm.per_instance.bandwidth"]["value"] == 665.6e9
    assert fields["memory.hbm.per_instance.data_io_bits"]["value"] == 1024
    assert fields["memory.hbm.bandwidth_bytes_per_s"]["value"] == 1331.2e9
    assert fields["memory.hbm.bandwidth_bytes_per_s"]["kind"] == "derived"
    assert fields["memory.hbm.data_io_bits"]["value"] == 2048


def test_wafer_rated_sram_requires_and_closes_reticle_striping():
    tier = {"name": "sram", "size": "3GiB", "regions": 6144, "active_banks_per_region": None,
            "rates": {"capacity": "3GiB", "bandwidth": "32GB/s", "stream_efficiency": 1, "area_mm2": 100,
                      "latency_ns": 8, "access_granularity_bytes": 32, "random_access_efficiency": 1,
                      "assertion": ASSUMPTION}}
    spec = {"hardware": {"extends": "fabric_wafer_sram", "tiers": [tier]}}
    with pytest.raises(ValueError, match=r"hardware.tiers.sram.rates.*size"):
        inspect_config(spec)
    tier["size"] = None
    result = inspect_config(spec)
    fabric = result["fabric"]
    sram = fabric["memory"]["sram"]
    assert sram["banks_per_wafer_region"] * fabric["wafer_stitch"]["regions"] == sram["bank_regions"]
    assert sram["region_capacity_bytes"] * fabric["wafer_stitch"]["regions"] == next(tier["capacity_bytes"] for tier in result["memory"] if tier["name"] == "sram")


def _square(tmp_path, width):
    size = 2 * width * width
    args = [Tensor(name, kind, size, "bf16") for name, kind in (
        ("a", "activation"), ("b", "weight"), ("c", "activation"))]
    op = Op("square", "matmul", "decode", 2 * width**3, "bf16",
            (Access(args[0], size, 0), Access(args[1], size, 0), Access(args[2], 0, size)),
            m=width, n=width, k=width)
    path = tmp_path / "square.json"
    save_workload(Workload("square", "decode", 1, 1, 1, [op]), path)
    return str(path)


@pytest.mark.parametrize("mapper, field", [
    pytest.param("accelforge", "stationary_write_energy_pj", marks=pytest.mark.skipif(
        not accelforge_available(), reason="AccelForge not installed")),
    ("analytic", "weight_load_pj_per_pe"),
])
def test_unpriced_stationary_writes_block_power_and_energy(tmp_path, mapper, field):
    hw = _vector_hardware()
    hw["compute"] = [{"name": "products", "kind": "systolic", "shape": [16, 16], "freq_ghz": 1,
                      "macs_per_pe_per_cycle": {"bf16": 1}, "accumulator_fmt": {"bf16": "fp32"},
                      "dataflow": "weight_stationary", "weight_load_mode": "broadcast",
                      "weight_load_rows_per_cycle": 16, "fold_pipelining": "pipelined",
                      "energy_pj_per_mac": {"bf16": 1}, "operand_ingress_bytes_per_s": "512GB/s",
                      "leakage_w": 0, "assertion": ASSUMPTION}]
    hw["memory"][0].update(access_granularity_bytes=32, latency_ns=1, write_latency_ns=1, leakage_w=0)
    hw["package"] = {"power_limit_w": 0.1, "assertion": ASSUMPTION}
    call = _square(tmp_path, 16)
    unknown = _evaluate(hw, call, options={"mapper": mapper})["report"]
    missing = f"compute.products.{field}.bf16"
    assert unknown["metric_coverage"]["dynamic_energy"] == [missing]
    assert unknown["board_power_constraint"]["missing"] == [missing]
    assert unknown["power_w"] is unknown["system_energy_j"] is None
    op, = unknown["ops"]
    assert op["missing_energy"] == [missing]
    if mapper == "accelforge":
        entry = op["stationary_register_loads"]["square"]
        assert entry["charged_writes"] == 256
        assert entry["energy_j"] is None
    hw["compute"][0][field] = {"bf16": 0}
    zero = _evaluate(hw, call, options={"mapper": mapper})["report"]
    assert zero["step_time_s"] == unknown["step_time_s"]
    assert zero["terms"]["static_power"]
    assert zero["term_coverage"]["static_power"] == ("compute:all", "memory:all", "links:none")
    assert zero["system_energy_j"] == pytest.approx(4096e-12, rel=1e-12)
    hw["compute"][0][field]["bf16"] = 10
    priced = _evaluate(hw, call, options={"mapper": mapper})["report"]
    assert priced["system_energy_j"] == pytest.approx((4096 + 256 * 10) * 1e-12, rel=1e-12)
    assert priced["step_time_s"] == pytest.approx(66.56e-9, rel=1e-8, abs=0)


@pytest.mark.parametrize("rate", ["20Gop/s", "+20Gop/s", ".5Gop/s", "-.5e-1Gop/s"])
def test_rate_override_checks_values_parsed_in_the_field(rate):
    hw = _vector_hardware()
    unit = hw["compute"][0]
    unit.pop("assertion")
    unit.pop("freq_ghz")
    unit.pop("vector_rates")
    unit.update(vector_ops_per_s={"add": "16Gop/s"}, source="https://example.com/issue")
    patch = {"compute": [{"name": unit["name"], "vector_ops_per_s": {"add": rate}}]}
    if rate.startswith("-"):
        with pytest.raises(ValueError, match=r"hardware.compute.lanes.vector_ops_per_s.add"):
            load_hw(hw, patch=patch)
        return
    with pytest.raises(ValueError, match=r"hardware.compute.lanes.vector_ops_per_s.add: override"):
        load_hw(hw, patch=patch)
    patch["compute"][0]["vector_ops_per_s"]["add"] = "+.16e2Gop/s"
    assert load_hw(hw, patch=patch).unit("lanes").vector_ops_per_s["add"] == 16e9


@pytest.mark.parametrize("count", [1, 4])
def test_per_unit_port_has_no_route_from_an_unrelated_consumer(tmp_path, count):
    hw = _vector_hardware()
    owner = hw["compute"][0]
    consumer = {**owner, "name": "consumer"}
    hw["compute"].append(consumer)
    owner.update(count=count, executes=["gather"])
    hw["memory"][0].update(scope="per_unit", owner="lanes", bandwidth="4GB/s")
    call = _table(tmp_path, writes=64)
    with pytest.raises(ValueError, match=r"hardware.memory.store.owner.*hardware.compute.consumer"):
        _evaluate(hw, call)
    owner["executes"] = ["vector"]
    consumer["executes"] = ["gather"]
    assert _evaluate(hw, call)["results"]["step_time_s"] == pytest.approx(128 / (count * 4e9))


def test_incomplete_weight_path_preserves_resource_floor(tmp_path):
    hw = _vector_hardware()
    hw["compute"] = [{"name": "products", "kind": "matrix", "macs_per_s": {"bf16": "32GMAC/s"},
                      "hard_rate_ceiling": True, "operand_ingress_bytes_per_s": "2GB/s", "assertion": ASSUMPTION}]
    hw["memory"][0].update(path_complete=False, shared_ceiling_bytes_per_s="512GB/s")
    result = _evaluate(hw, _square(tmp_path, 4))
    floor = result["constraints"]["physical_floor"]
    path, = floor["weight_delivery"]
    assert floor["seconds"] == pytest.approx(64 / 2e9, abs=0)
    assert path["route_bytes_per_s"]["intake:products"] == 2e9
    assert path["effective_bytes_per_s"] is path["limiting_resource"] is None
    assert result["hardware"]["memory"]["store"]["bandwidth"]["effective_weight_bytes_per_s"] is None


@pytest.mark.parametrize("detail", [False, True])
def test_serving_surfaces_unchecked_limits(tmp_path, capsys, detail):
    hw = _vector_hardware()
    hw["package"] = {"power_limit_w": 1, "area_mm2": 10, "assertion": ASSUMPTION}
    hw["thermal"] = {"model": "w_per_mm2", "max_w_per_mm2": 0.2, "policy": "reject", "assertion": ASSUMPTION}
    graph = {"pools": {"card": {"hardware": hw}},
             "stages": [{"name": "forward", "pool": "card", "workload": {"model": _table(tmp_path)}}],
             "schedule": {"policy": "sequential", "requests": {"decode_tokens": 1}}}
    config, output = tmp_path / "design.yaml", tmp_path / "result.json"
    config.write_text(yaml.safe_dump(graph))
    assert main(["design", str(config), "--json-out", str(output), *(["--detail"] if detail else [])]) == 0
    result = json.loads(output.read_text())
    stage, = result["stages"]
    constraints = stage["constraints"]
    for name, field in (("board_power_constraint", "limit_w_per_rank"), ("thermal_constraint", "limit_w_per_mm2")):
        decision = constraints[name]
        assert decision["status"] == "unchecked"
        assert "memory.store.leakage_w" in decision["missing"]
        assert decision[field] == (1 if name == "board_power_constraint" else 0.2)
        assert result["results"]["unchecked_constraints"]["forward"][name] == decision
        if detail:
            assert result["detail"]["forward"][name] == decision
    assert result["results"]["tokens_per_s"] == pytest.approx(1e9)
    console = capsys.readouterr().out
    assert "package.power_limit_w (1 W/chip) unchecked" in console
    assert "thermal.max_w_per_mm2 (0.2 W/mm²) unchecked" in console


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize("cap", [0.25, 0.15])
def test_density_limit_requires_operating_temperature(tmp_path, capsys, detail, cap):
    hw = _vector_hardware()
    hw["compute"] = [{"name": "lanes", "kind": "vector", "hard_rate_ceiling": True,
                      "vector_ops_per_s": {"add": "32Gop/s"}, "energy_pj_per_vector_op": {"add": 25},
                      "leakage_w": 0, "assertion": ASSUMPTION}]
    hw["memory"][0].update(bandwidth="64GB/s", energy_pj_per_bit=1, leakage_w=0)
    hw["package"] = {"area_mm2": 10, "static_power_w": 1, "static_power_ref_c": 25,
                     "static_power_w_per_c": 0.1, "assertion": ASSUMPTION}
    hw["thermal"] = {"model": "w_per_mm2", "max_w_per_mm2": cap, "policy": "reject", "assertion": ASSUMPTION}
    config, output = tmp_path / "design.yaml", tmp_path / "result.json"
    design = {"hardware": hw, "workload": {"model": _table(tmp_path, writes=64, classes={"add": 32})}}
    args = ["design", str(config), "--json-out", str(output), *(["--detail"] if detail else [])]

    config.write_text(yaml.safe_dump(design))
    assert main(args) == 0
    result = json.loads(output.read_text())
    metrics = result["results"]
    assert metrics["step_time_s"] == pytest.approx(2e-9, abs=0)
    assert metrics["power_w"] is metrics["power_density_w_mm2"] is metrics["tokens_per_j"] is None
    assert not metrics["thermal_checked"] and "board_power_constraint" not in metrics
    decision = metrics["thermal_constraint"]
    assert decision["status"] == "unchecked" and decision["missing"] == ["package.die_temp_c"]
    assert result["constraints"]["energy_j_per_rank"] is None
    thermal = metrics["thermal_detail"]
    # The default-path record names its unchecked status and the missing input (no screen ran).
    assert thermal == {"model": "w_per_mm2", "status": "unchecked", "reason": "missing package.die_temp_c",
                       "allowed_power_scale_at_nominal": None,
                       "allowed_power_scale_reason": "missing package.die_temp_c",
                       "missing": ["package.die_temp_c"],
                       "installed_idle": {"installed_rank_slots": 1, "mapped_ranks": 1, "idle_rank_slots": 0,
                                          "power_w": 0.0, "energy_j": 0.0,
                                          "source": "per-rank static power at the stated leakage"}}
    assert result["constraints"]["thermal"] == thermal
    if detail:
        assert result["report"]["thermal_detail"] == thermal
        assert result["report"]["system_energy_j"] is None
    console = capsys.readouterr().out
    assert f"thermal.max_w_per_mm2 ({cap:g} W/mm²) unchecked. Missing: package.die_temp_c" in console

    hw["package"]["die_temp_c"] = 25
    config.write_text(yaml.safe_dump(design))
    assert main(args) == (0 if cap == 0.25 else 2)
    metrics = json.loads(output.read_text())["results"]
    assert metrics["feasible"] is (cap == 0.25) and metrics["thermal_checked"]
    assert metrics["power_density_w_mm2"] == pytest.approx(0.1912)
    assert metrics["thermal_detail"]["allowed_power_scale_at_nominal"] == pytest.approx(cap / 0.1912)
    assert "thermal_constraint" not in metrics


@pytest.mark.parametrize("tokens", [0, 1])
def test_zero_energy_density_and_token_metrics_are_finite_json(tmp_path, capsys, tokens):
    hw = _vector_hardware()
    hw["compute"][0]["energy_pj_per_vector_op"]["add"] = 0
    hw["memory"][0]["leakage_w"] = 0
    hw["package"] = {"area_mm2": 10, "assertion": ASSUMPTION}
    hw["thermal"] = {"model": "w_per_mm2", "max_w_per_mm2": 0.25, "policy": "reject", "assertion": ASSUMPTION}
    table = Path(_table(tmp_path))
    workload = json.loads(table.read_text())
    workload["tokens_per_step"] = tokens
    table.write_text(json.dumps(workload))
    config, output = tmp_path / "design.yaml", tmp_path / "result.json"
    config.write_text(yaml.safe_dump({"hardware": hw, "workload": {"model": str(table)}}))

    assert main(["design", str(config), "--detail", "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())
    metrics = result["results"]
    assert metrics["thermal_checked"] and metrics["power_w"] == 0
    assert metrics["tokens_per_j"] is None
    assert metrics["j_per_token"] == (0 if tokens else None)
    assert result["report"]["system_energy_j"] == 0
    thermal = result["constraints"]["thermal"]
    assert thermal["allowed_power_scale_at_nominal"] is None
    assert thermal["allowed_power_scale_reason"] == "no power-limited component"
    assert "Thermal power scale unbounded at nominal service: no power-limited component" in capsys.readouterr().out
    if tokens:
        from vlsr.evaluate import sensitivity
        from vlsr.run import workload_from_dict

        parameter = "compute.lanes.freq_ghz"
        elasticity = sensitivity(hardware_from_dict(hw), workload_from_dict(workload), params=[parameter])
        assert elasticity[parameter]["tokens_per_j"] is None
        assert elasticity[parameter]["tokens_per_s"] == pytest.approx(1)


@pytest.mark.parametrize("package", [
    {"static_power_w": -4},
    {"static_power_w": 2, "static_power_w_per_c": 1, "static_power_ref_c": 35, "die_temp_c": 32},
])
def test_negative_idle_cannot_credit_board_power(tmp_path, package):
    hw = _vector_hardware()
    hw["package"] = {**package, "assertion": ASSUMPTION}
    call = _table(tmp_path)
    with pytest.raises(ValueError, match=r"hardware.*package.static_power_w"):
        _evaluate(hw, call)
    hw["package"] = {"static_power_w": 0, "assertion": ASSUMPTION}
    assert _evaluate(hw, call)["results"]["power_w"] == pytest.approx(16)


def test_direct_rate_checks_nominal_power_before_requesting_clock_model(tmp_path):
    hw = _vector_hardware()
    unit = hw["compute"][0]
    unit.pop("freq_ghz")
    unit.pop("vector_rates")
    unit["vector_ops_per_s"] = {"add": "16Gop/s"}
    package = hw["package"] = {"power_limit_w": 1, "assertion": ASSUMPTION}
    call = _table(tmp_path)
    assert _evaluate(hw, call)["results"]["board_power_constraint"]["status"] == "unchecked"
    hw["memory"][0]["leakage_w"] = 0
    with pytest.raises(ValueError, match=r"hardware.package.power_limit_w:.*provide clocked compute"):
        _evaluate(hw, call)
    package["power_limit_w"] = 32
    report = _evaluate(hw, call)["report"]
    assert report["step_time_s"] == 1e-9
    assert report["power_w"] == pytest.approx(16)
    assert "board_power_constraint" not in report
    unit["energy_pj_per_vector_op"]["add"] = 0
    package.update(power_limit_w=1, static_power_w=1)
    idle_at_cap = _evaluate(hw, call)["report"]
    assert idle_at_cap["feasible"] and idle_at_cap["power_w"] == 1


@pytest.mark.parametrize("error", ["record", "magnitude"])
def test_design_reports_rate_errors_at_authored_path(tmp_path, capsys, error):
    config = tmp_path / "design.yaml"
    hw = _vector_hardware()
    if error == "record":
        hw = {"extends": "fabric_hbm", "logic": {"compute": [None]}}
        field = "hardware.logic.compute[0]"
    else:
        hw["package"] = {"area_mm2": 10**400, "assertion": ASSUMPTION}
        field = "hardware.package.area_mm2"
    config.write_text(yaml.safe_dump({"hardware": hw, "workload": {"model": _table(tmp_path)}}))
    assert main(["design", str(config)]) == 2
    stderr = capsys.readouterr().err
    assert field in stderr and len(stderr.strip().splitlines()) == 1


def test_catalog_has_public_provenance_in_both_formats(tmp_path, capsys):
    import re

    path = tmp_path / "catalog.json"
    assert main(["design", "--catalog", "--json-out", str(path)]) == 0
    public = capsys.readouterr().out
    fields = json.loads(path.read_text())["input_evidence"]["fields"]
    assert "rate_presets.google_tpu_v5e.memory.hbm.bandwidth" in public
    installed = fields["rate_presets.google_tpu_v5e.memory.hbm.bandwidth"]
    assert installed["value"] == "819GB/s"
    assert "https://docs.cloud.google.com/tpu/docs/v5e" in installed["references"]
    # Measured v5e DMA service rates carry their source in both formats.
    service = "https://gherkinlabs.com/v5e-tensorcore-instructions#what-a-transfer-costs"
    stream = fields["rate_presets.google_tpu_v5e.memory.hbm.stream_efficiency"]
    assert (stream["kind"], stream["value"]) == ("asserted", 0.857) and service in stream["reason"]
    assert f"rate_presets.google_tpu_v5e.memory.hbm.stream_efficiency = 0.857 [asserted] {stream['reason']}" in public
    indexed = fields["rate_presets.google_tpu_v5e.memory.hbm.random_access_efficiency"]
    assert (indexed["kind"], indexed["value"]) == ("derived", 0.178)
    assert indexed["source"]["document"] == service
    assert f"rate_presets.google_tpu_v5e.memory.hbm.random_access_efficiency = 0.178 [derived] {service}" in public
    identifiers = ("del" + "la", "jha" + "ckl", "ae" + "5750", "wsl" + "3070", "sl" + "urm")
    markers = r"\b(?:" + "|".join(identifiers) + r")\b|/(?:home|scratch|workspace|Users)/"
    status = r"\b(?:in progress|work in progress|private (?:branch|review|report)|" + "re" + r"work/)\b"
    for content in (public, path.read_text()):
        assert not re.search(markers + "|" + status, content, re.IGNORECASE)
        assert '"kind": "unattributed"' not in content


def test_gpu_inspection_scopes_issue_and_device_organization():
    for card, tier in (("a100_pcie_80gb", "hbm"), ("rtx3070", "dram")):
        fields = inspect_config({"hardware": str(GPU / f"{card}.yaml")})["fabric"]["input_evidence"]["fields"]
        assert fields[f"memory.{tier}.device_io_bits"]["kind"] == "asserted"
        assert fields["compute.tensor_core.shape.0"]["kind"] == "asserted"
        assert fields["compute.cuda_cores.vector_rates.compare"]["kind"] == "asserted"
        assert "FP32 min/max" in fields["compute.cuda_cores.vector_rates.compare"]["reason"]
    a100 = inspect_config({"hardware": str(GPU / "a100_pcie_80gb.yaml")})["fabric"]["input_evidence"]["fields"]
    assert "per-core, per-clock" in a100["compute.tensor_core.shape.0"]["reason"]
    assert a100["memory.hbm.bandwidth"]["kind"] == "published"


def test_staged_read_write_reconciles_each_boundary(tmp_path):
    hw = _vector_hardware()
    near = hw["memory"][0]
    near.update(energy_pj_per_bit=3, write_energy_pj_per_bit=5, shared_ceiling_bytes_per_s="1GB/s", leakage_w=0)
    far = {**near, "name": "far", "energy_pj_per_bit": 2, "write_energy_pj_per_bit": 6,
           "staged_through": ["store"], "staging_buffer_bytes": {"store": "128B"},
           "shared_ceiling_bytes_per_s": "512GB/s", "io_included": True, "drives_link": True, "link": "serial"}
    hw["memory"].append(far)
    hw["links"] = {"serial": {**_link(), "lanes": 8, "shared_directions": True, "activity": 0.5,
                              "energy_pj_per_bit": 4, "read_host_share": 0.25, "leakage_w_per_lane": 0}}
    place = [{"class": "activation", "level": "far"}]
    call = _table(tmp_path, writes=64)
    result = _evaluate(hw, call, placement=place)
    report = result["report"]
    assert report["step_time_s"] == pytest.approx(256 / 1e9, abs=0)
    assert report["energy_by_component"]["memory:far"] == pytest.approx(64 * 8 * (2 + 6) * 1e-12)
    assert report["energy_by_component"]["memory:store"] == pytest.approx(128 * 8 * (3 + 5) * 1e-12)
    assert report["energy_by_component"]["link:serial"] == pytest.approx(64 * 8 * (1 + 0.25) * 4e-12)
    assert result["constraints"]["capacity_bytes"]["store"]["reserved_staging"] == 128
    near["shared_ceiling_bytes_per_s"] = "512MB/s"
    assert _evaluate(hw, call, placement=place)["results"]["step_time_s"] == pytest.approx(500e-9, abs=0)
    hw["links"]["serial"].pop("read_host_share")
    coverage = _evaluate(hw, call, placement=place)["results"]["metric_coverage"]
    assert coverage["dynamic_energy"] == ["links.serial.read_host_share"]


def test_all_bare_presets_load_through_file_name_and_design():
    from vlsr.design import _rate_paths
    from vlsr.mappers.base import EvaluationError, level_bandwidth, level_capacity
    from vlsr.spec import load_hardware
    from vlsr.unpublished import LABEL, unavailable

    for name, file in _rate_paths().items():
        old = load_hardware(file)
        assert old == load_hw(file) == load_hw(name)
        paths = [inspect_config({"hardware": reference})["fabric"] for reference in (str(file), name)]
        assert paths[0] == paths[1]
        fields = paths[0]["input_evidence"]["fields"]
        assert fields and all(row["kind"] in {"published", "asserted", "derived"} for row in fields.values())
        disclosed = unavailable(old)
        for level in old.memory:
            memory = paths[0]["memory"][level.name]
            assert memory["capacity_bytes"] == level_capacity(old, level)
            path = f"memory.{level.name}.bandwidth_bytes_per_s"
            if path in disclosed:
                # A vendor-unpublished rate stays unknown in inspection and stops any pricing that needs it.
                assert memory["bandwidth"]["device_peak_bytes_per_s"] is None
                assert memory["bandwidth"]["binding"] == "end-to-end limit unknown"
                with pytest.raises(EvaluationError, match=rf"^{path}: {LABEL}; required to price active memory traffic$"):
                    level_bandwidth(old, level)
            else:
                assert memory["bandwidth"]["device_peak_bytes_per_s"] == level_bandwidth(old, level)


def test_all_real_preset_overrides_rebind_evidence():
    from vlsr.backends import presets_real
    from vlsr.hardware_provenance import evidence_for

    reason = "Fixture access-energy coefficient and rank inventory."
    for name in presets_real.list_presets():
        raw = presets_real.raw(name)
        row = raw["memory"][0]
        tier = row["name"]
        unit = raw["compute"][0]
        count = unit.get("count", 1) + 1
        override = {"compute": {unit["name"]: {"count": count}},
                    "memory": {tier: {"energy_pj_per_bit": 0.25}}, "system": {"chips": 1}}
        changed = presets_real.load(name, overrides=override, override_source=reason)
        unit["count"] = count
        row["energy_pj_per_bit"] = 0.25
        raw.get("unpublished", {}).pop(f"memory.{tier}.energy_pj_per_bit", None)
        raw["system"]["chips"] = 1
        expected = hardware_from_dict(raw)
        assert (changed.compute, changed.memory, changed.system) == (expected.compute, expected.memory, expected.system)
        evidence = evidence_for(changed)["fields"]
        assert evidence[f"memory.{tier}.energy_pj_per_bit"] == {
            "value": 0.25, "kind": "asserted", "reason": reason}
        assert evidence["system.chips"] == {"value": 1, "kind": "asserted", "reason": reason}
        assert evidence[f"compute.{unit['name']}.count"] == {"value": count, "kind": "asserted", "reason": reason}
        for level in changed.memory:
            if level.scope == "per_unit" and not level.owner and len({u.count for u in changed.compute}) != 1:
                description = changed.meta["rate_description"]["memory"][level.name]
                assert description["capacity_bytes"] is None
                assert description["bandwidth"]["device_peak_bytes_per_s"] is None
                assert f"hardware.memory.{level.name}.owner" in description["bandwidth"]["binding"]


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_joined_mapper_reports_unpriced_stationary_writes():
    design = yaml.safe_load((EXAMPLES / "rate_mixed_attention.yaml").read_text())
    design["workload"]["model"] = str(EXAMPLES / "causal_attention.json")
    priced = evaluate_config(design, detail=True)
    item, = priced["report"]["ops"][0]["stationary_register_loads"].values()
    product = design["hardware"]["logic"]["compute"][0]
    price = product.pop("stationary_write_energy_pj")["bf16"]
    assert item["energy_j"] == pytest.approx(item["charged_writes"] * price * 1e-12, rel=1e-12, abs=0)
    product["evidence"].pop("stationary_write_energy_pj.bf16")
    result = evaluate_config(design, detail=True)
    assert result["constraints"]["mapping"]["native_attention_groups"] == 1
    kernel, = result["report"]["ops"]
    register, = kernel["stationary_register_loads"].values()
    assert register["charged_writes"] > 0 and register["energy_j"] is None
    assert "compute.products.stationary_write_energy_pj.bf16" in kernel["missing_energy"]
    assert "compute.products.stationary_write_energy_pj.bf16" in result["results"]["metric_coverage"]["board_power"]


def test_only_exercised_memory_direction_requires_a_price(tmp_path):
    hw = _vector_hardware()
    store = hw["memory"][0]
    store.update(leakage_w=0, energy_pj_per_bit=None, write_energy_pj_per_bit=2)
    data = Tensor("data", "activation", 64, "bf16")
    op = Op("update", "vector", "decode", 16, "bf16", (Access(data, 0, 64),), vector_ops={"add": 16})
    table = tmp_path / "write.json"
    save_workload(Workload("write", "decode", 1, 1, 1, [op]), table)
    result = _evaluate(hw, str(table))["report"]
    assert result["energy_by_component"]["memory:store"] == pytest.approx(64 * 8 * 2e-12)
    missing = _evaluate(hw, _table(tmp_path, writes=64))["report"]
    assert missing["metric_coverage"]["dynamic_energy"] == ["memory.store.energy_pj_per_bit"]
    assert missing["ops"][0]["energy_j"] is None


def test_rated_dram_and_characterized_staging_price_distinct_legs(tmp_path):
    rates = {"capacity": "24GiB", "bandwidth": "665.6GB/s", "data_io_bits": 1024, "device_io_bits": 1024,
             "lane_rate_gbps": 5.2, "area_mm2": 100, "latency_ns": 6, "io_included": False,
             "energy_pj_per_bit": 2, "write_energy_pj_per_bit": 6, "leakage_w": 0, "assertion": ASSUMPTION}
    hardware = {"extends": "fabric_hbm", "tiers": [{"name": "hbm", "rates": rates, "staged_through": ["sram"],
                                                  "staging_buffer_bytes": {"sram": "256B"}}]}
    placement = [{"class": "activation", "level": "hbm"}]
    table = _table(tmp_path, writes=64)
    design = {"hardware": hardware, "workload": {"model": table}, "placement": placement}
    inspection = inspect_config(design)
    store = next(tier for tier in inspection["memory"] if tier["name"] == "sram")
    device = next(tier for tier in inspection["memory"] if tier["name"] == "hbm")
    serial = device["link"]
    result = evaluate_config(design, detail=True)
    kernel, = result["report"]["ops"]
    assert result["constraints"]["capacity_bytes"]["sram"]["reserved_staging"] == 256
    assert kernel["bytes_by_level"]["sram"] == 256
    dram = result["constraints"]["dram_timing"]["hbm"]
    assert (dram["useful_read_bytes"], dram["write_bytes"]) == (64, 64)
    energy = kernel["energy_by_component"]
    assert energy["memory:hbm"] == pytest.approx(
        8e-12 * (2 * dram["wire_read_bytes"] + 6 * dram["wire_write_bytes"]), rel=1e-12, abs=0)
    assert energy["memory:sram"] == pytest.approx(
        128 * 8e-12 * (store["energy_pj_per_bit"] + store["write_energy_pj_per_bit"]), rel=1e-12, abs=0)
    controller = device["controller_pipeline"]
    request = device["request_path"]
    host_request = request[:len(request) - controller["memory_side_links"]]
    bursts = dram["wire_bytes"] / device["dram_timing"]["organization"]["burst_bytes"]
    for index, name in enumerate(serial):
        charged = dram["wire_bytes"] if index == 0 else dram["useful_read_bytes"] + dram["write_bytes"]
        charged += host_request.count(name) * bursts * controller["request_bytes"]
        link = inspection["links"][name]
        assert energy[f"link:{name}"] == pytest.approx(charged * 8e-12 * link["energy_pj_per_bit"], rel=1e-12, abs=0)
    rates.pop("energy_pj_per_bit")
    unpriced = evaluate_config(design, detail=True)
    assert unpriced["results"]["step_time_s"] == result["results"]["step_time_s"]
    assert unpriced["results"]["metric_coverage"]["dynamic_energy"] == ["memory.hbm.energy_pj_per_bit"]
