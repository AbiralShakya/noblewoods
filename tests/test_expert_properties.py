"""Enumerate evidence, storage conservation, schema mutations and admitted shapes."""

from copy import deepcopy
from itertools import combinations, product
import json
from pathlib import Path

import pytest

from assumed_boundary_check import check_assumed_boundary
from vlsr.backends import hotspot
from vlsr.design import evaluate_config
from vlsr.expert_collectives import ExpertFabric
from vlsr.expert_study import study_catalog
from vlsr.run import load_hw
from vlsr.serving_thermal import ASSUMED_BOUNDARY, ASSUMED_STATUS, ISOLATED_ENERGY_BASIS
from test_expert_routing import (MODEL, SAME_RANK, config, design_cli, graph_config, layer, refusal,
                                score, switch_forwarding, token_law)

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")


@pytest.mark.parametrize("path,enabled,serving", tuple(product(("wire", "memory"), (True, False), (False, True))))
def test_certificate_requires_complete_active_paths(config, tmp_path, capsys, request, path, enabled, serving):
    if not enabled:
        if not hotspot.available():
            pytest.skip("HotSpot not installed")
        # The certified case needs complete inputs. With latency, the preset's open completion stays unknown.
        request.getfixturevalue("characterized_test_fabric")
    # Narrow activations and a fixed local route isolate controller completion.
    tokens = SAME_RANK[::-1] if path == "wire" else SAME_RANK
    config["workload"].update(precision=dict.fromkeys(("weights", "activations", "compute", "kv_cache"), "bf16"),
                              build={"expert_routing": token_law((tokens, 1))})
    config["options"]["include_latency"] = enabled
    config["hardware"] = {"extends": "fabric_hbm", "system": {"between": {"attachment": "test_board_transport", "lane_gbps": 51}}}
    if serving:
        config = graph_config(config)
        config["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    else:
        config["slo"] = {"ttft_s": 1}
    report, console = design_cli(config, tmp_path, capsys)
    result = report["results"]
    details = report["stages"][0]["constraints"] if serving else report["report"]
    charged = ("links.hbm_attachment.analog_phy_endpoint", "memory.hbm.device_array_timing")
    if enabled and path == "wire":
        # The assumed package boundary covers unsolved heat only. The board endpoint lacks a physical
        # completion, a cause other than heat, so the record stays unverified and names it.
        assert report["latency"]["slo_eligible"] is None
        assert result["feasible"] is None
        assert result["feasibility_status"] == report["latency"]["feasibility_status"] == "unverified"
        reasons = " ".join(result["unverified_reasons"])
        assert "physical completion unavailable" in reasons.lower()
        assert "links.fabric_between.phy_and_protocol_endpoint" in reasons
        assert not any(stage in reasons for stage in charged)
        assert result["precision_status"] == "unverified"
        assert result["tokens_per_s"] is report["latency"]["slo_tokens_per_s"] is None
        assert details["expert_routing"]["step_time_upper_bound_s"] is None
        missing = details["memory_completion"]["missing"]
        assert "links.fabric_between.phy_and_protocol_endpoint" in missing
        assert not set(charged) & set(missing)
        assert "phy_and_protocol_endpoint" in console.out
    elif enabled:
        # The local HBM path charges its host PHY and array budgets at labeled estimates, so it completes.
        assert details["memory_completion"]["missing"] == []
        assert report["latency"]["slo_eligible"] is True
        assert result["tokens_per_s"] == report["latency"]["slo_tokens_per_s"] > 0
        assert "Default assumption controller_interfaces.hbm3.host_phy.launch_ck = 2 CK" in console.out
    else:
        # Joint heat no longer withholds the design. The config's thermal_policy ignore leaves the
        # routed ranks' own package heat unsolved, so the rates publish as that counterfactual.
        thermal = details["thermal" if serving else "thermal_detail"]
        assert thermal["status"] == "counterfactual: thermal policy ignore"
        assert "package heat is not solved" in thermal["reason"]
        assert result["feasibility_status"] == "feasible" and result["precision_status"] == "exact"
        assert report["latency"]["slo_eligible"] is True
        assert result["tokens_per_s"] == report["latency"]["slo_tokens_per_s"] > 0
        if serving:
            graph = report["thermal"]
            # The graph boundary over the unsolved routed stage states that no package is solved.
            assert graph["status"] == ASSUMED_STATUS and graph["assumed"] is True
            assert graph["conditions"] == {**ASSUMED_BOUNDARY["conditions"], "package": ASSUMED_BOUNDARY["unsolved_package"]}
            assert graph["unsolved_package_reasons"] == [thermal["reason"]]
            assert graph["references"] == ASSUMED_BOUNDARY["references"]
            assert graph["unsolved_stage_status"] == ["counterfactual: thermal policy ignore"]
            assert "min_stage_margin_c" not in graph


@pytest.mark.parametrize("serving", (False, True))
def test_expert_completion_reports_all_to_all_stages_on_the_collective_side(config, tmp_path, capsys, serving):
    # Tokens routed to another rank cross the board link, whose endpoint timing is open. The local HBM path
    # charges its host PHY and array budgets at labeled estimates.
    config["workload"].update(precision=dict.fromkeys(("weights", "activations", "compute", "kv_cache"), "bf16"),
                              build={"expert_routing": token_law((SAME_RANK[::-1], 1))})
    config["options"]["include_latency"] = True
    config["hardware"] = {"extends": "fabric_hbm", "system": {"between": {"attachment": "test_board_transport", "lane_gbps": 51}}}
    if serving:
        config = graph_config(config)
        config["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    else:
        config["slo"] = {"ttft_s": 1}
    report, console = design_cli(config, tmp_path, capsys)
    record = (report["stages"][0]["constraints"] if serving else report["report"])["memory_completion"]
    wire = "links.fabric_between.phy_and_protocol_endpoint"
    charged = {"links.hbm_attachment.analog_phy_endpoint", "memory.hbm.device_array_timing"}
    local, collective = record["local_memory"], record["collective"]
    # The all-to-all link stage is collective and the rank reports' memory routes keep their own side.
    assert collective["status"] == "incomplete" and wire in collective["missing"]
    assert all(stage.startswith(("links.fabric_between.", "system.")) for stage in collective["missing"])
    assert wire not in local["missing"]
    assert charged <= set(local["estimated"])
    assert not charged & set(collective.get("estimated", ()))
    assert sorted({*local["missing"], *collective["missing"]}) == record["missing"]
    assert sorted({*local.get("estimated", ()), *collective.get("estimated", ())}) == record["estimated"]
    assert f"    Local memory completion {local['status']}\n" in console.out
    assert "    Collective completion incomplete\n      Open stages: " + ", ".join(collective["missing"]) in console.out
    assert "      Estimated stages: " + ", ".join(local["estimated"]) in console.out


@pytest.mark.parametrize("serving", (False, True))
def test_expert_completion_lists_all_to_all_link_estimates_on_the_collective_side(config, tmp_path, capsys, serving):
    from vlsr.memory_completion import fabric_link_circuits, link_timing_estimates

    # The preset board link is 40GBASE-KR4. Its latency charges the MAC client and endpoint stages from labeled
    # estimates and leaves no stage open, so routed tokens cross a link that is charged but not characterized.
    config["workload"].update(precision=dict.fromkeys(("weights", "activations", "compute", "kv_cache"), "bf16"),
                              build={"expert_routing": token_law((SAME_RANK[::-1], 1))})
    config["options"]["include_latency"] = True
    config["hardware"] = {"extends": "fabric_hbm"}
    hw = load_hw("fabric_hbm")
    assert hw.links["fabric_between"].timing_unknown == ()
    wire = sorted(f"links.fabric_between.{stage}"
                  for stage in link_timing_estimates(fabric_link_circuits(hw, "fabric_between")))
    assert {"links.fabric_between.actual_endpoint_latency_ns", "links.fabric_between.mac_client_dma_and_intake",
            "links.fabric_between.mac_client_framing_and_tail_completion"} == set(wire)
    if serving:
        config = graph_config(config)
        config["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    else:
        config["slo"] = {"ttft_s": 1}
    report, console = design_cli(config, tmp_path, capsys)
    record = (report["stages"][0]["constraints"] if serving else report["report"])["memory_completion"]
    local, collective = record["local_memory"], record["collective"]
    assert set(wire) <= set(collective["estimated"]) and set(wire) <= set(record["estimated"])
    assert not any(stage.startswith("links.fabric_between.")
                   for stage in (*local["missing"], *local.get("estimated", ())))
    assert all(stage.startswith(("links.fabric_between.", "system.")) for stage in
               (*collective["missing"], *collective["estimated"]))
    assert sorted({*local["missing"], *collective["missing"]}) == record["missing"]
    assert sorted({*local.get("estimated", ()), *collective["estimated"]}) == record["estimated"]
    assert (f"    Collective completion {collective['status']}\n"
            + ("      Open stages: " + ", ".join(collective["missing"]) + "\n" if collective["missing"] else "")
            + "      Estimated stages: " + ", ".join(collective["estimated"]) + "\n") in console.out


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.parametrize("subset", tuple(combinations(range(4), 2)))
@pytest.mark.parametrize("topology", ("ring", "switch", "mesh2d", "hierarchy"))
@pytest.mark.parametrize("enabled,symmetric", tuple(product((True, False), repeat=2)))
def test_exchange_conserves_bytes_and_charges_each_traversal(config, topology, subset, enabled, symmetric):
    # Vary one owner's load independently to cover send-only and receive-only ranks.
    branch = {"topology": topology}
    if topology == "switch":
        branch["switch_forwarding"] = switch_forwarding()
    config["hardware"] = {"extends": "fabric_hbm", "system": {"between": branch}}
    preset = "fabric_hbm"
    if topology == "hierarchy":
        config["hardware"] = preset = "fabric_hbm_in_package"
    config["options"]["include_latency"] = enabled
    tokens = [subset, tuple(3 - i for i in subset) if symmetric else SAME_RANK[1]]
    result = score(config, token_law((tokens, 1)))
    routed = layer(result)
    delivery = ExpertFabric(load_hw(preset), 2).delivery
    link = result["expert_routing"]["links"]["within" if topology == "hierarchy" else "between"]
    for phase, network in routed["network"].items():
        matrix = routed["expected_assignments_matrix"]
        if phase == "return":
            matrix = list(zip(*matrix))
        sent = [sum(n for dst, n in enumerate(row) if src != dst) * network["row_bytes"]
                for src, row in enumerate(matrix)]
        received = sent[::-1]
        assert network["expected_injected_bytes_by_rank"] == sent
        assert network["expected_ejected_bytes_by_rank"] == received
        endpoints = network["endpoint_delivery"]
        assert endpoints["expected_storage_read_bytes_by_rank"] == sent
        assert endpoints["expected_storage_write_bytes_by_rank"] == received
        assert endpoints["expected_on_die_tx_bytes_by_rank"] == sent
        assert endpoints["expected_on_die_rx_bytes_by_rank"] == received
        assert (endpoints["expected_on_die_energy_j"] > 0) == any(sent)
        assert (endpoints["expected_receive_storage_service_s"] > 0) == any(received)
        serialization = max(tx + rx for tx, rx in zip(sent, received, strict=True)) / delivery.bandwidth_bytes_per_s
        on_die = wire = 0.0
        if enabled and any(sent):
            on_die = 2 * delivery.latency_ns * 1e-9
            wire = link["one_way_latency_s"]
            if topology == "switch":
                wire = 2 * wire + branch["switch_forwarding"]["latency_ns"] * 1e-9
        assert endpoints["expected_on_die_service_s"] == pytest.approx(serialization + on_die, abs=1e-15)
        assert network["expected_propagation_s"] == pytest.approx(wire, abs=1e-15)
        storage = endpoints["expected_send_storage_service_s"] + endpoints["expected_receive_storage_service_s"]
        assert routed["expected_phase_seconds"][phase] == pytest.approx(
            storage + max(network["expected_service_s"], serialization) + wire + on_die, abs=1e-15)


@pytest.mark.parametrize("study,enabled,remote", tuple(product((True, False), repeat=3)))
def test_every_used_default_has_rate_and_efficiency_sensitivity(config, tmp_path, capsys, request, study, enabled,
                                                                remote):
    from test_dram_energy_paths import _reference_dram_circuit

    if not enabled:
        if not hotspot.available():
            pytest.skip("HotSpot not installed")
        # Decided points need complete inputs. With latency the preset's open completion stages stay unknown.
        request.getfixturevalue("characterized_test_fabric")

    circuit = _reference_dram_circuit()
    if not study:
        # The preset's clocked HBM characterization already prices the DQ attachment.
        del circuit["dq"]
    hardware = {"extends": "fabric_hbm", "asserted": {"memory.hbm.dram_circuit": {
        "scope": "memory.hbm", "value": circuit, "source": "Synthetic HBM circuit fixture.",
    }}}
    if study:
        # One 24 GiB stack accommodates this model and leaves power for the
        # exchange at the preset's package limit.
        hardware["tiers"] = [{"name": "hbm", "technology": "hbm3_jedec", "instances": 1}]
    config["hardware"] = hardware
    tokens = SAME_RANK[::-1] if remote else SAME_RANK
    config["workload"]["build"] = {"expert_routing": token_law((tokens, 1))}
    config["options"].update(include_latency=enabled, assumption_sensitivity=True)
    report, console = design_cli(config, tmp_path, capsys)
    metrics = report["results"]
    defaults = metrics["expert_routing"]["default_assumptions"]
    expected = set(study_catalog()["defaults"]) if study else {
        "identifier_bytes", "wire_idle_w_per_port"}
    assert len(defaults) == len(expected)
    assert {entry["name"] for entry in defaults} == expected
    for entry in defaults:
        assert entry["status"] == "default assumption" and entry["basis"]
        lines = console.out.split(f"Default assumption  {entry['name']} = ", 1)[1].splitlines()
        points = entry["effect"]["points"]
        assert [point["factor"] for point in points] == [0.5, 1.5]
        for line, point in zip(lines[1:3], points, strict=True):
            # Without latency each perturbed design is decided (joint heat no longer withholds it). With latency,
            # the remote wire endpoint and the study stack keep open stages, while the preset's local HBM path is
            # charged at labeled estimates and is decided.
            undecided = enabled and (study or remote)
            assert point["feasibility_status"] is (None if undecided else True)
            changes = point["change_percent"]
            assert set(changes) == {"tokens_per_s", "tokens_per_j"}
            assert f"{point['factor']:g}×" in line
            for metric, change in changes.items():
                if undecided:
                    assert metrics[metric] is change is None
                    assert f"{metric} unavailable" in line
                else:
                    assert metrics[metric] > 0
                    assert f"{metric} {change:+.4g}%" in line
    if not enabled:
        assert metrics["feasibility_status"] == "feasible"
        assert report["report"]["thermal_detail"]["status"] == "counterfactual: thermal policy ignore"


# Mutations are generated for every integer geometry field in the routed model
# manifest and every integer control in the routing schema.
MODEL_INTEGERS = tuple(key for key, value in MODEL.items() if type(value) is int)
ROUTING_INTEGERS = ("seed", "min_samples", "max_samples")
BAD_INTEGER = (True, False, -1, 1.5, "4", [], {}, None)


@pytest.mark.parametrize("field,bad",
                         [(field, bad) for field, bad in product((*MODEL_INTEGERS, "head_dim", *ROUTING_INTEGERS), BAD_INTEGER)
                          if (field, bad) != ("max_position_embeddings", None)])
def test_expert_schema_refuses_mutated_integer_fields(config, tmp_path, capsys, field, bad):
    routing = {"law": "uniform_subsets"}
    config["workload"]["build"] = {"expert_routing": routing}
    if field in ROUTING_INTEGERS:
        routing[field] = bad
    else:
        Path(config["workload"]["model"]).write_text(json.dumps({**MODEL, field: bad}))
    assert field in refusal(config, tmp_path, capsys, field)


@pytest.mark.parametrize("key", ("geometry_typo", "top_k", "relative_error"))
@pytest.mark.parametrize("section", ("model", "law"))
def test_expert_schema_names_unknown_keys(config, tmp_path, capsys, section, key):
    routing = {"law": "uniform_subsets"}
    config["workload"]["build"] = {"expert_routing": routing}
    if section == "model":
        Path(config["workload"]["model"]).write_text(json.dumps({**MODEL, key: 1}))
    else:
        routing[key] = 1
    refusal(config, tmp_path, capsys, key)


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.parametrize("rare,output,reverse", tuple(product((62, 63, 64), (1, 2), (False, True))))
def test_simulation_checks_unsampled_positive_weight_profiles(config, tmp_path, capsys, rare, output, reverse):
    # One 4 KiB SRAM macro holds 64 KV positions at 64 B per position.
    config["hardware"] = {"extends": "fabric_hbm", "tiers": [
        {"name": "sram", "size": "4KiB", "regions": 1, "active_banks_per_region": 1},
    ]}
    config["workload"].update(batch=1, context=65, parallelism={},
                              build={"expert_routing": {"law": "uniform_subsets"}})
    config["placement"] = [{"class": "kv_cache", "levels": ["sram", "hbm"]}]
    config["options"]["include_latency"] = False
    graph = graph_config(config)
    population = [{"prompt_tokens": 65, "output_tokens": 1, "weight": 1},
                  {"prompt_tokens": rare, "output_tokens": output, "weight": 1e-12}]
    graph["schedule"].update(
        requests={"mix": population[::-1] if reverse else population},
        slo={"ttft_s": 1, "tpot_s": 1},
        simulation={"duration_s": 0.003, "arrival_rates_rps": [1000],
                    "arrival_process": "regular", "max_batch_size": 1})
    error = refusal(graph, tmp_path, capsys, "schedule.simulation")
    assert f"context {rare}" in error and "L0.kv" in error
    pinned = deepcopy(graph)
    pinned["stages"][0]["placement"] = [{"class": "kv_cache", "level": "hbm"}]
    result = evaluate_config(pinned)["simulation"]
    contexts = {65, *range(rare, rare + output)}
    assert result["profiled_shapes"] == len(contexts)
    assert result["feasibility_status"] == "feasible"
    assert result["best"] is not None


@pytest.mark.parametrize("fmt", ("json", "yaml"))
@pytest.mark.parametrize("key", ("experts", "frequency"))
def test_distribution_file_duplicate_keys_name_the_field(config, tmp_path, capsys, fmt, key):
    fields = {"experts": "[0, 1]", "frequency": "1"}
    extra = f'"{key}": {fields[key]}'
    record = ", ".join([*(f'"{name}": {value}' for name, value in fields.items()), extra])
    path = tmp_path / f"routing.{fmt}"
    path.write_text('{"default": [{'+record+'}]}')
    config["workload"]["build"] = {"expert_routing": {"law": "measured_subsets", "file": str(path)}}
    refusal(config, tmp_path, capsys, key)


@pytest.mark.parametrize("expert_count,top_k,exponent", ((4, 1, 0.3), (6, 2, 1.2), (8, 2, 2.0), (8, 3, 1.2)))
def test_documented_weights_match_ordered_draws(config, expert_count, top_k, exponent):
    from itertools import permutations

    Path(config["workload"]["model"]).write_text(json.dumps({
        **MODEL, "num_local_experts": expert_count, "num_experts_per_tok": top_k, "num_hidden_layers": 2}))
    workload = config["workload"]
    workload.update(parallelism={})
    explicitly_weighted = [1 + i // 2 for i in range(expert_count)]
    joint = score(config, {"law": "weighted_without_replacement", "default": {"zipf_exponent": exponent},
                           "layers": {1: explicitly_weighted}})["expert_routing"]
    for name, weights in (("L0", [(i + 1)**(-exponent) for i in range(expert_count)]),
                          ("L1", explicitly_weighted)):
        inclusions = [0.0] * expert_count
        for order in permutations(range(expert_count), top_k):
            mass = sum(weights)
            probability = 1.0
            for index in order:
                probability *= weights[index] / mass
                mass -= weights[index]
            for index in order:
                inclusions[index] += probability
        routed = joint["layers"][name]
        assert routed["inclusion_probabilities"] == pytest.approx(inclusions)
        assert routed["placement_expected_distinct_by_expert"] == pytest.approx(
            [1 - (1 - q)**workload["batch"] for q in inclusions])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.parametrize("context_range,width", [((7, 8, 9), 2), ((11, 12, 13, 14), 3)])
def test_mix_profile_count_covers_every_context_and_admitted_width(config, context_range, width):
    config["workload"].update(batch=1, context=context_range[0], parallelism={},
                              build={"expert_routing": {"law": "uniform_subsets"}})
    config["options"]["include_latency"] = False
    graph = graph_config(config)
    graph["schedule"].update(
        requests={"mix": [{"prompt_tokens": context_range[0], "output_tokens": len(context_range), "weight": 1e-12},
                          {"prompt_tokens": context_range[-1], "output_tokens": 1, "weight": 1}]},
        slo={"ttft_s": 1, "tpot_s": 1},
        simulation={"duration_s": 0.003, "arrival_rates_rps": [1000],
                    "arrival_process": "regular", "max_batch_size": width})
    simulation = evaluate_config(graph)["simulation"]
    assert simulation["profiled_shapes"] == len(context_range) * width
    # Every profile is checked and repeated heat publishes under the assumed package boundary.
    check_assumed_boundary(simulation["joint_thermal"],
                           "Repeated arrival, batching and idle heat loads are not solved jointly.", package_solved=False)
    assert simulation["feasibility_status"] == "feasible" and simulation["precision_status"] == "exact"
    best = simulation["best"]
    assert best["arrivals"] == best["completed_requests"] == best["emitted_output_tokens"] == 3  # 1000 rps over 3 ms
    assert best["output_tokens_per_s"] == pytest.approx(3 / 0.003, rel=1e-12)
    assert best["slo_attainment"] == 1
    assert simulation["feasibility_status"] == "feasible"
    assert simulation["best"] is not None and simulation.get("nominal_best") is None
    joint = simulation["joint_thermal"]
    assert joint["request_energy_basis"] == ISOLATED_ENERGY_BASIS
    assert joint["unsolved_stage_status"] == ["counterfactual: thermal policy ignore"]


@pytest.mark.parametrize("field,bad", (
    ("lane_gbps", "45"), ("lane_gbps", True), ("lane_gbps", -1), ("lane_gbps", []),
    ("length_mm", "250"), ("length_mm", True), ("length_mm", -1), ("length_mm", {}),
    ("lanes", 8.5), ("lanes", True), ("links_per_chip", "2"), ("links_per_chip", False),
))
def test_exchange_schema_refuses_malformed_physical_quantities(config, tmp_path, capsys, field, bad):
    config["hardware"] = {"extends": "fabric_hbm", "system": {"between": {field: bad}}}
    config["workload"]["build"] = {"expert_routing": token_law((SAME_RANK[::-1], 1))}
    refusal(config, tmp_path, capsys, f"hardware.system.between.{field}")


@pytest.mark.parametrize("required", ("slo_service", "simulation_energy"))
def test_missing_energy_withholds_only_results_that_require_it(config, tmp_path, capsys, required):
    config["hardware"] = str(Path(__file__).resolve().parents[1] / "validation/gpu/design/a100_pcie_80gb.yaml")
    config["options"]["exclude_terms"] = ["launch"]
    config["workload"].update(batch=1, parallelism={},
                              precision=dict.fromkeys(("weights", "activations", "compute", "kv_cache"), "bf16"),
                              build={"expert_routing": {"law": "uniform_subsets"}})
    graph = graph_config(config)
    graph["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    if required == "simulation_energy":
        graph["schedule"]["requests"]["mix"] = [{"prompt_tokens": 8, "output_tokens": 1}]
        graph["schedule"]["simulation"] = {"duration_s": 0.001, "arrival_rates_rps": [1000]}
    result, _ = design_cli(graph, tmp_path, capsys)
    assert result["latency"]["slo_tokens_per_j"] is None
    assert result["latency"]["slo_tokens_per_s"] > 0
    if required == "simulation_energy":
        simulation = result["simulation"]
        assert simulation["precision_status"] == "unverified"
        assert simulation["best"] is None and simulation["candidates"] == []
        assert any("memory.l2.energy_pj_per_bit" in reason for reason in simulation["precision_reasons"])


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.parametrize("hot", ((0, 2), (0, 3), (1, 2), (1, 3)))
def test_staged_expert_bytes_pay_both_staging_accesses(config, hot):
    config["placement"] = [{"experts": list(hot), "level": "sram"}]
    law = token_law((SAME_RANK[::-1], 1))
    direct = score(config, law)
    config["hardware"] = {"extends": "fabric_hbm", "tiers": [
        {"name": "hbm", "staged_through": ["sram"], "staging_buffer_bytes": {"sram": "1MiB"}}]}
    staged = score(config, law)
    for before, after in zip(layer(direct)["rank_layout"], layer(staged)["rank_layout"], strict=True):
        assert before["expert_tiers"] == after["expert_tiers"]
        a, b = before["expected_bytes_by_tier"], after["expected_bytes_by_tier"]
        assert a["hbm"] == b["hbm"] > 0
        assert b["sram"] == a["sram"] + 2 * b["hbm"]
    direct_routing, staged_routing = (result["expert_routing"] for result in (direct, staged))
    direct_energy = direct_routing["system_energy_by_component_j"]
    staged_energy = staged_routing["system_energy_by_component_j"]
    for component in ("memory:hbm", "memory_controller:hbm"):
        assert staged_energy[component] == pytest.approx(direct_energy[component], rel=1e-12, abs=0)
    # Staging changes the crossing path and can shorten the step, reducing clock and standby energy.
    # Each HBM byte still incurs one SRAM write and one SRAM read, including non-expert traffic.
    hbm_bytes = sum(rank["expected_bytes_by_tier"]["hbm"] for rank in direct_routing["ranks"])
    sram = next(level for level in load_hw("fabric_hbm").memory if level.name == "sram")
    added_sram_j = hbm_bytes * 8 * (sram.energy_pj_per_bit + sram.write_energy_pj_per_bit) * 1e-12
    assert staged_energy["memory:sram"] - direct_energy["memory:sram"] == pytest.approx(
        added_sram_j, rel=1e-12, abs=0)
