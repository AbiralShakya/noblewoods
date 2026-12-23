"""Physical paths and ordered rank-stage accounting for the SRAM mesh."""

import json
from dataclasses import replace
from math import ceil
from types import SimpleNamespace

import pytest

from vlsr.design import evaluate_config
from vlsr.ir import Op, Workload
from vlsr.routed_pipeline import MeshPlacement, RoutedMeshCollective, _aggregate, _clock_hops, _routed_round
from vlsr.run import load_hw
from vlsr.spec import Interconnect, PackageSpec

pytestmark = pytest.mark.usefixtures("hotspot_default", "int8_formats")           # the byte counts below are of one-byte activations


def test_tp3_routed_ring_forwards_through_an_active_rank():
    layout = MeshPlacement((16, 16), tp=3, pp=4, wraps=True)
    pairs = layout.ring_endpoints(0)
    routes = [layout.path(*pair) for pair in pairs]
    assert [len(path) for path in routes] == [1, 1, 2]
    assert routes[-1] == (((2, 0), (1, 0)), ((1, 0), (0, 0)))
    ic = Interconnect(link_bandwidth_bytes_per_s=1e9, latency_us=0.1, energy_pj_per_bit=2)
    hop_seconds, wire_bytes, _, _ = _routed_round(routes, 100, ic)
    assert hop_seconds == pytest.approx(400e-9)
    assert wire_bytes == 400
    collective = RoutedMeshCollective(placement=layout, stage=0)
    op = Op("reduction", "collective", "decode", 0, "int8", collective="all_reduce", collective_bytes=300)
    charge = collective.link_costs(op, 300, 3, ic)[0]
    assert charge.seconds == pytest.approx(4 * hop_seconds)
    assert charge.wire_bytes * 3 == pytest.approx(4 * wire_bytes)
    assert charge.energy_j * 3 == pytest.approx(4 * wire_bytes * 8 * 2e-12)


def test_paired_pipeline_ranks_use_physical_column_links():
    layout = MeshPlacement((16, 16), tp=3, pp=4, wraps=True)
    assert layout.pipeline_endpoints(1) == (((0, 1), (0, 2)), ((1, 1), (1, 2)), ((2, 1), (2, 2)))
    ic = Interconnect(link_bandwidth_bytes_per_s=1e9, latency_us=0.1, energy_pj_per_bit=2)
    collective = RoutedMeshCollective(placement=layout, stage=1)
    op = Op("pp.send", "collective", "decode", 0, "int8", collective="p2p", collective_bytes=100)
    charge = collective.link_costs(op, 100, 2, ic)[0]
    assert charge.seconds == pytest.approx(200e-9)
    assert charge.wire_bytes * 3 == 300


@pytest.mark.parametrize("lanes", ((2, 8), (8, 2)))
def test_routed_clock_hops_price_the_lane_bank_in_each_direction(lanes):
    from vlsr.clock_domains import Clock, sized_fifo
    from test_evaluate_helpers import toy_hw

    pair = ("compute:mxu", "router:phy")
    bridge = sized_fifo(pair, 8, lanes, 0.3, 0.4)
    clocks = {name: Clock(name, ghz, ghz, "test") for name, ghz in zip(pair, (0.3, 0.4))}
    hw = toy_hw()
    hw = replace(hw, meta={**hw.meta, "_clock_bridges": {pair: bridge}, "_clock_domains": clocks,
                           "_clock_logic_domains": {pair[0]}})
    payload = 512
    words = payload // 8
    carrier = words * bridge.seconds() / max(lanes)
    edge = ("source", "destination")
    windows = {0: (carrier, {edge: (carrier, carrier, carrier)})}
    row, = _clock_hops(hw, "phy", [[edge]], payload, 1, 2, windows)
    # The first group is in the endpoint fill. Only wire service after each
    # endpoint's first group can overlap its remaining FIFO groups.
    tail = max((ceil(words / count) - 1) * bridge.seconds() - carrier * (1 - count / words)
               for count in lanes)
    arrival = carrier + max(0.0, tail) + bridge.latency(reverse=True) + bridge.latency(reverse=False)
    assert carrier + row.seconds == pytest.approx(arrival, rel=1e-12, abs=0)
    assert row.energy_j == pytest.approx(bridge.word_energy_j(words), rel=1e-12, abs=0)


def test_routed_energy_uses_one_boundary_for_all_stages(monkeypatch):
    monkeypatch.setattr("vlsr.design._constraints", lambda report: {})
    monkeypatch.setattr("vlsr.routed_pipeline._physical_stage_paths", lambda *args: ({}, {}, {}))
    layout = MeshPlacement((2, 2), tp=2, pp=2, wraps=False)
    package = PackageSpec()
    reports = [SimpleNamespace(step_time_s=duration, energy_by_component={
                                   "static": static, "clock:mxu": clock, "compute": dynamic},
                               thermal_detail={"energy_balance": {"installed_idle_j": idle}},
                               time_by_component={}, ops=[], physical_floor={}, residency=[], metric_coverage={},
                               feasible=True, power_limit_w=None, provenance={})
               for duration, static, clock, dynamic, idle in ((2, 4, 4, 1, 3), (3, 9, 9, 2, 8))]
    stages, _, energy, _, installed = _aggregate([None, None], reports, layout, None, {}, package)
    assert installed
    assert energy["clock:mxu"] == 26
    assert sum(row["energy_j_per_request"] for row in stages) == sum(energy.values()) == 69

    reports[1].thermal_detail.clear()
    stages, _, energy, _, installed = _aggregate([None, None], reports, layout, None, {}, package)
    assert not installed
    assert energy["clock:mxu"] == (2 + 3) * layout.tp * (2 + 3)
    assert sum(row["energy_j_per_request"] for row in stages) == sum(energy.values()) == 106
    assert "static:installed_idle_ranks" not in energy


def _tiny_dense_model(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
        "vocab_size": 32, "max_position_embeddings": 64, "tie_word_embeddings": True,
    }))
    return model


@pytest.mark.parametrize("tp", [1, 2])
def test_design_moves_only_the_pinned_operation_across_mesh_stages(tmp_path, tp):
    model = _tiny_dense_model(tmp_path)
    config = {"hardware": "fabric_sram_mesh", "workload": {"model": str(model), "context": 4,
              "parallelism": {"tp": tp, "pp": 3}}}
    baseline = evaluate_config(config, detail=True)
    config["options"] = {"mapper_options": {"constraints": [{"op": "L0.q_proj", "rank": 16}]}}
    placed = evaluate_config(config, detail=True)
    old = baseline["constraints"]["stage_constraints"]
    new = placed["constraints"]["stage_constraints"]
    assert [row["rank_ids"] for row in new] == [row["rank_ids"] for row in old]
    assert [row["ranks"] for row in new] == [row["ranks"] for row in old]
    assert [row["placement"] for row in new] == [row["placement"] for row in old]
    decision = new[0]["constraints"]["mapping"]["decisions"]["L0.q_proj"]
    move = decision["rank_execution"]
    assert move["executed_shards"] == [{"source": source, "destination": 16} for source in range(tp)]
    # Each shard moves its INT8 projection weights, input and result. The second
    # shard also traverses the horizontal mesh hop in each direction.
    shard_bytes = 32 * (32 // tp) + 32 + 32 // tp
    assert move["wire_bytes"] == shard_bytes * sum(range(1, tp + 1))
    assert sum(row["read"] for row in move["endpoint_bytes_by_tier"].values()) == tp * shard_bytes
    old_paths = baseline["constraints"]["path_costs"]
    paths = placed["constraints"]["path_costs"]
    assert {key: row["wire_bytes"] for key, row in paths.items() if row.get("kind") != "rank_move"} == {
        key: row["wire_bytes"] for key, row in old_paths.items()}
    assert placed["results"]["tokens_per_step_system"] == baseline["results"]["tokens_per_step_system"]
    assert placed["results"]["tokens_per_s"] < baseline["results"]["tokens_per_s"]


def test_rank_relocation_cli_prints_the_executed_path(tmp_path, capsys):
    from vlsr.cli import main

    model = _tiny_dense_model(tmp_path)
    cfg, output = tmp_path / "mesh.json", tmp_path / "result.json"
    cfg.write_text(json.dumps({
        "hardware": "fabric_sram_mesh",
        "workload": {"model": model.name, "context": 4, "parallelism": {"tp": 1, "pp": 3}},
        "options": {"mapper_options": {"constraints": [{"op": "L0.q_proj", "rank": 16}]}},
    }))
    assert main(["design", str(cfg), "--detail", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    assert "Rank move between mesh_rank_0_0 to mesh_rank_0_1 | 1056 B on wire" in console
    assert "Rank move between mesh_rank_0_1 to mesh_rank_0_0 | 32 B on wire" in console
    assert "1,088 B on wire" in console
    rank_order = [line.split(" ranks (", 1)[1].split(")", 1)[0] for line in console.splitlines()
                  if "layer applications" in line]
    assert rank_order == ["mesh_rank_0_0", "mesh_rank_0_1", "mesh_rank_0_2"]
    constraints = json.loads(output.read_text())["constraints"]
    assert [stage["rank_ids"] for stage in constraints["stage_constraints"]] == [[0], [16], [32]]
    assert sum(row["wire_bytes"] for row in constraints["path_costs"].values() if row["kind"] == "rank_move") == 1088


def test_ordinary_rank_relocation_runs_through_sequencer_dispatch(tmp_path):
    model = _tiny_dense_model(tmp_path)
    config = {"hardware": "fabric_hbm", "workload": {"model": str(model), "context": 4,
              "parallelism": {"tp": 2}}, "options": {"control": {
        "style": "on_chip_sequencer", "sequencer": {
            "clock_ghz": 1, "issue_cycles": 5, "initiation_cycles": 2, "queue_entries": 2,
            "source": {"classification": "characterization", "basis": "Declared sequencer cycle counts"},
        },
    }}}
    baseline = evaluate_config(config, detail=True)
    config["options"]["mapper_options"] = {"constraints": [{"op": "L0.q_proj", "rank": 1}]}
    placed = evaluate_config(config, detail=True)
    move = placed["constraints"]["mapping"]["decisions"]["L0.q_proj"]["rank_execution"]
    assert move["executed_shards"] == [{"source": 0, "destination": 1}, {"source": 1, "destination": 1}]
    assert move["wire_bytes"] == 32 * 16 + 32 + 16
    dispatch = placed["fixed_operation_time"]["launch_dispatch"]
    assert dispatch["style"] == "on_chip_sequencer"
    assert dispatch["status"] == "charged"
    assert dispatch["first_ready_s"] == pytest.approx(5e-9, abs=1e-15)
    original = baseline["fixed_operation_time"]["launch_dispatch"]
    assert dispatch["controlled_elapsed_s"] > original["controlled_elapsed_s"]


def test_named_pipeline_pin_retains_physical_rank_order(tmp_path):
    from pathlib import Path

    import yaml

    model = _tiny_dense_model(tmp_path)
    hardware = yaml.safe_load(Path("examples/systems/package_network_hardware.yaml").read_text())
    hardware["system"]["rank_order"] = [1, 0, 3, 2, 5, 4, 7, 6]
    config = {"hardware": hardware, "workload": {"model": str(model), "context": 4,
              "parallelism": {"tp": 1, "pp": 3}},
              "options": {"mapper_options": {"constraints": [{"op": "L0.q_proj", "rank": 3}]}}}
    result = evaluate_config(config)
    stages = result["constraints"]["stage_constraints"]
    assert [stage["rank_ids"] for stage in stages] == [(1,), (0,), (3,)]
    move = stages[0]["constraints"]["mapping"]["decisions"]["L0.q_proj"]["rank_execution"]
    assert move["executed_shards"] == [{"source": 1, "destination": 3}]
    assert move["wire_bytes"] == 32 * 32 + 32 + 32
    assert any(key.startswith("rank_move:fabric_chassis:") for key in move["directed_paths"])
    assert stages[0]["constraints"]["collective_schedules"]["pp.send"]["kind"] == "p2p"
    assert set(stages[0]["constraints"]["collective_path_per_rank"]) == {"fabric_board"}


# 40GBASE-KR4 traffic energy and port idle are unresolved, so the energy ledger runs on the synthetic
# board transport with a stated zero idle draw.
TEST_TRANSPORT = {"system": {"between": {"attachment": "test_board_transport"}},
                  "asserted": {"links.fabric_between.leakage_w_per_lane": {
                      "value": 0.0, "scope": "links.fabric_between",
                      "source": "Synthetic test transport with no idle draw."}}}


def _test_transport(hardware):
    hardware = {"extends": hardware} if isinstance(hardware, str) else dict(hardware)
    between = {**TEST_TRANSPORT["system"]["between"], **hardware.get("system", {}).get("between", {})}
    return {**hardware, "system": {**hardware.get("system", {}), "between": between},
            "asserted": TEST_TRANSPORT["asserted"]}


@pytest.mark.usefixtures("isolated_thermal", "board_test_transport")
def test_mesh_design_checks_all_stages_and_prices_route_length(tmp_path, monkeypatch):
    import vlsr.routed_pipeline

    monkeypatch.setattr(vlsr.routed_pipeline, "uses_layer_schedule", lambda *args: False)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 96, "intermediate_size": 192,
        "num_hidden_layers": 4, "num_attention_heads": 6, "num_key_value_heads": 3,
        "vocab_size": 96, "max_position_embeddings": 128, "tie_word_embeddings": True,
    }))
    conf = {
        "hardware": _test_transport("fabric_sram_mesh"),
        "workload": {"model": str(model), "phase": "decode", "batch": 1, "context": 32,
                     "precision": {"weights": "int4"}, "parallelism": {"tp": 3, "pp": 4}},
    }
    baseline = evaluate_config(conf, detail=True)
    longer = evaluate_config({**conf, "hardware": _test_transport({"extends": "fabric_sram_mesh",
                            "system": {"between": {"length_mm": 400}}})})
    slowed = evaluate_config({**conf, "hardware": _test_transport({"extends": "fabric_sram_mesh",
                            "logic": {"array_count": 2},
                            "system": {"between": {"transfer_clock_ghz": 0.0001}}})}, detail=True)
    stage0 = slowed["constraints"]["stage_constraints"][0]["constraints"]
    clocks = stage0["clock_domains"]
    assert any("link:fabric_between" in domain["binding_resources"] for domain in clocks["domains"].values())
    reduction = next(op for op in slowed["reports"][0]["ops"] if "mesh_tensor_collective" in op["collective_by_link"])
    cdc = {key: value for key, value in reduction["terms_s"].items() if key.startswith("clock crossing ")}
    assert cdc and max(cdc.values()) > reduction["terms_s"]["link:fabric_between"]
    assert stage0["critical_path_seconds"]["interconnect"] > 0
    wire = reduction["collective_by_link"]["mesh_tensor_collective"]["wire_bytes"]
    ranks, rounds, hops = 3, 4, 4
    chunk = wire * ranks / (rounds * hops)
    for crossing in clocks["crossings"]:
        endpoints = crossing["endpoints"]
        component = "clock crossing " + " ↔ ".join(endpoints)
        if component not in cdc:
            continue
        events = 2 * (ranks if any(port.startswith("compute:") for port in endpoints) else hops)
        words = rounds * events * ceil(chunk / crossing["word_bytes"]) / ranks
        assert reduction["energy_by_component"][component] == pytest.approx(
            words * crossing["energy_pj_per_word"] * 1e-12)
    sc = baseline["constraints"]
    stages = sc["stage_constraints"]
    assert len(stages) == 4
    assert baseline["workload"]["active_ranks"] == 12
    assert {row["tensor"] for row in stages[0]["placement"]} != {row["tensor"] for row in stages[-1]["placement"]}
    assert sum(row["seconds"] for row in stages) == pytest.approx(baseline["results"]["step_time_s"])
    assert sum(row["energy_j_per_request"] for row in stages) == pytest.approx(baseline["results"]["system_energy_j"])
    assert stages[0]["constraints"]["capacity_bytes"]["sram"]["used"] > 0
    assert baseline["results"]["tokens_per_s"] == pytest.approx(1 / baseline["results"]["step_time_s"])
    transfers = [row for name, row in sc["path_costs"].items() if name.startswith("mesh_pipeline_send")]
    assert len(transfers) == 9  # one directed link per TP rank at each of the three stage boundaries
    assert {row["stage"] for row in transfers} == {0, 1, 2}
    assert all(row["from"] in baseline["hardware"]["physical_nodes"]
               and row["to"] in baseline["hardware"]["physical_nodes"] for row in transfers)
    for stage in stages:
        floor = stage["constraints"]["physical_floor"]
        assert 0 < floor["seconds"] <= stage["seconds"]
    for path in transfers:
        resources = stages[path["stage"]]["constraints"]["physical_floor"]["resources"]
        link = resources[f"link:{path['from']}>{path['to']}:send"]
        assert link["required_work"] == path["wire_bytes"]
        assert link["seconds"] < path["seconds"]
    assert all(any(k["name"] == "pp.receive" and k["bytes_by_level"]["sram"] > 0 for k in rep["ops"])
               for rep in baseline["reports"][1:])
    for name, prior in sc["path_costs"].items():
        varied = longer["constraints"]["path_costs"][name]
        assert prior["wire_bytes"] == varied["wire_bytes"]
        assert varied["seconds"] > prior["seconds"]
        assert prior["energy_j"] == pytest.approx(varied["energy_j"])
