"""Physical paths and ordered rank-stage accounting for the SRAM mesh."""

import json

import pytest

from noblewoods.design import evaluate_config
from noblewoods.ir import Op
from noblewoods.routed_pipeline import MeshPlacement, RoutedMeshCollective, _routed_round
from noblewoods.spec import Interconnect


def test_tp3_routed_ring_forwards_through_an_active_rank():
    layout = MeshPlacement((16, 16), tp=3, pp=4, wraps=True)
    pairs = layout.ring_endpoints(0)
    routes = [layout.path(*pair) for pair in pairs]
    assert [len(path) for path in routes] == [1, 1, 2]
    assert routes[-1] == (((2, 0), (1, 0)), ((1, 0), (0, 0)))
    ic = Interconnect(link_bandwidth_bytes_per_s=1e9, latency_us=0.1, energy_pj_per_bit=2)
    hop_seconds, wire_bytes = _routed_round(routes, 100, ic)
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


def test_mesh_design_checks_all_stages_and_prices_route_length(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 96, "intermediate_size": 192,
        "num_hidden_layers": 4, "num_attention_heads": 6, "num_key_value_heads": 3,
        "vocab_size": 96, "max_position_embeddings": 128, "tie_word_embeddings": True,
    }))
    conf = {
        "hardware": "fabric_sram_mesh",
        "workload": {"model": str(model), "phase": "decode", "batch": 1, "context": 32,
                     "precision": {"weights": "int4"}, "parallelism": {"tp": 3, "pp": 4}},
    }
    baseline = evaluate_config(conf, detail=True)
    longer = evaluate_config({**conf, "hardware": {"extends": "fabric_sram_mesh",
                            "system": {"between": {"length_mm": 400}}}})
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
