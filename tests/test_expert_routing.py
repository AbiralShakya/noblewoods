"""Conservation, contention, and exact outcome costs for routed MoE."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from itertools import permutations, product
import json
import math
from pathlib import Path
import random

import pytest

from assumed_boundary_check import check_assumed_boundary, check_unsolved_rank_heat
from model_fixtures import compact_expert_decode, full_workload
from vlsr.backends import hotspot
from vlsr.backends.astrasim import link_params
from vlsr.cli import main
from vlsr.design import evaluate_config
from vlsr.evaluate import evaluate
from vlsr.expert_collectives import ExpertFabric
from vlsr.expert_evaluation import LocalCost, _route_layer
from vlsr.expert_study import study_catalog
from vlsr.ir import RankExchange
from vlsr.mappers import CapacityError
from vlsr.mappers.accelforge import accelforge_available
from vlsr.run import ModelSource, load_hw, make_scenario
from vlsr.spec import HardwareSpec, Interconnect, SystemSpec
from workloads.expert_routing import inclusion, placement_estimate, routing_options

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")
# The expert rank evaluation excludes the package solve and the joint routed heat is not solved.
ROUTED_HEAT = "Routed rank, exchange and idle heat loads are not solved jointly."


SAME_RANK = [(0, 1), (2, 3)]
SPLIT_RANK = [(0, 2), (1, 3)]
MODEL = {
    "model_type": "mixtral", "hidden_size": 32, "intermediate_size": 48,
    "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 1,
    "vocab_size": 64, "num_local_experts": 4, "num_experts_per_tok": 2,
    "max_position_embeddings": 1024, "torch_dtype": "bfloat16",
}


def subset_law(pairs, weights=(0.5, 0.5)):
    return {"law": "measured_subsets",
            "default": [{"experts": list(e), "frequency": p} for e, p in zip(pairs, weights)]}


def token_law(*events):
    return {"law": "measured_subsets", "default": {"token_groups": [
        {"tokens": tokens, "frequency": p} for tokens, p in events]}}


@pytest.fixture
def config(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps(MODEL))
    return {"hardware": "fabric_hbm",
            "workload": {"model": str(model), "phase": "decode", "batch": 2, "context": 8,
                         "parallelism": {"ep": 2, "dp": 2}},
            "options": {"thermal_policy": "ignore", "mapper": "analytic", "include_latency": False}}


def score(config, law):
    config = deepcopy(config)
    config["workload"]["build"] = {"expert_routing": law}
    return evaluate_config(config)["results"]


def layer(result):
    return result["expert_routing"]["layers"]["L0"]


@pytest.fixture(params=["default", pytest.param("hotspot", marks=pytest.mark.skipif(
    not hotspot.available(), reason="HotSpot not installed"))])
def thermal_model(request, monkeypatch):
    """Run on the default power-density model and on the opted-in HotSpot path."""
    from vlsr import backends

    request.getfixturevalue("hotspot_default")
    if request.param == "default":
        monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", None)
        monkeypatch.setenv("VLSR_DEFAULT_THERMAL_MODEL", "none")
    return request.param


def routed_thermal_basis(result, console, thermal_model):
    """Console and JSON name the thermal basis of a routed result."""
    constraints = result.get("constraints") or result["stages"][0]["constraints"]
    thermal = constraints["thermal"]
    if thermal_model == "hotspot":
        # The routed ranks are evaluated with the thermal term excluded, so no rank package is solved. Under
        # these configs' thermal_policy ignore the record is the policy-ignore counterfactual, not the assumed
        # package boundary, and the console prints that status.
        check_unsolved_rank_heat(thermal)
        assert f"HotSpot thermal   {thermal['status']}" in console.out
    else:
        assert thermal["model"] == "w_per_mm2"
        assert thermal["status"] in {"power-density screen", "unscreened: thermal policy ignore"}
        assert "average die power density" in thermal["reason"]
        assert "no joint thermal qualification" in thermal["reason"]
        assert f"Thermal basis   {thermal['status']}" in console.out
        assert thermal["reason"] in console.out
    return thermal


def exchange_power_span(result):
    phases = layer(result)["network"].values()
    assert all(phase["observed_rank_power_bounds_w"] is not None for phase in phases), (
        result["expert_routing"]["missing_evidence"]["energy"]
    )
    bounds = [bound for phase in phases for bound in phase["observed_rank_power_bounds_w"].values()]
    return max(low for low, _ in bounds), max(high for _, high in bounds)


def exchange_power_fixture(hardware):
    # Keep endpoint power well separated from the independently priced local
    # kernels so an exchange proof is observable for a range of core clocks.
    # The bonded SRAM preset retains the rated logic-die delivery route used
    # by routed exchanges and supplies priced memory without HBM.
    hardware["extends"] = "fabric_hbm_hybrid_cache"
    # Use fabric_hbm's logic outline: its usable edge is 0.7 * sqrt(840) mm,
    # enough for each synthetic 64-lane optical port's 18 mm contiguous edge.
    hardware["dies"] = [{"name": "logic", "area_mm2": 840}]
    classes = ["activation", "kv_cache", "recurrent_state", "weight", "embedding_table"]
    hardware["tiers"] = [
        {"name": "hbm", "_delete": True},
        {"name": "sram", "classes": classes, "auto_classes": classes},
    ]
    link = "links.fabric_between"
    hardware["asserted"] = {
        f"{link}.{field}": {"value": value, "source": "Synthetic endpoint-power test load.", "scope": link}
        for field, value in (("energy_pj_per_bit", 256), ("fixed_pj_per_bit", 256), ("switching_pj_per_toggle", 0))
    }
    # Hold carrier standby fixed while varying the test network's exchange load.
    hardware["asserted"]["links.carrier_bond.leakage_w_per_lane"] = {
        "value": 1e-6, "source": "Synthetic carrier standby for the exchange fixture.", "scope": "links.carrier_bond",
    }


def design_cli(config, tmp_path, capsys, status=0):
    path = tmp_path / "design.json"
    output = tmp_path / "result.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path), "--detail", "--json-out", str(output)]) == status
    return json.loads(output.read_text()), capsys.readouterr()


def graph_config(config):
    stage = {"name": "generate", "pool": "accelerators", "workload": config["workload"]}
    if "placement" in config:
        stage["placement"] = config["placement"]
    return {"pools": {"accelerators": {"hardware": config["hardware"]}}, "stages": [stage],
            "options": config["options"], "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1}}}


@pytest.mark.usefixtures("characterized_test_fabric")
def test_expert_product_replay_reuses_rank_local_evaluations(config):
    from vlsr.fixed_plan import capture_product

    config["workload"].update(batch=1, parallelism={}, build={"expert_routing": {"law": "uniform_subsets"}})
    config["options"]["assumption_sensitivity"] = True
    graph = graph_config(config)
    graph["schedule"].update(requests={"mix": [{"prompt_tokens": 8, "output_tokens": 1},
                                              {"prompt_tokens": 9, "output_tokens": 1}]},
                             slo={"ttft_s": 1, "tpot_s": 1}, simulation={"duration_s": 0.002,
                             "arrival_rates_rps": [1000], "arrival_process": "regular", "max_batch_size": 1})
    nominal, plan = capture_product(evaluate_config, graph)
    replay = plan.replay(reuse_evaluations=True)
    assert replay["results"] == nominal["results"]
    assert replay["simulation"]["profiled_shapes"] == nominal["simulation"]["profiled_shapes"] == 2
    pricing = plan.replay(reuse_evaluations=True, _pricing_only=True)
    assert pricing["results"]["tokens_per_s"] == nominal["results"]["tokens_per_s"]
    assert pricing["results"]["tokens_per_j"] == nominal["results"]["tokens_per_j"]


@pytest.mark.usefixtures("characterized_test_fabric")
def test_equal_marginals_different_peaks_and_outcome_mapping(config):
    results = [score(config, subset_law(pairs)) for pairs in (SAME_RANK, SPLIT_RANK)]
    for result, pairs, peak in zip(results, (SAME_RANK, SPLIT_RANK), (3, 2)):
        routed = layer(result)
        assert routed["inclusion_probabilities"] == (0.5,) * 4
        assert routed["expected_peak_assignments"] == pytest.approx(peak)
        assert routed["estimate"]["method"] == "exact"
        assert routed["estimate"]["outcomes"] == 4
        ranks = routed["rank_layout"]
        assert sum(rank["expected_assignments"] for rank in ranks) == pytest.approx(4)
        assert sum(rank["expected_distinct_experts"] for rank in ranks) == pytest.approx(3)
        assert sum(rank["expected_expert_gemm_flops"] for rank in ranks) == 4 * 6 * 32 * 48
        cases = [score(config, token_law((tokens, 1.0))) for tokens in product(pairs, repeat=2)]
        for phase, cost in routed["expected_phase_seconds"].items():
            assert cost == pytest.approx(sum(layer(r)["expected_phase_seconds"][phase] for r in cases) / 4)
        assert result["step_time_s"] == pytest.approx(sum(r["step_time_s"] for r in cases) / 4)
        assert result["expert_routing"]["system_energy_j"] == pytest.approx(
            sum(r["expert_routing"]["system_energy_j"] for r in cases) / 4)
        assert sum(rank["energy_j"] for rank in result["expert_routing"]["ranks"]) == pytest.approx(
            result["expert_routing"]["system_energy_j"])
        assert sum(result["time_by_component"].values()) == pytest.approx(result["step_time_s"])
        assert all(rank["expected_local_busy_s"] <= routed["expected_seconds"] for rank in ranks)


def test_ranges_keep_the_expert_rank_and_outcome_calls(config):
    config["workload"].update(batch=1, parallelism={}, build={"expert_routing": subset_law(SAME_RANK)})
    config["options"].update(include_latency=True, estimate_range={"terms": [{
        "id": "operand_read", "target": {"kind": "memory_port", "name": "sram", "direction": "read"},
        "unit": "ns", "low": 10, "high": 10, "includes": "A disjoint read-port timing increment.",
        "source": {"classification": "derivation", "url": "https://example.com/port", "section": "Read port"},
    }]})
    result = evaluate_config(config)
    estimate = result["estimate_range"]
    main, realistic = (estimate[key] for key in ("optimistic", "realistic"))
    assert realistic["status"] in {"complete", "incomplete"}
    assert main["plan_id"] == realistic["plan_id"]
    assert estimate["terms"]["operand_read"]["cases"]["realistic"]["event_count"] > 0
    assert "expert_routing.outcome_weighted_timing" in result["fixed_operation_time"]["memory_first_access"]["missing"]
    config["options"]["assumption_sensitivity"] = True
    with_sensitivity = evaluate_config(config)["estimate_range"]
    assert with_sensitivity["optimistic"]["plan_id"] == main["plan_id"]
    assert with_sensitivity["realistic"]["metrics"] == realistic["metrics"]


def test_expert_exchange_scope_keeps_declared_startup_increment():
    from vlsr.expert_study import scope_exchange

    hw = load_hw("fabric_hbm")
    name, propagation = next(iter(hw.meta["expert_wire_propagation_ns"].items()))
    nominal = scope_exchange(hw)
    changed = scope_exchange(replace(hw, meta={**hw.meta, "range_network": {name: ("endpoint_startup", 10)}}))
    assert nominal.links[name].latency_ns == propagation
    assert changed.links[name].latency_ns == propagation + 10


def test_barriers_allow_different_critical_ranks(config):
    w = config["workload"]
    law = token_law((SAME_RANK, 1))
    source = ModelSource(w["model"], build={"expert_routing": law})
    site, = source.workload(make_scenario("decode", 2, 8, None, w["parallelism"])).expert_program
    per_rank = {"pack": (9, 1), "experts": (1, 9), "unpack": (2, 1)}

    def local(_, lane, phase, rows, diagonal):
        return LocalCost(per_rank[phase][lane], {}, {}, 0, 0)

    details, _, _ = _route_layer(0, site, network("ring"), 2, 1, local, [0, 0], None, set())
    assert details["expected_phase_seconds"] == {"pack": 9, "dispatch": 0, "experts": 9, "return": 0, "unpack": 2}
    assert details["expected_seconds"] == 20
    assert [r["expected_local_busy_s"] for r in details["rank_layout"]] == [12, 11]


def test_weighted_successive_inclusion_and_occupancy_cross_checked_by_draws():
    weights = {"law": "weighted_without_replacement", "default": [1, 0.5, 0.5]}
    law = routing_options(weights).for_layer(0, 3, 2)
    probs = law.marginals()
    assert probs == pytest.approx([5 / 6, 7 / 12, 7 / 12])
    rng = random.Random(7)
    counts, touched = Counter(), Counter()
    for _ in range(10000):
        first, second = law.group(rng, 2)
        counts.update(first)
        counts.update(second)
        touched.update(set(first) | set(second))
    assert [counts[e] / 20000 for e in range(3)] == pytest.approx(probs, abs=0.012)
    assert [touched[e] / 10000 for e in range(3)] == pytest.approx(law.occupancy(probs, 2), abs=0.012)


def test_weighted_successive_fallback_matches_independent_ordered_draw_probabilities():
    # The grouped prefixes fit for both cases. Only choose(64, 2) fits the named subset budget.
    for experts in (64, 65):
        weights = [8] * 8 + [1] * (experts - 8)
        settings = routing_options({"law": "weighted_without_replacement", "default": weights, "max_samples": 12000})
        law = settings.for_layer(0, experts, 2)
        assert bool(law.subsets) == (experts == 64)
        mass = sum(weights)
        expected = [0.0] * 3
        for i, j in permutations(range(experts), 2):
            expected[int(i < 8) + int(j < 8)] += weights[i] / mass * weights[j] / (mass - weights[i])
        rng = random.Random(108)
        draws = 12000
        observed = Counter(sum(e < 8 for e in law.draw(rng)) for _ in range(draws))
        assert [observed[k] / draws for k in range(3)] == pytest.approx(expected, abs=0.013)
        placement = placement_estimate(law, 1, settings, "placement")
        assert placement.inclusion_draws == (draws if experts == 65 else 0)
        assert sum(placement.inclusion[:8]) == pytest.approx(expected[1] + 2 * expected[2], abs=0.02)


def test_measured_token_correlation_and_local_remote_bytes(config):
    config["options"]["include_latency"] = True
    local = layer(score(config, token_law((SAME_RANK, 1))))
    remote = layer(score(config, token_law((SAME_RANK[::-1], 1))))
    assert local["expected_assignments_matrix"] == [[2, 0], [0, 2]]
    assert remote["expected_assignments_matrix"] == [[0, 2], [2, 0]]
    for phase, tx in remote["network"].items():
        assert local["network"][phase]["expected_link_bytes"] == []
        assert sum(tx["expected_injected_bytes_by_rank"]) == 4 * tx["row_bytes"]
        assert tx["expected_propagation_s"] > 0
    correlated = layer(score(config, token_law(([SAME_RANK[0]] * 2, 0.5), ([SAME_RANK[1]] * 2, 0.5))))
    assert correlated["expected_peak_assignments"] == 4
    assert correlated["placement_expected_distinct_by_expert"] == (0.5,) * 4
    assert sum(r["expected_distinct_experts"] for r in correlated["rank_layout"]) == 2


def test_rank_layout_multiplies_shards_and_only_counts_tokens_once(config):
    config["workload"]["parallelism"] = {"tp": 2, "ep": 1, "dp": 2}
    config["workload"]["batch"] = 4
    result = score(config, token_law((SAME_RANK, 1)))
    routed = layer(result)
    assert result["tokens_per_step_system"] == 4
    assert routed["expert_tp"] == 2
    assert routed["expert_dp_groups"] == 2
    assert routed["dense_replicas_per_ep_group"] == 1
    assert routed["expected_expert_shard_rows_system"] == 16
    assert sum(r["expected_expert_gemm_flops"] for r in routed["rank_layout"]) == 8 * 6 * 32 * 48
    assert routed["expected_assignments_matrix"] == [[2, 2, 0, 0], [2, 2, 0, 0],
                                                      [0, 0, 2, 2], [0, 0, 2, 2]]


@pytest.mark.parametrize("phase,batch,context,mb,tokens", [("prefill", 4, 3, 2, 12), ("decode", 4, 3, 2, 4)])
def test_microbatch_conserves_routed_rows(config, phase, batch, context, mb, tokens):
    config["workload"].update(phase=phase, batch=batch, context=context,
                              parallelism={"dp": 2, "ep": 2, "microbatches": mb})
    routed = layer(score(config, subset_law([(0, 2)], [1])))
    assert routed["microbatches"] == mb
    assert sum(r["expected_assignments"] for r in routed["rank_layout"]) * mb == tokens * 2


def network(topology, ports=2, dims=None, hierarchy=None, ranks=4):
    forwarding = switch_forwarding() if topology == "switch" else None
    ic = Interconnect(topology, 100e6, ports, 3.0, 1.0, dims, switch_forwarding=forwarding)
    return ExpertFabric(HardwareSpec("test", [], [], system=SystemSpec(
        chips=ranks, interconnect=ic, collective_hierarchy=hierarchy or {})), ranks)


@pytest.mark.usefixtures("int8_formats")
def test_direct_neighbor_mesh_uses_each_direction_at_its_physical_rate(config):
    config["options"]["include_latency"] = True
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**MODEL, "num_local_experts": 8}))
    config["hardware"] = {"extends": "fabric_hbm", "system": {"between": {"topology": "mesh2d"}}}
    config["workload"].update(batch=4, parallelism={"dp": 4, "ep": 4})
    apart, together = [
        score(config, token_law((event, 1)))["expert_routing"]
        for event in ([(0, 2), (0, 2), (4, 6), (4, 6)], [(2, 3), (0, 1), (4, 5), (6, 7)])
    ]
    bandwidth = apart["links"]["between"]["port_bandwidth_bytes_per_s"]
    a, b = (case["layers"]["L0"]["network"]["dispatch"] for case in (apart, together))
    assert a["expected_wire_bytes_by_fabric"] == b["expected_wire_bytes_by_fabric"] == {"between": 160}
    assert a["expected_propagation_s"] == b["expected_propagation_s"] > 0
    assert max(edge["bytes"] for edge in a["expected_link_bytes"]) == 40
    assert max(edge["bytes"] for edge in b["expected_link_bytes"]) == 80
    assert a["expected_service_s"] == pytest.approx(40 / bandwidth)
    assert b["expected_service_s"] == pytest.approx(80 / bandwidth)


def test_hierarchy_prices_direct_package_and_stripe_paths():
    inside = dict(topology="ring", link_bandwidth_bytes_per_s=200e6, energy_pj_per_bit=1,
                  latency_us=0.5, links_per_chip=1)
    fabric = network("ring", hierarchy={"ranks_per_package": 2, "within": inside})
    exchange = fabric.price(RankExchange({(3, 2): 100, (0, 2): 100}))
    assert exchange.wire_bytes == {("between", 0, 2): 100, ("within", 3, 2): 100}
    assert exchange.seconds == pytest.approx(2e-6)
    assert sum(exchange.energy_by_rank.values()) == pytest.approx(100 * 8 * 4e-12)


@pytest.mark.usefixtures("characterized_test_fabric")
def test_hot_cold_placement_uses_layer_law_on_every_rank(config):
    config["placement"] = [{"experts": "hot:2", "level": "sram"},
                           {"experts": "cold:2", "level": "hbm"}]
    law = subset_law(SPLIT_RANK, (0.8, 0.2))
    routed = layer(score(config, law))
    for rank, hot, cold in zip(routed["rank_layout"], (0, 2), (1, 3)):
        assert set(rank["expert_tiers"][str(hot)].values()) == {"sram"}
        assert set(rank["expert_tiers"][str(cold)].values()) == {"hbm"}
        assert rank["expected_fetches_by_expert"][str(hot)] == pytest.approx(0.96)
        assert rank["expected_fetches_by_expert"][str(cold)] == pytest.approx(0.36)
    spec = config["workload"]
    source = ModelSource(spec["model"], build={"expert_routing": law})
    wl = source.workload(make_scenario("decode", 2, 8, None, spec["parallelism"]))
    hw = load_hw(config["hardware"])
    opts = dict(mapper="analytic", placement=config["placement"], thermal_policy="ignore")
    base = evaluate(hw, wl, **opts)
    slower = replace(hw, memory=[replace(tier, energy_pj_per_bit=tier.energy_pj_per_bit * 2)
                                 if tier.name == "sram" else tier for tier in hw.memory])
    assert evaluate(slower, wl, **opts).system_energy_j > base.system_energy_j


SEEDED_LAW = {"law": "uniform_subsets", "seed": 67, "min_samples": 32, "max_samples": 256, "relative_se": 0.1}
_SEEDED_LAYERS = {}


def seeded_large_layer(config, batch):
    """Evaluate the seeded large case once per worker and batch."""
    if batch not in _SEEDED_LAYERS:
        _SEEDED_LAYERS[batch] = layer(score(config, SEEDED_LAW))
    return deepcopy(_SEEDED_LAYERS[batch])


@pytest.mark.parametrize("group", ["repeat", "precision", "peak", "conservation"])
def test_seeded_large_case_reports_precision_and_conserves(config, full_workload, group):
    batch = 10 if full_workload else 8
    config["workload"]["batch"] = batch  # Six subsets per token, above exact enumeration.
    one = seeded_large_layer(config, batch)
    if group == "repeat":
        two = layer(score(config, SEEDED_LAW))
        assert one == two
    elif group == "precision":
        assert not one["estimate"]["converged"]
        assert one["estimate"]["standard_error_s"] > 0
    elif group == "peak":
        assert one["expected_peak_assignments"] == pytest.approx(batch + sum(
            abs(a - b) * math.comb(batch, a) * math.comb(batch - a, b) / 6 ** (a + b) * (2 / 3) ** (batch - a - b)
            for a in range(batch + 1) for b in range(batch + 1 - a)), abs=0.55)
    else:
        assert sum(r["expected_assignments"] for r in one["rank_layout"]) == pytest.approx(2 * batch)


@pytest.mark.usefixtures("characterized_test_fabric")
def test_expert_permutation_and_rank_renaming_preserve_cost(config):
    law = subset_law([(0, 2), (1, 3)], (0.7, 0.3))
    expected = score(config, law)
    permuted = score(config, subset_law([(3, 1), (2, 0)], (0.7, 0.3)))
    assert permuted["step_time_s"] == pytest.approx(expected["step_time_s"], rel=1e-12)
    for metric in ("tokens_per_s", "tokens_per_j"):
        assert permuted[metric] == pytest.approx(expected[metric], rel=1e-12)


@pytest.mark.parametrize("raw,field", [
    ('{"layers":{"0":[],"0":[]}}', "duplicate"),
    ('{"layers":{"0":[],"00":[]}}', "duplicate physical layer"),
    ('{"layers":{"9":[]}}', "physical MoE"),
    ('{"layers":{"0":[{"experts":[0,0],"frequency":1}]}}', "distinct expert IDs"),
    ('{"layers":{"0":[{"experts":[0,1],"frequency":0.9}]}}', "frequencies"),
    ('{"layers":{"0":[{"experts":[0,1],"frequency":NaN}]}}', "finite"),
    ('[]', "mapping"),
])
def test_malformed_routing_file_via_cli(tmp_path, config, capsys, raw, field):
    (tmp_path / "law.json").write_text(raw)
    config["workload"]["build"] = {"expert_routing": {"law": "measured_subsets", "file": "law.json"}}
    design = tmp_path / "design.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design)]) == 2
    error = capsys.readouterr().err.strip()
    assert "workload.build.expert_routing" in error
    assert field in error
    assert len(error.splitlines()) == 1


def test_legacy_bounds_and_marginal_conflict(config):
    config["workload"]["build"] = {"expert_probs": {0: [0.5] * 4}}
    result = evaluate_config(config)
    summary = result["workload"]["expert_routing_layers"]["L0"]
    assert summary["expected_peak_assignments_bounds"] == (2, 4)
    assert summary["expected_assignments_by_ep_rank"] == [2, 2]
    config["workload"]["build"]["expert_routing"] = {"law": "uniform_subsets"}
    with pytest.raises(ValueError, match="choose a joint law or workload.build.expert_probs"):
        evaluate_config(config)


@pytest.mark.usefixtures("characterized_test_fabric")
def test_named_graph_uses_same_rank_schedule_after_renaming(config, tmp_path):
    workload = config["workload"]
    workload["build"] = {"expert_routing": subset_law(SAME_RANK)}
    renamed = tmp_path / "other_model.json"
    renamed.write_text(Path(workload["model"]).read_text())
    results = []
    for pool, stage, model in (("accelerators", "generate", workload["model"]),
                               ("islands", "iterate", str(renamed))):
        graph = {"pools": {pool: {"hardware": config["hardware"]}},
                 "stages": [{"name": stage, "pool": pool, "workload": {**workload, "model": model}}],
                 "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1}},
                 "options": config["options"]}
        results.append(evaluate_config(graph))
    assert results[0]["results"] == results[1]["results"]
    assert (results[0]["stages"][0]["constraints"]["expert_routing"]
            == results[1]["stages"][0]["constraints"]["expert_routing"])


@pytest.mark.usefixtures("characterized_test_fabric")
def test_mapped_call_ceiling_matches_serial_width_one_resource(config):
    config["workload"].update(batch=1, parallelism={"dp": 1, "ep": 1},
                              build={"expert_routing": subset_law([SAME_RANK[0]], [1])})
    call = evaluate_config(config)["results"]["step_time_s"]
    graph = graph_config(config)
    graph["schedule"]["requests"]["mix"] = [{"prompt_tokens": 8, "output_tokens": 1}]
    graph["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    graph["schedule"]["simulation"] = {"duration_s": 502.4 * call, "warmup_s": 102.4 * call,
                                       "max_batch_size": 1, "arrival_rates_rps": [4 / call],
                                       "arrival_process": "regular", "batching": "continuous"}
    result = evaluate_config(graph)
    assert result["simulation"]["best"] is None
    metrics, = result["simulation"]["candidates"]
    assert result["stages"][0]["seconds_per_call"] == call
    assert metrics["output_tokens_per_s"] == pytest.approx(result["results"]["tokens_per_s"], rel=1 / 400)
    assert metrics["resource_utilization"]["pool:accelerators"] == pytest.approx(1)
    assert metrics["emitted_output_tokens"] == 400


@pytest.mark.usefixtures("characterized_test_fabric")
def test_saturated_width_two_simulation_matches_the_routed_network_call(review_exchange, thermal_model):
    config = review_exchange
    config["workload"].update(context=8, parallelism={"tp": 2, "ep": 2})
    graph = graph_config(config)
    graph["schedule"]["requests"]["mix"] = [{"prompt_tokens": 8, "output_tokens": 1}]
    graph["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    duration, arrival_interval, batch_wait = 0.005, 1e-6, 1e-5
    graph["schedule"]["simulation"] = {"duration_s": duration, "max_batch_size": 2, "batch_wait_s": batch_wait,
                                       "arrival_rates_rps": [1 / arrival_interval], "arrival_process": "regular"}
    result = evaluate_config(graph)
    stage, = result["stages"]
    dispatch = layer(stage["constraints"])["network"]["dispatch"]
    assert dispatch["expected_payload_bytes"] == 4 * dispatch["row_bytes"]
    assert stage["seconds_per_call"] > dispatch["expected_service_s"] > 0
    # Both thermal bases publish the routed rate. On HotSpot the local rank evaluations exclude
    # the thermal term, so no rank package is solved and the assumed package boundary (which
    # states each pool's package is solved) does not apply; under the config's thermal_policy
    # ignore the stage is that named counterfactual. The power-density model screens average
    # die load. The saturated arrival rate misses the SLO, so no candidate is best.
    assert result["results"]["feasibility_status"] == "feasible"
    thermal = stage["constraints"]["thermal"]
    if thermal_model == "hotspot":
        assert (thermal["model"], thermal["status"]) == ("hotspot", "counterfactual: thermal policy ignore")
        assert "package heat is not solved" in thermal["reason"] and "assumed" not in thermal
    else:
        assert thermal["model"] == "w_per_mm2" and "no joint thermal qualification" in thermal["reason"]
    assert result["simulation"]["best"] is None
    metrics, = result["simulation"]["candidates"]
    assert metrics["slo_attainment"] < 1
    rate = result["results"]["tokens_per_s"]
    assert rate == pytest.approx(2 / stage["seconds_per_call"], rel=1e-12)
    # The second arrival fills the first batch. Two more arrive during every call, keeping the pool busy.
    assert arrival_interval < batch_wait and 2 * arrival_interval < stage["seconds_per_call"]
    # After the initial fill, only one batch can still be in flight at the horizon.
    assert metrics["measurement_s"] == duration
    assert metrics["output_tokens_per_s"] == pytest.approx(metrics["emitted_output_tokens"] / duration, rel=1e-12)
    assert metrics["output_tokens_per_s"] <= rate
    assert 0 <= rate * (duration - arrival_interval) - metrics["emitted_output_tokens"] <= 2
    assert metrics["resource_utilization"]["pool:accelerators"] == pytest.approx(1, abs=0.002)
    assert result["simulation"]["precision_status"] == "exact"


@pytest.mark.usefixtures("characterized_test_fabric")
def test_routed_decode_receives_chunked_kv_handoff(config):
    config["workload"].pop("context")
    config["workload"].update(parallelism={"tp": 2, "ep": 2}, build={"expert_routing": subset_law(SPLIT_RANK)})
    graph = graph_config(config)
    graph["options"]["exclude_terms"] = ["thermal"]
    graph["pools"]["prompt_pool"] = {"hardware": config["hardware"]}
    graph["stages"].insert(0, {"name": "prompt", "pool": "prompt_pool",
                              "workload": {**config["workload"], "phase": "prefill", "build": {}}})
    graph["links"] = {"handoff": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 45}}
    graph["transfers"] = [{"from": "prompt", "to": "generate", "tensor": "kv_cache", "link": "handoff"}]
    graph["schedule"].update(
        requests={"mix": [{"prompt_tokens": 8, "output_tokens": 2}], "prompt_chunk_tokens": 4},
        slo={"ttft_s": 1, "tpot_s": 1},
        simulation={"duration_s": 0.005, "arrival_rates_rps": [2000], "arrival_process": "regular",
                    "max_batch_size": 2},
    )

    result = evaluate_config(graph)
    assert result["results"]["feasible"] is True
    assert layer(result["stages"][1]["constraints"])["network"]["dispatch"]["expected_payload_bytes"] > 0
    handoff, = result["transfers"]
    assert handoff["bytes_per_call"] == 2 * 8 * 2 * 2 * 8 * 2  # batch, positions, K/V, heads, head width, BF16
    assert handoff["source_copy_s_per_request"] > 0 and handoff["target_copy_s_per_request"] > 0
    assert result["latency"]["first_output_milestone"] == "terminal prefill sampling"
    assert handoff["latency"]["tpot_contribution_s"] > 0
    simulation = result["simulation"]
    assert simulation["precision_status"] == "exact"
    assert simulation["admission"]["handoff"]["destination_reserved_at"] == "link:handoff:read"
    candidate, = simulation["candidates"]
    assert candidate["emitted_output_tokens"] > candidate["arrivals"]


def test_looped_physical_layer_reuses_law_and_residence(config):
    from workloads.builders import BuildOptions, build_workload

    spec = config["workload"]
    source = ModelSource(spec["model"])
    model = source.model_config()
    physical = replace(model.layers[0], looped=True)
    model = replace(model, layers=(physical,), schedule=((0, 0), (0, 1)))
    scenario = make_scenario("decode", 2, 8, None, spec["parallelism"])
    law = {"law": "measured_subsets", "layers": {0: subset_law(SPLIT_RANK)["default"]}}
    workload = build_workload(model, scenario, BuildOptions(expert_routing=law))
    result = evaluate(load_hw(config["hardware"]), workload, mapper="analytic", thermal_policy="ignore")
    first, second = result.expert_routing["layers"].values()
    assert first["physical_layer"] == second["physical_layer"] == 0
    assert first["expected_peak_assignments"] == second["expected_peak_assignments"] == 2
    immutable = [item for item in result.residency if ".moe.experts." in item.tensor]
    assert len(immutable) == 4
    assert sum(item.bytes for item in immutable) == sum(first["rank_layout"][0]["expert_resident_bytes_by_tier"].values())


def test_mapped_expert_ops_keep_checkpoint_and_scenario_compute_formats(config):
    spec = config["workload"]
    source = ModelSource(spec["model"], build={"expert_routing": subset_law(SAME_RANK)})
    scenario = make_scenario("decode", 2, 8, {"weights": "int8", "activations": "bf16", "compute": "int8"},
                             spec["parallelism"])
    site = source.workload(scenario).expert_program[0]
    ops = site.operations("experts", (1, 2), 1)
    gems = [op for op in ops if op.kind == "matmul"]
    assert [op.m for op in gems] == [1, 2, 1, 2]
    assert all(op.compute_fmt == "int8" for op in gems)
    assert sum("quant_act" in op.name for op in ops) == 4


def test_busiest_rank_capacity_and_barrier_pipeline_metadata(config):
    config["workload"].update(batch=4, parallelism={"dp": 2, "ep": 2, "microbatches": 2},
                              build={"expert_routing": subset_law(SAME_RANK)})
    config["placement"] = [{"experts": [2, 3], "level": "sram"}]
    result = evaluate_config(config)
    assert result["results"]["pipeline"]["microbatches"] == 2
    assert result["results"]["pipeline"]["token_latency_s"] == result["results"]["step_time_s"]
    cap = result["constraints"]["capacity_bytes"]["sram"]
    assert cap["used"] == sum(result["constraints"]["resident_bytes_by_class"]["sram"].values())
    assert result["constraints"]["expert_layer_assignments_by_tier"] == {"hbm": 2, "sram": 2}


def test_bank_pin_resolves_all_shards_and_formats_report(config):
    spec = config["workload"]
    source = ModelSource(spec["model"], build={"expert_routing": subset_law(SAME_RANK)})
    wl = source.workload(make_scenario("decode", 2, 8, None, spec["parallelism"]))
    report = evaluate(load_hw(config["hardware"]), wl, mapper="analytic", thermal_policy="ignore",
                      pin={"L0.moe.experts.down": "sram"})
    ranks = report.expert_routing["layers"]["L0"]["rank_layout"]
    assert all(placement["down"] == "sram" for rank in ranks for placement in rank["expert_tiers"].values())
    assert "thermal unchecked" in report.format()


def test_unsupported_parallel_layout_has_a_one_line_cli_error(config, tmp_path, capsys):
    config["workload"].update(batch=6, parallelism={"tp": 2, "ep": 3, "dp": 3},
                              build={"expert_routing": {"law": "uniform_subsets"}})
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path)]) == 2
    message = capsys.readouterr().err.strip()
    assert "workload.parallelism.ep" in message
    assert len(message.splitlines()) == 1


def test_single_port_ring_prices_direct_direction_and_refuses_relay():
    fabric = network("ring", ports=1)
    direct = fabric.price(RankExchange({(3, 0): 100}))
    assert direct.seconds == pytest.approx(2e-6)
    assert direct.wire_bytes == {("between", 3, 0): 100}
    with pytest.raises(ValueError, match="through rank 1 needs .* forwarding"):
        fabric.price(RankExchange({(0, 3): 100}))
    with pytest.raises(ValueError, match="TP group on the between ring must fill the ring"):
        fabric.validate_tensor_groups(2)


@pytest.mark.usefixtures("characterized_test_fabric")
def test_dense_and_routed_work_follow_capped_voltage_energy(config):
    spec = config["workload"]
    source = ModelSource(spec["model"], build={"expert_routing": subset_law(SAME_RANK)})
    wl = source.workload(make_scenario("decode", 2, 8, None, spec["parallelism"]))
    hw = load_hw(config["hardware"])
    compute = [replace(unit, vf_curve=((0.001 * unit.freq_ghz, 0.1), (unit.freq_ghz, 1)),
                       energy_pj_per_mac={key: value * 10000 for key, value in unit.energy_pj_per_mac.items()})
               if unit.macs_per_pe_per_cycle else unit for unit in hw.compute]
    hw = replace(hw, compute=compute)
    opts = dict(mapper="analytic", thermal_policy="ignore", exclude_terms=("static_power",))
    capped = evaluate(hw, wl, **opts)
    full = evaluate(replace(hw, package=replace(hw.package, power_limit_w=None)), wl, **opts)
    assert capped.step_time_s > full.step_time_s
    assert capped.system_energy_j < full.system_energy_j
    assert capped.throttle_factor < 1
    assert capped.effective_clock_ghz == {}
    assert capped.expert_routing["clock_scope"] == "minimum observed kernel clocks over ranks and evaluated outcomes"
    assert any("power limit" in cause for cause in capped.clock_limited_by)
    assert sum(r["energy_j"] for r in capped.expert_routing["ranks"]) == pytest.approx(capped.system_energy_j)


def test_within_package_exchange_uses_the_within_fabric(config):
    import yaml
    from vlsr.run import HW_DIR

    raw = yaml.safe_load((HW_DIR / "fabric_hbm_in_package.yaml").read_text())
    raw["system"]["packages"] = 1
    raw["system"].pop("between")
    fabric = ExpertFabric(load_hw(raw), 2)
    exchange = fabric.price(RankExchange({(0, 1): 100}))
    assert exchange.wire_bytes == {("within", 0, 1): 100}
    assert fabric.interconnects["within"].link == "fabric_within"


def test_nearly_normalized_marginals_cannot_invert_the_peak_bounds(config):
    config["workload"].update(batch=1, parallelism={"dp": 1, "ep": 1},
                              build={"expert_probs": {0: [1, 1, 1e-7, 0]}})
    bounds = evaluate_config(config)["workload"]["expert_routing_layers"]["L0"]["expected_peak_assignments_bounds"]
    assert bounds == (2, 2)


def test_exchange_system_energy_counts_once_even_with_receiver_cap_bound():
    flow = network("ring").price(RankExchange({(0, 1): 100, (2, 1): 100}))
    leg = 100 * 8 * 3e-12
    assert flow.energy_by_rank == pytest.approx({0: leg, 2: leg})
    assert flow.endpoint_energy_upper_bound_j == pytest.approx({0: leg, 1: 2 * leg, 2: leg})


def test_switch_envelope_bounds_both_attached_legs():
    fabric = network("switch")
    pairs = [(0, 1), (1, 0), (0, 2)]
    bound = fabric.endpoint_power_bound(pairs)
    port_watts = 200e6 * 8 * 3e-12
    assert bound == pytest.approx({0: 2 * port_watts, 1: 2 * port_watts, 2: port_watts})
    exchange = fabric.price(RankExchange({pair: 100 for pair in pairs}))
    for rank, joules in exchange.endpoint_energy_upper_bound_j.items():
        assert joules / exchange.service_seconds <= bound[rank]


def test_hierarchical_exchange_charges_each_direct_switch_path():
    hierarchy = {"ranks_per_package": 2, "within": {
        "topology": "switch", "link_bandwidth_bytes_per_s": 100e6, "links_per_chip": 1,
        "energy_pj_per_bit": 2, "latency_us": 0.5,
        "switch_forwarding": switch_forwarding(bandwidth=80e6, latency=40, energy=4),
    }}
    fabric = network("switch", hierarchy=hierarchy)
    exchange = fabric.price(RankExchange({(0, 2): 120, (2, 3): 120}))
    assert exchange.switch_buffer_bytes == {"between-switch-0": 120, "within-switch-1": 120}
    assert exchange.propagation_seconds == pytest.approx(2 * 1e-6 + 50e-9)
    assert exchange.service_seconds == 120 / 80e6
    assert exchange.binding == "switch forwarding"
    assert exchange.energy_by_switch == pytest.approx(
        {"between-switch-0": 120 * 8 * 5e-12, "within-switch-1": 120 * 8 * 4e-12}, abs=1e-18)


def test_shared_direction_link_is_refused(config):
    hw = load_hw(config["hardware"])
    name = hw.system.interconnect.link
    unsupported = replace(hw, links={**hw.links, name: replace(hw.links[name], shared_directions=True)})
    with pytest.raises(ValueError, match="requires separate directions"):
        ExpertFabric(unsupported, 2)


@pytest.mark.usefixtures("characterized_test_fabric")
def test_dedicated_graph_uses_rank_local_kv_residence(config, tmp_path, capsys):
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**MODEL, "hidden_size": 1024, "intermediate_size": 1024,
                                 "max_position_embeddings": 16384}))
    config["workload"].update(context=7000, build={"expert_routing": token_law((SAME_RANK, 1))})
    config["placement"] = [{"experts": [2, 3], "level": "sram"}]
    standalone, _ = design_cli(config, tmp_path, capsys)
    graph, console = design_cli(graph_config(config), tmp_path, capsys)
    joint = standalone["results"]["expert_routing"]
    assert graph["results"]["feasible"] is standalone["results"]["feasible"] is True
    assert graph["stages"][0]["seconds_per_call"] == standalone["results"]["step_time_s"]
    assert graph["results"]["tokens_per_s"] == standalone["results"]["tokens_per_s"] > 0
    assert graph["stages"][0]["constraints"]["expert_routing"] == joint
    kv_tiers = {r["level"] for r in standalone["report"]["residency"] if r["tensor"] == "L0.kv"}
    assert kv_tiers == {"sram", "hbm"}
    capacity = graph["schedule"]["shared_pool_capacity"]["accelerators"]
    assert capacity["sram"]["rank"] != capacity["hbm"]["rank"]
    for tier, row in capacity.items():
        actual = joint["ranks"][row["rank"]]["capacity_by_tier"][tier]
        assert row["persistent_bytes"] + row["workspace_bytes"] == actual["required_bytes"]
        assert actual["required_bytes"] == max(r["capacity_by_tier"][tier]["required_bytes"] for r in joint["ranks"])
    assert "sram (rank " in console.out


def test_sampled_rare_exchange_conditions_rate_cost_and_slo(config, tmp_path, capsys, thermal_model,
                                                             synthetic_optical_attachment):
    config["hardware"] = {"extends": "fabric_hbm", "power_limit_w": 160, "system": {
        "packages": 24, "between": {"attachment": synthetic_optical_attachment, "lanes": 64, "lane_gbps": 90}}}
    exchange_power_fixture(config["hardware"])
    config["placement"] = [{"class": "weight", "level": "sram"}]
    config["workload"].update(batch=24, parallelism={"dp": 24, "ep": 2})
    config["slo"] = {"ttft_s": 1}
    remote = SAME_RANK[::-1]
    low, high = exchange_power_span(score(config, token_law((remote, 1))))
    assert low < high
    config["hardware"]["power_limit_w"] = low + (high - low) * 0.45
    # The exact same-rank exchange publishes on the power-density model and on
    # HotSpot under the assumed package boundary for the routed heat.
    for law, status, exit_code in (
        (token_law((SAME_RANK, 1)), "feasible", 0),
        (token_law((remote, 1)), "infeasible", 2),
        ({**token_law((SAME_RANK, 0.9998), (remote, 0.0002)), "max_samples": 128}, "unverified", 0),
    ):
        config["workload"]["build"] = {"expert_routing": law}
        result, console = design_cli(config, tmp_path, capsys, exit_code)
        metrics = result["results"]
        assert metrics["feasibility_status"] == status
        if status == "infeasible":
            assert "during dispatch" in console.err and "package power limit" in console.err
        else:
            routed_thermal_basis(result, console, thermal_model)
        if status == "feasible":
            assert metrics["feasible"] is True and metrics["tokens_per_s"] > 0 and metrics["tokens_per_j"] > 0
            assert result["report"]["tokens_per_s"] == metrics["tokens_per_s"]
            assert result["latency"]["slo_tokens_per_s"] > 0
            assert "Throughput unverified" not in console.out
    assert layer(metrics)["network"]["dispatch"]["expected_service_s"] == 0
    assert layer(metrics)["estimate"]["standard_error_s"] == 0
    # The last law is the unconverged rare-route sample: a precision gap, not heat,
    # so it stays withheld on both thermal bases.
    assert metrics["feasible"] is metrics["tokens_per_s"] is metrics["tokens_per_j"] is None
    assert result["report"]["tokens_per_s"] is None
    assert result["report"]["feasibility_status"] == "unverified"
    assert result["cost_proxy"] is None
    assert result["latency"]["slo_tokens_per_s"] is None
    assert "Throughput unverified" in console.out
    assert "throughput per USD unverified" in console.out
    assert "SLO-constrained throughput unverified" in console.out
    graph = graph_config(config)
    graph["schedule"]["slo"] = config["slo"]
    result, console = design_cli(graph, tmp_path, capsys)
    # The graph stage's reachable dispatch and return links bound rank power above the 35 W cap: an unresolved
    # power bound, not heat, so the assumed package boundary does not publish it on either thermal basis.
    assert result["results"]["feasibility_status"] == "unverified"
    assert result["results"]["tokens_per_s"] is None
    assert result["cost_proxy"] is None
    assert result["latency"]["slo_attainment"] is result["latency"]["slo_tokens_per_s"] is None
    assert result["latency"]["service_classes"][0]["meets_slo"] is None
    assert "reachable return links bound power" in console.out
    config["hardware"]["power_limit_w"] = 4_000
    certified = evaluate_config(config)["results"]
    # Within the raised cap the converged sample is published on either thermal
    # basis: power density, or HotSpot as the thermal-policy-ignore counterfactual
    # (no rank package is solved).
    assert certified["feasibility_status"] == "feasible"
    assert certified["precision_status"] == "converged"
    assert certified["feasible"] is True and certified["tokens_per_s"] > 0 and certified["tokens_per_j"] > 0
    assert certified["metrics_scope"] == ("estimated" if thermal_model == "default" else "nominal counterfactual")
    assert certified["expert_routing"]["feasibility_status"] == "feasible"
    assert not any(key.startswith("nominal_") for key in certified["expert_routing"])
    assert layer(certified)["estimate"]["converged"] is True


@pytest.mark.usefixtures("characterized_test_fabric")
def test_mapper_shape_budget_keeps_simulation_goodput_unverified(config, tmp_path, capsys):
    config["workload"].update(batch=1, parallelism={"dp": 1, "ep": 1},
                              build={"expert_routing": {"law": "uniform_subsets",
                                                        "min_samples": 8, "max_samples": 16}})
    graph = graph_config(config)
    graph["schedule"]["requests"]["mix"] = [{"prompt_tokens": 8, "output_tokens": 1}]
    graph["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    graph["schedule"]["simulation"] = {"duration_s": 0.001, "max_batch_size": 10, "arrival_rates_rps": [100]}
    result, console = design_cli(graph, tmp_path, capsys)
    assert result["results"]["feasible"] is True
    assert result["simulation"]["feasibility_status"] == "unverified"
    assert "mapper shapes exceed" in result["simulation"]["unverified_reasons"][0]
    assert result["simulation"]["best"] is None
    estimate = result["estimate_range"]["optimistic"]
    assert estimate["simulation"]["status"] == "unavailable"
    assert estimate["metrics"]["simulated_slo_tokens_per_s"] is None
    assert result["slo_cost_proxy"] is None
    assert "Simulated SLO goodput unverified" in console.out


@pytest.mark.usefixtures("characterized_test_fabric")
def test_simulation_withholds_goodput_for_an_imprecise_admitted_shape(config, tmp_path, capsys):
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**MODEL, "num_experts_per_tok": 1}))
    config["workload"].update(batch=1, parallelism={}, build={"expert_routing": {
        "law": "weighted_without_replacement", "default": [1, 1, 1, 0], "min_samples": 2, "max_samples": 2}})
    graph = graph_config(config)
    graph["schedule"]["requests"]["mix"] = [{"prompt_tokens": 8, "output_tokens": 1}]
    graph["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    graph["schedule"]["simulation"] = {"duration_s": 0.001, "max_batch_size": 8, "arrival_rates_rps": [100]}
    result, console = design_cli(graph, tmp_path, capsys)
    assert result["results"]["precision_status"] == "exact"
    assert result["results"]["tokens_per_s"] > 0
    simulation = result["simulation"]
    assert simulation["feasibility_status"] == "feasible"
    assert simulation["precision_status"] == "unverified"
    assert "stage generate at batch 8, context 8" in simulation["precision_reasons"][0]
    assert simulation["best"] is result["slo_cost_proxy"] is None
    assert simulation["candidates"] == []
    assert "Simulated SLO goodput unverified" in console.out


def test_sample_envelope_checks_unobserved_local_workspace(config):
    w = config["workload"]
    law = {**token_law((SAME_RANK, 0.9998), (SAME_RANK[::-1], 0.0002)), "max_samples": 128}
    source = ModelSource(w["model"], build={"expert_routing": law})
    site, = source.workload(make_scenario("decode", 24, 8, None, {"dp": 24, "ep": 2})).expert_program

    def local(_, lane, phase, rows, diagonal):
        # The remote receive allocates extra staging that the all-local call fits without.
        if lane == 1 and phase == "experts" and diagonal == 0:
            raise CapacityError("remote receive staging exceeds memory capacity")
        return LocalCost(1, {}, {}, 0, 0)

    failures = set()
    fabric = network("ring", ranks=24)
    detail, _, gaps = _route_layer(0, site, fabric, 2, 12, local, [0] * 24, None, failures)
    assert detail["network"]["dispatch"]["expected_service_s"] == 0
    assert not gaps
    reason, = failures
    assert "admissible experts shape: remote receive staging exceeds memory capacity" in reason


@pytest.fixture
def default_thermal(hotspot_default, monkeypatch):
    """Keep designs that state no thermal model on the default path, for subjects that are not thermal."""
    from vlsr import backends

    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", None)
    monkeypatch.setenv("VLSR_DEFAULT_THERMAL_MODEL", "none")


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.usefixtures("default_thermal")
def test_omitted_marginals_report_same_means_and_peak_bounds(config, tmp_path, capsys):
    implicit, console = design_cli(config, tmp_path, capsys)
    assert "mean rows by rank [2.000, 2.000], expected peak in [2.000, 4.000]" in console.out
    assert "representative rank at rounded expected load" in console.out
    graph = evaluate_config(graph_config(config))
    config["workload"]["build"] = {"expert_probs": {0: [0.5] * 4}}
    explicit = evaluate_config(config)
    assert implicit["workload"]["expert_routing_layers"]["L0"] == json.loads(json.dumps(
        explicit["workload"]["expert_routing_layers"]["L0"]))
    assert graph["stages"][0]["constraints"]["expert_routing_layers"] == explicit["workload"]["expert_routing_layers"]
    for key in ("tokens_per_s", "tokens_per_j", "step_time_s"):
        assert implicit["results"][key].hex() == explicit["results"][key].hex()


@pytest.mark.usefixtures("default_thermal")
def test_rounded_marginals_load_from_file_with_bounded_mass(config, tmp_path, capsys):
    deficit = [0.9999999, 0.5000001, 0.4999999, 0]
    excess = [1, 0.5000001, 0.5, 0]
    for values in (deficit, excess):
        (tmp_path / "marginals.json").write_text(json.dumps({"0": values}))
        assert inclusion(values, 4, 2) == tuple(values)
        config["workload"]["build"] = {"expert_probs": "marginals.json"}
        result, _ = design_cli(config, tmp_path, capsys)
        assumptions = " ".join(result["report"]["provenance"]["workload_meta"]["assumptions"])
        assert "supplied inclusion marginals" in assumptions and "rounded assignment count" in assumptions
        routing = result["workload"]["expert_routing_layers"]["L0"]
        assert routing["expected_assignments_by_ep_rank"] == [2 * sum(values[:2]), 2 * sum(values[2:])]
        lo, hi = routing["expected_peak_assignments_bounds"]
        assert (lo, hi) == (2, 4)
        assert "rounded mass" in routing["peak_bounds_basis"]
    with pytest.raises(ValueError, match="sum to top_k=2"):
        inclusion([1, 0.6, 0.5, 0], 4, 2)
    assert inclusion([0.9999999, 0.9999998, 0, 0], 4, 2) == (0.9999999, 0.9999998, 0, 0)


@pytest.mark.parametrize("serving", [False, True])
def test_timing_only_routes_withhold_all_energy_and_preserve_service(config, tmp_path, capsys, serving):
    config["hardware"] = str(Path(__file__).resolve().parents[1] / "validation/gpu/design/a100_pcie_80gb.yaml")
    config["options"]["exclude_terms"] = ["launch"]
    config["workload"].update(batch=1, parallelism={"ep": 1, "dp": 1},
                              precision=dict.fromkeys(("compute", "weights", "activations", "kv_cache"), "bf16"),
                              build={"expert_routing": token_law(([SAME_RANK[0]], 1))})
    result, console = design_cli(graph_config(config) if serving else config, tmp_path, capsys)
    metrics = result["results"]
    if serving:
        stage, = result["stages"]
        assert stage["energy_j_per_call"] is None
        reports = [stage["constraints"]["expert_routing"], result["detail"]["generate"]["expert_routing"]]
    else:
        reports = [metrics["expert_routing"], result["report"]["expert_routing"]]
    assert metrics["tokens_per_s"] > 0
    assert metrics["tokens_per_j"] is None
    for joint in reports:
        assert joint["system_energy_j"] is joint["ranks"][0]["energy_j"] is None
        routed = joint["layers"]["L0"]
        assert routed["expected_dynamic_energy_j"] is routed["rank_layout"][0]["expected_dynamic_energy_j"] is None
        assert routed["estimate"]["energy_standard_error_j"] is None
        assert joint["expected_step_standard_error_s"] == routed["estimate"]["standard_error_s"] == 0
        assert routed["expected_seconds"] > 0
    assert "System energy     energy unavailable" in console.out
    assert "Routing time standard error  0 ms" in console.out
    assert "mJ/call" not in console.out


def test_dr4_port_bundles_match_installed_and_routed_bandwidth():
    from io import StringIO

    from vlsr.backends.builtin import realistic_collective
    from vlsr.cli import _print_link_circuits

    between = {"attachment": "scaleup_optical", "lanes": 4, "lane_gbps": 100,
               "topology": "fully_connected", "links_per_chip": 4}
    hardware = {"extends": "fabric_hbm", "system": {"packages": 4, "between": between}}
    with pytest.raises(ValueError, match=r"system\.between\.links_per_chip: 4 Ethernet ports.*3 peers"):
        load_hw(hardware)

    between["links_per_chip"] = 6
    hw = load_hw(hardware)
    fabric = ExpertFabric(hw, ranks=2)
    ic = fabric.interconnects["between"]
    per_peer, _ = link_params(ic, npus=2, chips=4)
    per_port = 400e9 / 8 * 1500 / 1538
    assert per_peer == pytest.approx(2 * per_port)
    assert fabric._edge_bandwidth("between") == pytest.approx(per_peer)
    assert ic.chip_bandwidth_bytes_per_s == pytest.approx(3 * per_peer)
    baseline = realistic_collective("p2p", 3000, 2, ic, chips=4)["time_s"]

    scope = "links.fabric_between"
    hardware["asserted"] = {
        f"{scope}.{field}": {"value": value, "source": "Test endpoint characterization", "scope": scope}
        for field, value in {"endpoint_bytes_per_s": "1GB/s", "energy_pj_per_bit": 4,
                             "activity": 0.5, "leakage_w_per_lane": 0.1}.items()
    }
    priced = load_hw(hardware)
    installed = ExpertFabric(priced, ranks=2).interconnects["between"]
    constrained = realistic_collective("p2p", 3000, 2, installed, chips=4)["time_s"]
    assert constrained == pytest.approx(installed.latency_us * 1e-6 + 3000 / 2e9, abs=1e-12)
    assert constrained > baseline
    circuits = priced.meta["fabric"]["link_circuits"]
    dr4 = circuits["fabric_between"]["ethernet"]
    assert dr4["channel_status"] == "physical compliance unevaluated"
    assert "mac_client_framing_and_tail_completion" in dr4["unresolved"]
    assert "on_die_intake_bytes_per_s" not in dr4["unresolved"]
    assert dr4["characterized_inputs"]["energy_pj_per_bit"]["value"] == 4
    console = StringIO()
    _print_link_circuits(circuits, file=console)
    assert "endpoint_bytes_per_s 1e+09" in console.getvalue()

    between["lanes"] = 8
    with pytest.raises(ValueError, match=r"400GBASE-DR4 requires 4 lanes"):
        load_hw(hardware)


@pytest.mark.usefixtures("characterized_test_fabric")
def test_public_ring_compiler_requires_two_ports_for_four_peers(config, tmp_path, capsys):
    config["hardware"] = {"extends": "fabric_hbm", "system": {"between": {"links_per_chip": 1}}}
    config["workload"]["build"] = {"expert_routing": token_law((SAME_RANK[::-1], 1))}
    path = tmp_path / "ring.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path)]) == 2
    assert capsys.readouterr().err.strip().endswith("ring over 4 peers requires 2 ports per chip, got 1")
    config["hardware"]["system"]["packages"] = 2
    result, _ = design_cli(config, tmp_path, capsys)
    assert result["results"]["feasible"] is True
    assert layer(result["results"])["network"]["dispatch"]["expected_link_bytes"]


@pytest.fixture
def review_exchange(config):
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**MODEL, "hidden_size": 64, "intermediate_size": 96, "vocab_size": 128}))
    config["hardware"] = {"extends": "fabric_hbm", "power_limit_w": 160}
    config["workload"].update(context=11, build={"expert_routing": token_law((SAME_RANK[::-1], 1))})
    return config


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
def test_unsampled_rare_service_cannot_qualify_for_slo(review_exchange, tmp_path, capsys):
    config = review_exchange
    config["hardware"] = {"extends": "fabric_hbm", "system": {
        "packages": 24, "between": {"attachment": "test_board_transport", "lane_gbps": 0.0000005}}}
    local, remote = SAME_RANK, SAME_RANK[::-1]
    remote_probability = 0.00002
    config["workload"].update(batch=24, context=8, parallelism={"dp": 24, "ep": 2},
                              build={"expert_routing": token_law((remote, 1))})
    target = 0.0001
    config["slo"] = {"tpot_s": target}
    exact, _ = design_cli(config, tmp_path, capsys)
    network = layer(exact["results"])["network"]
    service = sum(row["expected_service_s"] for row in network.values())
    # Each neighbor pair exchanges over the one ring port facing it: 4 lanes at 0.0000005 Gb/s is 250 B/s.
    assert exact["results"]["expert_routing"]["links"]["between"]["port_bandwidth_bytes_per_s"] == pytest.approx(250)
    assert service == pytest.approx((144 + 128) / 250)
    assert (1 - (1 - remote_probability)**12) * service > target
    assert exact["latency"]["slo_eligible"] is False  # every call pays the remote service above the target
    assert exact["latency"]["slo_tokens_per_s"] == 0

    config["workload"]["build"]["expert_routing"] = token_law((local, 1 - remote_probability),
                                                             (remote, remote_probability))
    standalone, console = design_cli(config, tmp_path, capsys)
    assert "precision target unmet" in console.out
    routed = layer(standalone["results"])
    assert routed["estimate"]["outcomes"] == 1024 and routed["estimate"]["standard_error_s"] == 0
    graph = graph_config(config)
    graph["schedule"]["slo"] = {"ttft_s": target}
    serving, _ = design_cli(graph, tmp_path, capsys)
    for result in (standalone, serving):
        # Heat publishes under the assumed boundary, but the unsampled rare outcome leaves the mean
        # service uncertified: the rate is withheld for precision, which names the routed layer.
        assert result["results"]["feasible"] is True
        assert result["results"]["tokens_per_s"] is result["results"]["tokens_per_j"] is None
        assert result["results"]["precision_status"] == "unverified"
        reason, = result["results"]["precision_reasons"]
        assert reason.endswith("workload.build.expert_routing: L0 sampled service and dynamic energy lack a "
                               "mean certificate within the requested precision")
        assert result["cost_proxy"] is None
        assert result["latency"]["slo_eligible"] is result["latency"]["slo_tokens_per_s"] is None
        assert result["latency"]["precision_status"] == "unverified"
    assert serving["latency"]["service_classes"][0]["meets_slo"] is None
    assert serving["latency"]["slo_attainment"] is None
    assert standalone["report"]["tokens_per_s"] is None
    assert standalone["report"]["precision_status"] == "unverified"
    from vlsr.run import pareto_front

    # The always-remote law is exact and publishes as the thermal-policy-ignore counterfactual (rank package
    # heat is not solved); the sampled law stays unverified for precision.
    check_unsolved_rank_heat(exact["constraints"]["thermal"])
    assert exact["results"]["tokens_per_s"] == pytest.approx(24 / exact["results"]["step_time_s"], rel=1e-12)
    front = pareto_front([{"summary": result["results"]} for result in (exact, standalone)])
    assert front["n_unverified"] == 1
    assert front["n_candidates"] == 1
    point, = front["front"]
    assert point["summary"]["tokens_per_s"] == exact["results"]["tokens_per_s"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
def test_certified_sample_uses_outcome_bounds_for_slo(review_exchange):
    config = review_exchange
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**json.loads(model.read_text()), "num_local_experts": 6}))
    config["hardware"] = {"extends": "fabric_hbm", "system": {"packages": 24}}
    local, cold = [[0, 1], [3, 4]], [[0, 2], [3, 5]]
    law = {**token_law((local, 0.99998), (cold, 0.00002)), "min_samples": 32, "max_samples": 128, "relative_se": 0.01}
    config["placement"] = [{"experts": [0, 1, 3, 4], "level": "sram"}]
    config["workload"].update(batch=24, parallelism={"dp": 24, "ep": 2}, build={"expert_routing": law})
    report = evaluate_config(config)
    baseline = report["results"]
    # Routed rank package heat is not solved, so the rate publishes as the thermal-policy-ignore counterfactual.
    check_unsolved_rank_heat(report["constraints"]["thermal"])
    assert baseline["feasibility_status"] == "feasible"
    assert baseline["precision_status"] == "converged"
    assert baseline["tokens_per_s"] == pytest.approx(24 / baseline["step_time_s"], rel=1e-12)
    assert baseline["expected_step_standard_error_s"] == 0
    lower, upper = baseline["step_time_lower_bound_s"], baseline["step_time_upper_bound_s"]
    assert lower < upper
    graph = graph_config(config)
    # Below the outcome lower bound every outcome misses; between the bounds the sample cannot
    # decide; at the upper bound every outcome meets the target.
    for target, eligible in ((lower / 2, False), ((lower + upper) / 2, None), (upper, True)):
        config["slo"] = {"tpot_s": target}
        graph["schedule"]["slo"] = {"ttft_s": target}
        for case in (config, graph):
            result = evaluate_config(case)
            assert result["latency"]["slo_eligible"] is eligible
            assert result["latency"]["slo_tokens_per_s"] == (
                None if eligible is None else baseline["tokens_per_s"] if eligible else 0)


def test_stable_sample_cannot_qualify_by_missing_rare_routes(review_exchange):
    config = review_exchange
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**json.loads(model.read_text()), "num_local_experts": 6}))
    config["hardware"] = {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}, "system": {
        "packages": 24, "between": {"attachment": "test_board_transport", "lane_gbps": 0.0000005}}}
    local, other_local = [[0, 1], [3, 4]], [[0, 2], [3, 5]]
    rare = 0.00002
    law = {**token_law((local, 0.95 - rare), (other_local, 0.05), (local[::-1], rare)),
           "min_samples": 32, "max_samples": 128}
    config["placement"] = [{"experts": [0, 1, 3, 4], "level": "sram"}]
    config["workload"].update(batch=24, context=8, parallelism={"dp": 24, "ep": 2},
                              build={"expert_routing": law})
    target = 0.0001
    config["slo"] = {"tpot_s": target}
    result = evaluate_config(config)
    metrics = result["results"]
    observed_se = metrics["expected_step_standard_error_s"]
    assert metrics["precision_status"] == "unverified" and observed_se > 0
    assert layer(metrics)["network"]["dispatch"]["expected_service_s"] == 0
    assert metrics["step_time_s"] + observed_se < target < (1 - (1 - rare)**12) * (144 + 128) / 500
    assert result["latency"]["slo_eligible"] is None
    assert result["latency"]["slo_tokens_per_s"] is None


@pytest.mark.parametrize("kind", ["rounded", "bandwidth"])
def test_legacy_call_keeps_the_marginal_program_with_or_without_ranges(review_exchange, tmp_path, capsys, kind):
    config = review_exchange
    config["options"]["include_latency"] = True
    config["options"]["exclude_terms"] = [*config["options"].get("exclude_terms", ()), "thermal"]
    config["hardware"] = {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}}
    config["workload"].update(context=8, build={})
    if kind == "rounded":
        (tmp_path / "probs.json").write_text(json.dumps({"0": [0.5000004, 0.5, 0.5, 0.5]}))
        config["workload"]["build"]["expert_probs"] = "probs.json"
    else:
        config["workload"]["parallelism"] = {"tp": 2}
        config["options"]["include_latency"] = False
    result, _ = design_cli(config, tmp_path, capsys)
    metrics = result["results"]
    config["options"]["estimate_range"] = False
    base, _ = design_cli(config, tmp_path, capsys)
    for key in ("step_time_s", "tokens_per_s", "tokens_per_j"):
        assert metrics[key] == base["results"][key]
    assert metrics["step_time_s"] == pytest.approx(sum(metrics["time_by_component"].values()))
    assert metrics["tokens_per_s"] == pytest.approx(2 / metrics["step_time_s"])
    assert "expert_routing" not in metrics
    expected = 2.0000008 if kind == "rounded" else 4
    assert result["report"]["provenance"]["workload_meta"]["moe_gemms"]["L0"]["assignments_per_microbatch"] == expected


@pytest.mark.usefixtures("characterized_test_fabric")
def test_marginals_preserve_integer_layers_and_legacy_numeric_spelling(config, tmp_path, capsys):
    implicit = evaluate_config(config)["results"]
    values = [0.85, 0.45, 0.4, 0.3]
    config["workload"]["build"] = {"expert_probs": {0: values}}
    integer_keys = evaluate_config(config)["results"]
    assert integer_keys["step_time_s"] != implicit["step_time_s"]
    inline, _ = design_cli(config, tmp_path, capsys)  # Object keys in JSON are strings.
    (tmp_path / "probs.json").write_text(json.dumps({"+0": [str(value) for value in values]}))
    config["workload"]["build"]["expert_probs"] = "probs.json"
    file_backed, _ = design_cli(config, tmp_path, capsys)
    for key in ("step_time_s", "tokens_per_s", "tokens_per_j"):
        assert inline["results"][key].hex() == integer_keys[key].hex()
        assert file_backed["results"][key].hex() == integer_keys[key].hex()


@pytest.mark.parametrize("declaration,field", [
    ({"switch_forwarding": {}}, "switch_forwarding"),
    ({"endpoint_energy_split": {"tx_fraction": 2, "source": "Declared test input"}},
     "endpoint_energy_split.tx_fraction"),
])
@pytest.mark.parametrize("mode", ["inspect", "single_rank", "expert_parallel"])
def test_invalid_installed_network_fails_before_the_workload(review_exchange, tmp_path, capsys,
                                                            declaration, field, mode):
    config = review_exchange
    config["hardware"]["system"] = {"between": declaration}
    config["workload"]["build"]["expert_routing"] = {"law": "uniform_subsets"}
    if mode == "single_rank":
        config["workload"].update(batch=1, parallelism={})
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(config))
    flags = ["--inspect"] if mode == "inspect" else []
    assert main(["design", str(path), *flags]) == 2
    console = capsys.readouterr()
    error, = console.err.splitlines()
    assert f"hardware.system.between.{field}" in error
    assert not console.out


def test_inactive_within_network_validates_before_model_loading(review_exchange, tmp_path, capsys):
    config = review_exchange
    config["hardware"] = {"extends": "fabric_hbm_in_package", "system": {
        "within": {"switch_forwarding": switch_forwarding()}}}
    config["workload"].update(model="missing-model.json", batch=1, parallelism={})
    path = tmp_path / "invalid-within.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path)]) == 2
    error, = capsys.readouterr().err.splitlines()
    assert "hardware.system.within.switch_forwarding: requires topology: switch" in error


@pytest.mark.parametrize("top_k", [0, 5, -1, 2.5, "two", None])
def test_model_top_k_has_a_field_and_range(review_exchange, tmp_path, capsys, top_k):
    config = review_exchange
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**json.loads(model.read_text()), "num_experts_per_tok": top_k}))
    config["workload"]["build"]["expert_routing"] = {"law": "uniform_subsets"}
    path = tmp_path / "invalid-model.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path)]) == 2
    error, = capsys.readouterr().err.splitlines()
    assert "num_experts_per_tok" in error and "1 to 4" in error


@pytest.mark.usefixtures("isolated_thermal")
def test_unknown_exchange_endpoint_split_leaves_cap_unverified(review_exchange, tmp_path, capsys):
    review_exchange["hardware"]["system"] = {"between": {"attachment": "test_board_transport", "lanes": 64, "lane_gbps": 90}}
    exchange_power_fixture(review_exchange["hardware"])
    review_exchange["placement"] = [{"class": "weight", "level": "sram"}]
    review_exchange["slo"] = {"ttft_s": 1}
    low, high = exchange_power_span(evaluate_config(review_exchange)["results"])
    assert low < high
    review_exchange["hardware"]["power_limit_w"] = (low + 3 * high) / 4
    result, console = design_cli(review_exchange, tmp_path, capsys)
    metrics = result["results"]
    # Without a declared endpoint energy split the exchange power bound stays unresolved against a cap between
    # its rank power bounds: a power gap, not heat, so the rate stays withheld (this test runs on the
    # power-density model).
    assert metrics["feasible"] is None
    assert metrics["feasibility_status"] == result["report"]["feasibility_status"] == "unverified"
    assert metrics["tokens_per_s"] is result["report"]["tokens_per_s"] is None
    assert result["cost_proxy"] is result["latency"]["slo_tokens_per_s"] is None
    assert "endpoint energy split" in console.out
    assert "Throughput unverified" in console.out


def test_large_equal_weights_have_exact_uniform_placement(review_exchange, tmp_path, capsys):
    model = Path(review_exchange["workload"]["model"])
    model.write_text(json.dumps({**json.loads(model.read_text()), "num_local_experts": 64}))
    review_exchange["hardware"] = "fabric_hbm"
    review_exchange["workload"]["batch"] = 4
    review_exchange["placement"] = [{"experts": "hot:2", "level": "sram"}, {"experts": "cold:2", "level": "hbm"}]
    for law in ({"law": "uniform_subsets"}, {"law": "weighted_without_replacement", "default": [1] * 64}):
        review_exchange["workload"]["build"]["expert_routing"] = {**law, "seed": 47, "min_samples": 2, "max_samples": 2}
        result, _ = design_cli(review_exchange, tmp_path, capsys)
        routed = layer(result["results"])
        assert routed["placement_probability_draws"] == 0
        assert routed["inclusion_probabilities"] == [1 / 32] * 64
        assert sum(routed["placement_expected_distinct_by_expert"]) == pytest.approx(64 * (1 - (31 / 32)**4))
        hot = sorted(int(e) for rank in routed["rank_layout"] for e, tiers in rank["expert_tiers"].items()
                     if "sram" in tiers.values())
        assert hot == [0, 1]


def test_switch_requires_explicit_forwarding(review_exchange, tmp_path, capsys):
    review_exchange["hardware"]["system"] = {"between": {"topology": "switch"}}
    path = tmp_path / "switch.json"
    path.write_text(json.dumps(review_exchange))
    assert main(["design", str(path)]) == 2
    error, = capsys.readouterr().err.splitlines()
    for field in ("bandwidth_bytes_per_s", "latency_ns", "energy_pj_per_bit", "buffer_bytes", "source"):
        assert f"hardware.system.between.switch_forwarding.{field}" in error


def test_joint_provenance_describes_outcome_weighted_work(review_exchange, tmp_path, capsys):
    result, _ = design_cli(review_exchange, tmp_path, capsys)
    meta = result["report"]["provenance"]["workload_meta"]
    assumptions = " ".join(meta["assumptions"])
    assert "expert_routing=measured_subsets" in assumptions
    assert "realized integer rows" in assumptions
    assert "outcome-weighted" in assumptions
    assert "expert_probs=uniform routing" not in assumptions
    assert "rounded assignment count" not in assumptions
    ranks = layer(result["results"])["rank_layout"]
    work = meta["expert_outcome_work"]["L0"]
    assert work["expected_expert_gemm_flops_by_rank"] == [rank["expected_expert_gemm_flops"] for rank in ranks]
    assert sum(rank["expected_expert_gemm_flops"] for rank in ranks) == 4 * 6 * 64 * 96


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.usefixtures("int8_formats")               # rows of 128 one-byte activations and a 16-byte header
def test_bandwidth_only_exchange_excludes_propagation(review_exchange, tmp_path, capsys):
    review_exchange["options"]["include_latency"] = True
    timed, _ = design_cli(review_exchange, tmp_path, capsys)
    review_exchange["options"]["include_latency"] = False
    bandwidth_only, _ = design_cli(review_exchange, tmp_path, capsys)
    assert timed["report"]["terms"]["latency"] is True
    assert bandwidth_only["report"]["terms"]["latency"] is False
    for phase, row_bytes in (("dispatch", 144), ("return", 128)):
        on, off = (layer(result["results"])["network"][phase] for result in (timed, bandwidth_only))
        assert on["expected_propagation_s"] > 0
        assert off["expected_propagation_s"] == 0
        expected = row_bytes / timed["results"]["expert_routing"]["links"]["between"]["port_bandwidth_bytes_per_s"]
        assert on["expected_service_s"] == off["expected_service_s"] == pytest.approx(expected)
        routed = layer(bandwidth_only["results"])
        assert routed["expected_phase_seconds"][phase] > off["expected_service_s"]
    assert timed["results"]["energy_by_component"]["interconnect:dispatch"] == (
        bandwidth_only["results"]["energy_by_component"]["interconnect:dispatch"])


def test_one_way_exchange_charges_both_on_die_traversals(review_exchange, tmp_path, capsys):
    review_exchange["options"]["include_latency"] = True
    review_exchange["workload"]["precision"] = {"activations": "bf16"}
    review_exchange["workload"]["build"]["expert_routing"] = token_law(((SAME_RANK[1], SAME_RANK[1]), 1))
    result, _ = design_cli(review_exchange, tmp_path, capsys)
    routed = layer(result["results"])
    delivery = ExpertFabric(load_hw("fabric_hbm"), 2).delivery
    for phase, sent, received in (("dispatch", [272, 0], [0, 272]), ("return", [0, 256], [256, 0])):
        exchange = routed["network"][phase]
        assert exchange["expected_injected_bytes_by_rank"] == sent
        assert exchange["expected_ejected_bytes_by_rank"] == received
        endpoints = exchange["endpoint_delivery"]
        storage = endpoints["expected_send_storage_service_s"] + endpoints["expected_receive_storage_service_s"]
        on_die = sum(sent) / delivery.bandwidth_bytes_per_s
        flight = exchange["expected_propagation_s"] + 2 * delivery.latency_ns * 1e-9
        assert routed["expected_phase_seconds"][phase] == pytest.approx(
            storage + max(exchange["expected_service_s"], on_die) + flight, abs=1e-15)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
def test_identifier_sensitivity_matches_remapped_calls(review_exchange, tmp_path, capsys, monkeypatch):
    review_exchange["options"]["assumption_sensitivity"] = True
    review_exchange["workload"]["precision"] = {"activations": "bf16"}
    base, console = design_cli(review_exchange, tmp_path, capsys)
    metrics = base["results"]
    identifier = next(row for row in metrics["expert_routing"]["default_assumptions"]
                      if row["name"] == "identifier_bytes")
    points = identifier["effect"]["points"]
    assert [point["factor"] for point in points] == [0.5, 1.5]
    identifier_line = console.out.split("Default assumption  identifier_bytes = 8", 1)[1].splitlines()
    review_exchange["options"]["assumption_sensitivity"] = False
    budget = study_catalog()["defaults"]["identifier_bytes"]
    for line, point, width in zip(identifier_line[1:3], points, (4, 12), strict=True):
        monkeypatch.setitem(budget, "value", width)
        trial, _ = design_cli(review_exchange, tmp_path, capsys)
        varied = trial["results"]
        dispatch = layer(varied)["network"]["dispatch"]
        assert dispatch["expected_payload_bytes"] == 4 * (128 + width)
        assert dispatch["endpoint_delivery"]["expected_storage_read_bytes_by_rank"] == [2 * (128 + width)] * 2
        # Each width publishes its rate as the thermal-policy-ignore counterfactual, so the point is feasible
        # and the change compares the published rates.
        assert point["feasibility_status"] is True
        assert varied["feasibility_status"] == metrics["feasibility_status"] == "feasible"
        check_unsolved_rank_heat(trial["constraints"]["thermal"])
        for metric in ("tokens_per_s", "tokens_per_j"):
            change = 100 * (varied[metric] / metrics[metric] - 1)
            assert change != 0
            assert point["change_percent"][metric] == pytest.approx(change, abs=1e-12)
            assert f"{metric} {change:+.4g}%" in line


def switch_forwarding(bandwidth=10e9, latency=50, energy=5, buffer=1024):
    return {
        "bandwidth_bytes_per_s": bandwidth, "latency_ns": latency,
        "energy_pj_per_bit": energy, "buffer_bytes": buffer,
        "source": dict.fromkeys(("bandwidth_bytes_per_s", "latency_ns", "energy_pj_per_bit", "buffer_bytes"),
                                "Declared test input"),
    }


@pytest.mark.parametrize("serving", [False, True])
def test_exchange_power_proofs_and_sourced_endpoint_split(review_exchange, tmp_path, capsys, serving, thermal_model,
                                                         synthetic_optical_attachment):
    hardware = review_exchange["hardware"]
    ports = {"attachment": synthetic_optical_attachment, "lanes": 64, "lane_gbps": 90}
    hardware["system"] = {"between": ports}
    exchange_power_fixture(hardware)
    review_exchange["placement"] = [{"class": "weight", "level": "sram"}]
    low, high = exchange_power_span(evaluate_config(review_exchange)["results"])
    assert low < high
    hardware["power_limit_w"] = cap = (low + 3 * high) / 4
    config = graph_config(review_exchange) if serving else review_exchange
    slo = config["schedule"] if serving else config
    slo["slo"] = {"ttft_s": 1}
    result, _ = design_cli(config, tmp_path, capsys)
    # The undeclared endpoint energy split leaves the exchange power bound unresolved: withheld (not heat).
    assert result["results"]["feasible"] is None
    assert result["cost_proxy"] is result["latency"]["slo_tokens_per_s"] is None

    split = {"tx_fraction": 0.5, "source": "Declared symmetric endpoint attribution"}
    hardware["system"] = {"between": {**ports, "endpoint_energy_split": split}}
    verified, console = design_cli(config, tmp_path, capsys)
    # A proven exchange power bound publishes on the power-density basis and,
    # on HotSpot, under the assumed package boundary for the routed heat.
    assert verified["results"]["feasibility_status"] == "feasible"
    routed_thermal_basis(verified, console, thermal_model)
    assert verified["latency"]["slo_tokens_per_s"] == verified["results"]["tokens_per_s"] > 0
    assert verified["cost_proxy"] is not None
    assert split["source"] in console.out
    joint = (verified["stages"][0]["constraints"] if serving else verified["results"])["expert_routing"]
    assert "nominal_feasible" not in joint and joint["links"]["between"]["endpoint_energy_split"] == split
    power = joint["layers"]["L0"]["network"]["dispatch"]["observed_rank_power_bounds_w"]
    for lower, upper in power.values():
        assert lower == upper and lower < cap

    equal_cap = power["0"][1]
    hardware["power_limit_w"] = equal_cap
    equal, _ = design_cli(config, tmp_path, capsys)
    assert equal["results"]["feasibility_status"] == "feasible"
    declared = hardware["system"]
    hardware["system"] = {"between": ports}
    equal, _ = design_cli(config, tmp_path, capsys)
    assert equal["results"]["feasibility_status"] == "unverified"  # undeclared split: unresolved power bound
    hardware["system"] = declared

    hardware["power_limit_w"] = equal_cap - 0.5
    for system, reason in ((hardware["system"], "lowest endpoint load"),
                           ({"between": ports}, "no endpoint energy split can share")):
        hardware["system"] = system
        impossible, console = design_cli(config, tmp_path, capsys, 2)
        assert impossible["results"]["feasibility_status"] == impossible["latency"]["feasibility_status"] == "infeasible"
        # Rank power over the package power limit is a physical infeasibility: the rate is withheld, the reason named.
        assert impossible["results"]["tokens_per_s"] is None
        assert impossible["latency"]["slo_tokens_per_s"] == 0
        assert reason in console.err


@pytest.mark.usefixtures("isolated_thermal")
def test_observed_sample_cannot_turn_upper_bound_into_violation(review_exchange):
    # Exact integration requires 2**12 outcomes; every sample has active remote groups.
    review_exchange["hardware"]["system"] = {"packages": 24, "between": {"attachment": "test_board_transport", "lanes": 64, "lane_gbps": 90}}
    exchange_power_fixture(review_exchange["hardware"])
    review_exchange["placement"] = [{"class": "weight", "level": "sram"}]
    remote = SAME_RANK[::-1]
    review_exchange["workload"].update(batch=24, parallelism={"dp": 24, "ep": 2}, build={
        "expert_routing": {**token_law((SAME_RANK, 0.01), (remote, 0.99)), "min_samples": 2, "max_samples": 2}})
    low, high = exchange_power_span(evaluate_config(review_exchange)["results"])
    assert low < high
    review_exchange["hardware"]["power_limit_w"] = cap = (low + 3 * high) / 4
    result = evaluate_config(review_exchange)["results"]
    assert layer(result)["estimate"]["method"] == "seeded Monte Carlo"
    assert layer(result)["network"]["dispatch"]["expected_service_s"] > 0
    # A two-sample estimate cannot prove the sampled exchange power over or under a cap between its observed
    # rank power bounds: withheld as unverified, never infeasible (power-density model; heat is not the gap).
    assert result["feasibility_status"] == "unverified"
    assert any(f"W is possible against a {cap:g} W package power limit; declare the endpoint energy split" in reason
               for reason in result["unverified_reasons"])
    assert not result["infeasibility_reasons"]


def test_weighted_fallback_measures_group_occupancy_and_uncertainty():
    weights = [8] * 8 + [1] * 57
    settings = routing_options({"law": "weighted_without_replacement", "default": weights,
                                "min_samples": 128, "max_samples": 4096, "relative_se": 0.25})
    law = settings.for_layer(0, len(weights), 2)
    observed = placement_estimate(law, 4, settings, "cross-check")
    assert not observed.converged
    mass = sum(weights)
    exact = [sum(weights[i] / mass * weights[j] / (mass - weights[i]) +
                 weights[j] / mass * weights[i] / (mass - weights[j])
                 for j in range(len(weights)) if j != i) for i in range(len(weights))]
    for p, se, occupied, occupancy_se, expected in zip(observed.inclusion, observed.inclusion_se,
                                                      observed.occupancy, observed.occupancy_se, exact):
        assert p == pytest.approx(expected, abs=5 * se)
        assert occupied == pytest.approx(1 - (1 - expected)**4, abs=5 * occupancy_se)
        assert occupancy_se == pytest.approx(math.sqrt(occupied * (1 - occupied) / (observed.groups - 1)))
    assert observed.distinct_se > 0

    # At two samples, group occupancy is a measured count and can only be 0, 1/2, or 1.
    short = placement_estimate(law, 4, replace(settings, min_samples=2, max_samples=2), "cross-check")
    assert not short.converged
    assert set(short.occupancy) == {0, 0.5, 1}
    rng = random.Random("cross-check")
    counts = [len(set().union(*law.group(rng, 4))) for _ in range(2)]
    assert sum(short.occupancy) == sum(counts) / 2
    assert short.distinct_se == abs(counts[0] - counts[1]) / 2
    assert short.occupancy != law.occupancy(short.inclusion, 4)


def test_unconverged_sampled_placement_is_labeled(review_exchange, tmp_path, capsys):
    model = Path(review_exchange["workload"]["model"])
    model.write_text(json.dumps({**json.loads(model.read_text()), "num_local_experts": 66}))
    review_exchange["workload"]["build"]["expert_routing"] = {
        "law": "weighted_without_replacement", "default": [8] * 8 + [1] * 58, "min_samples": 2, "max_samples": 2}
    review_exchange["placement"] = [{"experts": "hot:2", "level": "sram"}]
    result, console = design_cli(review_exchange, tmp_path, capsys)
    assert result["results"]["feasibility_status"] == "unverified"
    assert result["results"]["precision_status"] == "unverified"
    assert result["results"]["tokens_per_j"] is None
    routed = layer(result["results"])
    assert routed["placement_estimate"]["groups"] == 2
    assert routed["placement_probability_draws"] == 4
    assert not routed["placement_estimate"]["converged"]
    assert set(routed["placement_expected_distinct_by_expert"]) <= {0, 0.5, 1}
    assert "tier choices may vary with the seed" in console.out


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
def test_switch_forwarding_prices_capacity_latency_energy_and_buffer(review_exchange, tmp_path, capsys):
    review_exchange["options"]["include_latency"] = True
    switch = switch_forwarding()
    review_exchange["hardware"]["system"] = {"between": {"topology": "switch", "switch_forwarding": switch}}
    result, console = design_cli(review_exchange, tmp_path, capsys)
    metrics = result["results"]
    routed = layer(metrics)
    link = metrics["expert_routing"]["links"]["between"]
    assert link["switch_forwarding"] == switch
    assert result["cost_proxy"] is None
    for phase, payload in (("dispatch", 288), ("return", 256)):
        exchange = routed["network"][phase]
        assert f"{phase} {2 * payload} B wire ({payload} B payload)" in console.out
        assert sum(exchange["expected_wire_bytes_by_fabric"].values()) == 2 * payload
        assert sum(exchange["expected_injected_bytes_by_rank"]) == payload
        assert exchange["binding_service_probability"] == {"switch forwarding": 1}
        assert exchange["expected_service_s"] == payload / switch["bandwidth_bytes_per_s"]
        assert exchange["expected_propagation_s"] == pytest.approx(2 * link["one_way_latency_s"] + 50e-9)
        assert exchange["switch_forwarding"]["between-switch-0"] == {
            "expected_bytes": payload, "buffer_required_bytes_bound": payload, "buffer_capacity_bytes": 1024}
        wire = payload * 2 * link["energy_pj_per_bit"] * 8e-12
        forwarding = payload * switch["energy_pj_per_bit"] * 8e-12
        component = f"interconnect:{phase}"
        assert metrics["energy_by_component"][component] * metrics["chips"] == pytest.approx(wire, abs=1e-18)
        assert metrics["expert_routing"]["system_energy_by_component_j"][component] == pytest.approx(
            wire + forwarding, abs=1e-18)
    joint = metrics["expert_routing"]
    assert sum(r["energy_j"] for r in joint["ranks"]) + sum(routed["expected_switch_energy_j"].values()) == pytest.approx(
        joint["system_energy_j"], abs=1e-18)

    # With latency, physical completion of the routed links is unavailable, so the rate and its cost stay unverified.
    assert metrics["feasibility_status"] == "unverified"
    assert any(reason.startswith("Physical completion unavailable") and "links.fabric_between" in reason
               for reason in metrics["unverified_reasons"])
    assert "Installed cost and throughput per USD unverified" in console.out

    review_exchange["options"]["include_latency"] = False
    bandwidth_only, console = design_cli(review_exchange, tmp_path, capsys)
    # Bandwidth-only service has no unverified term; routed rank package heat is not solved, so the rate
    # publishes as the thermal-policy-ignore counterfactual. The switch has no capital cost model, so the
    # installed cost is the rank subtotal and throughput per USD stays unavailable for that reason.
    check_unsolved_rank_heat(bandwidth_only["constraints"]["thermal"])
    assert bandwidth_only["results"]["feasibility_status"] == "feasible"
    assert bandwidth_only["results"]["tokens_per_s"] == pytest.approx(
        bandwidth_only["results"]["tokens_per_step_system"] / bandwidth_only["results"]["step_time_s"], rel=1e-12)
    cost = bandwidth_only["cost_proxy"]
    assert cost["switch_capital_cost_usd"] is None
    assert cost["output_tokens_per_s"] is cost["output_tokens_per_s_per_usd"] is None
    assert cost["scope"] == "Rank hardware subtotal with switch capital cost unavailable"
    assert f"{cost['total_usd']['central']:,.2f} USD" in console.out
    assert "| Rank hardware subtotal with switch capital cost unavailable" in console.out
    assert "HotSpot thermal   counterfactual: thermal policy ignore" in console.out
    dispatch = layer(bandwidth_only["results"])["network"]["dispatch"]
    assert dispatch["expected_propagation_s"] == 0
    assert dispatch["expected_service_s"] == routed["network"]["dispatch"]["expected_service_s"]

    switch["buffer_bytes"] = 287
    result, console = design_cli(review_exchange, tmp_path, capsys, 2)
    assert result["results"]["feasibility_status"] == "infeasible"
    assert "requires 288 B of forwarding buffer" in console.err


def test_network_declaration_names_invalid_source(review_exchange, tmp_path, capsys):
    split = {"tx_fraction": 0.5}
    review_exchange["hardware"]["system"] = {"between": {"endpoint_energy_split": split}}
    path = tmp_path / "source.json"
    path.write_text(json.dumps(review_exchange))
    assert main(["design", str(path)]) == 2
    error, = capsys.readouterr().err.splitlines()
    assert "hardware.system.between.endpoint_energy_split.source" in error
    switch = switch_forwarding()
    del switch["source"]["latency_ns"]
    review_exchange["hardware"]["system"]["between"] = {"topology": "switch", "switch_forwarding": switch}
    path.write_text(json.dumps(review_exchange))
    assert main(["design", str(path)]) == 2
    error, = capsys.readouterr().err.splitlines()
    assert "hardware.system.between.switch_forwarding.source.latency_ns" in error


@pytest.mark.parametrize("hardware,parallel", [
    ("fabric_hbm", {"tp": 2}),
    ("fabric_hbm_in_package", {"tp": 4}),
    ({"extends": "fabric_hbm", "system": {"between": {"topology": "mesh2d"}}}, {"tp": 2}),
])
def test_marginal_tensor_collectives_keep_propagation_in_bandwidth_mode(config, hardware, parallel):
    config["hardware"] = hardware
    config["workload"].update(parallelism=parallel)
    config["options"]["include_latency"] = True
    on = evaluate_config(config)
    config["options"]["include_latency"] = False
    off = evaluate_config(config)
    on_paths, off_paths = (r["constraints"]["collective_path_per_rank"] or r["constraints"]["path_costs"]
                          for r in (on, off))
    wire = [name for name, path in on_paths.items() if path.get("wire_bytes")]
    assert wire
    for name in wire:
        assert off_paths[name]["seconds"] == on_paths[name]["seconds"] > 0
        for key in ("wire_bytes", "energy_j"):
            assert off_paths[name][key] == on_paths[name][key]


def refusal(config, tmp_path, capsys, field):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path)]) == 2
    message = capsys.readouterr().err.strip()
    assert len(message.splitlines()) == 1
    assert field in message
    return message


def test_rare_bf16_route_withholds_rate_and_goodput_at_both_slo_thresholds(config, tmp_path, capsys):
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**MODEL, "hidden_size": 96, "intermediate_size": 128,
                                 "vocab_size": 160, "num_local_experts": 6}))
    local, cold = [[0, 1], [3, 4]], [[0, 2], [3, 5]]
    rare = 1e-5
    law = {**token_law((local, 0.93 - rare), (cold, 0.07), (local[::-1], rare)),
           "seed": 31, "min_samples": 32, "max_samples": 128, "relative_se": 0.1}
    config["workload"].update(batch=24, context=17, parallelism={"dp": 24, "ep": 2},
                              precision=dict.fromkeys(("weights", "activations", "compute", "kv_cache"), "bf16"),
                              build={"expert_routing": law})
    config["hardware"] = {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}, "system": {
        "packages": 24, "between": {"attachment": "test_board_transport", "lane_gbps": 5e-8}}}
    config["placement"] = [{"experts": [0, 1, 3, 4], "level": "sram"}]
    graph = graph_config(config)
    graph["schedule"]["requests"]["decode_tokens"] = 3
    rare_call_service = (2 * (96 * 2 + 8) + 2 * 96 * 2) / 50
    mean_service_floor = -math.expm1(12 * math.log1p(-rare)) * rare_call_service
    assert 24 / mean_service_floor == pytest.approx(12755.804, rel=1e-6)
    for case, slo in ((config, None), (graph, 1e-4), (graph, 50)):
        if slo is not None:
            case["schedule"]["slo"] = {"ttft_s": slo, "tpot_s": slo}
        report, console = design_cli(case, tmp_path, capsys)
        results = report["results"]
        route = (layer(results) if slo is None else
                 report["stages"][0]["constraints"]["expert_routing"]["layers"]["L0"])
        assert route["estimate"]["standard_error_s"] > 0
        assert route["network"]["dispatch"]["expected_payload_bytes"] == 0
        assert results["precision_status"] == "unverified"
        assert results["tokens_per_s"] is results["tokens_per_j"] is report["cost_proxy"] is None
        assert "Expert precision   unverified" in console.out
        if slo is not None:
            latency = report["latency"]
            assert latency["slo_eligible"] is latency["slo_attainment"] is latency["slo_tokens_per_s"] is None


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
def test_expert_simulation_refuses_a_live_kv_tier_change(config, tmp_path, capsys):
    config["hardware"] = {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}}
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**MODEL, "hidden_size": 1024, "intermediate_size": 32,
                                 "vocab_size": 160, "max_position_embeddings": 16384}))
    config["workload"].update(batch=1, context=8190, parallelism={},
                              build={"expert_routing": token_law(([[0, 1]], 1))})
    config["placement"] = [{"class": "kv_cache", "levels": ["sram", "hbm"]}]
    graph = graph_config(config)
    graph["schedule"].update(requests={"decode_tokens": 4, "mix": [{"prompt_tokens": 8190, "output_tokens": 4}]},
                             slo={"ttft_s": 1, "tpot_s": 1},
                             simulation={"duration_s": 0.008, "arrival_rates_rps": [1000],
                                         "arrival_process": "regular", "max_batch_size": 1})
    message = refusal(graph, tmp_path, capsys, "schedule.simulation")
    assert "L0.kv" in message and "sram" in message and "hbm" in message

    graph["stages"][0]["placement"] = [{"class": "kv_cache", "level": "hbm"}]
    reference = {**config, "placement": graph["stages"][0]["placement"],
                 "workload": {**config["workload"], "context": 8193}}
    service = 4 * evaluate_config(reference)["results"]["step_time_s"]
    # End after servicing the eighth arrival at 14 service intervals and before the ninth arrives at 16.
    duration = 15.5 * service
    graph["schedule"]["simulation"].update(duration_s=duration, arrival_rates_rps=[1 / (2 * service)])
    report, console = design_cli(graph, tmp_path, capsys)
    simulated = report["simulation"]
    # Repeated arrival heat is not solved jointly: the scheduler result publishes under the assumed boundary.
    check_assumed_boundary(simulated["joint_thermal"],
                           "Repeated arrival, batching and idle heat loads are not solved jointly.", package_solved=False)
    assert simulated["feasibility_status"] == "feasible" and simulated["precision_status"] == "exact"
    best = simulated["best"]
    assert best["arrivals"] == best["completed_requests"] == 8
    assert best["emitted_output_tokens"] == 32
    assert best["output_tokens_per_s"] == pytest.approx(32 / duration, rel=1e-12)
    assert best["slo_attainment"] == 1
    assert best["slo_output_tokens_per_s"] == best["output_tokens_per_s"]
    assert simulated["profiled_shapes"] == 4
    assert simulated["expert_pool_peak_bytes_per_rank"]["accelerators"]["hbm"] >= 8193 * 2048
    assert "Joint serving heat  assumed package boundary" in console.out
    assert f"Best SLO goodput  {best['slo_output_tokens_per_s']:,.2f} tokens/s" in console.out
    assert "Simulated SLO goodput unverified" not in console.out


@pytest.mark.parametrize("hardware,relay", [
    ({"extends": "fabric_hbm", "system": {"between": {"topology": "mesh2d"}}}, 1),
    ("fabric_hbm_in_package", 2),
])
def test_expert_exchange_refuses_an_unpriced_rank_relay(config, tmp_path, capsys, hardware, relay):
    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**MODEL, "num_experts_per_tok": 1}))
    config["hardware"] = hardware
    config["workload"].update(batch=4, context=17, parallelism={"dp": 4, "ep": 4})
    local = [[0], [1], [2], [3]]
    cross = [[3], [1], [2], [3]]
    control = score(config, token_law((local, 1)))
    assert layer(control)["network"]["dispatch"]["expected_payload_bytes"] == 0
    config["workload"]["build"] = {"expert_routing": token_law((cross, 1))}
    message = refusal(config, tmp_path, capsys, "workload.build.expert_routing")
    assert f"rank {relay}" in message and "forwarding" in message


@pytest.mark.parametrize("source,field", [
    ("float-file", "workload.build.expert_probs"),
    ("inline-length", "workload.build.expert_probs.0"),
    ("inline-layer", "workload.build.expert_probs"),
])
def test_malformed_marginal_layers_are_refused(config, tmp_path, capsys, source, field):
    path = tmp_path / "marginals.yaml"
    path.write_text("0.5: [1, 1, 0, 0]\n")
    value = {"float-file": path.name, "inline-length": {"0": [5]}, "inline-layer": {"7": [5]}}
    config["workload"]["build"] = {"expert_probs": value[source]}
    refusal(config, tmp_path, capsys, field)


def test_weighted_top_fifteen_prices_all_sixteen_subsets(config, tmp_path, capsys):
    from fractions import Fraction

    model = Path(config["workload"]["model"])
    model.write_text(json.dumps({**MODEL, "num_local_experts": 16, "num_experts_per_tok": 15}))
    law = {"law": "weighted_without_replacement", "default": [2, *([1] * 15)],
           "seed": 71, "min_samples": 2, "max_samples": 2}
    config["workload"].update(batch=1, parallelism={}, build={"expert_routing": law})
    result, _ = design_cli(config, tmp_path, capsys)
    routed = layer(result["results"])
    assert routed["estimate"]["method"] == "exact" and routed["estimate"]["outcomes"] == 16
    assert routed["placement_estimate"]["method"] == "exact"
    # The heavy expert is last only if all 15 unit-weight experts draw before it.
    heavy_last = math.prod(Fraction(n, n + 2) for n in range(1, 16))
    assert routed["inclusion_probabilities"] == pytest.approx(
        [float(1 - heavy_last), *([float(1 - (1 - heavy_last) / 15)] * 15)])


@pytest.mark.usefixtures("characterized_test_fabric")
def test_unused_switch_needs_no_forwarding_declaration(review_exchange, tmp_path, capsys):
    review_exchange["hardware"]["system"] = {"between": {"topology": "switch"}}
    review_exchange["workload"]["build"]["expert_routing"] = token_law((SAME_RANK, 1))
    result, _ = design_cli(review_exchange, tmp_path, capsys)
    assert result["results"]["feasible"] is True
    assert layer(result["results"])["network"]["dispatch"]["expected_payload_bytes"] == 0


@pytest.mark.usefixtures("characterized_test_fabric")
def test_external_switch_energy_is_separate_from_physical_rank_energy(review_exchange, tmp_path, capsys):
    review_exchange["hardware"]["system"] = {"between": {"topology": "switch",
        "switch_forwarding": switch_forwarding(), "endpoint_energy_split": {
            "tx_fraction": 0.3, "source": "Scenario endpoint fraction"}}}
    report, console = design_cli(review_exchange, tmp_path, capsys)
    results, stats = report["results"], report["results"]["expert_routing"]
    physical = sum(row["energy_j"] for row in stats["ranks"])
    external = sum(layer(results)["expected_switch_energy_j"].values())
    assert external > 0
    assert stats["system_energy_j"] == pytest.approx(physical + external, abs=1e-18)
    assert sum(report["constraints"]["energy_j_per_rank"].values()) == pytest.approx(physical / 2, abs=1e-18)
    assert report["report"]["chip_energy_j"] == pytest.approx(physical / 2, abs=1e-18)
    assert "System energy" in console.out
    assert "Switch energy" in console.out
    assert "Mean chip energy" in console.out


def check_mixtral_reference(tmp_path, *, full_scale):
    serving = Path(__file__).resolve().parents[1] / "examples/serving"
    reference = serving / "mixtral_experts.yaml"
    report = evaluate_config(reference if full_scale else compact_expert_decode(reference, tmp_path))
    result = report["results"]
    joint = result["expert_routing"]
    phases = result["time_by_component"]
    # Routed rank package heat is not solved: the rates publish as the thermal-policy-ignore counterfactual.
    check_unsolved_rank_heat(report["constraints"]["thermal"])
    assert result["feasible"] is True and result["feasibility_status"] == "feasible"
    assert result["precision_status"] == "exact" and result["unverified_reasons"] == []
    assert sum(phases.values()) == pytest.approx(result["step_time_s"])
    assert phases["experts"] > phases["dispatch"] + phases["return"] > 0
    assert sum(joint["system_energy_by_component_j"].values()) == pytest.approx(joint["system_energy_j"])
    assert result["tokens_per_j"] == pytest.approx(2 / joint["system_energy_j"])
    assert result["tokens_per_s"] == pytest.approx(2 / result["step_time_s"])
    assert not any(key.startswith("nominal_") for key in joint)
    assert joint["ranks"][0]["capacity_by_tier"]["hbm"]["capacity_bytes"] == 48 * 2**30
    layer0 = joint["layers"]["L0"]
    assert layer0["estimate"]["outcomes"] == 4
    assert layer0["expected_peak_assignments"] == 3
    assert layer0["network"]["dispatch"]["expected_payload_bytes"] == 2 * (4096 * 2 + 8)
    assert layer0["network"]["return"]["expected_payload_bytes"] == 2 * 4096 * 2
    assert report["hardware"]["memory"]["hbm"]["bandwidth"]["device_peak_bytes_per_s"] == 2 * 1024 * 6.4e9 / 8
    defaults = {record["name"]: record for record in joint["default_assumptions"]}
    assert defaults["wire_idle_w_per_port"]["source_class"] == "design_budget"
    assert all(row["status"] == "default assumption" and row["basis"] for row in defaults.values())
    # The rate is the thermal-policy-ignore counterfactual (rank package heat not solved), so it is a
    # nominal counterfactual and is not priced per installed USD; the installed cost itself is stated.
    assert result["metrics_scope"] == "nominal counterfactual"
    cost = report["cost_proxy"]
    assert cost["total_usd"]["central"] > 0
    assert cost["output_tokens_per_s"] is None and cost["output_tokens_per_s_per_usd"] is None


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
def test_mixtral_reference_reconciles_catalog_capacity_route_energy_and_rates(tmp_path):
    check_mixtral_reference(tmp_path, full_scale=False)


def test_time_certificate_does_not_certify_missed_dynamic_energy(config):
    workload = config["workload"]
    model = Path(workload["model"])
    model.write_text(json.dumps({**MODEL, "num_local_experts": 6}))
    local, costly = [[0, 1], [3, 4]], [[0, 2], [3, 5]]
    law = {**token_law((local, 1 - 1e-5), (costly, 1e-5)), "min_samples": 4, "max_samples": 4}
    source = ModelSource(workload["model"], build={"expert_routing": law})
    site, = source.workload(make_scenario("decode", 24, 8, None, {"dp": 24, "ep": 2})).expert_program
    fabric = network("ring", ranks=24)

    def local_cost(_, lane, phase, rows, diagonal):
        energy = 1000.0 if phase == "experts" and rows[-1] else 1.0
        return LocalCost(1.0, {"memory:test": energy}, {}, 0, 0)

    detail, _, gaps = _route_layer(0, site, fabric, 2, 12, local_cost, [0] * 24, None, set())
    assert not gaps
    assert detail["mean_service_interval_s"] == (3, 3)
    assert detail["estimate"]["standard_error_s"] == 0
    assert detail["expected_dynamic_energy_j"] == 24 * 3
    low, high = detail["mean_dynamic_energy_interval_j"]
    assert low <= 24 * (3 + 999 * 1e-5) <= high
    assert high > detail["expected_dynamic_energy_j"] * 1.01
    assert detail["estimate"]["uncredited_probability_upper_bound"] == pytest.approx(
        -math.expm1(12 * math.log1p(-1e-5)))
    assert not detail["estimate"]["converged"]


def test_switch_requirements_follow_even_unsampled_reachable_paths(config, tmp_path, capsys):
    config["hardware"] = {"extends": "fabric_hbm", "system": {
        "packages": 24, "between": {"topology": "switch"}}}
    config["workload"].update(batch=24, parallelism={"dp": 24, "ep": 2}, build={
        "expert_routing": {**token_law((SAME_RANK, 1 - 1e-20), (SAME_RANK[::-1], 1e-20)),
                           "min_samples": 2, "max_samples": 2}})
    refusal(config, tmp_path, capsys, "hardware.system.between.switch_forwarding.bandwidth_bytes_per_s")


def test_an_unobserved_supported_route_cannot_bypass_rank_relay_validation(config):
    workload = config["workload"]
    Path(workload["model"]).write_text(json.dumps({**MODEL, "num_experts_per_tok": 1}))
    local, relay = [[0], [1], [2], [3]], [[2], [1], [2], [3]]
    law = {**token_law((local, 1 - 1e-20), (relay, 1e-20)), "min_samples": 2, "max_samples": 2}
    source = ModelSource(workload["model"], build={"expert_routing": law})
    site, = source.workload(make_scenario("decode", 48, 8, None, {"dp": 48, "ep": 4})).expert_program
    assert site.law.exact(4, 12) is None
    fabric = network("ring", ranks=48)
    with pytest.raises(ValueError, match="route 0 -> 2 through rank 1"):
        _route_layer(0, site, fabric, 4, 12, None, [0] * 48, None, set())


@pytest.mark.parametrize("raw", [True, 4.5, "4", None])
def test_malformed_expert_count_is_not_coerced(config, tmp_path, capsys, raw):
    Path(config["workload"]["model"]).write_text(json.dumps({**MODEL, "num_local_experts": raw}))
    config["workload"]["build"] = {"expert_routing": {"law": "uniform_subsets"}}
    refusal(config, tmp_path, capsys, "workload.model.num_local_experts")


@pytest.mark.parametrize("raw", [
    {"0": [True, 1, 0, 0]},
    {"0": ["-1e-400", 1, 1, 0]},
    {"0": [0.25] * 4},
    {"0": [1, 1, 0, 0], "+0": [1, 1, 0, 0]},
    None,
])
def test_marginal_values_and_aliases_are_checked(config, tmp_path, capsys, raw):
    config["workload"]["build"] = {"expert_probs": raw}
    refusal(config, tmp_path, capsys, "workload.build.expert_probs")


@pytest.mark.parametrize("build,field", [
    ({"expert_routing": None}, "workload.build.expert_routing"),
    ({"expert_routing": {"law": "uniform_subsets"}, "decode_tokens": 2}, "workload.build.decode_tokens"),
    ({"expert_routing": token_law(([[0, 1]], 1))}, "workload.build.expert_routing.default.token_groups"),
])
def test_invalid_joint_options_name_the_declaration(config, tmp_path, capsys, build, field):
    config["workload"]["build"] = build
    refusal(config, tmp_path, capsys, field)


def test_dense_tensor_pair_has_memory_transfer_and_reduction_work(config):
    workload = config["workload"]
    law = {"law": "uniform_subsets"}
    source = ModelSource(workload["model"], build={"expert_routing": law})
    call = source.workload(make_scenario("decode", 2, 8, None, {"tp": 2}))
    ops = {op.name: op for op in call.ops}
    stem = "L0.attn.tp_allreduce"
    reduction, gather = (ops[f"{stem}.{phase}"] for phase in ("reduce_scatter", "all_gather"))
    assert reduction.collective == "reduce_scatter" and gather.collective == "all_gather"
    chunk = reduction.collective_bytes / 2
    for phase in ("reduce_scatter", "all_gather"):
        send, = ops[f"{stem}.{phase}.send"].accesses
        receive, = ops[f"{stem}.{phase}.receive"].accesses
        assert send.read_bytes == receive.write_bytes == chunk
    reduction_sum = ops[f"{stem}.reduce_scatter.sum"]
    assert reduction_sum.vector_ops["add"] == chunk / 2
    assert sum(a.read_bytes for a in reduction_sum.accesses) == 2 * chunk
    assert sum(a.write_bytes for a in reduction_sum.accesses) == chunk
    assert any(a.tensor.scratch and a.tensor.bytes == chunk for a in reduction_sum.accesses)
    with pytest.raises(ValueError, match=r"workload.parallelism.tp.*priced tensor collectives"):
        source.workload(make_scenario("decode", 4, 8, None, {"tp": 4}))


@pytest.mark.usefixtures("characterized_test_fabric")
def test_exact_route_mean_does_not_claim_isolated_slo_attainment(review_exchange):
    config = review_exchange
    config["hardware"] = {"extends": "fabric_hbm", "system": {"between": {"attachment": "test_board_transport", "lane_gbps": 5e-8}}}
    config["workload"]["build"]["expert_routing"] = token_law((SAME_RANK, 0.99999), (SAME_RANK[::-1], 0.00001))
    config["slo"] = {"ttft_s": 0.001}
    graph = graph_config(config)
    graph["schedule"]["slo"] = config["slo"]
    for case in (config, graph):
        report = evaluate_config(case)
        results = report["results"]
        assert results["precision_status"] == "exact" and results["tokens_per_s"] is not None
        assert results["tokens_per_s"] > 0
        assert report["latency"]["slo_eligible"] is report["latency"]["slo_tokens_per_s"] is None


@pytest.mark.parametrize("field,raw", [("length_mm", True), ("length_mm", [1]), ("lane_gbps", 5e-324)])
def test_network_pricing_refuses_malformed_or_unrepresentable_routes(review_exchange, tmp_path, capsys, field, raw):
    review_exchange["hardware"]["system"] = {"between": {field: raw}}
    refusal(review_exchange, tmp_path, capsys, f"hardware.system.between.{field}")


def test_weight_underflow_retains_legal_support_without_exact_placement():
    settings = routing_options({"law": "weighted_without_replacement", "default": [1e308, 1e-308],
                                "min_samples": 2, "max_samples": 2})
    law = settings.for_layer(0, 2, 1)
    assert law.support == {0, 1}
    assert law.exact(1, 1) is None
    assert not placement_estimate(law, 1, settings, "placement").converged


def test_model_file_duplicate_expert_geometry_is_refused(config, tmp_path, capsys):
    model = Path(config["workload"]["model"])
    model.write_text('{"num_experts_per_tok": 0, ' + json.dumps(MODEL)[1:])
    config["workload"]["build"] = {"expert_routing": {"law": "uniform_subsets"}}
    assert "num_experts_per_tok" in refusal(config, tmp_path, capsys, "workload.model")


def test_timing_only_expert_run_and_summary_withhold_energy(config, tmp_path, capsys):
    hw = Path(__file__).resolve().parents[1] / "validation/gpu/design/a100_pcie_80gb.yaml"
    path = tmp_path / "run.json"
    model = config["workload"]["model"]
    assert main(["run", "--hw", str(hw), "--model", model, "--phase", "decode", "--batch", "1", "--seq", "8",
                 "--build", "expert_routing={law: uniform_subsets}", "--no-include-latency",
                 "--exclude-terms", "launch", "--json-out", str(path)]) == 0
    report, = json.loads(path.read_text())["results"]
    details = report["report"]
    assert details["tokens_per_s"] > 0
    assert details["tokens_per_j"] is details["system_energy_j"] is details["power_w"] is None
    assert details["expert_routing"]["layers"]["L0"]["estimate"]["energy_standard_error_j"] is None
    assert all(level["energy_j"] is None for level in details["levels"])
    text = capsys.readouterr().out
    assert "energy unavailable" in text and "memory.l2.energy_pj_per_bit" in text
    assert "tokens/J unavailable" in text and "power unavailable" in text

    source = ModelSource(model, build={"expert_routing": {"law": "uniform_subsets"}})
    mapped = evaluate(load_hw(hw), source.workload(make_scenario("decode", 1, 8, None, {})),
                      include_latency=False, exclude_terms=("launch",))
    assert mapped.summary()["tokens_per_j"] is mapped.summary()["power_w"] is None


def test_priced_expert_run_keeps_unmodeled_die_power_unavailable(config, capsys):
    model = config["workload"]["model"]
    assert main(["run", "--hw", "fabric_hbm", "--model", model, "--phase", "decode", "--batch", "1", "--seq", "8",
                 "--build", "expert_routing={law: uniform_subsets}", "--no-include-latency",
                 "--thermal-policy", "ignore", "--no-json"]) == 0
    text = capsys.readouterr().out
    assert "on-die power unavailable" in text
    assert "tokens/J unavailable" not in text


def test_timing_only_hardware_cannot_certify_an_expert_power_limit(config, tmp_path, capsys):
    import yaml

    hw = Path(__file__).resolve().parents[1] / "validation/gpu/design/a100_pcie_80gb.yaml"
    config["hardware"] = yaml.safe_load(hw.read_text())
    config["hardware"]["package"]["power_limit_w"] = 1
    config["hardware"]["package"]["assumptions"] = {"power_limit_w": "Declared power constraint for this fixture."}
    config["workload"].update(batch=1, parallelism={},
                              precision=dict.fromkeys(("compute", "weights", "activations", "kv_cache"), "bf16"),
                              build={"expert_routing": {"law": "uniform_subsets"}})
    config["options"]["exclude_terms"] = ["launch"]
    result, _ = design_cli(config, tmp_path, capsys)
    assert result["results"]["feasible"] is None
    assert any("Package power unavailable" in reason for reason in result["results"]["unverified_reasons"])
    config["options"]["exclude_terms"].append("power_limit")
    result, _ = design_cli(config, tmp_path, capsys)
    assert result["results"]["tokens_per_s"] > 0
    assert result["results"]["tokens_per_j"] is None
    assert "unavailable" in result["results"]["expert_routing"]["power_scope"]


def test_expert_rank_pin_routes_hot_experts_to_distinct_installed_destinations(config):
    config['workload']['build'] = {'expert_routing': token_law(([(0, 1), (0, 1)], 1))}
    baseline = layer(evaluate_config(config)['results'])
    config['options']['mapper_options'] = {'constraints': [{'experts': [1], 'rank': 1}]}
    relocated = layer(evaluate_config(config)['results'])
    assert relocated['expected_peak_assignments'] == 2
    assert baseline['expected_peak_assignments'] == 4
    ranks = relocated['rank_layout']
    assert ranks[0]['owned_experts'] == (0, 3)
    assert ranks[1]['owned_experts'] == (1, 2)
    assert [rank['expected_assignments'] for rank in ranks] == [2, 2]
    assert sum(rank['expected_expert_gemm_flops'] for rank in ranks) == sum(
        rank['expected_expert_gemm_flops'] for rank in baseline['rank_layout'])
    for phase in ('dispatch', 'return'):
        assert relocated['network'][phase]['expected_payload_bytes'] == 2 * relocated['network'][phase]['row_bytes']
    assert ranks[1]['expected_rows_by_expert'] == {'1': 2, '2': 0}


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_expert_array_pin_uses_global_weight_and_operation_identity(config):
    config['workload']['build'] = {'expert_routing': token_law(([(0, 1), (0, 1)], 1))}
    config['options'].update(mapper='accelforge', mapper_options={'coverage': 'contractions', 'constraints': [
        {'experts': [1], 'rank': 1, 'op': '*.down', 'array': 'array/1', 'tile': {'m': 1, 'n': 1, 'k': 1}}]})
    rank = layer(evaluate_config(config)['results'])['rank_layout'][1]
    assert set(rank['expert_tiers']['1']) == {'gate_up', 'down'}
    decision, = rank['expert_mapping'].values()
    assert decision['array'] == 'array/1'
    assert decision['decision'] == 'user-pinned'
    assert decision['outcome'] == 'executed'
    assert decision['tile'] == {'m': 1, 'n': 1, 'k': 1}


@pytest.mark.parametrize('route', [[(0, 1), (0, 1)], [(0, 2), (0, 2)]])
@pytest.mark.parametrize('restriction,message', [
    ({'loop_order': ['k', 'm', 'n']}, 'requires k inside'),
    ({'workspace': 'hbm'}, 'workspace must be compute-local'),
])
def test_expert_panel_constraints_are_checked_before_routing(config, route, restriction, message):
    config['workload']['build'] = {'expert_routing': token_law((route, 1))}
    config['options'].update(mapper='accelforge', mapper_options={'constraints': [
        {'op': 'L0.experts.2.down', 'array': 'array/1', **restriction}]})
    with pytest.raises(ValueError, match=rf'constraints\[0\].*{message}'):
        evaluate_config(config)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_expert_operation_name_resolves_without_expert_selector(config):
    config['workload']['build'] = {'expert_routing': token_law(([(0, 1), (0, 1)], 1))}
    config['options'].update(mapper='accelforge', mapper_options={'coverage': 'all', 'constraints': [
        {'op': 'L0.experts.1.down', 'array': 'array/1'}]})
    rank = layer(evaluate_config(config)['results'])['rank_layout'][0]
    assert rank['expert_mapping']['L0.experts.1.down']['array'] == 'array/1'
    entry = rank['operation_coverage']['L0.experts.1.down']
    assert entry['mode'] == 'searched'
    executed, = entry['variants']
    assert executed['expected_instances_per_microbatch'] == 1
    assert executed['selected_plan']['array'] == 'array/1'


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_cold_expert_checks_installed_array_before_routing(config, tmp_path, capsys):
    config['workload']['build'] = {'expert_routing': token_law(([(0, 1), (0, 1)], 1))}
    pin = {'op': '*.down', 'experts': [2], 'rank': 0, 'array': 'array/999'}
    config['options'].update(mapper='accelforge', mapper_options={'coverage': 'all', 'constraints': [pin]})
    with pytest.raises(ValueError, match=r"constraints\[0\].*array/999 is not installed"):
        evaluate_config(config)
    pin['array'] = 'array/1'
    result, console = design_cli(config, tmp_path, capsys)
    rank = layer(result['results'])['rank_layout'][0]
    assert rank['expected_rows_by_expert']['2'] == 0
    assert 'L0.experts.2.down' not in rank['operation_coverage']
    decision = rank['expert_mapping']['L0.experts.2.down']
    assert (decision['ep_lane'], decision['array'], decision['outcome']) == (0, 'array/1', 'not executed')
    assert 'L0.experts.2.down user-pinned on array/1 (not executed)' in console.out


def test_cold_expert_rank_pin_keeps_weight_capacity_and_issues_no_rows(config):
    config['workload']['build'] = {'expert_routing': token_law(([(0, 1), (0, 1)], 1))}
    config['options']['mapper_options'] = {'constraints': [{'experts': [2], 'rank': 0}]}
    ranks = layer(evaluate_config(config)['results'])['rank_layout']
    assert ranks[0]['owned_experts'] == (0, 2)
    assert ranks[0]['expected_rows_by_expert']['2'] == 0
    assert set(ranks[0]['expert_tiers']['2']) == {'gate_up', 'down'}
    assert ranks[1]['owned_experts'] == (1, 3)


def test_rank_pin_validates_first_shard_for_tensor_parallel_expert(config):
    config['workload']['parallelism'] = {'tp': 2, 'ep': 1, 'dp': 2}
    config['workload']['batch'] = 4
    config['workload']['build'] = {'expert_routing': token_law((SAME_RANK, 1))}
    rule = {'experts': [0], 'rank': 0}
    config['options']['mapper_options'] = {'constraints': [rule]}
    routed = layer(evaluate_config(config)['results'])
    assert [r['expected_rows_by_expert']['0'] for r in routed['rank_layout']] == [1, 1, 1, 1]
    assert all('0' in r['expert_tiers'] for r in routed['rank_layout'])
    rule['rank'] = 1
    with pytest.raises(ValueError, match=r'constraints\[0\]\.chip must name the first physical shard'):
        evaluate_config(config)


def _assert_run_time_upper_bound(domains, choice, console):
    """Every crossing direction a mapped kernel uses keeps its datapath upper bound under a run-time choice."""
    sizing = domains["crossing_sizing"]
    assert sizing["upper_bound_by_run_time_choice"] == [choice]
    used = 0
    for row in domains["mapped_crossings"].values():
        for direction, kernel in enumerate(row.get("kernels", ())):
            if kernel is not None:
                lanes = row["lanes"][min(direction, len(row["lanes"]) - 1)]
                bound = row["upper_bound_lanes"][min(direction, len(row["upper_bound_lanes"]) - 1)]
                assert lanes == bound, (row, direction)
                used += 1
    assert used
    assert f"upper bound where {choice} decide the traffic" in console


def test_expert_routed_crossings_keep_their_upper_bound(config, tmp_path, capsys):
    config["workload"]["build"] = {"expert_routing": subset_law(SAME_RANK)}
    design, output = tmp_path / "routed.json", tmp_path / "result.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    domains = json.loads(output.read_text())["constraints"]["clock_domains"]
    _assert_run_time_upper_bound(domains, "expert routing", capsys.readouterr().out)
