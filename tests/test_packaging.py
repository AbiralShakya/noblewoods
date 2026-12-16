"""Design-declared attachments, derived package channels, derived network endpoints and the packaging comparison."""

import copy
import json
import math
from pathlib import Path

import pytest

from noblewoods import packaging_compare
from noblewoods.design import _read_mapping, evaluate_config, inspect_config
from noblewoods.design_attachments import active, edge_signals_per_mm, pdn_signal_fraction
from noblewoods.fabric import _port_geometry, _sku, catalog
from noblewoods.network_levels import effective_endpoint, vector_add
from noblewoods.presets import tile_derivations as td
from noblewoods.spec import load_yaml
from silicon.links import characterize_link
from silicon.tech import load_tech

pytestmark = pytest.mark.usefixtures("hotspot_default")

EXAMPLES = Path("examples/design/packaging").resolve()
PDN = json.loads(Path("data/derivations/pdn.json").read_text())


def example(name):
    config = _read_mapping(EXAMPLES / f"{name}.yaml")
    config["workload"]["model"] = str((EXAMPLES / config["workload"]["model"]).resolve())
    return config


def hardware(name, **changes):
    config = example(name)
    for path, value in changes.items():
        parent = config["hardware"]
        *keys, last = path.split(".")
        for key in keys:
            parent = parent.setdefault(key, {})
        if value is None:
            parent.pop(last)
        else:
            parent[last] = value
    return inspect_config(config)


def test_declared_attachment_derives_lane_rate_and_edge_escape():
    inspected = hardware("interposer_25d")
    row = inspected["fabric"]["attachments"]["hbm_rdl"]
    ip = load_tech(td.SILICON_TECH).interposer
    option = next(o for o in PDN["options"] if o["option"] == "interposer")
    # Bump field: depth / pitch^2 bumps per mm of edge, less the static P/G share; RDL tracks do not bind.
    bumps = ip.shoreline_depth_um / 1000 * (1000 / ip.bump_pitch_um) ** 2 * option["signal_site_fraction_max"]
    assert bumps == pytest.approx(1.2 * 400 * 7 / 9)
    assert bumps < ip.rdl_layers * 1000 / ip.trace_pitch_um
    assert row["gbps_per_lane"] == pytest.approx(8.0)
    assert row["gbps_per_mm"] == pytest.approx(bumps * 8.0)
    assert row["edge_escape"]["binding"] == "bump field"
    assert row["extends"] == "hbm_interposer" and "energy" not in row and "latency_ns" not in row
    assert active() is None  # Declarations exist only while their design compiles.
    stock = _sku("hbm_interposer", "attachments")
    assert "route_circuit" in stock and "derive" not in stock


def test_derived_interposer_link_is_priced_over_its_route_without_double_flight():
    inspected = hardware("interposer_25d")
    link = inspected["links"]["hbm_attachment"]
    route = inspected["fabric"]["memory"]["hbm"]["route_mm"]
    reference = characterize_link("check", td.SILICON_TECH, "interposer_25d", lanes=link["lanes"], length_mm=route,
                                  clock_ghz=8, rdl_resistivity_ohm_m=1.678e-8, esd={"model": "cdm", "target_v": 30})
    assert link["energy_pj_per_bit"] == pytest.approx(reference.energy_pj_per_bit)
    assert link["lanes"] == 4 * 2048
    # Without ESD the same channel costs less: the opt-in is what changed the link.
    bare = characterize_link("check", td.SILICON_TECH, "interposer_25d", lanes=1, length_mm=route, clock_ghz=8,
                             rdl_resistivity_ohm_m=1.678e-8)
    assert bare.energy_pj_per_bit < reference.energy_pj_per_bit



def test_declared_dram_uses_core_only_inputs_and_common_assertion():
    config = example("interposer_25d")
    next(tier for tier in config["hardware"]["tiers"] if tier["name"] == "hbm")["rates"].update(
        write_energy_pj_per_bit=0, leakage_w=0,
    )
    config["asserted"] = {
        "memory.hbm.energy_pj_per_bit": {"value": 1, "source": "Sensitivity trial at the DRAM array boundary",
                                        "scope": "memory.hbm"},
    }
    inspected = inspect_config(config)
    hbm = next(tier for tier in inspected["memory"] if tier["name"] == "hbm")
    assert hbm["capacity_bytes"] == 4 * 12 * (32 * 2**30 / 8)
    assert hbm["bandwidth_bytes_per_s"] == 4 * 2048 * 8e9 / 8
    assert hbm["energy_pj_per_bit"] == 1
    assert hbm["write_energy_pj_per_bit"] == hbm["leakage_w"] == 0
    assert not hbm["io_included"] and not hbm["drives_link"]
    assert inspected["links"]["hbm_attachment"]["energy_pj_per_bit"] > 0

def test_area_attachment_takes_the_pdn_pad_share_at_its_pitch():
    inspected = hardware("microbump_3d")
    row = inspected["fabric"]["attachments"]["hbm_bump"]
    assert row["kind"] == "microbump_3d" and row["geometry"] == "area"
    assert row["data_fraction"] == pytest.approx(7 / 9)
    assert {level["name"]: level["location"] for level in inspected["memory"]}["hbm"] == "stacked_3d"
    bonded = hardware("hybrid_bond_3d")["fabric"]["attachments"]["sram_bond"]
    assert bonded["data_fraction"] == pytest.approx(pdn_signal_fraction("hybrid_bond_3d", 9.0, "x")[0])
    assert bonded["derive"]["clock_ghz"] == pytest.approx(0.5)  # declared bond clock


@pytest.mark.parametrize("change, message", [
    ({"attachments.hbm_rdl.energy": 0.1}, r"unknown \['energy'\]"),
    ({"attachments.hbm_rdl.extends": "nowhere"}, r"extends: name a catalog attachment"),
    ({"attachments.hbm_rdl.derive": {"clock_ghz": 8, "length_mm": 3}}, r"derive.length_mm"),
    ({"attachments.hbm_rdl.geometry": "area"}, r"interposer_25d uses edge geometry"),
    ({"attachments.hbm_rdl.derive": {"esd": {"model": "cdm", "target_v": 30}}}, r"derive.clock_ghz"),
    ({"attachments.hbm_rdl.gbps_per_lane": 800}, r"gbps_per_lane: reference circuit closes at 8 Gb/s"),
    ({"attachments.hbm_rdl.gbps_per_mm": 10000}, r"gbps_per_mm: exceeds the .* geometric ceiling"),
    ({"attachments.hbm_rdl.derive.bump_pitch_um": 55},
     r"gbps_per_mm: no power-delivery derivation for a microbump pad field at 55"),
])
def test_declared_attachment_errors_name_the_field(change, message):
    with pytest.raises(ValueError, match=message):
        hardware("interposer_25d", **change)


def test_declared_attachment_cannot_shadow_the_catalog_or_miss_a_pdn_pitch():
    config = example("interposer_25d")
    attachments = config["hardware"]["attachments"]
    attachments["hbm_interposer"] = attachments.pop("hbm_rdl")
    with pytest.raises(ValueError, match="is a catalog attachment"):
        inspect_config(config)
    with pytest.raises(ValueError, match="data_fraction: no power-delivery derivation for a microbump pad field at 45"):
        hardware("microbump_3d", **{"attachments.hbm_bump.pitch_um": 45})


def test_derived_package_channel_and_endpoint():
    inspected = hardware("chiplets_4x")
    link = inspected["links"]["fabric_d2d"]
    reference = characterize_link("check", td.SILICON_TECH, "interposer_25d", lanes=256, length_mm=2, clock_ghz=8,
                                  rdl_resistivity_ohm_m=1.678e-8, esd={"model": "cdm", "target_v": 30})
    assert link["energy_pj_per_bit"] == pytest.approx(reference.energy_pj_per_bit)
    # Two receiving FIFO cycles at half the 8 Gb/s lane rate follow the channel flight.
    assert link["latency_ns"] == pytest.approx(reference.latency_ns + 2 / (8 / 2))
    assert link["leakage_w_per_lane"] == pytest.approx(reference.leakage_w_per_lane)
    level = inspected["fabric"]["network_levels"]["d2d"]
    signals, _ = edge_signals_per_mm(td.SILICON_TECH, "x")
    assert level["line_gbps_per_mm"] == pytest.approx(signals / 2 * 8)  # one TX and one RX signal per duplex lane
    assert level["channel_status"].startswith("derived")
    endpoint = inspected["fabric"]["network_endpoint"]
    assert set(endpoint["derived"]) == {"io_gbps", "io_pj_per_bit"}
    assert endpoint["add_gops"] == pytest.approx(12.48)
    assert endpoint["add_pj"] == pytest.approx(10)


def test_derived_channel_refuses_a_rate_it_cannot_close():
    config = example("chiplets_4x")
    config["hardware"]["system"]["network_levels"][0]["lane_gbps"] = 400
    with pytest.raises(ValueError, match="does not close at 400 Gb/s"):
        inspect_config(config)


def test_package_study_arms_reserve_declared_network_shoreline():
    from noblewoods.derivations import package_links

    for directory in ("packaging", "packaging_synthesis"):
        budgets = package_links.build(directory=directory)["links"]
        uses = [use for row in budgets for use in row["uses"]]
        assert all(any(use.startswith(f"{packaging_compare.LABELS[name]}:") for use in uses)
                   for name in packaging_compare.EXAMPLES)
        assert any(use.endswith("network level d2d access") for use in uses)

        path = EXAMPLES.parent / directory / "chiplets_4x.yaml"
        config = _read_mapping(path)
        fabric = inspect_config(config, config_dir=path.parent)["fabric"]
        level = fabric["network_levels"]["d2d"]
        ports = [port["mm"] for die in fabric["dies"] for port in die["placement_budget"]["edge_ports"]
                 if port["owner"] == "hardware.system.network_levels.d2d.links_per_chip"]
        assert ports == [level["lanes_per_port"] * level["line_rate_gbps_per_lane"] /
                         level["line_gbps_per_mm"]] * level["ports"]
        assert fabric["network_endpoint"]["add_pj"] == config["asserted"]["network_endpoint.add_pj"]["value"]

    profile = config["hardware"]["system"]["network_attachments"]["ucie_class"]
    profile["line_gbps_per_mm"] = 1
    with pytest.raises(ValueError, match=r"network_levels.d2d.links_per_chip.*contiguous edge"):
        inspect_config(config, config_dir=path.parent)
    profile["line_gbps_per_mm"] = 0
    with pytest.raises(ValueError, match=r"network_attachments.ucie_class.line_gbps_per_mm:"):
        inspect_config(config, config_dir=path.parent)


def test_derived_endpoint_uses_the_vector_add_and_the_buffer_sram(design_case_hw):
    from dataclasses import replace

    hw, endpoint = design_case_hw
    with pytest.raises(ValueError, match="no installed vector unit states an add rate and energy"):
        vector_add(hw, endpoint.reduction_format)
    unit = next(unit for unit in hw.compute if unit.kind == "vector" and "add" in unit.vector_rates)
    typed = f"add:{endpoint.reduction_format}"
    typed_rate = replace(unit, vector_rates={typed: unit.vector_rates["add"]})
    with pytest.raises(ValueError, match="no installed vector unit states an add rate and energy"):
        vector_add(replace(hw, compute=[typed_rate]), endpoint.reduction_format)
    typed_unit = replace(typed_rate, energy_pj_per_vector_op={typed: unit.energy_pj_per_vector_op["add"]})
    hw = replace(hw, compute=[unit, typed_unit])
    rate, energy, _ = vector_add(hw, endpoint.reduction_format)
    effective = effective_endpoint(hw, endpoint)
    assert effective.add_gops == pytest.approx(rate) and effective.add_pj == pytest.approx(energy)
    tier = next(level for level in hw.memory if level.name == endpoint.buffer_tier)
    assert effective.io_pj_per_bit == pytest.approx(max(tier.energy_pj_per_bit, tier.write_energy_pj_per_bit or 0.0))
    catalog = inspect_config(EXAMPLES.parent / "packaging_synthesis" / "chiplets_4x.yaml")["fabric"]["network_endpoint"]
    trial = inspect_config(EXAMPLES / "chiplets_4x.yaml")["fabric"]["network_endpoint"]
    assert catalog == {**trial, "source": catalog["source"]}


@pytest.fixture
def design_case_hw(tmp_path):
    from noblewoods.design import _hardware_config, _load_design_hardware

    source = Path("examples/design/package_network.yaml").resolve()
    raw = load_yaml(source.parent / load_yaml(source)["hardware"])
    endpoint = raw["system"]["network_endpoint"]
    for key in ("io_gbps", "io_pj_per_bit", "add_gops", "add_pj"):
        endpoint.pop(key)
    hw = _load_design_hardware(_hardware_config({"hardware": raw}, source.parent))
    from noblewoods.network_levels import Endpoint

    return hw, Endpoint(**{key: value for key, value in hw.meta["fabric"]["network_endpoint"].items()
                           if key != "derived"}, derived=tuple(hw.meta["fabric"]["network_endpoint"]["derived"]))


def test_endpoint_add_rate_and_energy_are_declared_together():
    source = Path("examples/design/package_network.yaml").resolve()
    config = load_yaml(source)
    config["hardware"] = load_yaml(source.parent / config["hardware"])
    config["hardware"]["system"]["network_endpoint"].pop("add_pj")
    config["workload"]["model"] = str(source.parent / config["workload"]["model"])
    with pytest.raises(ValueError, match="add_gops and add_pj together"):
        inspect_config(config)


def test_grouping_and_tables_from_a_report():
    tiers = {"sram": {"technology": "sram"}, "hbm": {"technology": "hbm4_36gb"}}
    kinds = {"hbm_attachment": "microbump_3d", "logic_controller_to_bank": "wire_2d"}
    group = packaging_compare._group
    assert group("memory:hbm", tiers, kinds) == "DRAM device"
    assert group("memory:sram", tiers, kinds) == "SRAM"
    assert group("link:hbm_attachment", tiers, kinds) == "package links"
    assert group("link:logic_controller_to_bank", tiers, kinds) == "on-die wires"
    assert group("static:unused_levels", tiers, kinds) == "static"
    assert group("clock crossing a ↔ b", tiers, kinds) == "clock crossings"


def test_independent_clock_comparison_displays_infeasibility():
    report = {"workload": "test", "clock_note": "", "rows": [
        {"config": "arm", "label": "Arm", "phase": "decode", "batch": 1,
         "clock_mode": "independent", "feasible": False, "error": "route exceeds reach"},
    ]}
    assert "| Arm | infeasible | | | route exceeds reach |" in packaging_compare.tables(report)


def test_generated_package_places_routed_ring_and_direct_hbm_landings():
    from noblewoods.design import _hardware_config, _load_design_hardware
    from noblewoods.thermal_stack import DEFAULTS, _package_dies

    values = {key: value for key, (value, _) in DEFAULTS.items()}

    def dies(arm):
        hw = _load_design_hardware(_hardware_config(example(arm), EXAMPLES))
        return hw, _package_dies(hw, values)[0]

    chiplet, package = dies("chiplets_4x")
    ring = [d for d in package if d.label.endswith("/logic")]
    lengths = [die.box.clearance(ring[(i + 1) % len(ring)].box) for i, die in enumerate(ring)]
    assert len(ring) == 4
    assert lengths == pytest.approx([chiplet.meta["fabric"]["network_levels"]["d2d"]["length_mm"]] * 4)
    hbm = [d for d in package if d.base]
    assert len(hbm) == 4
    assert all(d.box.clearance(ring[d.rank].box) == pytest.approx(
        chiplet.meta["fabric"]["memory"]["hbm"]["route_mm"]) for d in hbm)
    assert all(d.box.y < ring[d.rank].box.y if d.rank < 2 else d.box.y > ring[d.rank].box.y for d in hbm)

    _, package = dies("microbump_3d")
    host = next(d for d in package if d.label == "logic")
    hbm = [d for d in package if d.base]
    assert len(hbm) == 4
    for i, device in enumerate(hbm):
        assert (device.box.width, device.box.height) == pytest.approx((14.2, 11))
        assert device.z == host.z + 1 and host.box.contains(device.box)
        assert all(not (min(device.box.overlap(peer.box)) > 0) for peer in hbm[:i])
        blocks = [box for box, inputs in host.blocks if f"port:{device.label}" in inputs]
        assert all(device.box.contains(box) for box in blocks)
        assert sum(box.area for box in blocks) == pytest.approx(device.box.area)


def test_generated_package_rejects_lateral_device_below_clearance(monkeypatch):
    from dataclasses import replace

    from noblewoods import thermal_stack
    from noblewoods.design import _hardware_config, _load_design_hardware

    hw = _load_design_hardware(_hardware_config(example("chiplets_4x"), EXAMPLES))
    values = {key: value for key, (value, _) in thermal_stack.DEFAULTS.items()}
    place = thermal_stack._lateral_device

    def too_close(host, outline, gap, length, instance, count, *, ring_y=None):
        rect = place(host, outline, gap, length, instance, count, ring_y=ring_y)
        return replace(rect, y=host.y - rect.height - gap / 2) if ring_y == 0 else rect

    monkeypatch.setattr(thermal_stack, "_lateral_device", too_close)
    with pytest.raises(thermal_stack.hs.StackError, match=r"need .* mm clearance"):
        thermal_stack._package_dies(hw, values)


def metrics_missing(result):
    """Step energy inputs the design reports missing, without the grid-loss consequence."""
    return {entry for entry in result["results"]["metric_coverage"]["step_energy"]
            if not entry.startswith("hardware.power_delivery")}


def test_comparison_point_agrees_with_the_design_command(monkeypatch):
    path = EXAMPLES / "microbump_3d.yaml"
    design = packaging_compare._design

    def lower_bound(data):
        next(tier for tier in data["hardware"]["tiers"] if tier["name"] == "hbm")["rates"].update(
            energy_pj_per_bit=0, write_energy_pj_per_bit=0, leakage_w=0,
        )
        return data

    def unpriced_density_design(*args, **kwargs):
        data = design(*args, **kwargs)
        data["hardware"]["thermal"].update(model="w_per_mm2", max_w_per_mm2=0.5)
        return data

    # The default device estimate and declared lane cover the array and DQ separately.
    with monkeypatch.context() as unpriced:
        unpriced.setattr(packaging_compare, "_design", unpriced_density_design)
        row = packaging_compare.evaluate_point(str(path), "decode", "shared")
        direct = evaluate_config(packaging_compare._design(path, "decode", "shared"))
    assert not metrics_missing(direct)
    assert direct["results"]["feasible"] is row["feasible"] is None
    assert row["nominal_tokens_per_s"] == pytest.approx(direct["results"]["tokens_per_s"])
    assert "thermal placement is unavailable" in row["error"]
    assert "links.hbm_attachment" not in row["error"]

    def density_design(*args, **kwargs):
        return lower_bound(unpriced_density_design(*args, **kwargs))

    # With the core priced, an explicit density rule leaves the generated grids without placement.
    with monkeypatch.context() as density:
        density.setattr(packaging_compare, "_design", density_design)
        row = packaging_compare.evaluate_point(str(path), "decode", "shared")
        direct = evaluate_config(packaging_compare._design(path, "decode", "shared"))
    metrics = direct["results"]
    assert direct["constraints"]["thermal"]["model"] == row["thermal_model"] == "w_per_mm2"
    assert metrics["feasible"] is row["feasible"] is None
    assert metrics["metrics_scope"] == row["metrics_scope"] == "nominal counterfactual"
    assert row["nominal_tokens_per_s"] == pytest.approx(metrics["tokens_per_s"])
    assert row["step_time_s"] == pytest.approx(metrics["step_time_s"])
    assert "thermal placement is unavailable" in row["error"]
    shown_rate = packaging_compare._fmt(row["nominal_tokens_per_s"])
    assert f"| {row['label']} | {shown_rate} (nominal, unqualified) | | | {row['error']} |" in packaging_compare.tables(
        {"workload": "test", "clock_note": "", "rows": [row]})

    # Price the hypothetical lower-bound fixture and check its placed grid loss.
    def priced_design(*args, **kwargs):
        data = lower_bound(design(*args, **kwargs))
        data["hardware"]["thermal"]["model"] = "hotspot"
        return data

    monkeypatch.setattr(packaging_compare, "_design", priced_design)
    row = packaging_compare.evaluate_point(str(path), "decode", "shared")
    direct = evaluate_config(priced_design(path, "decode", "shared"))
    assert direct["constraints"]["thermal"]["model"] == "hotspot"
    assert row["feasible"] is direct["results"]["feasible"] is True
    assert any(energy > 0 for name, energy in row["energy_j_per_token_by_component"].items()
               if name.startswith(("grid_loss", "static:grid_loss")))
    assert row["tokens_per_s"] == pytest.approx(direct["results"]["tokens_per_s"])
    assert row["energy_j_per_token"] == pytest.approx(1 / direct["results"]["tokens_per_j"])
    assert sum(row["energy_j_per_token_by_group"].values()) == pytest.approx(row["energy_j_per_token"])
    assert row["bottleneck"]["resource"] and 0 < row["bottleneck"]["share_of_step"] <= 1
    assert row["zero_dram_core"]
    assert any("ESD CDM 30 V" in text for text in row["opt_ins"])
    assert "memory-path coupling (link_miller): derived" in row["opt_ins"]


def test_packaging_cli_reports_nominal_throughput(tmp_path, capsys, monkeypatch):
    import json

    row = {"config": "arm", "label": "Arm", "phase": "decode", "batch": 1, "clock_mode": "shared",
           "feasible": None, "nominal_tokens_per_s": 12.5, "step_time_s": 0.08,
           "error": "missing DRAM energy", "metric_coverage": {"step_energy": ["memory.hbm.energy_pj_per_bit"]}}
    report = {"workload": "test", "clock_note": "", "rows": [row]}
    monkeypatch.setattr(packaging_compare, "compare", lambda *args: report)
    output = tmp_path / "comparison.json"
    assert packaging_compare.main(["--json-out", str(output)]) == 0
    assert "| Arm | 12.5 (nominal, unqualified) | | | missing DRAM energy |" in capsys.readouterr().out
    assert json.loads(output.read_text())["rows"] == [row]
    row["nominal_tokens_per_s"] = None
    assert packaging_compare.main([]) == 1
    row["feasible"] = False
    assert packaging_compare.main([]) == 1


def test_declared_memory_lane_must_close_at_the_device_pin_rate():
    # 8 mm of RDL cannot carry 8 Gb/s at 45 nm: the attachment refuses rather than delivering a slower lane.
    with pytest.raises(ValueError, match=r"derived interposer_25d lane closes at .* over 8 mm"):
        hardware("interposer_25d", **{"tiers": [*example("interposer_25d")["hardware"]["tiers"][:2],
                                                 {**example("interposer_25d")["hardware"]["tiers"][2], "length_mm": 8}]})


def test_package_link_budget_hand_estimate_and_regime():
    from noblewoods.derivations import package_links

    data = package_links.build()
    kinds = {row["kind"] for row in data["links"]}
    assert kinds == {"interposer_25d", "hybrid_bond_3d", "microbump_3d"}
    for row in data["links"]:
        # C assembled by hand from the technology's inputs matches the model's channel builder, and a C V^2 / 2 per
        # bit matches its wire term. (ngspice, in --spice, is the independent check of the circuit.)
        assert row["hand_c_channel_ff"] == pytest.approx(row["c_channel_ff"], rel=1e-6)
        assert row["hand_wire_pj_per_bit"] == pytest.approx(row["model_wire_pj_per_bit"], rel=1e-6)
        assert row["energy_pj_per_bit"] > row["energy_pj_per_bit_without_esd"]
        assert row["lane_rate_gbps"] <= row["max_lane_rate_gbps"]
    interposer = next(row for row in data["links"] if row["kind"] == "interposer_25d" and row["geom"]["length_mm"] == 4)
    regime = interposer["regime"]
    assert regime["distributed_rc_ps"] == pytest.approx(0.38 * (1.678e-8 * 1e6 / (2 * 1)) * 0.15118389e-15 * 4000 ** 2 * 1e12, rel=1e-3)
    # At the regime limit the distributed delay is a tenth of the bit time.
    limit = regime["length_mm_at_limit"] * 1e3
    assert 0.38 * (1.678e-8 * 1e6 / (2 * 1)) * 0.15118389e-15 * limit ** 2 * 1e12 == pytest.approx(0.1 * 125, rel=1e-3)
    assert interposer["hand_capacitance_ff"]["RDL"] == pytest.approx(0.15118389 * 4000)
    assert interposer["regime"]["length_mm_at_limit"] < interposer["closing_length_mm"] < 8
    text = package_links.tables(data)
    assert "Escape:" in text and "bump field" in text


def test_single_declaration_extending_a_derived_base_keeps_its_inherited_settings(monkeypatch):
    from noblewoods.design_attachments import compile_attachments

    monkeypatch.setitem(catalog()["attachments"]["hybrid_sram_short"], "derive",
                        {"kind": "hybrid_bond_3d", "clock_ghz": 0.5})
    records = compile_attachments({"bond": {"extends": "hybrid_sram_short", "data_fraction": "pdn",
                                            "pitch_um": 9,
                                            "derive": {"esd": {"model": "cdm", "target_v": 5}}, "source": "test"}},
                                  td.SILICON_TECH)
    assert records["bond"]["derive"]["clock_ghz"] == pytest.approx(0.5)
    assert "clock_ghz" in records["bond"]["assumptions"]["derive"]


def test_changing_the_link_kind_needs_an_asserted_memory_compatibility():
    config = example("microbump_3d")
    config["hardware"]["attachments"]["hbm_bump"].pop("compatible_memory")
    with pytest.raises(ValueError, match="compatible_memory: changing hbm_interposer's kind"):
        inspect_config(config)
    config = example("microbump_3d")
    config["hardware"]["attachments"]["hbm_bump"]["compatible_memory"]["technologies"] = ["hbm3e_12high"]
    with pytest.raises(ValueError, match="hbm4_declared cannot use hbm_bump"):
        inspect_config(config)


def test_floorplan_generator_sees_declared_attachments():
    from noblewoods.design import _hardware_config
    from noblewoods.floorplan_export import generate_floorplan

    raw = _hardware_config(example("interposer_25d"), EXAMPLES)
    depths = {"logic": {f"phy/hbm/{index}": {"depth_mm": 1.2, "source": "test: bump field depth"} for index in range(4)}}
    with pytest.raises(ValueError, match=r"package.devices.hbm/1: generator found no stack rail"):
        generate_floorplan(raw, depths)
    hbm = next(tier for tier in raw["tiers"] if tier["name"] == "hbm")
    hbm["instances"] = 1
    plan, compiled, _ = generate_floorplan(raw, depths)
    assert compiled["attachments"]["hbm_rdl"]["extends"] == "hbm_interposer" and plan["dies"]


def test_packaging_compare_resolves_hardware_paths_and_refuses_malformed_inputs(tmp_path, capsys):
    import yaml

    original = example("interposer_25d")
    hardware = tmp_path / "hardware.yaml"
    hardware.write_text(yaml.safe_dump(original["hardware"]))
    design = tmp_path / "attached.yaml"
    design.write_text(yaml.safe_dump({**original, "hardware": "./hardware.yaml"}))
    for clock in ("shared", "independent"):
        assert packaging_compare._design(design, "decode", clock)["hardware"]["clock_domains"]["mode"] == clock
    design.write_text(yaml.safe_dump({"hardware": "./hardware.yaml"}))
    assert packaging_compare.main([str(design), "--phase", "decode", "--clock", "shared"]) == 2
    assert "workload must be a mapping" in capsys.readouterr().out


def test_packaging_compare_preserves_catalog_floorplan_provenance():
    from noblewoods.design import _hardware_config

    path = Path("examples/design/wafer_decode.yaml").resolve()
    for clock in ("shared", "independent"):
        design = packaging_compare._design(path, "decode", clock)
        hardware = _hardware_config(design, path.parent)
        assert hardware["clock_domains"]["mode"] == clock
        assert hardware["_catalog_floorplan_lengths"]


def test_console_names_the_derived_package_network(capsys):
    from noblewoods.cli import _print_package_network

    fabric = hardware("chiplets_4x")["fabric"]
    _print_package_network(fabric)
    out = capsys.readouterr().out
    assert "derived channel (silicon.links)" in out and "endpoint derived" in out
    assert "Derived interposer_25d channel, ESD CDM 30 V" in out


def test_unused_attachment_does_not_remove_catalog_outline_limit():
    config_dir = EXAMPLES.parent / "packaging_synthesis"
    config = _read_mapping(config_dir / "interposer_25d.yaml")
    hbm = config["hardware"]["tiers"][-1]
    hbm["attachment"] = "hbm_interposer"
    inspected = inspect_config(config, config_dir=config_dir)
    assert "hbm_rdl" in inspected["fabric"]["attachments"]
    assert inspected["fabric"]["memory"]["hbm"]["area_mm2"] == pytest.approx(563.2)
    lane = inspected["fabric"]["link_circuits"]["hbm_attachment"]["routed_lane"]
    assert lane["bump_pitch_um"] == 65 and lane["installed_lane_gbps"] == 8
    assert "Conditional microbump budget" in lane["source"]

    hbm["instances"] = 16
    with pytest.raises(ValueError, match=r"interposer needs at least 3092\.8 mm².*reference interposer budget is 3000 mm²"):
        inspect_config(config, config_dir=config_dir)


def test_declared_edge_reserves_all_installed_conductors_at_partial_payload():
    resources = {"logic": {"edge_ports": []}}
    medium = {"geometry": "edge", "declared": True, "gbps_per_mm": 32, "gbps_per_lane": 4}
    # Three differential pairs at a reference payload of 8 Gb/s per pair,
    # carrying 2 GB/s total. Four pairs fit in 1 mm of shoreline.
    reservation = _port_geometry(resources, medium, "logic", 2e9, 1, "port", lanes=6)
    assert reservation["edge_mm_per_host"] == pytest.approx(0.75)


def test_comparison_isolates_malformed_custom_configuration(tmp_path):
    path = tmp_path / "malformed.yaml"
    path.write_text("hardware: 42\nworkload: {}\n")
    row = packaging_compare.evaluate_point(path, "decode", "shared")
    assert row["feasible"] is False
    assert "hardware" in row["error"] and "mapping" in row["error"]
    assert row["schedule"] == {"status": "invalid_input"}


def test_declared_pitch_requires_matching_escape_characterization():
    with pytest.raises(ValueError, match=r"derive: microbump pitch 100"):
        hardware("interposer_25d", **{"attachments.hbm_rdl.derive.bump_pitch_um": 100})
    nominal = characterize_link("short", td.SILICON_TECH, "interposer_25d", lanes=1, length_mm=1,
                                clock_ghz=1, bump_pitch_um=50)
    wider = characterize_link("short", td.SILICON_TECH, "interposer_25d", lanes=1, length_mm=1,
                              clock_ghz=1, bump_pitch_um=55)
    assert nominal.lane_area_um2 != wider.lane_area_um2
    assert nominal.energy_pj_per_bit != wider.energy_pj_per_bit
    for pitch in (65, 73):
        with pytest.raises(ValueError, match=rf"microbump pitch {pitch:g}.*outside the model's range"):
            characterize_link("short", td.SILICON_TECH, "interposer_25d", lanes=1, length_mm=1,
                              clock_ghz=1, bump_pitch_um=pitch)


def test_declared_fixed_dq_counts_pads_and_respects_port_clock():
    # A 16 GHz port clock in its own domain has no synchronizer depth that meets the MTBF target,
    # so the pad and lane counts are checked with the port on the logic clock.
    with pytest.raises(ValueError, match=r"transfer_clock_ghz: synchronizer: no depth up to 8"):
        hardware("microbump_3d", **{"attachments.hbm_bump.derive.clock_ghz": 16})
    inspected = hardware("microbump_3d", **{"clock_domains.mode": "shared",
                                            "attachments.hbm_bump.derive.clock_ghz": 16})
    attachment = inspected["fabric"]["attachments"]["hbm_bump"]
    link = inspected["links"]["hbm_attachment"]
    per_stack = inspected["fabric"]["memory"]["hbm"]["pad_area_mm2_per_stack"]
    assert link["lanes"] == 8192
    assert link["lane_rate_gbps"] == 8
    assert per_stack == pytest.approx(2048 * (50 / 1000)**2 / attachment["data_fraction"])
    with pytest.raises(ValueError, match="each of 8192 physical lanes"):
        hardware("microbump_3d", **{"attachments.hbm_bump.derive.clock_ghz": 4})
    with pytest.raises(ValueError, match=r"gbps_per_lane: reference circuit closes at 8 Gb/s"):
        hardware("microbump_3d", **{"attachments.hbm_bump.gbps_per_lane": 16})


def test_memory_attachment_checks_kind_as_well_as_base():
    config = _read_mapping(EXAMPLES.parent / "packaging_synthesis" / "microbump_3d.yaml")
    config["hardware"]["tiers"][-1]["technology"] = "hbm3e_12high"
    with pytest.raises(ValueError, match=r"hardware.tiers.hbm.attachment: .*cannot use.*microbump_3d"):
        inspect_config(config)


def test_declared_carrier_rate_cannot_exceed_requested_payload():
    from noblewoods.fabric import _link, _port_rate

    inspected = hardware("hybrid_bond_3d")
    medium = {**inspected["fabric"]["attachments"]["sram_bond"], "declared": True}
    result = _link(medium, _port_rate(64, 0.25), 0, 64, technology=td.SILICON_TECH)
    assert result["lane_rate_gbps"] / result["wires_per_bit"] == pytest.approx(0.25)


def test_collective_endpoint_requires_supported_add_and_sram_energy(design_case_hw):
    from dataclasses import replace

    hw, endpoint = design_case_hw
    with pytest.raises(ValueError, match="no installed vector unit states an add rate and energy for fp32"):
        vector_add(hw, "fp32")
    memory = [replace(level, energy_pj_per_bit=None, write_energy_pj_per_bit=None)
              if level.name == endpoint.buffer_tier else level for level in hw.memory]
    with pytest.raises(ValueError, match=r"network_endpoint.buffer_tier: shared SRAM needs a read energy cost"):
        effective_endpoint(replace(hw, memory=memory), endpoint)


def test_package_link_budget_uses_the_named_carrier_attachment(monkeypatch, tmp_path):
    import yaml

    from noblewoods.derivations import package_links

    config = example("hybrid_bond_3d")
    attachments = config["hardware"]["attachments"]
    attachments["alternate_bond"] = copy.deepcopy(attachments["sram_bond"])
    attachments["alternate_bond"]["derive"]["clock_ghz"] = 0.75
    config["hardware"]["carrier_link"]["attachment"] = "alternate_bond"
    path = tmp_path / "hybrid_bond_3d.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(packaging_compare, "example_paths", lambda directory: [path])
    bond = next(row for row in package_links.package_links() if row["kind"] == "hybrid_bond_3d")
    assert bond["geom"]["clock_ghz"] == 0.75
    assert bond["technology"] == td.SILICON_TECH


def test_package_link_budget_reads_derived_uplink_operating_point(monkeypatch, tmp_path):
    import yaml

    from noblewoods.derivations import package_links

    config = example("chiplets_4x")
    network = config["hardware"]["system"]["network_levels"][0]
    network.update(topology="fat_tree", links_per_chip=1)
    network["switch"] = {"radix": 4, "forwarding_gbps": 256, "latency_ns": 1,
                         "energy_pj_per_bit": 1, "idle_w": 1, "buffer_bytes": 4096,
                         "source": "Switch declaration for route inventory test."}
    network["fat_tree"] = {"leaf_group_size": 2, "uplinks_per_leaf": 1,
                           "length_mm": 1, "lane_gbps": 4}
    path = tmp_path / "chiplets_4x.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(packaging_compare, "example_paths", lambda directory: [path])
    roles = {row["role"]: row for row in package_links.package_links()}
    assert roles["network level d2d access"]["geom"]["clock_ghz"] == 8
    assert roles["network level d2d uplink"]["geom"]["length_mm"] == 1
    assert roles["network level d2d uplink"]["geom"]["clock_ghz"] == 4
