"""Physical constraints and normal user entry points for technology-backed systems."""
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import pytest

from noblewoods.cli import main
from noblewoods.design import _hardware, inspect_config
from noblewoods.evaluate import Report
from noblewoods.fabric import compile_fabric, override_fabric
from noblewoods.presets import preset_path
from noblewoods.run import compose_patches, load_hw
from noblewoods.spec import load_yaml

@pytest.mark.parametrize("preset", ["fabric_hbm_in_package", "fabric_speculative"])
@pytest.mark.parametrize("direction", ["read", "write"])
def test_matching_hbm_route_charges_one_directional_burst(preset, direction):
    from noblewoods.dram_timing import memory_access_directions
    from noblewoods.evaluate import _link_access_energy_pj
    from noblewoods.mappers.base import LevelTraffic, link_path, serial_sector_bytes

    hw = load_hw(preset)
    level = next(tier for tier in hw.memory if tier.name == "hbm")
    attachment = link_path(level)[0]
    assert attachment == "hbm_attachment"
    price = hw.meta["fabric"]["memory"]["hbm"]["dram_energy"]["dq_energy"][direction]
    # The HBM3 coupon prices a full BL8 transfer on one 64-bit channel.
    burst_bits = 8 * 64
    burst_bytes = burst_bits // 8
    traffic = LevelTraffic(**{f"{direction}_bytes": burst_bytes})
    (useful, dq), = memory_access_directions(level, (traffic,), for_energy=True)
    assert getattr(dq, f"{direction}_bytes") == dq.bytes == burst_bytes
    payload = serial_sector_bytes(hw, level, attachment, useful)
    charged_pj, missing = _link_access_energy_pj(hw.link(attachment), level, 0, payload, dq)

    assert missing == ()
    expected_j = burst_bits * price["nominal_pj_per_useful_bit"] * 1e-12
    assert expected_j > 0
    assert charged_pj is not None
    assert charged_pj * 1e-12 == pytest.approx(expected_j, rel=1e-10, abs=0)


@pytest.mark.parametrize("preset, example", [
    ("fabric_hbm_in_package", "package_scaleup_decode"),
    ("fabric_speculative", "fabric_speculative_decode"),
])
def test_matching_hbm_route_reports_directional_coupon(preset, example, tmp_path, capsys, monkeypatch):
    config = tmp_path / "design.yaml"
    config.write_text(f"hardware: {preset}\n")
    output = tmp_path / "inspect.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out

    memory = json.loads(output.read_text())["fabric"]["memory"]["hbm"]
    energy = memory["dram_energy"]
    capture = energy["clocked_hbm_characterization"]
    reference_energy = load_hw("fabric_hbm").meta["fabric"]["memory"]["hbm"]["dram_energy"]
    reference = reference_energy["clocked_hbm_characterization"]
    assert {field: value for field, value in capture.items() if field != "scope"} == {
        field: value for field, value in reference.items() if field != "scope"
    }
    assert energy["status"] == "estimated defaults"
    assert energy["read_pj_per_dq_bit"] > 0 and energy["write_pj_per_dq_bit"] > 0
    assert energy.get("dq_attachment_pj_per_bit") is None
    prices = energy["dq_energy"]
    assert prices == reference_energy["dq_energy"]
    for direction in ("read", "write"):
        observation = capture[direction]
        work = observation["coupon_work_pj_per_delivered_dq_bit"]["active_minus_held_total"]
        price = prices[direction]
        assert price["source"] == observation["source"]
        assert price["useful_bits_per_channel_burst"] == 8 * 64
        assert price["nominal_pj_per_useful_bit"] > 0
        assert f"DQ {direction} {price['fixed_pj_per_bit']:.6g} pJ/bit fixed" in console
        assert f"Clocked HBM coupon {direction} at 25 °C | 69 valid latch samples." in console
        assert f"{work:.12g} pJ per delivered DQ bit above held | 15 DQ transitions in 24 delivered bits." in console
    assert console.count("69 receiving bump mask checks passed") == 2

    declaration = load_yaml(preset_path(preset))
    declaration["asserted"] = {"links.hbm_attachment.energy_pj_per_bit": {
        "scope": "links.hbm_attachment", "source": "Competing scalar price for validation.", "value": "1pJ/bit",
    }}
    with pytest.raises(ValueError, match="attachment already has a DQ energy price"):
        load_hw(declaration)
    del declaration["asserted"]
    hbm_tier = next(tier for tier in declaration["tiers"] if tier["name"] == "hbm")
    hbm_tier["length_mm"] = 3.5
    with pytest.raises(ValueError, match=r"clocked_hbm_characterization\.attachment: characterize"):
        load_hw(declaration)

    reports = []
    serialize_report = Report.to_dict

    def record_report(report):
        # Capture the charged component before incomplete totals are withheld in JSON.
        reports.append(report)
        return serialize_report(report)

    monkeypatch.setattr(Report, "to_dict", record_report)
    design = Path(__file__).resolve().parents[1] / "examples" / "design" / f"{example}.yaml"
    assert main(["design", str(design), "--detail", "--json-out", str(output)]) == 0
    evaluated = json.loads(output.read_text())
    assert evaluated["hardware"]["memory"]["hbm"]["dram_energy"]["dq_energy"] == prices
    console = capsys.readouterr().out
    # Host PHY, array budgets and the ready client bridge are charged at labeled estimates, not left open.
    charged = {"links.hbm_attachment.analog_phy_endpoint", "memory.hbm.device_array_timing"}
    if preset == "fabric_speculative":
        charged.add("links.fabric_between.mac_client_dma_and_intake")
    missing = evaluated["constraints"]["memory_completion"]["missing"]
    assert not charged & set(missing)
    assert evaluated["hardware"]["unpublished_inputs"]["memory.hbm.device_array_timing"]["status"] == "estimated"
    assert "Default assumption controller_interfaces.hbm3.host_phy.capture_ck = 3 CK" in console
    if missing:
        assert "    Missing: " + ", ".join(missing) in console.splitlines()
    assert reports
    assert any(op.bytes_by_level.get("hbm", 0) > 0
               and op.energy_by_component.get("link:hbm_attachment", 0) > 0
               for op in reports[-1].ops)


def test_link_substitution_replaces_inherited_endpoint_characterization():
    def circuit(hardware):
        return load_hw(hardware).meta["fabric"]["link_circuits"]["fabric_between"]

    reference = circuit("fabric_hbm")["characterized_inputs"]
    same_attachment = {"extends": "fabric_hbm", "system": {
        "between": {"attachment": "scaleup_board_40g_kr4"},
    }}
    assert circuit(same_attachment)["characterized_inputs"] == reference

    between = {
        "attachment": "scaleup_optical", "lanes": 4, "lane_gbps": 100,
        "links_per_chip": 1, "topology": "fully_connected", "length_mm": 100000,
    }
    substituted = {"extends": "fabric_hbm", "system": {"packages": 2, "between": between}}
    optical = circuit(substituted)["ethernet"]
    assert not reference.keys() & optical.get("characterized_inputs", {}).keys()
    between["endpoint_characterization"] = {}
    assert circuit(substituted)["ethernet"] == optical

    observation = {"system": {"between": {"endpoint_characterization": {
        "actual_endpoint_latency_ns": reference["actual_endpoint_latency_ns"],
    }}}}
    replacement = {"system": substituted["system"]}
    for patches in ([observation, replacement], compose_patches(observation, replacement)):
        compiled = load_hw("fabric_hbm", patch=patches).meta["fabric"]["link_circuits"]["fabric_between"]
        assert compiled["ethernet"] == optical

    between["endpoint_characterization"] = {
        "actual_endpoint_latency_ns": reference["actual_endpoint_latency_ns"],
    }
    with pytest.raises(ValueError, match=r"endpoint_characterization\.actual_endpoint_latency_ns\.basis"):
        circuit(substituted)


def test_lr4_case6_uses_single_mode_and_rejects_unscoped_evidence():
    from noblewoods.cli import _print_link_circuits
    from noblewoods.ethernet import peer_bundle_ports

    case = Path(__file__).resolve().parents[1] / "examples/design/optical/scaleup_decode.yaml"
    hardware = load_yaml(case)["hardware"]
    circuits = load_hw(hardware).meta["fabric"]["link_circuits"]
    ethernet = circuits["fabric_between"]["ethernet"]
    assert ethernet["phy"] == "40GBASE-LR4"
    assert ethernet["fiber_type"] == "single_mode"
    assert ethernet["fiber_length_mm"] == 100000
    assert ethernet["lanes_per_direction"] == 4
    assert ethernet["strands_per_port"] == 2
    assert ethernet["nominal_wavelengths_nm"] == [1271, 1291, 1311, 1331]
    assert ethernet["signaling_gbaud_per_lane"] == 10.3125
    assert ethernet["modulation"] == "NRZ"
    assert ethernet["fec"] == "disabled"
    assert ethernet["optical_line_gbps_per_direction"] == pytest.approx(41.25)
    assert ethernet["mac_gbps_per_direction"] == pytest.approx(40)
    assert ethernet["client_gbps_per_direction"] == pytest.approx(40 * 1500 / 1538)
    assert ethernet["channel_insertion_loss_budget_db"] == pytest.approx(2.047)
    assert ethernet["normative_delay_limits_ns"] == pytest.approx({
        "mac_rs_mac_control": 409.6, "pcs": 281.6, "pma": 102.4, "pmd_with_reference_fiber": 25.6,
    })
    assert ethernet["one_way_service_budget_ns"] == pytest.approx(819.2 + 98000 * 1.4676 / 299.792458)
    assert peer_bundle_ports(ethernet["phy"], "fully_connected", 4, 3) == 2
    for field in ("actual_endpoint_latency_ns", "energy_pj_per_bit", "leakage_w_per_lane", "on_die_intake_bytes_per_s"):
        assert ethernet["unresolved"][field] is None
    assert "characterized_inputs" not in ethernet

    console = io.StringIO()
    _print_link_circuits(circuits, file=console)
    assert "1271, 1291, 1311, 1331 nm" in console.getvalue()
    assert "10.3125 GBd NRZ | 64B/66B | FEC disabled" in console.getvalue()

    between = hardware["system"]["between"]
    between["fiber_type"] = "multimode"
    with pytest.raises(ValueError, match=r"fiber_type:.*requires single_mode"):
        load_hw(hardware)
    between["fiber_type"] = "single_mode"
    between["lane_gbps"] = 8
    with pytest.raises(ValueError, match=r"40GBASE-LR4 requires 4 lanes at 10 Gb/s"):
        load_hw(hardware)
    between["lane_gbps"] = 10
    between["endpoint_characterization"] = {"leakage_w_per_lane": {"basis": "complete_phy_idle"}}
    with pytest.raises(ValueError, match=r"leakage_w_per_lane: expected value, source and scope"):
        load_hw(hardware)
    between["endpoint_characterization"] = {
        "leakage_w_per_lane": {"value": 0.02, "source": "test fixture", "scope": "KR4 paired analog idle",
                              "basis": "paired_analog_idle"},
    }
    with pytest.raises(ValueError, match=r"leakage_w_per_lane\.basis: 40GBASE-LR4 requires complete_phy_idle"):
        load_hw(hardware)
    del between["endpoint_characterization"]["leakage_w_per_lane"]["basis"]
    with pytest.raises(ValueError, match=r"leakage_w_per_lane\.basis: 40GBASE-LR4 requires complete_phy_idle"):
        load_hw(hardware)


class TestFabricDesign(unittest.TestCase):
    def setUp(self):
        self.reference = load_yaml(preset_path("fabric_hbm"))

    def test_hbm_measurements_follow_their_inherited_attachment(self):
        fields = ("dq_transition_characterization", "clocked_hbm_characterization")
        reference = next(tier for tier in self.reference["tiers"] if tier["name"] == "hbm")
        unchanged = _hardware({"extends": "fabric_hbm", "system": {"packages": 2}}, Path.cwd())
        unchanged_hbm = next(tier for tier in unchanged["tiers"] if tier["name"] == "hbm")
        for field in fields:
            self.assertEqual(unchanged_hbm[field], reference[field])

        restated = _hardware({"extends": "fabric_hbm", "tiers": [{"name": "hbm", "length_mm": 4}]}, Path.cwd())
        restated_hbm = next(tier for tier in restated["tiers"] if tier["name"] == "hbm")
        for field in fields:
            self.assertEqual(restated_hbm[field], reference[field])

        recipe = Path("examples/serving/mixtral_experts.yaml")
        actual = _hardware(load_yaml(recipe)["hardware"], recipe.parent)
        actual_hbm = next(tier for tier in actual["tiers"] if tier["name"] == "hbm")
        self.assertEqual(actual_hbm["technology"], "hbm3_jedec")
        self.assertFalse(actual_hbm.keys() & fields)

        replacement = {"name": "hbm", "technology": "hbm3_jedec"}
        patch = {"extends": "fabric_hbm", "tiers": [replacement]}
        changed = _hardware(patch, Path.cwd())
        changed_hbm = next(tier for tier in changed["tiers"] if tier["name"] == "hbm")
        self.assertEqual(changed_hbm["technology"], "hbm3_jedec")
        self.assertFalse(changed_hbm.keys() & fields)

        for field in fields:
            replacement[field] = reference[field]
            with self.assertRaisesRegex(ValueError, rf"\.{field}\.attachment: characterize the installed host"):
                compile_fabric(_hardware(patch, Path.cwd()))
            replacement[field] = {"attachment": {**reference[field]["attachment"], "stack": "hbm3_jedec"}}
            explicit = next(tier for tier in _hardware(patch, Path.cwd())["tiers"] if tier["name"] == "hbm")
            self.assertEqual(explicit[field], replacement[field])
            del replacement[field]

        override = {"tiers.hbm.technology": "hbm3_8high"}
        changed_hbm = next(tier for tier in override_fabric(self.reference, override)["tiers"] if tier["name"] == "hbm")
        self.assertFalse(changed_hbm.keys() & fields)
        for field in fields:
            prefix = f"tiers.hbm.{field}"
            with self.assertRaisesRegex(ValueError, "replace the whole attachment measurement record"):
                override_fabric(self.reference, {**override, f"{prefix}.attachment.stack": "hbm3_8high"})
            with self.assertRaisesRegex(ValueError, rf"\.{field}\.attachment: characterize the installed host"):
                compile_fabric(override_fabric(self.reference, {**override, prefix: reference[field]}))
            bad_rc = {**reference[field]["route_rc"], "resistance_ohm": reference[field]["route_rc"]["resistance_ohm"] * 2}
            with self.assertRaisesRegex(ValueError, rf"\.{field}\.route_rc\.resistance_ohm: characterize"):
                compile_fabric(override_fabric(self.reference, {prefix: {**reference[field], "route_rc": bad_rc}}))

    def test_whole_tier_override_validates_authored_hbm_measurements(self):
        from noblewoods.evaluate import apply_fabric_overrides

        fields = ("dq_transition_characterization", "clocked_hbm_characterization")
        tiers = deepcopy(self.reference["tiers"])
        hbm = next(tier for tier in tiers if tier["name"] == "hbm")
        override = override_fabric(self.reference, {"tiers": json.dumps(tiers)})
        energy = compile_fabric(override).meta["fabric"]["memory"]["hbm"]["dram_energy"]
        for field in fields:
            self.assertIn(field, energy)

        hbm["technology"] = "hbm3_8high"
        coupons = {field: hbm.pop(field) for field in fields}
        override = override_fabric(self.reference, {"tiers": tiers})
        energy = compile_fabric(override).meta["fabric"]["memory"]["hbm"]["dram_energy"]
        self.assertFalse(energy.keys() & fields)

        for field, coupon in coupons.items():
            with self.subTest(field=field):
                hbm[field] = coupon
                with self.assertRaisesRegex(ValueError, rf"\.{field}\.attachment: characterize the installed host"):
                    compile_fabric(override_fabric(self.reference, {"tiers": tiers}))
                self.assertEqual(hbm.pop(field), coupon)

        hbm.update(coupons, technology="hbm3_12high")
        hbm["rates"] = {"capacity": "24GiB", "bandwidth": "716.8GB/s", "data_io_bits": 1024,
                        "device_io_bits": 1024, "lane_rate_gbps": 5.6, "area_mm2": 100, "io_included": False,
                        "assertion": "Test uses the reference 1024-bit HBM interface."}
        rate_edits = {"tiers.hbm.rates.bandwidth": "640GB/s", "tiers.hbm.rates.lane_rate_gbps": 5.0}
        for edits in ({"tiers": tiers, **rate_edits}, {**rate_edits, "tiers": tiers}):
            with self.subTest(order=tuple(edits)):
                result = override_fabric(self.reference, edits)
                resolved = next(tier for tier in result["tiers"] if tier["name"] == "hbm")
                self.assertEqual(resolved["rates"]["bandwidth"], "640GB/s")
                self.assertEqual(resolved["rates"]["lane_rate_gbps"], 5.0)
                self.assertEqual(resolved["rates"]["evidence"]["lane_rate_gbps"]["kind"], "asserted")
                for field in fields:
                    self.assertEqual(resolved[field], coupons[field])
                with self.assertRaisesRegex(ValueError, r"\.dq_transition_characterization\.attachment: characterize"):
                    compile_fabric(result)
                cli_edits = {**edits, "tiers": json.dumps(tiers)}
                with self.assertRaisesRegex(ValueError, r"\.dq_transition_characterization\.attachment: characterize"):
                    apply_fabric_overrides(self.reference, cli_edits)

    def test_catalog_uses_one_bandwidth_per_hbm_device(self):
        h = load_hw("fabric_hbm")
        hbm = next(tier for tier in h.memory if tier.name == "hbm")
        self.assertEqual(hbm.capacity_bytes, 2 * 24 * 2**30)
        self.assertEqual(hbm.bandwidth_bytes_per_s, 2 * 716.8e9)
        from noblewoods.dram_timing import dram_bandwidth

        device = dram_bandwidth(hbm)["effective_bytes_per_s"]
        report = h.meta["fabric"]["memory"]["hbm"]["bandwidth"]
        self.assertEqual(report["device_stream_bytes_per_s"], device)
        self.assertLessEqual(report["effective_weight_bytes_per_s"], device)
        with self.assertRaisesRegex(ValueError, "unknown fabric input"):
            override_fabric(self.reference, {"tiers.hbm.bandwidth": "10TB/s"})

    def test_core_refresh_power_matches_command_cadence(self):
        from test_dram_energy_paths import _compile_hbm_circuit, _reference_dram_circuit

        # The preset's clocked coupon already prices DQ, so the synthetic circuit covers the array rails only.
        circuit = {key: value for key, value in _reference_dram_circuit().items() if key != "dq"}
        nominal = _compile_hbm_circuit(circuit)
        changed = _compile_hbm_circuit(circuit, refresh_multiplier=2)
        base_tier = next(tier for tier in nominal.memory if tier.name == "hbm")
        changed_tier = next(tier for tier in changed.memory if tier.name == "hbm")
        summary = nominal.meta["fabric"]["memory"]["hbm"]["dram_energy"]
        instances = base_tier.dram_timing["instances"]
        self.assertAlmostEqual(changed_tier.leakage_w - base_tier.leakage_w,
                               instances * summary["refresh_w_per_instance"])
        self.assertEqual(changed_tier.energy_pj_per_bit, base_tier.energy_pj_per_bit)
        self.assertFalse(base_tier.io_included)

    def test_malformed_route_length_is_not_replaced_by_the_default(self):
        for length in (None, True, "4"):
            with self.subTest(length=length):
                self.reference["tiers"][-1]["length_mm"] = length
                with self.assertRaisesRegex(ValueError, r"hardware\.tiers\.hbm\.length_mm"):
                    compile_fabric(self.reference)

    def test_malformed_timing_override_fails_before_resolving_defaults(self):
        for override in (False, {"timings_ns": None}, {"timings_ns": [20]}):
            with self.subTest(override=override):
                self.reference["tiers"][-1]["dram_timing_overrides"] = override
                with self.assertRaisesRegex(ValueError, r"dram_timing_overrides.*a mapping"):
                    compile_fabric(self.reference)

    def test_edge_overlap_and_area_have_independent_errors(self):
        with self.assertRaisesRegex(ValueError, "edge.*only"):
            compile_fabric(override_fabric(self.reference, {"tiers.hbm.instances": 12}))
        with self.assertRaisesRegex(ValueError, "interposer needs"):
            compile_fabric(override_fabric(self.reference, {"tiers.hbm.instances": 20}))
        stack = load_yaml(preset_path("fabric_direct_dram"))
        with self.assertRaisesRegex(ValueError, "overlap.*only"):
            compile_fabric(override_fabric(stack, {"dies.logic.area_mm2": 799}))
        with self.assertRaisesRegex(ValueError, "SRAM consumes more area"):
            compile_fabric(override_fabric(self.reference, {"tiers.sram.size": "64MiB", "dies.logic.area_mm2": 600}))

    def test_dram_stack_and_hbm_mixture_needs_documented_assembly(self):
        direct = load_yaml(preset_path("fabric_direct_dram"))
        direct["tiers"].append(self.reference["tiers"][-1])
        with self.assertRaisesRegex(ValueError, "both separate direct-bonded DRAM and HBM"):
            compile_fabric(direct)

    def test_unrouted_io_carrier_is_not_local_memory(self):
        self.reference["dies"].append({"name": "carrier", "role": "io", "node": "freepdk45", "area_mm2": 500})
        self.reference["tiers"][1]["host"] = "carrier"
        with self.assertRaisesRegex(ValueError, "separate I/O carrier needs an explicit route"):
            compile_fabric(self.reference)

    def test_disconnected_logic_dies_cannot_pool_area(self):
        self.reference["dies"].append({"name": "extra", "role": "logic", "node": "freepdk45", "area_mm2": 200})
        with self.assertRaisesRegex(ValueError, "disconnected logic dies"):
            compile_fabric(self.reference)

    def test_one_bank_reports_intake_even_with_six_hbm_stacks(self):
        h = load_hw("fabric_hbm", {"logic.array_count": 1, "tiers.hbm.instances": 6}, patch={"clock_domains": {"mode": "shared"}})
        hbm = h.meta["fabric"]["memory"]["hbm"]["bandwidth"]
        self.assertTrue(hbm["supply_exceeds_weight_ports"])
        self.assertEqual(hbm["binding"], "weight register intake")
        matrix = h.unit("mxu")
        weight_row_bytes = matrix.systolic_columns_by_format["int8"]
        self.assertAlmostEqual(hbm["effective_weight_bytes_per_s"], weight_row_bytes * matrix.freq_ghz * 1e9)
        self.assertEqual(h.links["hbm_attachment"].lanes, 6 * 1024)

    def test_vector_bank_uses_extracted_geometry_and_retirement_rate(self):
        from noblewoods.backends.openroad_vector import vector_bank

        record, source = vector_bank(1, 1)
        hw = load_hw("fabric_hbm", {"logic.array_count": 2, "logic.vector_lanes": 1,
                                    "logic.vector_dividers": 1})
        bank = hw.meta["fabric"]["logic"]["vector"]
        vector = next(unit for unit in hw.compute if unit.vector_instructions)
        self.assertEqual(vector.freq_ghz, hw.unit("mxu").freq_ghz)
        matrix = hw.meta["fabric"]["logic"]["matrix"]
        limit = min(mesh["fmax_ghz"] for mesh in matrix["meshes"].values())
        self.assertEqual(bank["clock_ghz"], min(limit, 1000 / record["certified_period_ps"]))
        self.assertEqual(bank["installed_area_mm2"], 2 * record["core_area_um2"] / 1e6)
        self.assertEqual(vector.leakage_w, 2 * record["leakage_w"])
        self.assertEqual(vector.clock_pj_per_cycle, 0)
        self.assertAlmostEqual(hw.meta["compute_powered_idle_w"][vector.name],
                               2 * vector.freq_ghz / 1000 * record["idle_pj_per_cycle"])
        self.assertAlmostEqual(hw.meta["compute_powered_idle_internal_fraction"][vector.name],
                               record["idle_internal_pj_per_cycle"] / record["idle_pj_per_cycle"])
        self.assertEqual(bank["source"], source)
        for op, entry in record["instructions"].items():
            self.assertEqual(vector.vector_rates[op], 1 / entry["issue_cycles"])
            self.assertEqual(vector.vector_instructions[op], entry["result_latency_cycles"])
            self.assertEqual(vector.energy_pj_per_vector_op[op], entry["dynamic_pj"])
        self.assertAlmostEqual(bank["operations_per_s_per_rank"]["exp"],
                               2 * record["recipes"]["exp"]["ideal_results_per_cycle"] * vector.freq_ghz * 1e9)

    def test_rejects_obsolete_exponential_issue_field(self):
        with self.assertRaisesRegex(ValueError, r"logic\.exponential_issue.*logic\.vector_pipeline_registers"):
            load_hw("fabric_hbm", {"logic.exponential_issue": "hopper_cc90"})

    def test_hbm_port_requires_contiguous_edge_and_outside_device_space(self):
        self.reference["dies"][0]["area_mm2"] = 100
        self.reference["tiers"][-1]["instances"] = 1
        with self.assertRaisesRegex(ValueError, "contiguous edge"):
            compile_fabric(self.reference)

    def test_route_geometry_changes_the_evaluated_cost(self):
        # Captured DQ work is bound to the 4 mm route. Without it the routed lane and device-side estimate
        # price DQ, and the longer route costs more.
        for field in ("dq_transition_characterization", "clocked_hbm_characterization"):
            self.reference["tiers"][-1].pop(field)
        self.reference["dies"][0]["controller_length_mm"] = 2
        short = compile_fabric(self.reference)
        self.reference["dies"][0]["controller_length_mm"] = 12
        long = compile_fabric(self.reference)
        self.assertLess(short.links["logic_controller_to_bank"].energy_pj_per_bit,
                        long.links["logic_controller_to_bank"].energy_pj_per_bit)
        self.assertLess(short.links["logic_controller_to_bank"].latency_ns,
                        long.links["logic_controller_to_bank"].latency_ns)
        self.reference["tiers"][-1]["length_mm"] = 8
        extended = compile_fabric(self.reference)
        route_costs = []
        self.assertLess(long.link("hbm_attachment").energy_pj_per_bit, extended.link("hbm_attachment").energy_pj_per_bit)
        for hw in (long, extended):
            self.assertIn("hbm_device_dq_estimate", hw.meta["fabric"]["link_circuits"]["hbm_attachment"])
            interface = hw.meta["fabric"]["memory"]["hbm"]["memory_interface"]
            route = interface["hbm3_pins"]["routed_dq"]
            route_costs.append(route["aggressor_cases"]["quiet"]["write_ideal_rise_supply_pj"])
        self.assertGreater(route_costs[1], route_costs[0])
        self.reference["tiers"][-1]["length_mm"] = 20
        with self.assertRaisesRegex(ValueError, r"hardware\.tiers\.hbm\.length_mm:.*below the installed"):
            compile_fabric(self.reference)

    def test_topology_needs_enough_physical_ports(self):
        with self.assertRaisesRegex(ValueError, "requires 3 ports"):
            compile_fabric(override_fabric(self.reference, {"system.between.topology": "fully_connected"}))
        with self.assertRaisesRegex(ValueError, "requires 2 ports"):
            compile_fabric(override_fabric(self.reference, {"system.between.links_per_chip": 1}))

    def test_config_inspection_accepts_overlay_and_validates_cli(self):
        design = {"hardware": {"extends": "fabric_hbm_hybrid_cache",
                               "tiers": [{"name": "sram", "size": "24MiB"}]}}
        checked = inspect_config(design)
        self.assertEqual({tier["name"]: tier["capacity_bytes"] for tier in checked["memory"]}["sram"], 24 * 2**20)
        with tempfile.TemporaryDirectory() as workdir:
            config = Path(workdir) / "design.yaml"
            out = Path(workdir) / "inspect.json"
            config.write_text("hardware: fabric_hbm\n")
            self.assertEqual(main(["design", str(config), "--inspect", "--json-out", str(out)]), 0)
            self.assertIn('"edge_available_mm"', out.read_text())

    def test_sweep_compiles_each_physical_input(self):
        from noblewoods.run import sweep, workload_to_dict
        from test_evaluate_helpers import tiny_decoder

        with tempfile.TemporaryDirectory() as workdir:
            workload = Path(workdir) / "workload.json"
            workload.write_text(json.dumps(workload_to_dict(tiny_decoder(layers=1, d=256, ffn=768, vocab=1024))))
            result, _ = sweep({"hardware": ["fabric_hbm"], "models": [str(workload)],
                               "sweep": {"tiers.sram.size": ["8MiB", "16MiB", "80MiB"]},
                               "options": {"mapper": "analytic"}}, write=False)
        smaller, larger, invalid = result["records"]
        self.assertGreater(larger["fabric"]["memory"]["sram"]["area_mm2"],
                           smaller["fabric"]["memory"]["sram"]["area_mm2"])
        self.assertIn("SRAM consumes more area", invalid["error"])

    def test_physical_hybrid_short_link_keeps_derived_lanes(self):
        h = load_hw("fabric_hbm_hybrid_cache")
        sram = next(tier for tier in h.memory if tier.name == "sram")
        link = h.links["carrier_bond"]
        self.assertEqual(sram.link, ("carrier_controller_to_bank", "carrier_bond", "logic_controller_to_bank"))
        self.assertEqual(h.memory[-1].link, ("hbm_attachment", *sram.link))
        self.assertEqual(link.bandwidth_bytes_per_s,
                         h.meta["fabric"]["carrier_link"]["capacity_bytes_per_s"])
        self.assertEqual(link.kind, "hybrid_bond_3d")
        self.assertEqual(link.transfer_clock_ghz, 1)
        self.assertNotIn("carrier_link_clock_handoff", link.timing_unknown)
        handoff = h.meta["fabric"]["link_circuits"]["carrier_bond"]["timing_estimates"]["carrier_link_clock_handoff"]
        self.assertEqual(handoff["receiving_clock_ghz"], 1)
        self.assertAlmostEqual(handoff["charged_ns"], handoff["receiving_cycles"] / handoff["receiving_clock_ghz"])
        carrier = h.meta["fabric"]["carrier_link"]
        sites = h.meta["fabric"]["link_circuits"]["carrier_bond"]["per_port_per_direction"]["signal_lanes"]
        self.assertGreater(sites, carrier["active_lanes"])
        self.assertAlmostEqual(carrier["used_pad_area_mm2"], sites * (carrier["pitch_um"] / 1000)**2 / 0.25)
        self.assertGreater(link.latency_ns, 0)

    def test_parallel_clock_and_repair_consume_signal_sites_and_energy(self):
        from noblewoods.fabric import _link, _port_rate, _sku
        from noblewoods.link_endpoint import parallel_payload_capacity

        medium = _sku("hybrid_sram", "attachments")
        self.assertEqual(parallel_payload_capacity(medium, 78), 64)
        self.assertEqual(parallel_payload_capacity(medium, 92), 64)
        self.assertEqual(parallel_payload_capacity(medium, 93), 65)
        plain = _link({key: value for key, value in medium.items() if key != "parallel_signaling"},
                      _port_rate(64, 1), 0, 64)
        expanded = _link(medium, _port_rate(128, 1), 0, 128, ports=2)
        circuits = expanded["link_circuits"]
        lanes = circuits["per_port_per_direction"]
        self.assertEqual(lanes["forwarded_clock_lanes"], 2)
        self.assertEqual(lanes["data_repair_lanes"], 4)
        self.assertEqual(lanes["signal_lanes"], 78)
        self.assertEqual(expanded["lanes"], 128)
        energy = circuits["energy_increment_pj_per_payload_bit"]
        self.assertAlmostEqual(energy["forwarded_clock"], 2 * 0.05 / 64)
        self.assertAlmostEqual(expanded["energy_pj_per_bit"], plain["energy_pj_per_bit"] + sum(energy.values()))
        self.assertAlmostEqual(expanded["latency_ns"] - plain["latency_ns"], 0.25)

    def test_bridge_prices_its_analytical_lane_and_circuit_overheads(self):
        from noblewoods.fabric import _link, _port_rate, _sku
        from silicon.links import characterize_link

        medium = _sku("cache_bridge", "attachments")
        for route, rate in ((0.5, 1), (1, 8)):
            with self.subTest(rate=rate, route=route):
                spec = _link(medium, _port_rate(64, rate), route, 64)
                lane = characterize_link("bridge", "45nm", "interposer_25d", length_mm=route,
                                         bump_pitch_um=45, clock_ghz=rate, activity=0.5)
                circuits = spec["link_circuits"]
                self.assertAlmostEqual(spec["energy_pj_per_bit"], lane.energy_pj_per_bit +
                                       sum(circuits["energy_increment_pj_per_payload_bit"].values()))
                self.assertAlmostEqual(spec["latency_ns"], lane.latency_ns +
                                       route / medium["propagation_mm_per_ns"] +
                                       sum(circuits["latency_increment_ns"].values()))

    def test_board_ethernet_reports_distinct_signaling_and_payload_rates(self):
        from noblewoods.cli import _print_link_circuits
        from noblewoods.ethernet import latency_ns, serialization_seconds

        characterization = self.reference["system"]["between"]["endpoint_characterization"]
        installed = compile_fabric(self.reference).meta["fabric"]["link_circuits"]["fabric_between"]
        endpoint = characterization.pop("actual_endpoint_latency_ns")
        self.assertEqual(installed["characterized_inputs"]["actual_endpoint_latency_ns"], endpoint)
        self.assertIn("actual_endpoint_latency_ns", installed["unresolved_reasons"])
        self.assertEqual(installed["ethernet"], "40GBASE-KR4")
        unresolved = compile_fabric(self.reference).meta["fabric"]["link_circuits"]["fabric_between"]
        self.assertIn("actual_endpoint_latency_ns", unresolved["unresolved_reasons"])

        network = self.reference["system"]["between"]
        h = compile_fabric(self.reference)
        circuit = h.meta["fabric"]["link_circuits"]["fabric_between"]
        mode = circuit["ethernet"]
        self.assertEqual(mode, "40GBASE-KR4")
        self.assertEqual(circuit["raw_signaling_bytes_per_s"], 41.25e9 / 8)
        self.assertEqual(circuit["mac_bytes_per_s"], 40e9 / 8)
        service = 5e9 * 1500 / 1538
        self.assertAlmostEqual(circuit["full_frame_payload_bytes_per_s"] / service, 1)
        self.assertEqual(circuit["channel_status"], "physical compliance unevaluated")
        self.assertEqual(circuit["sublayer_delay_limits_ns"], {
            "mac_control_rs": 409.6, "pcs": 281.6, "pma_aggregate": 102.4, "pmd_an_and_channel": 51.2,
        })
        self.assertAlmostEqual(circuit["matched_link_standard_max_ns"], 844.8)
        flight = circuit["modeled_channel_flight_ns"]
        self.assertAlmostEqual(circuit["fixed_latency_budget_ns"], 844.8)
        self.assertAlmostEqual(latency_ns(mode, 14), 844.8)
        self.assertAlmostEqual(circuit["endpoint_budget_ns"], 844.8 - flight)
        self.assertAlmostEqual(latency_ns(mode, 2), latency_ns(mode, 1))
        self.assertIn("actual_endpoint_latency_ns", circuit["unresolved_reasons"])
        console = io.StringIO()
        _print_link_circuits(h.meta["fabric"]["link_circuits"], file=console)
        self.assertIn(
            f"Modeled one-way design maximum {circuit['fixed_latency_budget_ns']:.6f} ns | "
            f"endpoint allowance {circuit['endpoint_budget_ns']:.6f} ns | modeled channel flight {flight:.6f} ns",
            console.getvalue(),
        )
        self.assertIn("Unresolved actual_endpoint_latency_ns", console.getvalue())
        self.assertAlmostEqual(serialization_seconds(1, service, mode) * 5e9, 72)
        self.assertAlmostEqual(serialization_seconds(1, service, mode, drain=True) * 5e9, 84)
        self.assertAlmostEqual(serialization_seconds(1501, service, mode) * 5e9, 1538 + 72)
        self.assertEqual(serialization_seconds(1500, service, mode, endpoint_rate=1e9), 1500 / 1e9)
        self.assertEqual(self.reference["system"]["packages"], 4)
        self.assertEqual(self.reference["system"]["chips_per_package"], 1)
        self.assertEqual(network["topology"], "ring")
        network.pop("reach_mm", None)
        network["length_mm"] = 8000
        with self.assertRaisesRegex(ValueError, "backplane flight"):
            compile_fabric(self.reference)
        network.update(length_mm=250, lane_gbps=9)
        with self.assertRaisesRegex(ValueError, "requires 4 lanes"):
            compile_fabric(self.reference)

    def test_freepdk45_kr4_overrides_preserve_inherited_endpoint(self):
        from dataclasses import replace

        from noblewoods.evaluate import apply_fabric_overrides, apply_overrides
        from noblewoods.mappers.base import EvaluationError
        from noblewoods.spec import hardware_from_dict

        original = compile_fabric(self.reference)
        inherited = apply_fabric_overrides(
            self.reference, {"system.between.links_per_chip": 3}, retain_declaration=False)
        updated = apply_overrides(inherited, {"system.between.links_per_chip": 4})
        for candidate in (inherited, updated):
            circuit = candidate.meta["fabric"]["link_circuits"]["fabric_between"]
            reference = original.meta["fabric"]["link_circuits"]["fabric_between"]
            self.assertEqual(circuit["characterized_inputs"], reference["characterized_inputs"])
            self.assertEqual(candidate.links["fabric_between"].latency_ns, original.links["fabric_between"].latency_ns)
        with self.assertRaisesRegex(ValueError, "400GBASE-KR4 electrical endpoints are unsupported on FreePDK45"):
            apply_overrides(updated, {"system.between.attachment": "scaleup_board", "system.between.lane_gbps": 100})
        with self.assertRaisesRegex(EvaluationError, "400GBASE-KR4 electrical endpoints are unsupported on FreePDK45"):
            apply_overrides(updated, {"links.fabric_between.ethernet": "400GBASE-KR4"})
        with self.assertRaisesRegex(EvaluationError, "recompile 40GBASE-KR4 signaling"):
            apply_overrides(updated, {"links.fabric_between.ethernet": None})
        with self.assertRaisesRegex(EvaluationError, "recompile 40GBASE-KR4 signaling"):
            apply_overrides(updated, {
                "links.fabric_between.lane_rate_gbps": 11,
                "meta.fabric.link_circuits.fabric_between.requirements.symbol_rate_gbaud": 11,
            })
        with self.assertRaisesRegex(EvaluationError, "recompile 40GBASE-KR4 signaling"):
            apply_overrides(updated, {"meta.fabric.link_circuits": {}})

        # Inline Ethernet reaches collective serialization without a named link.
        inline = replace(original.system.interconnect, link=None, ethernet=None)
        direct = replace(original, links={}, system=replace(original.system, interconnect=inline))
        raw = direct.to_dict()
        # Compiled JEDEC disclosures are not authored vendor declarations.
        raw["meta"].pop("unpublished_inputs", None)
        raw["system"]["interconnect"]["ethernet"] = "400GBASE-KR4"
        with self.assertRaisesRegex(ValueError, r"hardware\.system\.interconnect\.ethernet: .*unsupported"):
            hardware_from_dict(raw)
        with self.assertRaisesRegex(EvaluationError, r"hardware\.system\.interconnect\.ethernet: .*unsupported"):
            apply_overrides(direct, {"system.interconnect.ethernet": "400GBASE-KR4"})

    def test_shoreline_counts_installed_signals_when_rate_changes(self):
        from noblewoods.fabric import _port_rate, _sku, attachment_shoreline_mm

        board = _sku("scaleup_board", "attachments")
        bridge = _sku("cache_bridge", "attachments")
        for lane_rate in (8, 45):
            with self.subTest(lane_rate=lane_rate):
                # Four differential signal sites and two power/return sites per lane.
                self.assertAlmostEqual(attachment_shoreline_mm(board, _port_rate(8, lane_rate), 8), 1.2)
        for lane_rate in (1, 8):
            with self.subTest(lane_rate=lane_rate):
                self.assertAlmostEqual(attachment_shoreline_mm(bridge, _port_rate(64, lane_rate), 64), 78 * 8 / 1000)


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("name,replacement", [("hbm3_h100", "hbm3_8high"), ("hbm3e_24gb", "hbm3e_12high"),
                                              ("sedram_jiang", "bonded_dram")])
def test_retired_product_memory_names_are_refused_with_their_replacement(name, replacement):
    from noblewoods.fabric import _sku

    with pytest.raises(ValueError, match=f"memory '{name}' described a specific product's stack.*'{replacement}'"):
        _sku(name, "memory")


def test_openram_write_service_is_independent_of_router_pipeline():
    from noblewoods.fabric import _sram, catalog
    from noblewoods.presets import tile_derivations as td

    tier = {"name": "scratch", "size": "2MiB", "regions": 8, "active_banks_per_region": 32}
    sku = catalog()["memory"]["sram"]
    local, _, _ = _sram(tier, sku, "freepdk45", None)
    routed, _, _ = _sram(tier, sku, "freepdk45", "compact")
    assert local["write_latency_ns"] == routed["write_latency_ns"] > 1 / td.SRAM_CLOCK_GHZ
    assert "H-tree" in local["assumptions"]["write_latency_ns"]
