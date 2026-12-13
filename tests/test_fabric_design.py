"""Physical constraints and normal user entry points for technology-backed systems."""
import tempfile
import unittest
from pathlib import Path

import pytest

from noblewoods.cli import main
from noblewoods.design import inspect_config
from noblewoods.fabric import compile_fabric, override_fabric
from noblewoods.presets import preset_path
from noblewoods.run import load_hw
from noblewoods.spec import load_yaml


class TestFabricDesign(unittest.TestCase):
    def setUp(self):
        self.reference = load_yaml(preset_path("fabric_hbm"))

    def test_catalog_uses_one_bandwidth_per_hbm_device(self):
        h = load_hw("fabric_hbm")
        hbm = next(tier for tier in h.memory if tier.name == "hbm")
        self.assertEqual(hbm.capacity_bytes, 2 * 24 * 2**30)
        self.assertEqual(hbm.bandwidth_bytes_per_s, 2 * 716.8e9)
        from noblewoods.dram_timing import dram_bandwidth

        self.assertGreater(h.meta["fabric"]["logic"]["ingress"]["peak_bytes_per_s"]["int8"],
                           dram_bandwidth(hbm)["effective_bytes_per_s"])
        with self.assertRaisesRegex(ValueError, "unknown fabric input"):
            override_fabric(self.reference, {"tiers.hbm.bandwidth": "10TB/s"})

    def test_core_refresh_power_matches_command_cadence(self):
        nominal = load_hw("fabric_hbm")
        changed = load_hw("fabric_hbm", patch={"tiers": [{"name": "hbm", "dram_timing_overrides": {
            "refresh_rate_multiplier": 2,
        }}]})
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
        self.assertAlmostEqual(hbm["effective_weight_bytes_per_s"], 399.36e9)
        self.assertEqual(h.links["hbm_attachment"].lanes, 6 * 1024)

    def test_exponential_issue_counts_arithmetic_slots(self):
        hw = load_hw("fabric_hbm", {"logic.array_count": 1, "logic.exponential_issue": "software_fp32"})
        issue = hw.meta["fabric"]["logic"]["exponential_issue"]
        unit = hw.unit(issue["unit"])
        from noblewoods.backends.openroad_vector import vector_bank
        from noblewoods.vector_recipes import RECIPE_COUNTS

        bank, _ = vector_bank()
        self.assertAlmostEqual(issue["operations_per_cycle_per_bank"],
                               min(16 / 8, 4 * bank["recipes"]["exp"]["ideal_results_per_cycle"]))
        self.assertEqual(issue["operations_per_s_per_rank"], unit.vector_rates["exp"] * 0.39e9)
        energy = sum(bank["instructions"][op]["dynamic_pj"] * count
                     for op, count in RECIPE_COUNTS["exp"].items())
        self.assertAlmostEqual(unit.energy_pj_per_vector_op["exp"], energy)
        with self.assertRaisesRegex(ValueError, "unknown logic.exponential_issue"):
            load_hw("fabric_hbm", {"logic.exponential_issue": "unknown"})

    def test_hbm_port_requires_contiguous_edge_and_outside_device_space(self):
        self.reference["dies"][0]["area_mm2"] = 100
        self.reference["tiers"][-1]["instances"] = 1
        with self.assertRaisesRegex(ValueError, "contiguous edge"):
            compile_fabric(self.reference)

    def test_route_geometry_changes_the_evaluated_cost(self):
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
        self.assertGreater(extended.link("hbm_attachment").energy_pj_per_bit,
                           long.link("hbm_attachment").energy_pj_per_bit)
        self.reference["tiers"][-1]["length_mm"] = 20
        with self.assertRaisesRegex(ValueError, r"hardware\.tiers\.hbm\.length_mm:.*below the installed"):
            compile_fabric(self.reference)

    def test_topology_needs_enough_physical_ports(self):
        with self.assertRaisesRegex(ValueError, "requires 3 ports"):
            compile_fabric(override_fabric(self.reference, {"system.between.topology": "fully_connected"}))
        with self.assertRaisesRegex(ValueError, "requires 2 ports"):
            compile_fabric(override_fabric(self.reference, {"system.between.links_per_rank": 1}))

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
        import json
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
        self.assertIn("carrier_link_clock_handoff", link.timing_unknown)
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

    def test_serial_channel_uses_reference_reach_and_flags_process_rate(self):
        h = compile_fabric(self.reference)
        circuit = h.meta["fabric"]["link_circuits"]["fabric_between"]
        self.assertEqual(circuit["reference_requirements"]["reach_mm"], 1000)
        self.assertEqual(circuit["reference_requirements"]["raw_ber_limit"], 1e-4)
        self.assertEqual(circuit["reference_requirements"]["insertion_loss_nyquist_reference_db"], 28)
        self.assertIn("unverified", circuit["lane_rate_status"])
        self.assertIn("serdes_lane_rate", h.link("fabric_between").timing_unknown)
        network = self.reference["system"]["between"]
        network.pop("reach_mm", None)
        network["length_mm"] = 1001
        with self.assertRaisesRegex(ValueError, "exceeds scaleup_board reach"):
            compile_fabric(self.reference)
        network.update(length_mm=1000, lane_gbps=112)
        with self.assertRaisesRegex(ValueError, "112 Gb/s/lane is unsupported"):
            compile_fabric(self.reference)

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
