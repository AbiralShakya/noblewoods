"""Physical constraints and normal user entry points for technology-backed systems."""
import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual(hbm.bandwidth_bytes_per_s, 2 * 665.6e9)
        from noblewoods.dram_timing import dram_bandwidth

        self.assertGreater(h.meta["fabric"]["logic"]["ingress"]["peak_bytes_per_s"]["int8"],
                           dram_bandwidth(hbm)["effective_bytes_per_s"])
        with self.assertRaisesRegex(ValueError, "unknown fabric input"):
            override_fabric(self.reference, {"tiers.hbm.bandwidth": "10TB/s"})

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
        h = load_hw("fabric_hbm", {"logic.array_count": 1, "tiers.hbm.instances": 6})
        hbm = h.meta["fabric"]["memory"]["hbm"]["bandwidth"]
        self.assertTrue(hbm["supply_exceeds_weight_ports"])
        self.assertEqual(hbm["binding"], "weight register intake")
        self.assertAlmostEqual(hbm["effective_weight_bytes_per_s"], 399.36e9)
        self.assertEqual(h.links["hbm_attachment"].lanes, 6 * 1024)

    def test_exponential_issue_scales_published_vector_issue_to_the_installed_banks(self):
        for profile, per_bank in (("hopper_cc90", 2), ("ampere_cc80", 4), ("neuron_scalar", 16)):
            hw = load_hw("fabric_hbm", {"logic.array_count": 1, "logic.exponential_issue": profile})
            issue = hw.meta["fabric"]["logic"]["exponential_issue"]
            self.assertEqual(issue["operations_per_cycle_per_bank"], per_bank)
            self.assertEqual(issue["operations_per_s_per_rank"], per_bank * 0.39e9)
            self.assertEqual(hw.unit(issue["unit"]).vector_rates["exp"], per_bank)
            self.assertIn("https://", issue["source"])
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
        self.assertAlmostEqual(extended.links["hbm_attachment"].latency_ns
                               - long.links["hbm_attachment"].latency_ns, 4 / 150)
        self.reference["tiers"][-1]["length_mm"] = 9
        with self.assertRaisesRegex(ValueError, "exceeds hbm_interposer reach"):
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
        self.assertIn("hybrid_bond", link.derived_from["kind"])
        self.assertGreater(link.latency_ns, 0)


if __name__ == "__main__":
    unittest.main()
