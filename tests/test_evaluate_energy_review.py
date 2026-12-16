"""Findings of the independent energy / power / thermal review (routed by the lead), one class each."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import gemm, h100_test_hw, toy_hw, wl_of  # noqa: E402

from noblewoods.evaluate import evaluate, sensitivity, set_path, sourced_params  # noqa: E402
from noblewoods.presets import load_preset  # noqa: E402

KW = dict(backends={"thermal": "w_per_mm2"}, mapper="analytic")


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


class TestF2DerivedLinkOverrides(unittest.TestCase):
    """F2: an override of a derived link's energy took no effect (it is priced as fixed + activity x
    switching). Now the components scale with it; sensitivity also perturbs the derive inputs."""

    def setUp(self):
        self.hw = load_preset("fabric_hbm")
        self.wl = wl_of([gemm("v", 64, 4096, 4096)])

    def test_energy_override_takes_effect(self):
        a = evaluate(self.hw, self.wl, **KW).energy_by_component["link:logic_controller_to_bank"]
        e0 = self.hw.links["logic_controller_to_bank"].energy_pj_per_bit
        hw10 = set_path(self.hw, "links.logic_controller_to_bank.energy_pj_per_bit", 10 * e0)
        b = evaluate(hw10, self.wl, **KW).energy_by_component["link:logic_controller_to_bank"]
        self.assertLess(rel(b, 10 * a), 1e-9)
        self.assertIn("overridden", hw10.links["logic_controller_to_bank"].source)

    def test_sensitivity_moves_through_derive_inputs(self):
        ps = [p for p in sourced_params(self.hw) if p.startswith("links.logic_controller_to_bank")]
        self.assertIn("links.logic_controller_to_bank.derive.length_mm", ps)
        s = sensitivity(self.hw, self.wl, params=["links.logic_controller_to_bank.energy_pj_per_bit",
                                                  "links.logic_controller_to_bank.derive.length_mm"],
                        exclude_terms=("thermal",), **KW)
        self.assertNotEqual(s["links.logic_controller_to_bank.energy_pj_per_bit"]["tokens_per_j"], 0.0)
        self.assertNotEqual(s["links.logic_controller_to_bank.derive.length_mm"]["tokens_per_j"], 0.0)

    def test_rederive_refreshes_the_source(self):
        hw = set_path(self.hw, "links.logic_controller_to_bank.derive.length_mm", 5.0)
        self.assertIn("re-derived with derive {'length_mm': 5.0}", hw.links["logic_controller_to_bank"].source)


class TestF5DeviceDrivenLink(unittest.TestCase):
    """F5: a level whose energy already drives its attached link (drives_link; HBM VDDQ via Ayna)
    charges that link on reads only its host-side receiver share, derived from the link's own design.
    Default drives_link false: the full link (the SRAM's energy stops at its port)."""

    def test_derived_hbm_phy_share_and_effect(self):
        from noblewoods.evaluate import read_host_share
        from dataclasses import replace

        from silicon.links import characterize_link

        from noblewoods.run import load_hw

        # The shipped stack prices its attachment from the clocked DQ coupon, which bypasses the link's
        # receiver share. Remove the coupon so the derived link below prices the attachment.
        hw = load_hw("fabric_hbm", patch={"tiers": [{"name": "hbm", "clocked_hbm_characterization": None}]})
        phy = characterize_link("hbm_attachment", "45nm", "interposer_25d", length_mm=4.0,
                                clock_ghz=6.4, activity=0.5, lanes=1024)
        hw = replace(hw, links={**hw.links, "hbm_attachment": phy})
        self.assertAlmostEqual(read_host_share(phy), 0.0334, places=3)   # receiver / total
        wl = wl_of([gemm("v", 1, 4096, 4096)])
        pin = {"v.w": "hbm"}
        base = evaluate(set_path(hw, "memory.hbm.drives_link", False), wl, pin=pin, **KW).energy_by_component[
            "link:hbm_attachment"]
        drv = evaluate(set_path(hw, "memory.hbm.drives_link", True), wl, pin=pin, **KW).energy_by_component["link:hbm_attachment"]
        self.assertLess(drv, 0.1 * base)                  # the 32 MiB weight read is almost all of it
        sram = evaluate(hw, wl, **KW).energy_by_component      # drives_link false on the SRAM: full bus
        self.assertGreater(sram.get("link:logic_controller_to_bank", 0.0), 0.0)

    def test_drives_link_needs_a_link(self):
        with self.assertRaises(ValueError):
            set_path(toy_hw(), "memory.sram.drives_link", True).validate()


class TestF9ClockSolves(unittest.TestCase):
    """F9 (and time-review F7): the step-scope limit and the thermal throttle stop at the units'
    lowest vf_curve clock and report infeasible there, as kernel scope does; the reported clock is
    time-weighted over the kernels with the lowest one beside it; the thermal model text no longer
    says "no voltage scaling" while V(f)^2 applies."""

    def _hw(self):
        return set_path(toy_hw(), "compute.mxu.vf_curve", ((0.5, 0.7), (1.0, 1.0)))

    def setUp(self):
        self.wl = wl_of([gemm("g", 4096, 4096, 4096), gemm("v", 1, 4096, 4096)])

    def test_step_limit_floors_at_the_curve(self):
        free = evaluate(self._hw(), self.wl)
        r = evaluate(set_path(self._hw(), "package.power_limit_w", 0.05 * free.power_w), self.wl)
        self.assertEqual(r.effective_clock_ghz["mxu"], 0.5)
        self.assertFalse(r.feasible)
        self.assertTrue(any("lowest clock on the units' vf_curve" in w for w in r.warnings))

    def test_kernel_scope_reports_the_clock_kernels_ran(self):
        free = evaluate(self._hw(), self.wl)
        p_gemm = free.ops[0].energy_j / free.ops[0].time_s
        hw = set_path(set_path(self._hw(), "package.power_limit_w", 0.9 * p_gemm), "package.power_limit_scope", "kernel")
        r = evaluate(hw, self.wl)
        fg, fv = r.ops[0].clock_factor, r.ops[1].clock_factor
        self.assertLess(fg, 1.0)
        self.assertEqual(fv, 1.0)
        tg, tv = r.ops[0].time_s, r.ops[1].time_s
        self.assertLess(rel(r.effective_clock_ghz["mxu"], (fg * tg + fv * tv) / (tg + tv)), 1e-12)
        self.assertLess(rel(r.min_clock_ghz["mxu"], fg), 1e-12)
        self.assertLess(r.throttle_factor, 1.0)

    def test_thermal_model_text(self):
        r = evaluate(self._hw(), self.wl)
        self.assertNotIn("no voltage scaling", r.model_status["thermal"]["model"])


class TestF7MatmulEnergyOnce(unittest.TestCase):
    """F7: a matmul on a matrix unit is charged its MACs once (energy_pj_per_mac), not also as fma
    element-ops; no false "no energy for fma" warning."""

    def test_mac_energy_once(self):
        hw = set_path(toy_hw(), "compute.mxu.energy_pj_per_flop", 0.5)      # would double it if also charged
        r = evaluate(hw, wl_of([gemm("g", 256, 1024, 1024)]))
        self.assertLess(rel(r.energy_by_component["compute:mxu"], 256 * 1024 * 1024 * 1.0e-12), 1e-12)

    def test_no_false_fma_warning_on_h100(self):
        # The preset declares its L2 staging reservation unpublished; the fixture asserts one.
        r = evaluate(h100_test_hw(), wl_of([gemm("g", 256, 1024, 1024)]), mapper="analytic")
        self.assertFalse(any("fma" in w for w in r.warnings), r.warnings)
        shared_memory = r.asserted["memory.smem.bandwidth"]
        self.assertEqual(shared_memory["value"], 234.24e9)
        self.assertIn("unavailable", shared_memory["reference_unavailable"])


class TestF8ComposeEqualsSequential(unittest.TestCase):
    """F8: composing patches equals applying them in order, also for delete-then-re-add (the
    re-added entry or key replaces the preset's instead of merging into it)."""

    def test_every_order_of_four_patches(self):
        import itertools

        from noblewoods.run import _merge, compose_patches
        preset = {"memory": [{"name": "sram", "bw": 1, "leakage_w": 2},
                             {"name": "dram", "bw": 2, "leakage_w": 5, "link": "phy"}],
                  "package": {"area": 10, "static_power_w": 3}, "meta": {"a": 1, "b": {"c": 2}}}
        patches = [{"memory": [{"name": "dram", "bw": 3}]}, {"memory": [{"name": "dram", "_delete": True}]},
                   {"memory": [{"name": "dram", "bw": 9}]}, {"package": None}, {"package": {"area": 20}},
                   {"meta": {"b": {"d": 4}}}, {"meta": {"b": None}}, {"meta": {"b": {"e": 5}}}]
        for n in range(1, 5):
            for ps in itertools.permutations(patches, n):
                seq = preset
                for p in ps:
                    seq = _merge(seq, p)
                self.assertEqual(_merge(preset, compose_patches(*ps)), seq, ps)


class TestF10InterconnectLaneLeakage(unittest.TestCase):
    """F10: the interconnect link's lane leakage (leakage_w_per_lane x lanes x links_per_chip) is
    static power on a multi-chip system with per-component leakage; an unstated part is listed."""

    def _hw(self, **link):
        import copy

        from test_evaluate_helpers import TOY

        from noblewoods.spec import hardware_from_dict
        d = copy.deepcopy(TOY)
        d["compute"] = [dict(c, leakage_w=1.0) for c in d["compute"]]
        d["memory"] = [dict(m, leakage_w=0.5) for m in d["memory"]]
        d["links"] = dict(d["links"], ici={"kind": "serdes", "energy_pj_per_bit": 1.0, "activity": 0.5, "lanes": 16,
                                           "lane_rate_gbps": 50.0, "wires_per_bit": 2, "latency_ns": 100.0, **link})
        d["system"] = {"chips": 4, "interconnect": {"topology": "ring", "links_per_chip": 2, "link": "ici"}}
        return hardware_from_dict(d)

    def test_charged_as_static_power(self):
        wl = wl_of([gemm("g", 64, 256, 256)])
        r = evaluate(self._hw(leakage_w_per_lane=0.01), wl)
        static = r.energy_by_component["static"] + r.energy_by_component.get("static:unused_levels", 0.0)
        self.assertLess(rel(static, (2 * 1.0 + 2 * 0.5 + 0.01 * 16 * 2) * r.step_time_s), 1e-9)

    def test_unstated_is_listed(self):
        r = evaluate(self._hw(), wl_of([gemm("g", 64, 256, 256)]))
        self.assertTrue(any("lane leakage of the interconnect link ici" in e for e in r.excludes))


class TestDerivedLinkActivity(unittest.TestCase):
    """options link_activity: derived (or a JSON path) in run_point: each tensor's measured bit-toggle
    activity by class and format (noblewoods/derivations/link_activity.py) replaces the link's
    characterized one on split (derived) links. Default: the link's characterized activity."""

    def test_derived_activity_reaches_the_links(self):
        from test_evaluate_helpers import tiny_decoder

        from noblewoods.derivations import link_activity as la
        from noblewoods.run import run_point
        hw, wl = load_preset("fabric_hbm"), tiny_decoder(layers=1)
        opts = {"mapper": "analytic", "backends": {"thermal": "w_per_mm2"}}
        opts["pin"] = {"cls:kv_cache": "hbm"}
        a, _ = run_point(hw, wl, opts)
        b, _ = run_point(hw, wl, dict(opts, link_activity="derived"))
        table = la.table_from_json()
        used = b.options["link_activity"]["logic_controller_to_bank"]["workload_activity"]
        self.assertEqual(used["L0.w_down"], table["weight"]["bf16"])
        self.assertEqual(used["L0.k_cache"], table["kv_cache"]["bf16"])
        self.assertLess(b.energy_by_component["link:logic_controller_to_bank"], a.energy_by_component["link:logic_controller_to_bank"])
        c, _ = run_point(hw, wl, dict(opts, link_activity=str(la.JSON_PATH)))
        self.assertEqual(c.energy_by_component["link:logic_controller_to_bank"], b.energy_by_component["link:logic_controller_to_bank"])


if __name__ == "__main__":
    unittest.main()
