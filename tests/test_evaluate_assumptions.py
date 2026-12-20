"""Assumption ledger in reports, static power, launch overhead, unchecked thermal, latency,
per-op mapper/backend labels, and the mapper spot-check."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import H100_TEST_STAGING, TILE_SKIP, gemm, h100_test_hw, without_gathers, tile_opts, tiny_decoder, toy_hw, wl_of  # noqa: E402

from noblewoods.evaluate import EvaluationError, evaluate, set_path, stated_assumptions  # noqa: E402
from noblewoods.ir import Op  # noqa: E402
from noblewoods.mappers import MappingResult, declared_traffic, register_mapper  # noqa: E402
from noblewoods.mappers.base import level_bandwidth  # noqa: E402
from noblewoods.presets import load_preset  # noqa: E402
from noblewoods.run import load_hw, save_workload, sweep, verify_mapper  # noqa: E402

K = N = 4096
W_BYTES = K * N * 2


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


def tiny_vec(name, deps=()):
    return Op(name, "vector", "decode", 256.0, "bf16", deps=tuple(deps))   # 1 cycle on the toy VPU = 1 ns


class TestStaticPowerAndLaunch(unittest.TestCase):
    def test_static_power_is_charged_or_its_absence_is_reported(self):
        wl = wl_of([gemm("gemv", 1, N, K)])
        bare = evaluate(toy_hw(), wl)
        self.assertNotIn("static", bare.energy_by_component)
        self.assertTrue(any(e.startswith("static power") for e in bare.excludes))
        hw = set_path(toy_hw(), "package.static_power_w", 10.0)
        r = evaluate(hw, wl)
        self.assertLess(rel(r.energy_by_component["static"], 10.0 * r.step_time_s), 1e-12)
        self.assertLess(rel(r.power_on_die_w - bare.power_on_die_w, 10.0), 1e-9)
        self.assertFalse(any(e.startswith("static power") for e in r.excludes))
        self.assertNotIn("excludes static power", r.format())
        with self.assertRaises(EvaluationError):
            evaluate(set_path(hw, "compute.mxu.leakage_w", 1.0), wl)     # stated twice

    def test_launch_overhead_eager_host_queue_and_graph_amortization(self):
        from importlib import import_module
        from unittest.mock import patch

        hw = set_path(set_path(toy_hw(), "compute.vpu.launch_overhead_us", 5.0), "compute.mxu.launch_overhead_us", 5.0)
        short = wl_of([tiny_vec("a"), tiny_vec("b"), tiny_vec("c")])
        evaluator = import_module("noblewoods.evaluate")
        with patch.object(evaluator, "_kernel_terms", wraps=evaluator._kernel_terms) as price:
            eager = evaluate(hw, short)
        self.assertEqual(price.call_count, len(eager.ops))
        # host issues each kernel 5 us after the previous one; each runs 1 ns
        self.assertLess(rel(eager.step_time_s, 15e-6 + 1e-9), 1e-9)
        self.assertLess(rel(eager.launch_overhead_s, 15e-6 + 1e-9 - 3e-9), 1e-9)
        self.assertIn("launch", eager.time_by_component)
        graph = evaluate(hw, short, launch_mode="graph")
        self.assertLess(rel(graph.step_time_s, 5e-6 + 3e-9), 1e-9)
        # long kernels hide the host queue: only the first launch shows
        long_ = wl_of([gemm("g1", 1, N, K), gemm("g2", 1, N, K)])
        t_k = W_BYTES / 100e9
        self.assertLess(rel(evaluate(hw, long_, include_latency=False).step_time_s, 5e-6 + 2 * t_k), 1e-9)
        bare = evaluate(toy_hw(), short)
        self.assertTrue(any(e.startswith("kernel launch overhead") for e in bare.excludes))
        # a kernel pays the largest launch cost of its units
        mixed = set_path(hw, "compute.vpu.launch_overhead_us", 7.0)
        self.assertLess(rel(evaluate(mixed, wl_of([tiny_vec("a")])).step_time_s, 7e-6 + 1e-9), 1e-9)
        with self.assertRaises(EvaluationError):
            evaluate(hw, short, launch_mode="lazy")

    def test_thermal_unchecked_when_no_limit_is_stated(self):
        r = evaluate(set_path(toy_hw(), "thermal.max_w_per_mm2", None), wl_of([gemm("gemv", 1, N, K)]))
        self.assertFalse(r.thermal_checked)
        self.assertTrue(any("thermal unchecked" in w for w in r.warnings))
        self.assertIn("thermal unchecked", r.format())
        self.assertTrue(evaluate(toy_hw(), wl_of([gemm("gemv", 1, N, K)])).thermal_checked)
        with self.assertRaises(EvaluationError):
            evaluate(set_path(toy_hw(), "thermal.max_w_per_mm2", 0.0), wl_of([gemm("gemv", 1, N, K)]))

    def test_latency_reports_incomplete_paths(self):
        wl = wl_of([gemm("gemv", 1, N, K)])
        report = evaluate(toy_hw(), wl, include_latency=True)
        self.assertEqual(report.memory_completion["status"], "incomplete")
        self.assertIn("memory.dram.latency_ns", report.memory_completion["missing"])
        hw = set_path(set_path(set_path(toy_hw(), "memory.dram.latency_ns", 100.0), "memory.sram.latency_ns", 2.0),
                      "links.phy.latency_ns", 20.0)
        base = evaluate(hw, wl, include_latency=False)
        with_latency = evaluate(hw, wl)
        self.assertGreater(with_latency.step_time_s, base.step_time_s)
        self.assertNotIn("memory.dram.latency_ns", with_latency.memory_completion["missing"])
        self.assertIn("memory.dram.request_path", with_latency.memory_completion["missing"])
        self.assertIn("memory/link access latency (include_latency off)", base.excludes)


class TestFusionOverlapAndFormats(unittest.TestCase):
    def test_fused_kernels_need_their_overlap_stated(self):
        from test_evaluate_helpers import attention_decode

        hw = set_path(toy_hw(), "memory.dram.bandwidth", "4TB/s")
        with self.assertRaises(EvaluationError) as cm:
            evaluate(set_path(hw, "fusion.overlap", {}), wl_of(attention_decode(S=4096)))
        self.assertIn("fusion.overlap.attention", str(cm.exception))
        on = evaluate(hw, wl_of(attention_decode(S=4096)), include_latency=False)
        off = evaluate(set_path(hw, "fusion.overlap", {"attention": False}), wl_of(attention_decode(S=4096)),
                       include_latency=False)
        t_on, t_off = on.ops[0], off.ops[0]
        comp = sum(v for k, v in t_off.terms_s.items() if k.startswith("compute:"))
        mem = sum(v for k, v in t_off.terms_s.items() if k.startswith("memory:"))
        self.assertLess(rel(t_off.time_s, comp + mem), 1e-12)
        comp_on = sum(v for k, v in t_on.terms_s.items() if k.startswith("compute:"))   # mxu and vpu serialize
        mem_on = max(v for k, v in t_on.terms_s.items() if not k.startswith("compute:"))
        self.assertLess(rel(t_on.time_s, max(comp_on, mem_on)), 1e-12)
        self.assertIn("fusion.overlap", t_off.models["overlap"]["model"])

    def test_class_at_format_rates_and_energies_win(self):
        hw = set_path(set_path(toy_hw(), "compute.vpu.vector_rates", {"exp": 16, "exp:fp32": 4}),
                      "compute.vpu.energy_pj_per_vector_op", {"exp": 10.0, "exp:fp32": 40.0})
        op16 = Op("e16", "vector", "decode", 160.0, "bf16", vector_ops={"exp": 160.0})
        op32 = Op("e32", "vector", "decode", 160.0, "fp32", vector_ops={"exp": 160.0})
        r16, r32 = evaluate(hw, wl_of([op16])), evaluate(hw, wl_of([op32]))
        self.assertLess(rel(r16.step_time_s, 160 / 16 * 1e-9), 1e-12)
        self.assertLess(rel(r32.step_time_s, 160 / 4 * 1e-9), 1e-12)
        self.assertLess(rel(r32.energy_by_component["compute:vpu"], 160 * 40e-12), 1e-12)


class TestAssumptionsUsed(unittest.TestCase):
    def _hw(self):
        hw = set_path(toy_hw(), "memory.dram.assumptions", {
            "stream_efficiency": "1.0 is a test fixture value standing in for a measured copy bandwidth; "
                                 "replace with a STREAM measurement of the fixture memory"})
        hw = set_path(hw, "compute.mxu.assumptions", {
            "energy_pj_per_mac": "test fixture energies standing in for a synthesized MAC; replace with an "
                                 "OpenROAD power report of the PE"})
        hw = set_path(hw, "compute.vpu.assumptions", {
            "flops_per_cycle": "test fixture rate standing in for a measured vector throughput; replace "
                               "with a microbenchmark of the fixture vector unit"})
        return hw

    def test_used_records_only_with_elasticities(self):
        r = evaluate(self._hw(), wl_of([gemm("gemv", 1, N, K)]), assumption_sensitivity=True)
        by = {a["path"]: a for a in r.assumptions_used}
        # the GEMV never runs on the VPU: its assumption is not part of this result
        self.assertEqual(set(by), {"memory.dram.stream_efficiency", "compute.mxu.energy_pj_per_mac"})
        dram = by["memory.dram.stream_efficiency"]
        self.assertAlmostEqual(dram["d_log_toks"], 1.0, places=6)    # memory-bound: time ~ 1 / efficiency
        self.assertTrue(dram["exercised"])
        self.assertEqual(dram["value"], 1.0)
        mac = by["compute.mxu.energy_pj_per_mac"]
        self.assertEqual(mac["value"], 1.0)                          # one leaf (bf16) in the dict
        share = r.energy_by_component["compute:mxu"] / sum(r.energy_by_component.values())
        self.assertAlmostEqual(mac["d_log_tokj"], -share, delta=1e-3)
        self.assertEqual(r.validation_status["assumptions_exercised"], 2)
        self.assertIn("depends on 2 assumptions; largest: dram.stream_efficiency (+1.00 on tok/s)",
                      r.validation_status["line"])

    def test_glob_and_dict_keys_and_no_assumptions(self):
        hw = set_path(toy_hw(), "compute.vpu.energy_pj_per_vector_op", {"exp": 30.0, "add": 1.0})
        hw = set_path(hw, "compute.vpu.assumptions", {
            "energy_pj_per_vector_op.*": "fixture energies standing in for synthesized vector ops; replace with "
                                         "an OpenROAD power report of the lane"})
        op = Op("sm", "vector", "decode", 20.0, "bf16", vector_ops={"exp": 10.0, "add": 10.0})
        r = evaluate(hw, wl_of([op]), assumption_sensitivity=True)
        a = [x for x in r.assumptions_used if x["path"] == "compute.vpu.energy_pj_per_vector_op.*"]
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]["value"], {"energy_pj_per_vector_op.exp": 30.0, "energy_pj_per_vector_op.add": 1.0})
        self.assertAlmostEqual(a[0]["d_log_tokj"], -1.0, delta=1e-6)     # the op's only energy
        none = evaluate(toy_hw(), wl_of([gemm("gemv", 1, N, K)]))
        self.assertEqual(none.assumptions_used, [])
        self.assertIn("depends on no stated assumptions", none.validation_status["line"])
        lazy = evaluate(self._hw(), wl_of([gemm("gemv", 1, N, K)]))           # the default: listed, not derived
        self.assertTrue(all(x["d_log_tokj"] == "not computed (pass --sensitivity)" for x in lazy.assumptions_used))
        self.assertEqual(len(lazy.assumptions_used), 2)
        self.assertIn("run with --sensitivity", lazy.validation_status["line"])

    def test_per_op_mapper_backends_and_validation_line(self):
        r = evaluate(toy_hw(), tiny_decoder(layers=1))
        ops = {o.name: o for o in r.ops}
        self.assertEqual(ops["L0.qkv"].mapper, "analytic")
        self.assertEqual(ops["L0.qkv"].backends, {"memory": "fields"})
        self.assertEqual(ops["L0.norm1"].backends, {"vector": "roofline", "memory": "fields"})
        self.assertEqual(ops["L0.norm1"].mapper, "")
        self.assertIn("first-order-unvalidated 100% of kernel time", r.validation_status["line"])
        self.assertIn("validation:", r.format())

    @unittest.skipIf(TILE_SKIP, TILE_SKIP or "")
    def test_derived_link_activity_is_rederived(self):
        from dataclasses import replace

        from test_evaluate_helpers import FABRIC_TEST_KR4_STANDBY, fabric_test_hbm_circuit

        # Tokens per joule needs the HBM array energy and standby that the preset leaves open.
        hw = load_hw("fabric_hbm", patch=[FABRIC_TEST_KR4_STANDBY, fabric_test_hbm_circuit()])
        link = hw.links["logic_controller_to_bank"]
        link = replace(link, assumptions={**link.assumptions, "derive.activity": "Test the stated toggle probability."})
        hw = replace(hw, links={**hw.links, "logic_controller_to_bank": link})
        from noblewoods.evaluate import sensitivity

        wl = tiny_decoder(layers=1)
        opts = {"mapper": "analytic", "pin": {"cls:weight": "hbm", "cls:embedding_table": "hbm"},
                "exclude_terms": ("thermal",)}
        r = evaluate(hw, wl, **opts)
        path = "links.logic_controller_to_bank.derive.activity"
        by = {a["path"]: a for a in r.assumptions_used}
        self.assertEqual(by[path]["value"], 0.5)
        self.assertLess(sensitivity(hw, wl, params=[path], **opts)[path]["tokens_per_j"], 0.0)
        e_lo = set_path(hw, "links.logic_controller_to_bank.derive.activity", 0.25).links["logic_controller_to_bank"].energy_pj_per_bit
        self.assertLess(e_lo, hw.links["logic_controller_to_bank"].energy_pj_per_bit)
        paths = {a["path"] for a in stated_assumptions(hw)}
        self.assertIn("memory.hbm.channel_interleave_bytes", paths)


class TestYamlKeyAssumptions(unittest.TestCase):
    """An assumption on a YAML key that spec.py parses into another field (memory ``bandwidth`` /
    ``capacity``, interconnect ``link_bandwidth``) reaches Report.assumptions_used."""

    def test_yaml_keys_resolve_to_their_fields(self):
        import copy

        from test_evaluate_helpers import TOY

        from noblewoods.spec import hardware_from_dict
        d = copy.deepcopy(TOY)
        d["memory"][1]["assumptions"] = {"bandwidth": "datasheet peak, not measured", "capacity": "board option"}
        d["system"] = {"chips": 2, "interconnect": {"topology": "ring", "link_bandwidth": "50GB/s", "links_per_chip": 2,
                                                    "latency_us": 1.0, "assumptions": {"link_bandwidth": "borrowed"}}}
        hw = hardware_from_dict(d)
        got = {a["path"]: a["value"] for a in stated_assumptions(hw)}
        self.assertEqual(got, {"memory.dram.bandwidth": 100e9, "memory.dram.capacity": 8e9,
                               "system.interconnect.link_bandwidth": 50e9})
        r = evaluate(hw, wl_of([gemm("v", 1, 4096, 4096)]))          # 32 MiB of weights: DRAM is used
        self.assertIn("memory.dram.bandwidth", [a["path"] for a in r.assumptions_used])
        self.assertEqual(set_path(hw, "system.interconnect.link_bandwidth", "25GB/s")
                         .system.interconnect.link_bandwidth_bytes_per_s, 25e9)
        with self.assertRaises(KeyError):
            set_path(hw, "system.interconnect.bandwidth", "25GB/s")


class TestDatasheetPresets(unittest.TestCase):
    def test_h100_needs_its_unpublished_staging_reservation(self):
        with self.assertRaisesRegex(EvaluationError, "memory.hbm.staging_buffer_bytes.l2"):
            evaluate(load_preset("nvidia_h100_sxm"), tiny_decoder(layers=1), mapper="analytic")

    def test_h100_static_power_and_launch_overhead(self):
        # NVIDIA publishes no indexed HBM service, so the decoder runs without its embedding gather.
        r = evaluate(h100_test_hw(), without_gathers(tiny_decoder(layers=2)), mapper="analytic")
        self.assertGreater(r.energy_by_component["static"], 0.0)   # the measured module idle, charged once
        self.assertNotIn("compute.tensor_core.leakage_w", r.board_power_constraint["missing"])
        self.assertGreater(r.launch_overhead_s, 0.0)
        self.assertFalse(r.thermal_checked)
        self.assertEqual(r.thermal_constraint["status"], "unchecked")
        self.assertIn("thermal.max_w_per_mm2", r.thermal_constraint["missing"])
        self.assertEqual(r.board_power_constraint["status"], "unchecked")
        self.assertIn("memory.rf.energy_pj_per_bit", r.board_power_constraint["missing"])
        self.assertTrue(any(e.startswith("minimum kernel time") for e in r.excludes))
        self.assertTrue(any(e.startswith("software stack") for e in r.excludes))
        self.assertTrue(r.options["include_latency"])
        self.assertEqual(r.memory_completion["status"], "incomplete")
        # The 700 W module limit is kept but not applied while register-file energy is unpublished.
        self.assertIsNone(r.power_limit_w)
        self.assertEqual(r.board_power_constraint["limit_w_per_rank"], 700)
        paths = {a["path"] for a in r.assumptions_used}
        self.assertIn("compute.tensor_core.launch_overhead_us", paths)
        self.assertFalse(any("launch" in w for w in r.warnings))
        # The measured module idle covers the HBM PHY lane standby, so it is not a gap in the board power check.
        self.assertNotIn("links.hbm_phy.leakage_w_per_lane", r.board_power_constraint["missing"])
        # The module idle is a labelled estimate used by the run.
        self.assertIn("package.static_power_w", paths)
        g = evaluate(h100_test_hw(), without_gathers(tiny_decoder(layers=2)), mapper="analytic", launch_mode="graph",
                     assumption_sensitivity=False)
        self.assertLess(g.step_time_s, r.step_time_s)

    def test_tpu_thermal_unchecked_and_component_static_power_charged(self):
        hw = load_hw("google_tpu_v5e", overrides={"memory.hbm.stream_efficiency": 0.5,
                                                "memory.hbm.random_access_efficiency": 0.25})
        r = evaluate(hw, tiny_decoder(layers=1), mapper="analytic", assumption_sensitivity=False)
        self.assertFalse(r.thermal_checked)
        self.assertFalse(any(e.startswith("static power") for e in r.excludes))
        self.assertEqual(r.metric_coverage["idle_power"], ["links.hbm_phy.leakage_w_per_lane"])


class TestMapperSpotCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Twice:
            name = "twice_test"

            def __init__(self, **_):
                pass

            def map(self, op, unit, hw, home_levels):
                cyc = 2.0 * op.flops / 2.0 / 65536
                return MappingResult(cycles=cyc, utilization=0.5, accesses=declared_traffic(op, home_levels))

        class Stalled:
            """Compute cycles as the ideal mapper's, plus memory stalls in its cycles (Timeloop-like)."""
            name = "stalled_test"

            def __init__(self, **_):
                pass

            def map(self, op, unit, hw, home_levels):
                cyc = op.flops / 2.0 / 65536
                return MappingResult(cycles=3.0 * cyc, utilization=1 / 3, accesses=declared_traffic(op, home_levels),
                                     includes_memory_time=True, compute_cycles=cyc)

        register_mapper("twice_test", Twice)
        register_mapper("stalled_test", Stalled)
        register_mapper("absent_test", Twice, available=lambda: False)

    @classmethod
    def tearDownClass(cls):
        # Leave the process with only the native mappers, as later tests expect.
        from noblewoods.mappers.base import _AVAILABLE, _MAPPERS

        for name in ("twice_test", "stalled_test", "absent_test"):
            _MAPPERS.pop(name, None)
            _AVAILABLE.pop(name, None)

    def test_verify_mapper_reports_the_gap(self):
        hw = toy_hw()
        wl = tiny_decoder(layers=1)
        res = verify_mapper(hw, wl, "twice_test", 2, reference="ideal")
        self.assertEqual(len(res["shapes"]), 2)
        self.assertAlmostEqual(res["geomean_cycle_ratio"], 2.0, places=9)
        self.assertEqual(res["shapes"][0]["op"], "lm_head")            # largest matmul first
        self.assertIn("not installed", verify_mapper(hw, wl, "absent_test", 2)["status"])

    def test_like_is_compared_with_like(self):
        """Compute cycles exclude mapper stalls, and both evaluated kernels are DRAM-bound.

        The analytical arm's kernel lasts for its DRAM stream plus the causal
        drain of the last output beat into its on-die home after the last input
        arrives. A mapper with aggregate memory stalls does not expose its
        output beat release, so that arm lasts for its DRAM stream alone.
        """
        hw, wl = toy_hw(), tiny_decoder(layers=1)
        levels = {level.name: level for level in hw.memory}
        dram, sram = levels["dram"], levels["sram"]
        drain_s = sram.access_granularity_bytes / level_bandwidth(hw, sram)
        res = verify_mapper(hw, wl, "stalled_test", 2, reference="ideal")
        self.assertAlmostEqual(res["geomean_cycle_ratio"], 1.0, places=9)
        self.assertIn("compute-only", res["basis"])
        for row in res["shapes"]:
            hz = hw.unit(row["unit"]).freq_ghz * 1e9
            dram_cycles = row["ideal_bytes_by_level"]["dram"] / dram.bandwidth_bytes_per_s * hz
            self.assertGreater(dram_cycles, row["stalled_test_cycles"])
            self.assertGreater(drain_s * hz, 0.0)
            self.assertAlmostEqual(row["ideal_cycles_with_memory"], dram_cycles + drain_s * hz)
            self.assertAlmostEqual(row["stalled_test_cycles_with_memory"], dram_cycles)
            self.assertAlmostEqual(row["cycle_ratio_with_memory"], dram_cycles / (dram_cycles + drain_s * hz),
                                   places=12)

    def test_sweep_keeps_its_mapper_and_spot_checks(self):
        with tempfile.TemporaryDirectory() as d:
            optable = Path(d) / "t.json"
            save_workload(without_gathers(tiny_decoder(layers=1)), optable)
            out, _ = sweep({"name": "x", "models": [str(optable)],
                            "hardware": [{"ref": "nvidia_h100_sxm", "patch": H100_TEST_STAGING}],
                            "verify_mapper": {"mapper": "twice_test", "n": 1},
                            "options": {"assumption_sensitivity": False, "mapper": "analytic"}}, write=False)
        self.assertEqual(out["options"]["mapper"], "analytic")
        self.assertEqual(out["defaults_applied"], {"launch_mode": "eager"})   # no mapper default of its own
        mc = out["records"][0]["mapper_check"]
        self.assertEqual(mc["reference"], "analytic")
        self.assertEqual(len(mc["shapes"]), 1)
        with self.assertRaises(ValueError):
            sweep({"name": "y", "hardware": ["nvidia_h100_sxm"], "models": ["Qwen/Qwen3-0.6B"],
                   "scenarios": [{"phase": "decode", "batch": 1}]}, write=False)


class TestScenarioRequired(unittest.TestCase):
    def test_cli_needs_phase_batch_seq_for_a_config_model(self):
        from noblewoods.cli import main

        cfg = ROOT / "tests" / "fixtures" / "hf_configs" / "qwen3_0p6b"
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(io.StringIO()):
                main(["run", "--hw", "nvidia_h100_sxm", "--model", str(cfg), "--batch", "1", "--no-json"])
        self.assertIn("--phase", str(cm.exception))
        self.assertIn("--seq", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
