"""Findings of the independent time-accounting review (routed by the lead), one class each."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import TOY, attention_decode, gemm, toy_hw, wl_of  # noqa: E402

from noblewoods.evaluate import evaluate, set_path  # noqa: E402


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


class TestF1PerKernelIssue(unittest.TestCase):
    """F1: an IR kernel the stack runs as n GPU kernels is issued one kernel at a time, each running
    t/n once issued (the async-launch contract, as validation/gpu/a100_match/steps.py issues one
    Launch per kernel), not as one block after all n launches."""

    def test_four_kernels_issue_and_run_interleaved(self):
        hw = set_path(toy_hw(), "compute.mxu.launch_overhead_us", 10.0)
        prof = {"name": "s", "ops": {"default": {"kernels": 4, "bytes_factor": 1.0, "kernel_us": 10.0}}}
        r = evaluate(hw, wl_of([gemm("t", 1, 8, 8)]), stack=prof, exclude_terms=("min_kernel",))
        t = r.ops[0].time_s                                   # 40 us fixed + a tiny modelled part
        # issues at 10, 20, 30, 40 us; each t/4 (10.1 us, longer than a launch) runs once issued and once
        # the previous one is done, so they chain from the first issue: 10 us + t
        self.assertLess(rel(r.step_time_s, 10e-6 + t), 1e-9)
        self.assertLess(r.step_time_s, 51e-6)                 # the block model gave 80 us

    def test_expected_counts_issue_in_slices(self):
        hw = set_path(toy_hw(), "compute.mxu.launch_overhead_us", 10.0)
        prof = {"name": "s", "ops": {"default": {"kernels": 1.5, "bytes_factor": 1.0, "kernel_us": 10.0}}}
        r = evaluate(hw, wl_of([gemm("t", 1, 8, 8)]), stack=prof, exclude_terms=("min_kernel",))
        t = r.ops[0].time_s                                   # 15 us fixed + a tiny modelled part
        # 2 slices of 0.75 launch (7.5 us) each: issued at 7.5 and 15 us, each runs t/2 (7.6 us): 7.5 us + t
        self.assertLess(rel(r.step_time_s, 7.5e-6 + t), 1e-9)
        self.assertLess(rel(r.host_issue_s, 15e-6), 1e-12)


class TestF4F6SerialLinks(unittest.TestCase):
    """F4: in a serial kernel the links keep their clock under a compute-only power limit (f_off),
    as the reported link term does. F6: a level reached through a tuple link path no longer crashes."""

    def _hw(self):
        hw = toy_hw()
        hw = set_path(hw, "links.phy.lanes", 80)
        hw = set_path(hw, "links.phy.lane_rate_gbps", 1.0)
        hw = set_path(hw, "links.phy.wires_per_bit", 1)                # 80 lanes x 1 Gb/s = 10 GB/s
        return set_path(hw, "memory.dram.link", ["phy"])               # a tuple path

    def test_tuple_path_and_link_clock(self):
        wl = wl_of([gemm("v", 1, 4096, 4096)])                         # 32 MiB of weights from DRAM
        free = evaluate(self._hw(), wl, overlap=False, include_latency=False)
        link_s = free.ops[0].terms_s["link:phy"]
        self.assertLess(rel(link_s, 4096 * 4096 * 2 / 10e9), 1e-3)
        limit = 0.5 * free.power_w
        r = evaluate(set_path(self._hw(), "package.power_limit_w", limit), wl, overlap=False, include_latency=False)
        op = r.ops[0]
        self.assertLess(r.effective_clock_ghz["mxu"], 1.0)
        self.assertLess(rel(op.terms_s["link:phy"], link_s), 1e-12)     # the link term keeps its clock
        comp = op.terms_s["compute:mxu"]
        # serial: compute, the DRAM stream capped by its (slower) link at the link's own clock, then the
        # independent SRAM stream of x and y
        self.assertLess(rel(op.time_s, comp + link_s + op.terms_s["memory:sram"]), 1e-9)


class TestF3StalledMapperCycles(unittest.TestCase):
    """F3: a mapper whose cycles include memory stalls (Timeloop, calibrated) reports its compute
    cycles apart; under a compute-only clock drop or a stack compute efficiency only that part slows.
    A memory-bound GEMV under a power limit keeps its memory-bound time."""

    @classmethod
    def setUpClass(cls):
        from noblewoods.mappers import MappingResult, declared_traffic, register_mapper

        class Stalled:
            name = "stalled_f3_test"

            def __init__(self, **_):
                pass

            def map(self, op, unit, hw, home_levels):
                cc = op.flops / 2.0 / 65536                      # compute cycles at the toy array's peak
                return MappingResult(cycles=10 * cc, utilization=0.1, accesses=declared_traffic(op, home_levels),
                                     includes_memory_time=True, compute_cycles=cc)

        register_mapper("stalled_f3_test", Stalled)

    def test_stalls_do_not_follow_the_compute_clock(self):
        wl = wl_of([gemm("v", 64, 1024, 1024)])
        hw = set_path(toy_hw(), "compute.mxu.vf_curve", ((0.5, 0.7), (1.0, 1.0)))
        free = evaluate(hw, wl, mapper="stalled_f3_test")
        t0 = free.ops[0].terms_s["compute:mxu"]
        # on a V-f curve the clock can drop to meet the limit while a 10x-stalled kernel keeps its
        # stalled time (energy per op falls with V^2); dividing the stalls by f would slow it
        r = evaluate(set_path(hw, "package.power_limit_w", 0.6 * free.power_w), wl, mapper="stalled_f3_test")
        self.assertLess(r.effective_clock_ghz["mxu"], 1.0)
        self.assertLess(rel(r.ops[0].terms_s["compute:mxu"], t0), 1e-9)
        prof = {"name": "s", "ops": {"default": {"kernels": 1, "bytes_factor": 1.0, "compute_efficiency": 0.5}}}
        e = evaluate(toy_hw(), wl, mapper="stalled_f3_test", stack=prof)
        self.assertLess(rel(e.ops[0].terms_s["compute:mxu"], t0), 1e-9)    # 2x the compute part, still < stalls


class TestF5UnfusedOverlapRule(unittest.TestCase):
    """F5: an unfused vector op takes its structural kind's overlap rule and path launch cost, not
    its (unfused) group's suffix; a kind with no rule is named in a warning, not assumed silently."""

    def test_unfused_softmax_uses_the_softmax_rule(self):
        import copy

        from noblewoods.spec import hardware_from_dict
        d = copy.deepcopy(TOY)
        d["fusion"] = {"patterns": ["none"], "overlap": {"attention": True, "softmax": False, "norm": True},
                       "launch_overhead_us": {"attention": 50.0}}
        d["compute"][1]["launch_overhead_us"] = 1.0
        hw = hardware_from_dict(d)
        r = evaluate(hw, wl_of(attention_decode(4096)))         # group L0.attention, unfused on this hw
        sm = next(o for o in r.ops if o.name == "softmax")
        others = [v for k, v in sm.terms_s.items() if not k.startswith("compute:")]
        comp = sum(v for k, v in sm.terms_s.items() if k.startswith("compute:"))
        self.assertGreater(sm.time_s, max([comp] + others) * (1 + 1e-9))   # serial (softmax False), not overlapped
        self.assertLess(r.host_issue_s, 50e-6)                   # the attention path's 50 us launch not charged

    def test_a_missing_rule_is_named(self):
        import copy

        from noblewoods.spec import hardware_from_dict
        d = copy.deepcopy(TOY)
        d["fusion"] = {"patterns": ["none"], "overlap": {"attention": True}}
        r = evaluate(hardware_from_dict(d), wl_of(attention_decode(256)))
        self.assertTrue(any("fusion.overlap not stated for softmax" in w for w in r.warnings), r.warnings)


class TestSmallerTimeFindings(unittest.TestCase):
    """Staging copies follow adjusted home reads; layer_experts counts only weight matmuls; the
    kernel-side fixed times slow with a uniform thermal throttle."""

    def test_staging_copy_follows_gather_reuse(self):
        from noblewoods.ir import Access, Op, Tensor
        hw = set_path(set_path(set_path(toy_hw(), "memory.dram.access_granularity_bytes", 32),
                               "memory.dram.gather_reuse_level", "sram"), "memory.dram.staged_through", ["sram"])
        tab = Tensor("table", "embedding_table", 50_000, "bf16")
        out = Tensor("rows", "activation", 1000 * 128, "bf16", False)
        op = Op("g", "gather", "decode", 0.0, "bf16", (Access(tab, 1000 * 128), Access(out, 0.0, out.bytes)),
                gather_rows=1000, gather_row_bytes=128)
        r = evaluate(hw, wl_of([op]), pin={"table": "dram"}, mapper="analytic").ops[0]
        self.assertEqual(r.bytes_by_level["dram"], 50_000)               # the table once
        # SRAM: the staging copy of those 50 kB (written and read) plus the 128 kB output
        self.assertEqual(r.bytes_by_level["sram"], 2 * 50_000 + 1000 * 128)

    def test_layer_experts_ignores_attention(self):
        from noblewoods.ir import Access, Op, Tensor
        exp = gemm("experts", 4, 256, 256, layer=0)
        exp = Op(exp.name, exp.kind, exp.phase, exp.flops * 8, exp.compute_fmt, exp.accesses, m=4, n=256, k=256,
                 count=8, layer=0)
        q = Tensor("q", "activation", 64 * 128 * 2, "bf16", False)
        kc = Tensor("k", "kv_cache", 64 * 1024 * 128 * 2, "bf16", False)
        sc = Tensor("s", "activation", 64 * 1024 * 2, "bf16", False)
        qk = Op("qk", "matmul", "decode", 2.0 * 64 * 1024 * 128, "bf16",
                (Access(q, q.bytes), Access(kc, kc.bytes), Access(sc, 0.0, sc.bytes)), m=1, n=1024, k=128, count=64,
                layer=0)
        comb = Op("combine", "vector", "decode", 1024.0, "bf16", (Access(sc, 2048), Access(q, 0.0, 2048)),
                  vector_ops={"add": 1024}, layer=0)
        prof = {"name": "s", "ops": {"default": {"kernels": 1, "bytes_factor": 1.0},
                                     "elementwise": {"kernels": 1, "bytes_factor": 1.0, "calls": "layer_experts"}}}
        r = evaluate(toy_hw(), wl_of([exp, qk, comb]), stack=prof)
        self.assertEqual(r.kernels_per_step, 1 + 1 + 8)                 # 8 experts, not 64 heads

    def test_fixed_times_slow_with_a_uniform_throttle(self):
        prof = {"name": "s", "ops": {"default": {"kernels": 1, "bytes_factor": 1.0, "kernel_us": 100.0}}}
        wl = wl_of([gemm("g", 2048, 2048, 2048)])
        free = evaluate(toy_hw(), wl, stack=prof)
        hot = set_path(toy_hw(), "thermal.max_w_per_mm2", 0.5 * free.power_density_w_mm2)
        r = evaluate(hot, wl, stack=prof, backends={"thermal": "w_per_mm2"})
        f = r.throttle_factor
        self.assertLess(f, 1.0)
        self.assertLess(rel(r.ops[0].terms_s["kernel_fixed"], 100e-6 / f), 1e-9)


class TestHostDeviceOverlap(unittest.TestCase):
    """The async-launch contract: host dispatch (launch_overhead_us / stack host_us) and device time
    (the kernel's own time, incl. the stack's per-kernel fixed GPU time) overlap, never add: N
    independent kernels of device time d issued at host cost h take h + N d when the device is the
    bottleneck (d >= h), and N h + d when the host is (h > d)."""

    def _run(self, host_us, fixed_us, n=8):
        hw = set_path(toy_hw(), "compute.vpu.launch_overhead_us", host_us)
        ops = []
        for i in range(n):
            from noblewoods.ir import Access, Op, Tensor
            x = Tensor(f"x{i}", "activation", 64, "bf16", False)
            y = Tensor(f"y{i}", "activation", 64, "bf16", False)
            ops.append(Op(f"e{i}", "vector", "decode", 32.0, "bf16", (Access(x, 64), Access(y, 0.0, 64)),
                          vector_ops={"add": 32}))
        prof = {"name": "s", "ops": {"default": {"kernels": 1, "bytes_factor": 1.0, "kernel_us": fixed_us}}}
        return evaluate(hw, wl_of(ops), stack=prof, overlap=True)

    def test_device_bound(self):
        r = self._run(host_us=2.0, fixed_us=10.0)
        d = r.ops[0].time_s                                       # 10 us fixed + a tiny modelled part
        self.assertLess(rel(r.step_time_s, 2e-6 + 8 * d), 1e-9)
        self.assertLess(rel(r.host_issue_s, 8 * 2e-6), 1e-12)

    def test_host_bound(self):
        r = self._run(host_us=10.0, fixed_us=2.0)
        d = r.ops[0].time_s
        self.assertLess(rel(r.step_time_s, 8 * 10e-6 + d), 1e-9)
        self.assertLess(r.gpu_busy_fraction, 0.5)


if __name__ == "__main__":
    unittest.main()
