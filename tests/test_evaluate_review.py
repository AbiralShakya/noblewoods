"""Regression tests for the independent review of the evaluator (REVIEW.md items A1-A7, B, C).
Every expected number is computed by hand in the test."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import TOY, gemm, toy_hw, wl_of  # noqa: E402

from noblewoods.evaluate import (EvaluationError, apply_overrides, evaluate, set_path)  # noqa: E402
from noblewoods.ir import Access, Op, Tensor  # noqa: E402
from noblewoods.mappers import default_mapper_name  # noqa: E402
from noblewoods.run import pareto_front  # noqa: E402
from noblewoods.spec import hardware_from_dict  # noqa: E402

MiB = 2 ** 20


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


def attention_layer(layer: int, S: int, heads: int, scores: Tensor, probs: Tensor, kv: Tensor):
    """QK^T -> softmax -> PV in group L{layer}.attention, reusing one scores/probs buffer per layer."""
    G = heads
    q = Tensor(f"L{layer}.q", "activation", G * 128 * 2, "bf16", False)
    o = Tensor(f"L{layer}.o", "activation", G * 128 * 2, "bf16", False)
    grp = f"L{layer}.attention"
    n = G * S
    return [
        Op(f"L{layer}.qk", "matmul", "decode", 2.0 * G * S * 128, "bf16",
           (Access(q, q.bytes), Access(kv, kv.bytes / 2), Access(scores, 0.0, scores.bytes)),
           m=1, n=S, k=128, count=G, fusion_group=grp),
        Op(f"L{layer}.softmax", "vector", "decode", 4.0 * n, "bf16",
           (Access(scores, scores.bytes), Access(probs, 0.0, probs.bytes)),
           vector_ops={"compare": n, "exp": n, "add": n, "div": n}, m=G, n=S, fusion_group=grp),
        Op(f"L{layer}.pv", "matmul", "decode", 2.0 * G * S * 128, "bf16",
           (Access(probs, probs.bytes), Access(kv, kv.bytes / 2), Access(o, 0.0, o.bytes)),
           m=1, n=128, k=S, count=G, fusion_group=grp),
    ]


class TestA1FusionPerOccurrence(unittest.TestCase):
    def _wl(self, S=32768, heads=32, layers=2):
        scores = Tensor("buf.scores", "activation", heads * S * 2, "bf16", False, transient=True)
        probs = Tensor("buf.probs", "activation", heads * S * 2, "bf16", False, transient=True)
        ops = []
        for L in range(layers):
            kv = Tensor(f"L{L}.kv", "kv_cache", 2 * heads * S * 128 * 2, "bf16", False)
            ops += attention_layer(L, S, heads, scores, probs, kv)
        return wl_of(ops)

    def test_buffers_reused_across_layers_stay_fused(self):
        hw = set_path(set_path(toy_hw(), "memory.sram.capacity", "1MiB"), "memory.dram.bandwidth", "4TB/s")
        r = evaluate(hw, self._wl(), mapper_options={"reuse_traffic": False})
        homes = {x.tensor: (x.level, x.reason) for x in r.residency}
        # 2 MiB of scores per layer never reach DRAM, take no capacity, and no materialization warning
        kv_bytes = 2 * (2 * 32 * 32768 * 128 * 2)
        dram = next(lv for lv in r.levels if lv.name == "dram")
        self.assertEqual(dram.bytes_moved, kv_bytes)                  # only the KV caches come from DRAM
        self.assertIn("transient", homes["buf.scores"][1])
        self.assertFalse(any("materialized" in w for w in r.warnings))
        self.assertEqual([o.kind for o in r.ops], ["fused", "fused"])

    def test_a_value_read_outside_its_group_is_materialized_and_warned(self):
        wl = self._wl(S=4096, layers=1)
        probs = next(a.tensor for a in wl.ops[1].accesses if a.write_bytes > 0)
        wl.ops.append(Op("peek", "vector", "decode", 1.0, "bf16", (Access(probs, probs.bytes),),
                         vector_ops={"add": 1.0}))
        r = evaluate(toy_hw(), wl, mapper_options={"reuse_traffic": False})
        self.assertTrue(any("materialized" in w and "buf.probs" in w for w in r.warnings))
        self.assertEqual({x.tensor: x.level for x in r.residency}["buf.probs"], "sram")   # has a home now

    def test_fused_transients_live_in_the_unit_local_level(self):
        d = {**TOY, "memory": [{"name": "regs", "capacity": "256KiB", "bandwidth": "100TB/s",
                                "energy_pj_per_bit": 0.01, "stream_efficiency": 1.0, "scope": "per_unit"}]
             + [dict(m, staged_through=[]) for m in TOY["memory"]],
             "meta": {**TOY["meta"], "residency": {"allowed_classes": {"regs": []}}}}
        hw = hardware_from_dict(d)
        r = evaluate(hw, self._wl(S=4096, layers=1), mapper_options={"reuse_traffic": False})
        regs = next(lv for lv in r.levels if lv.name == "regs")
        score_bytes = 32 * 4096 * 2
        self.assertEqual(regs.bytes_moved, 4 * score_bytes)            # scores + probs, written and read once
        self.assertEqual(regs.used_bytes, 0.0)


class TestA2PipelineInputs(unittest.TestCase):
    def test_rank_local_decode_does_not_stand_in_for_a_pipeline(self):
        hw = set_path(toy_hw(), "system.chips", 4)
        op = gemm("g", 1, 4096, 4096)
        for microbatches in (1, 4):
            with self.assertRaisesRegex(EvaluationError, r"workload.parallelism.pp.*every pipeline stage"):
                evaluate(hw, wl_of([op], parallelism={"pp": 4, "microbatches": microbatches}))

    def test_rank_local_training_requires_pipeline_graph(self):
        hw = set_path(toy_hw(), "system.chips", 4)
        op = Op("g", "matmul", "train_fwd", 2.0 * 64 ** 3, "bf16", m=64, n=64, k=64)
        with self.assertRaisesRegex(EvaluationError, r"workload.parallelism.pp.*every pipeline stage"):
            evaluate(hw, wl_of([op], parallelism={"pp": 4, "microbatches": 8}))


class TestA3CommOverlapRespectsData(unittest.TestCase):
    def _hw(self):
        d = {**TOY, "system": {"chips": 2, "interconnect": {"topology": "ring", "link_bandwidth": "1GB/s",
                                                            "links_per_chip": 1, "latency_us": 1.0,
                                                            "energy_pj_per_bit": 1.0}}}
        return hardware_from_dict(d)

    def test_consumer_of_an_all_reduce_waits_for_it(self):
        y = Tensor("y", "activation", 1e6, "bf16", False)
        a = Op("a", "vector", "decode", 256.0, "bf16", (Access(y, 0.0, y.bytes),), vector_ops={"add": 256.0})
        ar = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=1e6)
        uses = Op("uses_y", "vector", "decode", 256.0, "bf16", (Access(y, y.bytes),), vector_ops={"add": 256.0})
        z = Tensor("z", "activation", 1e3, "bf16", False)
        other = Op("other", "vector", "decode", 256.0, "bf16", (Access(z, 0.0, z.bytes),), vector_ops={"add": 256.0})
        wl = wl_of([a, ar, other, uses], parallelism={"tp": 2}, collectives={"ar": {"group_size": 2,
                                                                                     "payload_bytes": 1e6}})
        r = evaluate(self._hw(), wl, comm_overlap=True)
        st = {o.name: (o.start_s, o.start_s + o.time_s) for o in r.ops}
        self.assertLess(st["other"][0], st["ar"][1])          # independent work overlaps the all-reduce
        self.assertGreaterEqual(st["uses_y"][0], st["ar"][1])  # the reader of its output does not


class TestA4PathAndStaging(unittest.TestCase):
    def _staged_hw(self):
        d = {**TOY, "memory": [{"name": "vmem", "capacity": "16MiB", "bandwidth": "8TB/s", "energy_pj_per_bit": 0.5,
                                "stream_efficiency": 1.0},
                               {"name": "hbm", "capacity": "8GB", "bandwidth": "100GB/s", "energy_pj_per_bit": 4.0,
                                "stream_efficiency": 1.0, "location": "off_package", "link": ["phy", "xing"],
                                "io_included": True, "staged_through": ["vmem"]}],
             "links": {"phy": {"kind": "offchip", "energy_pj_per_bit": 1.0, "activity": 0.5},
                       "xing": {"kind": "wire_2d", "energy_pj_per_bit": 0.25, "activity": 0.5}}}
        return hardware_from_dict(d)

    def test_staging_level_and_every_link_on_the_path_are_charged(self):
        W = 4096 * 4096 * 2
        r = evaluate(self._staged_hw(), wl_of([gemm("gemv", 1, 4096, 4096)]), mapper_options={"reuse_traffic": False})
        e = r.energy_by_component
        self.assertLess(rel(e["memory:hbm"], W * 8 * 4e-12), 1e-12)
        self.assertLess(rel(e["link:phy"], W * 8 * 1e-12), 1e-12)
        self.assertLess(rel(e["link:xing"], W * 8 * 0.25e-12), 1e-12)
        vmem = next(lv for lv in r.levels if lv.name == "vmem")
        self.assertEqual(vmem.bytes_moved, 2 * W + 2 * 4096 * 2)         # weights written + read, x and y
        self.assertTrue(r.terms["staging"])
        off = evaluate(self._staged_hw(), wl_of([gemm("gemv", 1, 4096, 4096)]), exclude_terms=["staging"],
                       mapper_options={"reuse_traffic": False})
        self.assertFalse(off.terms["staging"])
        self.assertEqual(next(lv for lv in off.levels if lv.name == "vmem").bytes_moved, 2 * 4096 * 2)

    def test_weight_stationary_rereads_and_partial_sums(self):
        # M=64, K=N=1024 on 256x256 WS: input re-streamed ceil(1024/256) = 4 times (3 extra);
        # partial sums over ceil(1024/256) = 4 K-folds: 3 read-modify-writes of 64 x 1024 fp32.
        hw = set_path(toy_hw(), "memory.dram.bandwidth", "4TB/s")
        base = evaluate(hw, wl_of([gemm("g", 64, 1024, 1024)]), mapper_options={"reuse_traffic": False})
        r = evaluate(hw, wl_of([gemm("g", 64, 1024, 1024)]))
        sram = lambda x: next(lv.bytes_moved for lv in x.levels if lv.name == "sram")
        a_bytes, psum = 64 * 1024 * 2, 64 * 1024 * 4
        self.assertEqual(sram(r) - sram(base), 3 * a_bytes + 3 * 2 * psum)


class TestA6VectorClasses(unittest.TestCase):
    def test_no_fallback_from_element_ops_to_the_flop_rate(self):
        hw = set_path(toy_hw(), "compute.vpu.vector_rates", {"fma": 256})
        op = Op("sm", "vector", "decode", 10.0, "bf16", vector_ops={"exp": 10.0})
        with self.assertRaises(EvaluationError) as cm:
            evaluate(hw, wl_of([op]))
        self.assertIn("exp", str(cm.exception))

    def test_flop_energy_fallback_counts_an_fma_as_two_flops(self):
        hw = set_path(toy_hw(), "compute.vpu.energy_pj_per_flop", 2.0)
        op = Op("f", "vector", "decode", 2e9, "bf16", vector_ops={"fma": 1e9})
        r = evaluate(hw, wl_of([op]))
        self.assertLess(rel(r.energy_by_component["compute:vpu"], 1e9 * 2 * 2.0e-12), 1e-12)
        hw2 = set_path(hw, "compute.vpu.energy_pj_per_vector_op", {})
        r2 = evaluate(hw2, wl_of([Op("e", "vector", "decode", 1.0, "bf16", vector_ops={"exp": 1.0})]))
        self.assertEqual(r2.energy_by_component.get("compute:vpu", 0.0), 0.0)   # never priced from the FLOP energy
        self.assertTrue(any("vpu.energy_pj_per_vector_op.exp" in w for w in r2.warnings))

    def test_classes_route_to_the_unit_that_lists_them(self):
        d = {**TOY, "compute": TOY["compute"] + [{"name": "sfu", "kind": "vector", "count": 1, "freq_ghz": 1.0,
                                                  "vector_rates": {"exp": 4}, "energy_pj_per_vector_op": {"exp": 9.0},
                                                  "executes": []}]}
        d["compute"][1] = dict(d["compute"][1], vector_rates={"add": 256}, energy_pj_per_vector_op={})
        hw = hardware_from_dict(d)
        op = Op("sm", "vector", "decode", 2048.0, "bf16", vector_ops={"exp": 1024.0, "add": 1024.0})
        r = evaluate(hw, wl_of([op]))
        self.assertEqual(sorted(r.ops[0].units), ["sfu", "vpu"])
        self.assertLess(rel(r.ops[0].terms_s["compute:sfu"], 1024 / 4 * 1e-9), 1e-12)
        self.assertLess(rel(r.energy_by_component["compute:sfu"], 1024 * 9e-12), 1e-12)


class TestA7CacheAliasing(unittest.TestCase):
    def test_in_place_op_after_an_out_of_place_op_keeps_its_traffic(self):
        hw = set_path(toy_hw(), "compute.vpu.efficiency", {"vector": 1.0})
        h, r_, out_, g = (Tensor(n, "activation", 2048, "bf16", False) for n in ("h", "r", "out", "g"))
        add1 = Op("add1", "vector", "decode", 1024.0, "bf16", (Access(h, 2048), Access(r_, 2048),
                                                               Access(out_, 0.0, 2048)), vector_ops={"add": 1024.0})
        add2 = Op("add2", "vector", "decode", 1024.0, "bf16", (Access(g, 2048), Access(r_, 2048),
                                                               Access(g, 0.0, 2048)), vector_ops={"add": 1024.0})
        alone = evaluate(hw, wl_of([add2]), mapper="calibrated")
        after = evaluate(hw, wl_of([add1, add2]), mapper="calibrated")
        self.assertEqual(alone.ops[0].bytes_by_level, after.ops[1].bytes_by_level)


class TestSoftwarePathContracts(unittest.TestCase):
    """c7673c9: FusionSpec.overlap row-length rules, FusionSpec.launch_overhead_us per pattern, and a
    vector backend that returns a dict (backends/vector_roofline style) through the registry."""

    def _softmax(self, n_row):
        rows = 64
        x = Tensor("x", "activation", rows * n_row * 2, "bf16", False)
        y = Tensor("y", "activation", rows * n_row * 2, "bf16", False)
        c = rows * n_row
        return Op("sm", "vector", "decode", 4.0 * c, "bf16", (Access(x, x.bytes), Access(y, 0.0, y.bytes)),
                  vector_ops={"compare": c, "exp": c, "add": c, "div": c}, m=rows, n=n_row)

    def test_overlap_rules_follow_the_row_length(self):
        hw = set_path(toy_hw(), "fusion.overlap", {"softmax": ((1024, True), (None, False))})
        short = evaluate(hw, wl_of([self._softmax(512)]), include_latency=False)
        long_ = evaluate(hw, wl_of([self._softmax(4096)]), include_latency=False)
        for r, ov in ((short, True), (long_, False)):
            t = r.ops[0].terms_s
            comp = sum(v for k, v in t.items() if k.startswith("compute:"))
            mem = sum(v for k, v in t.items() if k.startswith("memory:"))
            self.assertLess(rel(r.ops[0].time_s, max(comp, mem) if ov else comp + mem), 1e-12)
            self.assertIn("fusion.overlap of 'softmax'", r.ops[0].models["overlap"]["model"])

    def test_launch_overhead_per_software_path(self):
        hw = set_path(set_path(toy_hw(), "compute.vpu.launch_overhead_us", 5.0), "fusion.launch_overhead_us",
                      {"softmax": 12.0})
        r = evaluate(hw, wl_of([self._softmax(512)]), include_latency=False)
        self.assertLess(rel(r.launch_overhead_s, 12e-6), 1e-9)

    def test_dict_vector_backend_is_a_registry_swap(self):
        from noblewoods.backends import register_backend

        class DictRoofline:
            name, validation, model = "dict_test", "first-order-unvalidated", "returns a dict"

            def __init__(self, **_):
                pass

            def vector_op_cost(self, op, unit, hw, home_levels):
                return {"time_s": 1.0, "compute_s": 2e-6, "compute_s_by_unit": {unit.name: 2e-6},
                        "compute_s_by_class": {"exp": 2e-6}, "energy_j": 3e-9, "energy_missing_classes": [],
                        "bytes_by_level": {}, "excludes": []}

        register_backend("vector", "dict_test", DictRoofline)
        r = evaluate(toy_hw(), wl_of([self._softmax(512)]), backends={"vector": "dict_test"})
        self.assertLess(rel(r.ops[0].terms_s["compute:vpu"], 2e-6), 1e-12)   # its total time_s is not used
        self.assertLess(rel(r.energy_by_component["compute:vpu"], 3e-9), 1e-12)
        self.assertEqual(r.ops[0].bound_by, "compute:vpu:exp")

    def test_merged_vector_roofline_gives_the_same_report(self):
        """backends/vector_roofline.vector_op_cost (merged 8a7a46a) behind the registry gives the built-in's
        numbers, including the FLOP-energy pricing of an 'add' that has no per-class energy (TOY's VPU)."""
        try:
            from noblewoods.backends import vector_roofline as vr
        except ImportError:
            self.skipTest("noblewoods.backends.vector_roofline is not in this tree")
        from noblewoods.backends import builtin, register_backend

        class Merged:
            name, validation, model = "vector_roofline_test", "first-order-unvalidated", "vector_op_cost"

            def __init__(self, **_):
                self._b = builtin.Roofline()

            def vector_op_cost(self, op, unit, hw, home_levels):   # it prices kind 'vector' only
                if op.kind != "vector" or not op.vector_ops:
                    return self._b.vector_op_cost(op, unit, hw, home_levels)
                return vr.vector_op_cost(op, unit, hw, home_levels, overlap=True, launch_overhead_us=float())

        register_backend("vector", "vector_roofline_test", Merged)
        hw = set_path(toy_hw(), "compute.vpu.vector_rates.exp", 16)
        for wl in (wl_of([self._softmax(512)]), wl_of([self._softmax(4096), gemm("g", 8, 256, 256)])):
            a = evaluate(hw, wl)
            b = evaluate(hw, wl, backends={"vector": "vector_roofline_test"})
            self.assertLess(rel(b.step_time_s, a.step_time_s), 1e-12)
            self.assertEqual(sorted(a.energy_by_component), sorted(b.energy_by_component))
            for k, v in a.energy_by_component.items():
                self.assertLess(rel(b.energy_by_component[k], v), 1e-12, k)
            self.assertEqual([o.bound_by for o in a.ops], [o.bound_by for o in b.ops])


class TestSystemTokens(unittest.TestCase):
    """ir.py: Workload.tokens_per_step is SYSTEM-wide (all dp replicas); the ops are one chip's share."""

    def _wl(self, **meta):
        w = wl_of([gemm("g", 8, 256, 256)])
        w.batch, w.tokens_per_step = 8, 32                       # 8 per replica, 4 replicas
        w.meta.update({"parallelism": {"dp": 4}, "scenario": {"phase": "decode", "batch": 32}}, **meta)
        return w

    def _hw(self, chips):
        return set_path(toy_hw(), "system.chips", chips)

    def test_tokens_per_step_is_not_multiplied_by_dp_again(self):
        r = evaluate(self._hw(4), self._wl())
        self.assertEqual(r.tokens_per_step, 32)
        self.assertLess(rel(r.tokens_per_s, 32 / r.step_time_s), 1e-12)
        self.assertLess(rel(r.tokens_per_j, 32 / (4 * r.chip_energy_j)), 1e-12)   # 4 chips' energy
        self.assertEqual((r.batch, r.batch_system, r.dp_replicas), (8, 32, 4))
        self.assertIn("B=32 system (8 per replica x 4 replicas)", r.format())
        self.assertEqual(r.summary()["batch_per_replica"], 8)

    def test_a_pre_contract_per_replica_count_is_flagged(self):
        w = self._wl(tokens_per_step_system=32)
        w.tokens_per_step = 8                                    # old builders: one replica's tokens
        r = evaluate(self._hw(4), w)
        self.assertEqual(r.tokens_per_step, 32)
        self.assertTrue(any("system-wide" in x for x in r.warnings))

    def test_train_is_a_full_training_step(self):
        op = Op("g", "matmul", "train", 2.0 * 64 ** 3, "bf16", m=64, n=64, k=64)
        w = wl_of([op], parallelism={"microbatches": 4})
        w.phase = "train"
        r = evaluate(self._hw(2), w)
        self.assertEqual(r.phase, "train")
        self.assertAlmostEqual(r.pipeline["bubble_factor"], 1.0)


class TestStallAttribution(unittest.TestCase):
    def test_mapper_cycles_that_include_memory_stalls_are_labelled_by_their_memory_level(self):
        """A mapper whose cycles include memory stalls (Timeloop) reports compute_cycles; a kernel
        whose time is the stall is memory-bound, not 'compute' (seen on H100 B=64 decode)."""
        from noblewoods.mappers import MappingResult, declared_traffic
        from noblewoods.mappers.base import transfer_times

        class Stalled:
            name = "stalled_test"

            def map(self, op, unit, hw, home_levels):
                acc = declared_traffic(op, home_levels)
                cyc = max(transfer_times(hw, acc, 1.0).values()) * unit.freq_ghz * 1e9
                return MappingResult(cycles=cyc, utilization=0.01, accesses=acc, includes_memory_time=True,
                                     compute_cycles=0.01 * cyc)

        r = evaluate(toy_hw(), wl_of([gemm("g", 1, 4096, 4096)]), mapper=Stalled())
        self.assertEqual(r.ops[0].bound_by, "memory:dram")
        self.assertLess(rel(r.ops[0].time_s, r.ops[0].terms_s["compute:mxu"]), 1e-12)   # the time is unchanged


class TestBandCFixes(unittest.TestCase):
    def test_low_level_matmul_default_uses_the_analytic_baseline(self):
        self.assertEqual(default_mapper_name("matmul"), "analytic")
        self.assertEqual(default_mapper_name("vector"), "analytic")
        hardware = toy_hw(meta={"thermal_attribution": {"link_die_fraction": 0.5}})
        report = evaluate(hardware, wl_of([gemm("g", 64, 256, 256)]))
        self.assertEqual(report.ops[0].mapper, "analytic")

    def test_efficiencies_must_be_fractions(self):
        with self.assertRaises(EvaluationError):
            evaluate(set_path(toy_hw(), "memory.dram.stream_efficiency", 1.5), wl_of([gemm("g", 1, 4096, 4096)]))

    def test_overrides_are_typed_and_revalidated(self):
        hw = apply_overrides(toy_hw(), {"memory.dram.capacity_bytes": "16GiB", "memory.sram.bandwidth": "2TB/s"})
        self.assertEqual(next(m for m in hw.memory if m.name == "dram").capacity_bytes, 16 * 2 ** 30)
        with self.assertRaises(EvaluationError):
            apply_overrides(toy_hw(), {"compute.mxu.freq_ghz": 0})

    def test_chips_option_must_match_the_workload(self):
        with self.assertRaises(EvaluationError):
            evaluate(set_path(toy_hw(), "system.chips", 8), wl_of([gemm("g", 1, 256, 256)]), chips=8)

    def test_pareto_minimizes_j_per_token_and_refuses_mixed_terms(self):
        def rec(tps, jpt, terms):
            return {"hardware": "h", "model": "m", "summary": {"tokens_per_s": tps, "j_per_token": jpt,
                                                                "feasible": True, "terms": terms}}
        t = {"static_power": True}
        res = pareto_front([rec(10, 1.0, t), rec(10, 2.0, t), rec(20, 3.0, t)], objectives=("tokens_per_s", "j_per_token"))
        self.assertEqual([r["summary"]["j_per_token"] for r in res["front"]], [1.0, 3.0])
        obj = ("tokens_per_s", "j_per_token")
        with self.assertRaises(ValueError):
            pareto_front([rec(10, 1.0, t), rec(20, 3.0, {"static_power": False})], objectives=obj)
        self.assertIsNotNone(pareto_front([rec(10, 1.0, t), rec(20, 3.0, {"static_power": False})], objectives=obj,
                                          allow_mixed_terms=True)["mixed_terms"])
        with self.assertRaises(ValueError):                       # a missing metric is an error, not 0.0
            pareto_front([rec(10, 1.0, t)], objectives=("tokens_per_j",))

    def test_per_unit_levels_need_one_unit_count(self):
        d = {**TOY, "memory": [{"name": "regs", "capacity": "64KiB", "bandwidth": "1TB/s", "energy_pj_per_bit": 0.1,
                                "stream_efficiency": 1.0, "scope": "per_unit"}]
             + [dict(m, staged_through=[]) for m in TOY["memory"]]}
        d["compute"] = [dict(TOY["compute"][0], count=4), TOY["compute"][1]]
        with self.assertRaises(EvaluationError):
            evaluate(hardware_from_dict(d), wl_of([gemm("g", 1, 256, 256)]))


if __name__ == "__main__":
    unittest.main()


class TestRegenerationEngineIssues(unittest.TestCase):
    """Issues the experiment regeneration hit (lead, after cef104a)."""

    def test_unused_levels_idle_power_is_its_own_line(self):
        d = dict(TOY, memory=[dict(m, leakage_w=0.5) for m in TOY["memory"]],
                 compute=[dict(c, leakage_w=1.0) for c in TOY["compute"]],
                 links={"phy": dict(TOY["links"]["phy"], leakage_w_per_lane=0)})
        d["compute"][0]["weight_load_pj_per_pe"] = {"bf16": 0}
        hw = hardware_from_dict(d)
        r = evaluate(hw, wl_of([gemm("g", 64, 256, 256)]))       # everything fits the sram: dram is idle
        self.assertEqual(r.idle_unused_levels_w, {"dram": 0.5})
        self.assertLess(rel(r.energy_by_component["static:unused_levels"], 0.5 * r.step_time_s), 1e-12)
        self.assertLess(rel(r.energy_by_component["static"], (2 * 1.0 + 0.5) * r.step_time_s), 1e-12)
        self.assertIn("idle power of unused levels: dram 0.5 W", r.format())

    def test_a_named_interconnect_link_fills_what_the_interconnect_omits(self):
        from noblewoods.evaluate import resolved_interconnect

        d = dict(TOY, system={"chips": 4, "interconnect": {"topology": "fully_connected", "links_per_chip": 3,
                                                          "link": "serdes"}},
                 links={**TOY["links"], "serdes": {"kind": "offchip", "energy_pj_per_bit": 2.0, "activity": 0.5,
                                                   "lanes": 8, "lane_rate_gbps": 100.0, "wires_per_bit": 2,
                                                   "latency_ns": 500.0}})
        ic = resolved_interconnect(hardware_from_dict(d))
        self.assertEqual((ic.link_bandwidth_bytes_per_s, ic.energy_pj_per_bit), (8 * 100e9 / 8 / 2, 2.0))
        self.assertLess(rel(ic.latency_us, 0.5), 1e-12)
        d["system"]["interconnect"]["energy_pj_per_bit"] = 2.0           # stated on both and equal: fine
        self.assertEqual(resolved_interconnect(hardware_from_dict(d)).energy_pj_per_bit, 2.0)
        d["system"]["interconnect"]["energy_pj_per_bit"] = 1.0           # stated on both and different: raise
        with self.assertRaisesRegex(EvaluationError, r"energy_pj_per_bit = 1 disagrees with links.serdes"):
            resolved_interconnect(hardware_from_dict(d))

    def test_a_qualified_package_link_sets_the_chip_to_chip_network(self):
        """Interconnect.link naming a derived parallel package link: per-link bandwidth, energy and
        latency come from the derivation; only links_per_chip, topology and dims are stated."""
        from noblewoods.evaluate import resolved_interconnect

        derive = {"kind": "hybrid_bond_3d", "pitch_um": 4.0}
        d = dict(TOY, tech="45nm_ptm",
                 system={"chips": 4, "interconnect": {"topology": "torus2d", "dims": [2, 2], "links_per_chip": 4,
                                                      "link": "tile_bond"}},
                 links={**TOY["links"], "tile_bond": {"derive": derive, "lanes": 64}})
        hw = hardware_from_dict(d)
        lk = hw.links["tile_bond"]
        self.assertEqual(lk.kind, "hybrid_bond_3d")
        ic = resolved_interconnect(hw)
        self.assertLess(rel(ic.link_bandwidth_bytes_per_s, 64 * lk.lane_rate_gbps * 1e9 / 8 / lk.wires_per_bit), 1e-12)
        self.assertLess(rel(ic.energy_pj_per_bit, lk.fixed_pj_per_bit + lk.activity * lk.switching_pj_per_toggle),
                        1e-12)
        self.assertLess(rel(ic.latency_us, lk.latency_ns / 1000), 1e-12)
        self.assertEqual((ic.links_per_chip, ic.topology, ic.dims), (4, "torus2d", (2, 2)))

        # the evaluation uses them: the same system with the derived numbers typed in gives the same report
        M = 4 * 2 ** 20
        ar = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=float(M))
        wl = wl_of([gemm("g", 8, 256, 256), ar], parallelism={"tp": 4},
                   collectives={"ar": {"group_size": 4, "payload_bytes": float(M)}})
        r = evaluate(hw, wl)
        typed = dict(d, system={"chips": 4, "interconnect": {
            "topology": "torus2d", "dims": [2, 2], "links_per_chip": 4,
            "link_bandwidth": f"{ic.link_bandwidth_bytes_per_s!r}B/s", "energy_pj_per_bit": ic.energy_pj_per_bit,
            "latency_us": ic.latency_us}})
        t = evaluate(hardware_from_dict(typed), wl)
        self.assertGreater(r.ops[1].time_s, 0.0)
        self.assertLess(rel(r.ops[1].time_s, t.ops[1].time_s), 1e-9)
        self.assertLess(rel(r.energy_by_component["interconnect"], t.energy_by_component["interconnect"]), 1e-9)
        self.assertTrue(any("from links.tile_bond" in n for n in r.ops[1].notes))

        # a borrowed number on the interconnect that contradicts the derived link raises
        d["system"]["interconnect"]["link_bandwidth"] = "45GB/s"
        with self.assertRaisesRegex(EvaluationError, r"link_bandwidth_bytes_per_s .* disagrees with links.tile_bond"):
            evaluate(hardware_from_dict(d), wl)

    def test_unqualified_card_is_refused_and_serial_derivation_is_available(self):
        bond = {"derive": {"kind": "hybrid_bond_3d", "pitch_um": 4.0}, "lanes": 64}
        d = dict(TOY, tech="45nm_legacy", links={**TOY["links"], "package": bond})
        with self.assertRaisesRegex(ValueError, "links.package.derive: choose a device card"):
            hardware_from_dict(d)
        d["tech"] = "45nm"
        d["clock_domains"] = {"mode": "shared"}
        bond["derive"] = {"kind": "serdes", "medium": "interposer", "length_mm": 0.5,
                          "pitch_um": 45.0, "mux_ratio": 4}
        link = hardware_from_dict(d).links["package"]
        self.assertGreater(link.energy_pj_per_bit, 0)
        self.assertGreater(link.latency_ns, 0)

    def test_package_wire_capacitance_budget_is_disclosed_and_replayed(self):
        from noblewoods.default_assumptions import price_defaults, replaying_defaults
        from noblewoods.package_wires import characterize_design_link

        def evaluate_link():
            link = characterize_design_link("bond", "45nm", "hybrid_bond_3d", pitch_um=4.0,
                                            clock_ghz=0.5, lanes=64)
            return {"results": {"tokens_per_s": 1e9 / link.latency_ns,
                                "tokens_per_j": 1e12 / link.energy_pj_per_bit, "feasible": True}}

        with replaying_defaults():
            result = price_defaults(evaluate_link)
        row = result["default_assumptions"]["fabric.package_wires.hybrid_bond.ground_ff"]
        self.assertEqual(row["value"], 2)
        low, high = row["sensitivity"]
        self.assertGreater(low["change_percent"]["tokens_per_j"], 0)
        self.assertLess(high["change_percent"]["tokens_per_j"], 0)

    def test_null_in_a_patch_deletes_the_key(self):
        from noblewoods.run import _merge
        base = {"meta": {"thermal_attribution": {"power_keys": {"sedram_if": "mxu", "die_xing": "mxu"}}}}
        out = _merge(base, {"meta": {"thermal_attribution": {"power_keys": {"sedram_if": None}}}})
        self.assertEqual(out["meta"]["thermal_attribution"]["power_keys"], {"die_xing": "mxu"})
        self.assertIn("sedram_if", base["meta"]["thermal_attribution"]["power_keys"])     # base untouched

    def test_composed_patches_keep_their_deletions(self):
        """Patches composed before the preset (experiments merging patch files) apply exactly as
        if applied one after the other: a later null / _delete reaches the preset."""
        from noblewoods.run import _merge, compose_patches, load_hw
        preset = {"memory": [{"name": "sram", "bw": 1}, {"name": "dram", "bw": 2}], "meta": {"a": 1, "b": {"c": 2}}}
        p1 = {"memory": [{"name": "dram", "bw": 3}], "meta": {"b": {"d": 4}}}
        p2 = {"memory": [{"name": "dram", "_delete": True}], "meta": {"a": None}}
        p3 = {"memory": [{"name": "dram", "bw": 9}]}
        for ps in ((p1, p2), (p1, p2, p3), (p2, p1)):
            seq = preset
            for p in ps:
                seq = _merge(seq, p)
            self.assertEqual(_merge(preset, compose_patches(*ps)), seq)
        self.assertEqual(_merge(preset, compose_patches(p1, p2))["memory"], [{"name": "sram", "bw": 1}])
        # markers inside a key the patch adds never reach the hardware dict
        out = _merge(preset, {"new": {"x": None, "y": 1}, "memory": [{"name": "zz", "_delete": True}]})
        self.assertEqual((out["new"], [m["name"] for m in out["memory"]]), ({"y": 1}, ["sram", "dram"]))
        # load_hw takes a list of patches, applied in order
        d = dict(TOY, meta=dict(TOY["meta"], extra={"k": 1}))
        hw = load_hw(d, patch=[{"meta": {"extra": {"k": 2}}}, {"meta": {"extra": None}}])
        self.assertNotIn("extra", hw.meta)

    def test_bound_label_counts_the_arrays_own_time_for_every_mapper(self):
        from noblewoods.mappers import timeloop as tl
        if not tl.timeloop_available():
            self.skipTest("timeloop-mapper not installed")
        self._check_decode_bound_label("timeloop")

    def test_bound_label_counts_the_arrays_own_time_with_analytic_mapper(self):
        self._check_decode_bound_label("analytic")

    def _check_decode_bound_label(self, mapper):
        hw = set_path(toy_hw(), "compute.mxu.fold_pipelining", "none")
        hw = set_path(hw, "memory.dram.bandwidth", "1TB/s")
        lm_head = wl_of([gemm("lm", 1, 151936, 1024)])
        report = evaluate(hw, lm_head, mapper=mapper, backends={"thermal": "w_per_mm2"})
        # Weight intake takes 256 cycles per 256x256 tile and sets the time.
        self.assertEqual(report.ops[0].bound_by, "compute:mxu")
