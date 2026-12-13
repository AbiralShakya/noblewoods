"""Evaluator tests: tiny hand-built workloads with hand-computed answers."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import TOY, attention_decode, gemm, tiny_decoder, toy_hw, wl_of  # noqa: E402

from noblewoods.evaluate import (CapacityError, EvaluationError, alpha_beta, evaluate, sensitivity,  # noqa: E402
                                 set_path, sourced_params)
from noblewoods.ir import Access, Op, Tensor, Workload  # noqa: E402
from noblewoods.mappers import MappingResult, LevelTraffic, declared_traffic, register_mapper  # noqa: E402

K = N = 4096
W_BYTES = K * N * 2          # 32 MiB, does not fit the 16 MiB SRAM


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


class TestRooflineBasics(unittest.TestCase):
    def test_gemv_is_memory_bound_from_dram(self):
        hw = toy_hw()
        r = evaluate(hw, wl_of([gemm("gemv", 1, N, K)]), mapper_options={"reuse_traffic": False}, include_latency=False)
        # 32 MiB of weights from DRAM at 100 GB/s
        t_mem = W_BYTES / 100e9
        self.assertLess(rel(r.step_time_s, t_mem), 1e-12)
        self.assertEqual(r.ops[0].bound_by, "memory:dram")
        # analytic WS, double-buffered folds: 16x16 folds x (1 row + 255 + 255 fill/drain) cycles at 1 GHz
        self.assertAlmostEqual(r.ops[0].terms_s["compute:mxu"], 256 * 511 * 1e-9, places=15)
        e = r.energy_by_component
        self.assertLess(rel(e["memory:dram"], W_BYTES * 8 * 4.0e-12), 1e-12)
        self.assertLess(rel(e["link:phy"], W_BYTES * 8 * 1.0e-12), 1e-12)
        self.assertLess(rel(e["compute:mxu"], K * N * 1.0e-12), 1e-12)
        self.assertLess(rel(e["memory:sram"], (K + N) * 2 * 8 * 0.25e-12), 1e-12)
        self.assertAlmostEqual(r.tokens_per_s, 1.0 / t_mem, delta=1e-6)
        self.assertAlmostEqual(r.tokens_per_j, 1.0 / sum(e.values()), places=6)

    def test_gemv_on_fast_memory_exposes_array_fill_drain(self):
        hw = set_path(toy_hw(), "memory.dram.bandwidth", "4TB/s")
        r = evaluate(hw, wl_of([gemm("gemv", 1, N, K)]))
        self.assertEqual(r.ops[0].bound_by, "compute:mxu")
        self.assertAlmostEqual(r.ops[0].utilization, 1.0 / 511, places=9)   # M=1 on a 256x256 WS array
        ideal = evaluate(hw, wl_of([gemm("gemv", 1, N, K)]), mapper="ideal")
        self.assertEqual(ideal.ops[0].bound_by, "memory:dram")             # peak-rate mapper hides it

    def test_big_gemm_is_compute_bound(self):
        hw = set_path(toy_hw(), "memory.dram.bandwidth", "1TB/s")
        r = evaluate(hw, wl_of([gemm("gemm", 4096, 4096, 4096)]), include_latency=False)
        cycles = 256 * (4096 + 510)        # 16x16 folds, 4096 rows streamed + (R-1)+(C-1) fill/drain each
        self.assertEqual(r.ops[0].bound_by, "compute:mxu")
        self.assertLess(rel(r.step_time_s, cycles * 1e-9), 1e-12)
        self.assertAlmostEqual(r.ops[0].utilization, 4096 ** 3 / 65536 / cycles, places=9)
        self.assertLess(rel(evaluate(hw, wl_of([gemm("gemm", 4096, 4096, 4096)]), mapper="ideal", include_latency=False).step_time_s,
                            4096 ** 3 / 65536 * 1e-9), 1e-12)
        # pipelined folds: 256 folds x max(4096, 256) + one 510-cycle fill/drain
        r2 = evaluate(set_path(hw, "compute.mxu.fold_pipelining", "pipelined"), wl_of([gemm("gemm", 4096, 4096, 4096)]), include_latency=False)
        self.assertLess(rel(r2.step_time_s, (256 * 4096 + 510) * 1e-9), 1e-12)
        # no double buffering: every fold also waits R = 256 cycles for its weights
        r3 = evaluate(set_path(hw, "compute.mxu.fold_pipelining", "none"), wl_of([gemm("gemm", 4096, 4096, 4096)]), include_latency=False)
        self.assertLess(rel(r3.step_time_s, 256 * (4096 + 510 + 256) * 1e-9), 1e-12)
        with self.assertRaises(EvaluationError):
            evaluate(set_path(hw, "compute.mxu.fold_pipelining", None), wl_of([gemm("gemm", 64, 64, 64)]))

    def test_stream_efficiency_is_required_and_scales_bandwidth(self):
        hw = set_path(toy_hw(), "memory.dram.stream_efficiency", 0.8)
        r = evaluate(hw, wl_of([gemm("gemv", 1, N, K)]), include_latency=False)
        self.assertLess(rel(r.step_time_s, W_BYTES / (0.8 * 100e9)), 1e-12)
        with self.assertRaises(EvaluationError) as cm:
            evaluate(set_path(toy_hw(), "memory.dram.stream_efficiency", None), wl_of([gemm("gemv", 1, N, K)]))
        self.assertIn("stream_efficiency", str(cm.exception))

    def test_no_overlap_sums_compute_and_memory(self):
        hw = toy_hw()
        r = evaluate(hw, wl_of([gemm("gemv", 1, N, K)]), overlap=False, mapper_options={"reuse_traffic": False})
        expect = 256 * 511e-9 + W_BYTES / 100e9 + (K + N) * 2 / 4e12
        self.assertLess(rel(r.step_time_s, expect), 1e-12)

    def test_tensor_core_tile_and_wave_quantization(self):
        d = {"name": "tc", "compute": [{"name": "tc", "kind": "tensor_core", "count": 4, "shape": [64, 8, 16],
                                        "freq_ghz": 1.0, "macs_per_pe_per_cycle": {"bf16": 32},
                                        "energy_pj_per_mac": {"bf16": 1.0}}],
             "memory": [{"name": "hbm", "capacity": "80GB", "bandwidth": "100TB/s", "energy_pj_per_bit": 1.0,
                         "stream_efficiency": 1.0}]}
        from noblewoods.spec import hardware_from_dict
        hw = hardware_from_dict(d)
        # M=1 pads to 64 rows; 4096/8 = 512 output tiles over 4 units = 128 waves; 256 k-steps of 4 cycles
        r = evaluate(hw, wl_of([gemm("g", 1, 4096, 4096)]), mapper="analytic")
        self.assertLess(rel(r.ops[0].terms_s["compute:tc"], 128 * 256 * 4 * 1e-9), 1e-12)
        self.assertAlmostEqual(r.ops[0].utilization, 1 / 64, places=9)

    def test_native_matrix_ingress_caps_compute_before_memory(self):
        hw = toy_hw(compute=[{"name": "tc", "kind": "tensor_core", "count": 4, "shape": [16, 8, 16],
                              "freq_ghz": 1.0, "macs_per_pe_per_cycle": {"bf16": 32},
                              "energy_pj_per_mac": {"bf16": 1.0}, "operand_ingress_bytes_per_s": 1e9}])
        r = evaluate(hw, wl_of([gemm("g", 1, 256, 256)]), mapper="analytic")
        operands_b = (256 * 256 + 256) * 2
        self.assertAlmostEqual(r.ops[0].terms_s["compute:tc"], operands_b / 1e9, places=15)
        self.assertEqual(r.ops[0].bound_by, "compute:tc")
        self.assertTrue(any("matrix input port" in note for note in r.ops[0].notes))


class TestResidency(unittest.TestCase):
    def test_tensor_that_misses_first_level_lands_in_second_and_pays_its_energy(self):
        hw = toy_hw()
        w = Tensor("w_big", "weight", 17 * 2 ** 20, "bf16")
        x = Tensor("x", "activation", 1024, "bf16", False)
        op = Op("read", "vector", "decode", 0.0, "bf16", (Access(w, w.bytes), Access(x, 0.0, x.bytes)))
        r = evaluate(hw, wl_of([op]), include_latency=False)
        where = {rr.tensor: rr.level for rr in r.residency}
        self.assertEqual(where, {"w_big": "dram", "x": "sram"})
        self.assertLess(rel(r.energy_by_component["memory:dram"] + r.energy_by_component["link:phy"],
                            w.bytes * 8 * (4.0 + 1.0) * 1e-12), 1e-12)
        self.assertLess(rel(r.step_time_s, w.bytes / 100e9), 1e-12)   # never at SRAM bandwidth

    def test_priority_kv_before_weights_and_configurable(self):
        hw = toy_hw()
        kv = Tensor("kv", "kv_cache", 10 * 2 ** 20, "bf16", False)
        w = Tensor("w", "weight", 10 * 2 ** 20, "bf16")
        op = Op("o", "vector", "decode", 0.0, "bf16", (Access(w, w.bytes), Access(kv, kv.bytes)))
        where = {rr.tensor: rr.level for rr in evaluate(hw, wl_of([op])).residency}
        self.assertEqual(where, {"kv": "sram", "w": "dram"})
        where = {rr.tensor: rr.level for rr in evaluate(hw, wl_of([op]), priority=("weight",)).residency}
        self.assertEqual(where, {"w": "sram", "kv": "dram"})
        where = {rr.tensor: rr.level for rr in evaluate(hw, wl_of([op]), pin={"cls:kv_cache": "dram"}).residency}
        self.assertEqual(where["kv"], "dram")

    def test_tensor_that_fits_nowhere_is_an_error(self):
        hw = toy_hw()
        w = Tensor("huge", "weight", 9e9, "bf16")
        op = Op("o", "vector", "decode", 0.0, "bf16", (Access(w, w.bytes),))
        with self.assertRaises(CapacityError) as cm:
            evaluate(hw, wl_of([op]))
        self.assertIn("huge", str(cm.exception))

    def test_allowed_classes_keep_weights_out_of_a_cache(self):
        hw = set_path(toy_hw(), "meta.residency", {"allowed_classes": {"sram": ["activation"]}})
        w = Tensor("w", "weight", 1024, "bf16")
        op = Op("o", "vector", "decode", 0.0, "bf16", (Access(w, w.bytes),))
        self.assertEqual(evaluate(hw, wl_of([op])).residency[0].level, "dram")


class TestThermal(unittest.TestCase):
    def _die_energy_and_time(self):
        # on die: MACs + SRAM + half of the DRAM link (DRAM array is off package)
        e = K * N * 1e-12 + (K + N) * 2 * 8 * 0.25e-12 + 0.5 * W_BYTES * 8 * 1e-12
        return e, W_BYTES / 100e9

    def test_throttle_brings_power_density_to_cap(self):
        e_die, t1 = self._die_energy_and_time()
        dens = e_die / t1 / 100.0
        cap = dens / 2.5
        hw = set_path(toy_hw(), "thermal.max_w_per_mm2", cap)
        nr = {"reuse_traffic": False}         # compulsory traffic only, for the hand calculation
        r = evaluate(hw, wl_of([gemm("gemv", 1, N, K)]), mapper_options=nr)
        f = cap * 100.0 * t1 / e_die          # every term scales 1/f (no latency terms)
        self.assertAlmostEqual(r.throttle_factor, f, places=6)
        self.assertLess(rel(r.power_density_w_mm2, cap), 1e-6)
        self.assertLess(rel(r.step_time_s, t1 / f), 1e-6)
        self.assertTrue(r.feasible)
        r_rej = evaluate(hw, wl_of([gemm("gemv", 1, N, K)]), thermal_policy="reject", mapper_options=nr)
        self.assertFalse(r_rej.feasible)
        self.assertEqual(r_rej.throttle_factor, 1.0)
        r_ign = evaluate(hw, wl_of([gemm("gemv", 1, N, K)]), thermal_policy="ignore", mapper_options=nr)
        self.assertTrue(r_ign.feasible)
        self.assertGreater(r_ign.power_density_w_mm2, cap)

    def test_memory_power_counts_by_location(self):
        wl = wl_of([gemm("gemv", 1, N, K)])
        off = evaluate(toy_hw(), wl)
        hw3d = set_path(toy_hw(), "memory.dram.location", "stacked_3d")
        on = evaluate(hw3d, wl)
        dram_w = W_BYTES * 8 * 4e-12 / off.step_time_s
        # stacked: the DRAM array power counts against the die; the link is an off-chip kind, so its
        # share stays link_die_fraction either way (link attribution follows the link's kind)
        self.assertLess(rel(on.power_on_die_w - off.power_on_die_w, dram_w), 1e-9)
        hw_bond = set_path(hw3d, "links.phy.kind", "hybrid_bond_3d")
        bond = evaluate(hw_bond, wl)
        self.assertLess(rel(bond.power_on_die_w - on.power_on_die_w, 0.5 * W_BYTES * 8 * 1e-12 / off.step_time_s),
                        1e-9)


class TestCollectives(unittest.TestCase):
    def _hw(self, topology="ring"):
        d = dict(TOY)
        d = {**TOY, "system": {"chips": 16, "interconnect": {"topology": topology, "link_bandwidth": "100GB/s",
                                                             "links_per_chip": 1, "latency_us": 1.0,
                                                             "energy_pj_per_bit": 10.0}}}
        from noblewoods.spec import hardware_from_dict
        return hardware_from_dict(d)

    def _ar(self, p, kind="all_reduce", topology="ring", M=1e6):
        # collective_bytes is the nccl-tests buffer size (all_gather: the gathered output)
        op = Op("ar", "collective", "decode", 0.0, "bf16", collective=kind, collective_bytes=M)
        meta = {"parallelism": {"tp": p}, "collectives": {"ar": {"axis": "tp", "group_size": p, "payload_bytes": M}}}
        return evaluate(self._hw(topology), wl_of([op], **meta))

    def test_ring_all_reduce_alpha_beta_scales_with_chips(self):
        for p in (2, 4, 8):
            r = self._ar(p)
            expect = 2 * (p - 1) * 1e-6 + 2 * (p - 1) / p * 1e6 / 100e9
            self.assertLess(rel(r.step_time_s, expect), 1e-12, p)
            self.assertLess(rel(r.energy_by_component["interconnect"], 2 * (p - 1) / p * 1e6 * 8 * 10e-12), 1e-12)
            self.assertEqual(r.chips, p)
            self.assertFalse(any("differs from the payload" in w for w in r.warnings))
        self.assertGreater(self._ar(8).step_time_s, self._ar(2).step_time_s)

    def test_all_gather_torus_and_all_to_all_hops(self):
        r = self._ar(4, kind="all_gather")
        self.assertLess(rel(r.step_time_s, 3e-6 + 0.75 * 1e6 / 100e9), 1e-12)
        r = self._ar(16, topology="torus2d")
        # rings per dimension: 2 dims x (4-1) steps x 2 (reduce-scatter + all-gather)
        self.assertLess(rel(r.step_time_s, 12e-6 + 2 * 15 / 16 * 1e6 / 100e9), 1e-12)
        # all_to_all on an 8-ring: diameter 4 hops of latency; the busiest link carries
        # n floor(8^2/4) / (2 x 8) = n bytes (bisection), above injection (7/8 n / 2)
        r = self._ar(8, kind="all_to_all")
        self.assertLess(rel(r.step_time_s, 4e-6 + 1e6 / 100e9), 1e-12)
        # energy: injected (7/8 n) x mean hops floor(64/4)/7 = 16/7
        self.assertLess(rel(r.energy_by_component["interconnect"], 7 / 8 * 1e6 * 16 / 7 * 8 * 10e-12), 1e-12)
        self.assertEqual(alpha_beta("all_reduce", 1e6, 1, self._hw().system.interconnect)["time_s"], 0.0)

    def test_switch_uses_all_links_into_the_fabric_and_two_hops_per_step(self):
        hw = set_path(set_path(self._hw("switch"), "system.interconnect.links_per_chip", 4),
                      "system.interconnect.link_bandwidth_bytes_per_s", 25e9)
        op = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=1e6)
        r = evaluate(hw, wl_of([op], collectives={"ar": {"group_size": 8, "payload_bytes": 1e6}}))
        self.assertLess(rel(r.step_time_s, 2 * 7 * 2e-6 + 2 * 7 / 8 * 1e6 / 100e9), 1e-12)

    def test_collective_needs_its_latency_stated(self):
        op = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=1e6)
        wl = wl_of([op], collectives={"ar": {"group_size": 4, "payload_bytes": 1e6}})
        with self.assertRaises(EvaluationError) as cm:
            evaluate(set_path(self._hw(), "system.interconnect.latency_us", None), wl)
        self.assertIn("latency_us", str(cm.exception))

    def test_inconsistent_collective_bytes_warn(self):
        op = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=1e6)
        meta = {"parallelism": {"tp": 4}, "collectives": {"ar": {"group_size": 4, "payload_bytes": 2e6}}}
        r = evaluate(self._hw(), wl_of([op], **meta))
        self.assertTrue(any("differs from the payload" in w for w in r.warnings))

    def test_more_chips_than_hardware_is_an_error(self):
        op = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=1e6)
        with self.assertRaises(EvaluationError):
            evaluate(toy_hw(), wl_of([op], parallelism={"tp": 8}))

    def test_comm_overlap_is_explicit(self):
        a = gemm("a", 1, N, K)
        ar = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=1e8)
        b = gemm("b", 1, N, K)
        wl = wl_of([a, ar, b], parallelism={"tp": 2}, collectives={"ar": {"group_size": 2, "payload_bytes": 1e8}})
        serial = evaluate(self._hw(), wl)
        hidden = evaluate(self._hw(), wl, comm_overlap=True)
        t_a, t_ar = serial.ops[0].time_s, serial.ops[1].time_s
        self.assertLess(rel(serial.step_time_s, 2 * t_a + t_ar), 1e-9)
        self.assertLess(rel(hidden.step_time_s, max(2 * t_a, t_a + t_ar)), 1e-9)
        self.assertTrue(hidden.options["comm_overlap"])


class TestVectorFusionSchedule(unittest.TestCase):
    def test_softmax_exp_bound(self):
        hw = set_path(toy_hw(), "compute.vpu.vector_rates.exp", 16)
        n = 32 * 32768
        sc = Tensor("scores", "activation", n * 2, "bf16", False)
        pr = Tensor("probs", "activation", n * 2, "bf16", False)
        op = Op("softmax", "vector", "decode", 4.0 * n, "bf16", (Access(sc, sc.bytes), Access(pr, 0.0, pr.bytes)),
                vector_ops={"compare": n, "exp": n, "add": n, "div": n})
        r = evaluate(hw, wl_of([op]), include_latency=False)
        self.assertEqual(r.ops[0].bound_by, "compute:vpu:exp")
        self.assertLess(rel(r.step_time_s, (3 * n / 256 + n / 16) * 1e-9), 1e-12)
        # compare/exp/div at their stated 1 pJ each; add priced as 1 flop x energy_pj_per_flop (1 pJ)
        self.assertLess(rel(r.energy_by_component["compute:vpu"], 4 * n * 1e-12), 1e-12)

    def test_long_context_decode_attention_becomes_exp_bound(self):
        hw = set_path(set_path(toy_hw(), "compute.vpu.vector_rates.exp", 4), "memory.dram.bandwidth", "4TB/s")
        r = evaluate(hw, wl_of(attention_decode(S=32768)), mapper="ideal")
        self.assertEqual(len(r.ops), 1)
        self.assertEqual(r.ops[0].kind, "fused")
        self.assertEqual(r.ops[0].bound_by, "compute:vpu:exp")
        hw_fast = set_path(hw, "compute.vpu.vector_rates.exp", 256)
        self.assertEqual(evaluate(hw_fast, wl_of(attention_decode(S=32768)), mapper="ideal").ops[0].bound_by,
                         "memory:dram")

    def test_fused_vs_unfused_attention_traffic_differs_by_score_matrix(self):
        hw = set_path(set_path(toy_hw(), "memory.sram.capacity", "1MiB"), "memory.dram.bandwidth", "4TB/s")
        S, H = 32768, 32
        score_bytes = H * S * 2
        fused = evaluate(hw, wl_of(attention_decode(S=S, heads=H)))
        unfused = evaluate(set_path(hw, "fusion.patterns", ["none"]), wl_of(attention_decode(S=S, heads=H)))
        dram = lambda r: next(lv.bytes_moved for lv in r.levels if lv.name == "dram")
        sram = lambda r: next(lv.bytes_moved for lv in r.levels if lv.name == "sram")
        # unfused: scores written+read and probs written+read at their home (DRAM: they exceed 1 MiB SRAM)
        self.assertAlmostEqual(dram(unfused) - dram(fused), 4 * score_bytes, delta=1e-3)
        self.assertAlmostEqual(sram(fused) - sram(unfused), 4 * score_bytes, delta=1e-3)
        self.assertEqual([o.kind for o in unfused.ops], ["matmul", "vector", "matmul"])
        self.assertEqual(fused.ops[0].ops, ["qk", "softmax", "pv"])

    def test_concurrent_units_overlap_only_when_declared(self):
        src = Op("src", "vector", "decode", 256.0, "bf16")
        a = gemm("a", 4096, 4096, 4096, deps=("src",))
        b = Op("b", "vector", "decode", 256.0 * 1e6, "bf16", deps=("src",))
        hw = set_path(toy_hw(), "memory.dram.bandwidth", "1TB/s")
        serial = evaluate(hw, wl_of([src, a, b]))
        hw_c = set_path(hw, "compute.mxu.concurrent_with", ["vpu"])
        par = evaluate(hw_c, wl_of([src, a, b]))
        t = {o.name: o.time_s for o in serial.ops}
        self.assertLess(rel(serial.step_time_s, t["src"] + t["a"] + t["b"]), 1e-12)
        self.assertLess(rel(par.step_time_s, t["src"] + max(t["a"], t["b"])), 1e-12)
        self.assertLess(rel(par.unit_busy_s["vpu"], t["src"] + t["b"]), 1e-12)

    def test_gather_pays_granules_at_random_access_efficiency(self):
        hw = set_path(set_path(toy_hw(), "memory.dram.access_granularity_bytes", 64),
                      "memory.dram.random_access_efficiency", 0.5)
        tab = Tensor("table", "embedding_table", 1e9, "bf16")
        out = Tensor("rows", "activation", 1000 * 100, "bf16", False)
        op = Op("emb", "gather", "decode", 0.0, "bf16", (Access(tab, 1000 * 100), Access(out, 0.0, out.bytes)),
                gather_rows=1000, gather_row_bytes=100)
        r = evaluate(hw, wl_of([op]))
        self.assertAlmostEqual(r.ops[0].bytes_by_level["dram"], 1000 * 128)
        self.assertLess(rel(r.ops[0].terms_s["memory:dram"], 1000 * 128 / (100e9 * 0.5)), 1e-12)
        self.assertLess(rel(r.energy_by_component["memory:dram"], 1000 * 128 * 8 * 4e-12), 1e-12)

    def test_unit_assignment_errors_are_explicit(self):
        d = {**TOY, "compute": [TOY["compute"][0]]}
        from noblewoods.spec import hardware_from_dict
        hw = hardware_from_dict(d)
        with self.assertRaises(EvaluationError) as cm:
            evaluate(hw, wl_of([Op("softmax", "vector", "decode", 10.0, "bf16")]))
        self.assertIn("softmax", str(cm.exception))
        with self.assertRaises(EvaluationError):
            evaluate(toy_hw(), wl_of([gemm("g8", 1, 256, 256, fmt="fp8_e4m3")]))
        r = evaluate(toy_hw(), wl_of([gemm("g8", 1, 256, 256, fmt="fp8_e4m3")]), fmt_fallback={"fp8_e4m3": "bf16"})
        self.assertIn("fp8_e4m3 run as bf16", " ".join(r.ops[0].notes))


class TestMappersAndSensitivity(unittest.TestCase):
    def test_custom_mapper_counts_nearer_level_traffic_and_cache_reuses_shapes(self):
        calls = []

        class Staging:
            name = "staging_test"

            def __init__(self, **_):
                pass

            def map(self, op, unit, hw, home_levels):
                calls.append(op.name)
                acc = declared_traffic(op, home_levels)
                for a in op.accesses:            # stage every weight once through the SRAM
                    if a.tensor.cls == "weight" and home_levels[a.tensor.name].name != "sram":
                        acc.setdefault("sram", {})[a.tensor.name] = LevelTraffic(a.read_bytes, a.read_bytes)
                return MappingResult(cycles=1.0, utilization=1.0, accesses=acc)

        register_mapper("staging_test", Staging)
        wl = tiny_decoder(layers=4)
        hw = set_path(toy_hw(), "memory.sram.capacity", "1MiB")
        nr = {"reuse_traffic": False}
        r = evaluate(hw, wl, mapper={"mxu": "staging_test", "*": "analytic"}, mapper_options=nr)
        base = evaluate(hw, wl, mapper="analytic", mapper_options=nr)
        n_matmul_shapes = len({(o.m, o.n, o.k, o.count) for o in wl.ops if o.kind == "matmul"})
        self.assertEqual(len(calls), n_matmul_shapes)            # 4 identical layers mapped once per shape
        self.assertGreater(r.options["mapping_cache"]["hits"], 0)
        staged = sum(a.read_bytes for o in wl.ops if o.kind == "matmul" for a in o.accesses
                     if a.tensor.cls == "weight")
        extra = r.energy_by_component["memory:sram"] - base.energy_by_component["memory:sram"]
        self.assertLess(rel(extra, 2 * staged * 8 * 0.25e-12), 1e-9)

    def test_sensitivity_elasticities(self):
        hw = toy_hw()
        wl = wl_of([gemm("gemv", 1, N, K)])
        s = sensitivity(hw, wl, params=["memory.dram.bandwidth_bytes_per_s", "memory.dram.energy_pj_per_bit"],
                        include_latency=False)
        self.assertAlmostEqual(s["memory.dram.bandwidth_bytes_per_s"]["tokens_per_s"], 1.0, places=9)
        r = evaluate(hw, wl)
        share = r.energy_by_component["memory:dram"] / sum(r.energy_by_component.values())
        self.assertAlmostEqual(s["memory.dram.energy_pj_per_bit"]["tokens_per_j"], -share, delta=0.01)
        self.assertEqual(sourced_params(hw), [])      # no source strings on the toy

    def test_report_provenance_and_tiny_decoder(self):
        r = evaluate(toy_hw(), tiny_decoder(layers=2))
        self.assertIn("git", r.provenance)
        self.assertIn("hardware_sources", r.provenance)
        self.assertEqual(r.provenance["workload_meta"]["layers"], 2)
        self.assertTrue(any("excludes static power" in w for w in r.warnings))
        self.assertTrue(any(e.startswith("static power") for e in r.excludes))
        self.assertGreater(r.tokens_per_s, 0)
        self.assertEqual(r.tokens_per_step, 1)
        json_text = r.to_json()
        self.assertIn("residency", json_text)


class TestBackends(unittest.TestCase):
    """Each cost slot is pluggable and every result names the backend that produced it."""

    def test_defaults_are_recorded(self):
        r = evaluate(toy_hw(), tiny_decoder(layers=1))
        self.assertEqual(r.options["backends"], {"collective": "alpha_beta", "vector": "roofline",
                                                 "memory": "fields", "thermal": "w_per_mm2"})
        vec = [o for o in r.ops if o.kind == "vector"][0]
        self.assertTrue(vec.models["vector:vpu"]["model"].startswith("roofline"))
        self.assertTrue(vec.models["memory_access"]["model"].startswith("fields"))
        self.assertIn("w_per_mm2", r.model_status["thermal"]["model"])

    def test_custom_backends_in_every_slot(self):
        from noblewoods.backends import VectorCost, register_backend

        class FlatNet:
            name, validation, model = "flat_test", "calibrated", "fixed 5 us"

            def __init__(self, **_):
                pass

            def collective_time(self, op, sent_bytes, npus, interconnect):
                return 5e-6

        class SlowExp:
            name, validation, model = "slowexp_test", "first-order-unvalidated", "1 us per op"

            def __init__(self, **_):
                pass

            def vector_op_cost(self, op, unit, hw, home_levels):
                return VectorCost(time_s=1e-6, energy_j=1e-9, bound="exp")

        class HalfBW:
            name, validation, model = "halfbw_test", "first-order-unvalidated", "50% of streaming bandwidth"

            def __init__(self, **_):
                pass

            def access_efficiency(self, level, pattern):
                return 0.5, level.energy_pj_per_bit

        class Cap1W:
            name, validation, model = "cap1w_test", "first-order-unvalidated", "0.2 W on die"

            def __init__(self, **_):
                pass

            def limit(self, hw, power_by_unit):
                return 0.2 / sum(power_by_unit.values())

        for slot, name, cls in (("collective", "flat_test", FlatNet), ("vector", "slowexp_test", SlowExp),
                                ("memory", "halfbw_test", HalfBW), ("thermal", "cap1w_test", Cap1W)):
            register_backend(slot, name, cls)
        hw = TestCollectives()._hw()
        ar = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=1e6)
        sm = Op("sm", "vector", "decode", 10.0, "bf16", vector_ops={"exp": 10.0})
        r = evaluate(hw, wl_of([ar, sm], collectives={"ar": {"group_size": 2, "payload_bytes": 1e6}}),
                     backends={"collective": "flat_test", "vector": "slowexp_test"})
        self.assertLess(rel(r.step_time_s, 5e-6 + 1e-6), 1e-12)
        self.assertEqual(r.ops[0].models["collective"], {"model": "flat_test: fixed 5 us", "status": "calibrated"})
        self.assertEqual(r.ops[1].bound_by, "compute:vpu:exp")
        g = evaluate(toy_hw(), wl_of([gemm("gemv", 1, N, K)]), backends={"memory": "halfbw_test"},
                     include_latency=False)
        self.assertLess(rel(g.step_time_s, W_BYTES / 50e9), 1e-12)
        t = evaluate(toy_hw(), wl_of([gemm("gemv", 1, N, K)]), backends={"thermal": "cap1w_test"})
        self.assertLess(t.throttle_factor, 1.0)
        self.assertLess(rel(t.power_on_die_w, 0.2), 1e-6)
        self.assertIn("cap1w_test", t.model_status["thermal"]["model"])
        hw_meta = set_path(toy_hw(), "meta.backends", {"memory": "halfbw_test"})
        self.assertEqual(evaluate(hw_meta, wl_of([gemm("gemv", 1, N, K)])).options["backends"]["memory"],
                         "halfbw_test")
        with self.assertRaises(EvaluationError):
            evaluate(toy_hw(), wl_of([gemm("gemv", 1, N, K)]), backends={"memory": "no_such_backend"})


if __name__ == "__main__":
    unittest.main()
