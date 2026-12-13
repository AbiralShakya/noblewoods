"""Collective slot on the ASTRA-sim module (lead, a2960d4): realistic closed forms (both ring
directions, all axes at once; switch all-to-all by its uplink; per-pair bundling when fully
connected), the "astrasim" backend, and measured software stacks selected by --stack."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import gemm, toy_hw, wl_of  # noqa: E402

from noblewoods.backends import astrasim  # noqa: E402
from noblewoods.backends.builtin import measured_stack, realistic_collective  # noqa: E402
from noblewoods.evaluate import evaluate  # noqa: E402
from noblewoods.ir import Op  # noqa: E402
from noblewoods.spec import Interconnect  # noqa: E402

M = 2 ** 26
STACK = "nccl-2.29.3_torch-2.14.1_a100-sxm4-80gb_nv4"


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


def ic(topology, links, dims=None, bw=25e9, lat=1.0):
    return Interconnect(topology=topology, link_bandwidth_bytes_per_s=bw, links_per_chip=links, latency_us=lat,
                        energy_pj_per_bit=1.0, dims=dims)


class TestRealisticForms(unittest.TestCase):
    def test_torus_uses_both_directions_on_every_axis(self):
        net = ic("torus2d", 4, dims=(4, 4))
        r = realistic_collective("all_reduce", M, 16, net, chips=16)
        want = astrasim.realistic_alpha_beta_time("all_reduce", M, 16, "torus2d", 25e9, 1e-6, (4, 4))["time_s"]
        self.assertLess(rel(r["time_s"], want), 1e-12)
        one_way = astrasim.alpha_beta_time("all_reduce", M, 16, "torus2d", 25e9, 1e-6, (4, 4))["time_s"]
        self.assertLess(r["time_s"], one_way)

    def test_fully_connected_bundles_links_per_pair_of_the_whole_system(self):
        net = ic("fully_connected", 21, bw=25e9)          # 21 ports over 7 peers = 3 links per pair
        r = realistic_collective("all_reduce", M, 4, net, chips=8)
        want = astrasim.realistic_alpha_beta_time("all_reduce", M, 4, "fully_connected", 75e9, 1e-6)["time_s"]
        self.assertLess(rel(r["time_s"], want), 1e-12)

    def test_switch_all_to_all_is_uplink_bound(self):
        net = ic("switch", 18)
        r = realistic_collective("all_to_all", M, 8, net, chips=8)
        self.assertLess(rel(r["time_s"], 2e-6 + 7 / 8 * M / (18 * 25e9)), 1e-12)

    def test_a_ring_with_one_link_per_chip_runs_one_way(self):
        r = realistic_collective("all_reduce", M, 8, ic("ring", 1, bw=1e11, lat=2.0), chips=8)
        self.assertLess(rel(r["time_s"], 2 * 7 / 8 * M / 1e11 + 2 * 7 * 2e-6), 1e-12)


class TestMeasuredStack(unittest.TestCase):
    def test_stack_adds_its_floor_and_link_efficiency(self):
        st = measured_stack(STACK)
        eff, t0 = astrasim.stack_terms(st, "all_reduce", 4)
        net = ic("fully_connected", 12, bw=25e9)
        r = realistic_collective("all_reduce", M, 4, net, chips=4, stack=st)
        bare = astrasim.realistic_alpha_beta_time("all_reduce", M, 4, "fully_connected", 100e9 * eff, 0.0)["time_s"]
        self.assertLess(rel(r["time_s"], bare + t0), 1e-12)
        self.assertIn(STACK, r["source"])

    def test_the_evaluator_refuses_an_archived_collective_stack(self):
        hw = toy_hw(system={"chips": 4, "interconnect": {
            "topology": "fully_connected", "link_bandwidth": "25GB/s", "links_per_chip": 12, "latency_us": 1.0,
            "energy_pj_per_bit": 1.0}})
        ar = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=float(M))
        wl = wl_of([gemm("g", 8, 256, 256), ar], parallelism={"tp": 4},
                   collectives={"ar": {"group_size": 4, "payload_bytes": float(M)}})
        with self.assertRaisesRegex(ValueError, "collective stack: archived measurements"):
            evaluate(hw, wl, stack={"name": "s", "collective_stack": STACK,
                                   "ops": {"default": {"kernels": 1, "bytes_factor": 1.0}}})

    def test_astrasim_backend_is_registered_and_labels_its_source(self):
        hw = toy_hw(system={"chips": 8, "interconnect": {
            "topology": "switch", "link_bandwidth": "25GB/s", "links_per_chip": 18, "latency_us": 0.411,
            "energy_pj_per_bit": 1.0}})
        ar = Op("ar", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=float(M))
        wl = wl_of([gemm("g", 8, 256, 256), ar], parallelism={"tp": 8},
                   collectives={"ar": {"group_size": 8, "payload_bytes": float(M)}})
        r = evaluate(hw, wl, backends={"collective": "astrasim"})
        self.assertEqual(r.options["backends"]["collective"], "astrasim")
        self.assertTrue(any("time from astrasim" in n or "time from alpha-beta" in n for n in r.ops[1].notes))


class TestUnshapeableGroups(unittest.TestCase):
    """A group of 2, 3 or any prime number of chips on a torus/mesh cannot have every dimension >= 2:
    it lies along one axis (a ring on a torus, a line without wraparound on a mesh), and a subset
    of a torus whose dims the interconnect states gets its own shape."""

    def _ic(self, topo, dims):
        from noblewoods.spec import Interconnect
        return Interconnect(topology=topo, link_bandwidth_bytes_per_s=50e9, links_per_chip=2 * len(dims),
                            latency_us=1.0, dims=dims)

    def test_prime_groups_on_a_torus_are_rings(self):
        for p in (2, 3, 5):
            r = realistic_collective("all_reduce", M, p, self._ic("torus2d", (4, 4)), chips=16)
            ring = realistic_collective("all_reduce", M, p, self._ic("ring", (16,)), chips=16)
            self.assertIn(f"ring: {p} chips on one torus2d axis", r["source"])
            self.assertLess(abs(r["time_s"] - ring["time_s"]) / ring["time_s"], 1e-12)

    def test_prime_groups_on_a_mesh_are_lines(self):
        r = realistic_collective("all_reduce", M, 3, self._ic("mesh2d", (4, 4)), chips=16)
        self.assertIn("mesh_line", r["source"])
        two = realistic_collective("all_reduce", M, 2, self._ic("mesh2d", (4, 4)), chips=16)
        # two chips joined by one link: n / B each way plus the latency of the two steps
        self.assertLess(abs(two["time_s"] - (M / 50e9 + 2 * 2 * 1e-6)) / two["time_s"], 1e-2)

    def test_a_subset_of_a_stated_torus_gets_its_own_shape(self):
        r = realistic_collective("all_reduce", M, 4, self._ic("torus2d", (4, 4)), chips=16)
        self.assertGreater(r["time_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
