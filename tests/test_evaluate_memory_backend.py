"""Scalar backends see read share and gathered row size; device timing owns timed tier service."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from noblewoods.backends import resolve_backends  # noqa: E402
from noblewoods.evaluate import evaluate  # noqa: E402
from noblewoods.ir import Access, Op, Tensor, Workload  # noqa: E402
from noblewoods.mappers.base import LevelTraffic, transfer_times  # noqa: E402
from noblewoods.presets import load_preset  # noqa: E402
from noblewoods.run import load_hw  # noqa: E402


def _scalar_fixture():
    hw = load_preset("fabric_hbm")
    # Scalar dispatch is tested on an explicit logical model; timed references
    # intentionally carry no empirical or arbitrarily chosen DRAM fractions.
    memory = [dataclasses.replace(m, dram_timing=None, stream_efficiency=0.8, random_access_efficiency=0.5,
                                  access_granularity_bytes=32) if m.dram_timing else m for m in hw.memory]
    return dataclasses.replace(hw, memory=memory)


class Recorder:
    """A memory backend that records what it is asked."""
    name = "recorder_test"

    def __init__(self, **_):
        self.calls = []

    def access_efficiency(self, level, pattern, *, read_fraction=None, row_bytes=None):
        self.calls.append((level.name, pattern, read_fraction, row_bytes))
        return 1.0, level.energy_pj_per_bit


class TestAccessPattern(unittest.TestCase):
    def test_read_fraction_and_row_size_reach_the_backend(self):
        hw = _scalar_fixture()
        rec = Recorder()
        acc = {"hbm": {"w": LevelTraffic(read_bytes=3e6), "y": LevelTraffic(write_bytes=1e6),
                       "rows": LevelTraffic(read_bytes=2e6, random=True, row_bytes=256.0)}}
        transfer_times(hw, acc, 1.0, rec)
        self.assertIn(("hbm", "stream", 0.75, None), rec.calls)          # 3 MB read of 4 MB streamed
        self.assertIn(("hbm", "random", None, 256.0), rec.calls)

    def test_transfer_scope_reuses_identical_traffic_at_the_same_rates(self):
        from unittest.mock import patch

        from noblewoods.backends.builtin import Fields
        from noblewoods.mappers import base

        hw = _scalar_fixture()
        slower = dataclasses.replace(hw, memory=[
            dataclasses.replace(level, bandwidth_bytes_per_s=level.bandwidth_bytes_per_s / 2)
            if level.name == "hbm" else level for level in hw.memory])
        backend = Fields()
        traffic = {"hbm": {"source": LevelTraffic(read_bytes=4096.0)}}
        initial = transfer_times(hw, traffic, 1.0, backend)
        reduced_rate = transfer_times(slower, traffic, 1.0, backend)
        reduced_clock = transfer_times(hw, traffic, 0.5, backend)
        self.assertGreater(reduced_rate["memory:hbm"], initial["memory:hbm"])
        self.assertGreater(reduced_clock["memory:hbm"], initial["memory:hbm"])

        with patch.object(base, "_price_transfers", wraps=base._price_transfers) as price:
            with base.transfer_pricing_scope():
                transfer_times(hw, traffic, 1.0, backend).clear()
                self.assertEqual(transfer_times(hw, traffic, 1.0, backend), initial)
                self.assertEqual(transfer_times(slower, traffic, 1.0, backend), reduced_rate)
                self.assertEqual(transfer_times(hw, traffic, 0.5, backend), reduced_clock)
                self.assertEqual(price.call_count, 3)
                hw.memory[:] = slower.memory
                self.assertEqual(transfer_times(hw, traffic, 1.0, backend), reduced_rate)
                self.assertEqual(price.call_count, 4)
            with base.transfer_pricing_scope():
                self.assertEqual(transfer_times(hw, traffic, 1.0, backend), reduced_rate)
                self.assertEqual(price.call_count, 5)

    def test_declared_device_timing_prices_row_size(self):
        hw = load_preset("fabric_hbm")
        be = resolve_backends(hw, {"memory": "fields", "thermal": "w_per_mm2"})["memory"]
        hbm = next(m for m in hw.memory if m.name == "hbm")
        hbm = dataclasses.replace(hbm, channel_interleave_bytes=2048.0)
        small = be.access_efficiency(hbm, "random", row_bytes=64.0)[0]
        large = be.access_efficiency(hbm, "random", row_bytes=2048.0)[0]
        self.assertLess(small, large)                                   # short rows pay more activates
        read_only = be.access_efficiency(hbm, "stream", read_fraction=1.0)[0]
        self.assertGreater(read_only, 0.0)

    def test_backend_selection_is_the_same_for_all_hardware_forms(self):
        profiles = ("fabric_hbm", "nvidia_h100_sxm", ROOT / "validation/gpu/design/a100_pcie_80gb.yaml")
        for profile in profiles:
            with self.subTest(profile=str(profile)):
                hw = load_hw(profile)
                with self.assertRaisesRegex(ValueError, "memory backend 'ramulator': archived tables"):
                    resolve_backends(hw, {"memory": "ramulator"})

    def test_gathers_carry_their_row_size_to_the_evaluator(self):
        hw = _scalar_fixture()
        tab = Tensor("table", "embedding_table", 1e9, "bf16")
        out = Tensor("rows", "activation", 1000 * 64, "bf16", False)
        op = Op("g", "gather", "decode", 0.0, "bf16", (Access(tab, 1000 * 64), Access(out, 0.0, out.bytes)),
                gather_rows=1000, gather_row_bytes=64)
        wl = Workload("g", "decode", 1, 1, 1, [op])
        hw_i = __import__("noblewoods.evaluate", fromlist=["set_path"]).set_path(
            hw, "memory.hbm.channel_interleave_bytes", 2048)
        a = evaluate(hw_i, wl, backends={"memory": "fields", "thermal": "w_per_mm2"}, pin={"table": "hbm"})
        self.assertGreater(a.ops[0].terms_s["memory:hbm"], 0)
        self.assertEqual(a.options["backends"]["memory"], "fields")

    def test_timed_device_service_does_not_use_scalar_backend_fractions(self):
        hw = load_preset("fabric_hbm")
        traffic = {"hbm": {"rows": LevelTraffic(read_bytes=32, random=True, row_bytes=16)}}
        recorder = Recorder()
        declared = transfer_times(hw, traffic, 1.0)
        explicit = transfer_times(hw, traffic, 1.0, recorder)
        self.assertEqual(declared, explicit)
        self.assertEqual(recorder.calls, [])


if __name__ == "__main__":
    unittest.main()
