"""calibrate.py on a synthetic torch.profiler trace with known per-class efficiencies."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import tiny_decoder, toy_hw  # noqa: E402

from noblewoods.calibrate import calibrate, format_calibration, load_mapping, load_trace  # noqa: E402
from noblewoods.evaluate import evaluate  # noqa: E402

MAPPING = {
    r"(L\d+\.(qkv|o_proj|up|down)|lm_head)": "sm90_xmma_gemm",
    r"L\d+\.(norm\d|swiglu)": "elementwise_kernel",
    r"L\d+\.attention": "flash_fwd",
    r"embed": "indexSelect",
}
KERNEL_OF = [(k, v) for k, v in MAPPING.items()]
TRUE_ETA = {"matmul": 0.6, "vector": 0.3, "gather": 0.5}


def synthetic_trace(hw, wl, steps=2):
    """Kernel durations = ideal roofline time / true efficiency of the op's class."""
    import re

    # The same causal timing basis that calibration evaluates against.
    ideal = evaluate(hw, wl, mapper="ideal", thermal_policy="ignore", provenance=False)
    events, ts = [], 0.0
    for s in range(steps):
        events.append({"ph": "X", "cat": "user_annotation", "name": f"ProfilerStep#{s}", "ts": ts, "dur": 1})
        for rec in ideal.ops:
            kname = next(k for o, k in KERNEL_OF if re.fullmatch(o, rec.name))
            if rec.kind == "fused":
                dur = rec.time_s / 0.4
            else:
                dur = rec.time_s / TRUE_ETA[rec.kind]
            events.append({"ph": "X", "cat": "kernel", "name": f"{kname}_{rec.kind}", "ts": ts, "dur": dur * 1e6})
            ts += dur * 1e6
        events.append({"ph": "X", "cat": "kernel", "name": "unrelated_memcpy", "ts": ts, "dur": 3.0})
    return {"traceEvents": events}


class TestCalibrate(unittest.TestCase):
    def test_recovers_known_efficiencies_and_reduces_error(self):
        hw = toy_hw()
        wl = tiny_decoder(layers=2)
        res = calibrate(hw, wl, load_trace(synthetic_trace(hw, wl)), load_mapping(MAPPING))
        self.assertEqual(res.steps, 2)
        self.assertAlmostEqual(res.efficiency["mxu"]["matmul.bf16"], 0.6, places=9)
        self.assertAlmostEqual(res.efficiency["vpu"]["vector.bf16"], 0.3, places=9)
        self.assertAlmostEqual(res.efficiency["vpu"]["gather.bf16"], 0.5, places=9)
        by = {e.ops: e for e in res.entries}
        for key in (KERNEL_OF[0][0], KERNEL_OF[1][0], KERNEL_OF[3][0]):
            self.assertLess(abs(by[key].err_after), 1e-9, key)
        self.assertLess(res.mape_after, res.mape_before)
        self.assertIn("unrelated_memcpy", res.unmatched_kernels)
        self.assertEqual(res.hardware.unit("mxu").efficiency["matmul.bf16"], res.efficiency["mxu"]["matmul.bf16"])
        # the calibrated spec now prices matmuls with the "calibrated" status
        r = evaluate(res.hardware, wl, mapper="calibrated")
        statuses = {m["status"] for o in r.ops for k, m in o.models.items() if k == "mapping:mxu"}
        self.assertEqual(statuses, {"calibrated"})
        self.assertIn("MAPE", format_calibration(res))


if __name__ == "__main__":
    unittest.main()
