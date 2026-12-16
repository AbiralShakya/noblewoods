"""ComputeUnit.work_group: matrix units sharing one output tile, so GEMMs pay tile quantization,
wave quantization over groups and per-tile operand re-reads at the input port."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from test_evaluate_helpers import gemm, wl_of  # noqa: E402

from noblewoods.evaluate import evaluate, set_path  # noqa: E402
from noblewoods.spec import load_hardware  # noqa: E402

EX = ("thermal", "power_limit", "launch", "static_power")


def _hw(**group):
    hw = load_hardware(ROOT / "noblewoods" / "presets" / "hw" / "real" / "nvidia_a100_sxm4_80gb.yaml")
    return hw if not group else set_path(hw, "compute.sm_tensor.work_group", group)


def _compute(hw, m, n, k):
    return evaluate(hw, wl_of([gemm("g", m, n, k)]), mapper="analytic", exclude_terms=EX).ops[0].terms_s["compute:sm_tensor"]


class TestWorkGroupTiles(unittest.TestCase):
    def test_last_wave_is_paid_whole(self):
        # one 16 x 8 bf16 MMA tile of partial sums per group: 108 tiles fill one wave, 109 need two
        hw = _hw(units=1, accumulator_bytes=16 * 8 * 2)
        one, two = _compute(hw, 16, 8 * 108, 4096), _compute(hw, 16, 8 * 109, 4096)
        self.assertAlmostEqual(two / one, 2.0, places=6)

    def test_never_faster_than_per_unit_waves(self):
        plain, grouped = _hw(), _hw(units=1, accumulator_bytes=256 * 1024)
        for m, n, k in ((128, 4096, 4096), (2048, 4096, 4096), (300, 1000, 512)):
            self.assertGreaterEqual(_compute(grouped, m, n, k), _compute(plain, m, n, k) * (1 - 1e-12))

    def test_input_port_pays_tile_rereads(self):
        hw = set_path(_hw(units=1, accumulator_bytes=16 * 8 * 2), "compute.sm_tensor.operand_ingress_bytes_per_s", 1e9)
        res = evaluate(hw, wl_of([gemm("g", 64, 64, 256)]), mapper="analytic", exclude_terms=EX)
        notes = " ".join(res.ops[0].notes) if hasattr(res.ops[0], "notes") else ""
        t = res.ops[0].terms_s["compute:sm_tensor"]
        compulsory = (64 * 256 + 256 * 64) * 2 / 1e9           # input operands; the output leaves by its own path
        rereads = 256 * 2 * (64 * (8 - 1) + 64 * (4 - 1)) / 1e9
        self.assertGreater(t, compulsory)
        self.assertAlmostEqual(t / (compulsory + rereads), 1.0, places=6)
        self.assertTrue(not notes or "per-tile re-reads" in notes)

    def test_tile_issue_edge_keeps_large_tiles(self):
        # each tile wave pays one array edge, so a large GEMM chooses a large tile, not the bare MMA tile
        import re
        hw = _hw(units=1, accumulator_bytes=256 * 1024)
        op = evaluate(hw, wl_of([gemm("g", 4096, 4096, 4096)]), mapper="analytic", exclude_terms=EX).ops[0]
        tile = re.search(r"work-group tile (\d+)x(\d+)", " ".join(op.notes))
        self.assertIsNotNone(tile)
        self.assertGreaterEqual(int(tile[1]) * int(tile[2]), 64 * 64)

    def test_tile_issue_edge_keeps_large_tiles(self):
        # each tile wave pays one array edge, so a large GEMM chooses a large tile, not the bare MMA tile
        import re
        hw = _hw(units=1, accumulator_bytes=256 * 1024)
        op = evaluate(hw, wl_of([gemm("g", 4096, 4096, 4096)]), mapper="analytic", exclude_terms=EX).ops[0]
        tile = re.search(r"work-group tile (\d+)x(\d+)", " ".join(op.notes))
        self.assertIsNotNone(tile)
        self.assertGreaterEqual(int(tile[1]) * int(tile[2]), 64 * 64)

    def test_gpu_designs_model_one_unit_per_tensor_core(self):
        # rule 12: A100 and H200 declare one unit per Tensor Core (4 per SM), so the array edge is
        # computed from the same per-core shape on both, not from an SM-aggregated unit
        from noblewoods.spec import TENSOR_CORE_EDGE_BASIS
        from noblewoods.run import load_hw
        edges = {}
        for card, sms in (("a100_pcie_80gb", 108), ("h200_sxm", 132)):
            unit = load_hw(ROOT / "validation/gpu/design" / f"{card}.yaml").compute[0]
            self.assertEqual((unit.count, unit.work_group["units"]), (4 * sms, 4))
            self.assertIsNone(unit.pipeline_fill_drain_cycles)
            self.assertEqual(unit.array_edge_basis, TENSOR_CORE_EDGE_BASIS)
            edges[card] = unit.array_edge_cycles(sum(unit.shape) - 2)
        self.assertEqual(edges, {"a100_pcie_80gb": 18, "h200_sxm": 18})
        self.assertIn("assumed systolic fill/drain", TENSOR_CORE_EDGE_BASIS)

    def test_invalid_group(self):
        for group in ({"units": 5, "accumulator_bytes": 1024}, {"units": 1}, {"units": 1, "accumulator_bytes": -1.0}):
            with self.assertRaises(ValueError):
                _hw(**group).validate()


if __name__ == "__main__":
    unittest.main()
