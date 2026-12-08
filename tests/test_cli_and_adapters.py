"""Unit and integration tests for custom CUDA-graph/Torch-FX adapters and noblewoods CLI."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from noblewoods.cli import main as cli_main
from workloads.models import from_cuda_graph_json, from_torch_fx


class TestAdaptersAndCLI(unittest.TestCase):
    def test_from_cuda_graph_json_and_cli_pareto(self) -> None:
        payload = {
            "name": "Custom-VLA-Core",
            "batch_size": 1,
            "seq_len": 2048,
            "d_model": 2048,
            "operators": [
                {
                    "op_name": "fused_qkv_proj",
                    "macs": 2.5e9,
                    "weight_bytes": 1.4e9,
                    "state_bytes": 0.0,
                    "act_bytes": 3.2e7,
                    "precision": "nvfp4",
                },
                {
                    "op_name": "deltanet_state_step",
                    "macs": 4.0e7,
                    "weight_bytes": 0.0,
                    "state_bytes": 6.4e7,
                    "act_bytes": 8.0e6,
                    "precision": "bf16",
                },
            ],
        }
        summary = from_cuda_graph_json(payload)
        self.assertEqual(summary.name, "Custom-VLA-Core")
        self.assertEqual(len(summary.operators), 2)
        self.assertEqual(summary.operators[0].category, "attn_proj")
        self.assertEqual(summary.operators[0].precision, "nvfp4")
        self.assertEqual(summary.operators[1].category, "attn_kv_or_state")

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "custom.json"
            out_path = Path(tmpdir) / "pareto.json"
            model_path.write_text(json.dumps(payload), encoding="utf-8")
            rc = cli_main(
                [
                    "pareto",
                    "--model",
                    str(model_path),
                    "--memory-tier",
                    "dram_3d_stacked",
                    "--thermal-cap",
                    "0.85",
                    "--tpot-ms",
                    "15",
                    "--json-out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            out = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(out["arch"], "Custom-VLA-Core")
            self.assertEqual(out["n_total"], 1200)
            self.assertGreater(out["n_feasible"], 0)

    def test_from_torch_fx_duck_typed(self) -> None:
        inp = SimpleNamespace(op="placeholder", name="x", target="x", args=(), meta={"shape": (1, 128, 2048)})
        mm = SimpleNamespace(
            op="call_function",
            name="proj_mm",
            target="aten.mm",
            args=(inp,),
            meta={"shape": (1, 128, 4096)},
        )
        sdpa = SimpleNamespace(
            op="call_function",
            name="flash_sdpa",
            target="aten.scaled_dot_product_attention",
            args=(mm,),
            meta={
                "shape": (1, 128, 2048),
                "noblewoods_op": {"macs": 1.2e8, "state_bytes": 4.0e6, "act_bytes": 1.0e6},
            },
        )
        fx_graph = SimpleNamespace(nodes=[inp, mm, sdpa])
        fx_mod = SimpleNamespace(graph=fx_graph)
        summary = from_torch_fx(fx_mod, name="FX-Test", precision="mxfp8")
        self.assertEqual(summary.name, "FX-Test")
        self.assertEqual(len(summary.operators), 2)
        self.assertAlmostEqual(summary.operators[0].macs, float(128 * 2048 * 4096))
        self.assertEqual(summary.operators[0].precision, "mxfp8")
        self.assertEqual(summary.operators[1].category, "attn_kv_or_state")


if __name__ == "__main__":
    unittest.main()
