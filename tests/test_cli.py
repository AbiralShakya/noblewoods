"""CLI smoke tests for workload evaluation, sweeps, calibration and references."""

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

import pytest  # noqa: E402
import yaml  # noqa: E402
from test_evaluate_calibrate import MAPPING, synthetic_trace  # noqa: E402
from test_evaluate_helpers import TILE_SKIP, TILE_THERMAL, TILE_THERMAL_CLI, tiny_decoder  # noqa: E402

from noblewoods.cli import main  # noqa: E402
from noblewoods.presets import load_preset  # noqa: E402
from noblewoods.run import load_hw, save_workload, workload_from_dict, workload_to_dict  # noqa: E402


def cli(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(list(args))
    return rc, buf.getvalue()


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.optable = self.d / "tiny.json"
        save_workload(tiny_decoder(layers=2), self.optable)

    def tearDown(self):
        self.tmp.cleanup()

    def test_op_table_round_trip(self):
        wl = tiny_decoder(layers=1)
        back = workload_from_dict(json.loads(json.dumps(workload_to_dict(wl))))
        self.assertEqual([o for o in back.ops], [o for o in wl.ops])

    @pytest.mark.usefixtures("compact_package_mesh")
    def test_run_on_3d_tile_and_h100_writes_json_with_provenance(self):
        hws = ("nvidia_h100_sxm", "google_tpu_v5e", "fabric_direct_dram")
        for hw in hws:
            out = self.d / f"{hw}.json"
            rc, text = cli("run", "--hw", hw, "--model", str(self.optable), "--json-out", str(out), "--top", "5",
                           "--mapper", "analytic", *(TILE_THERMAL_CLI if hw.startswith("tile") else []))
            self.assertEqual(rc, 0, f"{hw}: {text}")
            self.assertIn("tokens/s", text)
            self.assertIn("bound-by", text)
            data = json.loads(out.read_text())
            rep = data["results"][0]["report"]
            self.assertGreater(rep["tokens_per_s"], 0)
            self.assertAlmostEqual(rep["tokens_per_s"] * rep["step_time_s"], rep["tokens_per_step"])
            self.assertIn(f"tokens/s {rep['tokens_per_s']:,.1f}", text)
            self.assertTrue(rep["residency"])
            self.assertIn("git", data["provenance"])
            self.assertTrue(data["provenance"]["hardware_sources"][load_preset(hw).name])

    def test_run_with_overrides_and_sensitivity(self):
        out = self.d / "s.json"
        rc, text = cli("run", "--hw", "nvidia_h100_sxm", "--model", str(self.optable), "--set",
                       "memory.hbm.bandwidth=1.6TB/s", "--sensitivity", "--json-out", str(out), "--mapper", "ideal",
                       "--backend", "vector=roofline")
        self.assertEqual(rc, 0)
        self.assertIn("sensitivity", text)
        data = json.loads(out.read_text())
        self.assertEqual(data["overrides"], {"memory.hbm.bandwidth": "1.6TB/s"})
        self.assertEqual(data["results"][0]["report"]["options"]["backends"]["vector"], "roofline")
        self.assertIn("memory.hbm.energy_pj_per_bit", data["results"][0]["sensitivity"])

    def test_op_table_rejects_scenario_flags(self):
        with self.assertRaises(SystemExit):
            cli("run", "--hw", "nvidia_h100_sxm", "--model", str(self.optable), "--batch", "8", "--no-json")

    def test_errors_are_reported_not_raised(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc, _ = cli("run", "--hw", "no_such_chip", "--model", str(self.optable), "--no-json")
        self.assertEqual(rc, 2)
        self.assertIn("no hardware preset", err.getvalue())

    @unittest.skipIf(TILE_SKIP, TILE_SKIP or "")
    @pytest.mark.usefixtures("compact_package_mesh")
    def test_sweep_and_pareto(self):
        exp = {
            "name": "cli_test_sweep",
            "hardware": ["fabric_hbm", "fabric_direct_dram",
                         {"ref": "fabric_hbm_hybrid_cache", "patch": {"tiers": [{"name": "sram", "size": "8MiB"}]},
                          "label": "carrier"}],
            "models": [str(self.optable)],
            "sweep": {"tiers.sram.size": ["8MiB", "16MiB"]},
            "options": {"mapper": "analytic", "allow_mixed_terms": True},
            "output_dir": str(self.d / "results"),
        }
        path = self.d / "exp.yaml"
        path.write_text(yaml.safe_dump(exp))
        rc, text = cli("sweep", str(path))
        self.assertEqual(rc, 0)
        res = json.loads((self.d / "results" / "cli_test_sweep.json").read_text())
        self.assertEqual(len(res["records"]), 6)
        self.assertTrue(all("summary" in r for r in res["records"]))
        self.assertIn("git", res["provenance"])
        self.assertEqual(res["options"]["mapper"], "analytic")
        self.assertEqual(res["options"]["launch_mode"], "eager")
        self.assertIn("mixed_terms", res)
        carriers = {r["overrides"]["tiers.sram.size"]: r["summary"]
                    for r in res["records"] if r["hardware"] == "carrier"}
        self.assertEqual(set(carriers), {"8MiB", "16MiB"})
        for mib in (8, 16):
            self.assertLessEqual(carriers[f"{mib}MiB"]["residency_by_level"]["sram"], mib * 2 ** 20)
        rc, text = cli("pareto", str(self.d / "results" / "cli_test_sweep.json"), "--allow-mixed-terms", "--json-out",
                       str(self.d / "front.json"))
        self.assertEqual(rc, 0)
        front = json.loads((self.d / "front.json").read_text())
        self.assertGreaterEqual(len(front["front"]), 1)
        self.assertEqual(front["n_total"], 6)
        self.assertTrue(all(r["summary"]["feasible"] is True for r in front["front"]))

    def test_patch_merges_named_entries(self):
        hw = load_hw("nvidia_h100_sxm", patch={"memory": [{"name": "l2", "_delete": True},
                                                          {"name": "hbm", "capacity": "40GB", "staged_through": []}]})
        self.assertEqual([m.name for m in hw.memory], ["rf", "smem", "hbm"])
        self.assertEqual(hw.memory[2].capacity_bytes, 40e9)
        self.assertEqual(hw.memory[2].bandwidth_bytes_per_s, 3.35e12)
        with self.assertRaises(Exception):          # staged through a level that is gone: rejected
            load_hw("nvidia_h100_sxm", patch={"memory": [{"name": "l2", "_delete": True}]})

    def test_calibrate_cli(self):
        hw = load_preset("nvidia_h100_sxm")
        wl = tiny_decoder(layers=2)
        trace = self.d / "trace.json"
        trace.write_text(json.dumps(synthetic_trace(hw, wl)))
        mp = self.d / "map.yaml"
        mp.write_text(yaml.safe_dump(MAPPING))
        out = self.d / "cal.yaml"
        rc, text = cli("calibrate", "--hw", "nvidia_h100_sxm", "--model", str(self.optable), "--trace", str(trace),
                       "--map", str(mp), "--out", str(out))  # baseline analytic, see calibrate()
        self.assertEqual(rc, 0)
        self.assertIn("efficiency[matmul.bf16]", text)
        cal = load_hw(out)
        self.assertAlmostEqual(cal.unit("tensor_core").efficiency["matmul.bf16"], 0.6, places=6)
        self.assertEqual(cal.unit("tensor_core").mapper, "calibrated")

    def test_sweep_on_datasheet_chips(self):
        exp = {"name": "cli_dc_sweep", "hardware": ["nvidia_h100_sxm", "google_tpu_v5e"],
               "models": [str(self.optable)], "sweep": {"memory.hbm.energy_pj_per_bit": [3.0, 3.89]},
               "options": {"mapper": "analytic"}, "output_dir": str(self.d / "r2")}
        path = self.d / "exp2.yaml"
        path.write_text(yaml.safe_dump(exp))
        # H100 states static power, launch overhead, a thermal and a board power limit; the TPU preset cannot:
        # the sweep refuses to put them side by side ...
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc, _ = cli("sweep", str(path))
        self.assertEqual(rc, 2)
        self.assertIn("cover different cost terms", err.getvalue())
        # ... until both are evaluated on the same terms
        exp["name"] = "cli_dc_sweep_common"
        exp["options"] = {"mapper": "analytic",
                          "exclude_terms": ["static_power", "launch", "thermal", "power_limit"]}
        path.write_text(yaml.safe_dump(exp))
        rc, _ = cli("sweep", str(path))
        self.assertEqual(rc, 0)
        sweep_path = str(self.d / "r2" / "cli_dc_sweep_common.json")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc, _ = cli("pareto", sweep_path)
        self.assertEqual(rc, 2)
        self.assertIn("has no metric 'tokens_per_j'", err.getvalue())
        rc, text = cli("pareto", sweep_path, "--objectives", "tokens_per_s")
        self.assertEqual(rc, 0)
        self.assertIn("tokens_per_s max", text)

    def test_reference_listing(self):
        rc, text = cli("design", "--list")
        self.assertEqual(rc, 0)
        self.assertIn("fabric_direct_dram", text)


GDN_MODEL = str(ROOT / "tests" / "fixtures" / "hf_configs" / "qwen4_35b_a3b")      # Gated DeltaNet layers
SMALL_MODEL = str(ROOT / "tests" / "fixtures" / "hf_configs" / "smollm2_135m")


class TestBuildOptions(unittest.TestCase):
    """workloads.builders.BuildOptions through run / sweep / CLI (lead, workloads engineer's change):
    required choices have no default, the error names the flag, and the Report records them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_required_option_names_its_flag(self):
        from noblewoods.run import make_scenario, run

        out = run("nvidia_h100_sxm", GDN_MODEL, [make_scenario("prefill", 1, 4096, parallelism={"tp": 8})],
                  options={"mapper": "analytic"})
        err = out["results"][0]["error"]
        self.assertIn("gdn_chunk_size", err)
        self.assertIn("--gdn-chunk-size N", err)
        self.assertIn("build: {gdn_chunk_size: VALUE}", err)
        out = run("nvidia_h100_sxm", SMALL_MODEL, [make_scenario("train", 8, 2048, optimizer="muon")],
                  options={"mapper": "analytic"})
        self.assertIn("--muon-ns-iterations N", out["results"][0]["error"])

    def test_cli_flags_reach_the_builder_and_the_report(self):
        out = self.d / "train.json"
        rc, text = cli("run", "--hw", "nvidia_h100_sxm", "--model", SMALL_MODEL, "--phase", "train", "--batch", "4",
                       "--seq", "1024", "--optimizer", "muon", "--muon-ns-iterations", "5",
                       "--attention-impl", "dense_masked", "--build", "score_fmt=bf16", "--json-out", str(out),
                       "--mapper", "analytic")
        self.assertEqual(rc, 0)
        self.assertIn("train B=4", text)                  # the phase asked for, not the IR's train_fwd
        data = json.loads(out.read_text())
        self.assertEqual(data["build"], {"score_fmt": "bf16", "muon_ns_iterations": 5, "attention_impl": "dense_masked"})
        rep = data["results"][0]["report"]
        self.assertEqual(rep["phase"], "train")
        bo = rep["provenance"]["build_options"]
        self.assertEqual(bo["stated"], data["build"])
        self.assertEqual(bo["effective"]["muon_ns_iterations"], 5)
        self.assertEqual(bo["effective"]["attention_impl"], "dense_masked")
        self.assertEqual(bo["effective"]["score_fmt"], "bf16")

    def test_unknown_build_options_and_op_tables_are_refused(self):
        rc, text = cli("run", "--hw", "nvidia_h100_sxm", "--model", SMALL_MODEL, "--phase", "decode", "--batch",
                       "1", "--seq", "128", "--build", "chunk=64", "--no-json", "--mapper", "analytic")
        self.assertEqual(rc, 2)                           # every scenario failed (each error is printed)
        self.assertIn("unknown build option(s) ['chunk']", text)
        optable = self.d / "t.json"
        save_workload(tiny_decoder(layers=1), optable)
        with self.assertRaises(SystemExit):
            cli("run", "--hw", "nvidia_h100_sxm", "--model", str(optable), "--gdn-chunk-size", "64", "--no-json")
        from noblewoods.run import build_options
        with self.assertRaises(ValueError):
            build_options({"chunk": 64})

    def test_sweep_build_block_per_model_override_and_cli(self):
        from noblewoods.run import sweep

        exp = {"name": "build_sweep", "hardware": ["nvidia_h100_sxm"],
               "models": [{"ref": SMALL_MODEL, "label": "dense"},
                          {"ref": SMALL_MODEL, "label": "skip", "build": {"attention_impl": "skip_masked"}}],
               "scenarios": [{"phase": "prefill", "batch": 1, "seq_len": 1024}],
               "build": {"attention_impl": "dense_masked", "score_fmt": "fp32"}, "options": {"mapper": "analytic"}}
        res, _ = sweep(exp, write=False)
        by = {r["model"]: r for r in res["records"]}
        self.assertEqual(by["dense"]["workload_meta"]["build_options"]["attention_impl"], "dense_masked")
        self.assertEqual(by["skip"]["workload_meta"]["build_options"]["attention_impl"], "skip_masked")
        self.assertEqual(res["build"]["skip"], {"attention_impl": "skip_masked", "score_fmt": "fp32"})
        e = {k: r["summary"]["energy_by_component"]["compute:tensor_core"] for k, r in by.items()}
        self.assertGreater(e["dense"], e["skip"])        # the full masked score matrix does more MACs
        res2, _ = sweep(exp, write=False, build={"attention_impl": "skip_masked"})     # the CLI flags win
        self.assertTrue(all(r["workload_meta"]["build_options"]["attention_impl"] == "skip_masked"
                            for r in res2["records"]))


if __name__ == "__main__":
    unittest.main()
