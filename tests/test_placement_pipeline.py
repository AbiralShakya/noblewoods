import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

from noblewoods.design import evaluate_config
from noblewoods.evaluate import plan_residency
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.mappers import CapacityError
from noblewoods.pipeline import compose_pipeline, prepare_speculative
from noblewoods.placement import prepare_placement
from noblewoods.run import ModelSource, make_scenario
from noblewoods.spec import HardwareSpec, MemoryLevel


def one_op(name, accesses, *, seq=1, meta=None):
    return Workload(name, "decode", 1, seq, 1,
                    [Op("read", "vector", "decode", 1, "int8", accesses=tuple(accesses))], meta or {})


class PlacementPipelineTest(unittest.TestCase):
    def test_reuse_fit_and_spill(self):
        warm = Tensor("L0.warm", "weight", 8, "int8")
        hot = Tensor("L1.hot", "weight", 8, "int8")
        wl = one_op("test", [Access(warm, 8), Access(hot, 80)])
        rules = [{"tensor": "L*.*", "class": "weight", "layers": "0-1", "levels": ["sram", "hbm"]}]
        hw = HardwareSpec("test", [], [MemoryLevel("sram", 10, 1, 1), MemoryLevel("hbm", 20, 1, 1)])
        placed, pref, aliases = prepare_placement(wl, rules)
        home, records, used = plan_residency(hw, placed, preferred=pref, aliases=aliases)
        self.assertEqual(home, {hot.name: "sram", warm.name: "hbm"})
        self.assertEqual(used, {"sram": 8, "hbm": 8})
        self.assertIn("spill", records[-1].reason)
        with self.assertRaises(CapacityError):
            plan_residency(hw, placed, preferred={name: ("sram",) for name in pref})

    def test_expert_placement_preserves_bytes(self):
        bank = Tensor("L0.moe.experts.down", "weight", 64, "int8")
        meta = {"expert_banks": {bank.name: {"experts": {
            "4": {"probability": 0.25, "expected_reads": 0.25},
            "5": {"probability": 0.75, "expected_reads": 0.75},
        }}}}
        wl = one_op("moe", [Access(bank, 32)], meta=meta)
        placed, pref, _ = prepare_placement(wl, [
            {"tensor": "L*.moe.experts.*", "experts": "hot:1", "level": "sram"},
            {"tensor": "L*.moe.experts.*", "experts": "cold:1", "level": "hbm"},
        ])
        self.assertEqual(pref, {bank.name + "#expert=4": ("hbm",), bank.name + "#expert=5": ("sram",)})
        self.assertEqual(placed.resident_bytes(), wl.resident_bytes())
        self.assertEqual(placed.traffic_bytes(), wl.traffic_bytes())
        self.assertEqual([a.read_bytes for a in placed.ops[0].accesses], [8, 24])

    def test_pipeline_shares_one_cache_per_model_and_keeps_models_separate(self):
        weight = Tensor("w", "weight", 8, "int8")
        c4 = Tensor("kv", "kv_cache", 4, "bf16", shared_across_batch=False)
        c5 = Tensor("kv", "kv_cache", 5, "bf16", shared_across_batch=False)
        a = one_op("a", [Access(weight, 8), Access(c4, 4)], seq=4)
        a_next = one_op("a", [Access(weight, 8), Access(c5, 5)], seq=5)
        b = one_op("b", [Access(weight, 8)], seq=5)
        composed = compose_pipeline([("draft", a), ("draft", a_next), ("target", b)])
        self.assertEqual(composed.resident_bytes(), 21)
        self.assertEqual(composed.traffic_bytes(), {"weight": 24, "kv_cache": 9})
        self.assertEqual(composed.ops[0].accesses[1].tensor.bytes, 5)
        self.assertEqual(composed.ops[-1].deps, ("draft.1.read",))
        hw = HardwareSpec("test", [], [MemoryLevel("sram", 20, 1, 1)])
        with self.assertRaises(CapacityError):
            plan_residency(hw, composed)

    def test_speculative_target_verifies_a_cached_block(self):
        fixture = Path(__file__).parent / "fixtures" / "hf_configs" / "smollm2_135m" / "config.json"
        config = json.loads(fixture.read_text())
        config.update(num_hidden_layers=1, hidden_size=64, intermediate_size=128,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=64)
        with tempfile.TemporaryDirectory() as tmp:
            draft_path = Path(tmp) / "draft.json"
            target_path = Path(tmp) / "target.json"
            tokenizer_path = Path(tmp) / "tokenizer.json"
            eos_id = config["eos_token_id"]
            vocab_size = config["vocab_size"]
            vocab = {"</s>" if index == eos_id else f"token{index}": index for index in range(vocab_size)}
            draft_path.write_text(json.dumps(config))
            tokenizer_path.write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab, "merges": []}}))
            target_config = {**config, "num_hidden_layers": 2}
            target_path.write_text(json.dumps(target_config))
            precision = dict(weights="int8", activations="int8", kv_cache="bf16", compute="int8")
            graph = {
                "pools": {"shared": {"hardware": "fabric_speculative"}},
                "stages": [
                    {"name": name, "pool": "shared", "workload": {
                        "model": str(path), "phase": "decode", "batch": 1, "context": 8,
                        "precision": precision,
                    }, "placement": [{"class": cls, "level": tier} for cls in ("weight", "embedding_table")]}
                    for name, path, tier in (("draft", draft_path, "sram"), ("target", target_path, "hbm"))
                ],
                "schedule": {"policy": "speculative", "draft": "draft", "verifier": "target",
                             "lookahead": 2, "acceptance": 0.5},
                "options": {"mapper": "analytic", "exclude_terms": ["thermal"], "estimate_range": False},
            }
            result = evaluate_config(graph, detail=True)
            for stage in graph["stages"]:
                single = evaluate_config({**graph, "stages": [stage], "schedule": {"policy": "sequential"}},
                                         detail=True)
                self.assertFalse(any(row["retained"] for row in single["detail"][stage["name"]]["residency"]))

            for stage in graph["stages"]:
                stage["workload"]["batch"] = 4
            graph["schedule"].update(lookahead=4, acceptance=2.0 ** -269)
            rare = evaluate_config(graph)
            branches = rare["stages"][0]["constraints"]["branches"]
            # Catch-up occurs if any sequence accepts its entire proposal.
            all_accepted = Fraction(graph["schedule"]["acceptance"]) ** graph["schedule"]["lookahead"]
            no_catchup = (1 - all_accepted) ** graph["stages"][0]["workload"]["batch"]
            expected = float(1 - no_catchup)
            self.assertEqual(expected, 2.0 ** -1074)
            self.assertEqual(branches["with_catchup"]["probability"], expected)
            self.assertEqual(branches["without_catchup"]["probability"], float(no_catchup))

            tokenizer_path.write_text(json.dumps(
                {"model": {"type": "BPE", "vocab": {**vocab, "outside": vocab_size}, "merges": []}}))
            with self.assertRaisesRegex(ValueError, r"mapped token ID 64 is outside the valid score range"):
                evaluate_config(graph)

        self.assertAlmostEqual(result["results"]["tokens_per_request"], 1.75)
        self.assertAlmostEqual(result["schedule"]["catchup_probability"], 0.25)
        tokenizer = result["schedule"]["tokenizer"]
        self.assertEqual(tokenizer["status"], "verified")
        draft_eos, target_eos = tokenizer["eos_token_ids"]
        self.assertEqual(draft_eos, [eos_id])
        self.assertEqual(target_eos, [eos_id])
        normal = result["detail"]["draft_round"]
        catchup = result["detail"]["draft_with_catchup"]
        verify = result["detail"]["verify"]
        stages = normal["provenance"]["workload_meta"]["pipeline_stages"]
        self.assertEqual([(stage["stage"], stage["outputs"]) for stage in stages],
                         [("proposal", 1), ("proposal", 1)])
        self.assertEqual(verify["tokens_per_step"], 3)
        self.assertEqual(verify["seq_len"] - verify["tokens_per_step"], 8)
        self.assertGreater(catchup["step_time_s"], normal["step_time_s"])
        expected = {f"proposal.proposal_{value}.{i}" for value in ("scores", "token") for i in range(2)}
        for branch in (normal, catchup):
            self.assertEqual({row["tensor"] for row in branch["residency"] if row["retained"]}, expected)
        for report, tier in ((normal, "sram"), (verify, "hbm")):
            weights = [row for row in report["residency"] if row["cls"] in ("weight", "embedding_table")]
            self.assertTrue(weights)
            self.assertTrue(all(row["level"] == tier for row in weights))

    def test_speculative_checks_score_support_and_keeps_rare_branches(self):
        fixture = Path(__file__).parent / "fixtures" / "hf_configs" / "smollm2_135m" / "config.json"
        config = json.loads(fixture.read_text())
        config.update(num_hidden_layers=1, hidden_size=64, intermediate_size=128,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=64)
        scenario = make_scenario("decode", 1, 8)
        with tempfile.TemporaryDirectory() as tmp:
            draft_path, target_path = Path(tmp, "draft.json"), Path(tmp, "target.json")
            Path(tmp, "tokenizer.json").write_text(json.dumps(
                {"model": {"type": "BPE", "vocab": {"!": 0, "</s>": 2}, "merges": []}}))
            draft_path.write_text(json.dumps({**config, "max_position_embeddings": 12}))
            target_path.write_text(json.dumps({**config, "max_position_embeddings": 32}))
            no_catchup = prepare_speculative(ModelSource(str(draft_path)), ModelSource(str(target_path)),
                                             scenario, proposal_tokens=4, acceptance=0)
            self.assertIsNone(no_catchup.catchup)
            self.assertEqual(no_catchup.catchup_probability, 0)

            draft_path.write_text(json.dumps({**config, "max_position_embeddings": 13}))
            rare = prepare_speculative(ModelSource(str(draft_path)), ModelSource(str(target_path)),
                                       scenario, proposal_tokens=4, acceptance=1e-6)
            self.assertIsNotNone(rare.catchup)
            self.assertAlmostEqual(rare.catchup_probability / 1e-24, 1)

            likely = prepare_speculative(ModelSource(str(draft_path)), ModelSource(str(target_path)),
                                         make_scenario("decode", 64, 8), proposal_tokens=1, acceptance=0.5)
            self.assertEqual(likely.catchup_probability, 1)
            self.assertAlmostEqual(likely.no_catchup_probability / (0.5 ** 64), 1)

            draft = ModelSource(str(draft_path))
            draft.cfg = replace(draft.model_config(), unpadded_vocab_size=63)
            with self.assertRaisesRegex(ValueError, "same valid vocabulary.+63 and 64"):
                prepare_speculative(draft, ModelSource(str(target_path)), scenario, proposal_tokens=4, acceptance=0)
