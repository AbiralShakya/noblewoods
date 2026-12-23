"""The default process pack changes nothing: the 45 nm reference design compiles and evaluates to the same bytes as
before process packs existed (digests recorded at ffadb4e, the commit before process packs)."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from vlsr import techpack

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "examples" / "design" / "packaging" / "interposer_25d.yaml"
# sha256 of json.dumps(inspect_config(REFERENCE), sort_keys=True, default=str). Re-recorded Dec 22 2026: the compiled
# output gained metadata fields, longer source text and the vlsr package name; no hardware value changed.
# Re-recorded Dec 23 2026 (engine behaviour 8): HBM carries random data by default. Of 4,014 values eight moved: the HBM's
# read energy, 2.6179 -> 3.1951 pJ a bit, and its write energy, 1.6983 -> 2.2755, in three places each, and the derivation of each. No time or size moved.
COMPILED_SHA256 = "e6370cddc12ac5e63474481d0d3112fbb3fc3927a0b74086976e2027be94f04a"
# The results of the full evaluation, with HotSpot (without it there is no energy to compare). Floats compare exactly. About 2 minutes. First recorded at ffadb4e,
# where naming the pack changed nothing. Recorded again Dec 23 2026 at engine behaviour 10: the engine had moved since and nobody runs this by default.
# The first public release (33dea63f) already gave 8.3856 tokens/s for the 7.9453 on record. Since that release no time moved; HBM energy rose 19% (random data) and
# SRAM leakage fell below 50 C, 10.817 -> 10.800 J a token.
EVALUATED = Path(__file__).resolve().parent / "data" / "techpack_golden_interposer_25d.json"


def _digest(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True, default=str).encode()).hexdigest()


def test_default_compiled_hardware_is_bit_identical():
    from vlsr.design import inspect_config

    assert techpack.active().name == "freepdk45"
    assert _digest(inspect_config(str(REFERENCE))) == COMPILED_SHA256


def test_naming_the_default_pack_changes_nothing(tmp_path):
    import yaml
    from vlsr.design import inspect_config

    spec = yaml.safe_load(REFERENCE.read_text())
    spec["hardware"]["process"] = "freepdk45"
    spec["workload"]["model"] = str((REFERENCE.parent / spec["workload"]["model"]).resolve())
    path = tmp_path / "named.yaml"
    path.write_text(yaml.safe_dump(spec))
    assert _digest(inspect_config(str(path))) == COMPILED_SHA256


@pytest.mark.skipif(not (os.environ.get("VLSR_SLOW") and os.environ.get("VLSR_HOTSPOT")), reason="full evaluation takes minutes; set VLSR_SLOW=1 and VLSR_HOTSPOT")
def test_default_evaluation_is_bit_identical():
    from vlsr.design import evaluate_config

    os.environ["HF_HUB_OFFLINE"] = "1"
    import yaml

    expected = json.loads(EVALUATED.read_text())
    # The recorded results were made with the analytic contraction mapper (the environment had no AccelForge): name it.
    spec = yaml.safe_load(REFERENCE.read_text())
    spec["options"] = {**(spec.get("options") or {}), "mapper": "analytic"}
    results = evaluate_config(spec, config_dir=REFERENCE.parent)["results"]
    assert {key: results[key] for key in expected} == expected
