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
COMPILED_SHA256 = "316291aad38f601acf5928237a5926aedcee36e2e0e981ef078a3471b029fdd3"
# The results of the full evaluation, recorded at ffadb4e with `vlsr design --offline --json-out` (the CLI's
# JSON and console output were byte-identical before and after). Floats compare exactly. About 5 minutes.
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


@pytest.mark.skipif(not os.environ.get("VLSR_SLOW"), reason="full evaluation takes minutes; set VLSR_SLOW=1")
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
