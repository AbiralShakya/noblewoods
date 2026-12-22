"""Every persistent cache key carries the engine behaviour version and the effective lowering choices
(vlsr.engine_behaviour), so results made before an engine default changed miss instead of serving stale."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _chip(**choices):
    from vlsr.chipspec import compile_chip
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_final.yaml").read_text())
    spec.setdefault("choices", {}).update(choices)
    return compile_chip(spec)


def test_default_key_is_stable_across_runs():
    from vlsr.firstanswer import anchor_key
    a, b = anchor_key(_chip()), anchor_key(_chip())
    assert a == b and "-m-" in a and "-v" in a


def test_changing_a_lowering_choice_changes_the_key():
    from vlsr.firstanswer import anchor_key
    base = _chip()
    assert anchor_key(_chip(fp32_matmul_lowering="legacy_resplit")) != anchor_key(base)
    assert anchor_key(_chip(gdn_qk_l2norm="separate_pass")) != anchor_key(base)
    # stating a default explicitly lowers the same way: same lowering tag (the spec hash itself still differs)
    from vlsr.engine_behaviour import tag
    assert tag(_chip(fp32_matmul_lowering="dtype").lowering) == tag(base.lowering)


def test_bumping_the_behaviour_version_changes_every_key(monkeypatch):
    from vlsr import engine_behaviour
    from vlsr.firstanswer import anchor_key
    chip = _chip()
    before = anchor_key(chip)
    monkeypatch.setattr(engine_behaviour, "ENGINE_BEHAVIOUR", engine_behaviour.ENGINE_BEHAVIOUR + 1)
    assert anchor_key(chip) != before


def test_old_keys_miss():
    # an entry stored under the pre-fix key (spec hash + mapper only) is not the key the engine now asks for
    from vlsr.firstanswer import anchor_key
    chip = _chip()
    assert anchor_key(chip) != f"{chip.hash}-m-{chip.mapper}"
