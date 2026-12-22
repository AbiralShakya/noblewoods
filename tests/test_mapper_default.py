"""A run can name its contraction mapper, and every result records the mapper it used. The default (the pinned
AccelForge, or the analytic mapper with a diagnostic where it is absent) is checked in test_cli and test_mcp_and_doctor."""
from pathlib import Path

import pytest

import vlsr.mappers.base as mapper_base
from vlsr.design import evaluate_config

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "examples/design/sram_striping.yaml"


@pytest.fixture
def without_accelforge(monkeypatch):
    available = mapper_base.is_available
    monkeypatch.setattr(mapper_base, "is_available", lambda name: name != "accelforge" and available(name))


def test_named_analytic_mapper_runs_and_is_recorded(without_accelforge):
    from vlsr.spec import load_yaml

    design = load_yaml(DESIGN)
    design["options"] = {**(design.get("options") or {}), "mapper": "analytic"}
    result = evaluate_config(design, config_dir=DESIGN.parent)
    assert result["contraction_mapper"] == "analytic"


def test_chip_spec_mapper_is_checked_and_kept_out_of_the_hardware_hash():
    from vlsr.chipspec import ChipSpecError, compile_chip, load_spec

    spec = load_spec(ROOT / "examples/chips/nw45_final.yaml")
    base = compile_chip(dict(spec))
    named = compile_chip({**spec, "options": {"mapper": "analytic"}})
    assert named.mapper == "analytic" and named.hash == base.hash
    from vlsr.firstanswer import anchor_key
    # a95fe8d: the key now ends with the engine behaviour tag ("-v<N>-l<hash>") after the mapper.
    from vlsr.engine_behaviour import effective_choices, tag
    assert anchor_key(named) == f"{named.hash}-m-analytic{tag(effective_choices())}"
    with pytest.raises(ChipSpecError):
        compile_chip({**spec, "options": {"mapper": "timeloop"}})
