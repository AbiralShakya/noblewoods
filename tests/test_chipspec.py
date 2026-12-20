"""Chip spec: the three example chips compile, and unsupported fields fail with a clear error."""
from pathlib import Path

import pytest

from noblewoods.chipspec import ChipSpecError, compile_chip, load_spec, spec_hash

EX = Path(__file__).resolve().parents[1] / "examples/chips"


@pytest.mark.parametrize("name,kind", [("nw45_final", "design"), ("a100_class", "preset"), ("b300_class", "preset")])
def test_examples_compile(name, kind):
    chip = compile_chip(EX / f"{name}.yaml")
    assert chip.kind == kind and chip.name == name and len(chip.hash) == 16


def _spec(**kw):
    s = load_spec(EX / "nw45_final.yaml"); s.pop("_source")
    s.update(kw)
    return s


def test_unknown_field_is_named():
    with pytest.raises(ChipSpecError, match=r"compute\.arrays\.rows.*unknown or unsupported"):
        compile_chip(_spec(compute={"arrays": {"rows": 4}}))


def test_design_clock_is_derived():
    with pytest.raises(ChipSpecError, match=r"die\.clock_ghz.*derived"):
        compile_chip(_spec(die={"clock_ghz": 1.0}))


def test_design_vector_lanes_whole_banks():
    with pytest.raises(ChipSpecError, match="multiple of 128"):
        compile_chip(_spec(compute={"vector": {"lanes": 100}}))


def test_design_unknown_package_lists_choices():
    with pytest.raises(ChipSpecError, match="supported:.*interposer_25d"):
        compile_chip(_spec(package={"kind": "chiplet_magic"}))


def test_design_multichip_refused():
    with pytest.raises(ChipSpecError, match="single-chip"):
        compile_chip(_spec(system={"chips": 8}))


def test_design_edits_and_hash():
    chip = compile_chip(_spec())
    e = chip.design_edits
    assert e["hbm_stacks"] == 2 and e["weight_prefetch"]
    assert e["vector_circuits"]["pipelined_divider"]["count"] == 64
    assert spec_hash(_spec(memory={"hbm": {"stacks": 4}})) != chip.hash


def test_removed_gdn_engine_key_is_refused_by_name():
    # The memory-side gated-delta-rule engine was removed: a chip YAML or a fabric YAML that still declares it
    # fails with an error naming the key, never silently runs without it.
    from noblewoods.fabric import compile_fabric
    from noblewoods.presets import preset_path
    from noblewoods.spec import load_yaml
    fabric = load_yaml(preset_path("fabric_hbm"))
    fabric["logic"]["gdn_engine"] = {"lanes": 1024}
    with pytest.raises(ValueError, match=r"logic\.gdn_engine .*was removed"):
        compile_fabric(fabric)
    spec = _spec()
    spec["compute"]["special_units"]["gdn_engine"] = {"lanes": 1024}
    with pytest.raises(ChipSpecError, match=r"compute\.special_units\.gdn_engine: .*was removed"):
        compile_chip(spec)


def test_preset_overrides_and_clock():
    s = load_spec(EX / "a100_class.yaml"); s.pop("_source")
    s["die"] = {"clock_ghz": 1.2}
    s["overrides"] = {"memory.hbm.stream_efficiency": 0.9}
    chip = compile_chip(s)
    assert all(u["freq_ghz"] == 1.2 for u in chip.hardware["compute"])
    assert next(m for m in chip.hardware["memory"] if m["name"] == "hbm")["stream_efficiency"] == 0.9
    from noblewoods.spec import hardware_from_dict
    assert hardware_from_dict(chip.hardware).compute[0].freq_ghz == 1.2


def test_preset_override_must_exist():
    s = load_spec(EX / "a100_class.yaml"); s.pop("_source")
    s["overrides"] = {"memory.hbm.warp_speed": 2}
    with pytest.raises(ChipSpecError, match="does not exist"):
        compile_chip(s)


def test_preset_refuses_design_knobs():
    s = load_spec(EX / "b300_class.yaml"); s.pop("_source")
    s["compute"] = {"vector": {"lanes": 256}}
    with pytest.raises(ChipSpecError, match="not a knob"):
        compile_chip(s)


def test_design_scope_restores_logic_generator():
    import noblewoods.logic as lg
    from noblewoods.chipspec.runner import _design_scope
    vb, lp = lg.vector_bank, lg.logic_profile
    with _design_scope({"exp_unit": True, "weight_load_rows": 16}):
        assert lg.vector_bank is not vb and lg.logic_profile is not lp
    assert lg.vector_bank is vb and lg.logic_profile is lp
