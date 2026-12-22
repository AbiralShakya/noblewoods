"""Chip-spec power block and vector-bank clock gating (vlsr/chipspec/data/power_modes.json)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
CARD = json.loads((ROOT / "vlsr/chipspec/data/power_modes.json").read_text())


def _mutated(power):
    from vlsr.chipspec.runner import _mutate
    d = {"workload": {"phase": "decode"}, "hardware": {"logic": {}}}
    _mutate(d, SimpleNamespace(design_edits={"power": power}, spec={}), "m")
    return d["hardware"]["logic"]


def test_power_block_installs_the_card_options():
    logic = _mutated({"clock_gating": "arrays+vector", "power_gating": "race_to_idle"})
    assert logic["array_clock_gating"] == CARD["array_clock_gating"]
    assert logic["vector_clock_gating"] == CARD["vector_clock_gating"]
    assert logic["array_power_modes"]["mode"] == "race_to_idle"
    dv = _mutated({"clock_gating": "arrays", "dvfs": "array_kernels"})["array_power_modes"]
    # the DVFS law comes from the ngspice sweep fit, not the card's race-to-idle defaults
    fit = json.loads((ROOT / "physical/power/vdd_fit.json").read_text())
    assert (dv["mode"], dv["vt"], dv["alpha"]) == ("dvfs", fit["vt"], fit["alpha"])


@pytest.mark.parametrize("power,msg", [({"clock_gating": "arrays", "power_gating": "race_to_idle",
                                         "dvfs": "array_kernels"}, "power.dvfs"),
                                       ({"clock_gating": "all"}, "power.clock_gating")])
def test_power_block_refuses_inconsistent_choices(power, msg):
    import yaml
    from vlsr.chipspec import compile_chip
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_final.yaml").read_text())
    spec["power"] = power
    with pytest.raises(ValueError, match=msg):
        compile_chip(spec)


def test_vector_clock_gating_uses_the_vector_busy_time():
    # E = E_idle [g (b + (1 - b) r) + (1 - g)]: vector busy 0.5 of the step, g = 0.9998, r = 132.5 / 1124.7.
    from vlsr.array_clock_gating import apply, parse
    cfg = parse(CARD["vector_clock_gating"])
    energy = {"clock:vpu": 1.0, "clock:mxu": 1.0}
    terms = [{"compute:vpu": 0.25, "compute:mxu": 0.1}, {"compute:vpu": 0.25}]
    apply(energy, terms, 1.0, "vpu", cfg)
    g, r = 0.9998, 132.5 / 1124.7
    assert energy["clock:vpu"] == pytest.approx(g * (0.5 + 0.5 * r) + (1 - g))
    assert energy["clock:mxu"] == 1.0


def test_power_gating_brings_array_clock_gating():
    import yaml
    from vlsr.chipspec import compile_chip
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_final.yaml").read_text())
    spec["power"] = {"power_gating": "race_to_idle"}
    assert compile_chip(spec).design_edits["power"] == {"power_gating": "race_to_idle", "clock_gating": "arrays"}
