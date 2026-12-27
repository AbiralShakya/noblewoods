"""What the pages of Circuits multiply a 45 nm block by at 7 and 5 nm is what the engine does to it (vlsr/stack/steps/wire.py kits)."""
from pathlib import Path

import pytest
import yaml

from vlsr import node_scaling
from vlsr import packaging_compare as pc
from vlsr.chipspec import compile_chip, runner
from vlsr.design import inspect_config
from vlsr.stack.steps import wire

ROOT = Path(__file__).resolve().parents[1]


def compiled(name):
    chip = compile_chip(yaml.safe_load((ROOT / f"examples/chips/{name}.yaml").read_text()))
    e = chip.design_edits
    path = chip.base_path.with_name(f"{e.get('package_kind', chip.base_path.stem)}.yaml")
    with runner._design_scope(e), node_scaling.use(e.get("node_nm"), clock_basis=e.get("clock_basis")):
        d = pc._design(str(path), "decode", "shared", None, 1)
        runner._mutate(d, chip, str(ROOT / "data/models/qwen3_8b/config.json"))
        found = inspect_config(d, config_dir=path.parent)
    unit, local = found["compute"][0], next(m for m in found["memory"] if m["name"] == "local")
    return {"energy": unit["energy_pj_per_mac"]["int8"], "clock": 1 / unit["freq_ghz"], "sram_area": local["area_mm2"]}


@pytest.mark.parametrize("name, key", [("nw7_vlsr_realistic", "7||asap7_signoff"), ("nw5_vlsr_realistic", "5|asap5|asap5_estimate")])
def test_the_pages_factors_are_the_compiled_chips(name, key):
    base, here, kit = compiled("nw45_vlsr_realistic"), compiled(name), wire.kits()[key]
    assert {k: here[k] / base[k] for k in base} == pytest.approx({k: kit[k] for k in base}, rel=1e-6)
