"""The block keeps its routing below the layer the top power grid lands from."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("make_assembly_config", ROOT / "physical/openroad/gemmini/make_assembly_config.py")
config = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(config)


def abstract(tmp_path, layers):
    obs = "".join(f"      LAYER {layer} ;\n        RECT 0 0 398 398 ;\n" for layer in layers)
    lef = tmp_path / "MeshBlock.lef"
    lef.write_text(
        "MACRO MeshBlock\n  SIZE 398 BY 398 ;\n  PIN VDD\n    PORT\n      LAYER metal6 ;\n        RECT 2 0 2.93 398 ;\n"
        f"    END\n  END VDD\n  OBS\n{obs}  END\nEND MeshBlock\n")
    return lef


def test_block_config_overrides_the_platform_routing_limit(tmp_path):
    config.block(tmp_path / "block", tmp_path / "mesh-block.v", 2.3)
    text = (tmp_path / "block" / "config.mk").read_text()
    # The platform config is read after the design config and assigns MAX_ROUTING_LAYER itself.
    assert "override export MAX_ROUTING_LAYER = metal6\n" in text


def test_abstract_obstructing_only_the_routed_layers_is_accepted(tmp_path):
    lef = abstract(tmp_path, [f"metal{i}" for i in range(1, 7)])
    assert config.obstructed_layers(lef) == {f"metal{i}" for i in range(1, 7)}
    config.check_block_layers(lef)


def test_abstract_obstructing_the_top_grid_layers_names_them(tmp_path):
    lef = abstract(tmp_path, [f"metal{i}" for i in range(1, 9)])
    with pytest.raises(ValueError, match=r"obstructs metal7, metal8 above its routing limit metal6"):
        config.check_block_layers(lef)
    with pytest.raises(ValueError, match="obstructs metal7"):
        config.top(tmp_path / "top", tmp_path / "mesh.v", 2.6, lef, tmp_path / "MeshBlock.lib", 2, 2, 10.0, 20.0)


def test_block_abstract_checks_its_own_layers():
    tcl = (ROOT / "physical/openroad/gemmini/block_abstract.tcl").read_text()
    assert "write_abstract_lef -bloat_occupied_layers" in tcl
    assert "NW_MAX_ROUTING_LAYER" in tcl and "above its routing limit" in tcl


def test_top_config_repairs_hold_on_the_routed_parasitics(tmp_path):
    lef = abstract(tmp_path, [f"metal{i}" for i in range(1, 7)])
    config.top(tmp_path / "top", tmp_path / "mesh-top.v", 3.6, lef, tmp_path / "MeshBlock.lib", 2, 2,
               config.CHANNEL_UM, config.MARGIN_UM)
    text = (tmp_path / "top" / "config.mk").read_text()
    hook = config.HERE / "post_route_hold.tcl"
    assert f"export POST_DETAIL_ROUTE_TCL = {hook}\n" in text
    script = hook.read_text()
    assert "extract_parasitics" in script and "repair_timing -hold -setup_margin 0 -hold_margin 0" in script
