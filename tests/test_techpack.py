"""Process technology packs: the loader, the default pack's identity with the historical data files, per-run selection,
and that the evaluator's process-dependent readers go through the pack."""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from noblewoods import techpack
from noblewoods._resources import resource_path

# The files each role read before packs existed (the default pack must name exactly these).
HISTORICAL = {
    "openroad.gemmini_characterization": "openroad/nangate45_gemmini_characterization.json",
    "openroad.gemmini_blocks": "openroad/nangate45_gemmini_blocks.json",
    "openroad.fpnew": "openroad/nangate45_fpnew_characterization.json",
    "openroad.parallel_lane": "openroad/parallel_lane_characterization.json",
    "openroad.clock_handoff_record": "openroad/nangate45_four_phase_handoff.json",
    "openroad.clock_handoff_proxy": "openroad/nangate45_clock_handoff.json",
    "openroad.clock_gate": "openroad/nangate45_clock_gate.json",
    "openroad.clkbuf_x3": "openroad/nangate45_clkbuf_x3.json",
    "openroad.buffers": "openroad/nangate45_buffers.json",
    "openroad.clock_rules": "openroad/openroad_clock_rules.json",
    "openroad.logic_temperature_leakage": "openroad/logic_temperature_leakage.json",
    "openroad.inverter_nominal": "openroad/nangate45_inverter_nominal.json",
    "openroad.cell_internal_energy": "openroad/nangate45_cell_internal_energy_temperature.json",
    "openroad.bus_wire_reference": "openroad/bus_ct_metal5_1000um.json",
    "openroad.async_fifo": "openroad/nangate45_async_fifo.json",
    "openroad.pulp_fifo": "openroad/nangate45_pulp_fifo.json",
    "openroad.pulp_fifo_split": "openroad/nangate45_pulp_fifo_power_split.json",
    "openram.temperature_leakage": "openram/temperature_leakage.json",
    "derivations.pdn": "derivations/pdn.json",
}
OPTIONAL = {"openroad.clock_handoff_record"}     # read only when present, as before


def test_default_pack_names_the_historical_files():
    pack = techpack.load_techpack()
    assert pack.name == techpack.DEFAULT == "freepdk45"
    assert pack.node == "freepdk45" and not pack.carried and pack.attachment_technology is None
    assert pack.files == HISTORICAL
    for role, rel in HISTORICAL.items():
        assert techpack.data_file(role) == resource_path("data", *rel.split("/"))
        assert role in OPTIONAL or techpack.data_file(role).is_file(), role


def test_packs_ship_with_constants_and_statuses():
    assert {"freepdk45", "asap7"} <= set(techpack.pack_names())
    p45, p7 = techpack.load_techpack("freepdk45"), techpack.load_techpack("asap7")
    assert p45.constant("memory.hbm.standby_refresh_w") == 21.592
    assert p7.constants["device.fo4.TT_0.7V_27C"]["status"] == "measured-only"
    assert p7.node == "asap7" and p7.attachment_technology == "45nm"
    assert set(p7.carried) == set(p7.files), "every runtime file is carried from 45 nm until ASAP7 has its own"
    s = p7.summary()
    assert s["carried_roles"] and "PREDICTIVE" in s["label"]


def test_unknown_pack_and_role_fail_clearly(tmp_path):
    with pytest.raises(ValueError, match="unknown techpack"):
        techpack.load_techpack("nope")
    with pytest.raises(KeyError, match="no file for role"):
        techpack.load_techpack().file("nope")
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema: wrong\n")
    with pytest.raises(ValueError, match="schema"):
        techpack.load_techpack(bad)


def test_use_switches_and_restores():
    assert techpack.active().name == "freepdk45"
    with techpack.use("asap7") as p:
        assert p.name == techpack.active().name == "asap7"
        with techpack.use(None):
            assert techpack.active().name == "asap7"
    assert techpack.active().name == "freepdk45"


def test_hardware_selects_its_pack():
    assert techpack.pack_for_hardware({"process": "asap7"}).name == "asap7"
    # A node alone keeps the active pack (so an uncharacterized node is still refused, not silently carried).
    assert techpack.pack_for_hardware({"dies": [{"name": "l", "role": "logic", "node": "asap7"}]}) is None
    assert techpack.pack_for_hardware({"extends": "fabric_hbm"}) is None
    assert techpack.pack_for_config({"hardware": {"process": "asap7"}}).name == "asap7"


def _custom_pack(tmp_path, role, payload):
    """A pack identical to the default except one role, whose file is written under a temporary data root."""
    base = yaml.safe_load(techpack.load_techpack().path and open(techpack.load_techpack().path).read())
    rel = f"techpack_test/{tmp_path.name}/{role}.json"
    dest = resource_path("data", *rel.split("/"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload))
    base["runtime"]["name"] = "custom"
    base["runtime"]["files"][role] = rel
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(base))
    return path, dest.parent


def test_readers_go_through_the_pack(tmp_path):
    """Swapping one file in a pack changes what the evaluator reads (the reader is not hard-wired)."""
    from noblewoods.clock_domains import clock_gate
    from noblewoods.link_endpoint import characterization

    original = clock_gate()
    changed = dict(original, cell="CUSTOM_ICG")
    path, root = _custom_pack(tmp_path, "openroad.clock_gate", changed)
    try:
        with techpack.use(path):
            assert clock_gate()["cell"] == "CUSTOM_ICG"
            assert characterization() == json.loads(resource_path("data", "openroad", "parallel_lane_characterization.json").read_text())
        assert clock_gate() == original
    finally:
        shutil.rmtree(root)


def test_default_readers_return_the_historical_contents():
    from noblewoods.backends.openroad import block_library
    from noblewoods.backends.openroad_vector import _read
    from noblewoods.clock_domains import clock_gate
    from noblewoods.clock_htree import _rules, clock_cell
    from noblewoods.derivations.async_fifo import _record as fifo
    from noblewoods.link_endpoint import characterization
    from noblewoods.thermal_leakage import logic_curve

    load = lambda rel: json.loads(resource_path("data", *rel.split("/")).read_text())
    assert clock_gate() == load(HISTORICAL["openroad.clock_gate"])
    assert characterization() == load(HISTORICAL["openroad.parallel_lane"])
    assert _rules() == load(HISTORICAL["openroad.clock_rules"])
    assert _read() == load(HISTORICAL["openroad.fpnew"])
    assert fifo() == load(HISTORICAL["openroad.async_fifo"])
    assert clock_cell().name == load(HISTORICAL["openroad.clkbuf_x3"]).get("cell", "CLKBUF_X3")
    assert len(block_library()) > 0
    assert logic_curve()[2] == load(HISTORICAL["openroad.logic_temperature_leakage"])["source"]
