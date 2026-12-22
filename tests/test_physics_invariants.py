"""Physics invariants: installed rates, energies and scopes that must hold whatever the design's counts are."""
import copy
import math
from pathlib import Path

import pytest

import vlsr
from vlsr.chipspec import compile_chip, load_spec
from vlsr.chipspec.runner import _design_scope
from vlsr.presets import preset_path
from vlsr.spec import hardware_from_dict, load_hardware, load_yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "tests/fixtures/hf_configs/smollm2_135m/config.json")
CHIPS = ROOT / "examples/chips"
WIRE = ("link:wafer_stitch", "router:wafer_stitch")
PORT = ("compute:mxu", "router:wafer_stitch")


# ---- 1: wafer-scale compute-to-router crossing --------------------------------------------------------------------
@pytest.fixture(scope="module")
def wafer():
    return load_hardware(preset_path("fabric_wafer_sram"))


def _instance_rate(bridge):
    return bridge.parallel_words * bridge.word_bytes / bridge.seconds()


def test_each_reticle_port_carries_a_whole_stitch_link(wafer):
    port, link = wafer.meta["_clock_bridges"][PORT], wafer.links["wafer_stitch"]
    reticles = len(wafer.meta["fabric"]["wafer_stitch"]["reticles"])
    assert port.instances == reticles == 60
    assert _instance_rate(port) >= link.bandwidth_bytes_per_s                     # was 2.4 of 40 GB/s
    # Rate matched: one lane fewer would throttle the link.
    assert _instance_rate(port) * (port.parallel_words - 1) / port.parallel_words < link.bandwidth_bytes_per_s


def test_reticle_port_area_and_power_cover_every_installed_lane(wafer):
    from vlsr.clock_domains import sized_handoff
    port = wafer.meta["_clock_bridges"][PORT]
    lane = sized_handoff(PORT, port.word_bytes, 1, port.source_ghz, port.destination_ghz, style=port.style)
    for field in ("area_mm2", "leakage_w", "idle_clock_w"):
        assert getattr(port, field) == pytest.approx(getattr(lane, field) * port.parallel_words * port.instances)
    stitch = wafer.meta["fabric"]["wafer_stitch"]
    assert 0 < stitch["max_region_clock_handoffs_mm2"]
    assert stitch["max_region_used_area_mm2"] <= stitch["area_mm2_per_region"]


def test_reticle_port_does_not_limit_a_stitch_stream(wafer):
    from vlsr.clock_domains import bridge_component, stitch_fifo_times
    from vlsr.wafer import WaferTraffic
    router = WaferTraffic(wafer)
    router.retain_packets = True
    transfer = router.multicast(1 << 24)
    extra, _ = stitch_fifo_times(wafer, (transfer,), 1.0, 1.0)
    # Every reticle ejects the whole payload through its one port, at about one link's rate: near the wire schedule's own
    # time, where a one-lane port took 16 times the link's.
    assert extra[bridge_component(PORT)] < 0.2 * transfer.seconds


# ---- 2: chip-spec vector lanes ------------------------------------------------------------------------------------
def _vector_unit(arrays, multiple=1, **edits):
    import vlsr.logic as lg
    with _design_scope({"array_count": arrays, "vector_multiple": multiple, **edits}):
        profile = lg.logic_profile("wafer_like", array_count=arrays)
    return next(unit for unit in profile["compute"] if unit["kind"] == "vector")


@pytest.mark.parametrize("multiple", [1, 3])
@pytest.mark.parametrize("arrays", [1, 3, 8, 9, 11, 31, 32, 33, 64, 72, 100])
def test_die_keeps_its_stated_vector_lanes_at_any_array_count(arrays, multiple):
    edits = {"exp_unit": True, "sfu": True}
    unit, reference = _vector_unit(arrays, multiple, **edits), _vector_unit(1, multiple, **edits)
    assert unit["count"] == arrays
    for resource, width in reference["vector_resource_width"].items():
        assert unit["vector_resource_width"][resource] * arrays == pytest.approx(width)
    assert unit["vector_resource_width"]["lanes"] * arrays == pytest.approx(128 * multiple)
    for op, rate in reference["vector_rates"].items():
        assert unit["vector_rates"][op] > 0 and unit["vector_rates"][op] * arrays == pytest.approx(rate)
    assert unit["area_mm2"] == pytest.approx(reference["area_mm2"])
    assert unit["leakage_w"] == pytest.approx(reference["leakage_w"])
    assert unit["energy_pj_per_vector_op"] == reference["energy_pj_per_vector_op"]        # per operation, not per bank


def test_whole_bank_shares_stay_integers():
    assert _vector_unit(8)["vector_resource_width"] == {"lanes": 16, "divider": 8}
    assert all(type(width) is int for width in _vector_unit(32, 2)["vector_resource_width"].values())


# ---- 3: B300 class base -------------------------------------------------------------------------------------------
def test_b300_class_loads_and_evaluates():
    chip = compile_chip(CHIPS / "b300_class.yaml")
    hw = hardware_from_dict(copy.deepcopy(chip.hardware))
    assert "meta.thermal_attribution.link_die_fraction" not in hw.meta["unpublished_inputs"]
    assert "links.hbm_phy.energy_pj_per_bit" in hw.meta["unpublished_inputs"]             # the other gaps stay disclosed
    row = chip.evaluate(MODEL, 4, 1024)
    assert row["feasible"] and row["error"] is None and row["tokens_per_s"] > 0


def test_b200_link_share_disclosure_is_still_bound_to_the_b200_links():
    b200 = load_yaml(ROOT / "vlsr/presets/hw/real/nvidia_b200.yaml")
    hardware_from_dict(copy.deepcopy(b200))
    b200["links"]["hbm_phy"]["energy_pj_per_bit"] *= 2
    with pytest.raises(ValueError, match="link_die_fraction: disclosure does not match"):
        hardware_from_dict(b200)


# ---- 4: Card power and energy scope -------------------------------------------------------------------------------
@pytest.mark.parametrize("chip", ["fabric_hbm", "nvidia_b200", str(CHIPS / "a100_class.yaml")])
def test_card_power_is_token_rate_times_token_energy(chip):
    card = vlsr.run(MODEL, chip, batch=4, context=1024)
    assert card.feasible and card.power_w > 0
    assert card.tokens_per_s * card.energy_j_per_token == pytest.approx(card.power_w, rel=1e-12)
    results = card.result.get("results")
    if results:         # a preset: both are the installed system's, and the active chip's own power is in the result
        idle = (results["thermal_detail"].get("installed_idle") or {}).get("power_w", 0.0)
        assert card.power_w == pytest.approx(results["power_w"] * results["chips"] + idle)
        assert card.power_w > results["power_w"]


# ---- 5: spec validation -------------------------------------------------------------------------------------------
def _toy():
    return {
        "name": "toy", "tech": "test",
        "compute": [{"name": "vpu", "kind": "vector", "freq_ghz": 1.0, "flops_per_cycle": 8, "source": "test"}],
        "memory": [{"name": "hbm", "capacity": "16GiB", "bandwidth": "1TB/s", "energy_pj_per_bit": 4.0,
                    "location": "off_package", "link": "phy", "io_included": False, "source": "test"}],
        "links": {"phy": {"kind": "interposer_25d", "energy_pj_per_bit": 1.0, "activity": 0.5, "source": "test"}},
        "system": {"chips": 2, "interconnect": {"topology": "ring", "link_bandwidth": "100GB/s", "links_per_chip": 2,
                                                "energy_pj_per_bit": 5.0, "source": "test"}},
    }


def _record(spec, section):
    return {"memory": lambda: spec["memory"][0], "links": lambda: spec["links"]["phy"],
            "interconnect": lambda: spec["system"]["interconnect"]}[section]()


@pytest.mark.parametrize("section", ["memory", "links", "interconnect"])
@pytest.mark.parametrize("value", [-1, -1e-9, math.nan, math.inf, True, "4"])
def test_bit_energy_must_be_finite_and_nonnegative(section, value):
    spec = _toy()
    _record(spec, section)["energy_pj_per_bit"] = value
    with pytest.raises(ValueError, match="energy_pj_per_bit"):
        hardware_from_dict(spec)


@pytest.mark.parametrize("section", ["memory", "links", "interconnect"])
@pytest.mark.parametrize("value", [0, 4.0, None])
def test_zero_and_unstated_bit_energies_load(section, value):
    spec = _toy()
    _record(spec, section)["energy_pj_per_bit"] = value
    hardware_from_dict(spec)


@pytest.mark.parametrize("spec", [{}, None, [], {"compute": []}, {"name": ""}, {"name": None, "memory": []}])
def test_empty_hardware_is_a_value_error(spec):
    with pytest.raises(ValueError, match="^hardware"):
        hardware_from_dict(spec)


def test_named_hardware_without_compute_says_so():
    with pytest.raises(ValueError, match="no compute units"):
        hardware_from_dict({"name": "x"})


def test_run_reports_empty_hardware():
    """No hardware is a malformed argument, which run() raises; a card is for a real design that cannot run the point."""
    with pytest.raises(ValueError, match="^chip: hardware must be"):
        vlsr.run(MODEL, {"hardware": {}}, batch=1, context=64)
