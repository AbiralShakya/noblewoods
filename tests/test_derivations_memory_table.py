"""Memory hierarchy tables generated from resolved hardware."""

import dataclasses
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from noblewoods.cli import main
from noblewoods.derivations import memory_table as mt
from noblewoods.ir import FORMAT_BITS

REPO = Path(__file__).resolve().parents[1]
HBM = str(REPO / "examples/design/hbm_decode.yaml")
CARRIER = str(REPO / "examples/design/carrier_hbm_decode.yaml")
A100 = str(REPO / "examples/design/rate_a100_attention.yaml")
CACHE = str(REPO / "examples/design/on_die_tagged_cache.yaml")


@pytest.fixture(scope="module")
def hbm():
    data, hardware = mt._design_hardware(HBM)
    hw = hardware[None]
    return hw, mt.hardware_table(hw, label="hbm")


def _row(table, name):
    return next(row for row in table["tiers"] if row["tier"] == name)


def test_rows_follow_the_resolved_hierarchy(hbm):
    hw, table = hbm
    rows = [row for row in table["tiers"] if row["class"] != "registers"]
    assert [row["tier"] for row in rows] == [level.name for level in hw.memory]
    assert [row["class"] for row in rows] == ["scratchpad", "SRAM banks", "HBM"]
    for row, level in zip(rows, hw.memory):
        assert row["capacity_bytes"] == level.capacity_bytes
        assert row["bandwidth"]["installed_bytes_per_s"] == level.bandwidth_bytes_per_s
        assert row["latency"]["device_read_ns"] == level.latency_ns
        assert row["provenance"]["capacity_bytes"]["kind"] in {"derived", "published", "characterized", "asserted"}
    hbm_row = _row(table, "hbm")
    assert hbm_row["placement"]["host_die"] == "logic"
    assert hbm_row["placement"]["attachment_kind"] == "interposer_25d"
    assert hbm_row["placement"]["cells_on"].startswith("2 x ")
    assert set(table["absent_classes"]) >= {"bonded SRAM", "stacked DRAM", "cache"}


def test_shared_clock_sram_streams_at_the_array_rate(hbm):
    hw, table = hbm
    for name in ("local", "sram"):
        row = _row(table, name)
        assert row["bandwidth"]["read"]["binding"] == f"memory:{name}"
        assert row["bandwidth"]["read"]["bytes_per_s"] == pytest.approx(row["bandwidth"]["installed_bytes_per_s"])


def test_hbm_energy_components_are_the_evaluator_charges(hbm):
    hw, table = hbm
    level = next(level for level in hw.memory if level.name == "hbm")
    read = _row(table, "hbm")["energy"]["read"]
    parts = {(item["component"], item["resource"]): item["pj_per_bit"] for item in read["components"]}
    activation_per_page = level.activation_energy_pj_per_page / (level.activation_page_bytes * 8)
    assert parts[("memory", "hbm")] == pytest.approx(level.energy_pj_per_bit + activation_per_page)
    attachment = hw.link("hbm_attachment")
    from noblewoods.evaluate import read_host_share

    host_share = read_host_share(attachment) if level.drives_link else 1
    assert parts[("link", "hbm_attachment")] == pytest.approx(attachment.energy_pj_per_bit * host_share)
    write = {(item["component"], item["resource"]): item["pj_per_bit"]
             for item in _row(table, "hbm")["energy"]["write"]["components"]}
    assert write[("link", "hbm_attachment")] == pytest.approx(attachment.energy_pj_per_bit)
    assert read["pj_per_bit"] == pytest.approx(math.fsum(parts.values()))
    assert _row(table, "hbm")["bandwidth"]["read"]["device_binding"]


def test_labelled_parts_match_the_copy_charges(hbm):
    from noblewoods.backends.builtin import Fields
    from noblewoods.evaluate import with_staging
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.serving_transport import copy_energy_parts, copy_energy_terms

    hw, _ = hbm
    level = next(level for level in hw.memory if level.name == "hbm")
    access = with_staging(hw, {"hbm": {"t": LevelTraffic(read_bytes=1 << 20, write_bytes=1 << 18)}})
    terms = list(copy_energy_terms(hw, level, list(access["hbm"].values()), Fields(), set()))
    parts = list(copy_energy_parts(hw, level, list(access["hbm"].values()), Fields(), set()))
    assert terms == [value for _, _, value in parts]
    assert [component for component, _, _ in parts][:2] == ["memory", "controller"]


def test_table_responds_to_the_tier_inputs(hbm):
    hw, table = hbm
    levels = list(hw.memory)
    index = next(i for i, level in enumerate(levels) if level.name == "hbm")
    levels[index] = dataclasses.replace(levels[index], energy_pj_per_bit=levels[index].energy_pj_per_bit + 1.0)
    local = next(i for i, level in enumerate(levels) if level.name == "local")
    levels[local] = dataclasses.replace(levels[local], bandwidth_bytes_per_s=levels[local].bandwidth_bytes_per_s / 2,
                                        shared_ceiling_bytes_per_s=levels[local].shared_ceiling_bytes_per_s / 2)
    changed = mt.hardware_table(dataclasses.replace(hw, memory=levels))
    before, after = _row(table, "hbm")["energy"]["read"], _row(changed, "hbm")["energy"]["read"]
    assert after["pj_per_bit"] - before["pj_per_bit"] == pytest.approx(1.0)
    assert (_row(changed, "local")["bandwidth"]["read"]["bytes_per_s"]
            == pytest.approx(_row(table, "local")["bandwidth"]["read"]["bytes_per_s"] / 2))


def test_stationary_registers_come_from_the_systolic_unit(hbm):
    hw, table = hbm
    unit = hw.unit("mxu")
    rows = [row for row in table["tiers"] if row["class"] == "registers"]
    assert {row["tier"] for row in rows} == {f"mxu stationary registers ({fmt})" for fmt in unit.stationary_write_energy_pj}
    for row in rows:
        fmt = row["tier"].split("(")[1].rstrip(")")
        lanes = unit.shape[0] * unit.shape[1] * unit.macs_per_pe_per_cycle[fmt]
        assert row["capacity_bytes"] == pytest.approx(unit.count * lanes * FORMAT_BITS[fmt] / 8)
        assert row["energy"]["write"]["pj_per_bit"] == pytest.approx(unit.stationary_write_energy_pj[fmt] / FORMAT_BITS[fmt])
        assert row["energy"]["read"]["pj_per_bit"] is None
        assert row["placement"]["cells_on"] == "logic"


def test_bonded_sram_and_crossings_are_reported():
    table, = mt.config_tables(CARRIER)
    sram = _row(table, "sram")
    assert sram["class"] == "bonded SRAM"
    assert sram["placement"]["cells_on"] == "carrier"
    assert "carrier_bond" in sram["links"]
    assert any(item["resource"] == "carrier_bond" for item in sram["energy"]["read"]["components"])
    local = _row(table, "local")
    # Separate clock domains: the word handoff bridge, not the array, sets the delivered rate.
    assert local["bandwidth"]["read"]["binding"].startswith("clock crossing")
    assert local["bandwidth"]["read"]["bytes_per_s"] < local["bandwidth"]["installed_bytes_per_s"]


def test_staging_tiers_are_labelled_and_missing_energy_stays_missing():
    table, = mt.config_tables(A100)
    assert _row(table, "l2")["class"] == "L2 / staging SRAM"
    hbm = _row(table, "hbm")
    assert hbm["staged_through"] == ["l2"]
    components = {item["component"] for item in hbm["energy"]["read"]["components"]}
    assert "staging memory" in components
    assert hbm["energy"]["read"]["pj_per_bit"] is None
    assert "memory.hbm.energy_pj_per_bit" in hbm["energy"]["read"]["missing"]


def test_cache_tier_is_priced_on_its_hit_path():
    table, = mt.config_tables(CACHE)
    tagged = _row(table, "tagged")
    assert tagged["class"] == "cache"
    lookup = [item for item in tagged["energy"]["read"]["components"] if item["component"] == "tag lookup"]
    assert lookup and lookup[0]["pj_per_bit"] > 0
    assert tagged["cache"]["next_tier"]
    assert "cache" in tagged["derivation"]["energy"]


def _console_values(lines, row):
    prefix = f"  {row['tier']} "
    line = next(line for line in lines[2:] if line.startswith(prefix))
    rest = line[len(prefix):].strip()
    assert rest.startswith(row["class"])
    tokens = rest[len(row["class"]):].split()
    capacity = tokens[:2] if tokens[0] != "-" else tokens[:1]
    return " ".join(capacity), tokens[len(capacity):len(capacity) + 7]


def _close(text, value):
    if text in ("-",):
        return value is None
    number = float(text.rstrip("*"))
    return value is not None and number == pytest.approx(value, rel=5e-4)


def test_console_and_json_agree(tmp_path, capsys):
    out = tmp_path / "table.json"
    assert main(["design", HBM, "--memory-table", "--json-out", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    tables = json.loads(out.read_text())["tables"]
    assert len(tables) == 1
    for row in tables[0]["tiers"]:
        capacity, values = _console_values(printed, row)
        assert capacity == mt._bytes(row["capacity_bytes"])
        band, energy, latency = row["bandwidth"], row["energy"], row["latency"]
        expected = [band["installed_bytes_per_s"] / 1e9, (band["read"].get("bytes_per_s") or 0) / 1e9 or None,
                    (band["write"].get("bytes_per_s") or 0) / 1e9 or None, energy["read"].get("pj_per_bit"),
                    energy["write"].get("pj_per_bit"), latency.get("device_read_ns"),
                    latency.get("read", {}).get("first_beat_ns")]
        for text, value in zip(values, expected):
            assert _close(text, value), (row["tier"], text, value)


def test_memory_table_rejects_evaluation_options():
    assert main(["design", HBM, "--memory-table", "--marginal"]) == 2


def test_committed_tables_are_current():
    from noblewoods.design import _read_design

    committed = json.loads(mt.JSON_PATH.read_text())
    assert not committed["failures"]
    expected = mt.reference_configs()
    for config in mt.example_configs():
        data, _ = _read_design(REPO / config)
        if "pools" in data:
            expected.extend(f"{config} [pool {pool}]" for pool in data["pools"])
        else:
            expected.append(config)
    assert Counter(table["configuration"] for table in committed["tables"]) == Counter(expected)
    assert mt.MARKDOWN_PATH.read_bytes() == mt.format_markdown(committed["tables"]).encode("utf-8")

    by_name = {table["configuration"]: table for table in mt._with_sources(committed)}
    fresh = mt.generate(["fabric_hbm", "examples/design/direct_dram_decode.yaml"])
    assert not fresh["failures"]
    for table in mt._with_sources(fresh):
        assert _same(table, by_name[table["configuration"]]), table["configuration"]


def _same(a, b):
    if isinstance(a, float) and isinstance(b, (int, float)):
        return b == pytest.approx(a, rel=1e-9, abs=1e-12)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def test_occupancy_comes_from_the_evaluated_residency():
    from noblewoods.design import evaluate_config

    config = str(REPO / "examples/design/rate_mixed_attention.yaml")
    table, = mt.config_tables(config, occupancy=True)
    results = evaluate_config(config)["results"]
    row = _row(table, "local")
    assert row["occupancy"]["resident_bytes"] == results["residency_by_level"]["local"]
    assert row["occupancy"]["scratch_bytes"] == results["reservations_by_level"]["local"]["scratch_bytes"]
    assert table["occupancy"]["derivation"] == ["residency"]
