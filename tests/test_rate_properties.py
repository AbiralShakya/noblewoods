"""Conservation and input contracts across rate declarations."""

from copy import deepcopy
from itertools import permutations, product
import json

import pytest
import yaml

from noblewoods.design import evaluate_config, inspect_config
from noblewoods.evaluate import evaluate, sensitivity
from noblewoods.hardware_provenance import evidence_for
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.run import load_hw, run, save_workload
from noblewoods.spec import hardware_from_dict, load_hardware


ASSUMPTION = "Independent ports and issue rates for a hypothetical installation."
CITATION = {"document": "Hardware specifications", "location": "Table 3"}


def declaration():
    return {
        "format": "noblewoods.rates/1", "name": "Two ports",
        "limitations": ["Nominal service of the stated installation."],
        "source": CITATION,
        "compute": [{"name": "lanes", "kind": "vector", "vector_ops_per_s": {"add": "32Gop/s"},
                     "energy_pj_per_vector_op": {"add": 25}, "leakage_w": 0, "hard_rate_ceiling": True}],
        "memory": [{"name": "store", "technology": "sram", "attachment": "Local bus",
                    "capacity": "32KiB", "bandwidth": "64GB/s", "stream_efficiency": 1,
                    "energy_pj_per_bit": 1, "leakage_w": 0, "access_granularity_bytes": 1}],
    }


def link(**fields):
    return {"kind": "wire_2d", "lanes": 8, "lane_rate_gbps": 8, "wires_per_bit": 1,
            "shared_directions": True, "energy_pj_per_bit": 1, "activity": 0.5, "latency_ns": 0,
            "leakage_w_per_lane": 0, **fields}


def workload(read=64, write=64, classes=None):
    data = Tensor("data", "activation", max(read, write), "bf16")
    ops = classes or {"add": 32}
    op = Op("update", "vector", "decode", sum(ops.values()), "bf16", (Access(data, read, write),),
            vector_ops=ops)
    return Workload("port", "decode", 1, 1, 1, [op])


def measured(hw, wl, **options):
    return evaluate(hardware_from_dict(hw), wl, include_latency=False, floor_boundary={}, **options)


@pytest.mark.parametrize("order", list(permutations(("add", "mul", "exp"))))
@pytest.mark.parametrize("directions", [(64, 0), (0, 32), (64, 32)])
@pytest.mark.parametrize("route", ["direct", "explicit_suffix", "separate_segments"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("form", ["rate", "bare"])
def test_conservation(order, directions, route, shared, form):
    hw = declaration()
    hw["compute"] = [dict(hw["compute"][0], name=op, vector_ops_per_s={op: "32Gop/s"},
                          energy_pj_per_vector_op={op: 25}) for op in order]
    hw["links"] = {"consumer": link(shared_directions=shared),
                   "producer": link(lane_rate_gbps=16, shared_directions=shared)}
    near = hw["memory"][0]
    near.update(link="consumer", io_included=False)
    home = "store"
    if route != "direct":
        home = "backup"
        hops = ["producer", "consumer"] if route == "explicit_suffix" else ["producer"]
        hw["memory"].append(dict(near, name=home, link=hops, staged_through=["store"],
                                 staging_buffer_bytes={"store": "256B"}))
    if form == "bare":
        hw.pop("format")
        hw.pop("limitations")
        for tier in hw["memory"]:
            tier.pop("attachment")
    work = {"add": 32, "mul": 16}
    read, write = directions
    report = measured(hw, workload(read, write, work), placement=[{"class": "activation", "level": home}])
    op = report.to_dict()["ops"][0]
    total = read + write
    assert op["bytes_by_level"] == ({"store": total} if route == "direct" else {"store": 2 * total, home: total})
    assert {name: op["terms_s"][f"compute:{name}"] * 32e9 for name in work} == pytest.approx(work)
    assert sum(joules for name, joules in op["energy_by_component"].items() if name.startswith("compute:")) == (
        pytest.approx(sum(work.values()) * 25e-12, abs=0))
    hops = {"consumer": 8e9} if route == "direct" else {"consumer": 8e9, "producer": 16e9}
    for name, rate in hops.items():
        key = f"link:{name}"
        assert op["bytes_by_link"][name] == {"read_bytes": read, "write_bytes": write}
        expected = total if shared else max(read, write)
        assert op["terms_s"][key] * rate == pytest.approx(expected)
        assert op["energy_by_component"][key] / 8e-12 == pytest.approx(total)
        floor = op["physical_floor"]["resources"]
        assert sum(floor[key + ":" + side]["required_work"] for side, volume in (
            ("read", read), ("write", write)) if volume) == total
    assert report.step_time_s >= report.physical_floor["seconds"]
    from noblewoods.serving_transport import BufferCopy, price_resident_copy

    copy = BufferCopy("data", max(read, write), 1, 1)
    copied = price_resident_copy(hardware_from_dict(hw), report, [copy], writes=bool(write), label="transfer")
    # One access at the backing array, a read and write at any staging array,
    # and one traversal of every link in the selected direction.
    arrays = 1 if route == "direct" else 3
    assert copied.energy_j == pytest.approx(copy.bytes_per_copy * 8e-12 * (arrays + len(hops)), abs=0)
    assert copied.seconds >= copy.bytes_per_copy / min(hops.values())


@pytest.mark.parametrize(("canonical", "extension", "overlay"), list(product(
    (False, True), ("yaml", "json"), (False, True))))
def test_one_compile_path(tmp_path, canonical, extension, overlay):
    from noblewoods.serving import _parse_pools

    hw = declaration()
    hw["compute"][0].pop("leakage_w")
    hw["package"] = {"power_limit_w": 0.5}
    if not canonical:
        hw.pop("format")
        hw.pop("limitations")
        hw["memory"][0].pop("attachment")
        hw["compute"][0]["source"] = CITATION
        hw["memory"][0]["source"] = CITATION
    pack = json.dumps if extension == "json" else yaml.safe_dump
    path = tmp_path / f"system.{extension}"
    path.write_text(pack(hw))
    if overlay:
        patch = {"extends": path.name, "compute": [{"name": "lanes", "vector_ops_per_s": {"add": "16Gop/s"},
                                                     "source": CITATION}]}
        path = tmp_path / f"overlay.{extension}"
        path.write_text(pack(patch))
    model = tmp_path / "ops.json"
    save_workload(workload(), model)
    config = {"hardware": str(path), "workload": {"model": str(model)}}
    direct = load_hardware(path)
    loaded = load_hw(path)
    pool = _parse_pools({"pool": {"hardware": path.name}}, tmp_path)["pool"].hardware
    assert direct == loaded == pool
    assert inspect_config(config)["fabric"]["input_evidence"] == evidence_for(direct)
    design = evaluate_config(config, detail=True)["report"]
    public_run = run(path, str(model), [], sens={"params": ["compute.lanes.vector_ops_per_s.add"]})["results"][0]
    for key in ("step_time_s", "system_energy_j", "power_w", "board_power_constraint", "effective_clock_ghz"):
        assert public_run["report"][key] == design[key]
    assert public_run["sensitivity"]["_base"]["tokens_per_s"] == design["tokens_per_s"]
    assert public_run["hardware_description"]["input_evidence"] == evidence_for(direct)
    served = evaluate_config({
        "pools": {"pool": {"hardware": str(path)}},
        "stages": [{"name": "decode", "pool": "pool", "workload": {"model": str(model)}}],
        "schedule": {"policy": "sequential", "requests": {"decode_tokens": 1}},
    }, detail=True)["detail"]["decode"]
    for key in ("step_time_s", "system_energy_j", "power_w", "board_power_constraint", "effective_clock_ghz"):
        assert served[key] == design[key]
    changed = load_hw(path, overrides={"compute.lanes.vector_ops_per_s.add": "8Gop/s"})
    assert changed.compute[0].vector_ops_per_s["add"] == 8e9
    assert evidence_for(changed)["fields"]["compute.lanes.vector_ops_per_s.add"]["reason"].startswith(
        "Explicit perturbation")


@pytest.mark.parametrize("missing", ["temperature", "compute", "memory", "link", "cost"])
@pytest.mark.parametrize("scope", ["step", "kernel"])
def test_unknowns_withhold_dependent_results(missing, scope):
    hw = declaration()
    hw["package"] = {"area_mm2": 10, "power_limit_w": 4, "power_limit_scope": scope, "static_power_w": 1,
                     "installed_cost": {"usd": 10, "source": CITATION, "scope": "Complete installation."}}
    hw["thermal"] = {"model": "w_per_mm2", "policy": "reject", "max_w_per_mm2": 0.5}
    hw["links"] = {"wire": link(kind="hybrid_bond_3d")}
    hw["memory"][0].update(link="wire", io_included=False)
    if missing == "cost":
        hw["package"].pop("installed_cost")
        out = inspect_config({"hardware": hw})
        assert out["cost_proxy"] is None
        assert "package.installed_cost" in out["cost_missing"]
        return
    if missing == "temperature":
        hw["package"].update(static_power_w_per_c=0.1, static_power_ref_c=25)
        path = "package.die_temp_c"
    else:
        row, field, path = {
            "compute": (hw["compute"][0], "energy_pj_per_vector_op", "compute.lanes.energy_pj_per_vector_op.add"),
            "memory": (hw["memory"][0], "energy_pj_per_bit", "memory.store.energy_pj_per_bit"),
            "link": (hw["links"]["wire"], "energy_pj_per_bit", "links.wire.energy_pj_per_bit"),
        }[missing]
        row.pop(field)
    report = measured(hw, workload())
    assert report.to_dict()["system_energy_j"] is None
    assert report.summary()["power_w"] is None
    assert path in report.board_power_constraint["missing"]
    assert path in report.thermal_constraint["missing"]
    assert report.throttle_factor == 1


@pytest.mark.parametrize(("section", "field", "bad"), [
    ("compute", "vector_ops_per_s.add", [-1, 0, "1GB/s", [], True]),
    ("compute", "evidence.vector_ops_per_s.kind", [[], {}, 1, "mystery"]),
    ("compute", "typo", [1]),
    ("memory", "capacity", [-1, 0, "1Gop/s", False]),
    ("memory", "controller_pipeline.clock_crossing.receiving_cycles", [0, -1, "2", 1.5]),
    ("memory", "controller_pipeline.clock_crossing.typo", [1]),
    ("links", "fixed_pj_per_bit", [-2, "1pJ", True, 0]),
    ("links", "switching_pj_per_toggle", [-2, "1pJ", True, None]),
    ("links", "activity", [-1, 1.1, "0.5"]),
    ("links", "lanes", [0, -1, 1.5, False]),
    ("links", "router_pipeline.cycles", [0, -1, "2", 1.5]),
    ("package", "area_mm2", [-1, True, 10**400]),
    ("system", "chips", [0, -1, 1.5, []]),
    ("meta", "residency.typo", [1]),
])
@pytest.mark.parametrize("extension", ["yaml", "json"])
def test_invalid_fields_name_the_leaf(tmp_path, section, field, bad, extension):
    hw = declaration()
    hw["links"] = {"wire": link(fixed_pj_per_bit=0.5, switching_pj_per_toggle=1,
                               router_pipeline={"clock_ghz": 1, "cycles": 1, "source": "Router specification"})}
    hw["memory"][0]["controller_pipeline"] = {
        "clock_ghz": 1, "request_cycles": 1, "response_cycles": 1, "source": "Controller specification",
        "clock_crossing": {"host_clock_ghz": 1, "receiving_cycles": 1, "source": "Crossing specification"}}
    named = {"compute": "lanes", "memory": "store", "links": "wire"}
    location = f"hardware.{section}" + (f".{named[section]}" if section in named else "")
    record = (hw[section][0] if section in {"compute", "memory"} else hw["links"]["wire"]
              if section == "links" else hw.setdefault(section, {}))
    for value in bad:
        baseline = deepcopy(record)
        row = record
        parts = field.split(".")
        for key in parts[:-1]:
            row = row.setdefault(key, {})
        row[parts[-1]] = value
        path = tmp_path / f"hardware.{extension}"
        path.write_text((json.dumps if extension == "json" else yaml.safe_dump)(hw))
        try:
            with pytest.raises(ValueError) as exc:
                load_hw(path)
            assert f"{location}.{field}" in str(exc.value)
        finally:
            record.clear()
            record.update(baseline)


@pytest.mark.parametrize("name", ["ordinary", "interconnect", "memory.lanes", "links.lanes", "system.lanes",
                                  "lane.裏", "unit[0]", "lanes with spaces"])
@pytest.mark.parametrize("evidence_kind", ["published", "asserted", "derived"])
def test_names_and_evidence_round_trip(name, evidence_kind):
    hw = declaration()
    chosen = {"published": {"source": CITATION}, "asserted": {"reason": ASSUMPTION},
              "derived": {"source": CITATION, "inputs": ["aggregate issue rate"]}}[evidence_kind]
    hw["compute"][0].update(name=name, launch_overhead_us=1,
                           evidence={"vector_ops_per_s.add": {"kind": evidence_kind, **chosen,
                                                               "scope": "One active unit."}})
    hw["compute"][0].pop("energy_pj_per_vector_op")
    hw["compute"].append({"name": "idle", "kind": "vector", "executes": ["gather"], "launch_overhead_us": 100,
                          "vector_ops_per_s": {"exp": "1Gop/s"}, "leakage_w": 0})
    wl = workload()
    spec = hardware_from_dict(hw)
    report = evaluate(spec, wl)
    key = f"compute.{name}.vector_ops_per_s.add"
    assert report.host_issue_s == pytest.approx(1e-6, abs=0)
    assert report.metric_coverage["dynamic_energy"] == [f"compute.{name}.energy_pj_per_vector_op.add"]
    entry = inspect_config({"hardware": hw})["fabric"]["input_evidence"]["fields"][key]
    assert entry["kind"] == evidence_kind
    assert entry["scope"] == "One active unit."
    assert key in sensitivity(spec, wl)


def test_installed_cost_overlay_and_package_count(tmp_path, capsys):
    from noblewoods.cli import main

    hw = declaration()
    hw["system"] = {"chips": 4}
    hw["meta"] = {"chips_per_package": 2}
    hw["package"] = {"installed_cost": {"usd": 10, "source": CITATION, "scope": "Four ranks."}}
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(hw))
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(yaml.safe_dump({"extends": path.name, "package": {"installed_cost": {
        "usd": 20, "source": {**CITATION, "location": "Table 4"}, "scope": "Installed pair of packages."}}}))
    out = inspect_config(overlay)
    assert out["fabric"]["packages"] == 2
    assert out["cost_proxy"]["value"] == 20
    assert out["cost_proxy"]["lines"][0]["details"]["scope"] == "Installed pair of packages."
    assert main(["design", str(overlay), "--inspect"]) == 0
    console = capsys.readouterr().out
    assert "Installed cost" in console and "Installed pair of packages." in console


@pytest.mark.parametrize("unsafe", ["implementation_proxy", "measurement"])
def test_mixed_default_sources_and_sensitivity(unsafe):
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples/design/rate_mixed_attention.yaml"
    config = yaml.safe_load(path.read_text())
    config["workload"]["model"] = str(path.with_name("causal_attention.json"))
    result = evaluate_config(config)
    rows = result["results"]["default_assumptions"]
    default, = (row for row in rows if row["path"] == "compute.elements.vector_rates.exp")
    assert default["kind"] == "default_assumption" and default["source_class"] == "design_budget"
    # The remaining defaults are the stated 45 nm energy and leakage estimates.
    others = {row["path"]: row for row in rows if row is not default}
    assert {"compute.products.energy_pj_per_mac.bf16", "compute.products.leakage_w",
            "compute.elements.energy_pj_per_vector_op.exp", "compute.elements.leakage_w"} <= others.keys()
    assert {row["source_class"] for row in others.values()} == {"local_characterization"}
    change = default["sensitivity"]["tokens_per_s_change_fraction"]
    assert change["lower"] < 0 < change["upper"]
    assert all(tier["technology"] == "sram" for tier in result["hardware"]["memory"].values())
    evidence = config["hardware"]["logic"]["compute"][1]["evidence"]["vector_rates.exp"]
    evidence["source_class"] = unsafe
    with pytest.raises(ValueError, match=r"hardware.logic.compute.elements.evidence.vector_rates.exp.source_class"):
        inspect_config(config)


def test_link_energy_split_matches_the_power_decision():
    hw = declaration()
    hw["links"] = {"wire": link(lane_rate_gbps=8, kind="hybrid_bond_3d")}
    hw["memory"][0].update(link="wire", io_included=False)
    hw["package"] = {"power_limit_w": 0.1, "static_power_w": 0}
    for split in ({}, {"fixed_pj_per_bit": 0.5, "switching_pj_per_toggle": 1}):
        test = deepcopy(hw)
        test["links"]["wire"].update(split)
        with pytest.raises(ValueError, match="power_limit_w"):
            measured(test, workload())
    for fixed, switching in [(-2, 2), (3, 2), (0.5, None)]:
        hw["links"]["wire"].update(fixed_pj_per_bit=fixed, switching_pj_per_toggle=switching)
        with pytest.raises(ValueError, match=r"hardware.links.wire.(fixed_pj_per_bit|switching_pj_per_toggle)"):
            measured(hw, workload())


def test_gpu_documentation_scopes_the_rounding_tiles():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    guide = (root / "docs/RATE_HARDWARE.md").read_text()
    backend = (root / "docs/backends/A100_MATCH.md").read_text()
    for card, dims, unit in (("a100_pcie_80gb", (8, 4, 8), "per-core"), ("h200_sxm", (8, 4, 8), "per-core"),
                             ("rtx3070", (16, 8, 16), "warp-MMA")):
        hw = load_hw(root / "validation/gpu/design" / f"{card}.yaml")
        assert hw.compute[0].shape == dims
        assert " × ".join(map(str, dims)) in guide and unit in guide
    assert not any(phrase in backend for phrase in ("now only the fits", "The fix is a stall", "landed", "uncommitted"))
