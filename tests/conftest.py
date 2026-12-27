from pathlib import Path

import pytest


@pytest.fixture
def synthetic_optical_attachment(monkeypatch):
    """Supply assumed transport costs for the serving and expert-routing regressions."""
    from vlsr.fabric import catalog

    name = "synthetic_optical"
    monkeypatch.setitem(catalog()["attachments"], name, {
        "kind": "offchip",
        "geometry": "edge",
        "network_scope": "between",
        "gbps_per_mm": 320,
        "gbps_per_lane": 100,
        "reference_route_mm": 1000,
        "reach_mm": 100000,
        "propagation": {"effective_index": 1.5, "source": "Test input: nominal fiber group index."},
        "endpoint_budget": {"energy": 10, "latency_ns": 1500, "source": "Test input: endpoint energy and delay."},
        "source": "Synthetic transport for regression tests.",
    })
    return name


@pytest.fixture
def compact_package_mesh(monkeypatch):
    """Solve the real package on a smaller grid for non-spatial assertions."""
    from vlsr.thermal_stack import DEFAULTS

    _, source = DEFAULTS["grid_short_side"]
    monkeypatch.setitem(DEFAULTS, "grid_short_side", (8, source))


@pytest.fixture
def hotspot_default(monkeypatch):
    """Make HotSpot the thermal model of designs that state none, for tests of the opted-in thermal path."""
    from vlsr import backends

    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", "hotspot")
    monkeypatch.setenv("VLSR_DEFAULT_THERMAL_MODEL", "hotspot")  # for design subprocesses


@pytest.fixture
def isolated_thermal(monkeypatch):
    """Load hardware under the explicit power-density thermal model for tests whose subject is not thermal."""
    from dataclasses import replace

    import vlsr
    # The module, not the package's public vlsr.run(...) function (5289fb9 exports that name).
    import importlib
    from vlsr import spec
    run = importlib.import_module("vlsr.run")

    load = spec.hardware_from_dict

    def load_isolated(raw, **kwargs):
        hw = load(raw, **kwargs)
        # Without a stated density limit the design leaves any thermal model (stated, or defaulted to HotSpot
        # by hotspot_default) and takes the no-model path, reported "thermal unchecked" with the missing field.
        model = None if hw.thermal.max_w_per_mm2 is None else "w_per_mm2"
        return replace(hw, thermal=replace(hw.thermal, model=model),
                       meta={**hw.meta, "validation": "isolated thermal fixture"})

    for module in (spec, run, vlsr):
        monkeypatch.setattr(module, "hardware_from_dict", load_isolated)


@pytest.fixture
def isolated_transport_timing(isolated_thermal):
    """Name kept for transport timing tests."""


@pytest.fixture
def board_test_transport(monkeypatch):
    """Keep synthetic network rates independent of the installed Ethernet standard."""
    from vlsr.fabric import catalog

    attachments = catalog()["attachments"]
    medium = dict(attachments["scaleup_board"])
    del medium["ethernet"]
    medium["source"] = "Design: synthetic board transport for test fixtures."
    medium["endpoint_budget"] = {
        "energy": 3, "latency_ns": 1000, "source": "Design: synthetic test endpoint.",
    }
    monkeypatch.setitem(attachments, "test_board_transport", medium)


# Synthetic test values for inputs the fabric presets leave to characterization.
SYNTHETIC_LINK_PJ_PER_BIT = 1.0
SYNTHETIC_LINK_STANDBY_W_PER_LANE = 1e-4
SYNTHETIC_ENDPOINT_STAGE_NS = 10.0
SYNTHETIC_DRAM_PJ_PER_BIT = 4.0
SYNTHETIC_DRAM_PJ_PER_ACTIVATION = 500.0
SYNTHETIC_DRAM_STANDBY_W = 1.0
_ARRAY_BUDGET_FLAGS = ("device_array_timing_budget", "device_array_timing_proxy")


def _nominal_array_timing(level):
    """The nominal command budgets a test takes as the array timing contract, checked before use."""
    timing = level.dram_timing
    times = timing.get("timings_ns") or {}
    required = ("tRCD_read", "tRCD_write", "tRP", "tRAS")
    missing = [key for key in required if not (isinstance(times.get(key), (int, float)) and 0 < times[key] < 1e6)]
    assert not missing, f"memory.{level.name}: nominal array timing lacks {missing}"
    assert timing.get("clock_ns", 0) > 0 and timing.get("organization", {}).get("page_bytes", 0) > 0
    return {key: times[key] for key in required}


def characterize_for_test(hw, *, timing=True):
    """Return ``hw`` with each preset-unknown link or DRAM input replaced by an explicit synthetic value.

    With ``timing`` False only energy and standby are supplied, and open completion timing stays unknown.
    Characterized values and assertions are kept. ``hw`` and its metadata are not modified. Each supplied
    value is listed in ``meta["synthetic_test_inputs"]``.
    """
    from copy import deepcopy
    from dataclasses import replace

    complete_timing = timing
    supplied = {}
    links = {}
    for name, link in hw.links.items():
        fields = {}
        if link.energy_pj_per_bit is None:
            fields["energy_pj_per_bit"] = supplied[f"links.{name}.energy_pj_per_bit"] = SYNTHETIC_LINK_PJ_PER_BIT
            if link.activity is None:
                # The synthetic energy is per transferred bit at full toggle activity.
                fields["activity"] = supplied[f"links.{name}.activity"] = 1.0
        if link.leakage_w_per_lane is None:
            fields["leakage_w_per_lane"] = supplied[f"links.{name}.leakage_w_per_lane"] = (
                SYNTHETIC_LINK_STANDBY_W_PER_LANE)
        if timing and link.timing_unknown:
            # Each open endpoint stage gets an explicit synthetic delay on the link.
            for stage in link.timing_unknown:
                supplied[f"links.{name}.{stage}"] = {"latency_ns": SYNTHETIC_ENDPOINT_STAGE_NS}
            fields.update(timing_unknown=(),
                          latency_ns=link.latency_ns + SYNTHETIC_ENDPOINT_STAGE_NS * len(link.timing_unknown))
        links[name] = replace(link, **fields) if fields else link

    rows = [row for rows in (hw.meta.get("dram_energy_inputs") or (),
                             (hw.meta.get("rate_inputs") or {}).get("memory", ())) for row in rows]
    memory, by_level = [], {}
    for level in hw.memory:
        fields = {}
        timing = level.dram_timing or {}
        path = f"memory.{level.name}"
        topology = hw.meta.get("fabric", {}).get("memory", {}).get(level.name, {})
        authored = [row for row in rows if row["name"] == level.name]
        if (f"{path}.leakage_w" in topology.get("unresolved_reasons", {})
                or (any(row.get("leakage_w") is None for row in authored) and "array_standby" not in timing)):
            fields["leakage_w"] = supplied[f"{path}.leakage_w"] = SYNTHETIC_DRAM_STANDBY_W
        if timing or level.dram_energy_timing:
            for field in ("energy_pj_per_bit", "write_energy_pj_per_bit"):
                if getattr(level, field) is None:
                    fields[field] = supplied[f"{path}.{field}"] = SYNTHETIC_DRAM_PJ_PER_BIT
            page = ((timing or level.dram_energy_timing or {}).get("organization") or {}).get("page_bytes")
            if level.activation_energy_pj_per_page is None and page:
                fields.update(activation_energy_pj_per_page=SYNTHETIC_DRAM_PJ_PER_ACTIVATION,
                              activation_page_bytes=level.activation_page_bytes or page)
                supplied[f"{path}.activation_energy_pj_per_page"] = SYNTHETIC_DRAM_PJ_PER_ACTIVATION
        if complete_timing and any(timing.get(flag) for flag in _ARRAY_BUDGET_FLAGS):
            supplied[f"{path}.device_array_timing"] = _nominal_array_timing(level)
            fields["dram_timing"] = {key: value for key, value in timing.items() if key not in _ARRAY_BUDGET_FLAGS}
        memory.append(replace(level, **fields) if fields else level)
        by_level[level.name] = {key: value for key, value in fields.items() if key != "dram_timing"}

    meta = deepcopy(hw.meta)
    # The power coverage reads the authored memory rows.
    for row in (*(meta.get("dram_energy_inputs") or ()), *(meta.get("rate_inputs") or {}).get("memory", ())):
        row.update(by_level.get(row["name"], {}))
    if "unpublished_inputs" in meta:
        meta["unpublished_inputs"] = {key: row for key, row in meta["unpublished_inputs"].items()
                                      if key not in supplied}
    for record in meta.get("fabric", {}).get("memory", {}).values():
        if isinstance(record, dict) and record.get("unresolved_reasons"):
            record["unresolved_reasons"] = {key: reason for key, reason in record["unresolved_reasons"].items()
                                            if key not in supplied}
    for name, record in meta.get("fabric", {}).get("link_circuits", {}).items():
        if isinstance(record, dict) and record.get("unresolved_reasons"):
            record["unresolved_reasons"] = {key: reason for key, reason in record["unresolved_reasons"].items()
                                            if f"links.{name}.{key}" not in supplied}
    meta["synthetic_test_inputs"] = supplied
    return replace(hw, links=links, memory=memory, meta=meta)


def _load_through(monkeypatch, complete):
    import vlsr
    # The module, not the package's public vlsr.run(...) function (5289fb9 exports that name).
    import importlib
    from vlsr import spec
    run = importlib.import_module("vlsr.run")

    load = spec.hardware_from_dict

    def load_characterized(raw, **kwargs):
        return complete(load(raw, **kwargs))

    for module in (spec, run, vlsr):
        monkeypatch.setattr(module, "hardware_from_dict", load_characterized)


@pytest.fixture
def characterized_test_fabric(monkeypatch):
    """Load hardware through characterize_for_test, for numerical tests that need complete inputs.

    Tests of the unknown-input paths do not use this fixture and see the presets as shipped.
    """
    _load_through(monkeypatch, characterize_for_test)


@pytest.fixture
def characterized_test_energy(monkeypatch):
    """Supply synthetic energy and standby only, for tests whose subject is incomplete completion timing."""
    _load_through(monkeypatch, lambda hw: characterize_for_test(hw, timing=False))


INT8 = {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"}


@pytest.fixture
def int8_formats(monkeypatch):
    """State INT8 weights and products and a BF16 cache in every design of a test that states no format.

    An unstated format is the checkpoint's own (docs/NUMBER_FORMATS.md). The tests that use this were written, and their numbers pinned, for these formats, and most of their small
    configs declare none. The fixture writes the formats into the design; what is checked stays the same."""
    from collections.abc import Mapping

    from vlsr import design

    scenario = design._scenario

    def stated(cfg, *, defaults=None, fixed=False, **kwargs):
        whole = {**(defaults or {}), **cfg}
        precision = whole.get("precision") or {}
        if (not fixed and whole.get("phase", "decode") in ("decode", "prefill") and isinstance(precision, Mapping) and not whole.get("format")
                and not (isinstance(whole.get("build"), Mapping) and whole["build"].get("format_recipe"))):
            cfg = {**cfg, "precision": {**INT8, **precision}}
        return scenario(cfg, defaults=defaults, fixed=fixed, **kwargs)

    monkeypatch.setattr(design, "_scenario", stated)


# Studies whose stored runs were made on another computer and are not in the repository yet: these tests compare a page with them, and
# run by themselves as soon as the file is there. Remove a line when its file has come (docs/results/README_WAITING.md names the pages).
STORED_RUNS_TO_COME = {
    "test_array_area_split.py::test_the_page_is_its_tables_and_says_what_they_say": "repro/array_area/priced.json",
    "test_complete_chip_vlsr3.py": "repro/the_chip/points.json",
    "test_codesign_study.py::test_what_the_page_says": "repro/codesign/engine.json",
    "test_recurrent_state_study.py::test_the_page_holds_its_points": "repro/recurrent_state/points.json",
    "test_recurrent_state_study.py::test_two_points_still_come_out": "repro/recurrent_state/points.json",
    "test_split_by_scale.py::test_the_page_has_the_stored_gains": "repro/split_by_scale/engine.json",
    "test_split_by_format.py": "docs/results/split_by_format.md",
    "test_what_vlsr_adds.py::test_the_page_quotes_the_stored_scores": "repro/what_vlsr_adds/engine.json",
}
_HERE = Path(__file__).resolve().parents[1]
collect_ignore = [] if (_HERE / "repro/array_width/width_records.json").exists() else ["test_width_of_slices.py"]


def pytest_collection_modifyitems(items):
    for item in items:
        name = item.nodeid.split("/")[-1]
        for test, needs in STORED_RUNS_TO_COME.items():
            if (name == test or name.startswith(test + "::")) and not (_HERE / needs).exists():
                item.add_marker(pytest.mark.skip(reason=f"its stored runs, {needs}, are not in the repository yet"))
