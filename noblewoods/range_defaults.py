"""Standards and derived scenarios at the compiled timing boundaries."""

from copy import deepcopy
from dataclasses import replace

from noblewoods.dram_timing import BITS_PER_BYTE, configured_pseudochannels

from noblewoods.range_inputs import Term, _cost_catalog, validate_automatic_term
from noblewoods.range_refresh import refresh_period

_HBM3 = ("https://www.jedec.org/document_search?search_api_views_fulltext=JESD238A", "JESD238A, §§6.3.2.4–6.3.2.6 and Tables 4 and 93")
_HBM3_REFAB = (_HBM3[0], "JESD238A §6.3.2.5 and Table 84 conditional REFab loop")
_HBM3_PRECHARGE = (_HBM3[0], "JESD238A, Table 84 IDD loop example (note 1 permits other precharge timings)")
_LPDDR = ("https://www.jedec.org/document_search?search_api_views_fulltext=JESD209-5C",
          "JESD209-5C, §§7.4–7.5, Table 240 and array timing tables")

DEFAULT_TERMS = frozenset({
    "fifo_phase", "first_row_conflict", "refresh_alignment",
    "buffered_controller", "buffered_router", "registered_issue",
})
_FIFO_MODEL = "noblewoods:two receiving edges plus uniform phase to capture"
_FIFO = ("docs/backends/ESTIMATE_RANGES.md", "Receiving FIFO phase derivation")
# Two complete receiving periods follow the capture edge. An asynchronous
# arrival can wait anywhere from zero to one period to reach that edge.
_FIFO_LOW = 2
_FIFO_HIGH = 3
FIFO_MEAN = (_FIFO_LOW + _FIFO_HIGH) / 2
_BYTES_PER_GIB = 1_073_741_824


def _term(id_, kind, name, low, high, unit, includes, sources, *, mode="replace",
          basis="derived from the declared hardware", **target):
    refs = tuple({"url": url, "section": section, "classification": "derivation" if url == _FIFO[0] else "standard"}
                 for url, section in sources)
    term = Term(id_, {"kind": kind, "name": name, **target}, low, high, unit, mode, includes, refs, basis=basis)
    scope, limits = validate_automatic_term(term)
    return replace(term, scope=scope, limits=limits)


def standard_dram(level):
    record = level.dram_timing
    if not record or {"tRFC_bank", "tRFC_all", "tREFI", "tREFI_bank_command"} & record.get("timings_ns_inputs", {}).keys():
        return None
    tech = record["technology"]
    if tech == "hbm3":
        match = _cost_catalog()["hbm3_matching"]
        timing = record["timings_ns"]
        org = record["organization"]
        banks = org["banks_per_pseudochannel"]
        if any(org[key] != value for key, value in match["organization"].items()):
            return None
        height = next((height for height, count in match["banks_by_stack_height"].items() if count == banks), None)
        if not height or not record.get("instance_capacity_bytes"):
            return None
        die_gibit = record["instance_capacity_bytes"] * BITS_PER_BYTE / (height * _BYTES_PER_GIB)
        # A density bin must agree with the fitted device and command cadence.
        if (record["refresh_mode"] == "all_bank" and timing["tREFI"] == match["target_interval_ns"]
                and record.get("device_array_timing_budget")):
            from noblewoods.fabric import _sku
            from noblewoods.fabric_dram_timing import profiles

            reference = _sku("hbm3_8high", "memory")["organization"]
            if die_gibit == reference["component_density_gib"] and height in profiles()[tech]["refresh_example_ns"]:
                return _HBM3_REFAB, timing["tRP"]
        if (record["refresh_mode"] == "per_bank" and timing["tREFI"] == match["target_interval_ns"]
                and timing.get("tREFI_bank_command") == timing["tREFI"] / banks
                and timing["tRFC_bank"] == match["per_bank_refresh_ns_by_die_gibit"].get(die_gibit)):
            precharge = match["idd_example_precharge_ns_by_die_gibit"].get(die_gibit)
            return _HBM3, precharge
    if tech == "lpddr5" and record.get("instance_capacity_bytes") and not record.get("device_array_timing_proxy"):
        match = _cost_catalog()["lpddr5_matching"]
        timing, org, mode = record["timings_ns"], record["organization"], record["refresh_mode"]
        die_gibit = record["instance_capacity_bytes"] * BITS_PER_BYTE / _BYTES_PER_GIB
        durations = match["refresh_ns_by_die_gibit"].get(die_gibit, {})
        _, duration = refresh_period(record)
        clock = record["clock_ns"]
        if (all(org[key] == value for key, value in match["organization"].items())
                and duration == durations.get(mode)
                and abs(timing["tREFI"] - match["target_interval_ns"]) <= clock
                and (mode == "all_bank"
                     or abs(timing["tREFI_bank_command"] - match["bank_command_interval_ns"]) <= clock)):
            return _LPDDR, timing["tRP"]
    return None


def bank_probability(level):
    interval, duration = refresh_period(level.dram_timing)
    return (1 - duration / interval) / level.dram_timing["organization"]["banks_per_pseudochannel"]



def _refresh_sources(level):
    record = level.dram_timing
    return tuple({"classification": "user-supplied override", "field": f"memory.{level.name}.dram_timing_overrides.{key}",
                  "value": record[key]} for key in record.get("controller_inputs", ())
                 if key in {"refresh_rate_multiplier", "refresh_mode"})

def hardware_terms(hw):
    for level in hw.memory:
        controller = level.controller_pipeline
        if controller and (crossing := controller.get("clock_crossing")):
            if crossing["source"] == _FIFO_MODEL:
                term = _term("fifo_phase", "crossing_phase", level.name, _FIFO_LOW, _FIFO_HIGH, "cycles",
                             "Capture phase limits of the same two-edge receiving FIFO.", (_FIFO,),
                             basis="derived phase limits")
                yield replace(term, parameters={"uniform_phase_mean_cycles": FIFO_MEAN}), crossing["receiving_cycles"]
        matched = standard_dram(level)
        if not matched or level.initial_row_state != "precharged":
            continue
        source, precharge = matched
        record = level.dram_timing
        org = record["organization"]
        domains = configured_pseudochannels(record)
        term = _term("refresh_alignment", "first_refresh", level.name, 1, domains, "refresh domains",
                     "Uniform phase for synchronous or independent target refresh. Counts active stripes.",
                     (source,), mode="supplement",
                     basis=("derived expected entry wait using the conditional REFab duration"
                            if source == _HBM3_REFAB else "derived expected entry wait"))
        interval, duration = refresh_period(record)
        yield replace(term, source=(*term.source, *_refresh_sources(level)), parameters={
            "refresh_mode": record["refresh_mode"], "target_refresh_interval_ns": interval,
            "reference_refresh_interval_ns": record["timings_ns"]["tREFI"],
            "refresh_rate_multiplier": record["refresh_rate_multiplier"],
            "refresh_duration_ns": duration, "low_phase": "synchronized", "high_phase": "independent",
        }), 1 if hw.meta.get("nominal_operation_timing") else 0
        if (precharge is not None and level.name not in hw.meta.get("declared_initial_rows", ())
                and "tRP" not in record.get("timings_ns_inputs", {})):
            expected = bank_probability(level)
            term = _term("first_row_conflict", "first_row_conflict", level.name, expected, 1,
                         "probability", "Precharge before activating the first different row in an open bank.",
                         (_HBM3_PRECHARGE, source) if source == _HBM3 else (source,),
                         mode="supplement",
                         basis=("derived mean conflict using the conditional tRP budget"
                                if source == _HBM3_REFAB else "derived mean precharge / conflict outside target refresh"))
            yield replace(term, source=(*term.source, *_refresh_sources(level)), parameters={
                "banks_per_pseudochannel": org["banks_per_pseudochannel"], "precharge_ns": precharge,
                "empty_refresh_fraction": duration / interval,
                "expected": "One prior open bank per pseudochannel, uniform bank index and directional row reuse.",
                "high": "When the bank is outside its target refresh, assume it is open on a different row.",
            }), expected if hw.meta.get("nominal_operation_timing") else 0


def nominal_hardware(hw):
    """Price the declared FIFO topology at uniform relative clock phase."""
    from noblewoods.fabric import _provision_read_windows
    from noblewoods.fabric_path_timing import timing_profiles

    if not any(level.controller_pipeline or standard_dram(level) for level in hw.memory):
        return hw

    record = timing_profiles()["clock_crossing"]
    memory = []
    fabric = deepcopy(hw.meta.get("fabric", {}))
    topology = fabric.get("memory", {})
    rate_description = deepcopy(hw.meta.get("rate_description", {}))
    rated = rate_description.get("memory", {})
    asserted = dict(hw.meta.get("asserted_inputs", {}))
    for level in hw.memory:
        pipe = level.controller_pipeline
        crossing = (pipe or {}).get("clock_crossing")
        fifo_field = f"memory.{level.name}.controller_pipeline.clock_crossing.receiving_cycles"
        receipt = next(((key, row) for key, row in asserted.items() if row["field"] == fifo_field), None)
        if (crossing and crossing["source"] == record["source"]
                and level.name not in hw.meta.get("declared_controller_pipelines", ())):
            crossing = dict(crossing)
            if receipt:
                key, row = receipt
                derived = row.get("derived_value")
                asserted[key] = {**row, "derived_value": FIFO_MEAN if derived == _FIFO_LOW else derived}
                crossing["source"] = f"{row['classification']}: {row['source']}"
            else:
                crossing["source"] = _FIFO_MODEL
            if receipt is None and crossing["receiving_cycles"] == _FIFO_LOW:
                crossing["receiving_cycles"] = FIFO_MEAN
            level = replace(level, controller_pipeline={**pipe, "clock_crossing": crossing})
            for description in (topology, rated):
                if "controller_pipeline" in description.get(level.name, {}):
                    description[level.name]["controller_pipeline"] = level.controller_pipeline
        memory.append(level)
    changed = replace(hw, memory=memory, links=dict(hw.links), meta={**hw.meta, "fabric": fabric,
                      **({"rate_description": rate_description} if rate_description else {}),
                      **({"controller_clock_power_w": dict(hw.meta["controller_clock_power_w"])}
                         if "controller_clock_power_w" in hw.meta else {}),
                      **({"asserted_inputs": asserted} if asserted else {}),
                      "residency": dict(hw.meta.get("residency", {})), "nominal_operation_timing": True})
    if any("read_window" in tier for tier in topology.values()):
        _provision_read_windows(changed, topology)
    if changed.meta.get("asserted_read_windows"):
        from noblewoods.range_credits import install_asserted_windows

        changed = install_asserted_windows(changed)
    return changed
