"""Attribute compiled hardware fields and their design dependencies."""

from dataclasses import asdict
import re

from vlsr.rate_evidence import _blocks, field_evidence, is_estimate
from vlsr.rate_schema import _numeric_inputs


def _authored(data):
    rows = {}
    for name, record in _blocks(data):
        if name == "package.installed_cost":
            rows[f"{name}.usd"] = {"value": record["usd"], "kind": "published",
                                    "source": record["source"], "scope": record["scope"]}
            continue
        for field, entry in record.get("evidence", {}).items():
            # Accumulator format is categorical, so the numeric pass below skips it.
            is_accumulator_format = field.startswith("accumulator_fmt.")
            has_alternatives = entry["kind"] == "default_assumption" and "alternatives" in entry
            if not (is_accumulator_format or has_alternatives):
                continue
            val = record
            for part in field.split("."):
                if not isinstance(val, dict) or part not in val:
                    break
                val = val[part]
            else:
                rows[f"{name}.{field}"] = {"value": val, **entry}
        for field, value in _numeric_inputs(record, units=True):
            if ((name == "system" and field.startswith("interconnect.")) or
                    (name == "package" and field.startswith("installed_cost."))):
                continue
            evidence = field_evidence(record, field, data.get("source"))
            if evidence:
                rows[f"{name}.{field}"] = {"value": value, **evidence}
    return rows


def declared_defaults(hw, records):
    authored = hw.meta.get("authored_rate_evidence", {})
    return {path: entry for path, entry in _authored(authored).items()
            if entry["kind"] == "default_assumption" and any(path.startswith(record + ".") for record in records)}


def preset_evidence(data):
    """Bind the legacy source index and scenario assumptions to the fields they describe."""
    rows = _authored(data)
    meta = data.get("meta", {})
    catalog = meta.get("sources", {})
    overrides = meta.get("overrides", {})
    for name, record in _blocks(data):
        for field, value in _numeric_inputs(record, units=True):
            if name == "system" and field.startswith("interconnect."):
                continue
            path = f"{name}.{field}"
            if any(path == key or path.startswith(key + ".") for key in overrides.get("fields", ())):
                rows[path] = {"value": value, "kind": "asserted", "reason": overrides["source"]}
                continue
            entry = rows.get(path)
            if entry and entry["kind"] != "published":
                continue
            source = (entry or {}).get("source")
            if not source and name == "meta":
                nested = record
                for part in field.split(".")[:-1]:
                    nested = nested[int(part)] if isinstance(nested, list) else nested[part]
                if isinstance(nested, dict):
                    source = nested.get("source")
            if source and isinstance(source, str):
                urls = [url.rstrip(").,;") for url in re.findall(r"https?://[^\s<>]+", source)]
                for tag in re.findall(r"\b[A-Z]+[0-9]+\b", source):
                    citation = catalog.get(tag, {})
                    if url := citation.get("url"):
                        urls.append(url)
                # Legacy block notes combine citations, calculations and modeled choices.
                rows[path] = {"value": value, "kind": "asserted", "reason": source,
                              **({"references": list(dict.fromkeys(urls))} if urls else {})}
            elif isinstance(source, dict):
                rows[path] = {**(entry or {}), "value": value, "kind": "published",
                              "source": f"{source['document']}, {source['location']}"}

    return rows


def _derived(value, source, inputs):
    return {"kind": "derived", "value": value, "source": source, "inputs": list(inputs)}


def evidence_for(hw, report=None):
    """Return leaf input evidence, derived ratings and the material dependency groups."""
    authored = hw.meta.get("authored_rate_evidence", hw.meta.get("rate_inputs"))
    fields = (preset_evidence(authored) if authored and "format" not in authored
              and not hw.capabilities.installation else _authored(authored or {}))
    if not authored:
        fields.update(hw.meta.get("preset_input_evidence", {}))
    fields.update(hw.meta.get("routed_compute_evidence", {}))
    for name, watts in hw.meta.get("compute_powered_idle_w", {}).items():
        path = f"compute.{name}.powered_idle_w"
        if path in fields:
            fields[path] = {**fields[path], "value": watts}
    topology = hw.meta.get("fabric") or hw.meta.get("rate_description") or {}
    logic = topology.get("logic", {})
    if hw.meta.get("fabric"):
        assertions = {row["field"]: row for row in hw.meta.get("asserted_inputs", {}).values()}
        for unit in hw.compute:
            row = asdict(unit)
            for field, value in _numeric_inputs(row):
                path = f"compute.{unit.name}.{field}"
                if path in fields or not value:
                    continue
                reason = field_evidence(row, field)
                metric = field.split(".")[0]
                if metric in {"energy_pj_per_mac", "stationary_write_energy_pj", "internal_energy_fraction"}:
                    entry = {"kind": "characterized", "source": unit.source}
                elif metric == "accumulator_add_energy_pj":
                    # the routed lane's add energy as an upper bound for Gemmini's accumulator adder (logic.py)
                    entry = {"kind": "characterized",
                             "source": (unit.assumptions or {}).get("partial_sum_unit", unit.source)}
                elif metric in {"leakage_w", "area_mm2", "operand_ingress_bytes_per_s", "weight_load_pj_per_pe"}:
                    entry = _derived(value, (reason or {}).get("reason", unit.source),
                                     [f"compute.{unit.name}.count", "logic.profile"])
                else:
                    entry = reason or {"kind": "asserted", "reason": unit.source}
                fields[path] = {**entry, "value": value}
        for level in hw.memory:
            name = f"memory.{level.name}"
            row = asdict(level)
            tier = topology["memory"][level.name]
            rated = any(key.startswith(name + ".") for key in fields)
            for field in ("capacity_bytes", "bandwidth_bytes_per_s", "energy_pj_per_bit", "latency_ns", "area_mm2",
                          "leakage_w", "write_energy_pj_per_bit", "indexed_read_issue_ns"):
                value = row[field]
                path = f"{name}.{field}"
                if value is None:
                    continue
                if rated:
                    bare = {"capacity_bytes": "capacity", "bandwidth_bytes_per_s": "bandwidth"}.get(field, field)
                    declared = path if path in fields else f"{name}.{bare}"
                    if declared in fields:
                        authored = fields.pop(declared)
                        instance = f"{name}.per_instance.{bare}"
                        fields[instance] = {**authored, "scope": "Per declared memory instance"}
                        if field in {"capacity_bytes", "bandwidth_bytes_per_s", "area_mm2", "leakage_w"}:
                            fields[path] = _derived(value, "Installed active memory inventory.",
                                                    [instance, f"{name}.instances"])
                        else:
                            fields[path] = authored
                    continue
                if path in fields:
                    continue
                if field == "indexed_read_issue_ns" and (schedule := tier.get("indexed_read_schedule")):
                    mode = f"{name}.indexed_read_schedule"
                    design = f"{name}.sram_design_clock_ghz"
                    period = f"{name}.sram_macro_min_period_ns"
                    clock = f"{name}.sram_rated_clock_ghz"
                    fields[mode] = {"kind": "asserted", "value": schedule["mode"],
                                    "reason": f"Configuration field hardware.tiers.{level.name}.indexed_read_schedule."}
                    fields[design] = {"kind": "asserted", "value": schedule["design_clock_ghz"],
                                      "reason": "OpenRAM fabric design clock selected for the characterized SRAM macro."}
                    fields[period] = {"kind": "characterized", "value": schedule["macro_min_period_ns"],
                                      "source": schedule["macro_source"]}
                    fields[clock] = _derived(schedule["clock_ghz"],
                                             "Selected design clock bounded by the characterized macro minimum period.",
                                             [design, period])
                    evidence = _derived(value, row["assumptions"][field], [mode, clock])
                elif level.technology == "sram" and field in {"energy_pj_per_bit", "write_energy_pj_per_bit"}:
                    evidence = {"kind": "characterized", "source": level.source}
                else:
                    evidence = _derived(value, row["assumptions"].get(field, level.source),
                                        [f"{name}.technology", f"{name}.instances"])
                fields[f"{name}.{field}"] = {**evidence, "value": value}
            issue_path = f"{name}.indexed_read_issue_ns"
            if asserted := assertions.get(issue_path):
                fields[issue_path] = {"kind": "asserted", "value": level.indexed_read_issue_ns,
                                      "reason": asserted["source"], "scope": asserted["scope"]}
            if rated and f"{name}.data_io_bits" in fields:
                leaf = fields.pop(f"{name}.data_io_bits")
                instance = f"{name}.per_instance.data_io_bits"
                fields[instance] = {**leaf, "scope": "Per declared memory instance"}
                fields[f"{name}.data_io_bits"] = _derived(leaf["value"] * tier["instances"],
                                                          "Installed device DQ pins.",
                                                          [instance, f"{name}.instances"])
            fields[f"{name}.instances"] = {"kind": "asserted", "value": tier["instances"],
                                           "reason": "Physical inventory of the selected design."}
        for die in topology.get("dies", ()):
            fields[f"dies.{die['name']}.area_mm2"] = {
                "kind": "asserted", "value": die["area_mm2"], "reason": die.get("source", topology["source"])}
        for name, link in hw.links.items():
            for field in ("lane_rate_gbps", "energy_pj_per_bit", "latency_ns", "lane_area_um2", "leakage_w_per_lane"):
                value = getattr(link, field)
                if value is None:
                    continue
                entry = ({"kind": "characterized", "source": link.source} if link.derived_from and
                         field != "latency_ns" else _derived(value, link.assumptions.get(field, link.source),
                                                          [f"links.{name}.lanes", "attachment medium and route"]))
                fields.setdefault(f"links.{name}.{field}", {**entry, "value": value})
    for unit in hw.compute:
        name = f"compute.{unit.name}"
        for fmt in unit.macs_per_s or unit.macs_per_pe_per_cycle:
            path = f"{name}.peak_macs_per_s.{fmt}"
            if unit.direct_rate:
                if f"{name}.macs_per_s.{fmt}" in fields:
                    fields[path] = fields[f"{name}.macs_per_s.{fmt}"]
            else:
                fields[path] = _derived(unit.peak_macs_per_s(fmt), "Instances × tile issue width × rate × clock.",
                                        [f"{name}.{item}" for item in ("count", "shape",
                                                                     f"macs_per_pe_per_cycle.{fmt}", "freq_ghz")])
    for name, row in topology.get("memory", {}).items():
        bandwidth = row.get("bandwidth", {})
        for key in ("device_stream", "effective_weight"):
            value = bandwidth.get(f"{key}_bytes_per_s")
            if value is not None:
                inputs = [f"memory.{name}.bandwidth_bytes_per_s"]
                if key == "effective_weight":
                    inputs += [f"memory.{name}.bandwidth.{field}" for field in ("attachment", "controller_path",
                                                                               "staging", "weight_port")]
                elif row.get("dram_timing"):
                    inputs += [f"memory.{name}.data_io_bits", f"memory.{name}.device_io_bits",
                               f"memory.{name}.lane_rate_gbps", "DRAM command profile"]
                else:
                    inputs += [f"memory.{name}.stream_efficiency"]
                fields[f"memory.{name}.bandwidth.{key}"] = _derived(value, "Compiled delivery ledger.", inputs)
    if logic.get("logic_area_estimate_mm2") is not None:
        fields["logic.area_mm2"] = _derived(logic["logic_area_estimate_mm2"], "Sum of occupied compute areas.",
                                           [f"compute.{unit.name}.area_mm2" for unit in hw.compute])
    compute = set(report.unit_busy_s) if report else {unit.name for unit in hw.compute}
    memory = {tier.name for tier in report.levels if tier.bytes_moved or tier.used_bytes} if report else {
        tier.name for tier in hw.memory}
    material = sorted({path.rsplit(".", 1)[0] for path, entry in fields.items()
                       if (entry["kind"] in {"published", "asserted"} or is_estimate(entry))
                       and (path.startswith(tuple(f"compute.{name}." for name in compute))
                            or path.startswith(tuple(f"memory.{name}." for name in memory))
                            or path.startswith(("links.", "dies.", "system.", "package.", "thermal.", "fusion.")))})
    return {"fields": fields, "material_non_characterized": material}


def described_hardware(hw, report=None):
    from vlsr.rate_hardware import hardware_description

    from vlsr.mappers.base import MATRIX_KINDS

    authored = hw.meta.get("authored_rate_evidence", {})
    declared = {row["name"] for row in authored.get("compute", ())}
    labels = {}
    for unit in hw.compute:
        role = "matrix compute" if unit.kind in MATRIX_KINDS else "vector compute"
        labels[unit.name] = role if hw.capabilities.installation and unit.name not in declared else f"{role} [{unit.name}]"
    asserted = hw.meta.get("asserted_inputs")
    fabric = dict(hardware_description(hw))
    if fabric.get("attachments") or any(row.get("derived_channel") for row in fabric.get("network_levels", {}).values()):
        fabric["installed_link_kinds"] = {name: link.kind for name, link in hw.links.items()}
    return {**fabric, "input_evidence": evidence_for(hw, report), "compute_labels": labels,
            **({"asserted": asserted} if asserted else {}),
            **({"installed_hbm": geometry} if (geometry := hw.meta.get("installed_hbm")) else {}),
            **({"unpublished_inputs": rows} if (rows := hw.meta.get("unpublished_inputs")) else {})}


def catalog_evidence(*sections):
    fields = {}
    for label, entries in sections:
        for name, row in entries.items():
            for field, value in _numeric_inputs(row, units=True):
                source = row.get("source")
                reason = row.get("assumptions", {}).get(field)
                if reason:
                    evidence = {"kind": "asserted", "reason": reason}
                elif label == "attachments" and field.startswith("derive.") and source:
                    evidence = _derived(value, source, ["attachment characterization inputs"])
                elif source and label == "logic":
                    evidence = {"kind": "asserted", "reason": source}
                elif source:
                    evidence = {"kind": "published", "source": source}
                else:
                    continue
                fields[f"{label}.{name}.{field}"] = {"value": value, **evidence}
    return {"fields": fields}
