"""Reconcile installed budget fields with their parameter provenance."""

from pathlib import Path
import csv
from hashlib import sha256
import json
import math

import yaml


CATALOG = "vlsr/presets/fabric/catalog.yaml"
DRAM_RAILS = "vlsr/presets/memory/dram_rails.yaml"
ARRAY_TIMING = "vlsr/presets/memory/fabric_timing.yaml"
GENERIC_TIMING = "vlsr/presets/memory/dram_timing.yaml"
DRAM_INTERFACE_UNITS = {
    "pseudochannels_per_channel": "pseudochannels",
    "bits_per_pseudochannel": "bits",
    "prefetch_beats": "beats",
    "pin_transfers_per_clock": "UI/CK",
}
PATH_TIMING = "vlsr/presets/fabric/path_timing.yaml"
LOGIC = "vlsr/presets/fabric/logic.yaml"
COST = "vlsr/presets/fabric/cost.yaml"
DEFAULTS = "vlsr/presets/fabric/design_defaults.yaml"
PHY = "vlsr/presets/fabric/link_phy.yaml"
PACKAGE_WIRES = "vlsr/presets/fabric/package_wires.yaml"
EXPERT = "vlsr/presets/fabric/expert_study.yaml"
PROVENANCE = "tools/parameter_provenance.tsv"
LANE = "data/openroad/parallel_lane_characterization.json"
ACTIVITY = "data/derivations/link_activity.json"
PUBLISHED_LINKS = "data/serdes/sourced_links.json"
HYPOTHETICAL_SCOPES = {"hypothetical", "shared", "selectable", "characterization input"}
ACTIVE_SCOPES = {"active budget", "active standard", "active specification", "active measurement"}
PROVENANCE_SCOPES = HYPOTHETICAL_SCOPES | ACTIVE_SCOPES | {
    "archive", "real product", "validation", "workload evidence",
}
PROXY_SOURCE_CLASSES = {"implementation proxy", "measurement", "hardware measurement"}
PROVENANCE_SOURCE_CLASSES = PROXY_SOURCE_CLASSES | {
    "standard", "own characterization", "own derivation from standard", "design envelope",
    "product datasheet for a real-chip profile", "material datasheet", "mathematical or structural",
}
DR4_ATTACHMENT = "attachments.scaleup_optical"
LR4_ATTACHMENT = "attachments.scaleup_optical_40g_lr4"
OPTICAL_PROTOCOL = {
    DR4_ATTACHMENT: {"phy": ("400GBASE-DR4", "PHY"), "edition": ("IEEE Std 802.3bs-2017", "edition")},
    LR4_ATTACHMENT: {"phy": ("40GBASE-LR4", "PHY"), "edition": ("IEEE Std 802.3-2015", "edition"),
                     "fec": ("disabled", "selector")},
}
OPTICAL_RANGES = {"wavelength_range_nm", "channel_insertion_loss_db"}
LUMPED_SELECTORS = {
    "attachments.hybrid_sram_short.lumped_endpoint": "nominal_lane_standby",
    "attachments.hybrid_sedram.lumped_endpoint": "apply_rail_default",
}
# Inline sourced specifications carry their own units and citation. In particular,
# optical dBm limits are signed and the module and laser have distinct boundaries.
LR4_SPECIFICATIONS = {
    "optical_power_limits": {
        "source": "IEEE Std 802.3-2015 Table 87-7.",
        "scope": str,
        "values": {
            "maximum_total_average_launch_power_dbm": 8.3,
            "maximum_average_launch_power_per_lane_dbm": 2.3,
            "informative_minimum_average_launch_power_per_lane_dbm": -7,
            "maximum_oma_per_lane_dbm": 3.5,
            "minimum_oma_per_lane_dbm": -4,
            "maximum_transmitter_off_power_per_lane_dbm": -30,
        },
    },
    "optical_receive_power_limits": {
        "source": "IEEE Std 802.3-2015 Table 87-8.",
        "scope": str,
        "values": {
            "minimum_damage_threshold_per_lane_dbm": 3.3,
            "maximum_average_receive_power_per_lane_dbm": 2.3,
            "informative_minimum_average_receive_power_per_lane_dbm": -13.7,
            "maximum_receive_oma_per_lane_dbm": 3.5,
            "informative_maximum_receiver_sensitivity_oma_per_lane_dbm": -11.5,
            "maximum_stressed_receiver_sensitivity_oma_per_lane_dbm": -9.6,
        },
    },
    "module_power_budget": {
        "source": "Gigalight GQS-SPO400-LR4CD product datasheet, extended identifier byte 129.",
        "class_source": "SFF-8636 Rev. 2.9, extended identifier byte 129 bits 7–6, power class 4 (3.5 W maximum).",
        "scope": str,
        "part_number": "GQS-SPO400-LR4CD",
        "power_class": 4,
        "maximum_w_per_module": 3.5,
    },
    "laser_component_reference": {
        "source": "Renesas NX8350TS, R08DS0025EJ0100 Rev. 1.00, page 5.",
        "scope": str,
        "maximum_current_ma": 70,
        "maximum_voltage_v": 2.0,
        "response_signaling_gbaud": 10.3125,
        "response_pattern": "NRZ PRBS31 at 50% duty, 20–80% optical transitions",
        "rise_ps": {"typical": 35, "maximum": 50},
        "fall_ps": {"typical": 42, "maximum": 50},
        "values": [
            {"label": "Typical threshold current at 25 °C case temperature", "value": 8, "unit": "mA"},
            {"label": "Typical differential efficiency at 2 dBm CW and 25 °C case temperature",
             "value": 0.069, "unit": "W/A"},
        ],
    },
}
ATTACHMENT_GEOMETRY = ("reach_mm", "reference_route_mm", "gbps_per_mm", "pitch_um", "data_fraction", "outline_budget_mm2")
MEMORY_GEOMETRY = ("service_latency_ns", "footprint_mm2", "edge_mm")
LAYOUT_GEOMETRY = ("reticle_budget_mm2", "edge_fraction", "external_link_on_die_fraction",
                   "interposer_device_clearance_mm", "bond_edge_keepout_mm")
WAFER_FIELDS = ("diameter_mm", "edge_exclusion_mm", "reticle_area_mm2", "wafer_cost_usd", "defect_density_per_cm2",
                "clustering", "wafer_survival_fraction", "critical_area_fraction")
RANGE_FIELDS = {COST: {"wafer_cost_usd", "defect_density_per_cm2", "wafer_survival_fraction", "usd"},
                DEFAULTS: {"exploratory_wafer_yield_fraction"}}
SCENARIO_CASES = ("low", "central", "high")
# Unloaded controller stage counts read from the pinned LiteDRAM source.
CONTROLLER_STAGE_KEYS = {"controller", "controller.request_cycles"}
EXPERT_BUDGET_UNITS = {
    "wire_idle_w_per_port": "W/port",
    "identifier_bytes": "bytes",
}

# Device populations selected in the built-in catalog, in raw Gi bits,
# components, channels, DQ/channel and Gbit/s/pin respectively.
# These independently transcribe the selected options, not benchmark rates.
POPULATION_FIELDS = ("component_density_gib", "components_per_instance", "channels_per_instance",
                     "dq_bits_per_channel", "pin_rate_gbps")
STANDARD_POPULATIONS = {
    # JESD238A Table 4 height/density codes 0101 and 0110 and Table 92 rate.
    "hbm3_8high": (16, 8, 16, 64, 5.6),
    "hbm3_12high": (16, 12, 16, 64, 5.6),
    # JESD270-4 issuer announcement, Capacity and Increased Bandwidth.
    "hbm4_36gb": (24, 12, 32, 64, 8),
    # JESD209-5C x16 bank-group mode and rate options.
    "lpddr5_6400_x16": (16, 1, 1, 16, 6.4),
    "lpddr5x_8g": (8, 1, 1, 16, 8.533),
    # JESD250D Fig. 1 and Table 19, and JESD79-5 Table 5 and speed grades.
    "gddr6_16gb": (16, 1, 2, 16, 14),
    "ddr5_6400_subchannel": (16, 4, 1, 32, 6.4),
}

# Independently transcribed standard timing rows. Each quotes the cited table,
# so a changed catalog value fails even when its ledger row is edited to agree.
# JESD209-5C Tables 381 and 396 specify tRPab as max(21 ns, 2 CK) for these x16 BG modes.
_LPDDR_CYCLES = {"tRCD_read": 2, "tRCD_write": 2, "tRAS": 3, "tRP": 2, "tRP_all": 2, "tRTP": 2, "tWR": 3, "tRRD_S": 2,
                 "tRRD_L": 2, "tWTR_S": 4, "tWTR_L": 4, "tCCD_S": 2, "tCCD_L": 4}
# JESD209-5C Table 240: tRFCpb for a refreshed bank pair in BG mode, enhanced DVFSC disabled.
_LPDDR_BANK_REFRESH_RECOVERY = {
    "minimum_ns_by_channel_gibit": {2: 60, 3: 90, 4: 90, 6: 120, 8: 120, 12: 140, 16: 140, 24: 190, 32: 190},
}
STANDARD_TIMING = {
    # JESD209-5C Table 381 (x16 BG, no DVFSC or write link ECC), Table 240 REFab/REFpb for 16 Gb,
    # Table 339 BG-mode column spacing, Table 225 RL set 0 and Table 229 WL set A at 6400.
    "lpddr5": {"minimum_ns": {"tRCD_read": 18, "tRCD_write": 18, "tRAS": 42, "tRP": 18, "tRP_all": 21, "tRTP": 7.5, "tWR": 34,
                              "tRRD_S": 5, "tRRD_L": 5, "tFAW": 20, "tWTR_S": 6.25, "tWTR_L": 12, "tRFC_all": 280},
               "minimum_cycles": _LPDDR_CYCLES,
               "interface": {"tCL": 17, "tCWL": 9, "tREFI_ns": 3906, "tREFI_bank_command_ns": 488,
                             "write_precharge_guard_cycles": 1},
               "bank_refresh_recovery": _LPDDR_BANK_REFRESH_RECOVERY},
    # JESD209-5C Table 396, Table 240 REFab/REFpb for 8 Gb, Tables 339, 225 and 229 at 8533.
    "lpddr5x": {"minimum_ns": {"tRCD_read": 18, "tRCD_write": 8, "tRAS": 42, "tRP": 18, "tRP_all": 21, "tRTP": 7.5, "tWR": 34,
                               "tRRD_S": 3.75, "tRRD_L": 3.75, "tFAW": 15, "tWTR_S": 6.25, "tWTR_L": 12, "tRFC_all": 210},
                "minimum_cycles": _LPDDR_CYCLES,
                "interface": {"tCL": 23, "tCWL": 12, "tREFI_ns": 3906, "tREFI_bank_command_ns": 488,
                              "write_precharge_guard_cycles": 1},
                "bank_refresh_recovery": _LPDDR_BANK_REFRESH_RECOVERY},
    # JESD79-5 Table 475 DDR5-6400B, Table 282 tRFC1 for 16 Gb and Table 281 tREFI.
    "ddr5": {"minimum_ns": {"tRCD_read": 16.224, "tRCD_write": 16.224, "tRP": 16.224, "tRAS": 32, "tRFC_all": 295},
             "minimum_cycles": {"tRCD_read": 52, "tRCD_write": 52, "tRP": 52},
             "interface": {"tCL": 52, "tCWL": 50, "tREFI_ns": 3900}},
}
# Names of products, vendors and research vehicles whose figures are not
# general values. A shipped hypothetical budget or standard record may not
# take its basis from them.
PROXY_NAMES = ("nvidia", "amd ", "micron", "samsung", "sk hynix", "hynix", "cerebras", "wse-", "groq", "h100",
               "h200", "mi300", "orin", "7900", "altera", "lipincon", "lin et al", "zhong", "jiang", "wang et al",
               "niu et al", "ayna", "horowitz", "cowos", "tsmc", "flashbolt")
PROXY_CLASSES_ARCHIVED = {"archive", "validation"}
# Counts and widths describe organization rather than a measured or published operating figure.
STRUCTURAL_UNITS = {"count", "bits", "bits/channel", "channels", "devices", "banks", "groups", "beats", "selector",
                    "pseudochannels", "signals/direction", "layers", "lanes"}
# Shipped hypothetical declarations. Recorded device tables are for product profiles.
HYPOTHETICAL_DECLARATIONS = ("vlsr/presets/hw/fabric_*.yaml", "examples/**/*.yaml", "examples/**/*.json")


def _yaml(repo, name):
    return yaml.safe_load((repo / name).read_text(encoding="utf-8"))


def _inventory(repo):
    with (repo / PROVENANCE).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _geometry(record, fields):
    return {key: record[key] for key in ("source", *fields) if key in record}


def _source_key(file, key, scope):
    if file == GENERIC_TIMING and key.startswith("interface_geometries."):
        return f"{key.removesuffix('.fields')}#source"
    if file == DRAM_RAILS:
        return f"{key.split('.')[0]}#source"
    if file == ACTIVITY:
        return f"{key}#basis"
    timing_groups = {"controller.request_cycles", "clock_crossing.receiving_cycles", "router.cycles"}
    if file == PATH_TIMING and key in timing_groups:
        key = key.split(".", 1)[0]
    if file == COST:
        return f"{key}#basis"
    if file == PATH_TIMING and key == "controller.command_flit":
        return "controller#command_flit_source"
    if file == EXPERT and key.startswith("memory.") and scope == "active budget":
        return f"{key}#assumptions"
    attachment, separator, _ = key.partition(".ethernet")
    if file == CATALOG and separator and attachment in OPTICAL_PROTOCOL:
        return f"{attachment}#source"
    if file == PHY and key.endswith(".delay_bit_times"):
        key = key.removesuffix(".delay_bit_times")
    return f"{key}#source"


def _expected_unit(file, key, field):
    if file == GENERIC_TIMING and key.startswith("interface_geometries."):
        return DRAM_INTERFACE_UNITS.get(field)
    if file in (CATALOG, EXPERT) and field in POPULATION_FIELDS:
        return {"component_density_gib": "Gib", "components_per_instance": "devices",
                "channels_per_instance": "channels", "dq_bits_per_channel": "bits",
                "pin_rate_gbps": "Gb/s/pin"}[field]
    if file == ACTIVITY:
        return "fraction"
    if file == PACKAGE_WIRES:
        if field.endswith("_um"):
            return "µm"
        if field.endswith("_ff"):
            return "fF"
        return {"pad_to_pitch": "fraction", "contact_ohm": "Ω", "dielectric_relative": "dimensionless",
                "routing_layers": "layers"}.get(field)
    if file == EXPERT:
        if key.startswith("defaults."):
            return EXPERT_BUDGET_UNITS.get(key.split(".")[-1])
        return {"footprint_mm2": "mm²", "edge_mm": "mm"}.get(field)
    if file == PHY:
        if key.startswith("hbm."):
            return {"um": "µm", "mm": "mm"}.get(field.rsplit("_", 1)[-1], "count")
        if key.startswith("ethernet."):
            if key.endswith(".delay_bit_times"):
                return "bit times"
            suffix = field.rsplit("_", 1)[-1]
            return {"ns": "ns", "db": "dB", "ghz": "GHz", "gbaud": "GBd", "bytes": "bytes",
                    "bits": "bits", "symbols": "symbols", "symbol": "bits/symbol"}.get(suffix, "lanes")
        return {"clock_pj_per_lane_ui": "pJ/UI", "valid_pj_per_lane_ui": "pJ/UI",
                "repair_pj_per_payload_bit": "pJ/payload bit", "deskew_pj_per_payload_bit": "pJ/payload bit",
                "deskew_latency_ns": "ns", "protection_load_ff_per_signal": "fF",
                "esd_target_cdm_v": "V"}.get(field, "signals/direction")
    if file == CATALOG:
        attachment, _, section = key.partition(".ethernet")
        if attachment != key and attachment in OPTICAL_PROTOCOL and not section:
            return {
                "lanes_per_direction": "lanes/direction", "signaling_gbaud": "GBd",
                "signaling_tolerance_ppm": "ppm", "bits_per_symbol": "bits/symbol",
                "wavelength_nm": "nm", "wavelength_range_nm": "nm", "channel_insertion_loss_db": "dB",
                "channel_attenuation_db_per_km": "dB/km", "connection_and_splice_allocation_db": "dB",
                "reference_fiber_mm": "mm", "payload_octets": "octets", "strands_per_port": "strands/port",
                "transcode_data_bits": "bits", "transcode_block_bits": "bits",
            }.get(field)
        if attachment in OPTICAL_PROTOCOL and section == ".delay_bit_times":
            return "bit times"
        if attachment in OPTICAL_PROTOCOL and section == ".framing_octets":
            return "octets"
        return {
            "gbps_per_lane": "Gb/s", "energy": "pJ/bit", "load_ff": "fF", "effective_index": "dimensionless",
            "bump_pitch_um": "µm",
            "reach_mm": "mm", "reference_route_mm": "mm", "gbps_per_mm": "Gb/s/mm", "pitch_um": "µm",
            "data_fraction": "fraction", "power_share": "fraction", "service_latency_ns": "ns", "latency_ns": "ns", "footprint_mm2": "mm²",
            "edge_mm": "mm", "outline_budget_mm2": "mm²",
            "reticle_budget_mm2": "mm²", "aspect_ratio": "dimensionless",
            "edge_fraction": "fraction", "external_link_on_die_fraction": "fraction",
            "interposer_device_clearance_mm": "mm", "bond_edge_keepout_mm": "mm",
            "signal_pitch_um": "µm/site", "power_return_sites_per_lane": "sites/lane",
        }.get(field)
    if file == COST:
        if field == "usd":
            return "USD/GB" if key.startswith("memory_per_gb.") else "USD/assembly"
        return {"diameter_mm": "mm", "edge_exclusion_mm": "mm", "reticle_area_mm2": "mm²", "wafer_cost_usd": "USD/wafer",
                "defect_density_per_cm2": "defects/cm²", "clustering": "dimensionless",
                "wafer_survival_fraction": "fraction", "critical_area_fraction": "fraction"}.get(field)
    if file == DEFAULTS:
        return "fraction" if field == "exploratory_wafer_yield_fraction" else "count or dimensionless"
    if file == DRAM_RAILS:
        return "V"
    if file == ARRAY_TIMING:
        return "ns" if key.endswith("_ns") or field.endswith("_ns") else "CK"
    if file == GENERIC_TIMING:
        if key.endswith(".organization_budget"):
            return "count"
        if field == "bank_capacity_mib":
            return "MiB/bank"
        return "CK" if key.endswith(("command_budget_cycles", "minimum_cycles")) else "ns"
    if file == PATH_TIMING:
        return "bits" if field == "command_flit_bits" else "cycles"
    return "pJ/result"


def _installed(repo):
    activity = json.loads((repo / ACTIVITY).read_text(encoding="utf-8"))["evaluator"]["by_class_fmt"]
    for tensor_class, formats in activity.items():
        for fmt, row in formats.items():
            key = f"evaluator.by_class_fmt.{tensor_class}.{fmt}"
            yield ACTIVITY, key, {"source": row.get("basis"), "value": row.get("value")}, "active budget"
    catalog = _yaml(repo, CATALOG)
    layout = catalog["layout"]
    yield CATALOG, "layout", _geometry(layout, LAYOUT_GEOMETRY), "active budget"
    yield CATALOG, "layout.reticle_field", layout["reticle_field"], "active budget"
    for attachment, record in catalog["attachments"].items():
        key = f"attachments.{attachment}"
        geometry = _geometry(record, ATTACHMENT_GEOMETRY)
        ethernet = record.get("ethernet")
        if isinstance(ethernet, dict):
            source = record["source"]
            yield CATALOG, key, {**geometry, "gbps_per_lane": record["gbps_per_lane"]}, "active standard"
            yield CATALOG, f"{key}.ethernet", {"source": source, **{
                field: value for field, value in ethernet.items()
                if field not in {"delay_bit_times", "framing_octets"}
            }}, "active standard"
            for field in ("delay_bit_times", "framing_octets"):
                yield CATALOG, f"{key}.ethernet.{field}", {"source": source, **ethernet[field]}, "active standard"
        elif ethernet:
            yield CATALOG, key, {"source": geometry["source"],
                           "gbps_per_lane": record["gbps_per_lane"]}, "active standard"
            yield CATALOG, key, {"source": record["assumptions"]["reference_route_mm"],
                                "reference_route_mm": record["reference_route_mm"]}, "active budget"
        else:
            yield CATALOG, key, geometry, "active budget"
        if "endpoint_budget" in record:
            yield CATALOG, f"attachments.{attachment}.endpoint_budget", record["endpoint_budget"], "active budget"
        if "published_link" in record:
            yield CATALOG, f"{key}.published_link", {
                field: value for field, value in record["published_link"].items()
                if field not in {"row", "idle"}}, "active measurement"
            yield CATALOG, f"{key}.published_link.idle", record["published_link"]["idle"], "active budget"
        if "edge_signals" in record:
            yield CATALOG, f"attachments.{attachment}.edge_signals", record["edge_signals"], "active budget"
        if "route_circuit" in record:
            circuit = record["route_circuit"]
            scope = "active standard" if circuit["source"].startswith("JEDEC ") else "active budget"
            yield CATALOG, f"attachments.{attachment}.route_circuit", circuit, scope
        if "lumped_endpoint" in record:
            yield CATALOG, f"attachments.{attachment}.lumped_endpoint", record["lumped_endpoint"], "active budget"
        if "propagation" in record:
            scope = "active specification" if key in OPTICAL_PROTOCOL else "active budget"
            yield CATALOG, f"{key}.propagation", record["propagation"], scope
    for sku, record in catalog["memory"].items():
        yield CATALOG, f"memory.{sku}", _geometry(record, MEMORY_GEOMETRY), "active budget"
        if "organization" in record:
            organization = record["organization"]
            scope = "active budget" if organization["source"].startswith("Design:") else "active standard"
            yield CATALOG, f"memory.{sku}.organization", organization, scope
    for protocol, record in _yaml(repo, DRAM_RAILS).items():
        yield DRAM_RAILS, protocol, {"source": record["source"], **record.get("rails_v", {})}, "active standard"
        for index, rail_option in enumerate(record.get("rail_options_v", ())):
            yield DRAM_RAILS, f"{protocol}.rail_options_v[{index}]", {
                "source": record["source"], **rail_option,
            }, "active standard"
    # Logic geometry cites the routed matrix and vector characterization. Any
    # number declared beside that citation is a budget and needs its own basis.
    logic = _yaml(repo, LOGIC)["geometry"]
    budget = {field: value for field, value in logic.items() if field not in {"source", "assumptions"}}
    if budget:
        yield LOGIC, "geometry", {"source": logic.get("source"), **budget}, "active budget"
    defaults = _yaml(repo, DEFAULTS)
    yield DEFAULTS, "$", _geometry(defaults, ("batch",)), "active budget"
    yield DEFAULTS, "context", defaults["context"], "active budget"
    yield DEFAULTS, "cost", _geometry(defaults["cost"], ("exploratory_wafer_yield_fraction",)), "active budget"
    cost = _yaml(repo, COST)
    for group, fields in (("wafers", WAFER_FIELDS), ("memory_per_gb", ("usd",)), ("package_per_unit", ("usd",))):
        for name, record in cost[group].items():
            price = {field: record[field] for field in fields if field in record}
            yield COST, f"{group}.{name}", {**price, "source": record.get("basis")}, "active budget"
    phy = _yaml(repo, PHY)
    for group, record in _yaml(repo, PACKAGE_WIRES).items():
        yield PACKAGE_WIRES, group, record, "active budget"
    yield PHY, "parallel.organization", phy["parallel"]["organization"], "active standard"
    yield PHY, "parallel.circuit_budget", phy["parallel"]["circuit_budget"], "active budget"
    for name, record in phy["ethernet"].items():
        key = f"ethernet.{name}"
        yield PHY, key, {field: value for field, value in record.items() if field != "delay_bit_times"}, "active standard"
        if "delay_bit_times" in record:
            yield PHY, f"{key}.delay_bit_times", {
                **record["delay_bit_times"], "source": record["source"],
            }, "active standard"
    for name, record in phy["hbm"].items():
        yield PHY, f"hbm.{name}", record, "active standard"
    expert = _yaml(repo, EXPERT)
    for name, record in expert["memory"].items():
        key = f"memory.{name}"
        yield EXPERT, f"{key}.organization", _geometry(record["organization"], POPULATION_FIELDS), "active standard"
        for field in ("footprint_mm2", "edge_mm"):
            if field not in record:
                continue
            basis = record["assumptions"].get(field)
            budget = {"source": f"Design: {basis}" if isinstance(basis, str) and basis.strip() else basis}
            yield EXPERT, key, {**budget, field: record[field]}, "active budget"
    for name, record in expert["defaults"].items():
        yield EXPERT, f"defaults.{name}", _geometry(record, ("value",)), "active budget"
    timing = _yaml(repo, PATH_TIMING)
    for group, field in (("controller", "request_cycles"), ("clock_crossing", "receiving_cycles"), ("router", "cycles")):
        record = timing[group]
        yield PATH_TIMING, f"{group}.{field}", {**record[field], "source": record["source"]}, "active budget"
    yield PATH_TIMING, "controller", _geometry(timing["controller"], ("response_cycles",)), "active budget"
    yield PATH_TIMING, "controller.command_flit", {"source": timing["controller"]["command_flit_source"],
                                                   "command_flit_bits": timing["controller"]["command_flit_bits"]}, "active budget"
    yield PATH_TIMING, "dram_turnaround", timing["dram_turnaround"], "active budget"
    for technology, profile in _yaml(repo, ARRAY_TIMING).items():
        for group in ("programmed_cycles", "programmed_limits", "command_budget_cycles", "array_budget_ns", "refresh_example_ns",
                      "minimum_ns", "minimum_cycles", "interface", "retention_budget_ns"):
            if group in profile:
                scope = "active standard" if group in {"minimum_ns", "minimum_cycles", "interface", "programmed_limits"} else "active budget"
                yield ARRAY_TIMING, f"{technology}.{group}", profile[group], scope
    timing = _yaml(repo, GENERIC_TIMING)
    for mode, geometry in timing["interface_geometries"].items():
        yield GENERIC_TIMING, f"interface_geometries.{mode}.fields", {
            **geometry["fields"], "source": geometry.get("source"),
        }, "active standard"
    for group in ("command_budget_cycles", "array_budget_ns"):
        yield GENERIC_TIMING, group, timing[group], "active budget"
    for device, organization in timing["devices"].items():
        for group in ("organization_budget", "refresh_interval_budget", "retention_budget", "array_budget_ns",
                      "command_budget_cycles", "minimum_cycles", "minimum_ns", "budget_minimum_ns"):
            if group in organization:
                scope = "active standard" if "minimum" in group else "active budget"
                yield GENERIC_TIMING, f"devices.{device}.{group}", organization[group], scope


def _specification_findings(path, value, expected):
    if isinstance(expected, dict):
        if not isinstance(value, dict):
            yield f"{path} requires a specification mapping"
            return
        for field, field_value in expected.items():
            yield from _specification_findings(f"{path}.{field}", value.get(field), field_value)
        for field in value.keys() - expected.keys():
            yield f"{path}.{field} is not defined in the cited specification"
        return
    if isinstance(expected, list):
        if not isinstance(value, list) or len(value) != len(expected):
            yield f"{path} requires {len(expected)} ordered specification entries"
            return
        for i, (item, reference) in enumerate(zip(value, expected)):
            yield from _specification_findings(f"{path}[{i}]", item, reference)
        return

    field = path.rsplit(".", 1)[-1]
    if field in {"source", "class_source"}:
        valid = isinstance(value, str) and value.startswith(expected)
    elif expected is str:
        valid = isinstance(value, str) and bool(value.strip())
    elif type(expected) in (int, float) and field != "power_class":
        valid = type(value) in (int, float) and value == expected
    else:
        valid = type(value) is type(expected) and value == expected
    if not valid:
        description = "requires a stated scope" if expected is str else f"must match the cited specification ({expected!r})"
        yield f"{path} {description}"


def installed_parameter_findings(repo):
    index = {}
    findings = []
    for row in _inventory(repo):
        if row["scope"] in ACTIVE_SCOPES:
            key = row["file"], row["key"]
            if key in index:
                findings.append(f"{key[0]}:{key[1]} has duplicate provenance")
            index[key] = row
    for file, key, record, scope in _installed(repo):
        source = record.get("source")
        source_prefix = "Design:" if scope == "active budget" else "JEDEC "
        if file in (COST, ACTIVITY):
            source_prefix = ""
        litedram = file == PATH_TIMING and key in CONTROLLER_STAGE_KEYS
        if litedram:
            source_prefix = "LiteDRAM "
        optical_attachment, optical_sep, optical_section = key.partition(".ethernet")
        optical_protocol = OPTICAL_PROTOCOL.get(optical_attachment, {}) if file == CATALOG else {}
        optical_mode = bool(optical_protocol and optical_sep and not optical_section)
        if file == CATALOG and scope == "active standard" and (
            key in {"attachments.scaleup_board", "attachments.scaleup_board_40g_kr4"} or optical_protocol
        ):
            source_prefix = "IEEE Std "
        if file == PHY and scope == "active standard" and not key.startswith("hbm."):
            source_prefix = "UCIe " if key == "parallel.organization" else "IEEE Std "
        if scope == "active measurement":
            source_prefix = ""
        source_class = ("own characterization" if file == ACTIVITY or litedram else
                        "hardware measurement" if scope == "active measurement" else
                        "design envelope" if scope == "active budget" else "standard")
        if file == CATALOG and key.endswith(".propagation") and key.removesuffix(".propagation") in OPTICAL_PROTOCOL:
            source_prefix = "Corning SMF-28 Ultra, PI-1424-AEN"
            source_class = "material datasheet"
        if (not isinstance(source, str) or not source.casefold().startswith(source_prefix.casefold())
                or not source[len(source_prefix):].strip()):
            basis_type = "stated workload-stimulus" if file == ACTIVITY else source_prefix or "stated manufacturing"
            findings.append(f"{file}:{key} requires a {basis_type} basis")
        specifications = LR4_SPECIFICATIONS if file == CATALOG and key == f"{LR4_ATTACHMENT}.ethernet" else {}
        for field, expected in specifications.items():
            findings.extend(_specification_findings(f"{file}:{key}.{field}", record.get(field), expected))
        lumped_selector = LUMPED_SELECTORS.get(key) if file == CATALOG else None
        if lumped_selector and type(record.get(lumped_selector)) is not bool:
            findings.append(f"{file}:{key}.{lumped_selector} requires a boolean selector")
        for field, val in record.items():
            if field in {"source", "layout", lumped_selector} or field in specifications:
                continue
            path = field if key == "$" else f"{key}.{field}"
            if file == CATALOG and key.endswith(".route_circuit") and field == "design_microbump":
                if type(val) is not bool:
                    findings.append(f"{file}:{path} requires a boolean selector")
                continue
            values = [(path, val)]
            optical_range = optical_mode and field in OPTICAL_RANGES
            if optical_range:
                wdm = optical_attachment == LR4_ATTACHMENT and field == "wavelength_range_nm"
                bands = val if wdm else [val]
                if (not isinstance(bands, list) or len(bands) != (4 if wdm else 1)
                        or any(not isinstance(band, list) or len(band) != 2
                               or any(type(bound) not in (int, float) for bound in band)
                               or band[0] >= band[1] for band in bands)
                        or any(left[1] >= right[0] for left, right in zip(bands, bands[1:]))):
                    findings.append(f"{file}:{path} requires ordered lower and upper bounds")
                    continue
                if wdm:
                    values = [(f"{path}[{i}][{j}]", value) for i, band in enumerate(bands)
                              for j, value in enumerate(band)]
                else:
                    values = [(f"{path}[{i}]", value) for i, value in enumerate(val)]
            elif file == ARRAY_TIMING and key.endswith(".programmed_limits"):
                if not isinstance(val, list) or len(val) != 2 or any(type(item) is not int for item in val) or val != sorted(val):
                    findings.append(f"{file}:{path} requires ordered lower and upper mode encodings")
                    continue
                values = [(f"{path}[{i}]", value) for i, value in enumerate(val)]
            elif field in RANGE_FIELDS.get(file, ()):
                if not isinstance(val, list) or len(val) != len(SCENARIO_CASES):
                    findings.append(f"{file}:{path} requires low, central and high values")
                    continue
                values = [(f"{path}[{i}]", value) for i, value in enumerate(val)]
            for leaf, value in values:
                protocol = optical_protocol.get(field) if optical_mode else None
                phy_selector = file == PHY and key.startswith("ethernet.") and field in {"modulation", "fec"}
                if protocol is not None or phy_selector:
                    unit = "selector" if phy_selector else protocol[1]
                else:
                    unit = _expected_unit(file, key, field)
                    zero_allowed = field in {"reference_route_mm", "edge_exclusion_mm"} or (
                        optical_range and leaf.endswith(".channel_insertion_loss_db[0]")
                    )
                    if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                            or (not value and not zero_allowed)
                            or (unit == "fraction" and value > 1)):
                        findings.append(f"{file}:{leaf} is outside its physical range")
                        continue
                row = index.pop((file, leaf), None)
                if row is None:
                    findings.append(f"{file}:{leaf} has no effective provenance")
                    continue
                same_value = (row["value"] == value if protocol is not None or phy_selector else
                              _number(row["value"]) == value)
                if (row["source_class"] != source_class or row["scope"] != scope or row["unit"] != unit
                        or row["source"] != _source_key(file, key, scope) or not same_value):
                    findings.append(f"{file}:{leaf} disagrees with its installed value or source category")
    for file, path in index:
        findings.append(f"{file}:{path} has stale effective provenance")
    memories = _yaml(repo, CATALOG)["memory"]
    for name, device in memories.items():
        if name not in STANDARD_POPULATIONS and device.get("organization", {}).get("source", "").startswith("JEDEC "):
            findings.append(f"{CATALOG}:memory.{name}.organization has no independently recorded standard mode")
    for name, expected in STANDARD_POPULATIONS.items():
        organization = memories.get(name, {}).get("organization", {})
        for field, value in zip(POPULATION_FIELDS, expected):
            if organization.get(field) != value:
                findings.append(f"{CATALOG}:memory.{name}.organization.{field} differs from the selected standard mode")
    generic = _yaml(repo, GENERIC_TIMING)["devices"]
    # JESD235C Table 68, BL4 in pseudochannel mode, and JESD250D MR3 and Figure 9.
    for name in ("hbm2", "hbm2e"):
        organization = generic[name]
        for group, expected in (("minimum_cycles", {"tCCD_S": 2, "tCCD_L": 4}),
                                ("minimum_ns", {"tCCD_L": 2.8, "tRREFD": 8}),
                                ("budget_minimum_ns", {"tRFC_bank": 160})):
            for field, value in expected.items():
                if organization.get(group, {}).get(field) != value:
                    findings.append(f"{GENERIC_TIMING}:devices.{name}.{group}.{field} differs from the selected standard mode")
    for name in ("hbm3", "hbm3e"):
        for group, expected in (("minimum_cycles", {"tCCD_S": 2, "tCCD_L": 4, "tRREFD": 3}),
                                ("minimum_ns", {"tCCD_L": 2.5, "tRREFD": 8})):
            for field, value in expected.items():
                if generic[name].get(group, {}).get(field) != value:
                    findings.append(f"{GENERIC_TIMING}:devices.{name}.{group}.{field} differs from the selected standard mode")
    gddr = _yaml(repo, ARRAY_TIMING)["gddr6"]["programmed_limits"]
    if generic["gddr6"].get("programmable_clock_mode") != "gddr6":
        findings.append(f"{GENERIC_TIMING}:devices.gddr6.programmable_clock_mode must select the checked GDDR6 mode")
    for field, bounds in (("tCCD_S", [2, 2]), ("tCCD_L", [3, 4])):
        if gddr.get(field) != bounds:
            findings.append(f"{ARRAY_TIMING}:gddr6.programmed_limits.{field} differs from the selected standard mode")
    phy = _yaml(repo, PHY)
    parallel = phy["parallel"]["organization"]
    x64 = {"payload_lanes": 64, "forwarded_clock_lanes": 2, "valid_lanes": 1, "track_lanes": 1,
           "data_repair_lanes": 4, "clock_track_repair_lanes": 1, "valid_repair_lanes": 1,
           "sideband_lanes": 2, "sideband_repair_lanes": 2, "esd_target_cdm_v": 30}
    for field, value in x64.items():
        if parallel.get(field) != value:
            findings.append(f"{PHY}:parallel.organization.{field} differs from the selected UCIe advanced x64 mode")
    mode = "400GBASE-KR4"
    kr4 = phy["ethernet"].get(mode, {})
    expected = {
        "lanes": 4, "symbol_rate_gbaud": 53.125, "modulation": "PAM4", "bits_per_symbol": 2, "fec": "RS(544,514)",
        "fec_codeword_symbols": 544, "fec_data_symbols": 514,
        "transcode_data_bits": 256, "transcode_block_bits": 257,
        "min_client_bytes": 46, "max_client_bytes": 1500, "mac_header_bytes": 14,
        "fcs_bytes": 4, "preamble_sfd_bytes": 8, "ifg_bytes": 12,
        "delay_bit_times": {
            "mac_control_rs": 98304, "pcs_fec": 320000,
            "pma_aggregate": 36864, "pmd_an_and_channel": 16384,
        },
        "channel_flight_max_ns": 14,
        "min_channel_operating_margin_db": 3, "min_channel_effective_return_loss_db": 9.7,
        "insertion_loss_reference_db": 28, "insertion_loss_reference_ghz": 26.56,
    }
    for field, value in expected.items():
        if kr4.get(field) != value:
            findings.append(f"{PHY}:ethernet.{mode}.{field} differs from the selected IEEE Ethernet mode")
    catalog = _yaml(repo, CATALOG)
    board = catalog["attachments"]["scaleup_board"]
    if board.get("ethernet") != mode or board.get("gbps_per_lane") != 100:
        findings.append(f"{CATALOG}:attachments.scaleup_board requires the 400GBASE-KR4 port")
    mode = "40GBASE-KR4"
    kr4 = phy["ethernet"].get(mode, {})
    expected = {
        "lanes": 4, "symbol_rate_gbaud": 10.3125, "modulation": "NRZ", "bits_per_symbol": 1, "fec": "disabled",
        "transcode_data_bits": 64, "transcode_block_bits": 66,
        "min_client_bytes": 46, "max_client_bytes": 1500, "mac_header_bytes": 14,
        "fcs_bytes": 4, "preamble_sfd_bytes": 8, "ifg_bytes": 12,
        "delay_bit_times": {"mac_control_rs": 16384, "pcs": 11264, "pma_aggregate": 4096,
                            "pmd_an_and_channel": 2048},
    }
    for field, value in expected.items():
        if kr4.get(field) != value:
            findings.append(f"{PHY}:ethernet.{mode}.{field} differs from the selected IEEE Ethernet mode")
    board = catalog["attachments"]["scaleup_board_40g_kr4"]
    if board.get("ethernet") != mode or board.get("gbps_per_lane") != 10:
        findings.append(f"{CATALOG}:attachments.scaleup_board_40g_kr4 requires the 40GBASE-KR4 port")
    for attachment, protocol in OPTICAL_PROTOCOL.items():
        optical = _leaf(catalog, f"{attachment}.ethernet")
        for field, (expected_value, _) in protocol.items():
            if not isinstance(optical, dict) or optical.get(field) != expected_value:
                findings.append(f"{CATALOG}:{attachment}.ethernet.{field} must select {expected_value}")
    lr4 = _leaf(catalog, LR4_ATTACHMENT)
    if isinstance(lr4, dict):
        for field, expected_value in {"fiber_type": "single_mode", "gbps_per_lane": 10,
                                      "reference_route_mm": 2000, "reach_mm": 10000000}.items():
            if lr4.get(field) != expected_value:
                findings.append(f"{CATALOG}:{LR4_ATTACHMENT}.{field} differs from the selected IEEE Ethernet mode")
    optical = _leaf(catalog, f"{LR4_ATTACHMENT}.ethernet")
    lr4_values = {
        "lanes_per_direction": 4, "strands_per_port": 2, "signaling_gbaud": 10.3125,
        "signaling_tolerance_ppm": 100, "bits_per_symbol": 1, "transcode_data_bits": 64,
        "transcode_block_bits": 66, "reference_fiber_mm": 2000,
        "wavelength_range_nm": [[1264.5, 1277.5], [1284.5, 1297.5], [1304.5, 1317.5], [1324.5, 1337.5]],
        "channel_insertion_loss_db": [0, 6.7], "channel_attenuation_db_per_km": 0.47,
        "connection_and_splice_allocation_db": 2, "payload_octets": 1500,
        "delay_bit_times": {"mac_rs_mac_control": 16384, "pcs": 11264, "pma": 4096,
                            "pmd_with_reference_fiber": 1024},
        "framing_octets": {"preamble_sfd": 8, "untagged_header": 14, "fcs": 4, "average_transmit_gap": 12},
    }
    if isinstance(optical, dict):
        for field, expected_value in lr4_values.items():
            if optical.get(field) != expected_value:
                findings.append(f"{CATALOG}:{LR4_ATTACHMENT}.ethernet.{field} differs from the selected IEEE Ethernet mode")
    study = _yaml(repo, EXPERT)
    device = study["memory"]["hbm3_jedec"]["organization"]
    for field, value in {"component_density_gib": 16, "components_per_instance": 12,
                         "channels_per_instance": 16, "dq_bits_per_channel": 64, "pin_rate_gbps": 6.4}.items():
        if device.get(field) != value:
            findings.append(f"{EXPERT}:memory.hbm3_jedec.organization.{field} differs from the selected HBM3 reference mode")
    for name, record in study["defaults"].items():
        if name not in EXPERT_BUDGET_UNITS or record.get("source_class") != "design_budget":
            findings.append(f"{EXPERT}:defaults.{name} requires a scoped design budget")
    lane = json.loads((repo / LANE).read_text(encoding="utf-8"))
    for path, expected in lane["input_sha256"].items():
        actual = sha256((repo / path).read_bytes()).hexdigest()
        if actual != expected:
            findings.append(f"{LANE}: characterizing input {path} differs from the recorded digest")
    return (findings + standard_timing_findings(repo) + inventory_value_findings(repo) + proxy_source_findings(repo)
            + archived_value_findings(repo) + declaration_findings(repo) + published_link_findings(repo))


def _leaf(document, key):
    node = document
    for part in key.split("."):
        index = None
        if part.endswith("]") and "[" in part:
            part, index = part[:-1].split("[", 1)
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
        if index is not None:
            if not isinstance(node, list) or not index.isdigit() or int(index) >= len(node):
                return None
            node = node[int(index)]
    return node


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def inventory_value_findings(repo):
    """Read every resolvable non-archived inventory value back from its shipped file."""
    findings = []
    documents = {}
    for row in _inventory(repo):
        if row["scope"] not in HYPOTHETICAL_SCOPES | ACTIVE_SCOPES | {"workload evidence"}:
            continue
        name = row["file"]
        if not name.endswith((".yaml", ".json")) or not (repo / name).is_file():
            continue
        if name not in documents:
            documents[name] = _yaml(repo, name)
        value = _leaf(documents[name], row["key"])
        expected = _number(row["value"])
        path = row["key"].split(".")
        direct_dram_geometry = (
            name == GENERIC_TIMING and len(path) == 3 and path[0] == "devices"
            and path[2] in DRAM_INTERFACE_UNITS
        )
        if direct_dram_geometry and type(value) not in (int, float):
            findings.append(f"{name}:{row['key']} has no numeric inventory leaf")
        elif type(value) in (int, float) and expected is not None and float(value) != expected:
            findings.append(f"{name}:{row['key']} differs from its inventory value")
    return findings


def proxy_source_findings(repo):
    """Reject product, vendor and research-vehicle bases in shipped hypothetical inputs."""
    findings = []
    texts = [(file, key, record.get("source")) for file, key, record, _ in _installed(repo)]
    if not any(file == LOGIC for file, _, _ in texts):
        texts.append((LOGIC, "geometry", _yaml(repo, LOGIC)["geometry"].get("source")))
    catalog = _yaml(repo, CATALOG)
    for section in ("attachments", "memory"):
        for name, record in catalog[section].items():
            for field, text in record.get("assumptions", {}).items():
                texts.append((CATALOG, f"{section}.{name}.assumptions.{field}", text))
    for field, text in catalog["layout"].get("assumptions", {}).items():
        texts.append((CATALOG, f"layout.assumptions.{field}", text))
    for file, key, text in texts:
        folded = str(text or "").casefold()
        if named := [name.strip() for name in PROXY_NAMES if name in folded]:
            findings.append(f"{file}:{key} takes its basis from {', '.join(named)}")
    if "memory_aliases" in catalog:
        findings.append(f"{CATALOG}:memory_aliases maps names to other entries; retire them instead")
    return findings


def published_link_findings(repo):
    """An attachment priced from a published link carries that paper's own numbers and address."""
    rows = {row["id"]: row for row in json.loads((repo / PUBLISHED_LINKS).read_text(encoding="utf-8"))["rows"]}
    findings = []
    for name, record in _yaml(repo, CATALOG)["attachments"].items():
        link = record.get("published_link")
        if link is None:
            continue
        row, key = rows.get(link.get("row")), f"{CATALOG}:attachments.{name}.published_link"
        if row is None:
            findings.append(f"{key}.row is not in {PUBLISHED_LINKS}")
            continue
        if link["energy"] != row["energy"]["value_pj_per_bit"]:
            findings.append(f"{key}.energy differs from {link['row']} in {PUBLISHED_LINKS}")
        if not any(f"{link['latency_ns']} ns" in quote for quote in row["quotes"]):
            findings.append(f"{key}.latency_ns is not in the sentences quoted for {link['row']}")
        if row["url"] not in link["source"]:
            findings.append(f"{key}.source does not give the paper's address")
    return findings


def archived_value_findings(repo):
    """Reject a live value that repeats an archived proxy or measurement of the same entity."""
    rows = _inventory(repo)
    archived = {}
    for row in rows:
        value = _number(row["value"])
        if (row["scope"] in PROXY_CLASSES_ARCHIVED and row["source_class"] in PROXY_SOURCE_CLASSES
                and value not in (None, 0.0, 1.0)):
            entity = ".".join(row["key"].split(".")[:2])
            archived.setdefault((row["file"], entity), set()).add(value)
    findings = []
    for row in rows:
        value = _number(row["value"])
        if (row["scope"] not in HYPOTHETICAL_SCOPES | {"active budget", "active standard"} or value is None
                or row["source_class"] != "design envelope" or row["unit"] in STRUCTURAL_UNITS):
            continue
        entity = ".".join(row["key"].split(".")[:2])
        if value in archived.get((row["file"], entity), ()):
            findings.append(f"{row['file']}:{row['key']} repeats an archived proxy or measurement value {value:g}")
    return findings


def declaration_findings(repo):
    """Keep recorded device tables out of shipped hypothetical declarations."""
    def selects_record(value):
        if isinstance(value, dict):
            timing = value.get("dram_timing_overrides")
            return (isinstance(timing, dict) and "device_record" in timing
                    or any(selects_record(item) for item in value.values()))
        if isinstance(value, list):
            return any(selects_record(item) for item in value)
        return False

    findings = []
    for pattern in HYPOTHETICAL_DECLARATIONS:
        for path in sorted(repo.glob(pattern)):
            if selects_record(_yaml(repo, path.relative_to(repo))):
                findings.append(f"{path.relative_to(repo)} selects a recorded device timing table")
    return findings


def standard_timing_findings(repo):
    findings = []
    profiles = _yaml(repo, ARRAY_TIMING)
    for technology, groups in STANDARD_TIMING.items():
        for group, expected in groups.items():
            record = profiles[technology].get(group, {})
            installed = {key: value for key, value in record.items() if key != "source"}
            if installed != expected:
                findings.append(f"{ARRAY_TIMING}:{technology}.{group} differs from the selected standard mode")
            if group == "bank_refresh_recovery" and "JEDEC JESD209-5C Table 240" not in str(record.get("source", "")):
                findings.append(f"{ARRAY_TIMING}:{technology}.{group} requires the JESD209-5C Table 240 source")
    return findings


def unresolved_parameter_findings(repo):
    findings = []
    for row in _inventory(repo):
        location = f"{row['file']}:{row['key']}"
        if row["scope"] not in PROVENANCE_SCOPES:
            findings.append(f"{location} has an unknown provenance scope {row['scope']!r}")
        if row["source_class"] not in PROVENANCE_SOURCE_CLASSES:
            findings.append(f"{location} has an unknown provenance source class {row['source_class']!r}")
        if row["scope"] not in HYPOTHETICAL_SCOPES:
            continue
        if row["source_class"] in PROXY_SOURCE_CLASSES:
            findings.append(f"{location} uses {row['source_class']}")
        if row["work_package"] == "default assumptions with basis" and not (row["source"] or "").strip():
            findings.append(f"{location} requires a stated basis for its default assumption")
    return findings


if __name__ == "__main__":
    import sys

    repo = Path(__file__).resolve().parents[1]
    problems = installed_parameter_findings(repo)
    if "--all" in sys.argv[1:]:
        problems += unresolved_parameter_findings(repo)
    for problem in problems:
        print(problem)
    sys.exit(bool(problems))
