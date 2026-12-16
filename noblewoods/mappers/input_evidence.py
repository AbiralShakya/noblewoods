"""Source inventory for the active hardware in both arms of a mapping study."""

from noblewoods.hardware_provenance import evidence_for
from noblewoods.mapping_control import MappingControlError


POLICIES = ("report", "require_qualified")


def input_policy(options):
    policy = (options or {}).get("input_policy")
    if policy is not None and policy not in POLICIES:
        raise MappingControlError("options.mapper_options.input_policy must be report or require_qualified")
    return policy


def check(hw, workload, report, policy, *, active_units=(), active_levels=()):
    """Use the shared evidence records and flag inherited physical proxies."""
    policy_path = "options.mapper_options.input_policy"
    all_fields = evidence_for(hw, report)["fields"]
    asserted = hw.meta.get("asserted_inputs", {})
    by_field = {row["field"]: (name, row) for name, row in asserted.items()}
    if report is not None:
        active_units = report.unit_busy_s
        active_levels = [level.name for level in report.levels if level.bytes_moved or level.used_bytes]
    active = tuple(
        [f"compute.{name}." for name in active_units]
        + [f"memory.{name}." for name in active_levels]
        + [f"{field}." for field in ("links", "system", "package", "thermal", "fusion")]
    )
    inventory = {field: row for field, row in all_fields.items()
                 if field.startswith(active) and row["kind"] != "derived"}
    blockers = {}

    def block(field, row):
        if field in by_field:
            name, receipt = by_field[field]
            inventory[field] = {**receipt, "kind": "user assertion", "asserted_path": name}
        else:
            blockers[field] = row

    for field, (name, receipt) in by_field.items():
        if field.startswith(active):
            inventory[field] = {**receipt, "kind": "user assertion", "asserted_path": name}
    for field, row in inventory.items():
        if row.get("source_class") in {"implementation proxy", "product datasheet for a real-chip profile",
                                        "measurement", "hardware measurement"} and row.get("scope") in {
            "hypothetical", "shared", "selectable", "characterization input"
        }:
            blockers[field] = row

    fabric = hw.meta.get("fabric", {})
    for name, row in fabric.get("proxy_inputs", {}).items():
        block(f"fabric.proxy_inputs.{name}", row)
    for name in sorted(active_levels):
        tier = fabric.get("memory", {}).get(name)
        if not tier:
            continue
        field = f"memory.{name}"
        for name, proxy in tier.get("proxy_inputs", {}).items():
            block(f"{field}.proxy_inputs.{name}", proxy)
        installed = next(tier for tier in hw.memory if tier.name == name)
        if installed.dram_timing and not (tier.get("authored_rates") or tier.get("study_memory")):
            # Legacy stock empirical devices have no portable qualification.
            block(f"{field}.device", {"catalog_entry": tier["technology"], "source": tier["source"],
                                      "scope": "hypothetical installation using an unqualified device description"})
    issue = fabric.get("logic", {}).get("exponential_issue")
    if issue and issue["unit"] in active_units and issue["kind"] in {
        "native instruction peak", "long-stream activation timing ceiling"
    }:
        vector = hw.unit(issue["unit"])
        prefix = f"compute.{vector.name}"
        classes = {opclass for op in workload.ops for opclass, count in op.vector_ops.items() if count}
        if "exp" in classes:
            block(f"{prefix}.vector_rates.exp",
                  {"catalog_entry": issue["profile"], "source": issue["source"], "scope": issue["scope"]})
        for opclass in sorted(classes):
            field = f"energy_pj_per_vector_op.{opclass}"
            evidence = vector.assumptions.get(field)
            if evidence is not None and opclass in vector.energy_pj_per_vector_op:
                block(f"{prefix}.{field}", {"source": evidence, "scope": "legacy reference-vector energy"})
        for field in ("area_mm2", "leakage_w"):
            if basis := vector.assumptions.get(field):
                block(f"{prefix}.{field}", {"source": basis, "scope": "unrouted reference-vector implementation"})

    if report is not None:
        report.provenance["mapping_inputs"] = {
            "scope": "Active modeled hardware inputs. Physical signoff also requires the target characterization.",
            "active_inputs": inventory, "blocking_inputs": blockers,
            "status": "blocked" if blockers else "no identified proxy in the active inventory",
        }
    if policy == "require_qualified" and blockers:
        details = ", ".join(f"{field} ({row.get('catalog_entry', row.get('scope', 'proxy'))})"
                            for field, row in sorted(blockers.items()))
        raise MappingControlError(f"{policy_path}: unqualified mapping inputs: {details}")
