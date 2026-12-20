"""Leaf evidence and input mutations for hardware rate records."""

from copy import deepcopy
from fnmatch import fnmatchcase
from pathlib import Path


def is_estimate(entry):
    """An evidence entry that states an engineering estimate rather than a vendor or measured value."""
    return isinstance(entry, dict) and (entry.get("kind") == "default_assumption" or entry.get("estimate") is True)


def field_evidence(record, name, source=None):
    aliases = {"capacity": "capacity_bytes", "bandwidth": "bandwidth_bytes_per_s",
               "link_bandwidth": "link_bandwidth_bytes_per_s"}
    names = (name, aliases.get(name, name))
    matches = [(pattern, entry) for pattern, entry in record.get("evidence", {}).items()
               if any(fnmatchcase(leaf, pattern) or leaf.startswith(pattern + ".") for leaf in names)]
    if matches:
        return max(matches, key=lambda pair: len(pair[0]))[1]
    assumptions = [(pattern, reason) for pattern, reason in record.get("assumptions", {}).items()
                   if any(fnmatchcase(leaf, pattern) or leaf.startswith(pattern + ".") for leaf in names)]
    if assumptions:
        return {"kind": "asserted", "reason": max(assumptions, key=lambda pair: len(pair[0]))[1]}
    if record.get("assertion"):
        return {"kind": "asserted", "reason": record["assertion"]}
    citation = record.get("source", source)
    return {"kind": "published", "source": citation} if citation else None


def resolve_documents(value, root):
    """Resolve local evidence files relative to the declaration that cites them."""
    if isinstance(value, list):
        return [resolve_documents(item, root) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: resolve_documents(item, root) for key, item in value.items()}
    source = result.get("source")
    if isinstance(source, dict):
        document = source.get("document")
        if isinstance(document, str):
            path = Path(document)
            if document.startswith(("./", "../")) or (path.suffix and not any(c.isspace() for c in document)
                                                       and "://" not in document):
                # The authored reference is the citation shown to readers. Resolve its location
                # before merging, so checks can identify it without exposing the host pathname.
                local = (Path(root) / path).resolve()
                source["document"] = str(local)
    return result


def _named_records(data, section, path):
    records = data.get(section, [])
    if records is None:
        return
    if not isinstance(records, list):
        raise ValueError(f"hardware.{path}: expected a list of named records")
    names = set()
    for index, row in enumerate(records):
        field = f"hardware.{path}[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{field}: expected a mapping")
        if not isinstance(row.get("name"), str) or not row["name"].strip():
            raise ValueError(f"{field}.name: expected a nonempty string")
        name = row["name"]
        if name in names:
            raise ValueError(f"hardware.{path}.{name}: duplicate name")
        names.add(name)
        yield row


def _blocks(data):
    if data.get("format") == "noblewoods.fabric/1" or "logic" in data or "tiers" in data:
        logic = data.get("logic", {})
        if not isinstance(logic, dict):
            raise ValueError("hardware.logic: expected a mapping")
        for row in _named_records(logic, "compute", "logic.compute"):
            yield f"logic.compute.{row['name']}", row
        for tier in _named_records(data, "tiers", "tiers"):
            if isinstance(tier.get("rates"), dict):
                yield f"tiers.{tier['name']}.rates", tier["rates"]
        return
    for section in ("compute", "memory"):
        for row in _named_records(data, section, section):
            yield f"{section}.{row['name']}", row
    links = data.get("links")
    if links is not None and not isinstance(links, dict):
        raise ValueError("hardware.links: expected a mapping")
    for name, row in (links or {}).items():
        if isinstance(row, dict):
            yield f"links.{name}", row
    for section in ("package", "thermal", "fusion", "system", "meta"):
        if isinstance(data.get(section), dict):
            yield section, data[section]
    package = data.get("package")
    if isinstance(package, dict) and isinstance(package.get("installed_cost"), dict):
        yield "package.installed_cost", package["installed_cost"]
    system = data.get("system")
    if isinstance(system, dict) and isinstance(system.get("interconnect"), dict):
        yield "system.interconnect", system["interconnect"]


def _block_source(data, path):
    if path.startswith("logic.compute."):
        return (data.get("logic") or {}).get("source")
    if path.startswith("tiers."):
        return next((tier.get("source") for tier in data.get("tiers") or ()
                     if path == f"tiers.{tier['name']}.rates"), None)
    if path == "system.interconnect":
        return (data.get("system") or {}).get("source", data.get("source"))
    return data.get("source")


_ATTACHMENT_MEASUREMENTS = ("dq_transition_characterization", "clocked_hbm_characterization")


def _attachment_inputs(data, tier):
    """Select the authored inputs that can change a measured attachment."""
    from noblewoods.fabric import catalog

    host = tier.get("host")
    medium = tier.get("attachment")
    dies = list(_named_records(data, "dies", "dies"))
    host_node = next((die.get("node") for die in dies if die["name"] == host), None)
    attachments = data.get("attachments") or {}
    declared_medium = attachments.get(medium) if isinstance(attachments, dict) and isinstance(medium, str) else None
    base_medium = declared_medium.get("extends") if isinstance(declared_medium, dict) else medium
    geometry = catalog()["attachments"].get(base_medium, {}) if isinstance(base_medium, str) else {}
    geometry = {**geometry, **declared_medium} if isinstance(declared_medium, dict) else geometry
    length = tier.get("length_mm", geometry.get("reference_route_mm", geometry.get("reach_mm")))
    # Preserve invalid explicit lengths for the compiler's normal validation.
    if "length_mm" in tier and type(length) not in (int, float):
        length = ("invalid", length)
    logic_node = next((die.get("node") for die in dies if die.get("role") == "logic"), None)
    rates = tier.get("rates") or {}
    plan = data.get("floorplan") or {}
    return (
        tuple(tier.get(key) for key in ("kind", "host", "technology", "attachment")), length,
        host_node, declared_medium, logic_node if declared_medium else None,
        "rates" in tier,
        tuple(rates.get(key) for key in ("bandwidth", "bandwidth_bytes_per_s", "data_io_bits", "lane_rate_gbps"))
        if isinstance(rates, dict) else rates,
        (plan.get("dies"), plan.get("package")) if isinstance(plan, dict) else plan,
    )


def invalidate_inherited_attachment_measurements(base, result, explicit):
    prior_tiers = {tier["name"]: tier for tier in _named_records(base, "tiers", "tiers")}
    for tier in _named_records(result, "tiers", "tiers"):
        prior = prior_tiers.get(tier["name"])
        inherited = (tier.keys() & _ATTACHMENT_MEASUREMENTS) - explicit.get(tier["name"], set())
        if inherited and prior is not None and _attachment_inputs(base, prior) != _attachment_inputs(result, tier):
            for key in inherited:
                del tier[key]


def merge_rate_patch(base, patch, merge, *, floorplan=...):
    """Rebind every edited leaf, including rate records nested in physical installations."""
    from noblewoods.rate_schema import _numeric_inputs, normalized_fields

    if set(patch) == {"_patch_sequence"}:
        for step in patch["_patch_sequence"]:
            base = merge_rate_patch(base, step, merge)
        return base

    old = dict(_blocks(base))
    changes = dict(_blocks(patch))
    result = deepcopy(merge(base, patch))
    if floorplan is not ...:
        result["floorplan"] = floorplan
    rows = dict(_blocks(result))
    if result.get("format") == "noblewoods.fabric/1":
        authored = {tier["name"]: tier for tier in _named_records(patch, "tiers", "tiers")}
        explicit = {name: tier.keys() & _ATTACHMENT_MEASUREMENTS for name, tier in authored.items()}
        for tier in _named_records(result, "tiers", "tiers"):
            for key in tier.keys() & explicit.get(tier["name"], set()):
                # A child may replace a whole measurement without inheriting its provenance or values.
                tier[key] = merge({}, {key: authored[tier["name"]][key]})[key]
        invalidate_inherited_attachment_measurements(base, result, explicit)
    for path, change in changes.items():
        if change.get("_delete"):
            continue
        resolved = rows.get(path)
        if resolved is None:
            continue
        if path == "package.installed_cost":
            required = ("usd", "source", "scope")
            if all(key in change for key in required):
                if "basis" not in change:
                    resolved.pop("basis", None)
            elif any(resolved.get(key) != old.get(path, {}).get(key) for key in ("usd", "scope", "basis")):
                raise ValueError("hardware.package.installed_cost: replace usd, source and scope together")
            continue
        table = resolved.get("evidence", {})
        block_evidence = any(change.get(key) for key in ("source", "assertion"))
        if change.get("assertion"):
            resolved.pop("source", None)
        elif change.get("source"):
            resolved.pop("assertion", None)
        def leaves_of(record):
            normalized = normalized_fields({key: value for key, value in record.items()
                                            if (path, key) not in {("system", "interconnect"), ("package", "installed_cost")}}, f"hardware.{path}")
            return dict(_numeric_inputs(normalized))

        leaves = leaves_of(resolved)
        prior = leaves_of(old.get(path, {}))
        edited = {leaf for leaf in leaves if leaves[leaf] != prior.get(leaf)}
        for pattern in list(table):
            if (block_evidence and not edited and pattern not in (change.get("evidence") or {})) or not any(
                    fnmatchcase(leaf, pattern) or leaf.startswith(pattern + ".") for leaf in leaves):
                table.pop(pattern)
        for leaf in edited:
            fresh = field_evidence(change, leaf, _block_source(patch, path))
            if fresh is None:
                raise ValueError(f"hardware.{path}.{leaf}: override requires replacement evidence or an assertion")
            table[leaf] = fresh
        if edited and block_evidence:
            for leaf in leaves.keys() - edited:
                inherited = field_evidence(old.get(path, {}), leaf, _block_source(base, path))
                if inherited is not None and not field_evidence({"evidence": change.get("evidence", {})}, leaf):
                    table.setdefault(leaf, inherited)
        if table:
            resolved["evidence"] = table
    return result


def override_rate_hardware(data, overrides):
    """Recompile from authored inputs, recording dotted edits as perturbations."""
    from noblewoods.chip_names import normalize_hardware, normalize_overrides
    from noblewoods.evaluate import _coerce

    data = deepcopy(normalize_hardware(data))
    overrides = normalize_overrides(overrides)
    for path in overrides:
        section = path.split(".", 1)[0]
        if section in {"package", "system", "thermal", "fusion", "meta"}:
            data.setdefault(section, {})
    blocks = dict(_blocks(data))
    declared = data.get("unpublished") or {}
    for path, value in overrides.items():
        prefix = max((key for key in blocks if path.startswith(key + ".")), key=len, default="")
        if not prefix:
            raise ValueError(f"hardware.{path}: unknown rate input")
        if path in declared:
            # The source leaves this input unpublished; the perturbation supplies it as an assertion.
            asserted = data.setdefault("asserted", {})
            asserted[path] = {"value": value, "scope": prefix,
                              "source": "Explicit perturbation of an unpublished hardware input."}
            continue
        row = blocks[prefix]
        parts = path[len(prefix) + 1:].split(".")
        aliases = {"capacity_bytes": "capacity", "bandwidth_bytes_per_s": "bandwidth",
                   "link_bandwidth_bytes_per_s": "link_bandwidth"}
        if parts[0] not in row and aliases.get(parts[0]) in row:
            parts[0] = aliases[parts[0]]
        parent = row
        for part in parts[:-1]:
            if not isinstance(parent, dict) or part not in parent:
                raise ValueError(f"hardware.{path}: unknown rate input")
            parent = parent[part]
        name = parts[-1]
        if not isinstance(parent, dict) or name in {"name", "source", "assumptions", "evidence"}:
            raise ValueError(f"hardware.{path}: give an editable physical input")
        parent[name] = _coerce(value)
        row.setdefault("evidence", {})[".".join(parts)] = {
            "kind": "asserted", "reason": "Explicit perturbation of the declared hardware input."}
    return data
