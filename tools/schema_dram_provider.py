"""Read-only runtime evidence for generated DRAM circuit requirements."""

from dataclasses import replace
from math import isclose, isfinite

from noblewoods.asserted import declarations
from noblewoods.dram_energy import refresh_power
from noblewoods.spec import hardware_from_dict


def _matches(actual, expected):
    return actual is not None and isfinite(actual) and isclose(actual, expected, rel_tol=1e-12)


def _weighted_load(loads, rails):
    return sum(
        rails[row["rail"]] * (row["capacitance_ff"] * row["charge_swing_v"]
                             + row.get("additional_charge_fc", 0))
        for row in loads
    ) / 1000


def _page_load(loads, rails, page_bits, devices):
    return (page_bits * sum(_weighted_load(loads[key], rails) for key in ("cell_per_bit", "bitline_per_bit"))
            + devices * sum(_weighted_load(loads[key], rails)
                            for key in ("wordline_per_page", "peripheral_per_page")))


def installed_evidence(raw):
    """Return evidence for parsed circuit inputs with a matching installed consumer."""
    authored = declarations(raw.get("asserted", {}))
    paths = {path for path in authored if path.endswith(".dram_circuit")}
    if not paths:
        return {}
    hw = hardware_from_dict(raw)
    evidence = {}
    for path in sorted(paths):
        scope, _, _ = path.rpartition(".")
        tier = scope.removeprefix("memory.")
        declaration = authored[path]
        receipt = hw.meta.get("asserted_inputs", {}).get(path)
        level = next((level for level in hw.memory if level.name == tier), None)
        physical = hw.meta.get("fabric", {}).get("memory", {}).get(tier, {})
        detail = physical.get("dram_energy")
        if not (receipt and level and detail and receipt["field"] == path
                and receipt["scope"] == declaration["scope"] == scope
                and receipt["source"] == declaration["source"] == detail["circuit_source"]):
            continue
        timing = level.dram_energy_timing or level.dram_timing
        if not timing or not timing.get("array_energy_requires_act_pre"):
            continue
        value, rails = receipt["value"], detail["rails_v"]
        if value["rails_v"] != rails:
            continue
        prefix = f"asserted.{path}"
        binding = f"authored declaration | {scope} | {receipt['source']}"
        evidence.update({f"{prefix}.source": binding, f"{prefix}.scope": binding})
        prefix += ".value"
        org = timing["organization"]
        devices = detail["devices_per_logical_bank"]
        for direction, installed in (("read", level.energy_pj_per_bit),
                                     ("write", level.write_energy_pj_per_bit)):
            if direction in value:
                loads = value[direction]
                expected = (_weighted_load(loads["data_per_dq_bit"], rails)
                            + devices * _weighted_load(loads["peripheral_per_burst"], rails)
                            / (8 * org["burst_bytes"]))
                if _matches(installed, expected) and _matches(detail[f"{direction}_pj_per_dq_bit"], expected):
                    evidence[f"{prefix}.{direction}"] = f"{binding} | {installed:.12g} pJ/DQ bit"
                    for field in loads:
                        evidence[f"{prefix}.{direction}.{field}"] = evidence[f"{prefix}.{direction}"]
        if loads := value.get("act_pre"):
            expected = _page_load(loads, rails, 8 * org["page_bytes"], devices)
            installed = level.activation_energy_pj_per_page
            if (level.activation_page_bytes == org["page_bytes"] and _matches(installed, expected)
                    and _matches(detail["activation_precharge_pj_per_page"], expected)):
                evidence[f"{prefix}.act_pre"] = f"{binding} | {installed:.12g} pJ/page"
                for field in loads:
                    evidence[f"{prefix}.act_pre.{field}"] = evidence[f"{prefix}.act_pre"]
        refresh = detail["refresh_w_per_instance"]
        standby = detail["standby_w_per_instance"]
        if (refresh is not None and standby is not None
                and _matches(level.leakage_w, (refresh + standby) * timing["instances"])):
            mode = timing["refresh_mode"]
            if loads := value.get("refresh", {}).get(mode):
                rows, banks = loads["rows_per_bank"], loads["banks_per_command"]
                expected = (rows * banks * _page_load(loads, rails, 8 * org["page_bytes"], devices)
                            + devices * _weighted_load(loads["peripheral_per_command"], rails))
                commands = detail["refresh_commands"]
                command = commands.get(mode, {})
                if (mode == detail["refresh_mode"] and timing.get("array_refresh_energy") == commands
                        and (rows, banks) == (command.get("rows_per_bank"), command.get("banks_per_command"))
                        and _matches(command.get("command_energy_pj"), expected)
                        and _matches(refresh, refresh_power(timing, commands))):
                    evidence[f"{prefix}.refresh"] = f"{binding} | {mode} | {refresh:.12g} W/instance"
            if (value.get("standby") is not None
                    and timing.get("array_standby") == detail["standby"] == value["standby"]):
                expected = sorted(
                    (sample["temperature_c"], sum(rails[rail] * current
                                                   for rail, current in sample["current_ma"].items()) / 1000)
                    for sample in declaration["value"]["standby"]["samples"]
                )
                compiled = value["standby"]["power_by_temperature_c"]
                reference = declaration["value"]["standby"]["reference_c"]
                if (len(expected) == len(compiled) and reference == value["standby"]["reference_c"]
                        and _matches(standby, dict(expected)[reference])
                        and all(a == b and _matches(c, d)
                                for (a, c), (b, d) in zip(compiled, expected))):
                    for field in ("reference_c", "samples"):
                        evidence[f"{prefix}.standby.{field}"] = f"{binding} | {standby:.12g} W/instance at {reference} C"
    return evidence


def bind_complete_requirements(graph, evidence, allowed):
    """Attach evidence to existing frozen inputs only when it completes their branch."""
    for index, requirement in enumerate(graph.requirements):
        if not requirement.consumer.startswith("dram_energy."):
            continue
        alternatives = []
        for branch in requirement.alternatives:
            replacement = replace(branch, inputs=tuple(
                replace(item, state="satisfied", provider="installed DRAM circuit", detail=evidence[item.path])
                if item.state == "missing" and item.path in allowed and item.path in evidence else item
                for item in branch.inputs
            ))
            alternatives.append(replacement if replacement.complete else branch)
        graph.requirements[index] = replace(requirement, alternatives=tuple(alternatives))
