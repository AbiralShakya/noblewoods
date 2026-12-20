"""Reduce installed-supply captures of complete DRAM row cycles and standby.

This reducer preserves data polarity and command size. The physical capture
must include supply conversion and any shared command circuitry at the declared
boundary. A subarray or an internal bias supply needs its own diagnostic output.
"""

from collections.abc import Mapping
from re import fullmatch

from .dram_characterize import characterize


_BOUNDARY = "installed_dram_array"
_POLARITIES = ("low", "high")
_REFRESH_MODES = ("all_bank", "per_bank")
_IDENTITY_FIELDS = ("geometry_sha256", "netlist_sha256", "model_manifest_sha256")


def _installed_trace(capture, rails, temperature, circuit, event):
    # The active/ref pair comes from one run setup. The evidence manifest
    # binds that setup to the routed circuit, deck and node waveforms.
    if capture["boundary"] != _BOUNDARY or capture["rails_v"] != rails:
        raise ValueError("capture must cover the exact installed array supplies")
    if capture["temperature_c"] != temperature or capture["circuit"] != circuit:
        raise ValueError("capture circuit and temperature must match the array")
    if capture.get("unit") != event or ("active" in capture) != (event is not None):
        raise ValueError("capture must use the declared event and trace kind")
    return characterize(capture)


def _polarity_traces(captures, rails, temperature, circuit, event):
    if captures.keys() != set(_POLARITIES):
        raise ValueError("exactly low and high polarity captures are required")
    result = {}
    for polarity in _POLARITIES:
        capture = captures[polarity]
        if capture["polarity"] != polarity:
            raise ValueError("capture polarity must match its label")
        result[polarity] = _installed_trace(capture, rails, temperature, circuit, event)
    return result


def _positive_count(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def characterize_array(capture):
    """Return measured per-event rail charge and refresh-free installed current.

    The inputs share one extracted circuit and one temperature. Each command
    capture represents complete events, with a duration-matched precharged
    reference of the same polarity. Standby captures represent refresh-free
    installed traces and already include the whole installed array population.
    Refresh uses the addressed command domain for its bank count. Both
    polarities declare the same command shape and SHA256 of the ordered
    physical bank and row targets for every command in the capture window.
    Repeat at each measured temperature. Keep placement, timing, retention
    and the physical association of traces with the deck in the evidence
    manifest. These calculations alone do not establish those properties.
    """
    rails = capture["installed_rails_v"]
    temperature = capture["temperature_c"]
    circuit = capture["circuit"]
    if not isinstance(circuit, Mapping) or circuit.keys() != set(_IDENTITY_FIELDS) or any(
        not isinstance(digest, str) or not fullmatch("[0-9a-f]{64}", digest) for digest in circuit.values()
    ):
        raise ValueError("expected geometry, extracted netlist and model manifest SHA256s")

    installed_banks = _positive_count(capture["installed_banks"], "installed_banks")
    rows_per_bank = _positive_count(capture["rows_per_bank"], "rows_per_bank")
    page_bits = _positive_count(capture["page_bits"], "page_bits")
    act_pre = _polarity_traces(capture["act_pre"], rails, temperature, circuit, "act_pre")
    standby = _polarity_traces(capture["standby"], rails, temperature, circuit, None)
    refresh = {}
    modes = capture["refresh"]
    if not modes or modes.keys() - set(_REFRESH_MODES):
        raise ValueError("declare a measured all_bank or per_bank refresh mode")
    for mode, command in modes.items():
        banks = _positive_count(command["banks_per_command"], "banks_per_command")
        rows = _positive_count(command["rows_per_bank"], "refresh rows_per_bank")
        expected_banks = installed_banks if mode == "all_bank" else 1
        if rows > rows_per_bank or banks != expected_banks:
            raise ValueError("refresh targets must match the installed bank and row organization")
        targets = command.get("target_sequence_sha256")
        if not isinstance(targets, str) or not fullmatch("[0-9a-f]{64}", targets):
            raise ValueError("refresh requires a target sequence SHA256")
        captures = command["captures"]
        polarity = _polarity_traces(captures, rails, temperature, circuit, f"refresh_{mode}")
        for trace in captures.values():
            if (
                _positive_count(trace.get("banks_per_command"), "capture banks_per_command") != banks
                or _positive_count(trace.get("rows_per_bank"), "capture refresh rows_per_bank") != rows
                or trace.get("target_sequence_sha256") != targets
            ):
                raise ValueError("refresh capture targets must match the declared command")
        low, high = (polarity[label] for label in _POLARITIES)
        if (low["count"], low["duration_s"]) != (high["count"], high["duration_s"]):
            raise ValueError("refresh polarity captures must use matching command counts and windows")
        refresh[mode] = {
            "banks_per_command": banks,
            "rows_per_bank": rows,
            "target_sequence_sha256": targets,
            "polarity": polarity,
        }

    return {
        "circuit": dict(circuit),
        "installed_rails_v": dict(rails),
        "temperature_c": temperature,
        "installed_banks": installed_banks,
        "rows_per_bank": rows_per_bank,
        "page_bits": page_bits,
        "act_pre": act_pre,
        "refresh": refresh,
        "standby_current_ma": {
            polarity: {rail: 1e3 * amps for rail, amps in receipt["reference_mean_current_a"].items()}
            for polarity, receipt in standby.items()
        },
        "standby": standby,
    }
