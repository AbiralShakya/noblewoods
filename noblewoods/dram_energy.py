"""DRAM array rail energy from declared charge paths and command geometry."""

from functools import lru_cache
from bisect import bisect_left
from math import fsum, inf, isclose, nextafter

from noblewoods.rate_schema import _ABSOLUTE_ZERO_C, _number, _shape, mapping
from noblewoods.spec import load_yaml
from noblewoods.presets import HW_DIR

_BITS_PER_BYTE = 8
_FF_VOLTS_SQUARED_TO_PJ = 1e-3
_PJ_PER_NS_TO_W = 1e-3
_MA_TO_A = 1e-3


def _characterization_route(row, attachment, route, path):
    identity = _shape(row["attachment"], f"{path}.attachment", tuple(attachment))
    if route is None or identity != attachment:
        raise ValueError(f"{path}.attachment: characterize the installed host, stack, route and lane rate")
    rc_path = f"{path}.route_rc"
    installed_rc = {"resistance_ohm": (route.get("passive_rc") or {}).get("resistance_ohm"),
                    "c_ground_ff": route.get("c_ground_ff"),
                    "c_coupling_ff": route.get("c_coupling_ff")}
    captured_rc = _shape(row["route_rc"], rc_path, tuple(installed_rc))
    for field, installed in installed_rc.items():
        _number(captured_rc[field], f"{rc_path}.{field}", positive=field != "c_coupling_ff")
        # Allow roundoff when the deck splits the lane total among route sections.
        if installed is None or not isclose(captured_rc[field], installed, rel_tol=1e-12):
            raise ValueError(f"{rc_path}.{field}: characterize the installed routed-lane parasitic")


def dq_transition_characterization(value, attachment, route, path):
    """Bind scoped DQ work to a matching attachment and preserve the measured conditions."""
    row = _shape(value, path, ("attachment", "route_rc", "temperature_c", "io_v", "core_v", "activity",
                              "pattern", "active_bits", "read", "write"))
    _characterization_route(row, attachment, route, path)
    for field in ("io_v", "core_v", "activity", "active_bits"):
        _number(row[field], f"{path}.{field}", positive=True, integer=field == "active_bits")
    _number(row["temperature_c"], f"{path}.temperature_c")
    if row["activity"] > 1 or row["temperature_c"] <= _ABSOLUTE_ZERO_C:
        raise ValueError(f"{path}: expected activity up to one and temperature above absolute zero")
    if not isinstance(row["pattern"], str) or not row["pattern"].strip():
        raise ValueError(f"{path}.pattern: describe the measured burst, aggressors and load")
    result = dict(row)
    for direction in ("read", "write"):
        direction_path = f"{path}.{direction}"
        case = _shape(row[direction], direction_path, ("endpoint_pj_per_active_bit", "package_pj_per_active_bit",
                                                       "source"))
        endpoint, package = case["endpoint_pj_per_active_bit"], case["package_pj_per_active_bit"]
        _number(endpoint, f"{direction_path}.endpoint_pj_per_active_bit", positive=True)
        _number(package, f"{direction_path}.package_pj_per_active_bit", positive=True)
        if not isinstance(case["source"], str) or not case["source"].strip():
            raise ValueError(f"{direction_path}.source: give the directional measurement provenance")
        result[direction] = {**case, "total_pj_per_active_bit": endpoint + package}
    return result


def clocked_hbm_characterization(value, attachment, route, path):
    """Bind clocked coupon observations to the installed route for reporting."""
    row = _shape(value, path, ("attachment", "route_rc", "temperature_c", "io_v", "core_v", "scope"),
                 ("read", "write", "energy_model"))
    _characterization_route(row, attachment, route, path)
    for field in ("io_v", "core_v"):
        _number(row[field], f"{path}.{field}", positive=True)
    _number(row["temperature_c"], f"{path}.temperature_c")
    if row["temperature_c"] <= _ABSOLUTE_ZERO_C or not isinstance(row["scope"], str) or not row["scope"].strip():
        raise ValueError(f"{path}: give a physical temperature and describe the capture scope")

    signal_groups = ("dq", "dbi_dmi", "ca")
    directions = ("read", "write")
    if not any(direction in row for direction in directions):
        raise ValueError(f"{path}: give at least one measured direction")
    result = dict(row)
    for direction in directions:
        if direction not in row:
            continue
        case_path = f"{path}.{direction}"
        case = _shape(row[direction], case_path,
                      ("source", "valid_latch_samples", "work_window_start_ui", "work_window_end_ui", "rail_work_pj"),
                      ("source_phase_ui", "receiving_bump_aperture", "dq_transitions"))
        if not isinstance(case["source"], str) or not case["source"].strip():
            raise ValueError(f"{case_path}.source: give the directional capture provenance")
        for field in ("work_window_start_ui", "work_window_end_ui", "source_phase_ui"):
            if field in case:
                _number(case[field], f"{case_path}.{field}")
        if not 0 <= case["work_window_start_ui"] < case["work_window_end_ui"]:
            raise ValueError(f"{case_path}: give an increasing, nonnegative rail integration window")
        sample_path = f"{case_path}.valid_latch_samples"
        for group, count in _shape(case["valid_latch_samples"], sample_path, signal_groups).items():
            _number(count, f"{sample_path}.{group}", positive=True, integer=True)
        rail_path = f"{case_path}.rail_work_pj"
        rail_work = _shape(case["rail_work_pj"], rail_path, ("dq", "dbi", "ca", "strobe", "ck"),
                           ("read_wdqs",) if direction == "read" else ())
        for group, work in rail_work.items():
            work_path = f"{rail_path}.{group}"
            for field, amount in _shape(work, work_path, ("active_minus_clock", "clock_minus_held")).items():
                _number(amount, f"{work_path}.{field}")
        if "receiving_bump_aperture" in case:
            aperture_path = f"{case_path}.receiving_bump_aperture"
            for group, observation in _shape(case["receiving_bump_aperture"], aperture_path, signal_groups).items():
                group_path = f"{aperture_path}.{group}"
                for field, amount in _shape(observation, group_path, ("mask_pass_samples", "minimum_bounded_setup_ps",
                                                                     "minimum_bounded_hold_ps",
                                                                     "minimum_bounded_pulse_ps")).items():
                    _number(amount, f"{group_path}.{field}", positive=True, integer=field == "mask_pass_samples")
        result[direction] = case
        if "dq_transitions" in case:
            transitions = case["dq_transitions"]
            _number(transitions, f"{case_path}.dq_transitions", integer=True)
            bits = case["valid_latch_samples"]["dq"]
            if not 0 <= transitions <= bits:
                raise ValueError(f"{case_path}.dq_transitions: expected zero to one transition per sampled DQ bit")
            aperture = case.get("receiving_bump_aperture", {})
            if any(aperture.get(group, {}).get("mask_pass_samples") != count
                   for group, count in case["valid_latch_samples"].items()):
                raise ValueError(f"{case_path}: per-bit work requires receiving bump mask checks for every latch sample")
            if direction == "read" and "read_wdqs" not in rail_work:
                raise ValueError(f"{rail_path}: per-bit read work requires the forward WDQS contribution")
            # The differences share a clock-only reference. Their sum measures the
            # additional loaded work above held for each independently metered group.
            per_group = {group: fsum(work.values()) / bits for group, work in rail_work.items()}
            result[direction] = {**case, "dq_transition_fraction": transitions / bits,
                                 "coupon_work_pj_per_delivered_dq_bit": {
                                     "active_minus_held_by_group": per_group,
                                     "active_minus_held_total": fsum(per_group.values()),
                                 }}
    return result


def clocked_hbm_dq_energy(capture, timing, path):
    """Normalize qualified nominal coupon work to the installed HBM3 DQ payload."""
    if capture["energy_model"] != "nominal_hbm3_burst":
        raise ValueError(f"{path}.energy_model: expected nominal_hbm3_burst")
    organization = timing["organization"]
    dq_width = organization["bits_per_pseudochannel"] * organization["pseudochannels_per_channel"]
    if timing["technology"] != "hbm3" or dq_width != 64:
        raise ValueError(f"{path}.energy_model: requires a JESD238A 64-DQ channel")

    # JESD238A Table 1. The single-ended groups have three coupon pins.
    # Each differential group meters a complete pair with its switched neighbor.
    # Keep that measured loading and work together when allocating it per pair.
    copies = {"dq": dq_width / 3, "dbi": (dq_width // 8) / 3, "ca": (10 + 8) / 3,
              "strobe": dq_width // 32, "read_wdqs": dq_width // 32, "ck": 1}
    result = {}
    for direction in ("read", "write"):
        case = capture.get(direction, {})
        if (case.get("valid_latch_samples") != {"dq": 24, "dbi_dmi": 24, "ca": 21}
                or case.get("dq_transitions") != 15 or case.get("source_phase_ui") != 0.28
                or (case.get("work_window_start_ui"), case.get("work_window_end_ui")) != (0.5, 23)):
            raise ValueError(f"{path}.{direction}: nominal pricing requires the qualified eight-UI burst capture")
        bits_per_pin = case["valid_latch_samples"]["dq"] // 3
        useful_bits = bits_per_pin * dq_width
        work = {group: {term: amount * copies[group] / useful_bits for term, amount in measured.items()}
                for group, measured in case["rail_work_pj"].items()}
        dq_switching = work["dq"]["active_minus_clock"]
        fixed = fsum(amount for group, terms in work.items() for term, amount in terms.items()
                     if (group, term) != ("dq", "active_minus_clock"))
        if fixed <= 0 or dq_switching <= 0:
            raise ValueError(f"{path}.{direction}: nominal pricing requires positive clock/sideband and DQ work")
        # The evaluator expresses binary transition activity as half as many rises.
        # Apply this conversion to the measured transition count so the default
        # coefficient reproduces the finite burst, including its initial edges.
        rise_fraction = case["dq_transition_fraction"] / 2
        result[direction] = {"fixed_pj_per_bit": fixed, "rise_fraction": rise_fraction,
                             "pj_per_rise": dq_switching / rise_fraction,
                             "nominal_pj_per_useful_bit": fsum((fixed, dq_switching)),
                             "nominal_work_pj_per_useful_bit_by_group": work,
                             "coupon_groups_per_channel": {group: copies[group] for group in work},
                             "useful_bits_per_channel_burst": useful_bits, "source": case["source"]}
    return result


@lru_cache
def rail_profiles():
    return load_yaml(HW_DIR.parent / "memory" / "dram_rails.yaml")


def _capacitance_group(value, path, required, rails):
    loads = _shape(value, path, required)
    return {name: _loads(load, f"{path}.{name}", rails) for name, load in loads.items()}


def _loads(value, path, rails):
    if not isinstance(value, list):
        return [_load(value, path, rails)]
    if not value:
        raise ValueError(f"{path}: expected one or more rail loads")
    return [_load(load, f"{path}[{index}]", rails) for index, load in enumerate(value)]


def _load(value, path, rails):
    row = _shape(value, path, ("rail", "capacitance_ff", "charge_swing_v"), ("additional_charge_fc",))
    _rail_swing(row, path, rails)
    _number(row["capacitance_ff"], f"{path}.capacitance_ff", positive=True)
    if "additional_charge_fc" in row:
        charge = row["additional_charge_fc"]
        _number(charge, f"{path}.additional_charge_fc")
        if charge < 0:
            raise ValueError(f"{path}.additional_charge_fc: expected nonnegative charge")
    return dict(row)


def _rail_swing(row, path, rails):
    if not isinstance(row["rail"], str) or row["rail"] not in rails:
        raise ValueError(f"{path}.rail: choose a declared supply rail")
    _number(row["charge_swing_v"], f"{path}.charge_swing_v", positive=True)
    if row["charge_swing_v"] > rails[row["rail"]]:
        raise ValueError(f"{path}.charge_swing_v: charge swing exceeds the selected supply")


def _dq(value, path, rails):
    row = _shape(value, path, ("endpoint_per_bit", "rise_fraction", "termination"),
                 ("channel_per_rise", "route_per_rise"))
    if ("channel_per_rise" in row) == ("route_per_rise" in row):
        raise ValueError(f"{path}: choose channel_per_rise or the installed route_per_rise")
    fraction = row["rise_fraction"]
    _number(fraction, f"{path}.rise_fraction")
    if not 0 <= fraction <= 1:
        raise ValueError(f"{path}.rise_fraction: expected a fraction in [0, 1]")
    termination = row["termination"]
    if termination is None or termination == "disabled":
        termination = None
    else:
        tpath = f"{path}.termination"
        termination = _shape(termination, tpath, ("rail", "resistance_ohm", "drop_v", "conducting_fraction"))
        rail = termination["rail"]
        if not isinstance(rail, str) or rail not in rails:
            raise ValueError(f"{tpath}.rail: choose a declared supply rail")
        for field in ("resistance_ohm", "drop_v", "conducting_fraction"):
            _number(termination[field], f"{tpath}.{field}", positive=True)
        if termination["drop_v"] > rails[rail] or termination["conducting_fraction"] > 1:
            raise ValueError(f"{tpath}: drop and conducting time must lie within the supply and bit interval")
    parsed = {**row, "termination": termination,
              "endpoint_per_bit": _loads(row["endpoint_per_bit"], f"{path}.endpoint_per_bit", rails)}
    if "channel_per_rise" in row:
        parsed["channel_per_rise"] = _loads(row["channel_per_rise"], f"{path}.channel_per_rise", rails)
    else:
        route_path = f"{path}.route_per_rise"
        route = _shape(row["route_per_rise"], route_path, ("rail", "charge_swing_v", "miller"))
        _rail_swing(route, route_path, rails)
        miller = route["miller"]
        _number(miller, f"{route_path}.miller")
        if not 0 <= miller <= 2:
            raise ValueError(f"{route_path}.miller: expected a coupling factor in [0, 2]")
    return parsed


def _circuit(value, path, profile, timing):
    row = _shape(value, path, (), ("rails_v", "act_pre", "read", "write", "refresh", "standby", "dq"))
    rails = mapping(row.get("rails_v", profile.get("rails_v", {})), f"{path}.rails_v")
    for name, volts in rails.items():
        _number(volts, f"{path}.rails_v.{name}", positive=True)
    nominal = profile.get("rails_v", {})
    if nominal and rails != nominal:
        raise ValueError(f"{path}.rails_v: use the selected JEDEC reference rails")
    if required := profile.get("required_rails"):
        _shape(rails, f"{path}.rails_v", required)
    if options := profile.get("rail_options_v"):
        if rails not in options:
            raise ValueError(f"{path}.rails_v: choose a JEDEC operating voltage option")
    if not rails:
        raise ValueError(f"{path}.rails_v: declare the voltages of the implemented supply rails")
    parsed = {"rails_v": dict(rails)}
    for direction in ("read", "write"):
        if direction in row:
            parsed[direction] = _capacitance_group(row[direction], f"{path}.{direction}",
                                                  ("data_per_dq_bit", "peripheral_per_burst"), rails)
    if "dq" in row:
        dq = _shape(row["dq"], f"{path}.dq", ("read", "write"))
        parsed["dq"] = {direction: _dq(value, f"{path}.dq.{direction}", rails)
                        for direction, value in dq.items()}
    row_loads = ("cell_per_bit", "bitline_per_bit", "wordline_per_page", "peripheral_per_page")
    if "act_pre" in row:
        parsed["act_pre"] = _capacitance_group(row["act_pre"], f"{path}.act_pre", row_loads, rails)
    if "standby" in row:
        parsed["standby"] = _standby(row["standby"], f"{path}.standby", rails)
    if "refresh" in row:
        refresh = mapping(row["refresh"], f"{path}.refresh")
        parsed["refresh"] = {}
        for mode, value in refresh.items():
            mode_path = f"{path}.refresh.{mode}"
            if mode not in ("all_bank", "per_bank", "array_rows"):
                raise ValueError(f"{mode_path}: choose all_bank, per_bank or array_rows")
            record = _shape(value, mode_path, ("rows_per_bank", "peripheral_per_command", *row_loads),
                            ("banks_per_command",) if mode == "per_bank" else ())
            rows = record["rows_per_bank"]
            _number(rows, f"{mode_path}.rows_per_bank", positive=True, integer=True)
            org = timing["organization"]
            if rows > org.get("modeled_rows_per_bank_from_capacity", rows):
                raise ValueError(f"{mode_path}.rows_per_bank: exceeds installed rows per bank")
            banks = org["banks_per_pseudochannel"]
            if mode == "per_bank" and "banks_per_command" not in record:
                raise ValueError(f"{mode_path}.banks_per_command: declare the banks reached by one command")
            targets = record["banks_per_command"] if mode == "per_bank" else banks
            _number(targets, f"{mode_path}.banks_per_command", positive=True, integer=True)
            if banks % targets:
                raise ValueError(f"{mode_path}.banks_per_command: must evenly cover the banks in a pseudochannel")
            parsed["refresh"][mode] = _capacitance_group(
                {key: record[key] for key in (*row_loads, "peripheral_per_command")}, mode_path,
                (*row_loads, "peripheral_per_command"), rails)
            parsed["refresh"][mode].update(rows_per_bank=rows, banks_per_command=targets)
    return parsed


def _standby(value, path, rails):
    row = _shape(value, path, ("reference_c", "samples"))
    _number(row["reference_c"], f"{path}.reference_c")
    if not isinstance(row["samples"], list) or not row["samples"]:
        raise ValueError(f"{path}.samples: expected a nonempty sequence of characterized points")
    powers = {}
    for index, point in enumerate(row["samples"]):
        point_path = f"{path}.samples[{index}]"
        point = _shape(point, point_path, ("temperature_c", "current_ma"))
        temperature = point["temperature_c"]
        _number(temperature, f"{point_path}.temperature_c")
        if temperature <= _ABSOLUTE_ZERO_C or temperature in powers:
            raise ValueError(f"{point_path}.temperature_c: expected a distinct temperature above absolute zero")
        currents = _shape(point["current_ma"], f"{point_path}.current_ma", rails)
        for rail, current in currents.items():
            _number(current, f"{point_path}.current_ma.{rail}")
            if current < 0:
                raise ValueError(f"{point_path}.current_ma.{rail}: expected nonnegative current")
        powers[temperature] = sum(rails[rail] * current for rail, current in currents.items()) * _MA_TO_A
    if row["reference_c"] not in powers:
        raise ValueError(f"{path}.reference_c: must name a characterized point")
    return {"reference_c": row["reference_c"], "power_by_temperature_c": sorted(powers.items())}


def standby_power(record, temperature_c):
    """Evaluate standby within the characterized or datasheet temperature range."""
    if "envelope_w" in record:
        lower_c, upper_c = record["temperature_range_c"]
        return record["envelope_w"] if lower_c <= temperature_c <= upper_c else None
    samples = record["power_by_temperature_c"]
    index = bisect_left(samples, temperature_c, key=lambda point: point[0])
    if index < len(samples) and samples[index][0] == temperature_c:
        return samples[index][1]
    if not 0 < index < len(samples):
        return None
    lower_c, lower_w = samples[index - 1]
    upper_c, upper_w = samples[index]
    return lower_w + (upper_w - lower_w) * (temperature_c - lower_c) / (upper_c - lower_c)


def _load_energy(loads, rails):
    # Vrail times transferred charge. Charge swing is scoped to charging
    # transitions on this rail over the stated event.
    return _FF_VOLTS_SQUARED_TO_PJ * sum(
        rails[load["rail"]] * (load["capacitance_ff"] * load["charge_swing_v"]
                               + (load.get("additional_charge_fc") or float()))
        for load in loads)


def dq_energy(model, route, label):
    """Price a DQ boundary with the selected rail and installed channel capacitance."""
    rails, dq, bit_ns = model
    result = {}
    for direction, row in dq.items():
        fixed = _load_energy(row["endpoint_per_bit"], rails)
        if terminated := row["termination"]:
            # Ohm's law gives rail current. W ns is nJ.
            fixed += (rails[terminated["rail"]] * terminated["drop_v"] / terminated["resistance_ohm"]
                      * terminated["conducting_fraction"] * bit_ns / _PJ_PER_NS_TO_W)
        if selected := row.get("route_per_rise"):
            if not route or route["c_ground_ff"] is None or route["c_coupling_ff"] is None:
                raise ValueError(f"{label}.dq.{direction}.route_per_rise: the attachment needs resolved channel capacitance")
            capacitance = route["c_ground_ff"] + selected["miller"] * route["c_coupling_ff"]
            channel = [{"rail": selected["rail"], "charge_swing_v": selected["charge_swing_v"],
                        "capacitance_ff": capacitance}]
        else:
            channel = row["channel_per_rise"]
        result[direction] = {"fixed_pj_per_bit": fixed, "rise_fraction": row["rise_fraction"],
                             "pj_per_rise": _load_energy(channel, rails)}
    return result


def _page_energy(loads, rails, bits):
    per_bit = _load_energy(loads["cell_per_bit"], rails) + _load_energy(loads["bitline_per_bit"], rails)
    return bits * per_bit + sum(_load_energy(loads[term], rails)
                               for term in ("wordline_per_page", "peripheral_per_page"))


def refresh_power(timing, energy_by_mode):
    """Average refresh rail power per logical instance, independent of row opens."""
    mode = timing["refresh_mode"]
    if mode not in energy_by_mode:
        return None
    record = energy_by_mode[mode]
    org = timing["organization"]
    intervals = timing["timings_ns"]
    targets = record["banks_per_command"]
    bank_interval = intervals["tREFI"]
    command_interval = intervals["tREFI_bank_command"] if mode == "per_bank" else bank_interval
    # The command schedule and electrical targeting must describe the same
    # complete rotation. A per-bank schedule can refresh several banks at once.
    multiplier = timing["refresh_rate_multiplier"]
    if mode == "per_bank" and "jesd238a_commands" in timing:
        from noblewoods.dram_timing import hbm3_refpb_rotation

        if targets != 1:
            raise ValueError("JESD238A REFpb refreshes one bank per command in each pseudochannel")
        command_interval = hbm3_refpb_rotation(timing, intervals, multiplier).command_interval_ns
    else:
        if command_interval * org["banks_per_pseudochannel"] / targets > nextafter(bank_interval, inf):
            raise ValueError("DRAM refresh banks_per_command and tREFI_bank_command miss the bank's tREFI deadline")
        command_interval /= multiplier
    command_rate = org["pseudochannels_per_instance"] / command_interval
    return command_rate * record["command_energy_pj"] * _PJ_PER_NS_TO_W


def core_energy(technology, timing, *, core_parallelism, name, assertions, array_reference=None):
    """Compile incremental array terms and separate periodic and standby rail power."""
    scope = f"memory.{name}"
    path = f"{scope}.dram_circuit"
    profile = rail_profiles().get(technology, {})
    circuit = None
    if assertions:
        circuit = assertions.compiled_value(
            path, scope=scope, field=path, parse=lambda value, label: _circuit(value, label, profile, timing))
    from noblewoods.dram_published_energy import estimated_energy, published_energy, references

    # An explicitly empty circuit requests unknowns. Otherwise fill each omitted term independently.
    defaults = circuit is None or bool(circuit.keys() - {"rails_v"})
    circuit = circuit or {}
    published = estimated_energy(technology, timing) if defaults else {}
    if defaults:
        published.update(published_energy(technology, array_reference, timing, core_parallelism))
    for suffix, field in (("read", "read_pj_per_dq_bit"), ("write", "write_pj_per_dq_bit"),
                          ("act_pre", "activation_precharge_pj_per_page"), ("standby", "standby_w_per_instance"),
                          ("refresh", "refresh_w_per_instance")):
        if suffix in circuit:
            published.pop(field, None)
    reference = next(iter(published.values()), {})
    estimated = any(q.get("basis") == "estimate" for q in published.values())
    nominal = timing.get("temperature", {}).get("nominal_refresh_w")
    override = nominal is not None and published.get("refresh_w_per_instance", {}).get("basis") == "estimate"
    if override:
        published.pop("refresh_w_per_instance")
    rails = circuit.get("rails_v", reference.get("rails_v", profile.get("rails_v", {})))
    org = timing["organization"]
    page_bits = org["page_bytes"] * _BITS_PER_BYTE
    burst_bits = org["burst_bytes"] * _BITS_PER_BYTE
    component_page_bits = page_bits / core_parallelism
    energy = {"energy_pj_per_bit": None, "io_included": False}
    missing = [] if rails else [f"{path}.rails_v"]
    for direction, field in (("read", "energy_pj_per_bit"), ("write", "write_energy_pj_per_bit")):
        if item := published.get(f"{direction}_pj_per_dq_bit"):
            energy[field] = item["value"]
        elif loads := circuit.get(direction):
            energy[field] = (_load_energy(loads["data_per_dq_bit"], rails)
                             + core_parallelism * _load_energy(loads["peripheral_per_burst"], rails) / burst_bits)
        else:
            missing.append(f"{path}.{direction}")
    if item := published.get("activation_precharge_pj_per_page"):
        energy.update(activation_page_bytes=org["page_bytes"], activation_energy_pj_per_page=item["value"])
    elif loads := circuit.get("act_pre"):
        energy.update(activation_page_bytes=org["page_bytes"],
                      activation_energy_pj_per_page=core_parallelism * _page_energy(loads, rails, component_page_bits))
    else:
        missing.append(f"{path}.act_pre")
    refresh = {}
    for mode, loads in circuit.get("refresh", {}).items():
        rows, banks = loads["rows_per_bank"], loads["banks_per_command"]
        row_pj = _page_energy(loads, rails, component_page_bits)
        command_pj = _load_energy(loads["peripheral_per_command"], rails)
        refresh[mode] = {"rows_per_bank": rows, "banks_per_command": banks,
                         "command_energy_pj": core_parallelism * (rows * banks * row_pj + command_pj)}
    if item := published.get("refresh_w_per_instance"):
        refresh[timing["refresh_mode"]] = item.pop("command")
        from noblewoods.dram_temperature import protocol_for

        if protocol_for(technology) == "lpddr5" and timing["refresh_mode"] == "per_bank":
            command = refresh["per_bank"]
            banks = org["banks_per_pseudochannel"]
            refresh["all_bank"] = dict(command, banks_per_command=banks,
                                       command_energy_pj=command["command_energy_pj"] * banks / command["banks_per_command"])
    refresh_w = nominal / timing["instances"] if override else refresh_power(timing, refresh)
    if item := published.get("refresh_w_per_instance"):
        item["value"] = refresh_w
    if refresh_w is None:
        missing.append(f"{path}.refresh.{timing['refresh_mode']}")
    standby = circuit.get("standby")
    standby_w = standby_power(standby, standby["reference_c"]) if standby else None
    if item := published.get("standby_w_per_instance"):
        standby_w = item["value"]
        if limits := item.get("temperature_range_c"):
            standby = {"reference_c": limits[0], "temperature_range_c": limits, "envelope_w": standby_w}
    if standby_w is None:
        missing.append(f"{path}.standby")
    if refresh_w is not None and standby_w is not None:
        energy["leakage_w"] = refresh_w + standby_w
    dq = circuit.get("dq")
    dq_model = (rails, dq, timing["burst_ns"] / (burst_bits / org["bits_per_pseudochannel"])) if dq else None
    if dq_model is None:
        missing.append(f"{path}.dq")
    fields = {
        "read_pj_per_dq_bit": "read", "write_pj_per_dq_bit": "write",
        "activation_precharge_pj_per_page": "act_pre", "refresh_w_per_instance": "refresh",
        "standby_w_per_instance": "standby",
    }
    quantities = {}
    for field, suffix in fields.items():
        if field in published:
            quantities[field] = published[field]
        elif any(entry == f"{path}.{suffix}" or entry.startswith(f"{path}.{suffix}.") for entry in missing):
            quantities[field] = {"status": "unfilled", "label": "unfilled (no applicable published array value)",
                                 "value": None}
        else:
            quantities[field] = {"status": "asserted", "label": "asserted"}
    evidence = {"published_current_reference": references()["hbm3_folded_banks"]} if technology == "hbm3" else {}
    return energy, {
        **evidence,
        "quantities": quantities,
        "scope": "Device array rails and the separately charged DQ attachment.",
        "status": ("partial estimated defaults" if missing else "estimated defaults") if estimated else (
            "partial published defaults" if missing else "published defaults") if published else (
            "unresolved" if missing else "asserted circuit inputs"),
        "missing": missing,
        "rails_v": rails,
        "rails_source": reference.get("document", profile.get("source")),
        "circuit_source": assertions.receipts[path]["source"] if circuit else None,
        "read_pj_per_dq_bit": energy.get("energy_pj_per_bit"),
        "write_pj_per_dq_bit": energy.get("write_energy_pj_per_bit"),
        "activation_precharge_pj_per_page": energy.get("activation_energy_pj_per_page"),
        "standby_w_per_instance": standby_w,
        "standby": standby,
        "refresh_w_per_instance": refresh_w,
        "refresh_mode": timing["refresh_mode"],
        "refresh_commands": refresh,
        "dq_model": dq_model,
        "devices_per_logical_bank": core_parallelism,
    }


def close_dq_gap(record, path):
    """Record that the attachment prices the DQ transfer the circuit left open."""
    if path in record["missing"]:
        record["missing"].remove(path)
    if not record["missing"]:
        complete = {"partial estimated defaults": "estimated defaults", "partial published defaults": "published defaults", "unresolved": "asserted circuit inputs"}
        record["status"] = complete.get(record["status"], record["status"])


def install_array_energy(technology, timing, *, core_parallelism, name, assertions, array_reference=None):
    """Bind compiled rail energy and idle data to the command-addressed device."""
    energy, detail = core_energy(technology, timing, core_parallelism=core_parallelism,
                                 name=name, assertions=assertions, array_reference=array_reference)
    timing["array_energy_requires_act_pre"] = True
    if detail["quantities"]["refresh_w_per_instance"]["status"] == "default":
        timing["published_refresh_source"] = detail["quantities"]["refresh_w_per_instance"]["label"]
        timing["array_refresh_energy"] = detail["refresh_commands"]
        if "leakage_w" not in energy:
            timing["partial_array_refresh"] = True
    if "leakage_w" in energy:
        if "nominal_refresh_w" in timing.get("temperature", {}) and detail["refresh_commands"]:
            raise ValueError(f"memory.{name}: refresh power is already derived by dram_circuit")
        if detail["quantities"]["standby_w_per_instance"].get("basis") == "estimate":
            timing["estimated_array_standby_w_per_instance"] = detail["standby_w_per_instance"]
        if detail["refresh_commands"]:
            timing["array_refresh_energy"] = detail["refresh_commands"]
        energy["leakage_w"] *= timing["instances"]
        if detail["standby"] is not None and detail["refresh_commands"]:
            timing.update(array_refresh_energy=detail["refresh_commands"], array_standby=detail["standby"])
    return energy, detail


def partial_refresh_w(level):
    """Return the known refresh contribution when complete idle power is unavailable."""
    timing = level.dram_timing or level.dram_energy_timing or {}
    if not timing.get("partial_array_refresh"):
        return 0.0
    power = refresh_power(timing, timing["array_refresh_energy"])
    return timing["instances"] * power if power is not None else 0.0
