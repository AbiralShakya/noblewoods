"""Technology-backed pipeline and endpoint choices for physical fabric paths."""

from functools import lru_cache
from dataclasses import replace
from math import ceil, isclose, isfinite, log2

from vlsr.default_assumptions import assertable_quantity, use_default
from vlsr.dram_energy import rail_profiles
from vlsr.link_endpoint import propagation_velocity

from vlsr.evaluate import BITS_PER_BYTE, NS, PJ
from vlsr.dram_timing import dram_bandwidth
from vlsr.memory_interface import DFI_SOURCE, PhaseInterface
from vlsr.presets import HW_DIR
from vlsr.presets import tile_derivations as td
from vlsr.spec import load_yaml


_COLUMN_PHASE_CYCLES = 1
_BUDGET_FACTORS = (0.5, 2.0)


@lru_cache
def timing_profiles():
    return load_yaml(HW_DIR.parent / "fabric" / "path_timing.yaml")


@lru_cache
def controller_interfaces():
    return load_yaml(HW_DIR.parent / "fabric" / "controller_interfaces.yaml")


@lru_cache
def controller_characterization():
    return load_yaml(HW_DIR.parent / "fabric" / "controller_characterization.yaml")


def _controller_binding_gaps(dram, period, row):
    """Compare the installed device with the routed controller's input contract."""
    org = dram["organization"]
    rows = org.get("modeled_rows_per_bank_from_capacity")
    address_bits = None
    if rows:
        address_bits = (ceil(log2(rows)) + int(log2(org["banks_per_pseudochannel"]))
                        + int(log2(org["page_bytes"] / org["burst_bytes"])))
    geometry = row["geometry"]
    matches = {
        "technology": (dram["technology"], "lpddr5"),
        "refresh_mode": (dram["refresh_mode"], "all_bank"),
        "refresh_rate_multiplier": (dram["refresh_rate_multiplier"], 1),
        "controller_period_ns": (period, row["clock_ns"]),
        "address_bits": (address_bits, geometry["address_bits"]),
        "banks": (org["banks_per_pseudochannel"], geometry["banks"]),
        "bank_groups": (org["bank_groups"], geometry["bank_groups"]),
        "dq_bits": (org["bits_per_pseudochannel"], geometry["dq_bits"]),
        "data_bits": (org["burst_bytes"] * BITS_PER_BYTE, geometry["data_bits"]),
    }
    times = dram["timings_ns"]
    matches.update({f"timings_ns.{key}": (times.get(key), required)
                    for key, required in row["timing_ns"].items()})
    clock_fields = {"controller_period_ns", *(f"timings_ns.{key}" for key in row["timing_ns"])}
    return {
        key: {"installed": actual, "characterized": required}
        for key, (actual, required) in matches.items()
        if actual != required
        and not (key in clock_fields and actual is not None and isclose(actual, required))
    }


def characterized_controller(dram, corner, interface, *, installed):
    """Select an implemented logic boundary, including a declared circuit estimate for HBM."""
    technology = dram["technology"]
    org = dram["organization"]
    records = controller_characterization()
    period = interface["controller_period_ns"]
    hbm = technology.startswith("hbm")
    if hbm:
        row = records["hbm_ddr_logic"][corner]
        label = "DDR-class controller logic per HBM pseudo-channel"
    else:
        row = records["lpddr5_active_2ck"][corner]
        label = "Controller logic reservation per memory channel"
    geometry = row["geometry"]
    binding_gaps = {} if hbm else _controller_binding_gaps(dram, period, row)
    native = not hbm and not binding_gaps
    if native:
        label = "LiteDRAM LPDDR5 scheduler and native datapath"
    default_basis = None
    if hbm:
        default_basis = ("Design: reserve the routed LiteDRAM slice per HBM pseudochannel. Its multi-phase "
                         "multiplexer has one row chooser and one column chooser in DDR phase logic. "
                         "Native HBM arbiters, shared coordination, and refresh state can have different costs. "
                         "Ramulator independently constrains HBM command scheduling.")
    elif not native:
        default_basis = ("Design: reserve whole routed LPDDR5-sized slices to cover the channel banks and burst "
                         "width. The full slice reserves digital command, address and data logic even for a "
                         "single-bank parallel endpoint. Device timing retains its own organization. "
                         "Maintenance power uses an idle activity budget until the programmed timer is characterized.")
    stack = org["pseudochannels_per_instance"]
    replicas = dram["instances"] * stack
    slices = int(True) if hbm else max(ceil(org["banks_per_pseudochannel"] / geometry["banks"]),
                                      ceil(org["burst_bytes"] * BITS_PER_BYTE / geometry["data_bits"]))
    maintenance_scale = max(float(True), dram["refresh_rate_multiplier"]) if default_basis else float(True)
    circuit_period = max(row["min_period_ns"], period)
    if circuit_period != period:
        default_basis = (default_basis or row["source"]) + " The projected scheduler clock is limited by routed timing."
    standby = row["leakage_w"] + row["idle_dynamic_w"] * row["clock_ns"] / circuit_period * maintenance_scale
    activity = {key: value * slices for key, value in row["activity_pj_per_burst"].items()}
    detail = {"label": label, "slices_per_instance": stack * slices,
              "area_mm2_per_instance": stack * slices * row["area_mm2"],
              "leakage_w_per_instance": stack * slices * row["leakage_w"],
              "standby_w_per_instance": stack * slices * standby,
              "activity_pj_per_burst": activity,
              "characterized_banks_per_slice": row["geometry"]["banks"],
              "configured_banks_per_slice": org["banks_per_pseudochannel"],
              "routed_min_period_ns": row["min_period_ns"],
              "maintenance_activity_scale": maintenance_scale,
              "installed": installed,
              "scope": row["source"]}
    if binding_gaps:
        detail["characterization_mismatches"] = binding_gaps
    if default_basis:
        detail["default_basis"] = default_basis
    pipeline = {"request_cycles": row["request_cycles"], "response_cycles": row["response_cycles"],
                "source": f"{label}. {row['source']}",
                "qualification": "conditional" if native or hbm else "unresolved"}
    if circuit_period != period:
        pipeline["clock_ghz"] = 1 / circuit_period
    if native:
        pipeline["column_issue_cycles"] = row["column_issue_cycles"]
    elif hbm or not technology.startswith("lpddr"):
        pipeline["burst_port_bits"] = geometry["data_bits"] * slices
    from vlsr import node_scaling
    scaling = node_scaling.active()
    area_per_slice, leak_per_slice, idle_per_slice = row["area_mm2"], row["leakage_w"], standby - row["leakage_w"]
    if scaling is not None:
        # Predictive node: the routed 45 nm controller slice (logic and FIFOs) scaled by the logic rules,
        # leakage and clocked idle separately; its routed timing is kept (iso-clock).
        area_per_slice *= scaling.f("logic_area")
        leak_per_slice *= scaling.f("leakage")
        idle_per_slice *= scaling.f("logic_energy")
        activity = {key: value * scaling.f("logic_energy") for key, value in activity.items()}
        standby = leak_per_slice + idle_per_slice
        detail.update(area_mm2_per_instance=stack * slices * area_per_slice,
                      leakage_w_per_instance=stack * slices * leak_per_slice,
                      standby_w_per_instance=stack * slices * standby, activity_pj_per_burst=activity,
                      node_scaling=f"{scaling.node} nm PREDICTIVE: 45 nm controller slice scaled by "
                                   "vlsr.node_scaling logic rules")
    if installed:
        pipeline.update(area_mm2=replicas * slices * area_per_slice, standby_w=replicas * slices * standby,
                        activity_pj_per_burst=activity)
    return pipeline, detail


def controller_power(hw, level, detail, device, *, host_area_mm2=None, declared_device=None):
    """Report the scoped per-instance logic power at the device's read ceiling."""
    pipe = level.controller_pipeline or {}
    timing = level.dram_timing or declared_device
    instances = timing["instances"]
    if "area_mm2" in pipe:
        detail["area_mm2_per_instance"] = pipe["area_mm2"] / instances
    if host_area_mm2:
        detail["host_area_fraction_per_instance"] = detail["area_mm2_per_instance"] / host_area_mm2
    if "standby_w" in pipe:
        detail["standby_w_per_instance"] = pipe["standby_w"] / instances
    activity = pipe.get("activity_pj_per_burst", detail["activity_pj_per_burst"])
    detail["activity_pj_per_burst"] = activity
    nominal_rate = device["effective_per_instance_bytes_per_s"] if device else level.bandwidth_bytes_per_s / instances
    rate = nominal_rate / timing["organization"]["burst_bytes"]
    detail["sustained_read_w_per_instance"] = detail["standby_w_per_instance"] + activity["read"] * PJ * rate
    if basis := detail.get("default_basis"):
        rows = [{
            "name": "Controller logic resource budget", "status": "default assumption", "basis": basis,
            "sensitivity": _controller_trials(level, detail, timing, nominal_rate),
        }]
        if level.dram_timing and "burst_port_bits" in pipe:
            rows.append({"name": "Controller clock gear", "status": "default assumption", "basis": basis,
                         "sensitivity": _gear_trials(level, detail["routed_min_period_ns"])})
        detail["default_assumptions"] = rows
    if basis := timing.get("array_default_basis"):
        detail.setdefault("default_assumptions", []).append({
            "name": "Device array profile and bank organization", "status": "default assumption", "basis": basis,
            "sensitivity": _array_trials(hw, level),
        })


def _controller_trials(level, detail, timing, nominal_rate):
    """Isolate the circuit reservation, active energy and the installed delivery limit."""
    pipe = level.controller_pipeline
    points = []
    for factor in _BUDGET_FACTORS:
        variant = dict(pipe)
        if "burst_port_bits" in pipe:
            variant["burst_port_bits"] = max(int(True), round(pipe["burst_port_bits"] * factor))
        for field in ("column_issue_cycles", "command_issue_cycles"):
            if field in pipe:
                variant[field] = max(int(True), ceil(pipe[field] / factor))
        if level.dram_timing:
            forecast = dram_bandwidth(replace(level, controller_pipeline=variant))
            rate, binding = forecast["effective_per_instance_bytes_per_s"], forecast["binding"]
        else:
            rate = nominal_rate * min(float(True), factor)
            binding = "controller burst port" if rate < nominal_rate else "declared device rate"
        points.append({"factor": factor, "area_mm2_per_instance": detail["area_mm2_per_instance"] * factor,
                       "read_activity_pj_per_burst": detail["activity_pj_per_burst"]["read"] * factor,
                       "standby_w_per_instance": detail["standby_w_per_instance"] * factor,
                       "request_latency_ns": ceil(pipe["request_cycles"] * factor) / pipe["clock_ghz"],
                       "burst_port_bits": variant.get("burst_port_bits"),
                       "effective_read_bytes_per_s_per_instance": rate, "binding": binding})
    return points


def _gear_trials(level, min_period_ns):
    """Check a faster or slower gear against timing closure and the installed port."""
    pipe = level.controller_pipeline
    points = []
    for factor in _BUDGET_FACTORS:
        period = 1 / pipe["clock_ghz"] / factor
        point = {"parameter": "controller clock", "factor": factor, "clock_ghz": 1 / period}
        if period < min_period_ns:
            point["unavailable"] = f"Needs a {period:g} ns cycle, below the routed {min_period_ns:g} ns minimum."
        else:
            trial = replace(level, controller_pipeline={**pipe, "clock_ghz": 1 / period})
            forecast = dram_bandwidth(trial)
            point.update(effective_read_bytes_per_s_per_instance=forecast["effective_per_instance_bytes_per_s"],
                         binding=forecast["binding"])
        points.append(point)
    return points


def _array_trials(hw, level):
    """Move one default array coefficient family at a time with the controller held fixed."""
    from vlsr.mappers.base import LevelTraffic
    from vlsr.memory_completion import completion, memory_paths

    record = level.dram_timing
    org = record["organization"]
    access = {level.name: {"array read": LevelTraffic(read_bytes=org["burst_bytes"])}}
    points = []
    for factor in _BUDGET_FACTORS:
        groups = max(int(True), round(org["bank_groups"] * factor))
        alternatives = {
            "row timings": {**record, "timings_ns": {**record["timings_ns"], **{
                name: record["timings_ns"][name] * factor for name in ("tRCD_read", "tRCD_write", "tRC", "tRP", "tRAS")}}},
            "bank groups": {**record, "organization": {**org, "bank_groups": groups}},
        }
        for parameter, alternative in alternatives.items():
            trial = replace(level, dram_timing=alternative, initial_row_state="precharged")
            forecast = dram_bandwidth(trial, "random", row_bytes=org["burst_bytes"])
            priced = replace(hw, memory=[trial if tier.name == level.name else tier for tier in hw.memory])
            complete_s, (read,) = completion(memory_paths(priced, access), details=True)
            points.append({"parameter": parameter, "factor": factor,
                           "bank_groups": alternative["organization"]["bank_groups"],
                           "known_precharged_first_read_ns": read["first_beat_s"] / NS,
                           "known_precharged_read_completion_ns": complete_s / NS,
                           "effective_read_bytes_per_s_per_instance": forecast["effective_per_instance_bytes_per_s"],
                           "binding": forecast["binding"]})
    return points


def router_pipeline(corner, clock_ghz):
    record = timing_profiles()["router"]
    cycles = _cycles(record, "router.cycles", corner, record["cycles"][corner])
    return {"clock_ghz": clock_ghz, "cycles": cycles, "source": record["source"]}


def _cycles(record, group, field, value=None, *, minimum=1, disclose=True):
    if value is None:
        value = record[field]
    key = f"fabric.path_timing.{group}.{field}"
    if not disclose:
        return assertable_quantity(key, value, "cycles")[0]
    return use_default(key, value, "cycles", record["source"],
                       sensitivity=(max(minimum, value - 1), value + 1), conditional=True)


def dram_turnaround_cycles():
    return _cycles(timing_profiles()["dram_turnaround"], "dram_turnaround", "receiving_cycles")


def controller_pipeline(corner, command_clock_ghz, *, host_clock_ghz, device_links, dram, shared_clock=True,
                        characterized=False, disclose_crossing=True):
    """Place the controller at the device attachment on the owning die."""
    if not dram:
        pipeline = {"clock_ghz": command_clock_ghz, "request_cycles": 0, "response_cycles": 0,
                    "request_bytes": td.SRAM_WORD_BITS // 8, "memory_side_links": device_links,
                    "source": "The addressed, single-port OpenRAM SRAM performs command and capture at its macro interface."}
    else:
        record = timing_profiles()["controller"]
        request = response = None
        if not characterized:
            request = _cycles(record, "controller.request_cycles", corner, record["request_cycles"][corner])
            response = _cycles(record, "controller", "response_cycles")
        pipeline = {"clock_ghz": command_clock_ghz, "request_cycles": request, "response_cycles": response,
                    "request_bytes": record["command_flit_bits"] // 8,
                    "memory_side_links": device_links, "source": record["source"], "qualification": "unresolved"}
    if shared_clock and host_clock_ghz and host_clock_ghz > 0:
        crossing = timing_profiles()["clock_crossing"]
        cycles = _cycles(crossing, "clock_crossing.receiving_cycles", corner, crossing["receiving_cycles"][corner],
                         minimum=2, disclose=disclose_crossing)
        pipeline["clock_crossing"] = {"host_clock_ghz": host_clock_ghz,
                                      "receiving_cycles": cycles,
                                      "source": crossing["source"]}
    return pipeline


def timed_controller_pipeline(dram, corner, *, host_clock_ghz, device_links,
                              interface=None, installed=False, shared_clock=True):
    """Resolve the same controller whenever a memory declaration resolves timed bursts."""
    # Identified-device predictions retain the declared crossing on their numeric view.
    disclose_crossing = "device_record" not in dram or "command_minimum_ns" in dram
    pipe = controller_pipeline(corner, 1 / dram["clock_ns"], host_clock_ghz=host_clock_ghz,
                               device_links=device_links, dram=True, shared_clock=shared_clock, characterized=True,
                               disclose_crossing=disclose_crossing)
    if interface is None and not device_links:
        digital = {"latency_ns": float()}
        interface = device_phase_timing(digital, dram)
        if interface:
            pipe.update(phase_command_ns=digital["request_latency_ns"], phase_return_ns=digital["latency_ns"],
                        phase_write_ns=digital["write_latency_ns"])
            interface["scope"] += " This declaration leaves the independent analog endpoint and device route open."
    if not interface:
        # A synchronous parallel bus has an attachment/capture boundary rather
        # than DFI phases. Keep its circuit budget and the unresolved protocol.
        characterized, estimate = characterized_controller(
            dram, corner, {"controller_period_ns": dram["clock_ns"]}, installed=installed,
        )
        pipe.update(characterized)
        return pipe, None, estimate
    pipe.update(clock_ghz=1 / interface["controller_period_ns"], write_slot_cycles=_COLUMN_PHASE_CYCLES,
                phase_return_ns=interface["read_alignment_ns"], activate_framing_ns=interface["activate_framing_ns"])
    if pins := interface.get("hbm3_pins"):
        pipe.update(hbm3_read_pin_fields(pins))
    # The controller's single command port exists independently of whether the
    # installed device and refresh registers match the characterized run.
    profile = controller_interfaces()[dram["technology"]]
    if "command_issue_cycles" in profile:
        pipe["command_issue_cycles"] = profile["command_issue_cycles"]
        pipe["column_issue_cycles"] = profile["column_issue_cycles"]
    characterized, estimate = characterized_controller(dram, corner, interface, installed=installed)
    pipe.update(characterized)
    return pipe, interface, estimate


def complete_declared_controller(level, host_clock_ghz, *, device_route=False, attachment=None):
    """Populate a derived control path on a timed memory level with an abstract route."""
    if level.dram_timing is None or level.controller_pipeline is not None:
        return level, {}
    interface = (device_phase_timing(attachment, level.dram_timing, unresolved_analog=False, attached=device_route)
                 if attachment is not None else None)
    pipe, interface, estimate = timed_controller_pipeline(
        level.dram_timing, "compact", host_clock_ghz=host_clock_ghz,
        device_links=int(device_route), interface=interface,
    )
    if interface and device_route and level.dram_timing["technology"] in {"hbm2", "hbm2e", "hbm3", "hbm3e"}:
        pipe["device_command_phase"] = "unresolved"
        if estimate:
            budgets = timing_profiles()["controller"]
            circuit = controller_characterization()["hbm_ddr_logic"]["compact"]
            estimate["logic_stage_reference"] = {
                "request_cycles": budgets["request_cycles"]["compact"],
                "response_cycles": budgets["response_cycles"],
                "source": budgets["source"],
                "aggregate_first_request_to_ca_cycles": circuit["evidence"]["read-32"]["first_request_to_ca_cycles"],
                "aggregate_scope": circuit["source"],
                "scope": ("The routed read-32 event includes cold array scheduling and request ordering. "
                          "It supplies no isolated warm input or output stage measurement. "
                          "The unloaded logic budget follows the source decomposition."),
            }
        standard = controller_interfaces()[level.dram_timing["technology"]]["standard_reference"]
        if span := standard.get("activate_edge_span_ck"):
            pipe["activate_framing_ns"] = span * level.dram_timing["clock_ns"]
        pins = interface.get("hbm3_pins")
        interface = {
            "qualification": "unresolved",
            "device_ck_ns": interface["device_ck_ns"],
            "controller_ratio": interface["controller_ratio"],
            "standard_reference": standard,
            "scope": ("Continuous attachment transit and a controller-edge service budget. Pin-level ACT, RD and WR "
                      "phase alignment remains unresolved. Internal digital relationships follow the DFI 5.1 "
                      "terminology. DFI 6.0 is the first HBM-supporting specification (https://ddr-phy.org/)."),
        }
        if pins:
            interface["hbm3_pins"] = pins
    detail = {"controller_pipeline": pipe}
    if interface:
        detail["memory_interface"] = interface
    if estimate:
        detail["controller_characterization"] = estimate
    return replace(level, controller_pipeline=pipe), detail


def hbm3_read_pin_fields(pins):
    source = f"{pins['source']} {pins['references']['read']}"
    if installed := pins.get("installed_timing"):
        source += f" Installed WDQS alignment: {installed['evidence']['source']}"
    return {
        "read_pin_sample_ns": pins["read"]["sample_after_rl_ns"],
        "read_pin_source": source,
    }


def apply_hbm3_read_alignment(pins, installed):
    """Apply the characterized latest stack WDQS arrival to the read reference."""
    latest_ns = installed["evidence"]["stack_ns"]["wdqs_to_ck_max"]
    for field in ("valid_by_after_rl_ns", "sample_after_rl_ns"):
        pins["read"][field] += latest_ns
    pins["installed_timing"] = installed


def hbm3_pin_timing(dram, *, link_kind, lane_rate_gbps, wires_per_bit):
    """Budget one trained JESD238A operating point at the stack bumps."""
    if not isinstance(dram, dict) or dram.get("technology") != "hbm3":
        return None
    rate, ck_ns = dram.get("pin_rate_gbps"), dram.get("clock_ns")
    # Table 94 defines single-ended DQ at the bump plane. An upstream protocol
    # link has its own rate and timing reference even when it carries HBM traffic.
    if link_kind not in ("interposer_25d", "microbump_3d") or wires_per_bit != 1:
        return None
    if (type(rate) not in (int, float) or not 0 < rate < float("inf")
            or type(lane_rate_gbps) not in (int, float) or not isclose(lane_rate_gbps, rate)
            or type(ck_ns) not in (int, float) or not isclose(rate * ck_ns, 4)):
        return None
    profile = controller_interfaces()["hbm3"]["pin_timing"]
    ca = profile["a_word"]
    limits = next((bounds for bin_rate, bounds in ca["minimum_ps"].items() if isclose(rate, bin_rate)), None)
    if limits is None:
        return None
    ui_ns = 1 / rate
    wdqs_ns = 2 * ui_ns
    setup_min, hold_min, pulse_min = (value / 1000 for value in limits)
    alignment = profile["alignment"]
    dqss_limit = min(alignment["max_ps"] / 1000, alignment["max_ck_fraction"] * ck_ns)
    # Center CA on both CK edges and train WDQS/2 to the CK crossing.
    ca_half_pulse_ns = ck_ns / 4
    dqss_ns = 0.0
    write = profile["write"]
    read = profile["read"]
    output_min, output_max = read["wdqs_to_rdqs_ns"]
    # Figure 87 references the latest T4 transition. Include the maximum
    # difference between de-skew groups for one common DWORD capture phase.
    opens_ns = (read["rdqs_to_t4_latest_ps"] + read["latest_interbyte_skew_ps"]) / 1000
    closes_ns = (write["wdqs_absolute_duty_fraction"][0] - read["rdqs_duty_loss_fraction"]) * wdqs_ns
    sample_ns = (opens_ns + closes_ns) / 2
    write_valid_ns = write["dq_valid_min_ui"] * ui_ns
    strobes = {}
    for name in ("write_wdqs", "read_wdqs", "read_rdqs"):
        preamble, postamble = profile["strobe"][name]
        strobes[name] = {"preamble_ns": preamble * wdqs_ns, "postamble_ns": postamble * wdqs_ns}
    return {
        "source": profile["source"],
        "references": {name: profile[name]["reference"] for name in ("a_word", "alignment", "read", "write", "strobe")},
        "qualification": "conditional bump timing budget",
        "scope": "Initialized and trained HBM3. Read DBI enabled, data parity disabled. "
                 "Strobe lengths describe single bursts and overlap the latency and burst schedule.",
        "pin_rate_gbps": rate,
        "ck_ns": ck_ns,
        "ui_ns": ui_ns,
        "wdqs_period_ns": wdqs_ns,
        "ck_and_wdqs_selected_duty_fraction": 0.5,
        "ck_absolute_duty_fraction": ca["ck_absolute_duty_fraction"],
        "wdqs_absolute_duty_fraction": write["wdqs_absolute_duty_fraction"],
        "wdqs_to_ck": {"min_ns": -dqss_limit, "max_ns": dqss_limit, "selected_ns": dqss_ns},
        "ca": {
            "setup_min_ns": setup_min, "hold_min_ns": hold_min, "pulse_min_ns": pulse_min,
            "selected_setup_ns": ca_half_pulse_ns, "selected_hold_ns": ca_half_pulse_ns,
            "selected_pulse_ns": 2 * ca_half_pulse_ns,
            "setup_margin_ns": ca_half_pulse_ns - setup_min,
            "hold_margin_ns": ca_half_pulse_ns - hold_min,
            "pulse_margin_ns": 2 * ca_half_pulse_ns - pulse_min,
        },
        "read": {
            "wdqs_to_rdqs_min_ns": output_min, "wdqs_to_rdqs_max_ns": output_max,
            "wdqs_to_rdqs_budget_ns": output_max,
            "dq_window_opens_after_rdqs_ns": opens_ns, "dq_window_closes_after_rdqs_ns": closes_ns,
            "sample_after_rdqs_ns": sample_ns,
            "centered_window_margin_ns": (closes_ns - opens_ns) / 2,
            "valid_by_after_rl_ns": dqss_ns + output_max + opens_ns,
            "sample_after_rl_ns": dqss_ns + output_max + sample_ns,
        },
        "write": {
            "first_dq_reference_after_wl_ns": dqss_ns,
            "first_wdqs_after_wl_ns": dqss_ns - strobes["write_wdqs"]["preamble_ns"],
            "dq_pulse_min_ns": write["dq_pulse_min_ui"] * ui_ns,
            "dq_valid_min_ns": write_valid_ns,
            "selected_dq_window_about_trained_sample_ns": [-write_valid_ns / 2, write_valid_ns / 2],
            "wdqs_to_dq_min_ns": write["wdqs_to_dq_ns"][0],
            "wdqs_to_dq_max_ns": write["wdqs_to_dq_ns"][1],
            "training": "Train DQ around the WDQS sampling phase to satisfy the minimum input valid window.",
        },
        "strobes": strobes,
        "unresolved": {
            "host_phy_launch_capture": "Controller-to-host-bump CA/CK and write DQ/WDQS launch delays, "
                                       "host-bump-to-controller RDQS/DQ capture delay and receiver aperture.",
            "package_lane_skew": "Relative CK/CA, DQ/WDQS and RDQS/DQ delay and jitter on the installed route.",
        },
    }


def _hbm3_dq_channel(lane):
    """Project the modeled passive DQ lane under a JESD238A write load."""
    rc = lane["passive_rc"]
    limits = controller_interfaces()["hbm3"]["pin_timing"]["device_load"]
    rails = rail_profiles()["hbm3"]
    swing = rails["rails_v"]["VDDQL"]
    ground, coupling = lane["c_ground_ff"], lane["c_coupling_ff"]
    load_ff = limits["dq_max_pf"] * 1e3
    cases = {}
    for name, miller in (("same_direction", 0), ("quiet", 1), ("opposite_direction", 2)):
        route_ff = ground + miller * coupling
        cases[name] = {
            "write_elmore_ps": rc["unloaded_elmore_ps"][name] + rc["resistance_ohm"] * load_ff * 1e-3,
            "write_ideal_rise_supply_pj": (route_ff + load_ff) * swing**2 * 1e-3,
        }
    return {
        "qualification": "analytical passive DQ lane with maximum specified stack load",
        "scope": "Write DQ first moment from an ideal zero-resistance launch, using synchronous equal-slew "
                 "aggressors in the RC approximation. Supply energy is C·V² per full rise. DQ driver, "
                 "receiver, termination, read load, jitter and route-to-route variation require separate characterization.",
        "route_source": lane["source"],
        "load_source": limits["reference"],
        "swing_source": rails["source"],
        "length_mm": rc["length_mm"],
        "resistance_ohm": rc["resistance_ohm"],
        "ground_ff": ground,
        "coupling_ff": coupling,
        "stack_load_ff": load_ff,
        "ideal_swing_v": swing,
        "aggressor_cases": cases,
    }


def installed_hbm3_timing(evidence, pins, attachment, path):
    """Validate a worst-case timing record for the assembled host and routed stack."""
    if not pins or attachment is None:
        raise ValueError(f"{path}: requires a supported, routed JESD238A HBM3 attachment")
    groups = {
        "host_ns": ("ca_launch", "write_launch", "read_capture", "read_setup", "read_hold"),
        "route_ns": ("ca_transit", "write_transit", "read_transit", "read_open_loss", "read_close_loss"),
        "stack_ns": ("ca_setup", "ca_hold", "ca_pulse", "write_pulse", "write_valid",
                     "wdqs_to_ck_min", "wdqs_to_ck_max", "wdqs_to_dq_min", "wdqs_to_dq_max"),
        "stack_duty": ("ck_min", "ck_max", "wdqs_min", "wdqs_max"),
        "wdqs_strobe_ns": ("write_preamble", "write_postamble", "read_preamble", "read_postamble"),
    }
    identity = {"source", "attachment", "pin_rate_gbps"}
    if not isinstance(evidence, dict) or evidence.keys() != identity | groups.keys():
        raise ValueError(f"{path}: requires {', '.join((*sorted(identity), *groups))}")
    source = evidence["source"]
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{path}.source: identify the assembled timing characterization and its covered corners")
    if evidence["attachment"] != attachment:
        raise ValueError(f"{path}.attachment: must match the compiled host, medium, stack and route")
    rate = evidence["pin_rate_gbps"]
    if type(rate) not in (int, float) or not isclose(rate, pins["pin_rate_gbps"]):
        raise ValueError(f"{path}.pin_rate_gbps: must match the installed pin rate ({pins['pin_rate_gbps']:g})")
    for name, fields in groups.items():
        values = evidence[name]
        if not isinstance(values, dict) or values.keys() != set(fields):
            raise ValueError(f"{path}.{name}: requires {', '.join(fields)}")
        for field, value in values.items():
            signed = name == "stack_ns" and field.startswith("wdqs_to_ck_")
            if type(value) not in (int, float) or not isfinite(value) or (not signed and value < 0):
                raise ValueError(f"{path}.{name}.{field}: invalid timing bound")
    host, wire, stack, duty, wdqs = (evidence[name] for name in groups)
    if min(host["ca_launch"], host["write_launch"], host["read_capture"], host["read_setup"] + host["read_hold"],
           wire["ca_transit"], wire["write_transit"], wire["read_transit"]) <= 0:
        raise ValueError(f"{path}: host and routed transit delays and the total receiver aperture must be positive")
    ca, read, write, alignment = (pins[name] for name in ("ca", "read", "write", "wdqs_to_ck"))
    for values, name in ((stack, "wdqs_to_ck"), (stack, "wdqs_to_dq"), (duty, "ck"), (duty, "wdqs")):
        if values[f"{name}_min"] > values[f"{name}_max"]:
            raise ValueError(f"{path}.{name}: minimum exceeds maximum")
    ck_min, ck_max = pins["ck_absolute_duty_fraction"]
    wdqs_min, wdqs_max = pins["wdqs_absolute_duty_fraction"]
    margins = {
        "ca_setup_ns": stack["ca_setup"] - ca["setup_min_ns"],
        "ca_hold_ns": stack["ca_hold"] - ca["hold_min_ns"],
        "ca_pulse_ns": stack["ca_pulse"] - ca["pulse_min_ns"],
        "write_pulse_ns": stack["write_pulse"] - write["dq_pulse_min_ns"],
        "write_valid_ns": stack["write_valid"] - write["dq_valid_min_ns"],
        "wdqs_to_ck_ns": min(stack["wdqs_to_ck_min"] - alignment["min_ns"],
                             alignment["max_ns"] - stack["wdqs_to_ck_max"]),
        "wdqs_to_dq_ns": min(stack["wdqs_to_dq_min"] - write["wdqs_to_dq_min_ns"],
                             write["wdqs_to_dq_max_ns"] - stack["wdqs_to_dq_max"]),
        "ck_duty_fraction": min(duty["ck_min"] - ck_min, ck_max - duty["ck_max"]),
        "wdqs_duty_fraction": min(duty["wdqs_min"] - wdqs_min, wdqs_max - duty["wdqs_max"]),
        "read_setup_ns": read["centered_window_margin_ns"] - wire["read_open_loss"] - host["read_setup"],
        "read_hold_ns": read["centered_window_margin_ns"] - wire["read_close_loss"] - host["read_hold"],
    }
    margins.update({
        f"{direction}_wdqs_{edge}_ns": wdqs[f"{direction}_{edge}"] - pins["strobes"][f"{direction}_wdqs"][f"{edge}_ns"]
        for direction in ("read", "write") for edge in ("preamble", "postamble")
    })
    if failures := [name for name, margin in margins.items() if margin < 0]:
        raise ValueError(f"{path}: violates installed HBM3 timing limits ({', '.join(failures)})")
    delays = {
        "request_latency_ns": host["ca_launch"] + wire["ca_transit"],
        "write_latency_ns": host["write_launch"] + wire["write_transit"],
        "latency_ns": wire["read_transit"] + host["read_capture"],
    }
    record = {"source": source, "attachment": dict(attachment), "pin_rate_gbps": rate,
              **{name: dict(evidence[name]) for name in groups}}
    return {"evidence": record, "margins": margins, "edge_delays_ns": delays}


# Labeled engineering estimates of installed host PHY delay, in device clocks, for parallel DRAM interfaces whose
# attachment has no installed timing record: launch from the controller's DFI boundary through the serializer and
# driver to the host bump, and capture from the host bump through the receiver, deserializer, strobe-to-controller
# read FIFO and trained per-bit deskew.
HOST_PHY_ESTIMATE_CK = {
    "hbm3": {
        "launch_ck": 2.0, "capture_ck": 3.0,
        "basis": "Engineering estimate of installed HBM3 host PHY delay with no installed timing record: 2 CK from "
                 "the DFI boundary through the 4:1 serializer and driver to the host bump for CA, CK and write "
                 "DQ/WDQS, and 3 CK from the host bump through the receiver, 1:4 deserializer, RDQS-to-controller "
                 "read FIFO and trained per-bit deskew for read DQ. Typical of wide parallel DRAM PHYs at this "
                 "interface rate. Not measured. Evaluated at half and twice the value.",
    },
}
_PARALLEL_HOST_PHY_BASIS = (
    "Engineering estimate of installed {technology} host PHY delay with no installed timing record: 2 CK from the DFI "
    "boundary through the command and write-data serializer and driver to the host bump, and 3 CK from the host bump "
    "through the receiver, deserializer, strobe-to-controller read FIFO and trained per-bit deskew for read data. "
    "The same launch and capture structure as other wide parallel DRAM PHYs, counted in the device clock. Not "
    "measured. Evaluated at half and twice the value.")
for _technology in ("hbm2", "hbm2e", "hbm3e", "hbm4", "lpddr5", "lpddr5x", "ddr5", "gddr6"):
    HOST_PHY_ESTIMATE_CK[_technology] = {
        "launch_ck": 2.0, "capture_ck": 3.0,
        "basis": _PARALLEL_HOST_PHY_BASIS.format(technology=_technology.upper()),
    }


def apply_host_phy_estimate(link, dram, pins):
    """Charge the labeled host PHY launch and capture estimate once on the attachment's edge delays."""
    from vlsr.default_assumptions import use_default

    technology = dram["technology"]
    row = HOST_PHY_ESTIMATE_CK[technology]
    clock = dram["clock_ns"]
    key = f"controller_interfaces.{technology}.host_phy"
    launch = use_default(f"{key}.launch_ck", row["launch_ck"], "CK", row["basis"],
                         sensitivity=(row["launch_ck"] / 2, 2 * row["launch_ck"]), bounds=(0.0, float("inf")),
                         conditional=True)
    capture = use_default(f"{key}.capture_ck", row["capture_ck"], "CK", row["basis"],
                          sensitivity=(row["capture_ck"] / 2, 2 * row["capture_ck"]), bounds=(0.0, float("inf")),
                          conditional=True)
    endpoint = link["latency_ns"]
    added = {"request_latency_ns": launch * clock, "write_latency_ns": launch * clock, "latency_ns": capture * clock}
    for field, delay in added.items():
        link[field] = (endpoint if link.get(field) is None else link[field]) + delay
    uncertainty = dict(pins["unresolved"]) if pins else {
        "host_phy_launch_capture": "Installed host launch and capture delay, trained lane skew and jitter are "
                                   "uncharacterized for this attachment.",
        "device_pin_timing": "Device pin timing is not bound to the routed attachment.",
    }
    estimate = {
        "classification": "engineering estimate",
        "charged_ns": added, "launch_ck": launch, "capture_ck": capture, "clock_ns": clock,
        "basis": row["basis"],
        "physical_uncertainty": uncertainty,
    }
    if pins:
        pins["unresolved"] = {name: f"{reason} Timing charges the labeled host PHY estimate until characterized."
                              for name, reason in pins["unresolved"].items()}
    link.setdefault("link_circuits", {}).setdefault("timing_estimates", {})["analog_phy_endpoint"] = estimate
    link.setdefault("assumptions", {})["latency_ns"] = (
        f"{link.get('assumptions', {}).get('latency_ns', '')} Adds the labeled host PHY estimate of {launch:g} CK "
        f"launch and {capture:g} CK capture.").strip()
    return estimate


def device_phase_timing(link, dram, *, unresolved_analog=True, attached=False, phy_timing=None,
                        attachment=None, phy_path="hbm3_phy_timing"):
    """Put active-mode command and data boundaries on named edges."""
    technology = dram["technology"]
    profile = controller_interfaces().get(technology)
    if profile is None:
        return None
    pins = hbm3_pin_timing(dram, link_kind=link.get("kind"), lane_rate_gbps=link.get("lane_rate_gbps"),
                           wires_per_bit=link.get("wires_per_bit")) if attached else None
    read = pins["read"] if pins else {}
    if phy_timing is not None:
        installed = installed_hbm3_timing(phy_timing, pins, attachment, phy_path)
        link.update(installed["edge_delays_ns"])
        for field in installed["edge_delays_ns"]:
            link.setdefault("assumptions", {})[field] = f"Installed HBM3 host and route timing. {phy_timing['source']}"
        apply_hbm3_read_alignment(pins, installed)
        pins.update(unresolved={},
                    qualification="installed timing checked for the declared JESD238A operating mode")
        unresolved_analog = False
    phy_estimate = None
    # A declared endpoint budget already charges the host PHY; it is disclosed against that budget instead.
    budgeted = "phy_and_protocol_endpoint" in link.get("timing_unknown", ())
    if unresolved_analog and technology in HOST_PHY_ESTIMATE_CK and not budgeted and link.get("kind"):
        phy_estimate = apply_host_phy_estimate(link, dram, pins)
        unresolved_analog = False
    org = dram["organization"]
    endpoint = link["latency_ns"]
    ratio = profile["controller_ratio"]
    scope = profile["scope"]
    if technology.startswith("hbm"):
        scope += (" LiteDRAM supplies the conditional controller pipeline. DFI 5.1 supplies phase terminology. "
                  "Formal HBM support begins with DFI 6.0 (https://ddr-phy.org/).")
    interface = PhaseInterface(
        ck_ns=dram["clock_ns"], controller_ratio=ratio, control_ns=link.get("request_latency_ns", endpoint),
        write_launch_ns=link.get("write_latency_ns", endpoint), read_capture_ns=endpoint,
        data_ui_per_ck=org["pin_transfers_per_clock"], command_edges_per_ck=profile["command_edges_per_ck"], framing_ck=profile["command_frame_ck"],
    )
    record = interface.timing(
        dram["timings_ns"], org["burst_bytes"], org["bits_per_pseudochannel"],
        read_pin_valid_ns=read.get("valid_by_after_rl_ns", 0.0),
        read_pin_sample_ns=read.get("sample_after_rl_ns", 0.0),
    )
    link.update(
        request_latency_ns=interface.command_ns,
        latency_ns=interface.read_capture_ns,
        write_latency_ns=interface.write_launch_ns,
    )
    if phy_estimate:
        scope += (" Host PHY launch and capture and trained lane skew use the labeled engineering estimate "
                  f"{phy_estimate['launch_ck']:g} CK launch and {phy_estimate['capture_ck']:g} CK capture.")
    elif unresolved_analog or (pins and pins["unresolved"]):
        link["timing_unknown"] = tuple(dict.fromkeys((*link.get("timing_unknown", ()), "analog_phy_endpoint")))
        scope += (" Installed launch and capture delays, trained lane skew and jitter require PHY characterization. "
                  "Protocol activity outside the active phase contract remains unresolved wherever endpoint protocol "
                  "timing is uncharacterized.")
    if phy_timing is not None:
        scope += " Host launch and capture and assembled route transit use the supplied installed timing evidence."
    elif phy_estimate:
        scope += " Package transit follows the declared link budget."
    elif pins and not unresolved_analog:
        scope += " Package transit follows the declared link budget. Host PHY and relative lane timing remain unresolved."
    elif not unresolved_analog:
        scope += " Package transit and endpoint delay follow the declared link budget."
    record.update(
        qualification="conditional",
        activate_framing_ns=(profile.get("activate_frame_ck", profile["command_frame_ck"])
                             - profile["command_frame_ck"]) * dram["clock_ns"],
        source=f"{DFI_SOURCE} {profile['source']} {dram['source']}",
        scope=scope,
    )
    if pins:
        lane = link.get("link_circuits", {}).get("routed_lane", {})
        if "passive_rc" in lane:
            pins["routed_dq"] = _hbm3_dq_channel(lane)
        record["hbm3_pins"] = pins
    return record


def apply_phy_timing(link, medium, length_mm, *, corner):
    """Preserve the independently priced endpoint before composing controller phases."""
    if corner is None or link.get("ethernet"):
        return
    if "derive" in medium:
        link["transfer_clock_ghz"] = medium["derive"]["clock_ghz"]
        link["timing_unknown"] = ("phy_clock_handoff",)
        return
    if "endpoint_budget" in medium or "lumped_endpoint" in medium:
        return
    propagation = length_mm / propagation_velocity(medium)
    link["latency_ns"] = max(link["latency_ns"], propagation)
    link.setdefault("timing_unknown", ("phy_endpoint",))


LOCAL_HANDOFF_STAGES = ("phy_clock_handoff", "carrier_link_clock_handoff")
_ENDPOINT_ALIGNMENT_PERIODS = 0.25


def _add_link_delay(link, delay_ns):
    """Add one per-direction delay to the read, request and write traversals of a link."""
    for field in ("request_latency_ns", "write_latency_ns"):
        if link.get(field) is not None:
            link[field] += delay_ns
    link["latency_ns"] += delay_ns


def charge_local_link_estimates(link, key, *, corner, clock_ghz=None, stages=None, medium=None):
    """Charge labeled estimates for the local endpoint stages a link leaves open.

    Runs after sourced endpoint characterization, which closes a stage with its own value first. A stage is charged
    only when its physical basis is defined: a receiving clock for a clock handoff or strobe alignment, or a declared
    endpoint budget. Anything else stays open.
    """
    if link.get("ethernet") or link.get("latency_ns") is None:
        return {}
    unknown = list(link.get("timing_unknown", ()))
    circuits = link.setdefault("link_circuits", {})
    estimates = circuits.setdefault("timing_estimates", {})
    clock = link.get("transfer_clock_ghz") or clock_ghz
    corner = corner or "compact"
    charged = {}

    def wanted(stage):
        return stage in unknown and (stages is None or stage in stages)

    for stage in LOCAL_HANDOFF_STAGES:
        if not wanted(stage) or not clock:
            continue
        record = timing_profiles()["clock_crossing"]
        nominal = record["receiving_cycles"][corner]
        basis = (f"Engineering estimate of the receiving-clock handoff at each end of the link: an asynchronous FIFO "
                 f"with {nominal} receiving periods from write to a visible empty flag, the same allowance the "
                 f"{corner} controller crossing uses. The receiving clock is taken at the link's transfer clock, "
                 f"or where none is declared at its half-rate forwarded clock or the receiving logic clock. A slower "
                 f"local clock lengthens it in proportion. "
                 f"{record['source']} Not measured. Evaluated at one fewer and one more period.")
        cycles = use_default(f"{key}.clock_handoff.receiving_cycles", nominal, "cycles", basis,
                             sensitivity=(max(1, nominal - 1), nominal + 1), bounds=(0.0, float("inf")),
                             conditional=True)
        delay = cycles / clock
        _add_link_delay(link, delay)
        unknown.remove(stage)
        boundary = circuits.get("clock_boundary")
        if boundary is not None and boundary.get("missing_stage") == stage:
            boundary.pop("missing_stage")
            boundary["charged_stage"] = stage
            boundary["physical_uncertainty"] = boundary.pop("required_inputs")
        estimates[stage] = charged[stage] = {
            "classification": "engineering estimate", "charged_ns": delay, "receiving_cycles": cycles,
            "receiving_clock_ghz": clock, "basis": basis,
            "physical_uncertainty": ("The endpoint clock relationship, synchronizer depth and handoff implementation "
                                     "at the declared lane rate are uncharacterized."),
        }
    if wanted("phy_endpoint") and clock:
        nominal = _ENDPOINT_ALIGNMENT_PERIODS
        basis = (f"Engineering estimate of the endpoint timing outside the ideal-strobe single-lane reference: "
                 f"strobe or forwarded clock distribution across the lane group, {nominal:g} transfer period in each "
                 "direction. The characterized lane launch, flight, capture and any receiver deskew allowance stay "
                 "charged separately and the clock handoff is its own stage. Not measured. Evaluated at half and "
                 "twice the value.")
        periods = use_default(f"{key}.phy_endpoint.alignment_periods", nominal, "transfer periods", basis,
                              sensitivity=(nominal / 2, 2 * nominal), bounds=(0.0, float("inf")), conditional=True)
        delay = periods / clock
        _add_link_delay(link, delay)
        unknown.remove("phy_endpoint")
        estimates["phy_endpoint"] = charged["phy_endpoint"] = {
            "classification": "engineering estimate", "charged_ns": delay, "transfer_periods": periods,
            "transfer_clock_ghz": clock, "basis": basis,
            "physical_uncertainty": ("Clock distribution, simultaneous switching, lane skew and temperature for the "
                                     "installed lane group are uncharacterized."),
        }
    budget = None
    if medium is not None and "endpoint_budget" in medium:
        declared = medium["endpoint_budget"]
        charged_budget = declared["latency_ns"]
        if "catalog_key" in medium:
            charged_budget, _ = assertable_quantity(f"{medium['catalog_key']}.endpoint_budget.latency_ns",
                                                    charged_budget, "ns")
        budget = {"latency_ns": charged_budget, "source": declared["source"]}
    for stage in ("phy_and_protocol_endpoint", "analog_phy_endpoint"):
        if not wanted(stage) or budget is None:
            continue
        unknown.remove(stage)
        estimates[stage] = charged[stage] = {
            "classification": "design budget", "charged_ns": budget["latency_ns"],
            "basis": ("Charged inside the attachment's declared one-way endpoint budget, which covers the host and "
                      f"device PHY and protocol endpoint. No separate delay is added. {budget['source']}"),
            "physical_uncertainty": ("Installed host launch and capture, lane skew, crossings and training are "
                                     "uncharacterized inside the budget."),
        }
    if not estimates:
        circuits.pop("timing_estimates")
    if not circuits:
        link.pop("link_circuits")
    if charged:
        link["timing_unknown"] = tuple(unknown)
        named = ", ".join(sorted(charged))
        link.setdefault("assumptions", {})["latency_ns"] = (
            f"{link.get('assumptions', {}).get('latency_ns', '')} Charges labeled estimates for {named}.").strip()
    return charged
