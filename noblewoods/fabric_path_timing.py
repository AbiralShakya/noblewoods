"""Technology-backed pipeline and endpoint choices for physical fabric paths."""

from functools import lru_cache
from dataclasses import replace
from math import ceil, isclose, log2

from noblewoods.default_assumptions import assertable_quantity, use_default
from noblewoods.link_endpoint import propagation_velocity

from noblewoods.evaluate import BITS_PER_BYTE, NS, PJ
from noblewoods.dram_timing import dram_bandwidth
from noblewoods.memory_interface import DFI_SOURCE, PhaseInterface
from noblewoods.presets import HW_DIR
from noblewoods.presets import tile_derivations as td
from noblewoods.spec import load_yaml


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
    rows = org.get("modeled_rows_per_bank_from_capacity")
    native = (technology == "lpddr5" and dram["refresh_mode"] == "all_bank"
              and dram["refresh_rate_multiplier"] == float(True) and isclose(period, row["clock_ns"])
              and rows and ceil(log2(rows)) + int(log2(org["banks_per_pseudochannel"]))
              + int(log2(org["page_bytes"] / org["burst_bytes"])) == geometry["address_bits"]
              and org["banks_per_pseudochannel"] == geometry["banks"]
              and org["bank_groups"] == geometry["bank_groups"]
              and org["bits_per_pseudochannel"] == geometry["dq_bits"]
              and org["burst_bytes"] * BITS_PER_BYTE == geometry["data_bits"]
              and all(key in dram["timings_ns"] and isclose(dram["timings_ns"][key], value)
                      for key, value in row["timing_ns"].items()))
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
    if installed:
        pipeline.update(area_mm2=replicas * slices * row["area_mm2"], standby_w=replicas * slices * standby,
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
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.memory_completion import completion, memory_paths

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
        pipeline = {"clock_ghz": td.SRAM_CLOCK_GHZ, "request_cycles": 0, "response_cycles": 0,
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
    interface = (device_phase_timing(attachment, level.dram_timing, unresolved_analog=False)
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
        interface = {
            "qualification": "unresolved",
            "device_ck_ns": interface["device_ck_ns"],
            "controller_ratio": interface["controller_ratio"],
            "standard_reference": standard,
            "scope": ("Continuous attachment transit and a controller-edge service budget. Pin-level ACT, RD and WR "
                      "phase alignment remains unresolved. Internal digital relationships follow the DFI 5.1 "
                      "terminology. DFI 6.0 is the first HBM-supporting specification (https://ddr-phy.org/)."),
        }
    detail = {"controller_pipeline": pipe}
    if interface:
        detail["memory_interface"] = interface
    if estimate:
        detail["controller_characterization"] = estimate
    return replace(level, controller_pipeline=pipe), detail


def device_phase_timing(link, dram, *, unresolved_analog=True):
    """Put active-mode command and data boundaries on named edges."""
    technology = dram["technology"]
    profile = controller_interfaces().get(technology)
    if profile is None:
        return None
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
    record = interface.timing(dram["timings_ns"], org["burst_bytes"], org["bits_per_pseudochannel"])
    link.update(
        request_latency_ns=interface.command_ns,
        latency_ns=interface.read_capture_ns,
        write_latency_ns=interface.write_launch_ns,
    )
    if unresolved_analog:
        link["timing_unknown"] = tuple(dict.fromkeys((*link.get("timing_unknown", ()), "analog_phy_endpoint")))
    else:
        scope += " Package transit and endpoint delay follow the declared link budget."
    record.update(
        qualification="conditional",
        activate_framing_ns=(profile.get("activate_frame_ck", profile["command_frame_ck"])
                             - profile["command_frame_ck"]) * dram["clock_ns"],
        source=f"{DFI_SOURCE} {profile['source']} {dram['source']}",
        scope=scope,
    )
    return record


def apply_phy_timing(link, medium, length_mm, *, corner):
    """Preserve the independently priced endpoint before composing controller phases."""
    if corner is None:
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
