"""Rate records installed in the characterized physical fabric."""

from math import isclose

from vlsr.dram_timing import derive_dram_timing
from vlsr.evaluate import BITS_PER_BYTE, HZ_PER_GHZ
from vlsr.mappers.base import MATRIX_KINDS
from vlsr.rate_hardware import _indexed_efficiency_scope, _strip_evidence
from vlsr.rate_schema import MEMORY_FIELDS, citation, _compute, _memory, _named
from vlsr.spec import _build, ComputeUnit


def rate_logic(logic, host, *, independent_clocks=False):
    """Close the characterized shared controller path at the declared matrix port."""
    if set(logic) & {"profile", "array_count", "compute_area_budget_mm2", "formats", "exponential_issue"}:
        raise ValueError("hardware.logic.compute: choose rate units or a characterized logic profile")
    if host["node"] != "freepdk45":
        raise ValueError("hardware.dies: rate logic and the characterized controller must share FreePDK45")
    source = logic.get("source")
    # Physical configuration prose does not supply evidence for a rated compute field.
    try:
        inherited = citation(source, "hardware.logic.source") if source is not None else None
    except ValueError:
        inherited = None
    units = _named(logic["compute"], "logic.compute", lambda row, path: _compute(row, path, inherited))
    matrix = [row for row in units if row["kind"] in MATRIX_KINDS]
    if len(matrix) != 1:
        raise ValueError("hardware.logic.compute: controller delivery requires one matrix unit group")
    matrix = matrix[0]
    for row in units:
        if "freq_ghz" not in row:
            raise ValueError(f"hardware.logic.compute.{row['name']}.freq_ghz: physical controller routing needs a clock")
        if row.get("area_mm2") is None or row["area_mm2"] <= 0:
            raise ValueError(f"hardware.logic.compute.{row['name']}.area_mm2: give occupied cell area on the host")
        if not independent_clocks and row["freq_ghz"] != matrix["freq_ghz"]:
            raise ValueError(f"hardware.logic.compute.{row['name']}.freq_ghz: the shared controller requires one "
                             "clock domain; a crossing and independent distribution are required for another clock")
    port = matrix.get("operand_ingress_bytes_per_s")
    if port is None or port <= 0:
        raise ValueError(f"hardware.logic.compute.{matrix['name']}.operand_ingress_bytes_per_s: "
                         "give the aggregate matrix operand port for controller sizing")
    unit = _build(ComputeUnit, _strip_evidence(matrix))
    peaks = {fmt: unit.peak_macs_per_s(fmt) for fmt in unit.macs_per_pe_per_cycle}
    return {
        "organization": "Declared compute installed in the characterized fabric",
        "node": host["node"], "compute": units, "array_count": unit.count,
        "formats": list(peaks), "peak_macs_per_s": peaks,
        "logic_area_estimate_mm2": sum(row["area_mm2"] for row in units),
        "ingress": {"peak_bytes_per_s": dict.fromkeys(peaks, port), "scope": "Shared matrix operand port."},
        "sources": [source] if source else [], "assumptions": {},
    }


def rate_memory(tier, sku, *, external):
    """Validate the per-device boundary before adding its characterized attachment."""
    name = tier["name"]
    path = f"hardware.tiers.{name}.rates"
    if not isinstance(tier["rates"], dict):
        raise ValueError(f"{path}: expected a rate record")
    fields = {"name", "attachment", "technology", "location", "scope", "link", "staged_through", "holds", "path_complete",
              "request_path", "staging_buffer_bytes", "dram_timing"}
    conflicts = sorted(fields & tier["rates"].keys())
    if conflicts:
        raise ValueError(f"{path}.{conflicts[0]}: this field is specified by the physical tier")
    record = _memory({**tier["rates"], "name": name, "attachment": tier["attachment"],
                      "technology": sku["technology"]}, path, None)
    if record.get("area_mm2") is None or record["area_mm2"] <= 0:
        raise ValueError(f"{path}.area_mm2: give the occupied area per installed memory instance")
    if not external and ("initial_row_state" in record or set(record) & (MEMORY_FIELDS - {"attachment"})):
        raise ValueError(f"{path}: a local rate tier requires a streaming fraction instead of DRAM pin timing")
    if external:
        for field in ("data_io_bits", "device_io_bits", "lane_rate_gbps", "io_included"):
            if record.get(field) is None:
                raise ValueError(f"{path}.{field}: required to install a device on a characterized attachment")
        if record["io_included"] != record.get("drives_link", False):
            raise ValueError(f"{path}.drives_link: specify whether read energy includes the first attached PHY")
    result = {key: value for key, value in record.items() if key not in MEMORY_FIELDS | {"capacity", "bandwidth"}}
    result.update(capacity_bytes=record.get("capacity", record.get("capacity_bytes")),
                  bandwidth_bytes_per_s=record.get("bandwidth", record.get("bandwidth_bytes_per_s")))
    result.update(_indexed_efficiency_scope(record))
    result.setdefault("energy_pj_per_bit", None)
    result.setdefault("assumptions", {})
    if not external and result.get("stream_efficiency") is None and result.get("stream_efficiency_read") is None:
        raise ValueError(f"{path}.stream_efficiency: give the sustained fraction of the local shared port")
    return record, result


def installed_dram(tier, record, result, instances):
    path = f"hardware.tiers.{tier['name']}.rates"
    width, device, pin_rate = (record[key] for key in ("data_io_bits", "device_io_bits", "lane_rate_gbps"))
    if type(width) is not int or type(device) is not int or width < 1 or device < 1 or width % device:
        raise ValueError(f"{path}.device_io_bits: give positive whole widths; device width must divide data_io_bits")
    if type(pin_rate) not in (float, int) or pin_rate <= 0 or not isclose(
            result["bandwidth_bytes_per_s"], instances * width * pin_rate * HZ_PER_GHZ / BITS_PER_BYTE):
        raise ValueError(f"{path}.lane_rate_gbps: per-device bandwidth must match data_io_bits times pin rate")
    if any(record.get(key) is not None for key in ("stream_efficiency", "stream_efficiency_read",
                                                  "stream_efficiency_write", "random_access_efficiency")):
        raise ValueError(f"{path}.stream_efficiency: command timing already models the loss from rated pin bandwidth")
    from vlsr.dram_timing import qualify_device_record

    qualify_device_record(record.get("dram_timing_overrides"), f"{path}.dram_timing_overrides")
    try:
        timing = derive_dram_timing(
            result["technology"], result["bandwidth_bytes_per_s"], instances=instances * width // device,
            io_bits=device, instance_capacity_bytes=result["capacity_bytes"] / (instances * width // device),
            overrides=record.get("dram_timing_overrides"), override_path=f"{path}.dram_timing_overrides",
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}.dram_timing_overrides: {exc}") from exc
    if (wide := record.get("wide_io_standby")) is not None:
        # vlsr.wide_io lane_standby: standby of the declared interface plus a sourced per-DQ increment.
        timing["wide_io_standby"] = dict(wide)
    return timing


def rate_stream_ceiling(level, device, *, staged=False):
    """Published/declared delivery at a single tier boundary with hard port caps."""
    if device:
        stream = device["effective_bytes_per_s"]
    elif level.stream_efficiency is not None:
        stream = level.bandwidth_bytes_per_s * level.stream_efficiency
    elif level.stream_efficiency_read is not None:
        stream = level.bandwidth_bytes_per_s * level.stream_efficiency_read
    else:
        return None
    read = min(stream, level.read_ceiling_bytes_per_s or stream, level.shared_ceiling_bytes_per_s or stream)
    if not staged:
        return read
    write = level.bandwidth_bytes_per_s * (level.stream_efficiency_write or level.stream_efficiency or 1)
    write = min(write, level.write_ceiling_bytes_per_s or write, level.shared_ceiling_bytes_per_s or write)
    return min((1 / read + 1 / write) ** -1, (level.shared_ceiling_bytes_per_s or stream) / 2)
