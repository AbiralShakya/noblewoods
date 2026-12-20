"""Load detailed-route Nangate45 characterization of stock Gemmini meshes."""

from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import mean

from noblewoods._resources import resource_path
from noblewoods.techpack import data_file

DATA = "nangate45_gemmini_characterization.json"
BLOCKS = "nangate45_gemmini_blocks.json"
CHARACTERIZED = "nangate45_gemmini_characterized_energy.json"
GEOMETRY_KEYS = ("format", "rows", "columns", "tile_rows", "tile_columns", "tile_latency", "output_delay",
                 "mac_pipeline_stages")
ENERGY_FIELDS = ("energy_pj_per_mac", "internal_pj_per_mac", "weight_shift_pj_per_write",
                 "weight_shift_internal_pj_per_write", "idle_pj_per_cycle", "idle_internal_pj_per_cycle", "leakage_w")
CHARACTERIZE_BLOCK = ("NW_STAGES='elaborate block' physical/openroad/gemmini/run_assembly.sh WORK FORMAT ROWS "
                      "COLUMNS TILE_LATENCY MAC_STAGES PERIOD_NS")
FORMATS = ("int8", "bf16")
STOCK_TILE_SIDE = 1
STOCK_TILE_DELAY = 0
STOCK_MAC_STAGES = 0


@lru_cache
def _load(platform="nangate45", data_dir=None):
    if data_dir is not None:
        path = Path(data_dir) / f"{platform}_characterization.json"
        table = json.loads(path.read_text())
        identity = table.get("platform") if isinstance(table, dict) else None
        if identity != platform:
            raise ValueError(f"OpenROAD table {path.name}: expected {platform!r}, got {identity!r}")
        return table
    if platform != "nangate45":
        raise ValueError(f"{platform}: select the routed compute evidence for this process")
    path = data_file("openroad.gemmini_characterization")
    try:
        table = json.loads(path.read_text())
        if table["schema_version"] != 1 or table["platform"] != "nangate45" or not table["meshes"]:
            raise ValueError("expected schema version 1 and qualified Nangate45 meshes")
        return table
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"logic.matrix_rows: cannot load data/openroad/{DATA}: {error}") from None


def window_internal_energy(case, macs_per_cycle):
    """OpenSTA Internal-group energy per MAC, weight shift and idle cycle.

    The activity and shift windows are measured above the same idle window. Each window's split
    must sum to its recorded dynamic energy per cycle.
    """
    idle = case["idle"]
    period = case["period_ps"]
    if (type(period) not in (int, float) or not math.isfinite(period) or period <= 0
            or idle["period_ps"] != period or case["shift"]["period_ps"] != period):
        raise ValueError("activity, shift and idle windows require the same positive capture period")

    def internal_per_cycle(window):
        power = window["power_w"]["total"]
        cycle_s = period * 1e-12
        if not all(math.isfinite(power[name]) and power[name] >= 0 for name in ("internal_w", "switching_w")):
            raise ValueError("power split must have finite nonnegative components")
        if not math.isclose((power["internal_w"] + power["switching_w"]) * cycle_s * 1e12,
                            window["dynamic_pj_per_cycle"], rel_tol=1e-6):
            raise ValueError("power split must sum to the window's dynamic energy per cycle")
        return power["internal_w"] * cycle_s * 1e12

    idle_pj = internal_per_cycle(idle)
    if case["useful_macs_per_cycle"] != macs_per_cycle:
        raise ValueError("MAC count per cycle must match the routed dimensions")

    def internal_above_idle(window, energy, event):
        above_idle = window["dynamic_pj_per_cycle"] - idle["dynamic_pj_per_cycle"]
        internal = internal_per_cycle(window) - idle_pj
        if above_idle <= 0 or not 0 <= internal <= above_idle:
            raise ValueError(f"{event} internal energy above idle must be within total energy above idle")
        if not math.isclose(energy * macs_per_cycle, above_idle, rel_tol=1e-6):
            raise ValueError(f"{event} energy must reconcile to the above-idle window and routed dimensions")
        return internal / macs_per_cycle

    return {"internal_pj_per_mac": internal_above_idle(case, case["dynamic_pj_per_mac"], "MAC"),
            "weight_shift_internal_pj_per_write": internal_above_idle(case["shift"], case["shift_pj_per_write"],
                                                                      "weight shift"),
            "idle_internal_pj_per_cycle": idle_pj}


def _metrics(mesh, stimulus):
    try:
        activity = mesh["activity"][stimulus]
        internal = [window_internal_energy(case, mesh["rows"] * mesh["columns"]) for case in activity]
        return {
            "area_mm2": mesh["core_area_um2"] / 1e6,
            "area_mm2_cells": mesh["cell_area_um2"] / 1e6,
            "energy_pj_per_mac": mean(case["dynamic_pj_per_mac"] for case in activity),
            "internal_pj_per_mac": mean(row["internal_pj_per_mac"] for row in internal),
            "weight_shift_pj_per_write": mean(case["shift_pj_per_write"] for case in activity),
            "weight_shift_internal_pj_per_write": mean(row["weight_shift_internal_pj_per_write"] for row in internal),
            "idle_pj_per_cycle": mean(case["idle"]["dynamic_pj_per_cycle"] for case in activity),
            "idle_internal_pj_per_cycle": mean(row["idle_internal_pj_per_cycle"] for row in internal),
            "leakage_w": mean(case["idle"]["power_w"]["total"]["leakage_w"] for case in activity),
            "fmax_ghz": 1000 / mesh["certified_period_ps"],
        }
    except (KeyError, TypeError, ZeroDivisionError, ValueError) as error:
        raise ValueError(f"logic.matrix_rows: invalid Gemmini {stimulus} characterization: {error}") from None


def _checked(mesh):
    for key in ("rows", "columns"):
        if type(mesh[key]) is not int or mesh[key] <= 0:
            raise ValueError(f"logic.matrix_rows: invalid Gemmini {key}")
    if type(mesh["tile_latency"]) is not int or mesh["tile_latency"] < 0:
        raise ValueError("logic.matrix_rows: invalid Gemmini tile latency")
    if mesh["format"] not in FORMATS:
        raise ValueError("logic.formats: invalid Gemmini operand format")
    violations = mesh["route_violations"]
    slack = (mesh["setup_slack_ns"], mesh["hold_slack_ns"])
    if (type(violations) is not int or violations != 0
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in slack)):
        raise ValueError("logic.matrix_rows: Gemmini mesh failed detailed-route signoff")
    if type(mesh["certified_period_ps"]) is not int or mesh["certified_period_ps"] <= 0:
        raise ValueError("logic.matrix_rows: invalid certified Gemmini period")
    for dimension in ("rows", "columns"):
        count = mesh[f"tile_{dimension}"]
        if type(count) is not int or count < 1 or mesh[dimension] % count:
            raise ValueError(f"logic.matrix_tile_{dimension}: invalid Gemmini tile dimension")
    stages = mesh.get("mac_pipeline_stages", STOCK_MAC_STAGES)
    if type(stages) is not int or stages not in (0, 1, 2) or (stages and (mesh["format"] != "bf16"
            or (mesh["tile_rows"], mesh["tile_columns"]) != (1, 1))):
        raise ValueError("logic.mac_pipeline_stages: invalid Gemmini MAC pipeline")
    if type(mesh["output_delay"]) is not int or mesh["output_delay"] < 0:
        raise ValueError("logic.matrix_output_delay: invalid Gemmini output delay")
    for stimulus in ("real", "random"):
        values = _metrics(mesh, stimulus)
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in values.values()):
            raise ValueError(f"logic.matrix_rows: nonpositive or nonfinite Gemmini {stimulus} measurement")
        if values["area_mm2_cells"] > values["area_mm2"]:
            raise ValueError("logic.matrix_rows: Gemmini cell area exceeds core area")
        if not all(type(case["outputs_checked"]) is int and case["outputs_checked"] > 0
                   and type(case["mismatches"]) is int and case["mismatches"] == 0
                   for case in mesh["activity"][stimulus]):
            raise ValueError(f"logic.matrix_rows: Gemmini {stimulus} gate equivalence failed")
    return mesh


def _selected(mesh, source):
    metrics = _metrics(mesh, "real")
    stages = mesh.get("mac_pipeline_stages", STOCK_MAC_STAGES)
    mesh_rows, mesh_columns = mesh["rows"] // mesh["tile_rows"], mesh["columns"] // mesh["tile_columns"]
    hop = mesh["tile_latency"] + 1
    block = f"Rocket Chip fused MAC with {stages} internal registers" if stages else "stock Gemmini MAC"
    return {
        **metrics,
        "rows": mesh["rows"], "columns": mesh["columns"], "format": mesh["format"],
        "tile_latency": mesh["tile_latency"], "extrapolated": False,
        "tile_rows": mesh["tile_rows"], "tile_columns": mesh["tile_columns"],
        "mesh_rows": mesh_rows, "mesh_columns": mesh_columns, "output_delay": mesh["output_delay"],
        "mac_pipeline_stages": stages,
        "capture_sha256": mesh.get("sha256", {}),
        "dataflow": mesh["dataflow"],
        "fill_drain_cycles": mesh_rows * (hop + stages) + (mesh_columns - 1) * hop + mesh["output_delay"] - 1,
        "peak_gmac_per_s_at_routed_clock": metrics["fmax_ghz"] * mesh["rows"] * mesh["columns"],
        "source": f"{source} {mesh['format']} {mesh['rows']}×{mesh['columns']}, {block}.",
    }


def matrix_catalog():
    table = _load()
    try:
        meshes = [_selected(_checked(row), table["source"]) for row in table["meshes"]]
        blocks = [{"format": b["format"], "rows": b["rows"], "columns": b["columns"],
                   "tile_latency": b["tile_latency"], "mac_pipeline_stages": b["mac_pipeline_stages"],
                   "certified_period_ps": b["certified_period_ps"], "internal_min_period_ps": b["internal_min_period_ps"],
                   "core_area_mm2": b["core_area_um2"] / 1e6, "energy_pj_per_mac": b["measured"]["real"]["energy_pj_per_mac"],
                   "characterize": b["characterize"]} for b in block_library()["blocks"]]
        tools = {key: table[key] for key in ("orfs_oci_digest", "orfs_sif_sha256")}
        return {"upstream": table["upstream"], "banks": meshes, "defaults": table.get("defaults", {}),
                "capture_tools": tools, "configuration_sha256": table["configuration_sha256"],
                "reference_sensitivity": table.get("reference_sensitivity", []), "blocks": blocks,
                "block_library": f"data/openroad/{BLOCKS}", "characterize_block": CHARACTERIZE_BLOCK}
    except (KeyError, TypeError) as error:
        raise ValueError(f"logic.matrix_rows: invalid Gemmini mesh record in data/openroad/{DATA}: {error}") from None


def block_library():
    """Routed Gemmini blocks that meshes are assembled from at evaluation time (the active process pack's file)."""
    return _block_library(str(data_file("openroad.gemmini_blocks")))


@lru_cache
def _block_library(path_str):
    path = Path(path_str)
    try:
        table = json.loads(path.read_text())
        if table["schema_version"] != 1 or table["platform"] != "nangate45" or not isinstance(table["blocks"], list):
            raise ValueError("expected schema version 1 and a Nangate45 block list")
        seen = set()
        for block in table["blocks"]:
            key = tuple(block[field] for field in ("format", "rows", "columns", "tile_latency", "mac_pipeline_stages"))
            fmt, rows, columns, latency, stages = key
            if (key in seen or fmt not in FORMATS or type(rows) is not int or type(columns) is not int
                    or min(rows, columns) < 1 or type(latency) is not int or latency < 0 or type(stages) is not int
                    or stages not in (0, 1, 2) or (stages and fmt != "bf16")):
                raise ValueError(f"invalid or duplicate block geometry {key}")
            seen.add(key)
            positive = [block[field] for field in ("core_area_um2", "cell_area_um2", "certified_period_ps",
                                                   "internal_min_period_ps", "clock_pin_cap_ff")]
            positive.extend(block["macro_um"])
            for stimulus in ("real", "random"):
                measurement = block["measured"][stimulus]
                positive.extend(measurement[field] for field in ("energy_pj_per_mac", "weight_shift_pj_per_write",
                                                                 "idle_pj_per_cycle", "leakage_w",
                                                                 "cases", "outputs_checked"))
                split = [measurement.get(field) for field in ("internal_pj_per_mac", "idle_internal_pj_per_cycle")]
                if split != [None, None] and (
                        any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in split)
                        or split[0] > measurement["energy_pj_per_mac"]
                        or split[1] > measurement["idle_pj_per_cycle"]):
                    raise ValueError(f"invalid internal energy split for block {key}")
                shift_internal = measurement.get("weight_shift_internal_pj_per_write")
                if shift_internal is not None and (
                        type(shift_internal) not in (int, float) or not math.isfinite(shift_internal)
                        or not 0 <= shift_internal <= measurement["weight_shift_pj_per_write"]):
                    raise ValueError(f"invalid weight-shift internal energy split for block {key}")
            if (any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in positive)
                    or block["cell_area_um2"] > block["core_area_um2"] or block["route_violations"] != 0
                    or any(not math.isfinite(block[k]) or block[k] < 0 for k in
                           ("setup_slack_ns", "hold_slack_ns", "internal_hold_slack_ns"))
                    or set(block["boundary"]) != {"activation", "partial_sum", "weight", "control"}):
                raise ValueError(f"invalid routed evidence for block {key}")
        return table
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"logic.matrix_rows: cannot load data/openroad/{BLOCKS}: {error}") from None


def characterized_window_energy(record):
    """Per-event core energies from the stationary, idle, shift and mixed windows of one implementation.

    A window's power times the capture period is energy per cycle (W x ps = pJ). MAC and weight-write energies
    are the stationary and shift windows above idle, divided by the events per cycle; idle energy and leakage
    come from the idle window. The mixed window checks that compute and shifts add.
    """
    period = record["measured_period_ps"]
    if type(period) not in (int, float) or not math.isfinite(period) or period <= 0:
        raise ValueError("the simulated period must be a finite positive number of picoseconds")
    windows = record["windows"]
    if set(windows) != {"stationary", "idle", "shift", "mixed"}:
        raise ValueError("needs stationary, idle, shift and mixed windows")
    for name, w in windows.items():
        values = [w[k] for k in ("internal_w", "switching_w", "leakage_w")]
        if (w["period_ps"] != period or w["mismatches"] != 0 or type(w["outputs_checked"]) is not int
                or w["outputs_checked"] <= 0 or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                                                    for v in values)):
            raise ValueError(f"{name} window is not a clean capture at the measured period")
    dynamic = {n: (w["internal_w"] + w["switching_w"]) * period for n, w in windows.items()}
    internal = {n: w["internal_w"] * period for n, w in windows.items()}
    macs, writes = record["macs_per_cycle"], record["weight_writes_per_cycle"]
    if (macs, writes) != (record["rows"] * record["columns"],) * 2:
        raise ValueError("MAC and weight-write counts per cycle must equal the mesh's PE count")
    energy = {
        "energy_pj_per_mac": (dynamic["stationary"] - dynamic["idle"]) / macs,
        "internal_pj_per_mac": (internal["stationary"] - internal["idle"]) / macs,
        "weight_shift_pj_per_write": (dynamic["shift"] - dynamic["idle"]) / writes,
        "weight_shift_internal_pj_per_write": (internal["shift"] - internal["idle"]) / writes,
        "idle_pj_per_cycle": dynamic["idle"], "idle_internal_pj_per_cycle": internal["idle"],
        "leakage_w": windows["idle"]["leakage_w"],
    }
    for total, part in (("energy_pj_per_mac", "internal_pj_per_mac"),
                        ("weight_shift_pj_per_write", "weight_shift_internal_pj_per_write"),
                        ("idle_pj_per_cycle", "idle_internal_pj_per_cycle")):
        if not energy[total] > 0 or not 0 <= energy[part] <= energy[total]:
            raise ValueError(f"{total} must be positive with its internal share inside it")
    residual = dynamic["mixed"] - (dynamic["stationary"] + dynamic["shift"] - dynamic["idle"])
    return energy, residual


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_signoff(record, key):
    """The simulated period must be the signed-off period, with finite non-negative setup and hold slack.

    Optional ``io_delay_ps`` is the input and output delay the signoff was constrained with, and optional
    ``failing_period_ps`` the shorter period at which the same implementation did not close, bracketing its clock."""
    signoff = record["signoff"]
    values = (signoff["period_ps"], signoff["setup_slack_ns"], signoff["hold_slack_ns"])
    if (any(not _finite(v) for v in values) or values[0] <= 0
            or min(values[1:]) < 0 or values[0] != record["measured_period_ps"]):
        raise ValueError(f"{key}: the simulated period must be the signed-off period with non-negative slack")
    if "io_delay_ps" in signoff and not (_finite(signoff["io_delay_ps"]) and 0 <= signoff["io_delay_ps"] < values[0]):
        raise ValueError(f"{key}: signoff io_delay_ps must be finite, non-negative and shorter than the period")
    if "failing_period_ps" in signoff and not (_finite(signoff["failing_period_ps"])
                                               and 0 < signoff["failing_period_ps"] < values[0]):
        raise ValueError(f"{key}: signoff failing_period_ps must be a positive period shorter than the signed-off one")


def _text(value, field, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key}: {field} must be nonempty text")


def _check_floorplan(record, key):
    """Every record names the floorplan it was implemented on and whether that floorplan is compact.

    Compact means the implementation's placement matches the evaluator's composed compact grid, so its
    measurements describe the mesh the evaluator prices rather than a differently shaped test structure."""
    floorplan = record["floorplan"]
    if not isinstance(floorplan, dict) or type(floorplan.get("compact")) is not bool:
        raise ValueError(f"{key}: floorplan needs a name, a description and a compact flag")
    _text(floorplan.get("name"), "floorplan.name", key)
    _text(floorplan.get("description"), "floorplan.description", key)


def _check_core_area(record, key):
    """Optional core area of a qualified record: value, source and scope, as every quantity.

    ``estimate`` (true or false) says whether the value is derived rather than measured, for example measured cell
    area at a stated placement utilization; ``implemented_die_mm2`` reports the implementation's own die."""
    area = record.get("core_area")
    if area is None:
        return None
    if (not isinstance(area, dict) or not {"value_mm2", "source", "scope", "estimate"} <= set(area)
            or set(area) - {"value_mm2", "source", "scope", "estimate", "implemented_die_mm2"}):
        raise ValueError(f"{key}: core_area has value_mm2, source, scope and estimate, and optionally implemented_die_mm2")
    if not _finite(area["value_mm2"]) or area["value_mm2"] <= 0:
        raise ValueError(f"{key}: core_area.value_mm2 must be a finite positive area")
    if type(area["estimate"]) is not bool:
        raise ValueError(f"{key}: core_area.estimate must be true or false")
    if "implemented_die_mm2" in area and not (_finite(area["implemented_die_mm2"]) and area["implemented_die_mm2"] > 0):
        raise ValueError(f"{key}: core_area.implemented_die_mm2 must be a finite positive area")
    _text(area["source"], "core_area.source", key)
    _text(area["scope"], "core_area.scope", key)
    return area


def _numbers(value, path=""):
    """Paths of every number in a JSON value."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [path]
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _numbers(v, f"{path}.{k}" if path else k)]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _numbers(v, f"{path}[{i}]")]
    return []


def _check_pending(record, key):
    """A pending record reserves a geometry and floorplan whose results are not in yet.

    It carries no measured number at all, so nothing partial can be read from it, and it names what it waits for."""
    _text(record.get("pending"), "pending", key)
    stray = [p for p in _numbers(record) if p not in GEOMETRY_KEYS[1:] + ("macs_per_cycle", "weight_writes_per_cycle")]
    if stray:
        raise ValueError(f"{key}: pending record {record['floorplan']['name']!r} carries numbers at {', '.join(stray)}; "
                         "fill every measured quantity and mark it qualified, or leave them all null")


@lru_cache
def characterization_table():
    """Every implementation record in the table, checked, split into qualified (by geometry) and pending.

    Records share one schema whatever the design. Each names its geometry, its floorplan and its status. A
    qualified record carries post-layout simulated windows, its signoff and optionally a measured core area; a
    pending record carries none of those numbers and is never used by the evaluator."""
    path = resource_path("data", "openroad", CHARACTERIZED)
    try:
        table = json.loads(path.read_text())
        if table["schema_version"] != 2 or not isinstance(table["records"], list):
            raise ValueError("expected schema version 2 and a record list")
        qualified, pending, seen = {}, [], set()
        for record in table["records"]:
            key = (table["platform"], *(record[k] for k in GEOMETRY_KEYS))
            if record["format"] not in FORMATS or any(type(record[k]) is not int or record[k] < 0
                                                      for k in GEOMETRY_KEYS[1:]):
                raise ValueError(f"invalid geometry {key}")
            _check_floorplan(record, key)
            if (key, record["floorplan"]["name"]) in seen:
                raise ValueError(f"duplicate record {key} on floorplan {record['floorplan']['name']!r}")
            seen.add((key, record["floorplan"]["name"]))
            if record["status"] == "pending":
                _check_pending(record, key)
                pending.append({"key": key, "floorplan": record["floorplan"]["name"], "pending": record["pending"]})
                continue
            if record["status"] != "qualified":
                raise ValueError(f"{key}: status must be qualified or pending")
            energy, residual = characterized_window_energy(record)
            _check_signoff(record, key)
            _check_core_area(record, key)
            _text(record["source"], "source", key)
            _text(record["windows_scope"], "windows_scope", key)
            qualified.setdefault(key, []).append(
                {**record, "energy": energy, "mixed_additive_residual_pj_per_cycle": residual})
        selected = {}
        for key, options in qualified.items():
            compact = [r for r in options if r["floorplan"]["compact"]]
            if len(compact) > 1 or (not compact and len(options) > 1):
                raise ValueError(f"{key}: more than one qualified record could apply; at most one compact record, "
                                 "or a single record, per geometry")
            selected[key] = compact[0] if compact else options[0]
        return {"selected": selected, "qualified": qualified, "pending": tuple(pending)}
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"logic.matrix_energy: cannot load data/openroad/{CHARACTERIZED}: {error}") from None


def characterized_energy():
    """The record applied to each geometry: its one compact-floorplan qualified record, else its only one."""
    return characterization_table()["selected"]


def pending_characterizations():
    """Records reserved for results not yet in. A release is not ready while any remains."""
    return characterization_table()["pending"]


def _with_characterized_energy(mesh, platform="nangate45", energy="characterized", clock="auto", area="characterized"):
    """Apply an exactly matching implementation's record to a composed mesh: energies, clock and area separately.

    ``energy`` characterized replaces the composed energies with the record's post-layout simulated energies.
    ``clock`` auto caps the composed compact estimate, which is not signed off, at the period the matching
    implementation was signed off at. ``area`` characterized takes the record's measured core area when it has one
    (only a compact floorplan's area describes the evaluator's mesh); otherwise area stays the composed estimate.
    """
    record = characterized_energy().get((platform, *(mesh[k] for k in GEOMETRY_KEYS)))
    if record is None:
        return mesh
    rows, columns = mesh["rows"], mesh["columns"]
    floorplan = record["floorplan"]
    result = dict(mesh)
    if clock == "auto":
        compact_ghz = mesh["fmax_ghz"]
        capped = min(compact_ghz, 1000 / record["measured_period_ps"])
        result.update({
            "fmax_ghz": capped, "peak_gmac_per_s_at_estimated_clock": capped * rows * columns,
            "reference_clock": {
                "reference_period_ps": record["measured_period_ps"], "estimated_compact_fmax_ghz": compact_ghz,
                "file": f"data/openroad/{CHARACTERIZED}", "signoff": record["signoff"], "floorplan": floorplan,
                "basis": ("The composed clock is a compact-floorplan estimate and is not signed off. It is capped at "
                          f"the period the matching implementation was signed off at, on its {floorplan['name']} "
                          "floorplan."),
            },
            "source": (f"{result['source']} The clock is capped at the {record['measured_period_ps']:,} ps period a "
                       f"matching {mesh['format']} {rows}×{columns} implementation was signed off at."),
        })
    measured_area = record.get("core_area") if floorplan["compact"] else None
    if area == "characterized" and measured_area is not None:
        result.update({
            "area_mm2": measured_area["value_mm2"],
            "characterized_area": {
                "file": f"data/openroad/{CHARACTERIZED}", "value_mm2": measured_area["value_mm2"],
                "estimate": measured_area["estimate"], "source": measured_area["source"],
                "scope": measured_area["scope"], "floorplan": floorplan, "composed_area_mm2": mesh["area_mm2"],
                **({"implemented_die_mm2": measured_area["implemented_die_mm2"]}
                   if "implemented_die_mm2" in measured_area else {}),
            },
            "source": (f"{result['source']} Core area is "
                       + ("estimated from the measured cells of" if measured_area["estimate"] else "the measured core of")
                       + f" a separately implemented {mesh['format']} {rows}×{columns} mesh on a "
                       f"{floorplan['name']} floorplan."),
        })
    if energy != "characterized":
        return result
    composed_energy = {k: mesh[k] for k in ENERGY_FIELDS}
    area_note = (("Its area is estimated from the implementation's measured cells."
                  if result["characterized_area"]["estimate"] else "Its area is the implementation's measured core.")
                 if "characterized_area" in result
                 else "Its area stays with the block composition.")
    return {
        **result, **record["energy"],
        "characterized_energy": {
            "file": f"data/openroad/{CHARACTERIZED}", "power_record_sha256": record["power_record_sha256"],
            "measured_period_ps": record["measured_period_ps"], "signoff": record["signoff"],
            "floorplan": floorplan, "source": record["source"],
            "windows_scope": record["windows_scope"], "limitations": record["limitations"],
            "mixed_additive_residual_pj_per_cycle": record["mixed_additive_residual_pj_per_cycle"],
            "composed_energy": composed_energy,
            "transfer": ("Post-layout simulated per-event energies of the matching implementation are used for the "
                         f"compact mesh. {area_note}"),
        },
        "source": (f"{result['source']} Energy per MAC, weight write and idle cycle and leakage are post-layout "
                   f"simulation estimates of a separately implemented {mesh['format']} {rows}×{columns} mesh of the "
                   f"same geometry on a {floorplan['name']} floorplan (data/openroad/{CHARACTERIZED})."),
    }


def tiling_block_stages(fmt, rows, columns, tile_latency):
    """MAC pipeline depth of the routed library block that tiles a mesh; stock (0) when none or several do."""
    stages = {b["mac_pipeline_stages"] for b in block_library()["blocks"]
              if b["format"] == fmt and b["tile_latency"] == tile_latency
              and not rows % b["rows"] and not columns % b["columns"]}
    return stages.pop() if len(stages) == 1 else STOCK_MAC_STAGES


def _composed(fmt, rows, columns, geometry):
    from noblewoods.backends.mesh_assembly import compose

    if (geometry["tile_rows"], geometry["tile_columns"]) != (1, 1):
        return None
    stages, hop = geometry["mac_pipeline_stages"], geometry["tile_latency"] + 1
    if geometry["output_delay"] not in (None, stages):
        return None
    blocks = [b for b in block_library()["blocks"]
              if b["format"] == fmt and b["tile_latency"] == geometry["tile_latency"]
              and b["mac_pipeline_stages"] == stages and not rows % b["rows"] and not columns % b["columns"]]
    if not blocks:
        return None
    block = max(blocks, key=lambda b: b["rows"] * b["columns"])
    array = compose(block, rows, columns)
    grid_rows, grid_columns = array["grid"]
    kind = f"Rocket Chip fused MAC with {stages} internal registers" if stages else "stock Gemmini MAC"
    validation = next((v for v in block_library().get("validation", [])
                       if v["format"] == fmt and v["mesh"] == [rows, columns]
                       and v["tile_latency"] == geometry["tile_latency"] and v["mac_pipeline_stages"] == stages
                       and v["block_record_sha256"] == block.get("record_sha256")), None)
    return {
        "area_mm2": array["area_mm2"], "area_mm2_cells": array["area_mm2_cells"],
        "energy_pj_per_mac": array["energy_pj_per_mac"],
        "weight_shift_pj_per_write": array["weight_shift_pj_per_write"],
        "weight_shift_internal_pj_per_write": array["weight_shift_internal_pj_per_write"],
        "idle_pj_per_cycle": array["idle_pj_per_cycle"], "leakage_w": array["leakage_w"],
        "internal_pj_per_mac": array["internal_pj_per_mac"],
        "idle_internal_pj_per_cycle": array["idle_internal_pj_per_cycle"],
        "fmax_ghz": array["fmax_ghz"],
        "rows": rows, "columns": columns, "format": fmt, "tile_latency": geometry["tile_latency"],
        "extrapolated": True, "composed": True, "tile_rows": geometry["tile_rows"], "tile_columns": geometry["tile_columns"],
        "mesh_rows": rows, "mesh_columns": columns, "output_delay": stages, "mac_pipeline_stages": stages,
        "fill_drain_cycles": rows * (hop + stages) + (columns - 1) * hop + stages - 1,
        "peak_gmac_per_s_at_estimated_clock": array["fmax_ghz"] * rows * columns,
        "assembly": array, "assembly_command": block["characterize"],
        "assembly_validation": validation,
        "library_block": {"format": fmt, "rows": block["rows"], "columns": block["columns"],
                          "tile_latency": block["tile_latency"], "mac_pipeline_stages": stages,
                          "file": f"data/openroad/{BLOCKS}"},
        "source": (f"Gemmini {fmt} {rows}×{columns}, {kind}, assembled from {grid_rows}×{grid_columns} copies of the "
                   f"routed {block['rows']}×{block['columns']} block in data/openroad/{BLOCKS}; wires between "
                   f"blocks, clock tree and edge registers are priced analytically, power-grid IR drop is not "
                   f"modelled. A new block design is characterized once with: {block['characterize']}"),
    }


def matrix_mesh(fmt, rows, columns, *, tile_rows=STOCK_TILE_SIDE, tile_columns=STOCK_TILE_SIDE,
                tile_latency=STOCK_TILE_DELAY, output_delay=None, mac_pipeline_stages=STOCK_MAC_STAGES,
                energy="characterized", clock="auto", area="characterized"):
    """Select the exact physical configuration recorded in the catalogue.

    For a mesh composed from library blocks with an exactly matching implementation record, ``energy``
    (characterized or composed) chooses its energies, ``clock`` (auto or composed) whether its compact clock
    estimate is capped at that implementation's signed-off period, and ``area`` (characterized or composed) whether
    a compact implementation's measured core area replaces the composed one. Other meshes are unaffected."""
    if energy not in ("characterized", "composed") or clock not in ("auto", "composed") or area not in (
            "characterized", "composed"):
        raise ValueError("matrix energy and area must be characterized or composed, and matrix clock auto or composed")
    catalog = matrix_catalog()
    geometry = {"tile_rows": tile_rows, "tile_columns": tile_columns, "tile_latency": tile_latency,
                "output_delay": output_delay, "mac_pipeline_stages": mac_pipeline_stages}
    choices = []
    delays = (0, mac_pipeline_stages) if output_delay is None and mac_pipeline_stages else (
        STOCK_TILE_DELAY if output_delay is None else output_delay,
    )
    for delay in delays:
        requested = {**geometry, "output_delay": delay}
        for row in catalog["banks"]:
            if row["format"] == fmt and all(row[key] == value for key, value in requested.items()):
                if (row["rows"], row["columns"]) == (rows, columns):
                    return row
                choices.append((row["rows"], row["columns"]))
    composed = _composed(fmt, rows, columns, geometry)
    if composed is not None:
        return _with_characterized_energy(composed, energy=energy, clock=clock, area=area)
    raise ValueError(f"logic.matrix_rows: no qualified Gemmini {fmt} {rows}×{columns} mesh; "
                     f"routed shapes for {geometry} are {choices}, and data/openroad/{BLOCKS} has no block that "
                     f"tiles it. Characterize one with: {CHARACTERIZE_BLOCK}")
