"""Product record for the unmodified OpenRAM 1.2.48 FreePDK45 characterizer."""

import math
import re
from pathlib import PurePath

SCHEMA = "openram-1.2.48-stock-liberty-v2"
WHEEL_SHA256 = "aa3b40f0a1707a6f3aeec48cdc84c741b4119dada03d563996f3a81e62e5fe00"
TT_MODELS = {
    "PMOS_VTG.inc": "c72fa9eff863aa40260e68c3226324e24ee9bbb4825c9ccfd63ee2c76aae44b1",
    "NMOS_VTG.inc": "62b301162a0889e52fd0ce590b9e5b6393a507c96b7a4825e4721143bd9a8197",
}
CORNERS_C = (0, 25, 45, 65, 85, 105, 125)
IDENTITY = {"tech": "freepdk45", "banks": 1, "ports": "1rw", "words": 512, "word_bits": 64,
            "process": "TT", "vdd": 1.0}
CONFIG = {"tech_name": "freepdk45", "word_size": 64, "num_words": 512, "num_banks": 1,
          "num_rw_ports": 1, "num_r_ports": 0, "num_w_ports": 0, "words_per_row": None,
          "analytical_delay": False}
METRICS = ("min_period_ns", "read_delay_ns", "read_pj", "write_pj", "leakage_w")
DEFAULT_GRID = {"load_scales": [0.25, 1, 4], "slew_scales": [0.25, 1, 8]}
PRE_LAYOUT_OPTIONS = {"use_pex": False, "route_supplies": True, "pex_name": None}
# OpenRAM 1.2.48 options.py defaults to nine stages. The FreePDK45 control
# logic requires an odd stage count. The alternate campaign uses eleven.
DEFAULT_DELAY_CHAIN_STAGES = 9
DELAY_CHAIN_STAGES = (DEFAULT_DELAY_CHAIN_STAGES, 11)
TRANSIENT_MODES = {
    "ngspice": {"step_ps": 10, "start_ns": 0, "max_step_ps": 10, "initial_condition": "uic", "method": "gear"},
    "spectre": {"step_ps": 5, "start_ns": 0, "initial_condition": "node", "errpreset": "moderate"},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def artifact(entry):
    name = entry["name"]
    return (isinstance(name, str) and name and name not in (".", "..") and not set(name) & set("/\\\n\r")
            and PurePath(name).name == name and digest(entry["sha256"]))


def active_artifact(entry):
    section = entry["section"]
    return (artifact(entry["file"]) and artifact({**entry["file"], "name": entry["original_name"]})
            and (section is None or isinstance(section, str) and bool(section))
            and isinstance(entry["dependencies"], list) and all(map(active_artifact, entry["dependencies"])))


def grid_matches(actual, scales, scale_unit):
    return (isinstance(scales, list) and len(actual) == len(scales)
            and all(finite_positive(scale) and math.isclose(value, scale * scale_unit, rel_tol=1e-12)
                    for value, scale in zip(actual, scales)))


def validate_runs(runs, native, config):
    access = runs["access"]
    full, trimmed = runs["idle_full"], runs["idle_trimmed"]
    for run, role in [(full, "power"), (trimmed, "power"), *((run, "delay") for run in access)]:
        output = f"{role}_stim.measure" if config["spice_name"] == "spectre" else "timing.lis"
        require(artifact(run["deck"]) and run["deck"]["name"] == f"{role}_stim.sp"
                and digest(run["electrical_sha256"]) and finite_positive(run["period_ns"])
                and run["transient"] == TRANSIENT_MODES[config["spice_name"]]
                and artifact(run["native_output"]) and run["native_output"]["name"] == output
                and all(active_artifact(run[key]) for key in ("circuit", "measurement"))
                and len(run["models"]) == 2 and all(map(active_artifact, run["models"]))
                and run["models"] == full["models"], "missing or inconsistent active stock circuit or model inputs")
    require([(model["original_name"], model["file"]["sha256"]) for model in full["models"]] == list(TT_MODELS.items()),
            "active TT model bytes differ from the pinned stock FreePDK45 models")
    require(full["period_ns"] == trimmed["period_ns"] and
            (full["circuit"] != trimmed["circuit"]) is config["trim_netlist"], "stock idle circuit or window mismatch")
    require(full["circuit"]["original_name"] == "sram.sp" and trimmed["circuit"]["original_name"] ==
            ("trimmed.sp" if config["trim_netlist"] else "sram.sp"), "wrong native pre-layout circuit roles")
    expected = [(slew, load) for slew in native["slew_ns"] for load in native["load_pf"]]
    require(len(access) == len(expected) and all(
        math.isclose(run["slew_ns"], slew, rel_tol=1e-12) and math.isclose(run["load_pf"], load, rel_tol=1e-12)
        and run["period_ns"] == native["power_window_ns"] and run["circuit"] == trimmed["circuit"]
        for run, (slew, load) in zip(access, expected)), "active access stimuli do not match the Liberty grid, window or circuit")
    return full["models"]


def source(scope, simulator):
    return f"OpenRAM 1.2.48 stock FreePDK45 Liberty ({simulator['name']} {simulator['version']}, {scope})"


def measurements(native):
    period, liberty_period = native["power_window_ns"], native["liberty_min_period_ns"]
    idle = native["idle_mw"]
    require(all(map(finite_positive, (period, liberty_period, idle))) and round(period, 3) == liberty_period,
            "native power window, Liberty period or idle power is invalid")
    slews, loads = native["slew_ns"], native["load_pf"]
    for axis in (slews, loads):
        require(bool(axis) and all(map(finite_positive, axis)) and all(a < b for a, b in zip(axis, axis[1:])),
                "native Liberty grid axes must be positive and strictly increasing")
    delays = []
    for edge in ("rise", "fall"):
        rows = native[f"read_delay_{edge}_ns"]
        require(len(rows) == len(slews) and all(len(row) == len(loads) for row in rows),
                "native read delay does not cover the complete slew/load grid")
        delays.extend(value for row in rows for value in row)
    require(all(map(finite_positive, delays)), "native read delays must be positive finite values")
    values = {"min_period_ns": max(period, liberty_period), "read_delay_ns": max(delays), "leakage_w": idle / 1000}
    require(values["read_delay_ns"] <= values["min_period_ns"], "native read delay exceeds the minimum period")
    require(finite_positive(values["leakage_w"]), "native idle power must be positive and finite in watts")
    for access in ("read", "write"):
        powers = [native[f"{access}_{edge}_mw"] for edge in ("rise", "fall")]
        require(all(map(finite_positive, powers)), f"native {access} supply powers must be positive finite values")
        active = math.fsum(power / len(powers) for power in powers)
        incremental = (active - idle) * period
        require(finite_positive(incremental),
                f"native {access} yields {incremental:.9g} pJ above idle "
                f"({active:.9g} mW active, {idle:.9g} mW idle, {period:.9g} ns window); "
                "product access energy must be positive and finite")
        values[f"{access}_pj"] = incremental
    return values


def validate(table, *, crosscheck=False):
    """Check a native record without requiring a simulator."""
    require(table["schema"] == SCHEMA and all(type(table[key]) is type(value) and table[key] == value
                                               for key, value in IDENTITY.items()), "wrong stock Liberty macro or PVT")
    provenance = table["provenance"]
    config, scope, simulator = provenance["configuration"], table["simulation_scope"], provenance["simulator"]
    require(all(type(config[key]) is type(value) and config[key] == value for key, value in CONFIG.items()),
            "wrong stock OpenRAM organization or characterization mode")
    stages = config.get("delay_chain_stages", DEFAULT_DELAY_CHAIN_STAGES)
    require(type(stages) is int and stages in DELAY_CHAIN_STAGES,
            f"stock delay_chain_stages must be one of {DELAY_CHAIN_STAGES}")
    require(simulator["name"] in ("ngspice", "spectre") and config["spice_name"] == simulator["name"]
            and isinstance(simulator["version"], str) and re.fullmatch(r"[^/\\\r\n]+", simulator["version"])
            and simulator["version"].strip() and digest(simulator["binary_sha256"]), "missing simulator identity")
    require(provenance["wheel_sha256"] == WHEEL_SHA256, "wrong OpenRAM wheel")
    require(type(config["trim_netlist"]) is bool and type(config["netlist_only"]) is bool,
            "record the stock trim and layout options")
    require(scope == "pre-layout" and "extracted_netlist" not in provenance
            and all(config[key] is value for key, value in PRE_LAYOUT_OPTIONS.items()),
            "stock Liberty intake requires pre-layout characterization with default supply routing")
    area = table["area_um2"]
    layout = provenance.get("layout")
    require((area is None and layout is None and config["netlist_only"]) or
            (finite_positive(area) and layout is not None and artifact(layout) and not config["netlist_only"]),
            "macro area requires the emitted layout and a positive native Liberty area")
    require(table["source"] == source(scope, simulator), "stock characterization source must state its scope")
    top = table["macro_top"]
    require(isinstance(top, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", top), "invalid stock macro name")
    require(config["output_name"] == top, "stock Liberty and configuration macro names differ")
    if layout:
        dbu = layout["dbu_um"]
        width, height = layout["width_dbu"], layout["height_dbu"]
        require(layout["top"] == top and finite_positive(dbu) and type(width) is type(height) is int
                and min(width, height) > 1 and (width - 1) * (height - 1) * dbu**2 <= area
                <= (width + 1) * (height + 1) * dbu**2, "stock GDS top geometry disagrees with Liberty area")
    corners = (25,) if crosscheck else CORNERS_C
    require(tuple(row["temperature_c"] for row in table["points"]) == corners
            and all(type(row["temperature_c"]) is int for row in table["points"]),
            f"stock campaign requires temperatures {corners}")
    require(config["use_specified_corners"] == [["TT", 1.0, t] for t in corners],
            "record the exact stock temperature campaign")
    previous_idle = 0
    models = None
    for row in table["points"]:
        native, evidence = row["native"], row["evidence"]
        require(all(artifact(evidence[key]) for key in ("liberty", "native_log", "config")),
                "incomplete corner artifact identities")
        require(evidence["liberty"]["name"] == f"{top}_TT_1p0V_{row['temperature_c']}C.lib",
                "Liberty filename disagrees with stock corner identity")
        # FreePDK45 1.2.48 tech.spice uses 0.005 ns rise and 0.2091 fF DFF input cap.
        require(grid_matches(native["slew_ns"], config["slew_scales"], 0.005)
                and grid_matches(native["load_pf"], config["load_scales"], 0.2091 / 1000),
                "Liberty grid disagrees with the stock input configuration")
        current_models = validate_runs(evidence["runs"], native, config)
        require(models is None or current_models == models, "stock corners use different TT models")
        models = current_models
        for key, value in measurements(native).items():
            require(finite_positive(row[key]) and row[key] == value, f"{key} disagrees with its native measurement")
        require(row["leakage_w"] > previous_idle, "stock leakage must increase across the measured temperatures")
        previous_idle = row["leakage_w"]


COMPOSITE_SCHEMA = "openram-1.2.48-stock-composite-v1"
COMPOSITE_SOURCE = ("OpenRAM 1.2.48 stock FreePDK45 Liberty timing, exact enabled Spectre {version} access-window "
                    "supply power and initialized Spectre DC idle (pre-layout)")
ACCESS_WINDOW_BASIS = ("total supply energy over one stock access cycle of the trimmed characterization circuit, "
                       "including that circuit's idle draw")
CHARGED_ACCESS_BASIS = "unadjusted enabled access-window total supply energy"
COMPOSITE_IDLE_BASIS = ("initialized full-array DC standby power; the measured access window already includes "
                        "the trimmed circuit's idle draw")
COMPOSITE_EVIDENCE = ("stock_liberty", "liberty", "native_log", "access_output", "access_invocation",
                      "access_deck", "access_solver", "dc_full", "dc_trimmed", "dc_full_log", "dc_trimmed_log",
                      "dc_full_solver", "dc_trimmed_solver")
DC_CELLS = {"full": 33800, "trimmed": 1796}


def composite_rows(table):
    """Return total enabled window energy and separately measured full-array standby power."""
    require(table["schema"] == COMPOSITE_SCHEMA and all(type(table[key]) is type(value) and table[key] == value
                                                         for key, value in IDENTITY.items()),
            "wrong composite stock SRAM macro or PVT")
    provenance, simulator = table["provenance"], table["provenance"]["simulator"]
    config = provenance["configuration"]
    require(all(type(config[key]) is type(value) and config[key] == value for key, value in CONFIG.items())
            and config["delay_chain_stages"] == 11 and config["trim_netlist"] is True
            and config["spice_name"] == simulator["name"] == "spectre"
            and config["use_specified_corners"] == [["TT", 1.0, t] for t in CORNERS_C]
            and all(config[key] is value for key, value in PRE_LAYOUT_OPTIONS.items()),
            "wrong composite stock SRAM characterization configuration")
    require(provenance["wheel_sha256"] == WHEEL_SHA256 and isinstance(simulator["version"], str)
            and re.fullmatch(r"[^/\\\r\n]+", simulator["version"]) and digest(simulator["binary_sha256"])
            and provenance["dc_simulator"] == {key: simulator[key] for key in ("name", "version")}
            and provenance["access_model_sha256"] == TT_MODELS
            and all(digest(provenance[key]) for key in ("native_manifest_sha256", "native_receipt_sha256")),
            "missing pinned stock campaign, models or Spectre identity")
    require(table["simulation_scope"] == "pre-layout" and table["area_um2"] is None
            and table["source"] == COMPOSITE_SOURCE.format(version=simulator["version"])
            and table["access_energy_basis"] == ACCESS_WINDOW_BASIS
            and table["charged_access_basis"] == CHARGED_ACCESS_BASIS
            and table["idle_power_basis"] == COMPOSITE_IDLE_BASIS, "composite basis or scope differs")
    top = table["macro_top"]
    require(isinstance(top, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", top) and config["output_name"] == top,
            "invalid composite macro name")
    require(tuple(row["temperature_c"] for row in table["points"]) == CORNERS_C
            and all(type(row["temperature_c"]) is int for row in table["points"]),
            f"composite stock SRAM requires temperatures {CORNERS_C}")
    rows, previous = [], 0
    for row in table["points"]:
        t, evidence, dc = row["temperature_c"], row["evidence"], row["dc"]
        require(all(artifact(evidence[key]) for key in COMPOSITE_EVIDENCE)
                and evidence["liberty"]["name"] == evidence["stock_liberty"]["name"]
                == f"{top}_TT_1p0V_{t}C.lib" and evidence["liberty"]["sha256"] != evidence["stock_liberty"]["sha256"],
                f"incomplete composite artifact identities at {t} °C")
        window, liberty_period = row["window_ns"], row["liberty_min_period_ns"]
        require(all(map(finite_positive, (window, liberty_period, row["read_delay_ns"])))
                and round(window, 3) == liberty_period and row["min_period_ns"] == max(window, liberty_period)
                and row["read_delay_ns"] <= row["min_period_ns"], f"invalid stock timing at {t} °C")
        for kind, cells in DC_CELLS.items():
            require(dc[f"{kind}_vdd_v"] == IDENTITY["vdd"] and finite_positive(-dc[f"{kind}_current_a"])
                    and dc[f"{kind}_cells"] == cells and dc[f"{kind}_wrong_cells"] == 0
                    and digest(dc[f"{kind}_circuit_sha256"]) and digest(dc[f"{kind}_deck_sha256"]),
                    f"invalid initialized {kind} DC idle at {t} °C")
        full_w = -dc["full_current_a"] * dc["full_vdd_v"]
        trimmed_w = -dc["trimmed_current_a"] * dc["trimmed_vdd_v"]
        require(row["leakage_w"] == full_w and trimmed_w < full_w and full_w > previous,
                f"full-array DC idle must bind the supply and rise with temperature at {t} °C")
        previous = full_w
        charged = {}
        for access in ("read", "write"):
            arcs = row["access_mw"]
            enabled = [arcs[f"{access}{bit}_power0"] for bit in (1, 0)]
            disabled = [arcs[f"disabled_{access}{bit}_power0"] for bit in (1, 0)]
            require(all(map(finite_positive, (*enabled, *disabled))), f"invalid raw {access} power at {t} °C")
            total = math.fsum(enabled) / 2 * window
            require(math.isclose(row[f"{access}_window_pj"], total, rel_tol=1e-12, abs_tol=0),
                    f"{access} window energy disagrees with the enabled raw supply power at {t} °C")
            charged[f"{access}_pj"] = row[f"{access}_window_pj"]
            require(total > trimmed_w * 1000 * window,
                    f"{access} window total does not exceed the characterized circuit's idle at {t} °C")
        rows.append({"temperature_c": t, "window_ns": window, "min_period_ns": row["min_period_ns"],
                     "read_delay_ns": row["read_delay_ns"],
                     **charged, "leakage_w": full_w})
    return rows
