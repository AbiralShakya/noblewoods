"""A machine built of somebody's own tables and of nothing else, for ``vlsr.study``.

    chip = tables("phone", die={...}, array={...}, lanes={...}, sram={...}, memory={...})
    base = vlsr.study(chip, "qwen3_5_2b", users=1, context=2048)
    base.change(chip={"arrays": 3})                         # the same knobs as our own designs, where a table has the number
    base.change(chip={"shared_sram.size": "8MiB"})

Matrix arrays, vector lanes, one SRAM and one memory outside the die. Every number is asked for (``ASKED``); none of our process pack is used, so nothing here is at 45 nm. What the engine
decides by itself, and no table states, is listed in ``rows``. For a machine with more levels, networks or a nest of its own, see docs/YOUR_MACHINE.md.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping

from vlsr.study_parts import KINDS, SRAM, PartError, _sram

OPS = ("fma", "add", "mul", "compare", "max", "reduce", "convert", "rotate", "div", "exp", "rsqrt")
_ABOUT = {"name": ("", "what it is"), "source": ("", "where its numbers come from"), "kind": ("", " | ".join(KINDS))}
ASKED = {
    "die": {"area_mm2": ("mm2", "the room for all of this"), "other_mm2": ("mm2", "controllers, wires and what else is on it"), "clock_ghz": ("GHz", "arrays, lanes and SRAM together")},
    "array": {"count": ("arrays", "how many"), "rows": ("rows", "inputs summed down a column"), "columns": ("columns", "outputs at once"), "load_rows": ("rows a clock", "weights loaded into one array"), "area_mm2": ("mm2", "one array"),
              "mac_pj": ("pJ", "one INT8 multiply and add"), "load_pj": ("pJ", "one weight written into its register"), "clock_pj": ("pJ a clock", "one array with nothing to do"), "leakage_w": ("W", "one array")},
    "lanes": {"count": ("lanes", "how many"), "area_mm2": ("mm2", "one lane"), "clock_pj": ("pJ a clock", "one lane with nothing to do"), "leakage_w": ("W", "one lane"),
              "rate": ("results a clock", f"of one lane, for each of {', '.join(OPS)}"), "pj": ("pJ a result", f"for each of {', '.join(OPS)}")},
    "sram": {"size": ("bytes", "all of it"), "macros_a_clock": ("macros", "how many work at once"), "wire_pj": ("pJ a bit", "from a macro to the arrays"), "wire_ns": ("ns", "the same way"), **{k: v[:2] for k, v in SRAM.items()}},
    "memory": {"capacity": ("bytes", "all of it"), "bytes_per_s": ("bytes a second", "at the pins"), "read_pj_bit": ("pJ a bit", "device, pins and controller"), "write_pj_bit": ("pJ a bit", "the same"), "latency_ns": ("ns", "to the first byte"),
               "standby_w": ("W", "with nothing to do"), "streaming": ("share of the pins", "long reads"), "random": ("share of the pins", "scattered reads"), "granule": ("bytes", "one access")},
}
# knob -> (table, field)
KNOBS = {"arrays": ("array", "count"), "array.rows": ("array", "rows"), "array.columns": ("array", "columns"), "array.load_rows": ("array", "load_rows"), "lanes": ("lanes", "count"),
         "shared_sram.size": ("sram", "size"), "shared_sram.ports": ("sram", "macros_a_clock"), "local_sram.clocks": ("sram", "more_clocks"), "clock": ("die", "clock_ghz"), "memory.bandwidth": ("memory", "bytes_per_s")}


def tables(name: str, *, die: Mapping[str, Any], array: Mapping[str, Any], lanes: Mapping[str, Any], sram: Mapping[str, Any], memory: Mapping[str, Any]) -> Dict[str, Any]:
    """The machine, each table checked: a number that is missing is asked for by name."""
    from vlsr import knobs
    given = {"die": die, "array": array, "lanes": lanes, "sram": sram, "memory": memory}
    out: Dict[str, Any] = {}
    for table, row in given.items():
        asked = {**ASKED[table], **_ABOUT}
        missing = [f"{k} ({v[1]}{', ' + v[0] if v[0] else ''})" for k, v in asked.items() if row.get(k) in (None, "")]
        missing += [f"{k}.{op}" for k in ("rate", "pj") if table == "lanes" and isinstance(row.get(k), Mapping) for op in OPS if op not in row[k]]
        if missing:
            raise PartError(f"{table}: not stated: {'; '.join(missing)}. Nothing is filled in for you")
        if unknown := sorted(set(row) - {*asked, *(("word_bits", "cycle_ns", "corner") if table == "sram" else ())}):
            raise PartError(f"{table}: {', '.join(unknown)}: not a quantity of this table; it has {', '.join(ASKED[table])}")
        if row["kind"] not in KINDS:
            raise PartError(f"{table}: kind {row['kind']!r} is not one of {', '.join(KINDS)}")
        out[table] = copy.deepcopy(dict(row))
        for k in ("size", "capacity"):
            if k in row:
                try:
                    out[table][k] = knobs.parse_size(row[k], f"{table}: {k}")
                except knobs.KnobError as error:
                    raise PartError(str(error)) from None
        for k, v in out[table].items():
            for each in v.values() if isinstance(v, Mapping) else [v] if k not in (*_ABOUT, "corner") else []:
                if isinstance(each, bool) or not isinstance(each, (int, float)) or not math.isfinite(each) or each < 0:
                    raise PartError(f"{table}: {k}: expected a number, got {each!r}")
    macro = _sram({k: v for k, v in out["sram"].items() if k in SRAM or k in ("word_bits", "cycle_ns", "corner", *_ABOUT)})
    out["sram"].update({k: macro[k] for k in ("word_bits", "cycle_ns", "corner")}, assumed=macro["assumed"], more_clocks=0)
    out["die"]["given_ghz"] = out["die"]["clock_ghz"]
    return {"name": name, "tables": out}


def is_tables(chip: Any) -> bool:
    return isinstance(chip, Mapping) and "tables" in chip


def parts_mm2(chip: Mapping[str, Any]) -> Dict[str, float]:
    t = chip["tables"]
    return {"arrays": t["array"]["count"] * t["array"]["area_mm2"], "vector lanes": t["lanes"]["count"] * t["lanes"]["area_mm2"], "SRAM": t["sram"]["size"] / t["sram"]["capacity"] * t["sram"]["area_mm2"], "other": t["die"]["other_mm2"]}


def die(chip: Mapping[str, Any]) -> Dict[str, Any]:
    parts = parts_mm2(chip)
    return {"used_mm2": sum(parts.values()), "of_mm2": chip["tables"]["die"]["area_mm2"], "parts": parts}


def rows(chip: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every number of every table with its source, and what no table says."""
    out = [{"input": f"{table}.{k}", "value": row[k], "unit": ASKED[table][k][0], "source": "not stated" if k in row.get("assumed", ()) else row["source"], "rests_on": row["kind"]} for table, row in chip["tables"].items() if table in ASKED for k in ASKED[table]]
    out += [{"input": f"sram.{k}", "value": chip["tables"]["sram"][k], "source": "64 bits, one access at a time, no corner to add", "rests_on": "assumed, not stated"} for k in chip["tables"]["sram"]["assumed"]]
    told = {"formats": "weights, activations, caches and every product INT8, attention's too; partial sums INT32; recurrent state as the model has it; lanes FP32", "schedule": "operations one after another; the planner of the engine chooses tiles and where tensors live", "banks": "no two accesses to the SRAM meet in one bank",
            "wires": "no contention on the way from the memory to the arrays", "clocks": "nothing is gated: arrays and lanes draw their clock power all step long"}
    return out + [{"input": k, "value": v, "source": "the engine", "rests_on": "chosen"} for k, v in told.items()]


def hardware(chip: Mapping[str, Any]) -> Dict[str, Any]:
    """The rows the engine reads (docs/YOUR_MACHINE.md), from the tables."""
    t = chip["tables"]
    room = die(chip)
    if room["used_mm2"] > room["of_mm2"] * (1 + 1e-9):
        raise ValueError(f"the die needs {room['used_mm2']:.2f} mm² and has {room['of_mm2']:g} (" + ", ".join(f"{k} {v:.2f}" for k, v in room["parts"].items()) + ")")
    a, v, s, m, clock = (dict(t[k]) if isinstance(t[k], Mapping) else t[k] for k in ("array", "lanes", "sram", "memory", "die"))
    clock = clock["clock_ghz"]
    if curve := t.get("curve"):
        from vlsr.study_parts import on_curve
        energy, leakage = on_curve(curve, clock)
        for row, names in ((a, ("mac_pj", "load_pj", "clock_pj")), (v, ("clock_pj",)), (s, ("read_pj", "write_pj", "wire_pj"))):
            row.update({k: row[k] * energy for k in names}, leakage_w=row["leakage_w"] * leakage)
        v["pj"] = {k: x * energy for k, x in v["pj"].items()}
    elif clock != t["die"].get("given_ghz", clock):
        raise ValueError(f"clock: the tables are for {t['die']['given_ghz']:g} GHz; give a power curve to run at {clock:g}: replace('power curve', ...)")
    macros = s["size"] / s["capacity"]
    if macros != int(macros) or s["macros_a_clock"] > macros:
        raise ValueError(f"sram: {s['size']:,} bytes are {macros:g} macros of {s['capacity']:,}, and {s['macros_a_clock']:g} work at once")
    rate = s["macros_a_clock"] * s["ports"] * s["word_bits"] / 8 * clock * 1e9 / max(1, math.ceil(s["cycle_ns"] * clock - 1e-9))
    said = lambda row: f"{row['name']}: {row['source']} ({row['kind']})"
    memory = [
        {"name": "sram", "capacity": s["size"], "bandwidth": rate, "energy_pj_per_bit": s["read_pj"] / s["word_bits"] + s["wire_pj"], "write_energy_pj_per_bit": s["write_pj"] / s["word_bits"] + s["wire_pj"],
         "latency_ns": s["access_ns"] + s["wire_ns"] + s["more_clocks"] / clock, "write_latency_ns": s["access_ns"] + s["wire_ns"] + s["more_clocks"] / clock, "area_mm2": room["parts"]["SRAM"], "leakage_w": macros * s["leakage_w"], "technology": "sram", "stream_efficiency": 1.0,
         "random_access_efficiency": 1.0, "access_granularity_bytes": s["word_bits"] / 8, "io_included": False, "location": "on_die", "scope": "per_chip", "staged_through": [], "source": said(s)},
        {"name": "dram", "capacity": m["capacity"], "bandwidth": m["bytes_per_s"], "energy_pj_per_bit": m["read_pj_bit"], "write_energy_pj_per_bit": m["write_pj_bit"], "latency_ns": m["latency_ns"], "write_latency_ns": m["latency_ns"],
         "area_mm2": 0.0, "leakage_w": m["standby_w"], "technology": "dram", "stream_efficiency": m["streaming"], "random_access_efficiency": m["random"], "access_granularity_bytes": m["granule"], "io_included": True,
         "location": "off_package", "scope": "per_chip", "staged_through": [], "source": said(m)}]
    compute = [
        {"name": "mxu", "kind": "systolic", "count": a["count"], "shape": [a["rows"], a["columns"]], "freq_ghz": clock, "clock_pj_per_cycle": a["clock_pj"] * a["count"], "macs_per_pe_per_cycle": {"int8": 1}, "energy_pj_per_mac": {"int8": a["mac_pj"]},
         "weight_load_pj_per_pe": {"int8": a["load_pj"]}, "accumulator_fmt": {"int8": "int32"}, "dataflow": "weight_stationary", "fold_pipelining": "pipelined", "weight_load_rows_per_cycle": a["load_rows"], "weight_load_mode": "broadcast",
         "area_mm2": room["parts"]["arrays"], "leakage_w": a["leakage_w"] * a["count"], "source": said(a)},
        {"name": "vpu", "kind": "vector", "count": 1, "freq_ghz": clock, "clock_pj_per_cycle": v["clock_pj"] * v["count"], "flops_per_cycle": 2 * v["count"], "vector_rates": {k: v["rate"][k] * v["count"] for k in OPS}, "energy_pj_per_vector_op": dict(v["pj"]),
         "energy_pj_per_flop": v["pj"]["fma"] / 2, "executes": ["vector", "gather"], "area_mm2": room["parts"]["vector lanes"], "leakage_w": v["leakage_w"] * v["count"], "source": said(v)}]
    overlap = {k: True for k in ("softmax", "norm", "activation", "elementwise")}
    hw = {"name": chip["name"], "tech": "", "compute": compute, "memory": memory, "links": {}, "package": {"kind": "2d", "area_mm2": room["of_mm2"]}, "fusion": {"patterns": [], "overlap": overlap, "source": "no kernels are fused"},
          "system": {"chips": 1}, "source": "tables given to vlsr.study", "meta": {"residency": {"allowed_classes": {"sram": ["activation", "kv_cache", "recurrent_state"]}}}}
    return {"hardware": hw, "workload": {"precision": {k: "int8" for k in ("weights", "activations", "kv_cache", "compute")}, "build": {"attention_compute_fmt": "int8"}}, **({"options": dict(chip["options"])} if chip.get("options") else {})}
