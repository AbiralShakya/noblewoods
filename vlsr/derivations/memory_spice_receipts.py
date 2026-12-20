"""Qualify and compare SRAM transient receipts at a common stimulus and RC boundary."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# These immutable legacy receipts lack card and deck fingerprints. Their recorded
# comparisons qualify only the archived scope and cannot pair with a current run.
LEGACY_RECEIPTS = {
    "01a42429ec621e9126470f6283b81e362ae2ac867422d2865b0ac4959e34f61e",
    "0dbe5afe6e10971d50bd6ee0c3d5e65dabc956242c35f301878966a849b5c620",
    "86cd47dc7ade5a2f147e3aa04da6b7d7b85b1335832ac7b466ac6150c5533001",
    "d58be7a106e7ce23f9d9c4786e25b2ca0a1aac170bbca3a4f509e3bc0f9dae3a",
    "9d1e1e112a6276392234afa99ba1629aad4a8d3a5813997b6c60b8bca657beb9",
    "13fa851c6599f9d2ac5a03e7877ed51adf1d34768289d965cfa6fa3c7503cd2f",
}


def spice_runs(directory: Path) -> List[Dict[str, Any]]:
    out = []
    paths = sorted(directory.glob("*.spice_*.json")) + sorted(directory.glob("*/receipt.json"))
    for path in paths:
        try:
            raw = path.read_bytes()
            run = json.loads(raw)
            if not isinstance(run, dict):
                raise ValueError("expected a receipt object")
        except (OSError, ValueError) as exc:
            run, raw = {"parse_error": str(exc)}, b""
        out.append({**run, "receipt_name": path.relative_to(directory).as_posix(),
                    "legacy_archive": hashlib.sha256(raw).hexdigest() in LEGACY_RECEIPTS,
                    "_artifact_dir": path.parent})
    return out


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _artifact_netlist(run):
    from physical.openram import intra_macro_wires as bench

    directory = run.get("_artifact_dir")
    if not isinstance(directory, Path):
        raise ValueError("missing staged bench, netlist and model cards")
    cards = run.get("card_sha256")
    if not isinstance(cards, dict) or cards.keys() != set(bench.MODEL_CARDS):
        raise ValueError("missing model-card hashes")
    netlist_hash = run["inserted_netlist_sha256"]
    if (netlist_hash == run["netlist_sha256"]) != (run["variant"] == "base"):
        raise ValueError("base must retain the original netlist and wired arms must change it")

    def checked_bytes(name, digest):
        try:
            data = (directory / name).read_bytes()
        except OSError as exc:
            raise ValueError(f"cannot read staged {name}") from exc
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"staged {name} does not match its digest")
        return data

    for name in bench.MODEL_CARDS:
        checked_bytes(name, cards[name])
    netlist = checked_bytes("sram.sp", netlist_hash).decode()
    actual = checked_bytes("bench.cir", run["deck_sha256"])
    ports = bench.top_ports(netlist, run["top"])
    expected, stimulus = bench.bench(Path("sram.sp"), run["top"], ports, bench.MODEL_CARDS,
                                    run["period_ns"], run["edge_ps"], run["vdd"], run["window_shift"],
                                    run["temp_c"], run["dout_load_ff"])
    if (actual != expected.encode() or run["bench_sha256"] != run["deck_sha256"]
            or run["stimulus"] != json.loads(json.dumps(stimulus))):
        raise ValueError("staged bench or stimulus differs from the declared setup")
    return netlist


def _check_wired_netlist(base, wire):
    from physical.openram import intra_macro_wires as bench

    run, _, netlist = wire
    base_netlist = base[2]
    expected = bench.insert_wires(base_netlist, run["top"], run["segments"], run["counts"],
                                  bitlines_only=run["variant"] == "wire_bl")
    if netlist != expected:
        raise ValueError("staged wired netlist differs from the RC insertion into the matched base")


def _receipt_issue(run, estimates):
    if run.get("parse_error"):
        return run["parse_error"]
    if run.get("returncode") != 0 or (not run.get("legacy_archive") and run.get("bench_ok") is not True):
        return "simulation did not produce a qualified receipt"
    variant = run.get("variant")
    if variant not in ("base", "wire", "wire_bl"):
        return "unknown wire variant"
    for key in ("macro", "top", "ngspice_version", "netlist_sha256"):
        if not isinstance(run.get(key), str) or not run[key]:
            return f"missing {key}"
    for key in ("period_ns", "edge_ps", "dout_load_ff", "window_shift", "vdd", "temp_c"):
        if not _finite(run.get(key)):
            return f"invalid {key}"
    if run["period_ns"] <= 0 or not 0 < run["edge_ps"] < 500 * run["period_ns"] or run["vdd"] <= 0 or run["dout_load_ff"] < 0:
        return "invalid period, edge or voltage"
    legacy = run.get("legacy_archive") is True
    if not legacy:
        if run.get("status") != "complete":
            return "simulation receipt is not marked complete"
        for key in ("bench_sha256", "tool_sha256", "deck_sha256", "inserted_netlist_sha256", "netlist_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", str(run.get(key))):
                return f"missing or invalid {key}"
    stimulus = run.get("stimulus")
    cycles = run.get("cycles")
    if not isinstance(stimulus, dict) or not isinstance(cycles, list):
        return "missing stimulus or cycles"
    if not legacy and stimulus.get("delay_reference") != "falling_edge":
        return "expected a falling-edge delay reference"
    expected, measures = stimulus.get("expected_dout0"), stimulus.get("meas")
    if not isinstance(expected, dict) or not isinstance(measures, dict) or len(measures) != len(cycles):
        return "missing cycle definitions"
    ops = {"r": 0, "w": 0, "read zero": 0}
    for index, cycle in enumerate(cycles):
        if not isinstance(cycle, dict):
            return "invalid cycle record"
        k, op = cycle.get("cycle"), cycle.get("op")
        if k != index:
            return "missing or duplicate cycle index"
        definition = measures.get(f"q{k}")
        if not isinstance(definition, dict) or any(cycle.get(key) != value for key, value in definition.items()):
            return "cycle record differs from recorded stimulus"
        if op == "idle" and legacy:
            continue
        if op not in ("r", "w", "idle"):
            return f"cycle {k}: unknown operation"
        if not all(_finite(cycle.get(key)) for key in ("energy_pj", "energy_pj_window_plus_quarter")):
            return f"cycle {k}: missing energy window"
        if op == "idle":
            continue
        ops[op] += 1
        if op == "w":
            continue
        target = expected.get(str(k))
        if (target not in (0, 1) or target != cycle.get("expected") or cycle.get("correct") is not True
                or not all(_finite(cycle.get(key)) for key in ("dout0", "bl_min", "br_min"))
                or abs(cycle["dout0"] - run["vdd"] * target) >= 0.25 * run["vdd"]):
            return f"cycle {k}: missing or failed read strobe or bitline probes"
        if target == 0:
            ops["read zero"] += 1
            delay = cycle.get("clk_to_dout_ns")
            half = run["period_ns"] / 2
            low, high = (half, 2 * half) if legacy else (0, half)
            if (not _finite(delay) or not low < delay < high or
                    (not legacy and (not _finite(cycle.get("dout0_at_fall")) or cycle["dout0_at_fall"] <= run["vdd"] / 2))):
                return f"cycle {k}: missing or out-of-window read-zero delay"
    if not all(ops.values()):
        return "missing read-zero, read, or write cycles"
    pred = estimates.get(run["macro"])
    if pred is None:
        return "no matching geometric estimate"
    if any(run.get(key) != pred[key] for key in ("cell", "counts", "netlist_sha256", "vdd")):
        return "geometry, base netlist, or voltage differs from estimate"
    if variant == "base":
        return "base variant has inserted RC" if run.get("segments") is not None else None
    segment = run.get("segments")
    keys = ("bl_r_ohm", "bl_c_ff") if variant == "wire_bl" else (
        "bl_r_ohm", "bl_c_ff", "wl_r_ohm", "wl_c_ff", "ctrl_c_ff")
    if not isinstance(segment, dict) or not all(
        _finite(segment.get(k)) and math.isclose(segment[k], pred["segments"][k], rel_tol=5e-7)
        for k in keys
    ):
        return "inserted RC differs from estimated RC"
    return None


def pair_runs(rows, runs):
    settings = ("macro", "netlist_sha256", "period_ns", "edge_ps", "window_shift", "vdd", "temp_c",
                "dout_load_ff", "ngspice_version", "top", "legacy_archive", "bench_sha256", "tool_sha256",
                "stimulus", "card_sha256")
    groups, statuses = {}, []
    for run in runs:
        issue = _receipt_issue(run, rows)
        netlist = None
        if not issue and not run.get("legacy_archive"):
            try:
                netlist = _artifact_netlist(run)
            except ValueError as exc:
                issue = str(exc)
        status = {"receipt": run.get("receipt_name"), "variant": run.get("variant"),
                  "basis": "legacy archive" if run.get("legacy_archive") else "versioned bench"}
        statuses.append(status)
        if issue:
            status.update(status="rejected", detail=issue)
            continue
        key = json.dumps([run.get(field) for field in settings], sort_keys=True)
        groups.setdefault(key, []).append((run, status, netlist))
    pairs = []
    for group in groups.values():
        arms = {item[0]["variant"]: item for item in group}
        if len(arms) != len(group):
            for _, status, _ in group:
                status.update(status="rejected", detail="duplicate variant for the same bench")
            continue
        base = arms.get("base")
        if base and base[2] is not None:
            for variant, item in list(arms.items()):
                if variant == "base":
                    continue
                try:
                    _check_wired_netlist(base, item)
                except (KeyError, ValueError) as exc:
                    item[1].update(status="rejected", detail=str(exc))
                    del arms[variant]
        if "base" not in arms or len(arms) < 2:
            for _, status, _ in arms.values():
                status.update(status="unpaired", detail="no matching base or wired arm")
        else:
            for _, status, _ in arms.values():
                status.update(status="paired")
            pairs.append({variant: item[0] for variant, item in arms.items()})
    return pairs, statuses


def _cycle_means(run: Dict[str, Any], key: str = "energy_pj") -> Dict[str, Any]:
    """Cycle means, with the archived read-zero delays referenced to the falling edge."""
    rd = [c for c in run["cycles"] if c["op"] == "r"]
    wr = [c for c in run["cycles"] if c["op"] == "w"]
    half = run["period_ns"] / 2.0 if run.get("legacy_archive") else 0.0
    return {"read_pj": _mean([c[key] for c in rd]), "write_pj": _mean([c[key] for c in wr]),
            "read_spread_pj": (max(c[key] for c in rd) - min(c[key] for c in rd)) if rd else None,
            "write_spread_pj": (max(c[key] for c in wr) - min(c[key] for c in wr)) if wr else None,
            "clk_to_dout_ns": _mean([c["clk_to_dout_ns"] - half for c in rd
                                     if c.get("expected") == 0 and c.get("clk_to_dout_ns") is not None]),
            "bl_min_v": max((min(c["bl_min"], c["br_min"]) for c in rd
                             if c.get("bl_min") is not None and c.get("br_min") is not None), default=None),
            "all_reads_correct": all(c.get("correct") for c in rd)}


def spice_check(rows: Dict[str, Dict[str, Any]], pairs) -> List[Dict[str, Any]]:
    """Wire increment measured by ngspice (wire run minus base run, same bench) vs the full-swing estimate."""
    out = []
    for pair in pairs:
        if "base" not in pair or "wire" not in pair:
            continue
        base = pair["base"]
        name, period, edge = base["macro"], base["period_ns"], base["edge_ps"]
        rec = {"macro": name, "period_ns": period, "edge_ps": edge, "ngspice": pair["wire"]["ngspice_version"]}
        for win, key, shift in (("primary_window", "energy_pj", 0.0),
                                ("shifted_quarter", "energy_pj_window_plus_quarter", 0.25)):
            b, w = _cycle_means(pair["base"], key), _cycle_means(pair["wire"], key)
            rec[win] = {"offset_cycles": base["window_shift"] + shift,
                        "base": b, "wire": w, "d_read_pj": w["read_pj"] - b["read_pj"],
                        "d_write_pj": w["write_pj"] - b["write_pj"]}
        pred = rows.get(name)
        if pred:
            rec["predicted_added_pj"] = pred["e_added_pj"]
            e2e = rec["primary_window"]
            rec["read_ratio_measured_over_predicted"] = e2e["d_read_pj"] / pred["e_added_pj"]
            rec["write_ratio_measured_over_predicted"] = e2e["d_write_pj"] / pred["e_added_pj"]
            rec["predicted_dt_sense_ps"] = pred["t_sense_added_ps"]
            if e2e["wire"]["clk_to_dout_ns"] is not None and e2e["base"]["clk_to_dout_ns"] is not None:
                rec["measured_dt_dout_ps"] = (e2e["wire"]["clk_to_dout_ns"] - e2e["base"]["clk_to_dout_ns"]) * 1e3
        out.append(rec)
    return out


def bitlines_only_check(rows: Dict[str, Dict[str, Any]], pairs) -> List[Dict[str, Any]]:
    """Bitline ladders alone (variant wire_bl) minus the base run, same bench: the bitline energy and the read-0 delay
    the estimate predicts for exactly that wire."""
    out = []
    for pair in pairs:
        if "base" not in pair or "wire_bl" not in pair:
            continue
        base = pair["base"]
        name, period, edge = base["macro"], base["period_ns"], base["edge_ps"]
        if name not in rows:
            continue
        b, w = _cycle_means(pair["base"]), _cycle_means(pair["wire_bl"])
        pred = rows[name]
        out.append({"macro": name, "period_ns": period, "edge_ps": edge, "ngspice": pair["wire_bl"]["ngspice_version"],
                    "d_read_pj": w["read_pj"] - b["read_pj"], "d_write_pj": w["write_pj"] - b["write_pj"],
                    "offset_cycles": base["window_shift"], "predicted_bitline_pj": pred["e_bitlines_pj"],
                    "dt_dout_ps": (w["clk_to_dout_ns"] - b["clk_to_dout_ns"]) * 1e3,
                    "predicted_dt_ps": pred["t_sense_added_ps"],
                    "all_reads_correct": b["all_reads_correct"] and w["all_reads_correct"]})
    return out
