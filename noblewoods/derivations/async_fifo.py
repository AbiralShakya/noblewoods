"""Recompute the archival Nangate45 Cummings FIFO observations.

These comparisons apply to the registered-flag Cummings circuit. The runtime
PULP FIFO has its own mapped provenance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from noblewoods._resources import resource_path

JSON_PATH = resource_path("data", "derivations", "async_fifo.json")


def _record():
    from noblewoods.techpack import data_file

    return json.loads(data_file("openroad.async_fifo").read_text())


def predicted_rate(depth: int, write_ghz: float, read_ghz: float) -> float:
    """Words per ns: one per slower cycle, unless the depth cannot cover the mean pointer round trip."""
    from noblewoods.clock_domains import _FIFO_LATENCY_PERIODS

    round_trip_ns = _FIFO_LATENCY_PERIODS * (1 / write_ghz + 1 / read_ghz)
    return min(write_ghz, read_ghz, depth / round_trip_ns)


def rate_check() -> List[Dict[str, Any]]:
    from noblewoods.clock_domains import fifo_depth

    rows = []
    for point in _record()["points"]:
        if point["bits"] != 64:
            continue        # the stream timing does not depend on width; 8-bit rows are identical
        for stream in point["streams"].values():
            w, r = stream["write_clock_ghz"], stream["read_clock_ghz"]
            measured = 1e3 / stream["ready"]["ps_per_word"]
            rows.append({"depth": point["depth"], "write_ghz": w, "read_ghz": r,
                         "derived_depth": fifo_depth(w, r),
                         "measured_words_per_ns": measured, "predicted_words_per_ns": predicted_rate(point["depth"], w, r),
                         "slower_clock_ghz": min(w, r)})
    for row in rows:
        row["error"] = row["predicted_words_per_ns"] / row["measured_words_per_ns"] - 1
    return rows


def latency_check() -> List[Dict[str, Any]]:
    from noblewoods.clock_domains import _FIFO_LATENCY_PERIODS

    rows = []
    for point in _record()["points"]:
        if point["bits"] != 64:
            continue
        for stream in point["streams"].values():
            read_ns = 1 / stream["read_clock_ghz"]
            measured = stream["ready"]["first_word_latency_ps"] * 1e-3
            rows.append({"depth": point["depth"], "write_ghz": stream["write_clock_ghz"],
                         "read_ghz": stream["read_clock_ghz"], "measured_ns": measured,
                         "measured_read_periods": measured / read_ns,
                         "predicted_ns": _FIFO_LATENCY_PERIODS * read_ns,
                         "bounds_ns": [(_FIFO_LATENCY_PERIODS - 0.5) * read_ns, (_FIFO_LATENCY_PERIODS + 0.5) * read_ns]})
    return rows


def interpolation_check() -> List[Dict[str, Any]]:
    """Predict the depth-8 FIFO from depths 4 and 16 (linear in depth) and compare with the mapped depth 8."""
    rows = []
    record = _record()
    for bits in (8, 64):
        points = {p["depth"]: p for p in record["points"] if p["bits"] == bits}
        for name, field in (("energy_pj_per_word", lambda p: p["incremental_pj_per_word"]),
                            ("area_um2", lambda p: p["area_um2"]),
                            ("idle_dynamic_w", lambda p: p["idle"]["dynamic_w"]),
                            ("leakage_w", lambda p: p["busy"]["leakage_w"])):
            lo, hi = field(points[4]), field(points[16])
            predicted = lo + (hi - lo) * (8 - 4) / (16 - 4)
            measured = field(points[8])
            rows.append({"bits": bits, "quantity": name, "predicted": predicted, "measured": measured,
                         "error": predicted / measured - 1})
    return rows


def mtbf_table() -> List[Dict[str, Any]]:
    from noblewoods.derivations import synchronizer

    rows = []
    for ghz in (0.25, 0.5, 1.0, 2.0, 3.0, 4.0):
        f = ghz * 1e9
        rows.append({"clock_ghz": ghz, "mtbf_years": {str(n): synchronizer.mtbf_years(n, f, f) for n in (1, 2, 3)},
                     "stages": synchronizer.stages_for(f, f)})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m noblewoods.derivations.async_fifo")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    record = {"rate": rate_check(), "latency": latency_check(), "interpolation": interpolation_check(),
              "mtbf": mtbf_table()}
    if args.output:
        args.output.write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n")
    worst = max(abs(row["error"]) for row in record["rate"])
    print(f"rate error max {100 * worst:.1f}%; interpolation errors "
          + ", ".join(f"{r['bits']}b {r['quantity']} {100 * r['error']:+.1f}%" for r in record["interpolation"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
