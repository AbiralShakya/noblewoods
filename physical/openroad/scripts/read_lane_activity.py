"""Read a checked registered-lane VCD and normalize its matching OpenSTA power."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def count_transitions(lines, signal_names=("din", "dout")):
    """Count from the reset value zero for each bus, over the complete VCD window."""
    bits, symbols, previous = {}, {}, {}
    transitions = dict.fromkeys(signal_names, 0)
    start = stop = None
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "$var" and fields[4] in transitions:
            width, symbol, signal = fields[2:5]
            if signal not in bits:
                bits[signal], symbols[symbol], previous[signal] = int(width), signal, 0
        elif line.startswith("#"):
            stop = int(line[1:])
            if start is None:
                start = stop
        elif start is not None and fields[0].startswith("b") and len(fields) == 2 and fields[1] in symbols:
            key = symbols[fields[1]]
            value = int(fields[0][1:], 2)
            transitions[key] += (value ^ previous[key]).bit_count()
            previous[key] = value
    if set(bits) != set(signal_names) or start is None or stop <= start:
        raise ValueError("missing measured bus or time window")
    return start, stop, bits, transitions


def collect(root, pattern):
    wave = root / "activity.vcd"
    vcd = wave.read_text()
    if not re.search(r"\$timescale\s+1ps\s+\$end", vcd):
        raise ValueError("expected a VCD timescale of 1 ps")
    start, stop, bits, transitions = count_transitions(vcd.splitlines())
    if transitions["din"] != transitions["dout"]:
        raise ValueError("the measured window must include all launched values at capture")
    useful_bits, slots = map(int, re.search(r"Checked (\d+) useful lane bits over (\d+) clock slots",
                                          (root / "sim.log").read_text()).groups())
    timing = json.loads((root / "timing.json").read_text())
    period_ps = timing["power_period_ns"] * 1000
    duration_ps = stop - start
    if useful_bits != (slots - 1) * bits["din"] or duration_ps != slots * period_ps:
        raise ValueError("checked useful bits disagree with the VCD interval and fill slot")
    annotation = (root / "timing.json.annot.txt").read_text()
    powers = timing["power"]["total"]
    dynamic_w = powers["internal_w"] + powers["switching_w"]
    return {
        "pattern": pattern, "bits_checked": useful_bits, "transitions": transitions["din"],
        "capture_transitions": transitions["dout"], "window_ps": [start, stop], "period_ps": period_ps,
        "clock_slots": slots, "fill_slots": 1,
        "vcd_annotated_pins": int(re.search(r"^vcd\s+(\d+)", annotation, re.M)[1]),
        "unannotated_pins": int(re.search(r"^unannotated\s+(\d+)", annotation, re.M)[1]),
        "vcd_sha256": hashlib.sha256(vcd.encode()).hexdigest(),
        "internal_w": powers["internal_w"], "wire_switching_w": powers["switching_w"],
        "leakage_w": powers["leakage_w"], "dynamic_pj_per_useful_bit": dynamic_w * duration_ps / useful_bits,
        "dynamic_pj_per_clock_bit": dynamic_w * period_ps / bits["din"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("replay", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = [collect(args.replay / str(i), pattern)
            for i, pattern in enumerate(("held", "alternating", "pseudorandom"))]
    held = rows[0]["internal_w"] + rows[0]["wire_switching_w"]
    for row in rows[1:]:
        duration = row["window_ps"][1] - row["window_ps"][0]
        row["incremental_pj_per_transition"] = (
            (row["internal_w"] + row["wire_switching_w"] - held) * duration / row["transitions"])
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
