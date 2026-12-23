"""HBM energy as a sum of parts, beside what three H200 boards and a vendor say.

    python -m vlsr.ideas.library.study_circuits_hbm          # 2 seconds

Parts, pJ a bit in the stack: the transfer with static data (currents of HBM-Power, extrapolated from 36 HBM2 chips), what random data add (measured on an H200), one row opened and closed for every
so many bursts. Nothing is fitted; what the boards draw beyond the parts is printed as the remainder.
"""
from __future__ import annotations

from typing import Dict, List

from vlsr import dram_published_energy as dram
from vlsr.accuracy import scope

# One pseudochannel of the engine's own HBM3E reference: 32 pins at 6.4 Gb/s, 1 KiB pages.
TIMING = {"organization": {"page_bytes": 1024, "burst_bytes": 32, "bits_per_pseudochannel": 32, "pseudochannels_per_instance": 32, "banks_per_pseudochannel": 16}, "timings_ns": {}, "instance_capacity_bytes": 24 * 2 ** 30,
          "refresh_mode": "all_bank", "refresh_rate_multiplier": 1.0}
BURST_BITS = 256
# Bursts for each row opened. A page is 32. The authors of the currents replay 4. tFAW lets a pseudochannel open four rows in 15 ns, so at full rate no controller can go below 3.
BURSTS_A_ROW = {"a row for a whole page": 32, "4 bursts a row, the authors' trace": 4, "3, the most rows tFAW allows": 3}
SK_HYNIX = {"HBM2E": 4.3, "HBM3E": 4.3 * 0.8, "HBM4, expected": 4.3 * 0.4}          # IEDM 2023, paper 15.6, section III.B: 4.3 pJ a bit; 20% less; "expected to be reduced by 60%"


def parts(option: str = "") -> Dict[str, float]:
    """The engine's parts for HBM3E. ``read`` and ``write`` are what our own chips charge, whose link pays for the pins; a published chip's file has the pins of a read in it."""
    with scope({"hbm_data": option} if option else None):
        q = dram.estimated_energy("hbm3e", TIMING)
    with scope({"hbm_data": "zeros"}):
        static = dram.estimated_energy("hbm3e", TIMING)
    out = {"read": q["read_pj_per_dq_bit"]["value"], "write": q["write_pj_per_dq_bit"]["value"], "read, static": static["read_pj_per_dq_bit"]["value"], "write, static": static["write_pj_per_dq_bit"]["value"],
           "row_pj": q["activation_precharge_pj_per_page"]["value"], "standby, W a stack": q["standby_w_per_instance"]["value"]}
    out["pins of a read"] = dram.PIN_SHARE * dram.random_data("hbm3", "read", out["read, static"])
    return out


def beside_the_boards(bursts_a_row: float) -> List[Dict[str, float]]:
    p, seen = parts(), dram.h200()
    row = p["row_pj"] / (bursts_a_row * BURST_BITS)
    read, write = p["read"] + p["pins of a read"] - p["read, static"], p["write"] - p["write, static"]
    points = {"read, zeros": (p["read, static"], 0.0), "read, random": (p["read, static"], read), "write, zeros": (p["write, static"], 0.0),
              "copy, random": ((p["read, static"] + p["write, static"]) / 2, (read + write) / 2)}
    return [{"point": k, "transfer": a, "data": b, "rows": row, "sum": a + b + row, "measured": seen[k], "remainder": seen[k] - a - b - row} for k, (a, b) in points.items()]


def main() -> None:
    from vlsr.ideas.links import INTERFACES
    p = parts()
    for name, bursts in BURSTS_A_ROW.items():
        print(f"pJ a bit above idle, H200 at 4.5 TB/s; {name}")
        for r in beside_the_boards(bursts):
            print(f"  {r['point']:14s} transfer {r['transfer']:.2f} + data {r['data']:.2f} + rows {r['rows']:.2f} = {r['sum']:.2f}   measured {r['measured']:.2f}   not explained {r['remainder']:.2f} ({r['remainder'] / r['measured']:.0%})")
    print(f"error of the measurement: 5% of the reading is 0.35, if the memory reading is as good as the board's; a board's idle wanders by 0.05; three boards read {dram.h200()['read, random, three boards']:.2f}")
    print(f"a stream, all parts: {beside_the_boards(32)[1]['sum']:.2f}; SK hynix for HBM3E: {SK_HYNIX['HBM3E']:.2f}; for HBM4, a plan: {SK_HYNIX['HBM4, expected']:.2f}")
    print("what our own chips charge, pins apart: " + "; ".join(f"{o or 'default'} read {parts(o)['read']:.2f} write {parts(o)['write']:.2f}" for o in ("", "zeros", "hbm2_pattern", "h200")) +
          f"; and {p['row_pj']:.0f} pJ a row")
    print("interfaces measured whole, pJ a bit: " + ", ".join(f"{i.name} {i.pj:g}" for i in INTERFACES.values() if i.kind == "hbm"))


if __name__ == "__main__":
    main()
