"""A clock-by-clock read schedule of one HBM pseudochannel. ui/src/stack/scenes/dram.ts is the same loop in the browser.

Reads never run out. Each visit opens a random row of the next bank (bank groups first), reads ``row_bytes`` of it and closes it. The limits
are the standard's: tRCD, tRP, tRAS, tRC, tRTP, tRRD (same and other bank group), tFAW, tCCD (same and other group) and all-bank refresh every
tREFI for tRFC. A row opens only when its reads fit in the controller's queue. One row command and one read may issue per clock. Left out: writes, the row command bus shared with the other pseudochannel,
and the extra gap between stacked ranks.
"""
from __future__ import annotations

import math
from typing import Any, Dict

BURST_BYTES = 32
GROUPS = 8
QUEUE = 128          # reads a pseudochannel's controller sees ahead: half of the 256 entries the Ramulator runs give a channel


def schedule(t: Dict[str, float], row_bytes: int, banks: int, periods: int = 2) -> Dict[str, Any]:
    """Commands [clock, name, bank, column] and the share of the pins' time that carries data, over whole refresh periods."""
    ck = t["tCK"]
    c = {k: math.ceil(v / ck - 1e-9) for k, v in t.items() if k != "tCK"}
    n, groups = max(1, math.ceil(row_bytes / BURST_BYTES)), GROUPS if banks <= 32 else banks // 4
    col_s = max(c["tCCD_S"], c["burst"])
    acts, last_rd, last_in = [], -10**9, [-10**9] * groups
    last_act_in = [-10**9] * groups
    ready, opened, left, last_read = [0] * banks, [-1] * banks, [0] * banks, [0] * banks
    order, visit, log, ref_at, refs, blocked, reads = [], 0, [], c["tREFI"], [], 0, []
    clk = 0
    while len(refs) <= periods:
        pending = clk >= ref_at
        if clk >= blocked:
            for b in order:
                if left[b] and clk >= opened[b] + c["tRCD"] and clk >= last_rd + col_s and clk >= last_in[b % groups] + c["tCCD_L"]:
                    log.append((clk, "RD", b, n - left[b]))
                    reads.append(clk)
                    left[b] -= 1
                    last_rd = last_in[b % groups] = last_read[b] = clk
                    break
            b, issued = visit % banks, False
            if (not pending and sum(left) + n <= QUEUE and opened[b] < 0 and clk >= ready[b] and (not acts or clk >= acts[-1] + c["tRRD_S"])
                    and clk >= last_act_in[b % groups] + c["tRRD_L"] and (len(acts) < 4 or clk >= acts[-4] + c["tFAW"])):
                log.append((clk, "ACT", b, 0))
                acts = acts[-3:] + [clk]
                last_act_in[b % groups] = opened[b] = clk
                left[b] = n
                order.append(b)
                visit += 1
                issued = True
            if not issued:
                for b in order:
                    if not left[b] and clk >= opened[b] + c["tRAS"] and clk >= last_read[b] + c["tRTP"]:
                        log.append((clk, "PRE", b, 0))
                        ready[b] = max(clk + c["tRP"], opened[b] + c["tRAS"] + c["tRP"])
                        opened[b] = -1
                        order.remove(b)
                        break
            if pending and not order and all(clk >= r for r in ready):
                log.append((clk, "REF", -1, 0))
                refs.append(clk)
                blocked = clk + c["tRFC"]
                ref_at += c["tREFI"]
        clk += 1
    window = refs[-1] - refs[0]
    moved = sum(refs[0] <= r < refs[-1] for r in reads)
    return {"commands": log, "refreshes": refs, "share": moved * c["burst"] / window, "bursts_per_row": n}


def limits(t: Dict[str, float], row_bytes: int, banks: int) -> Dict[str, float]:
    """Nanoseconds per 32-byte burst that each limit allows on its own, and the share of time refresh takes."""
    n = max(1, math.ceil(row_bytes / BURST_BYTES))
    cycle = max(t["tRAS"], t["tRCD"] + (n - 1) * t["tCCD_L"] + t["tRTP"]) + t["tRP"]
    return {"pins": t["burst"], "columns": max(t["tCCD_S"], t["tCCD_L"] / min(banks, GROUPS)), "activates": max(t["tFAW"] / 4, t["tRRD_S"]) / n,
            "banks": cycle / (banks * n), "refresh": t["tRFC"] / t["tREFI"]}
