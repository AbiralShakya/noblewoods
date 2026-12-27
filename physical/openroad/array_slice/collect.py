"""python3 collect.py WORK NAME R C LR A X ...(7 values a slice) > slices.json: one record a routed slice from the logs of run.sh, sta.tcl, measure.py and sim.sh."""
import json, re, sys
from collections import defaultdict
READ_PJ, WRITE_PJ = 7.735, 9.163          # a 64-bit access of the 4 KiB macro, ngspice, data/openram/freepdk45.json
MACRO_NS = 1.953                          # its own shortest cycle, typical; slow as make_macro.py
W, args = sys.argv[1], sys.argv[2:]


def sta(path, macro):
    t = open(path).read(); num = lambda p: float(re.search(p, t)[1])
    period = num(r"CORNER \w+ PERIOD ([\d.]+)"); setup = num(r"worst slack max (\S+)"); kinds = {k: float(s) for k, s in re.findall(r"KIND (\w+) (-?[\d.]+)", t)}
    half = kinds.pop("sram_read", None); whole = period - min(kinds.values()) if kinds else None
    skew = re.findall(r"(-?[\d.]+) skew", t)
    return {"asked_ns": period, "worst_slack_ns": setup, "period_ns": round(max(whole or 0, period - 2 * half if half is not None else 0, macro), 3), "macro_cycle_ns": round(macro, 3), "setup_paths_over": int(num(r"SETUP_VIOLATIONS (\d+)")), "whole_clock_paths_ns": round(whole, 3) if whole else None,
            "sram_read_period_ns": round(period - 2 * half, 3) if half is not None else None, "period_by_path_ns": {k: round(period - s, 3) for k, s in kinds.items()}, "skew_ns": float(skew[0]) if skew else None,
            "hold_slack_ns": num(r"worst slack min (\S+)"), "hold_violations": int(num(r"HOLD_VIOLATIONS (\d+)"))}


def power(out, case, parts):
    s = defaultdict(lambda: [0.0, 0.0])
    for line in open(f"{out}/{case}.inst"):
        x = line.split()
        if len(x) == 5 and x[4] in parts: s[parts[x[4]]][0] += float(x[0]) + float(x[1]); s[parts[x[4]]][1] += float(x[2])
    return s


rows = []
for k in range(0, len(args), 7):
    name, (R, C, LR, A, X) = args[k], map(int, args[k + 1:k + 6]); T = float(args[k + 6]) if len(args) > k + 6 else 7.0
    out = f"{W}/out/{name}"; m = json.load(open(f"{out}/measure_routed.json")); row = {"name": name, "rows": R, "columns": C, "load_rows": LR, "sum_accesses": A, "macro_registers": X, **m}
    row["slow"], row["typical"] = sta(f"{out}/sta_slow.log", MACRO_NS * 1149 / 480), sta(f"{out}/sta_typ.log", MACRO_NS)
    row["drc_violations"] = sum("violation type" in line for line in open(f"{out}/drc.rpt"))
    try: parts = json.load(open(f"{out}/plain_parts.json")); cases = {c: power(out, c, parts) for c in ("still/idle", "still/load", "still/few", "still/full", "glitch/few", "glitch/full")}
    except FileNotFoundError: rows.append(row); continue
    total = {c: sum(v[0] for v in s.values()) * T * 1e3 for c, s in cases.items()}         # pJ a clock
    P, M = {"few": (8, 2), "full": (32, 16) if A == 1 else (16, 16)}, 16
    macs = {w: R * C * m_ / p for w, (p, m_) in P.items()}; sram = {w: C / 2 * m_ / p * (READ_PJ + WRITE_PJ) for w, (p, m_) in P.items()}
    row["energy"] = {"leakage_mw": round(sum(v[1] for v in cases["still/idle"].values()) * 1e3, 3), "idle_clock_pj_a_clock": round(total["still/idle"], 1), "pj_a_weight_loaded": round((total["still/load"] - total["still/idle"]) / (LR * C), 3),
                     "pj_a_multiply_add": {w: {"without_glitches": round(total["still/" + w] / macs[w], 3), "with_glitches": round(total["glitch/" + w] / macs[w], 3), "sram": round(sram[w] / macs[w], 3)} for w in P},
                     "idle_by_part": {g: round(v[0] * T * 1e3, 1) for g, v in sorted(cases["still/idle"].items())}, "load_by_part": {g: round(v[0] * T * 1e3, 1) for g, v in sorted(cases["still/load"].items())},
                     "full_by_part": {g: round(v[0] * T * 1e3, 1) for g, v in sorted(cases["still/full"].items())}, "few_by_part": {g: round(v[0] * T * 1e3, 1) for g, v in sorted(cases["still/few"].items())}}
    rows.append(row)
print(json.dumps(rows, indent=1))
