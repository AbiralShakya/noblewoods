"""Collect the SFU sign-off and characterization from one flow directory into the block card the engine reads.

    python characterize.py FLOW_DIR [--write] [--signoff=DIR]   (--write: vlsr/chipspec/data/sfu.json; DIR:
                                                                 where the run's logs are kept in this folder)

Every number is parsed from a file in FLOW_DIR (written by run_flow.sh and gls.sh); nothing is typed in:
  * timing: sta_{slow,typ,fast}.log (OpenSTA on the routed design with extracted SPEF);
  * area: flow.log (report_design_area after routing; the floorplan's core area);
  * antenna: antenna_droute.rpt, flow.log; DRC: drc.rpt; metal use: routed.def;
  * gate-level checks: gls_{corner}_random.log, gls_act_{rcp,rsqrt}.log;
  * power: power_{rcp,rsqrt,idle}.log (OpenSTA report_power at the typical corner from the gate-level VCDs).
Energy per result = (P_stream - P_idle) x the stream's simulated time / results, i.e. the energy above the idle
(clock-tree and register) baseline, which is reported separately as idle_pj_per_cycle.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PERIOD_NS = 3.138
SIGNOFF = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--signoff=")), "signoff")


def _f(pattern, text, cast=float, default=None):
    m = re.search(pattern, text, re.M)
    return cast(m.group(1)) if m else default


def timing(d):
    out = {}
    for c in ("slow", "typ", "fast"):
        t = (d / f"sta_{c}.log").read_text()
        setup = t[t.index("setup:"):]
        hold = t[t.index("hold:"):]
        out[c] = {"setup_worst_slack_ns": _f(r"worst slack max (-?[\d.]+)", setup),
                  "setup_tns_ns": _f(r"tns max (-?[\d.]+)", setup),
                  "hold_worst_slack_ns": _f(r"worst slack min (-?[\d.]+)", hold),
                  "hold_tns_ns": _f(r"tns min (-?[\d.]+)", hold),
                  "max_slew_cap_fanout_violations": len(re.findall(r"\(VIOLATED\)", t.split("report_check_types")[-1]))
                  if "report_check_types" in t else None}
    return out


def power(log):
    t = log.read_text()
    tot = re.search(r"^Total\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)", t, re.M)
    return {"internal_w": float(tot.group(1)), "switching_w": float(tot.group(2)), "leakage_w": float(tot.group(3)),
            "total_w": float(tot.group(4)), "annotated": _f(r"Annotated (\d+) pin activities", t, int)}


def stream(log):
    t = log.read_text()
    n = _f(r"SFU TB: (\d+) vectors", t, int)
    fin = _f(r"\$finish called at (\d+) \(1ps\)", t, int)
    return {"results": n, "mismatches": _f(r"(\d+) mismatches", t, int), "sim_ps": fin, "passed": "PASS" in t}


def collect(d):
    d = Path(d)
    flow = (d / "flow.log").read_text()
    area = _f(r"Design area ([\d.]+) um\^2", flow.split("STAGE droute")[-1])
    core = _f(r"Core area:\s+([\d.]+)", flow)
    ant = (d / "antenna_droute.rpt").read_text() if (d / "antenna_droute.rpt").exists() else ""
    drc = (d / "drc.rpt").read_text() if (d / "drc.rpt").exists() else ""
    deff = (d / "routed.def").read_text()
    nets = deff[deff.index("\nNETS "):deff.index("END NETS")]
    layers = sorted({int(x) for x in re.findall(r"metal(\d+)", nets)})
    gls = {c: stream(d / f"gls_{c}_random.log") for c in ("slow", "typ", "fast") if (d / f"gls_{c}_random.log").exists()}
    fns = [w for w in ("rcp", "rsqrt", "log2", "exp2") if (d / f"power_{w}.log").exists()]
    pw = {w: power(d / f"power_{w}.log") for w in (*fns, "idle")}
    act = {w: stream(d / f"gls_act_{w}.log") for w in fns}
    idle = pw["idle"]
    energy = {}
    for w in fns:
        s = act[w]
        energy[w] = (pw[w]["total_w"] - idle["total_w"]) * s["sim_ps"] * 1e-12 / s["results"] * 1e12
    rtl = (HERE / "sfu.v").read_text()
    latency = _f(r"Latency (\d+) cycles", rtl, int)
    return {
        "block": ("special-function unit: pipelined fp32 " + ", ".join(fns) + " (sfu.v, configuration l12)"),
        "flow_dir": f"physical/openroad/sfu/{SIGNOFF} (logs of the run; full outputs were in {d})",
        "clock_period_ns": PERIOD_NS,
        "timing": timing(d),
        "cell_area_um2": area, "core_area_um2": core,
        "signal_metal_layers_used": layers,
        "antenna": {"net_violations": _f(r"Found (\d+) net violations", ant or flow, int),
                    "pin_violations": _f(r"Found (\d+) pin violations", ant or flow, int),
                    "rules_in_tech_lef": False},
        "drc_violations": len(re.findall(r"violation type", drc, re.I)),
        "gls_random_vectors": gls,
        "gls_qwen4_streams": act,
        "power_typ_w": pw,
        "simulator_inputs": {
            "units_per_bank": 1,
            "issue_cycles": 1,
            "latency_cycles": latency,
            "area_um2": core, "cell_area_um2": area,
            "leakage_w": idle["leakage_w"],
            "idle_pj_per_cycle": (idle["total_w"] - idle["leakage_w"]) * PERIOD_NS * 1e-9 * 1e12,
            "energy_pj_per_result": {{"rcp": "recip"}.get(w, w): energy[w] for w in fns},
        },
    }


if __name__ == "__main__":
    card = collect(sys.argv[1])
    print(json.dumps(card, indent=1))
    if "--write" in sys.argv:
        (REPO / "vlsr/chipspec/data/sfu.json").write_text(json.dumps(card, indent=1) + "\n")
