"""Collect the routed format blocks into data/number_formats/nangate45_format_blocks.json.
usage: python collect.py OUT_DIR   (the out/ folder synth.sh and gls.sh wrote)"""
import hashlib, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PERIOD_NS = 3.138
TEXT = {"g32": "INT8 x INT8, 32-bit sum, Gemmini-shaped cell", "g27": "INT8 x INT8, 27-bit sum, Gemmini-shaped cell",
        "g21": "INT8 x INT8, 21-bit sum, Gemmini-shaped cell", "w32": "INT8 x INT8, 32-bit sum, weight-stationary cell",
        "w21": "INT8 x INT8, 21-bit sum, weight-stationary cell", "i4i8": "INT4 weight x INT8, 17-bit sum, weight-stationary cell",
        "fp4": "E2M1 x E2M1, 14-bit exact sum of 32", "nvfp4": "E2M1 x E2M1, 13-bit exact sum of 16",
        "fp8": "E4M3 x E4M3, 43-bit exact sum of 64", "f_mxfp4": "foot: 14-bit sum x two E8M0 scales + fp32",
        "f_nvfp4": "foot: 13-bit sum x two E4M3 scales + fp32", "f_mxfp8": "foot: 42-bit sum x two E8M0 scales + fp32"}


def power(text, state):
    """Total and leakage watts of one report_power table."""
    t = re.search(rf"POWER {state}.*?^Total\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", text, re.S | re.M)
    return float(t[4]), float(t[3])


def layout(d, n):
    """Area, slack and rule violations of a routed block of ``n`` cells, from the folder ``d`` that synth.sh wrote. Per cell."""
    flow = (d / "flow.log").read_text()
    slack = [float(x) for x in re.findall(r"RESULT \w+\nworst slack m\w\w (\S+)", flow)]
    cells = dict((k.strip(), float(a)) for k, a in re.findall(r"^  (\S.*?)\s{2,}\d+\s+([\d.]+)$", flow, re.M))
    placed = sum(v for k, v in cells.items() if k not in ("Fill cell", "Total"))
    return {"area_um2": placed / n, "sequential_um2": cells["Sequential cell"] / n, "setup_slack_ns": slack[0], "hold_slack_ns": slack[1],
            "drc_violations": len(re.findall("violation type", (d / "drc.rpt").read_text())), "routed_netlist_sha256": hashlib.sha256((d / "routed.v").read_bytes()).hexdigest()}


def block(d, what, n, period_ns=PERIOD_NS, op="pj_per_mac"):
    """The same with what gls.sh and zd.sh measured."""
    drawn, pw, zd = layout(d, n), (d / "power.log").read_text(), (d / "zd/power.log").read_text()
    checked = re.search(r"checked (\d+) vectors, (\d+) mismatches", (d / "gls_act.log").read_text())
    (act, leak), (idle, _) = power(pw, "act"), power(pw, "idle")
    return {
        "what": what, "units": n, "area_um2": drawn["area_um2"], "sequential_um2": drawn["sequential_um2"],
        op: (power(zd, "act")[0] - power(zd, "idle")[0]) * period_ns * 1e3 / n,
        op + "_with_glitches": (act - idle) * period_ns * 1e3 / n,
        "idle_pj_per_cycle": (idle - leak) * period_ns * 1e3 / n, "leakage_w": leak / n,
        "setup_slack_ns": drawn["setup_slack_ns"], "hold_slack_ns": drawn["hold_slack_ns"], "drc_violations": drawn["drc_violations"],
        "gate_level_vectors": int(checked[1]), "gate_level_mismatches": int(checked[2]),
        "routed_netlist_sha256": drawn["routed_netlist_sha256"]}


def main(out):
    rows = {}
    for line in (HERE / "list.txt").read_text().splitlines():
        if "|" not in line:
            continue
        name = line.split("|")[0]
        n = 1 if name.startswith("f_") else 16
        rows[name] = block(out / name, TEXT[name], n, op="pj_per_op" if n == 1 else "pj_per_mac")
    doc = {"about": "Routed NanGate45 blocks, one per number format: typical corner, 1.1 V, 25 C, 3.138 ns. Values are per cell "
                    "(per foot for f_*), area is placed standard cells without fill. Energy per operation is above clocked idle, as "
                    "in nangate45_gemmini_blocks.json, and like that record its activity is zero-delay, so it leaves glitches "
                    "out. *_with_glitches is the same run with cell delays (no wire delays, Icarus 12). The engine uses "
                    "ratios of the zero-delay values, not their absolute values.",
           "flow": "physical/openroad/number_formats (one.sh, zd.sh, collect.py); image openroad/orfs@sha256:"
                   "d2a795471b95afc3e967874255d5e2c5d8b1605161a64e5c92e35cb8ba419071, OpenROAD 26Q4-4490-g51b519df38, Yosys 0.68; full adders mapped to FA_X1",
           "operands": "vectors.py: Gaussian weights and activations, the same real values quantized to each format",
           "period_ns": PERIOD_NS, "blocks": rows}
    dest = HERE.parents[2] / "data/number_formats/nangate45_format_blocks.json"
    dest.write_text(json.dumps(doc, indent=1) + "\n")
    for k, r in rows.items():
        print(f"{k:8s} area {r['area_um2']:8.1f} um2  {r.get('pj_per_mac', r.get('pj_per_op')):7.3f} pJ/op ({r.get('pj_per_mac_with_glitches', r.get('pj_per_op_with_glitches')):.3f} with glitches)  idle {r['idle_pj_per_cycle']:6.3f} pJ  "
              f"leak {1e6 * r['leakage_w']:6.1f} uW  slack {r['setup_slack_ns']:.2f}/{r['hold_slack_ns']:.3f}  drc {r['drc_violations']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
