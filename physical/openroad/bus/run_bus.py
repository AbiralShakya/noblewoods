"""Extract a bit-to-bit capacitance matrix for a parallel bus with OpenRCX.

usage: python3 run_bus.py --platform nangate45 --bits 32 --layers metal5 metal8 --lengths-um 1000 3000 5000

For each (layer, length): reads WIDTH / PITCH / DIRECTION of the layer from the platform tech LEF,
writes the bus DEF (make_bus_def.py: minimum width, minimum pitch, straight wires, nothing else in
the stack), runs OpenRCX (bus_rcx.tcl) with the platform's rcx_patterns.rules, parses the SPEF and
writes data/openroad/bus_ct_<layer>_<length>um.json with:
  c_matrix_ff[i][j]   i != j: coupling capacitance between bits i and j; i == j: capacitance to ground
  c_total_ff[i]       ground + all coupling of bit i (the SPEF D_NET total)
  r_ohm[i]            wire resistance of bit i
plus per-mm values for an interior bit and provenance.
"""
import argparse
import datetime
import json
import os
import platform as pyplatform
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
IMAGE = os.environ.get("NW_ORFS_IMAGE",
                       "openroad/orfs@sha256:f9aecc32b6c4557b4744998ac249704057c9962327a0437b569736573cb001a3")
WORK = Path(os.environ.get("NW_WORK", REPO.parent / "nw_work")) / "bus"
PDK = {"nangate45": {"tech_lef": "/OpenROAD-flow-scripts/flow/platforms/nangate45/lef/NangateOpenCellLibrary.tech.lef",
                     "rules": "/OpenROAD-flow-scripts/flow/platforms/nangate45/rcx_patterns.rules"}}


def docker(cmd, env):
    args = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
            "-v", f"{WORK}:/b", "-v", f"{REPO}:/nw:ro"]
    for k, v in env.items():
        args += ["-e", f"{k}={v}"]
    r = subprocess.run(args + [IMAGE, "bash", "-c", "source /OpenROAD-flow-scripts/env.sh >/dev/null 2>&1; " + cmd],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    return r.stdout


def layer_geometry(platform, layer):
    lef = docker(f"cat {PDK[platform]['tech_lef']}", {})
    m = re.search(r"^LAYER " + re.escape(layer) + r"\s*$(.*?)^END " + re.escape(layer), lef, re.S | re.M)
    body = m.group(1)
    get = lambda k: re.search(r"^\s*" + k + r"\s+([0-9.]+|HORIZONTAL|VERTICAL)\s*;", body, re.M).group(1)
    return {"width_um": float(get("WIDTH")), "pitch_um": float(get("PITCH")), "direction": get("DIRECTION")}


def parse_spef(text, bits):
    cu = re.search(r"\*C_UNIT\s+([0-9.]+)\s+(\w+)", text)
    scale = float(cu.group(1)) * {"PF": 1e3, "FF": 1.0}[cu.group(2).upper()]          # -> fF
    names = dict(re.findall(r"^\*(\d+)\s+(\S+)$", text, re.M))
    idx = {f"b{i}": i for i in range(bits)}
    C = [[0.0] * bits for _ in range(bits)]
    tot, res = [0.0] * bits, [0.0] * bits
    for m in re.finditer(r"^\*D_NET\s+(\S+)\s+([0-9.eE+-]+)(.*?)^\*END", text, re.S | re.M):
        net = names.get(m.group(1).lstrip("*"), m.group(1))
        i = idx[net]
        tot[i] = float(m.group(2)) * scale
        sec = m.group(3)
        cap = re.search(r"\*CAP(.*?)(?:\*RES|\Z)", sec, re.S).group(1)
        for line in cap.strip().splitlines():
            f = line.split()
            if len(f) == 3:
                C[i][i] += float(f[2]) * scale
            elif len(f) == 4:
                other = [n.split(":")[0].rsplit("_", 1)[0] for n in (f[1], f[2])]
                j = [idx[o] for o in other if idx[o] != i]
                C[i][j[0]] += float(f[3]) * scale
        rs = re.search(r"\*RES(.*)", sec, re.S)
        if rs:
            res[i] = sum(float(l.split()[3]) for l in rs.group(1).strip().splitlines() if len(l.split()) >= 4)
    return C, tot, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="nangate45")
    ap.add_argument("--bits", type=int, default=32)
    ap.add_argument("--layers", nargs="+", default=["metal5", "metal8"])
    ap.add_argument("--lengths-um", nargs="+", type=float, default=[1000, 3000, 5000])
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    for layer in a.layers:
        g = layer_geometry(a.platform, layer)
        for L in a.lengths_um:
            tag = f"{layer}_{int(L)}um"
            defp = WORK / f"bus_{tag}.def"
            subprocess.run([sys.executable, str(HERE / "make_bus_def.py"), "--bits", str(a.bits), "--layer", layer,
                            "--direction", g["direction"], "--length-um", str(L), "--pitch-um", str(g["pitch_um"]),
                            "--width-um", str(g["width_um"]), "--out", str(defp)], check=True, capture_output=True)
            out = docker("openroad -no_init -exit /nw/physical/openroad/bus/bus_rcx.tcl",
                         {"NW_DEF": f"/b/{defp.name}", "NW_SPEF": f"/b/bus_{tag}.spef",
                          "NW_RULES": PDK[a.platform]["rules"], "NW_TECH_LEF": PDK[a.platform]["tech_lef"]})
            ver = re.search(r"openroad_version (\S+)", out).group(1)
            C, tot, res = parse_spef((WORK / f"bus_{tag}.spef").read_text(), a.bits)
            mid = a.bits // 2
            mm = L / 1000.0
            rec = {
                "platform": a.platform, "layer": layer, "bits": a.bits, "length_um": L,
                "width_um": g["width_um"], "pitch_um": g["pitch_um"], "spacing_um": g["pitch_um"] - g["width_um"],
                "direction": g["direction"],
                "configuration": ("straight parallel wires at minimum width and pitch on one layer; no other "
                                  "wires, cells or power straps in the stack (no shields, no orthogonal layers)"),
                "units": {"capacitance": "fF", "resistance": "ohm"},
                "c_matrix_ff": C, "c_total_ff": tot, "r_ohm": res,
                "interior_bit": mid,
                "per_mm_interior": {"c_ground_ff": C[mid][mid] / mm,
                                    "c_couple_adjacent_ff": (C[mid][mid - 1] + C[mid][mid + 1]) / 2 / mm,
                                    "c_total_ff": tot[mid] / mm, "r_ohm": res[mid] / mm},
                "coupling_fraction_interior": (tot[mid] - C[mid][mid]) / tot[mid],
                "provenance": {
                    "tool": "OpenRCX (OpenROAD extract_parasitics)", "openroad_version": ver, "orfs_image": IMAGE,
                    "rules": PDK[a.platform]["rules"] + " (platform file shipped with ORFS)",
                    "tech_lef": PDK[a.platform]["tech_lef"],
                    "options": "-max_res 0 -coupling_threshold 0.0 -cc_model 12",
                    "command": f"python3 physical/openroad/bus/run_bus.py --platform {a.platform} --bits {a.bits} "
                               f"--layers {layer} --lengths-um {L:g}",
                    "host": pyplatform.platform(),
                    "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                },
                "validation": "unvalidated against a field solver here; accuracy is that of the platform RCX rules",
            }
            dst = REPO / "data" / "openroad" / f"bus_ct_{tag}.json"
            dst.write_text(json.dumps(rec, indent=1))
            print(f"{tag}: interior C_g {rec['per_mm_interior']['c_ground_ff']:.2f} fF/mm, "
                  f"C_c(adj) {rec['per_mm_interior']['c_couple_adjacent_ff']:.2f} fF/mm, "
                  f"C_tot {rec['per_mm_interior']['c_total_ff']:.2f} fF/mm, R {rec['per_mm_interior']['r_ohm']:.0f} ohm/mm")


if __name__ == "__main__":
    main()
