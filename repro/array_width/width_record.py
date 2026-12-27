"""python3 width_record.py W A4 A16 ... > records.json: a slice's record for width_forms.py, from collect.py's record.json, the router's log, width_tracks.tcl's cells and sta.tcl's lists of broken limits."""
import json, os, re, sys


def limits(path):
    """Broken limits by kind, and the worst ratio of value to limit, from report_check_types."""
    kind, n, worst = None, {"slew": 0, "capacitance": 0}, {"slew": 0.0, "capacitance": 0.0}
    for line in open(path):
        m = re.match(r"\s*max (slew|capacitance)", line)
        if m: kind = m[1]; continue
        v = re.findall(r"-?\d+\.\d+", line)
        if kind and "VIOLATED" in line and len(v) >= 3: n[kind] += 1; worst[kind] = max(worst[kind], float(v[-2]) / float(v[-3]) if float(v[-3]) else 0.0)
    return {**n, "worst_times_limit": {k: round(v, 2) for k, v in worst.items()}}


def congestion(path, um=42):
    """Fullest horizontal cut through the block and fullest window of about um x um, metal 4 and 6, percent of the tracks there. DEF units: 2,000 a um."""
    x = open(path).readline().split(); step = (int(x[2]) - int(x[1])) / 2000; side = round(um / step)
    rows = [[tuple(map(float, c.split("/"))) for c in line.split()[2:]] for line in open(path) if line.startswith("Y")]
    cut = max((sum(u for u, _ in r) / sum(c for _, c in r), j) for j, r in enumerate(rows) if sum(c for _, c in r))
    nx = len(rows[0]); window = (0.0, 0, 0)
    for j in range(0, len(rows) - side + 1, side // 2):
        for i in range(0, nx - side + 1, side // 2):
            part = [q for r in rows[j:j + side] for q in r[i:i + side]]; c = sum(q for _, q in part)
            if c > 0: window = max(window, (sum(u for u, _ in part) / c, i, j))
    return {"worst_cut_percent": round(100 * cut[0], 1), "worst_cut_at_um": round(cut[1] * step), "worst_window_percent": round(100 * window[0], 1), "worst_window_at_um": [round(window[1] * step), round(window[2] * step)]}


def record(W, name):
    out = f"{W}/out/w{name}"; r = json.load(open(f"{out}/record.json"))[0]; log = open(f"{out}/flow_both.log").read()
    last = log[log.rfind("Final congestion report"):]; use = {m[1]: float(m[2]) for m in re.finditer(r"^\s*(metal\d+)\s+\d+\s+\d+\s+([\d.]+)%", last, re.M)}
    over = re.search(r"^\s*Total\s+.*?(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\s*$", last, re.M)
    mapped = float(re.search(r"FLOORPLAN cells ([\d.]+)", log)[1]); mesh = mapped / 0.6 / r["core_um"][0]
    r.update(design=name[0], margin=int(name.split('m')[1]) if 'm' in name else 20, tracks=use, tracks_over=int(over[3]) if over else None, mapped_um2=round(mapped), mesh_height_um=round(mesh, 1), triangle_um=round(76544 / 0.6 / mesh, 1),
             broken_limits={c: limits(f"{out}/drv_{c}.rpt") for c in ("slow", "typ")}, congestion=congestion(f"{out}/tracks.txt"), floorplan=open(f"{out}/chosen.txt").read().split()[1:3])
    return r


if __name__ == "__main__": print(json.dumps([record(sys.argv[1], n) for n in sys.argv[2:]], indent=1))
