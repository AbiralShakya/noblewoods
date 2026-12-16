"""Compare falling-output energy conventions against the Nangate45 Liberty.

Each grid point is one transient (input rise, then input fall). Every
convention is evaluated from the same waveform, so a convention and a stimulus
ramp scale can be judged by one set of runs.
"""
import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from characterize_inverter import ENERGY_OUTPUT_FRACTION, window_integral

STEP_S, SETTLE_S, VOLTAGE = 1e-13, 1e-9, 1.1
RUN_TIMEOUT_S = 300
GRID_VA, GRID_VZ, AC_HZ = 23, 27, 1e8
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
TABLES = ("cell_fall", "cell_rise", "fall_transition", "rise_transition", "fall_power", "rise_power")


def numbers(text):
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)]


def liberty_cell(text, cell):
    start = re.search(rf"^\s*cell \({cell}\)\s*\{{", text, re.M).end()
    following = re.compile(r"^\s*cell \(", re.M).search(text, start)
    block = text[start:following.start() if following else None]
    tables = {}
    for name, i1, i2, values in re.findall(
            r"(\w+)\(\w+\)\s*\{\s*index_1\s*\(\"([^\"]*)\"\);\s*index_2\s*\(\"([^\"]*)\"\);\s*values\s*\(([^;]*)\);",
            block):
        if name in TABLES and name not in tables:
            tables[name] = np.array(numbers(values)).reshape(len(numbers(i1)), len(numbers(i2)))
            tables["slews"], tables["loads"] = numbers(i1), numbers(i2)
    # The tables kept are those of the first arc; its related pin is the input the probe switches.
    tables["related_pin"] = re.search(r'related_pin\s*:\s*"(\w+)"', block).group(1)
    return tables


def subckt(text, cell):
    match = re.search(rf"^\.SUBCKT {cell} .*?^\.ENDS", text, re.M | re.S | re.I)
    return match.group(0) + "\n"


def crossing(t, v, level, rising, after):
    mask = t >= after
    t, v = t[mask], v[mask]
    hit = np.nonzero((v[1:] >= level) & (v[:-1] < level) if rising else (v[1:] <= level) & (v[:-1] > level))[0]
    if not len(hit):
        return math.nan
    i = hit[0]
    return float(t[i] + (level - v[i]) * (t[i + 1] - t[i]) / (v[i + 1] - v[i]))


# One integration rule with the fixture: trapezoids between samples, the waveform interpolated at both ends.
integral = window_integral


def ports(pins, switching):
    """Map subcircuit pins to deck nodes: the Liberty arc's related pin switches, other inputs sit at the
    non-controlling high level."""
    if switching not in pins:
        raise ValueError(f"related pin {switching} is not a pin of the subcircuit ({' '.join(pins)})")
    rails = {"VDD": "vdd", "VSS": "vss", "ZN": "z"}
    return [rails.get(p, "a" if p == switching else "hi") for p in pins]


def deck_head(models, work, netlist, temperature):
    (work / "cell.sp").write_text(netlist)
    return (f"cell probe\n" + "".join(f'.include "{m}"\n' for m in models) + f'.include "{work / "cell.sp"}"\n'
            f".temp {temperature:g}\nVdd vdd 0 {VOLTAGE}\nVss vss 0 0\nVhi hi 0 {VOLTAGE}\n")


def input_transcapacitance(job):
    """Small-signal dQ/dVa at the VDD and VSS ports over a (Va, Vz) grid, with the output port held by a source.

    The imaginary part of the port current under a unit AC input gives the charge each rail port exchanges per
    volt of input swing. Integrated along a transient trajectory it is the input-pin charge that returns through
    that rail, which Liberty assigns to the input pin and not to the output arc.
    """
    name, netlist, pins, models, temperature = job
    va = np.linspace(0, VOLTAGE, GRID_VA)
    vz = np.linspace(-0.15 * VOLTAGE, 1.15 * VOLTAGE, GRID_VZ)
    nodes = pins
    c = {}
    for drive, (ac_a, ac_z) in (("a", (" AC 1", "")), ("z", ("", " AC 1"))):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as work:
            work = Path(work)
            lines, prints = [deck_head(models, work, netlist, temperature)], []
            for k, (x, y) in enumerate(product(va, vz)):
                local = {"vdd": f"vdd{k}", "vss": f"vss{k}", "a": f"a{k}", "z": f"z{k}", "hi": "hi"}
                lines.append(f"Vdd{k} vdd{k} 0 {VOLTAGE}\nVss{k} vss{k} 0 0\nVin{k} a{k} 0 DC {x:.12g}{ac_a}\n"
                             f"Vz{k} z{k} 0 DC {y:.12g}{ac_z}\nX{k} {' '.join(local[n] for n in nodes)} {name}\n")
                prints.append(f"print imag(i(vdd{k})) imag(i(vss{k}))")
            lines.append(f".control\nac lin 1 {AC_HZ:g} {AC_HZ:g}\n" + "\n".join(prints) + "\n.endc\n.end\n")
            (work / "c.cir").write_text("".join(lines))
            out = subprocess.run(["ngspice", "-b", str(work / "c.cir")], cwd=work, capture_output=True, text=True,
                                 check=True, timeout=600).stdout
        values = [float(v) for v in re.findall(r"imag\(i\(v(?:dd|ss)\d+\)\)\s*=\s*([-+0-9.eE]+)", out)]
        if len(values) != 2 * len(va) * len(vz):
            raise RuntimeError(f"{name}: expected {2 * len(va) * len(vz)} AC port currents, read {len(values)}")
        # ngspice reports source current from + to -; charge entering the cell port is the negative.
        c[drive] = -np.array(values).reshape(len(va), len(vz), 2) / (2 * math.pi * AC_HZ)
    return {"va": va, "vz": vz, "vdd": c["a"][..., 0], "vss": c["a"][..., 1], "vdd_z": c["z"][..., 0], "vss_z": c["z"][..., 1]}



def stored_vdd_change(grid, a0, z0, a1, z1):
    """Change of charge stored behind the VDD port between two static states.

    The charge is a state function of the port voltages, so the path (input first, then output) is arbitrary.
    """
    va, vz = np.linspace(a0, a1, 201), np.linspace(z0, z1, 201)
    leg_a = TRAPZ(bilinear(grid, grid["vdd"], va, np.full_like(va, z0)), va)
    leg_z = TRAPZ(bilinear(grid, grid["vdd_z"], np.full_like(vz, a1), vz), vz)
    return float(leg_a + leg_z)


def bilinear(grid, table, x, y):
    gx, gy = grid["va"], grid["vz"]
    x, y = np.clip(x, gx[0], gx[-1]), np.clip(y, gy[0], gy[-1])
    i = np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 2)
    j = np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 2)
    u, w = (x - gx[i]) / (gx[i + 1] - gx[i]), (y - gy[j]) / (gy[j + 1] - gy[j])
    return ((1 - u) * (1 - w) * table[i, j] + u * (1 - w) * table[i + 1, j]
            + (1 - u) * w * table[i, j + 1] + u * w * table[i + 1, j + 1])


def simulate(job):
    name, netlist, pins, models, slew, load, factor, temperature, grid, fractions = job
    ramp = slew / factor
    t_rise_in, middle, t_fall_in, end = SETTLE_S, 2 * SETTLE_S, 3 * SETTLE_S, 4 * SETTLE_S
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as work:
        work = Path(work)
        deck = deck_head(models, work, netlist, temperature) + f"""Vin a 0 PWL(0 0 {t_rise_in:.16g} 0 {t_rise_in + ramp:.16g} {VOLTAGE} {t_fall_in:.16g} {VOLTAGE} {t_fall_in + ramp:.16g} 0)
Xdut {' '.join(pins)} {name}
Cload z 0 {load:.16g}
.tran {STEP_S} {end:.16g} 0 {STEP_S}
.control
run
wrdata {work / 'w.txt'} v(a) v(z) i(vdd) i(vin) i(vss)
.endc
.end
"""
        (work / "d.cir").write_text(deck)
        began = time.time()
        try:
            subprocess.run(["ngspice", "-b", str(work / "d.cir")], cwd=work, capture_output=True, check=True,
                           timeout=RUN_TIMEOUT_S)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            return {"cell": name, "factor": factor, "slew": slew, "load": load, "temperature": temperature,
                    "skipped": type(error).__name__, "wall_s": time.time() - began}
        wall = time.time() - began
        w = np.loadtxt(work / "w.txt")
    t, va, vz, ivdd, ivin, ivss = w[:, 0], w[:, 1], w[:, 3], w[:, 5], w[:, 7], w[:, 9]
    p = -VOLTAGE * ivdd
    pin = -va * ivin
    pg = VOLTAGE * ivss
    # Input-driven displacement charge at each rail port, sampled on the transient trajectory.
    dva = np.diff(va)
    mid_a, mid_z = (va[1:] + va[:-1]) / 2, (vz[1:] + vz[:-1]) / 2
    dq_vdd = np.concatenate([[0.0], np.cumsum(bilinear(grid, grid["vdd"], mid_a, mid_z) * dva)])
    dq_vss = np.concatenate([[0.0], np.cumsum(bilinear(grid, grid["vss"], mid_a, mid_z) * dva)])
    half = SETTLE_S / 2
    idle = {k: (integral(t, y, half, t_rise_in) / half, integral(t, y, middle - half, middle) / half)
            for k, y in (("vdd", p), ("vss", pg))}
    V = VOLTAGE
    r = {"temperature": temperature, "wall_s": wall}
    for edge, t0, out_rising, mid_end in (("fall", t_rise_in, False, middle), ("rise", t_fall_in, True, end)):
        t_in50 = t0 + ramp / 2
        out = lambda frac: crossing(t, vz, frac * V, out_rising, t0)
        t30, t70 = out(0.3), out(0.7)
        r[f"cell_{edge}"] = out(0.5) - t_in50
        r[f"{edge}_transition"] = abs(t70 - t30)
        settle = out(0.98 if out_rising else 0.02)
        r[f"settle_{edge}"] = settle
        rail = {"vdd": idle["vdd"] if edge == "fall" else idle["vdd"][::-1],
                "vss": idle["vss"] if edge == "fall" else idle["vss"][::-1]}

        def leak(port, a, b):
            before, after = rail[port]
            return before * max(0.0, min(b, t_in50) - a) + after * max(0.0, b - max(a, t_in50))

        swing = vz[t <= mid_end][-1] - vz[t <= t0][-1]
        a0 = t0 - half
        windows = {"full": (a0, mid_end), "edge": (t0, settle), "input": (t0, t0 + ramp)}
        for wname, (a, b) in windows.items():
            ia, ib = np.searchsorted(t, a), np.searchsorted(t, b) - 1
            vdd_work = integral(t, p, a, b) - leak("vdd", a, b)
            # The rising output takes C V dV from VDD; the falling output returns C V dV through VSS.
            r[f"E_{edge}_vdd_{wname}"] = vdd_work - (load * V * swing if out_rising else 0.0)
            r[f"E_{edge}_vddpos_{wname}"] = (integral(t, np.maximum(p, 0), a, b) - leak("vdd", a, b)
                                             - (load * V * swing if out_rising else 0.0))
            r[f"E_{edge}_pin_{wname}"] = integral(t, pin, a, b)
            vss_work = integral(t, pg, a, b) - leak("vss", a, b)
            r[f"E_{edge}_vss_{wname}"] = vss_work - (load * V * -swing if not out_rising else 0.0)
            # Liberty attribution: input-pin charge exchanged with a rail belongs to the input pin.
            q_in_vdd, q_in_vss = dq_vdd[ib] - dq_vdd[ia], dq_vss[ib] - dq_vss[ia]
            r[f"E_{edge}_inpin_vdd_{wname}"] = V * q_in_vdd
            r[f"E_{edge}_inpin_vss_{wname}"] = -V * q_in_vss
            r[f"E_{edge}_vddnet_{wname}"] = r[f"E_{edge}_vdd_{wname}"] - V * q_in_vdd
            r[f"E_{edge}_vssnet_{wname}"] = r[f"E_{edge}_vss_{wname}"] + V * q_in_vss
        # Shipped-table convention (the fixture's, characterize_inverter.ENERGY_OUTPUT_FRACTION): VDD work from
        # the input edge to the output's fraction-of-swing point, the rise less the load charge supplied in that
        # window, negative work counted as zero, then static leakage removed. Other window ends (--fractions)
        # are recorded under a percent suffix, from the same waveform.
        for fraction in fractions:
            tag = "" if fraction == ENERGY_OUTPUT_FRACTION else f"_{fraction * 100:g}"
            stop = out(fraction if out_rising else 1 - fraction)
            work = integral(t, p, t0, stop) - (load * V * (np.interp(stop, t, vz) - np.interp(t0, t, vz))
                                               if out_rising else 0.0)
            r[f"E_{edge}_library{tag}"] = max(0.0, work) - leak("vdd", t0, stop)
            # Terms of E_library, so a floored point can be compared with -leakage x window on its own.
            r[f"library_work_{edge}{tag}"], r[f"library_leak_{edge}{tag}"] = work, leak("vdd", t0, stop)
            r[f"library_window_{edge}{tag}"] = stop - t0
        # Conduction convention: VDD work less the stored-charge change at the VDD port between the arc's
        # static end states. Capacitive charge parked behind the port (input pin and the output node's own
        # capacitance) is returned on the opposite arc, so it is not internal energy of either arc alone.
        start_a, end_a = (0.0, V) if edge == "fall" else (V, 0.0)
        stored = stored_vdd_change(grid, start_a, V - start_a, end_a, V - end_a)
        r[f"E_{edge}_stored_vdd"] = V * stored
        r[f"E_{edge}_vddcond_full"] = r[f"E_{edge}_vdd_full"] - V * stored
    return {"cell": name, "factor": factor, "slew": slew, "load": load, **r}


def gate(value, ref):
    return abs(value - ref) <= 5e-17 + 0.2 * abs(ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--liberty", type=Path, required=True)
    ap.add_argument("--model", type=Path, action="append", required=True)
    ap.add_argument("--cell", action="append", required=True, help="NAME=NETLIST (subcircuit source)")
    ap.add_argument("--factors", default="0.4", help="threshold span of the linear ramp the index measures")
    ap.add_argument("--temps", default="25", help="temperatures in C; the Liberty comparison uses 25 C")
    ap.add_argument("--every", type=int, default=1, help="keep every Nth slew-load point (timing probes)")
    ap.add_argument("--corners", action="store_true", help="only the four slew-load corners (timing probes)")
    ap.add_argument("--rows", type=Path, help="append each grid point's row here as it finishes (JSON lines)")
    ap.add_argument("--fractions", default=f"{ENERGY_OUTPUT_FRACTION:g}",
                    help="output-swing fractions ending the shipped-table energy window; the fixture's is always kept")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("-o", type=Path, required=True)
    args = ap.parse_args()
    text = args.liberty.read_text()
    temps = [float(x) for x in args.temps.split(",")]
    fractions = sorted({ENERGY_OUTPUT_FRACTION, *map(float, args.fractions.split(","))})
    cells, reference = {}, {}
    for item in args.cell:
        label, path = item.split("=", 1)
        name = label.split(":")[0]
        source = subckt(Path(path).read_text(), name)
        reference[label] = liberty_cell(text, name)
        cells[label] = (name, source, ports(source.splitlines()[0].split()[2:], reference[label]["related_pin"]))
    models = [str(m) for m in args.model]
    keys = list(product(cells, temps))
    with Pool(args.jobs) as pool:
        start = time.time()
        grids = dict(zip(keys, pool.map(input_transcapacitance, [(*cells[c][:3], models, T) for c, T in keys])))
        print(f"stage transcapacitance: {len(keys)} decks, {time.time() - start:.1f} s", flush=True)
        jobs, labels = [], []
        for (label, temperature), factor in product(keys, map(float, args.factors.split(","))):
            lib = reference[label]
            points = list(product(lib["slews"], lib["loads"]))[::args.every]
            if args.corners:
                points = list(product(lib["slews"][::len(lib["slews"]) - 1], lib["loads"][::len(lib["loads"]) - 1]))
            for slew, load in points:
                jobs.append((*cells[label][:3], models, slew * 1e-9, load * 1e-15, factor, temperature,
                             grids[label, temperature], fractions))
                labels.append(label)
        start = time.time()
        rows, skipped = [], []
        sink = args.rows.open("a") if args.rows else None
        for label, row in zip(labels, pool.imap(simulate, jobs)):
            row["label"] = label
            if "skipped" not in row:
                lib = reference[label]
                i = min(range(len(lib["slews"])), key=lambda k: abs(lib["slews"][k] - row["slew"] * 1e9))
                j = min(range(len(lib["loads"])), key=lambda k: abs(lib["loads"][k] - row["load"] * 1e15))
                row.update({f"lib_{k}": float(lib[k][i, j]) * (1e-9 if "power" not in k else 1e-15) for k in TABLES})
            (skipped if "skipped" in row else rows).append(row)
            if sink:
                sink.write(json.dumps(row, default=float) + "\n")
                sink.flush()
        print(f"stage transient: {len(jobs)} runs, {len(skipped)} skipped, {time.time() - start:.1f} s, "
              f"slowest run {max(r['wall_s'] for r in rows + skipped):.1f} s", flush=True)
        for row in skipped:
            print("skipped", row["label"], f"{row['slew'] * 1e12:.1f} ps {row['load'] * 1e15:.3f} fF "
                  f"{row['temperature']:g} C", row["skipped"], flush=True)
    summary = {}
    for row in rows:
        if row["temperature"] != 25:
            continue
        key = f"{row['label']} f={row['factor']}"
        s = summary.setdefault(key, {"points": 0})
        s["points"] += 1
        for metric, (abs_si, rel) in (("cell_fall", (1e-12, .1)), ("cell_rise", (1e-12, .1)),
                                       ("fall_transition", (1e-12, .1)), ("rise_transition", (1e-12, .1))):
            ok = abs(row[metric] - row[f"lib_{metric}"]) <= abs_si + rel * abs(row[f"lib_{metric}"])
            s[metric] = s.get(metric, 0) + ok
        for edge in ("fall", "rise"):
            ref = row[f"lib_{edge}_power"]
            for k in [k for k in row if k.startswith(f"E_{edge}_") and "pin_" not in k and "stored" not in k]:
                s[k] = s.get(k, 0) + gate(row[k], ref)
        # Any attribution between the two arcs keeps the per-cycle supply work. A split can pass both arcs
        # only if that total lies inside the summed tolerance bands.
        total = row["E_fall_vdd_full"] + row["E_rise_vdd_full"]
        lo = sum(row[f"lib_{e}_power"] - 5e-17 - 0.2 * abs(row[f"lib_{e}_power"]) for e in ("fall", "rise"))
        hi = sum(row[f"lib_{e}_power"] + 5e-17 + 0.2 * abs(row[f"lib_{e}_power"]) for e in ("fall", "rise"))
        row["cycle_excess"] = total - (row["lib_fall_power"] + row["lib_rise_power"])
        s["cycle_splittable"] = s.get("cycle_splittable", 0) + (lo <= total <= hi)
    for key, s in summary.items():
        print(key, json.dumps(s, default=float), flush=True)
    for row in sorted(rows, key=lambda r: -abs(r["E_fall_vddcond_full"] - r["lib_fall_power"]))[:6]:
        if row["temperature"] == 25:
            print("worst fall", row["label"], f"{row['slew'] * 1e12:.1f} ps {row['load'] * 1e15:.3f} fF",
                  f"cond {row['E_fall_vddcond_full'] * 1e15:.3f} lib {row['lib_fall_power'] * 1e15:.3f}",
                  f"input-pin {row['E_fall_inpin_vdd_full'] * 1e15:.3f} cycle excess {row['cycle_excess'] * 1e15:.3f} fJ")
    by_t = {}
    for row in rows:
        b = by_t.setdefault((row["label"], row["temperature"]), [0.0, 0.0, 0])
        b[0] += row["E_fall_vddcond_full"]; b[1] += row["E_rise_vddcond_full"]; b[2] += 1
    for (label, temperature), (f, r_, n) in sorted(by_t.items()):
        print(f"temperature {label} {temperature:g} C mean fall {f / n * 1e15:.3f} rise {r_ / n * 1e15:.3f} fJ", flush=True)
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps({"summary": summary, "rows": rows, "skipped": skipped,
                                  "transcapacitance": {f"{c} {T:g}": {k: np.asarray(v).tolist() for k, v in g.items()}
                                                       for (c, T), g in grids.items()}}, indent=1, default=float))

if __name__ == "__main__":
    main()
