"""Runs the decks of _vlsi_spice.py and writes the JSON files the lowswing, clock and gating steps read.

    python -m vlsr.stack.steps._vlsi_build lowswing|clock|gating [--jobs 6]

Voltages are kept as millivolts in base64 int16, one row per node, on the time grid `t` (ps)."""
import base64
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vlsr.stack.steps import _vlsi_spice as S

HERE = Path(__file__).resolve().parent


def pack(rows):
    return base64.b64encode(np.clip(np.round(np.array(rows) * 1000), -32000, 32000).astype("<i2").tobytes()).decode()


def version():
    out = subprocess.run([S.NG, "-v"], capture_output=True, text=True).stdout
    return next((w for w in out.split() if w.startswith("ngspice-")), "ngspice")


def pool(f, jobs, n):
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(f, jobs))


# ------------------------------------------------------------------------------------------------ low swing
HOPS = {45: {0: (1, 0), 1.8125: (1, 1.8125), 3.625: (1, 3.625), 7.25: (1, 7.25), 14.5: (2, 7.25)},
        7: {0: (1, 0), 1.8125: (2, .90625), 3.625: (3, 1.20833), 7.25: (5, 1.45), 14.5: (9, 1.61111)}}
SWING = (0.2, 0.3, 0.4)
SIZES = {45: (1, 2.5, 5), 7: (7, 28, 56)}


def show_grid(late):
    """Display times: from just before the rise of bit 2 to after the strobe that reads bit 3, finer at each strobe."""
    a, per = S.T0 + 2 * S.PERIOD, S.PERIOD
    t = list(np.arange(a - 60, a + 2 * per + 520, 85.0))
    for k in range(3):
        t += list(a + k * per + np.array([-5, 5, 15, 25, 35, 45, 55, 65, 80, 95, 110, 130, 150, 180, 220, 270, 330]))
        if k < 2:
            t += list(a + k * per + per / 2 + np.array([0, 12, 25, 40, 60, 100]))
        t += list(a + k * per + late + np.array([0, 10, 20, 35, 55]))
    return np.array(sorted(set(np.round(t, 1))))


def one_hop(job):
    node, hop, vs, m = job
    try:
        deck, keep, bits, v = S.lowswing_deck(node, "typical", hop, vs, m)
        r = S.run(deck, node)
        t, per, n = r["time"], S.PERIOD, len(bits)
        flips = [int(bits[i] != (bits[i - 1] if i else 0)) for i in range(n)]

        def cycles(rail, lag):           # charge per cycle from the rail, at the full supply (the swing rail is a linear regulator)
            i = -r[f"i({rail})"]
            if rail == "vsw":
                i = np.maximum(i, 0)         # a regulator cannot take charge back
            q = np.concatenate([[0], np.cumsum((i[1:] + i[:-1]) / 2 * np.diff(t))]) * 1e-12 * v * 1e15
            e = [np.interp(S.T0 + (k + 1 + lag) * per, t, q) - np.interp(S.T0 + (k + lag) * per, t, q) for k in range(n)]
            rest = [e[k] for k in range(1, n) if not flips[k]]
            move = [e[k] for k in range(n) if flips[k]]
            return float(np.mean(rest)), float(np.mean(move) - np.mean(rest))
        wire, drv, lat = cycles("vsw", 0), cycles("vtx", 0), cycles("vlat", 1)
        core = [sum(x) for x in zip(cycles("vsa", 1), cycles("vck", 1))]
        buf = cycles("vcb", 1)
        # when the latch decides: half supply on the winning output, from the strobe
        a = S.T0 + 3 * per + 7.5
        on = r["v(on)"]
        i = np.where((t > a) & (on > v / 2))[0]
        g = show_grid(S.LAUNCH[node])
        far = keep[5]
        qb = [np.interp(S.T0 + (k + 1.8) * per, t, r["v(qb)"]) > v / 2 for k in range(n)]
        half = np.where((t > S.T0 + 2 * per + S.LAUNCH[node]) & (r[f"v({far})"] > vs / 2))[0]
        out = dict(node=node, hop=hop, vs=vs, m=m, deck=S.digest(deck), wire=wire, driver=drv, latch=[core[0], core[1]], clock=buf, sr=lat,
                   decide_ps=float(t[i[0]] - a) if len(i) else None, half_ps=float(t[half[0]] - S.T0 - 2 * per - S.LAUNCH[node]) if len(half) else None,
                   errors=int(sum(int(q) != b for q, b in zip(qb[1:], bits[1:]))),
                   wave=pack([np.interp(g, t, r[f"v({x})"]) for x in keep]))
    except RuntimeError as error:
        out = dict(node=node, hop=hop, vs=vs, m=m, failed=str(error)[-160:])
    try:
        deck, keep, bits, v = S.lowswing_deck(node, "slow", hop, vs, m, "worst")
        r = S.run(deck, node)
        t, far = r["time"], keep[5]
        out["margin_slow_mv"] = 1000 * float(min((1 if b else -1) * (np.interp(S.T0 + (k + 1) * S.PERIOD + 7.5, t, r[f"v({far})"]) - vs / 2) for k, b in enumerate(bits)))
        # what the line ends at, against the swing asked for: an NMOS pull-up stops a threshold below its gate
        out["high_slow_mv"] = 1000 * float(np.interp(S.T0 + 3 * S.PERIOD, t, r[f"v({far})"]))
    except RuntimeError as error:
        out["margin_failed"] = str(error)[-160:]
    return out


def flip_point(node, corner, vs, m, shift, span=.2, steps=10):
    lo, hi = -span, span

    def high(x):
        r = S.run(S.offset_deck(node, corner, vs, m, shift, x), node)
        return (r["v(op)"] - r["v(on)"])[-1] > 0
    a = high(lo)
    if high(hi) == a:
        return float("nan")
    for _ in range(steps):
        x = (lo + hi) / 2
        lo, hi = (x, hi) if high(x) == a else (lo, x)
    return (lo + hi) / 2


def offset(job):
    """Input offset of the comparator, one sigma, from one threshold shift at a time (Pelgrom's law gives each shift)."""
    node, vs, m = job
    parts, d = {}, S.SA[node]
    for dev, w in (("inp", d["inp"]), ("ccpp", d["ccp"]), ("ccnp", d["ccn"])):
        width = w * m if node == 45 else max(1, round(w * m))
        sv = S.A_VT[node] * 1e-3 / math.sqrt(S.AREA[node](width))
        parts[dev] = [1000 * sv, 1000 * abs(flip_point(node, "slow", vs, m, {dev: sv}))]
    return dict(node=node, vs=vs, m=m, parts=parts, sigma_mv=math.sqrt(2 * sum(p[1] ** 2 for p in parts.values())))     # each device has a twin


def full(job):
    node, L = job
    deck, keep, v, n = S.fullswing_deck(node, "typical", L)
    r = S.run(deck, node)
    t = r["time"]
    q = -np.trapezoid(r["i(vdr)"], t) * 1e-12 * v * 1e15
    quiet = (t > S.T0) & (t < S.T0 + 2 * S.PERIOD)            # before the first flip: later ones can still be on their way
    leak = -np.trapezoid(r["i(vdr)"][quiet], t[quiet]) * 1e-12 * v * 1e15 / 2
    cross = [t[np.where((t > S.T0 + 2 * S.PERIOD) & (abs(np.sign(r[f"v({x})"] - v / 2) - np.sign(np.interp(S.T0 + 2 * S.PERIOD, t, r[f"v({x})"]) - v / 2)) > 1))[0][0]] for x in ("din", keep[-1])]
    g = show_grid(S.LAUNCH[node])
    return dict(node=node, length=L, repeaters=n, deck=S.digest(deck), toggle_fj=float((q - leak * t[-1] / S.PERIOD) / 4), leak_fj=float(leak),
                delay_ps=float(cross[1] - cross[0]), nodes=keep, wave=pack([np.interp(g, t, r[f"v({x})"]) for x in keep]))


def at_twice_the_clock():
    """The 7.25 mm link when the bus runs at twice the array clock: in one stage, and in two."""
    keep = S.PERIOD, S.T0
    S.PERIOD = S.T0 = keep[0] / 2
    try:
        rows = []
        for stages in (1, 2):
            r = one_hop((45, 7.25 / stages, .3, 2.5))
            rows.append(dict(stages=stages, margin_slow_mv=r["margin_slow_mv"], fj=stages * sum(r[k][0] + .5 * r[k][1] for k in ("wire", "driver", "latch", "clock", "sr"))))
        return rows
    finally:
        S.PERIOD, S.T0 = keep


def lowswing(n):
    jobs = [(node, hop, vs, m) for node in (45, 7) for hop in sorted({h for _, h in HOPS[node].values()}) for vs in SWING for m in SIZES[node]]
    hops = pool(one_hop, jobs, n)
    offs = pool(offset, [(node, vs, m) for node in (45, 7) for vs in SWING for m in SIZES[node]], n)
    fs = pool(full, [(node, L) for node in (45, 7) for L in HOPS[node]], n)
    out = dict(tool=version(), period_ps=S.PERIOD, twice=at_twice_the_clock(), supply={str(k): v["typical"][1] for k, v in S.CORNERS.items()}, slow={str(k): v["slow"] for k, v in S.CORNERS.items()},
               wire={str(k): S.wire(k) for k in (45, 7)}, bond_ff=S.BOND_FF, a_vt={str(k): v for k, v in S.A_VT.items()}, sizes={str(k): v for k, v in SIZES.items()},
               swing=SWING, hops={str(k): {str(L): h for L, h in v.items()} for k, v in HOPS.items()}, latch={str(k): v for k, v in S.SA.items()},
               tx={str(k): v for k, v in S.TX.items()}, t={str(k): [float(x) for x in show_grid(S.LAUNCH[k]) - S.T0 - 2 * S.PERIOD] for k in (45, 7)},
               nodes=["din", "up", "dn_gate", "near", "mid", "far", "vref", "clk", "clkb", "tail", "dp", "dn", "op", "on", "q"],
               links=hops, offsets=offs, full=fs)
    (HERE / "_lowswing.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    for r in hops:
        print(r["node"], r["hop"], r["vs"], r["m"], {k: [round(x, 2) for x in r[k]] for k in ("wire", "driver", "latch", "clock", "sr") if k in r}, r.get("decide_ps"), r.get("half_ps"), r.get("errors"),
              round(r.get("margin_slow_mv", -999)), round(r.get("high_slow_mv", -999)), r.get("failed"), r.get("margin_failed"))
    for r in offs:
        print(r)
    for r in fs:
        print({k: v for k, v in r.items() if k not in ("wave", "nodes")})


# ------------------------------------------------------------------------------------------------ clock
EDGE = np.array(sorted(set(list(np.arange(-260, 421, 20.0)) + list(np.arange(-80, 121, 5.0)))))


def settle(node, corner, dirn, lead=None, lag=None, keep=False):
    """One data edge `lead` ps before the clock edge (or `lag` after it). Returns clock-to-output, or None if the other value was kept."""
    T = S.CK_T
    clock = (0, [400, 1000, T, T + 700])
    one = 1 if dirn == "rise" else 0
    if lag is None:                      # the old output is the opposite of the new data: does the new value get in?
        data, want = (1 - one, [T - lead]), one
    else:                                # the old data has just been set, the output still holds the new value: is the old data kept?
        data, want = (one, [900, T + lag]), 1 - one
    deck, nodes, v = S.cell_deck(node, corner, "flop", data, clock, T + 690)
    r = S.run(deck, node)
    t, q = r["time"], r[f"v({nodes['q'].lower()})"]
    q = v - q if node == 7 else q        # the 7 nm cell has only an inverted output
    after = t > T
    hit = np.where(after & ((q > v / 2) == bool(want)))[0]
    c2q = float(np.interp(v / 2, *(lambda a, b: (a, b) if a[0] < a[1] else (a[::-1], b[::-1]))(q[hit[0] - 1:hit[0] + 1], t[hit[0] - 1:hit[0] + 1])) - T) if len(hit) and (q[-1] > v / 2) == bool(want) else None
    if not keep:
        return c2q
    return c2q, pack([np.interp(T + EDGE, t, r[f"v({n.lower()})"]) for n in nodes.values()]), S.digest(deck)


def edge_of(f, good, bad, steps=9):
    """Bisect to where f stops being true."""
    for _ in range(steps):
        x = (good + bad) / 2
        good, bad = (x, bad) if f(x) else (good, x)
    return good


def flop(job):
    node, corner = job
    out = dict(node=node, corner=corner, supply=S.CORNERS[node][corner][1], temp=S.CORNERS[node][corner][2])
    for d in ("rise", "fall"):
        base, base_h = settle(node, corner, d, lead=400), settle(node, corner, d, lag=400)
        near = lambda x, b, **k: (lambda c: c is not None and c < 1.1 * b)(settle(node, corner, d, **k))
        out[d] = dict(c2q_ps=base, setup_ps=edge_of(lambda x: near(x, base, lead=x), 300, -100), c2q_old_ps=base_h, hold_ps=edge_of(lambda x: near(x, base_h, lag=x), 300, -100),
                      captured_until_ps=edge_of(lambda x: settle(node, corner, d, lead=x) is not None, 300, -100, 12))
    lim = out["rise"]["captured_until_ps"]
    out["edges"] = []
    for x in [240, 150, 90, 50] + [lim + y for y in (25, 12, 6, 3, 1.2, .4, .08)] + [lim - y for y in (.3, 3, 10, 25, 60, 120, 200)]:
        c, w, h = settle(node, corner, "rise", lead=x, keep=True)
        out["edges"].append(dict(lead_ps=float(x), c2q_ps=c, wave=w, deck=h))
    out["edges"].sort(key=lambda e: -e["lead_ps"])
    out["held"] = [[float(x), settle(node, corner, "rise", lag=x)] for x in (-60, -40, -30, -25, -20, -15, -10, -6, -3, 0, 3, 6, 10, 15, 25, 40, 60, 100, 150, 240)]
    return out


def other(job):
    node, cell = job
    P = 800.0
    clock = (0, [300 + k * P / 2 for k in range(9)])
    # the latch: data moves while it is open and while it is shut. The clock gate: the enable moves during both clock phases.
    data = (0, [420, 560, 860, 1240, 1420, 1900, 2060, 2260, 2660, 2900]) if cell == "latch" else (0, [900, 1300, 1700, 2620, 2700, 2800])
    deck, nodes, v = S.cell_deck(node, "typical", cell, data, clock, 3500)
    r = S.run(deck, node)
    g = np.arange(100, 3400, 15.0)
    return dict(node=node, cell=cell, t=[float(x) for x in g], deck=S.digest(deck), wave=pack([np.interp(g, r["time"], r[f"v({n.lower()})"]) for n in nodes.values()]), keys=list(nodes))


def die_tree():
    """The clock tree OpenROAD built on the placed 45 nm die (die/runs/fp/fp_cts.def), timed here with the engine's Liberty tables
    for the same buffer. Coordinates in um."""
    import re
    from vlsr import clock_htree as H
    run = Path.home() / "noblewoods-report/die/runs/fp"
    comp, nets, mode, cur = {}, {}, None, None
    with open(run / "fp_cts.def") as f:
        for line in f:
            if line.startswith("COMPONENTS"):
                mode = "C"
            elif line.startswith("NETS"):
                mode = "N"
            elif line.startswith("END "):
                mode = None
            elif mode == "C":
                m = re.match(r"\s*- (\S+) (\S+)", line)
                if m:
                    cur = m[1]
                    comp[cur] = [m[2], 0, 0]
                m = re.search(r"\+ (?:PLACED|FIXED) \( (-?\d+) (-?\d+) \)", line)
                if m:
                    comp[cur][1:] = [int(m[1]) / 2000, int(m[2]) / 2000]
            elif mode == "N":
                m = re.match(r"\s*- (\S+)", line)
                if m:
                    cur = m[1]
                    nets[cur] = []
                if "ROUTED" not in line and "NEW" not in line:
                    nets[cur] += re.findall(r"\( (\S+) (\S+) \)", line)
    kids = {}
    for pins in nets.values():
        src = next((a for a, b in pins if b == "Z"), "clk")
        kids[src] = [a for a, b in pins if a in comp and b != "Z"]
    c = H.clock_cell()
    pin = (28982750 / 2000, 57965500 / 2000)
    log2 = math.log(2)

    def wire_ps(um):
        return log2 * c.r_ohm_per_um * um * (c.c_ff_per_um * um / 2 + c.input_ff) * 1e-3
    root = kids["clk"][0]
    first = abs(comp[root][1] - pin[0]) + abs(comp[root][2] - pin[1])
    order, stack = [], [(root, -1, wire_ps(first), 20.0, 1)]
    xy, arr, parent, sinks, wire, depth, ends = [], [], [], [], first, 0, 0
    while stack:                         # parents first; a chain of repeaters stays contiguous, so most parents are "the one before"
        b, par, a, slew, lev = stack.pop()
        i = len(order)
        order.append(b)
        x, y = comp[b][1:]
        xy.append((x, y)); arr.append(a); parent.append(par)
        ks = kids.get(b, [])
        ends += not ks
        L = [abs(comp[k][1] - x) + abs(comp[k][2] - y) for k in ks]
        wire += sum(L)
        load = sum(L) * c.c_ff_per_um + len(ks) * c.input_ff
        d, tr = c.delay(slew, load), c.transition(slew, load)
        for k, um in zip(ks, L):
            t = a + d + wire_ps(um)
            if comp[k][0].startswith("CLKBUF"):
                stack.append((k, i, t, math.hypot(tr, c.slew_rc * wire_ps(um) / log2), lev + 1))
            else:
                sinks.append((comp[k][1], comp[k][2], t))
                depth = max(depth, lev)
    i16 = lambda a, u: base64.b64encode(np.round(np.array(a) / u).astype("<u2").tobytes()).decode()
    jumps = [(i, p) for i, p in enumerate(parent) if p != i - 1]
    cts = json.loads((run / "cts_summary.json").read_text())
    W = json.loads((run / "plan.json").read_text())["die_um"]
    blocks = {b["block"]: (b["w_um"], b["h_um"]) for b in json.loads((run / "plan.json").read_text())["blocks"]}
    kinds = {}
    for k, (cell, x, y) in comp.items():
        if not cell.startswith("CLKBUF"):
            kinds.setdefault(cell, []).append((round(x), round(y)))
    big = {k: v for k, v in kinds.items() if len(v) <= 70}
    return dict(die_um=W, buffers=len(order), depth=depth, dead_ends=ends, sinks=len(sinks), wire_mm=wire / 1000, power_w=cts["cts_clock_power_w_typ"],
                sta_ns=cts["arrival_typ_ns"], ours_ns=[min(s[2] for s in sinks) / 1000, max(s[2] for s in sinks) / 1000], model=cts["model"], pin=pin,
                outside=int(sum(not (0 <= x <= W[0] and 0 <= y <= W[1]) for x, y in xy)),
                xy=base64.b64encode(np.round(np.array(xy).ravel()).astype("<i2").tobytes()).decode(), arrival=i16(arr, 10), jump_at=base64.b64encode(np.array([j[0] for j in jumps], "<i4").tobytes()).decode(),
                jump_to=base64.b64encode(np.array([j[1] for j in jumps], "<i4").tobytes()).decode(), sink=i16(np.array([(s[0], s[1], s[2] / 10) for s in sinks]).ravel(), 1),
                blocks=[dict(kind=k, w=blocks.get(k, blocks.get({"vector_bank": "vector", "gdn_tile": "tile", "fdiv": "div"}.get(k, k), (200, 200)))[0],
                             h=blocks.get(k, blocks.get({"vector_bank": "vector", "gdn_tile": "tile", "fdiv": "div"}.get(k, k), (200, 200)))[1], at=v) for k, v in big.items()])


def clock(n):
    flops = pool(flop, [(node, c) for node in (45, 7) for c in ("slow", "typical", "fast")], n)
    cells = pool(other, [(45, "latch"), (45, "gate"), (7, "gate")], n)
    tree = die_tree()
    out = dict(tool=version(), edge_t=[float(x) for x in EDGE], keys={f"{k[0]}_{k[1]}": list(v[1]) for k, v in S.CELLS.items()}, load_ff={str(k): v for k, v in S.LOAD.items()}, flops=flops, cells=cells, tree=tree)
    (HERE / "_clock.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    for f in flops:
        print(f["node"], f["corner"], f["rise"], f["fall"], [(round(e["lead_ps"], 1), e["c2q_ps"] and round(e["c2q_ps"], 1)) for e in f["edges"]], f["held"])
    print({k: v for k, v in tree.items() if not isinstance(v, str) and k != "blocks"}, [(b["kind"], len(b["at"])) for b in tree["blocks"]])


# ------------------------------------------------------------------------------------------------ gating
TEMPS = (0, 25, 50, 75, 100, 125)


def leak(job):
    node, flav, T = job
    off, on = S.run(S.leak_deck(node, flav, T), node), S.run(S.leak_deck(node, flav, T, True), node)
    last = {k: float(v[-1]) for k, v in off.items()}
    # currents into the device: source current is the channel, gate current tunnels through the oxide, body current is the junction
    return dict(node=node, flavour=flav, temp=T, channel=abs(last["i(vs)"]), gate_off=abs(last["i(vg)"]), body=abs(last["i(vb)"]), gate_on=abs(float(on["i(vg)"][-1])))


def idvg(job):
    node, flav, T = job
    r = S.run(S.idvg_deck(node, flav, T), node)
    i = np.abs(r["i(vs)"])
    return dict(node=node, flavour=flav, temp=T, vg=[round(float(x), 4) for x in r["v(g)"]], log_i=[round(float(math.log10(max(x, 1e-18))), 3) for x in i])


def supply(job):
    node, v, T = job
    edge = 20.0 if v > .75 * S.CORNERS[node]["typical"][1] else 20 * math.exp((.75 * S.CORNERS[node]["typical"][1] - v) * 11)
    for _ in range(6):
        deck, per = S.fo4_deck(node, v, T, edge)
        r = S.run(deck, node)
        t = r["time"]
        a, b = r["v(n2)"], r["v(n3)"]

        def cross(x, up, t0):
            i = np.where((t[1:] > t0) & ((x[:-1] < v / 2) == up) & ((x[1:] >= v / 2) == up))[0]
            return float(np.interp(v / 2, x[i[0]:i[0] + 2] if up else x[i[0]:i[0] + 2][::-1], t[i[0]:i[0] + 2] if up else t[i[0]:i[0] + 2][::-1])) if len(i) else None
        ends = [cross(a, True, per), cross(b, False, per), cross(a, False, per), cross(b, True, per)]
        if None not in ends:
            d = (ends[1] - ends[0] + ends[3] - ends[2]) / 2
            if .5 < d / edge < 2.2:
                break
            edge = max(d, .5)
        else:
            edge *= 3
    q = np.concatenate([[0], np.cumsum(-(r["i(vm)"][1:] + r["i(vm)"][:-1]) / 2 * np.diff(t))])
    late = lambda x0, x1: float((np.interp(x1, t, q) - np.interp(x0, t, q)) / (x1 - x0))         # A, over a still stretch
    lk = (late(per * 1.45 , per * 1.55) + late(per * 1.9, per * 1.99)) / 2
    e = float((np.interp(2 * per, t, q) - np.interp(per, t, q)) * v * 1e-12)
    return dict(node=node, v=v, temp=T, fo4_ps=float(d), leak_w=lk * v / 16, energy_j=(e - lk * v * per * 1e-12) / 16)        # per unit inverter of the measured stage


def wake(T):
    deck, v, off, stop = S.power_gate_deck(T)
    r = S.run(deck)
    t, i = r["time"] / 1000, -r["i(vdd)"]
    q = np.concatenate([[0], np.cumsum((i[1:] + i[:-1]) / 2 * np.diff(t))]) * 1e-9
    at = lambda x: float(np.interp(x, t, q))
    p_on = (at(stop) - at(stop - 50)) / 50e-9 * v
    p_off = (at(off - 1) - at(off - 200)) / 199e-9 * v
    e = (at(stop) - at(off)) * v - p_on * (stop - off) * 1e-9
    rail = r["v(rail)"]
    up = np.where((t > off) & (rail > .95 * v))[0]
    g = np.array(sorted(set(list(np.linspace(0, off, 60)) + list(np.linspace(off, off + 60, 40)) + list(np.linspace(off + 60, stop, 50)))))
    return dict(temp=T, supply=v, off_ns=off, stop_ns=stop, deck=S.digest(deck), p_on_w=p_on, p_off_w=p_off, wake_j=e, breakeven_ns=e / (p_on - p_off) * 1e9, peak_a=float(i[t > off].max()),
                wake_ns=float(t[up[0]] - off) if len(up) else None, rail_on=float(rail[-1]), t=[round(float(x), 2) for x in g], rail=[round(float(x), 4) for x in np.interp(g, t, rail)],
                current=[round(float(x), 5) for x in np.interp(g, t, i)], gate=[round(float(x), 4) for x in np.interp(g, t, r["v(g)"])])


def gating(n):
    leaks = pool(leak, [(node, f, T) for node in (45, 7) for f in S.FLAVOURS[node] for T in TEMPS], n)
    curves = pool(idvg, [(node, f, T) for node in (45, 7) for f in S.FLAVOURS[node] for T in (25, 125)], n)
    volts = {45: (.3, .35, .4, .45, .5, .55, .6, .65, .7, .8, .9, 1.0, 1.1, 1.2), 7: (.25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8)}
    dv = pool(supply, [(node, v, T) for node in (45, 7) for v in volts[node] for T in (25, 85)], n)
    gates = pool(wake, [27, 85], n)
    out = dict(tool=version(), leak=leaks, idvg=curves, supply=dv, wake=gates, gate=S.GATE)
    (HERE / "_gating.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    for r in leaks + dv:
        print(r)
    for r in gates:
        print({k: v for k, v in r.items() if not isinstance(v, list)})


if __name__ == "__main__":
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6
    globals()[sys.argv[1]](jobs)
