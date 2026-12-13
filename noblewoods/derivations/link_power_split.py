"""Compute power dissipation by endpoint, repeated wire section, bond, and package link.

The derivation places the circuit model's transmitter, channel and receiver components
on the physical regions that dissipate their switching and idle power.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from noblewoods._resources import resource_path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = resource_path("data", "derivations", "link_power_split.json")

N_SUB = 64                  # pi sections per distributed RC element (numerical; 32 -> 64 changes shares < 1e-4)
R_SHORT_OHM = 1e-6          # a series resistance below this is a short (a zero-length stub)

# Where each part of a link sits: "tx" / "rx" = the transmitting / receiving end's die, "route" = along
# an on-die wire (x = fraction of the route from the TX end), "off" = interposer / package (RDL,
# microbumps), "bond" = the bond itself (between the two dies; split half to each).
WHERE = ("tx", "rx", "route", "off", "bond")


# --------------------------------------------------------------------------------------
# 1. Resistive dissipation in an RC chain charged by a step
# --------------------------------------------------------------------------------------

def rc_dissipation(caps: Sequence[float], res: Sequence[Tuple[int, int, float]]) -> List[float]:
    """Energy dissipated in each resistor of a linear RC network when an ideal unit step charges it from 0.

    ``caps[i]`` = capacitance of node i to ground (> 0), ``res`` = (a, b, R) with a = -1 for the ideal
    source node. Returns E_k (same units as C x V^2 with V = 1); sum(E_k) = sum(caps)/2 exactly. Exact for
    the linear network: with e = v - 1, C de/dt = -G e, y = C^(1/2) e, S = C^(-1/2) G C^(-1/2) = Q L Q^T,
    the current of resistor k is sum_m u_m z_m exp(-l_m t) / R_k (u = Q^T C^(-1/2) d_k, z = Q^T y(0)), so
    integral R i^2 dt = sum_mn u_m z_m u_n z_n / (R_k (l_m + l_n))."""
    c = np.asarray(caps, dtype=float)
    if np.any(c <= 0):
        raise ValueError("every node needs a capacitance > 0 (merge series resistors across empty nodes)")
    n = len(c)
    G = np.zeros((n, n))
    for a, b, r in res:
        g = 1.0 / r
        G[b, b] += g
        if a >= 0:
            G[a, a] += g
            G[a, b] -= g
            G[b, a] -= g
    s = 1.0 / np.sqrt(c)
    lam, Q = np.linalg.eigh(s[:, None] * G * s[None, :])
    z = Q.T @ (-np.sqrt(c))
    inv = 1.0 / (lam[:, None] + lam[None, :])
    out = []
    for a, b, r in res:
        d = np.zeros(n)
        d[b] -= 1.0
        if a >= 0:
            d[a] += 1.0
        v = (Q.T @ (s * d)) * z
        out.append(float(v @ inv @ v) / r)
    return out


def _chain(items: Sequence[Tuple[Any, ...]]) -> Tuple[List[float], List[Tuple[int, int, float]], List[List[Tuple[float, Any]]]]:
    """A source-driven chain from ``items`` ("C", c) / ("R", r, tag): nodes are created by resistors,
    capacitors add to the current node. Series resistors with no capacitance between them are merged
    (their energy is split by resistance: same current); resistors below R_SHORT_OHM are shorts."""
    caps: List[float] = []
    res: List[Tuple[int, int, float]] = []
    parts: List[List[Tuple[float, Any]]] = []
    node = -1
    pending: List[Tuple[float, Any]] = []
    for it in items:
        if it[0] == "R":
            if it[1] >= R_SHORT_OHM:
                pending.append((float(it[1]), it[2]))
        elif it[0] == "C":
            if it[1] <= 0:
                continue
            if pending:
                caps.append(0.0)
                res.append((node, len(caps) - 1, sum(p[0] for p in pending)))
                parts.append(pending)
                node, pending = len(caps) - 1, []
            if node < 0:
                raise ValueError("capacitance before the first resistor: the source node is ideal")
            caps[node] += float(it[1])
        else:
            raise ValueError(it)
    if pending:
        raise ValueError("chain ends in a resistor with no capacitance after it")
    return caps, res, parts


# --------------------------------------------------------------------------------------
# 1b. The driver as the card's measured DC I-V (velocity-saturated: a current source over most of the swing)
# --------------------------------------------------------------------------------------

IV_STEP_V = 0.01            # DC sweep step of the unit inverter's output (numerical)


def driver_iv(tech: Any = "45nm", vdd: Optional[float] = None) -> Dict[str, Any]:
    """DC output I-V of the tech's unit inverter with its input fully on, measured with ngspice on the tech's
    card (TT): ``i_pu[v]`` = pull-up current into an output held at v (input low), ``i_pd[v]`` = pull-down
    current out of it (input high), amps for size 1. Cached per (tech, vdd); published in the JSON
    (``driver_iv``) so that users without ngspice read the same table."""
    from silicon.tech import load_tech

    ts = load_tech(tech)
    v = float(vdd if vdd is not None else ts.vdd_nom)
    key = (ts.name, round(v, 6))
    if key not in _IV_CACHE and JSON_PATH.exists():          # the published table (no ngspice needed)
        for t in json.loads(JSON_PATH.read_text()).get("driver_iv", []):
            if (t["tech"], round(t["vdd"], 6)) == key and t["card"] == ts.card.label:
                _IV_CACHE[key] = t
    if key not in _IV_CACHE:
        from silicon.netlist import Inst, Netlist, VSrc, unit_inverter
        from silicon.spice_runner import ngspice_version, run_ngspice_cir

        curves = {}
        for name, vin in (("i_pu", 0.0), ("i_pd", v)):
            nl = Netlist(f"unit inverter output I-V, input {vin} V", ts, "TT")
            nl.sub(unit_inverter(ts))
            nl.add(VSrc("dd", "vdd", "0", v), VSrc("in", "g", "0", vin), VSrc("out", "o", "0", 0.0),
                   Inst("x", ("g", "o", "vdd", "0"), "inv1x", (("mult", 1.0),)))
            txt = nl.to_ngspice().split("\n.tran")[0] + f"\n.dc Vout 0 {v} {IV_STEP_V}\n.print dc i(Vout)\n.end\n"
            out = run_ngspice_cir(txt)
            rows = re.findall(r"^\d+\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$", out, flags=re.MULTILINE)
            vv = np.array([float(a) for a, _ in rows])
            ii = np.array([float(b) for _, b in rows])
            # i(Vout) > 0: current flowing from the output node into the source (the pull-up sourcing)
            curves[name] = (vv, ii if name == "i_pu" else -ii)
        vv = curves["i_pu"][0]
        _IV_CACHE[key] = {"tech": ts.name, "vdd": v, "card": ts.card.label, "simulator": ngspice_version(),
                          "v": vv.tolist(), "i_pu": curves["i_pu"][1].tolist(),
                          "i_pd": np.interp(vv, *curves["i_pd"]).tolist()}
    return _IV_CACHE[key]


_IV_CACHE: Dict[Tuple[str, float], Dict[str, Any]] = {}


def _iv_dissipation(caps: Sequence[float], res: Sequence[Tuple[int, int, float]], iv: Mapping[str, Any],
                    size: float, steps_per_decade: int = 400) -> Tuple[float, List[float], float]:
    """Driver dissipation and each resistor's dissipation of one rising and one falling full-swing edge when
    a size-``size`` inverter with the measured DC I-V (step input) drives node 0 of the RC chain ``caps``/
    ``res`` (resistors between nodes only). Backward Euler on geometric time steps with Newton on the driver
    node. Returns (E_driver, [E_k], E_stored) per edge averaged over rise and fall, in fF V^2 units."""
    c = np.asarray(caps, float) * 1e-15
    n = len(c)
    G = np.zeros((n, n))
    for a, b, r in res:
        g = 1.0 / r
        G[a, a] += g
        G[b, b] += g
        G[a, b] -= g
        G[b, a] -= g
    V = iv["vdd"]
    vt = np.asarray(iv["v"])
    r_tot = sum(r for _, _, r in res) + V / (size * max(iv["i_pu"]))
    tau = r_tot * c.sum()
    t_end, dt = 40.0 * tau, 1e-5 * tau
    grow = 10.0 ** (1.0 / steps_per_decade)
    e_drv, e_res = 0.0, np.zeros(len(res))
    for edge in ("rise", "fall"):
        cur = np.asarray(iv["i_pu"] if edge == "rise" else iv["i_pd"]) * size

        def i_d(v0: float) -> Tuple[float, float]:
            # current into node 0 and its derivative: rise sources i_pu(v0); fall sinks i_pd(v0)
            i = float(np.interp(v0, vt, cur))
            di = float(np.interp(v0 + 1e-4, vt, cur) - np.interp(v0 - 1e-4, vt, cur)) / 2e-4
            return (i, di) if edge == "rise" else (-i, -di)

        v = np.zeros(n) if edge == "rise" else np.full(n, V)
        t, h = 0.0, dt
        while t < t_end:
            A = np.diag(c / h) + G
            rhs0 = c / h * v
            x = v.copy()
            for _ in range(4):
                i0, g0 = i_d(x[0])
                A2 = A.copy()
                A2[0, 0] -= g0
                rhs = rhs0.copy()
                rhs[0] += i0 - g0 * x[0]
                x_new = np.linalg.solve(A2, rhs)
                if abs(x_new[0] - x[0]) < 1e-9:
                    x = x_new
                    break
                x = x_new
            i0, _ = i_d(x[0])
            vds = (V - x[0]) if edge == "rise" else x[0]
            e_drv += abs(i0) * vds * h
            for k, (a, b, r) in enumerate(res):
                e_res[k] += (x[a] - x[b]) ** 2 / r * h
            v, t, h = x, t + h, h * grow
    stored = 0.5 * float(c.sum()) * V * V
    s = 1e15 / (V * V)                             # back to fF (x V^2 = 1) units, per edge
    return 0.5 * e_drv * s, list(0.5 * e_res * s), stored * s


def channel_split(r_drv_ohm: float, ch: Any, c_near_ff: float = 0.0, c_far_ff: float = 0.0,
                  n_sub: int = N_SUB, iv: Optional[Mapping[str, Any]] = None, size: float = 1.0) -> Dict[str, Any]:
    """Shares of the charging energy of (near cap + channel + far cap) dissipated in the driver and in each
    channel resistance. ``ch`` = silicon.links.Channel (elements C, R, RC with the Miller factor applied
    to coupling capacitance). Driver: a linear resistance ``r_drv_ohm`` under a step (exact closed form), or,
    with ``iv`` (driver_iv), a size-``size`` inverter with the card's DC I-V (rise and fall averaged).
    Returns ``{"driver": f, "elems": [{"elem": i, "x0": .., "x1": .., "f": ..}], "c_ff": total C}``; x0/x1 =
    position inside channel element i (0..1)."""
    if iv is not None:
        if c_near_ff <= 0:
            raise ValueError("the I-V driver needs the driver's own output capacitance (c_near_ff > 0)")
        n_sub = min(n_sub, 24)                    # time-domain solve: 24 sections (32 changes shares < 1e-3)
    m = ch.miller
    items: List[Tuple[Any, ...]] = [("R", r_drv_ohm, ("drv",)), ("C", c_near_ff)]
    for i, e in enumerate(ch.elems):
        if e[0] == "C":
            items.append(("C", e[1] + m * e[2]))
        elif e[0] == "R":
            items.append(("R", e[1], ("elem", i, 0.0, 1.0)))
        elif e[0] == "RC":
            r, cc = e[1] / n_sub, (e[2] + m * e[3]) / n_sub
            for s in range(n_sub):
                items += [("C", 0.5 * cc), ("R", r, ("elem", i, s / n_sub, (s + 1) / n_sub)), ("C", 0.5 * cc)]
        else:
            raise ValueError(e)
    items.append(("C", c_far_ff))
    caps, res, parts = _chain(items)
    tot = 0.5 * sum(caps)
    if iv is None:
        e = rc_dissipation(caps, res)
        if not math.isclose(sum(e), tot, rel_tol=1e-6):
            raise AssertionError(f"dissipation {sum(e)} != stored {tot}")
    else:
        if parts[0] != [(float(r_drv_ohm), ("drv",))]:
            raise ValueError("the I-V driver must drive a node with capacitance (no series channel R at the driver)")
        e_drv, e_r, _ = _iv_dissipation(caps, [(a, b, r) for a, b, r in res[1:]], iv, size)
        e = [e_drv] + e_r
        if not math.isclose(sum(e), tot, rel_tol=0.02):        # time-step discretisation, checked
            raise AssertionError(f"I-V dissipation {sum(e)} != stored {tot}")
        tot = sum(e)                                           # shares of what the solver dissipated
    out: Dict[str, Any] = {"driver": 0.0, "elems": [], "c_ff": sum(caps)}
    for ek, pk in zip(e, parts):
        rsum = sum(p[0] for p in pk)
        for r, tag in pk:
            f = float(ek * r / rsum / tot)
            if tag[0] == "drv":
                out["driver"] += f
            else:
                out["elems"].append({"elem": tag[1], "x0": tag[2], "x1": tag[3], "f": f})
    if r_drv_ohm < R_SHORT_OHM:
        raise ValueError("driver resistance must be > 0")
    return out


# --------------------------------------------------------------------------------------
# 2. Energy of a derived link by site
# --------------------------------------------------------------------------------------

def _elem_where(kind: str, ch: Any, i: int) -> str:
    """Location of channel element i: on-die wire -> route; interposer bumps and RDL -> off die; a bond's
    landing-metal stub -> TX die, the bond -> between the dies."""
    if kind == "wire_2d":
        return "route"
    if kind == "interposer_25d":
        return "off"
    # bond_channel: C(stub/2), R(stub), C(stub/2), R(bond), C(far pad)
    return "tx" if i <= 2 else "bond"


def _site(where: str, x: float = 0.0, toggle: float = 0.0, fixed: float = 0.0, leak: float = 0.0,
          what: str = "") -> Dict[str, Any]:
    return {"where": where, "x": x, "e_toggle_pj": toggle, "e_fixed_pj": fixed, "p_leak_uw": leak, "what": what}


def design_for(tech: Any, kind: str, params: Mapping[str, Any]):
    """(TechSpec, resolved params, Channel, LinkDesign) of a derived link, as silicon.links derives it."""
    from silicon.links import characterize_link_detailed, link_channel, resolve_params
    from silicon.tech import load_tech

    ts = load_tech(tech)
    p0 = {k: v for k, v in params.items() if k not in ("lanes", "source", "kind", "tech")}
    _, d = characterize_link_detailed("x", tech, kind, **dict(p0))
    p = resolve_params(ts, kind, dict(p0))
    if p.get("calibrate") == "spice":
        raise ValueError("calibrate='spice' links: split the analytical design (the SPICE design is the same circuit)")
    return ts, p, link_channel(ts, kind, p), d


DRIVER_MODELS = ("iv", "linear")


def link_sites(tech: Any, kind: str, params: Mapping[str, Any], n_sub: int = N_SUB,
               driver: str = "iv") -> Dict[str, Any]:
    """Every energy of a derived link by site. ``driver``: "iv" = each channel driver is the card's measured DC
    I-V (driver_iv, ngspice; the published values), "linear" = the tech's delay-equivalent resistance
    R_unit/k under a step (closed form, no SPICE; what silicon.links' delay model uses). Per toggle (``e_toggle_pj``, x activity in the evaluator), per
    bit (``e_fixed_pj``: clocked receiver/flop/serializer clock energy) and leakage (``p_leak_uw`` per lane).
    The sums equal LinkDesign.e_toggle_pj, e_clock_pj and p_leak_uw (checked)."""
    from silicon.links import (_boundary_ff, _device_r_scale, full_swing_design, stage_crowbar_fj,
                               strongarm_point)

    if driver not in DRIVER_MODELS:
        raise ValueError(f"driver must be one of {DRIVER_MODELS}")
    ts, p, ch, d = design_for(tech, kind, params)
    vdd, u = d.vdd, ts.units
    iv = driver_iv(tech, vdd) if driver == "iv" else None
    v2 = vdd * vdd * 1e-3                     # fF * V^2 -> pJ
    r_scale = _device_r_scale(ts, p["corner"], vdd)
    R = ts.r_unit_at(vdd) * r_scale
    sites: List[Dict[str, Any]] = []
    leak_unit = ts.leak_power_uw(1.0, vdd)

    def channel_sites(split: Mapping[str, Any], e_total: float, drv_where: str, drv_x: float, seg0: float,
                      seg_len: float, what: str) -> None:
        sites.append(_site(drv_where, drv_x, split["driver"] * e_total, what=f"{what}: driver resistance"))
        for el in split["elems"]:
            w = _elem_where(kind, ch, el["elem"])
            x = seg0 + seg_len * 0.5 * (el["x0"] + el["x1"]) if w == "route" else 0.0
            sites.append(_site(w, x, el["f"] * e_total, what=f"{what}: channel resistance"))

    if d.receiver in ("full_swing", "serdes"):
        fs = ts.circuit("full_swing")
        des = full_swing_design(ts, ch, vdd, d.n_repeaters, d.repeater_size, fs["rx_mult"], fs["rx_load_ff"],
                                r_scale)
        c, g, sc = u.c_in_ff, u.gamma, u.short_circuit_frac
        tp = list(des.taper)
        stages = tp + [des.k] * des.n_rep + [fs["rx_mult"]]
        cb = stage_crowbar_fj(ts, des, vdd)
        n_tp, n = len(tp), des.n_rep

        def stage_where(j: int) -> Tuple[str, float]:
            if j == len(stages) - 1:
                return "rx", 1.0
            if j <= n_tp:                       # taper and the first driver sit at the TX end
                return "tx", 0.0
            return ("route", (j - n_tp) / n) if kind == "wire_2d" else ("tx", 0.0)

        # the first stage's gate is charged by the link's source (the TX logic)
        sites.append(_site("tx", 0.0, 0.5 * stages[0] * c * v2, what="input gate of the first stage"))
        for j, s in enumerate(stages):
            w, x = stage_where(j)
            sites.append(_site(w, x, (0.5 * sc * (1 + g) * s * c * v2) + cb[j] * 1e-3,
                               leak=leak_unit * s, what=f"stage {j} short-circuit + crowbar"))
            if j == len(stages) - 1:            # receiver: its diffusion and the capture flop's D pin
                sites.append(_site("rx", 1.0, 0.5 * (g * s * c + fs["rx_load_ff"]) * v2,
                                   what="receiver diffusion + capture flop D pin"))
            elif j < n_tp:                       # lumped taper stage drives the next stage's gate
                sites.append(_site(w, x, 0.5 * (g * s + stages[j + 1]) * c * v2, what=f"taper stage {j} load"))
            else:                                # a channel driver: diffusion + segment + next gate
                seg = ch.scaled(1.0 / n)
                c_near, c_far = g * s * c, stages[j + 1] * c
                spl = channel_split(R / s, seg, c_near, c_far, n_sub, iv=iv, size=s / r_scale)
                r = j - n_tp
                channel_sites(spl, 0.5 * spl["c_ff"] * v2, w, x, r / n, 1.0 / n, f"segment {r}")
    elif d.receiver == "strongarm":
        sa = ts.circuit("strongarm")
        ui = ts.unit_inv
        k = d.repeater_size
        p1 = strongarm_point(ts, ch, vdd, k, 1.0, r_scale)
        v_sw = p1["v_swing"]
        n_frac = ui.wn_um / (ui.wn_um + ui.wp_um)
        c_rx = sa["devices"]["w_in_um"] * u.c_in_ff / (ui.wn_um + ui.wp_um)
        c_diff = 2.0 * k * n_frac * u.gamma * u.c_in_ff
        e_line = p1["e_wire"]                    # 0.5 (C_ch + c_rx + c_diff) Vdd Vswing per toggle
        sites.append(_site("tx", 0.0, e_line * (1.0 - v_sw / vdd), what="swing-rail LDO drop"))
        spl = channel_split(sa["r_drive_factor"] * R / k, ch, c_diff, c_rx, n_sub)
        channel_sites(spl, e_line * v_sw / vdd, "tx", 0.0, 0.0, 1.0, "low-swing line")
        sites.append(_site("tx", 0.0, p1["e_drv"], leak=d.p_leak_uw, what="TX gate drive"))
        sites.append(_site("rx", 1.0, fixed=p1["e_clk"], what="StrongARM clock"))
    else:
        raise ValueError(f"receiver {d.receiver!r}: no site model")

    # flops: launch on the TX die, capture on the RX die (serializer / deserializer likewise)
    def ff(nff: int, what: str, leak_units: Optional[float] = None) -> None:
        e_clk, e_dat, lu, _ = _boundary_ff(ts, vdd, 1.0, nff)
        lu = lu if leak_units is None else leak_units
        for w in ("tx", "rx"):
            sites.append(_site(w, 0.0 if w == "tx" else 1.0, 0.5 * e_dat, 0.5 * e_clk,
                               0.5 * ts.leak_power_uw(lu, vdd), what=what))

    if kind == "serdes":
        mux = int(p["mux_ratio"])
        # as silicon.links.design_link counts them: 2 x (2M) flops of leakage, the parallel registers none
        ff(2 * mux, f"{mux}:1 serializer / deserializer shift registers",
           leak_units=2 * (2 * mux) * ts.circuit("boundary_ff")["leak_units"])
        ff(2, "parallel registers", leak_units=0.0)
    if p["include_boundary_ff"]:
        ff(2, "launch / capture flops")

    tot_t = sum(s["e_toggle_pj"] for s in sites)
    tot_f = sum(s["e_fixed_pj"] for s in sites)
    tot_l = sum(s["p_leak_uw"] for s in sites)
    if d.receiver != "strongarm":                # strongarm's leakage is lumped on the TX site above
        if not math.isclose(tot_l, d.p_leak_uw, rel_tol=1e-6):
            raise AssertionError(f"leakage by site {tot_l} != LinkDesign {d.p_leak_uw}")
    if not math.isclose(tot_t, d.e_toggle_pj, rel_tol=1e-6):
        raise AssertionError(f"toggle energy by site {tot_t} != LinkDesign {d.e_toggle_pj}")
    if not math.isclose(tot_f, d.e_clock_pj, rel_tol=1e-6, abs_tol=1e-12):
        raise AssertionError(f"fixed energy by site {tot_f} != LinkDesign {d.e_clock_pj}")
    return {"kind": kind, "receiver": d.receiver, "activity": d.activity, "sites": sites, "design": d,
            "e_toggle_pj": d.e_toggle_pj, "e_fixed_pj": d.e_clock_pj, "p_leak_uw": d.p_leak_uw,
            "n_repeaters": d.n_repeaters, "repeater_size": d.repeater_size, "driver_model": driver,
            "r_drv_ohm": R / d.repeater_size, "r_channel_ohm": ch.r_total_ohm, "c_channel_ff": ch.c_total_ff}


def by_where(sites: Sequence[Mapping[str, Any]], activity: float) -> Dict[str, float]:
    """Shares of (fixed + activity x toggle) energy per bit at tx / rx / route / off / bond."""
    e = {w: 0.0 for w in WHERE}
    for s in sites:
        e[s["where"]] += s["e_fixed_pj"] + activity * s["e_toggle_pj"]
    tot = sum(e.values())
    return {w: v / tot for w, v in e.items()}


# --------------------------------------------------------------------------------------
# 3. Placement on dies / stack power keys
# --------------------------------------------------------------------------------------

def place(sites: Sequence[Mapping[str, Any]], tx: str, rx: str, route: Sequence[Tuple[str, float]] = (),
          activity: float = 0.5, field: str = "energy", off: Optional[str] = None) -> Dict[str, float]:
    """Shares of a link's energy per bit (``field`` "energy" = fixed + activity x toggle, or "leak") on stack
    keys. ``route`` = [(key, length), ...] from the TX end (on-die wire); ``off`` = key for interposer/package
    energy (None: half to ``tx``, half to ``rx``, as power_keys must place it on a die). Bonds: half each."""
    tot_len = sum(l for _, l in route)
    out: Dict[str, float] = {}

    def add(k: str, v: float) -> None:
        out[k] = out.get(k, 0.0) + v

    def route_key(x: float) -> str:
        acc = 0.0
        for k, l in route:
            acc += l / tot_len
            if x <= acc + 1e-12:
                return k
        return route[-1][0]

    for s in sites:
        v = s["p_leak_uw"] if field == "leak" else s["e_fixed_pj"] + activity * s["e_toggle_pj"]
        if v == 0:
            continue
        w = s["where"]
        if w == "tx":
            add(route_key(0.0) if route else tx, v)
        elif w == "rx":
            add(route_key(1.0) if route else rx, v)
        elif w == "route":
            add(route_key(s["x"]), v)
        elif w == "bond":
            add(tx, 0.5 * v)
            add(rx, 0.5 * v)
        elif w == "off":
            if off is None:
                add(tx, 0.5 * v)
                add(rx, 0.5 * v)
            else:
                add(off, v)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()} if tot else {}


def mix(read: Mapping[str, float], write: Mapping[str, float], read_frac: float) -> Dict[str, float]:
    keys = sorted(set(read) | set(write))
    return {k: read_frac * read.get(k, 0.0) + (1.0 - read_frac) * write.get(k, 0.0) for k in keys}


# --------------------------------------------------------------------------------------
# 4. Typed links: structural proxies
# --------------------------------------------------------------------------------------

# HBM3 lane rate (JEDEC JESD238, presets' hbm_phy lane_rate_gbps) and the interposer route the proxy spans.
HBM_LANE_GBPS = 6.4
HBM_ROUTE_MM = (2.0, 4.0, 6.0)          # range; 4.0 central (the tiles' SRAM-chiplet route; no HBM route stated)
HBM_ROUTE_CENTRAL = 4.0


def _site_groups(ls: Mapping[str, Any]) -> Dict[str, float]:
    """Per-toggle energy of a single-stage link grouped: TX devices, channel through the TX driver resistance,
    channel through off-die resistance, bond, RX devices."""
    g = {"tx_dev": 0.0, "ch_drv": 0.0, "ch_off": 0.0, "ch_bond": 0.0, "ch_tx_stub": 0.0, "rx_dev": 0.0}
    for s in ls["sites"]:
        w, what = s["where"], s["what"]
        e = s["e_toggle_pj"]
        if "driver resistance" in what:
            g["ch_drv"] += e
        elif "channel resistance" in what:
            g[{"off": "ch_off", "bond": "ch_bond", "tx": "ch_tx_stub"}[w]] += e
        elif w == "rx":
            g["rx_dev"] += e
        else:
            g["tx_dev"] += e
    return g


def hbm_phy_proxy(tech: Any = "45nm", length_mm: float = HBM_ROUTE_CENTRAL, driver: str = "iv") -> Dict[str, Any]:
    """Split of the presets' hbm_phy 0.40 pJ/bit. Its stated content is the host-end circuit plus the interposer
    channel (the DRAM-end circuit is inside the HBM level's energy, io_included). Proxy: silicon.links
    interposer_25d over ``length_mm`` sized to meet 6.4 Gb/s. Reads (HBM -> host): the channel's C V^2 is drawn
    through the HBM's driver (HBM die) and the RDL/bumps (interposer); the host keeps only its receiver.
    Writes: the host drives (driver devices + driver-resistance share on the host die)."""
    ls = link_sites(tech, "interposer_25d", {"length_mm": length_mm, "clock_ghz": HBM_LANE_GBPS}, driver=driver)
    g = _site_groups(ls)
    ch = g["ch_drv"] + g["ch_off"] + g["ch_bond"] + g["ch_tx_stub"]
    read_tot = ch + g["rx_dev"]                  # host receiver + channel (DRAM driver devices excluded)
    write_tot = ch + g["tx_dev"]                 # host driver + channel (DRAM receiver excluded)
    read = {"tx": g["ch_drv"] / read_tot, "rx": g["rx_dev"] / read_tot, "off": g["ch_off"] / read_tot}
    write = {"tx": (g["ch_drv"] + g["tx_dev"]) / write_tot, "rx": 0.0, "off": g["ch_off"] / write_tot}
    return {"length_mm": length_mm, "groups_pj_per_toggle": g, "r_drv_ohm": ls["r_drv_ohm"],
            "r_channel_ohm": ls["r_channel_ohm"], "c_channel_ff": ls["c_channel_ff"],
            "lane_rate_gbps": ls["design"].lane_rate_gbps,
            "proxy_pj_per_bit_at_0.5": {"read": 0.5 * read_tot, "write": 0.5 * write_tot},
            "read": read, "write": write}


SEDRAM_PITCH_UM = 4.0        # proxy pitch: the 3D tile's own bond pitch (Bai et al. state none in the abstract)


def sedram_proxy(tech: Any = "45nm", pitch_um: float = SEDRAM_PITCH_UM, driver: str = "iv") -> Dict[str, Any]:
    """Split of sedram_if 0.88 pJ/bit ("both ends"): a silicon.links hybrid_bond_3d lane as the structural
    proxy (TX devices + bond through the TX driver on the TX die; receiver and capture load on the RX die)."""
    ls = link_sites(tech, "hybrid_bond_3d", {"pitch_um": pitch_um, "clock_ghz": 1.0}, driver=driver)
    g = _site_groups(ls)
    tot = sum(g.values())
    tx = (g["tx_dev"] + g["ch_drv"] + g["ch_tx_stub"] + 0.5 * g["ch_bond"]) / tot
    return {"pitch_um": pitch_um, "groups_pj_per_toggle": g, "proxy_pj_per_bit_at_0.5": 0.5 * tot,
            "read": {"tx": tx, "rx": 1.0 - tx, "off": 0.0}, "write": {"tx": tx, "rx": 1.0 - tx, "off": 0.0}}


# --------------------------------------------------------------------------------------
# 5. Presets: which die is at which end
# --------------------------------------------------------------------------------------

COMPUTE_KEY = "mxu"          # the logic die's power key in the drawn stacks (vpu and acc share the die)


def link_ends(hw: Any) -> Dict[str, Dict[str, Any]]:
    """Per link of a tile preset: the memory-end key (TX of a read), the compute-end key, the on-die route
    (for wire_2d: memory region then compute region, 0.5 x sqrt(area) each, the presets' own length rule)
    and the level whose traffic crosses it."""
    from noblewoods.mappers.base import link_path

    area = {**{u.name: u.area_mm2 for u in hw.compute}, **{m.name: getattr(m, "area_mm2", None) for m in hw.memory}}
    stated_routes = (hw.meta.get("thermal_attribution") or {}).get("link_routes") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for m in hw.memory:
        for i, ln in enumerate(link_path(m)):
            lk = hw.link(ln)
            if ln in out:
                out[ln]["levels"].append(m.name)
                continue
            if ln in stated_routes:                    # the preset says where the wire runs
                r = stated_routes[ln]
                route = [(str(k), float(mm)) for k, mm in r.get("route", [])]
                stated = (lk.derived_from or {}).get("length_mm")
                if lk.kind == "wire_2d" and stated and abs(stated - sum(mm for _, mm in route)) > 0.01:
                    raise ValueError(f"{hw.name} {ln}: derive length {stated} mm != its stated route "
                                     f"{sum(mm for _, mm in route):.3f} mm")
                out[ln] = {"mem": r["from"], "cpu": r["to"], "levels": [m.name], "kind": lk.kind,
                           "route_mem_to_cpu": route, "drives": bool(getattr(m, "drives_link", False)) and i == 0}
                continue
            if ln == "die_xing" or (i > 0):              # crosses the compute die from its edge to the array
                out[ln] = {"mem": COMPUTE_KEY, "cpu": COMPUTE_KEY, "levels": [m.name], "kind": lk.kind,
                           "route_mem_to_cpu": [(COMPUTE_KEY, (lk.derived_from or {}).get("length_mm", 1.0))]}
                continue
            mem_key = m.name
            e = {"mem": mem_key, "cpu": COMPUTE_KEY, "levels": [m.name], "kind": lk.kind, "route_mem_to_cpu": []}
            if lk.kind == "wire_2d":
                lm, lc = 0.5 * math.sqrt(area[m.name]), 0.5 * math.sqrt(area[COMPUTE_KEY])
                e["route_mem_to_cpu"] = [(mem_key, lm), (COMPUTE_KEY, lc)]
                stated = (lk.derived_from or {}).get("length_mm")
                if stated and abs(stated - (lm + lc)) > 0.01:
                    raise ValueError(f"{hw.name} {ln}: stated length {stated} mm != 0.5 (sqrt A_mem + sqrt A_cpu)")
            out[ln] = e
    return out


def link_split(hw: Any, ln: str, ends: Mapping[str, Any], driver: str = "iv") -> Dict[str, Any]:
    """Per-direction placement of link ``ln`` of ``hw`` on stack keys, its by-site shares, and the share on
    the compute die (w_per_mm2 rule)."""
    lk = hw.link(ln)
    a = lk.activity if lk.activity is not None else 0.5
    route = list(ends["route_mem_to_cpu"])
    mem, cpu = ends["mem"], ends["cpu"]
    if lk.derived_from:
        p = {k: v for k, v in lk.derived_from.items() if k not in ("kind", "tech")}
        ls = link_sites(lk.derived_from.get("tech", "45nm"), lk.derived_from["kind"], p, driver=driver)
        sites = ls["sites"]
        read = place(sites, mem, cpu, route, a)
        write = place(sites, cpu, mem, route[::-1], a)
        read_off = place(sites, mem, cpu, route, a, off="__off__")
        write_off = place(sites, cpu, mem, route[::-1], a, off="__off__")
        leak_read = place(sites, mem, cpu, route, a, field="leak")
        leak_write = place(sites, cpu, mem, route[::-1], a, field="leak")
        info = {"source": "derived (silicon.links LinkDesign, by-site split)", "by_where": by_where(sites, a),
                "n_repeaters": ls["n_repeaters"], "repeater_size": round(ls["repeater_size"], 4),
                "r_drv_ohm": round(ls["r_drv_ohm"], 3), "r_channel_ohm": round(ls["r_channel_ohm"], 4),
                "c_channel_ff": round(ls["c_channel_ff"], 3), "e_toggle_pj": ls["e_toggle_pj"],
                "e_fixed_pj": ls["e_fixed_pj"], "p_leak_uw": ls["p_leak_uw"]}
    else:
        if ln == "hbm_phy":
            px = hbm_phy_proxy(driver=driver)
            info = {"source": "typed; proxy silicon.links interposer_25d sized for 6.4 Gb/s (hbm_phy_proxy)",
                    "proxy": _round(px)}
        elif ln == "sedram_if":
            # the typed 0.88 pJ/bit is the SeDRAM device's IDD4 burst energy (all supply balls tied: Wang et al.,
            # Electronics 12(5) 1077, Section 4.2), i.e. current drawn by the DRAM die in both directions; the
            # logic die's side of the bond is not in it (silicon.links: ~0.003 pJ/bit). So it all heats the DRAM die.
            px = {"read": {"tx": 1.0, "rx": 0.0, "off": 0.0}, "write": {"tx": 0.0, "rx": 1.0, "off": 0.0}}
            info = {"source": ("typed: SeDRAM IDD4 burst energy, drawn by the DRAM die in both directions "
                               "(Wang et al. 2023, Section 4.2); the structural bond-lane proxy (sedram_proxy) is "
                               "kept for reference only"), "proxy": _round(sedram_proxy(driver=driver))}
        else:
            raise ValueError(f"typed link {ln!r}: no proxy")

        def pl(d: Mapping[str, float], tx: str, rx: str, off: Optional[str]) -> Dict[str, float]:
            o: Dict[str, float] = {}
            for k, v in ((tx, d["tx"]), (rx, d["rx"])):
                o[k] = o.get(k, 0.0) + v
            for k in ((tx, rx) if off is None else (off,)):
                o[k] = o.get(k, 0.0) + d["off"] * (0.5 if off is None else 1.0)
            t = sum(o.values())
            return {k: v / t for k, v in o.items() if v > 0}

        read, write = pl(px["read"], mem, cpu, None), pl(px["write"], cpu, mem, None)
        read_off, write_off = pl(px["read"], mem, cpu, "__off__"), pl(px["write"], cpu, mem, "__off__")
        leak_read = leak_write = {}
    if ends.get("drives"):
        # the level's own energy already drives this link on reads (MemoryLevel.drives_link): the evaluator
        # charges a read only the host-side receiver share (evaluate.read_host_share), which sits at the compute end
        read = read_off = {cpu: 1.0}
        info["read_charged"] = "host receiver only (MemoryLevel.drives_link)"
    return {"read": read, "write": write, "read_with_off": read_off, "write_with_off": write_off,
            "leak_read": leak_read, "leak_write": leak_write, "activity": a, **info}


def _round(x: Any, n: int = 4) -> Any:
    if isinstance(x, float):
        return round(x, n) if abs(x) >= 1e-3 else float(f"{x:.4g}")
    if isinstance(x, dict):
        return {k: _round(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, n) for v in x]
    return x


# --------------------------------------------------------------------------------------
# 6. Traffic: read / write bytes per link from the evaluator
# --------------------------------------------------------------------------------------

def interconnect_split(hw: Any) -> Dict[str, Any]:
    """Tile-to-tile link (system.interconnect.link, a derived interposer lane): in a ring/mesh collective every
    tile sends and receives the same bytes, so per tile its die dissipates TX + RX share of its own sends
    (TX) and of its neighbours' (RX); only the RDL/bump share is off the die."""
    ln = hw.system.interconnect.link
    lk = hw.link(ln)
    p = {k: v for k, v in lk.derived_from.items() if k not in ("kind", "tech")}
    ls = link_sites(lk.derived_from.get("tech", "45nm"), lk.derived_from["kind"], p)
    bw = by_where(ls["sites"], lk.activity if lk.activity is not None else 0.5)
    on = bw["tx"] + bw["rx"] + bw["route"] + bw["bond"]
    return {"link": ln, "by_where": bw, "on_die": on, "off_die": bw["off"],
            "power_keys": {COMPUTE_KEY: round(on, 3), "off_stack": round(1 - round(on, 3), 3)},
            "r_drv_ohm": ls["r_drv_ohm"], "r_channel_ohm": ls["r_channel_ohm"]}


def spice_check(tech: Any, kind: str, params: Mapping[str, Any], n_pi: int = 8,
                route_cut: Optional[float] = None) -> Dict[str, Any]:
    """Per-device dissipation of the same link on silicon.spice_gen's full-swing bench, extended with one
    supply per stage and a 0 V ammeter at every stage output and input: stage dissipation = supply energy +
    energy into its input - energy out of its output; channel dissipation = energy into the channel - energy
    into the next gate (one full 0->1->0 data cycle, stored energy returns to zero; quiet-window leakage
    removed). Compared with the analytical by-site split (linear driver resistance, step input)."""
    from silicon.links import full_swing_design
    from silicon.netlist import Avg, Cap, Integ, Netlist, Pulse, VSrc, unit_inverter
    from silicon.spice_gen import EDGE_PS, _cycles_for, _inv, rc_ladder
    from silicon.spice_runner import parse_measures, run_ngspice_cir

    ts, p, ch, d = design_for(tech, kind, params)
    if d.receiver != "full_swing" or p["include_boundary_ff"]:
        raise ValueError("spice_check covers full-swing links without boundary flops")
    fs = ts.circuit("full_swing")
    des = full_swing_design(ts, ch, d.vdd, d.n_repeaters, d.repeater_size, fs["rx_mult"], fs["rx_load_ff"])
    vdd, T = d.vdd, ts.timing.t_clk_ps
    N = _cycles_for(des.delay_ps, T)
    t1, ph = T, N * T
    nl = Netlist(f"link power split: {ch.describe}", ts, "TT", tran_step_ps=0.5, tran_stop_ps=t1 + 2 * ph + 20.0)
    nl.sub(unit_inverter(ts))
    nl.add(VSrc("aux", "vdd_aux", "0", vdd))
    nl.add(VSrc("data", "d_raw", "0", pulse=Pulse(0.0, vdd, t1 - EDGE_PS / 2, EDGE_PS, EDGE_PS, ph - EDGE_PS, 2 * ph)))
    nl.add(_inv("s1", "d_raw", "d_b", "vdd_aux", 1.0), _inv("s2", "d_b", "v_src", "vdd_aux", 1.0))
    stages = list(des.taper) + [des.k] * des.n_rep + [fs["rx_mult"]]
    n_tp = len(des.taper)
    seg = ch.scaled(1.0 / des.n_rep)
    v = "v_src"
    probes = []                                   # (name, node after ammeter)
    for j, s in enumerate(stages):
        nl.add(VSrc(f"ai{j}", v, f"g{j}", 0.0))   # into stage j's input gate
        probes.append((f"ai{j}", f"g{j}"))
        nl.add(VSrc(f"s{j}", f"vdd_s{j}", "0", vdd))
        nl.add(_inv(f"x{j}", f"g{j}", f"o{j}", f"vdd_s{j}", s))
        if j == len(stages) - 1:
            nl.add(Cap("load", f"o{j}", "0", fs["rx_load_ff"]))
        elif j < n_tp:
            v = f"o{j}"
        else:
            nl.add(VSrc(f"ao{j}", f"o{j}", f"c{j}", 0.0))
            probes.append((f"ao{j}", f"c{j}"))
            v, _ = rc_ladder(nl, seg, f"c{j}", f"w{j}_", n_pi)
    e0, q = 3.0, 0.25 * ph
    for j in range(len(stages)):
        nl.meas(Integ(f"q_s{j}", f"s{j}", t1 - e0, t1 + 2 * ph - e0),
                Avg(f"il_s{j}", f"s{j}", t1 + 2 * ph - q, t1 + 2 * ph - e0),
                Avg(f"ih_s{j}", f"s{j}", t1 + ph - q, t1 + ph - e0))
    text = nl.to_ngspice()
    extra = []
    for name, node in probes:
        extra.append(f"Bp_{name} p_{name} 0 V = v({node})*i(V{name})")
        extra.append(f".meas tran e_{name} INTEG v(p_{name}) FROM={t1 - e0}p TO={t1 + 2 * ph - e0}p")
    text = text.replace("\n.tran", "\n" + "\n".join(x for x in extra if x.startswith("B")) + "\n.tran", 1)
    text = text.replace("\n.end\n", "\n" + "\n".join(x for x in extra if x.startswith(".meas")) + "\n.end\n")
    t0 = time.time()
    out = run_ngspice_cir(text)
    names = [m.name for m in nl.measures] + [f"e_{n}" for n, _ in probes]
    m = parse_measures(out, names)
    win = 2 * ph * 1e-12
    E = {}                                        # pJ per full data cycle (two toggles)
    for j in range(len(stages)):
        i_leak = -0.5 * (m[f"il_s{j}"] + m[f"ih_s{j}"])
        sup = (-vdd * m[f"q_s{j}"] - vdd * i_leak * win) * 1e12
        e_in = m[f"e_ai{j}"] * 1e12
        e_out = m.get(f"e_ao{j}", 0.0) * 1e12 if j >= n_tp and j < len(stages) - 1 else 0.0
        E[f"stage{j}"] = sup + e_in - e_out
        if j >= n_tp and j < len(stages) - 1:
            E[f"channel{j - n_tp}"] = e_out - m[f"e_ai{j + 1}"] * 1e12
    E["source_into_first_gate"] = m["e_ai0"] * 1e12
    n_st = len(stages)

    def analytical(driver: str) -> Dict[str, float]:
        """Same bins as the bench (per toggle x 2 = per cycle), activity 1."""
        A: Dict[str, float] = {}
        for s in link_sites(tech, kind, params, driver=driver)["sites"]:
            what = s["what"]
            if what.startswith("input gate"):
                key = "source_into_first_gate"
            elif "channel resistance" in what:
                key = f"channel{int(what.split()[1].rstrip(':'))}"
            elif what.startswith("segment"):
                key = f"stage{int(what.split()[1].rstrip(':')) + n_tp}"
            elif what.startswith("stage"):
                key = f"stage{int(what.split()[1])}"
            elif what.startswith("receiver"):
                key = f"stage{n_st - 1}"
            elif what.startswith("taper stage"):
                key = f"stage{int(what.split()[2])}"
            else:
                raise AssertionError(what)
            A[key] = A.get(key, 0.0) + 2.0 * s["e_toggle_pj"]
        return A

    # The bench's source inverter dissipates the first gate's charge outside the measured rails
    # (source_into_first_gate is ~0 net over a cycle): compare shares of the link's own dissipation.
    A_by = {dm: analytical(dm) for dm in DRIVER_MODELS}
    keys = [k for k in A_by["iv"] if k != "source_into_first_gate"]
    ch_keys = [k for k in keys if k.startswith("channel")]
    ts_ = sum(E[k] for k in keys)
    share_s = {k: E[k] / ts_ for k in keys}
    share_a = {dm: {k: A[k] / sum(A[x] for x in keys) for k in keys} for dm, A in A_by.items()}

    def first_part(sh: Mapping[str, float], x_cut: float) -> float:
        """Share dissipated within the first x_cut of the route from the TX end (wire_2d; stages at their
        repeater positions, channel segments split by length)."""
        tot = 0.0
        for k_, v_ in sh.items():
            if k_.startswith("stage"):
                j = int(k_[5:])
                x = 0.0 if j <= n_tp else (1.0 if j == n_st - 1 else (j - n_tp) / des.n_rep)
                tot += v_ if x <= x_cut + 1e-12 else 0.0
            else:
                j = int(k_[7:])
                x0, x1 = j / des.n_rep, (j + 1) / des.n_rep
                tot += v_ * min(1.0, max(0.0, (x_cut - x0) / (x1 - x0)))
        return tot

    ends = {"tx_driver": f"stage{n_tp}", "rx": f"stage{n_st - 1}"}

    def cmp(f) -> Dict[str, float]:
        return {"spice": round(f(share_s), 4), **{dm: round(f(share_a[dm]), 4) for dm in DRIVER_MODELS}}

    res = {"link": f"{kind} {dict(params)}", "n_repeaters": des.n_rep, "k": round(des.k, 3), "n_pi": n_pi,
           "spice_pj_per_cycle": _round(E, 5),
           "analytical_pj_per_cycle": {dm: _round(A, 5) for dm, A in A_by.items()},
           "spice_total_pj": round(sum(E[k] for k in keys), 5),
           "analytical_total_pj": {dm: round(sum(A[k] for k in keys), 5) for dm, A in A_by.items()},
           "channel_share": cmp(lambda sh: sum(sh[k] for k in ch_keys)),
           "end_shares": {e: cmp(lambda sh, k_=k_: sh[k_]) for e, k_ in ends.items()},
           "max_abs_share_error": {dm: round(max(abs(share_s[k] - share_a[dm][k]) for k in keys), 4)
                                   for dm in DRIVER_MODELS},
           "seconds": round(time.time() - t0, 1)}
    if route_cut is not None:
        res["share_in_first_route_fraction"] = {"x_cut": round(route_cut, 4),
                                                **cmp(lambda sh: first_part(sh, route_cut))}
    return res


SPICE_CASES = (
    # route_cut: the SRAM region's share of the 2D bus route (0.5 sqrt(87.6) / 10.579 mm), the TX end of a read
    ("m8_distribution_wire", "wire_2d", {"layer": "M8", "length_mm": 10.579, "clock_ghz": 1.0, "activity": 0.5},
     0.5 * math.sqrt(87.6) / 10.579),
    ("lateral_interposer_trace", "interposer_25d", {"length_mm": 4.0, "clock_ghz": 1.0, "activity": 0.5}, None),
    ("hybrid_bond_lane", "hybrid_bond_3d", {"pitch_um": 4.0, "clock_ghz": 1.0, "activity": 0.5}, None),
    ("hbm_phy proxy (interposer 4 mm, 6.4 Gb/s)", "interposer_25d", {"length_mm": 4.0, "clock_ghz": 6.4}, None),
    ("tiles_x8_ici.tile_link (interposer 15.06 mm)", "interposer_25d", {"length_mm": 15.06}, None),
)


def spice_checks() -> Dict[str, Any]:
    return {name: spice_check("45nm", kind, p, route_cut=cut) for name, kind, p, cut in SPICE_CASES}


# --------------------------------------------------------------------------------------
# 9. Effect: power by stack key / compute die, before and after
# --------------------------------------------------------------------------------------

def _apply(rule: Any, w: float, out: Dict[str, float]) -> None:
    if isinstance(rule, str):
        rule = {rule: 1.0}
    for k, f in rule.items():
        out[k] = out.get(k, 0.0) + w * f


def power_by_key(row: Mapping[str, Any], hw: Any, rules: Mapping[str, Any], ic_rule: Mapping[str, float]) -> Dict[str, float]:
    """W per stack power key from one evaluator run (dynamic energy / step + stated leakage), units and levels
    on their own keys, links and the interconnect by ``rules``."""
    out: Dict[str, float] = {}
    s = row["step_s"]
    for c, e in row["energy_j"].items():
        kind, _, name = c.partition(":")
        if kind in ("compute", "memory"):
            _apply(name, e / s, out)
        elif kind == "link":
            _apply(rules[name], e / s, out)
        elif c == "interconnect":
            _apply(ic_rule, e / s, out)
    powered_idle = hw.meta.get("compute_powered_idle_w", {})
    for u in hw.compute:
        idle = u.leakage_w + powered_idle.get(u.name, 0)
        if idle:
            _apply(u.name, idle, out)
    for m in hw.memory:
        if m.leakage_w and m.name in row["levels_rw_bytes"]:
            _apply(m.name, m.leakage_w, out)
    for ln, w in row["link_leak_w"].items():
        if w and ln in rules:
            _apply(rules[ln], w, out)
    for link, w in hw.meta.get("controller_clock_power_w", {}).items():
        if link in rules:
            _apply(rules[link], w, out)
    return {k: round(v, 5) for k, v in sorted(out.items())}


# Off-package SerDes (H100 NVLink4, TPU v5e ICI; typed 1.3 pJ/bit): the energy that leaves the two dies is at most
# the signal power launched into the channel. NVLink4: 25 GB/s per direction per link on 2 differential pairs
# (H100 whitepaper) = 100 Gb/s per pair; launched power <= (Vppd/2)^2 / 100 ohm at the largest swing such
# transmitters drive (1.0 Vppd, an assumption: IEEE 802.3ck-class SerDes TX swing limit) = 2.5 mW, against
# 1.3 pJ/bit x 100 Gb/s = 130 mW per lane.
SERDES_LANE_GBPS = 100.0
SERDES_VPPD_MAX = 1.0
SERDES_PJ_PER_BIT = 1.3


def serdes_off_die_bound() -> float:
    p_sig_mw = (SERDES_VPPD_MAX / 2.0) ** 2 / 100.0 * 1e3
    return p_sig_mw / (SERDES_PJ_PER_BIT * SERDES_LANE_GBPS)


def measure_gpu() -> Dict[str, Any]:
    """link_die_fraction for the H100 SXM and TPU v5e presets: hbm_phy (typed; the hbm_phy proxy's compute-die
    share at the run's read/write mix) and the interconnect (symmetric collective traffic: each chip dissipates
    the TX share of its sends and the RX share of its receives, so its die holds all but the channel share,
    bounded by serdes_off_die_bound), energy-weighted over the headline decode workloads."""
    from noblewoods.evaluate import evaluate
    from noblewoods.run import load_hw

    cfg, hws, wls, opts = _headline()
    hb = hbm_phy_proxy()
    f_ic = 1.0 - serdes_off_die_bound()
    rec, restore = _record_traffic()
    out: Dict[str, Any] = {"interconnect_on_die": round(f_ic, 4), "serdes_off_die_bound": round(1 - f_ic, 4),
                           "hbm_phy_compute_share": {"read": round(hb["read"]["rx"], 4),
                                                     "write": round(hb["write"]["tx"], 4)}, "rows": []}
    try:
        for name in ("nvidia_h100_sxm", "google_tpu_v5e"):
            hw = load_hw(name)
            for ml, wl in wls.items():
                rec.clear()
                try:
                    r = evaluate(hw, wl, **opts)
                except Exception as e:  # noqa: BLE001 - recorded (e.g. a format the preset cannot run)
                    out["rows"].append({"preset": name, "model": ml, "error": f"{type(e).__name__}: {e}"[:300]})
                    continue
                rb = sum(x[2] for x in rec if x[0] == "hbm")
                wb = sum(x[3] for x in rec if x[0] == "hbm")
                rf = rb / (rb + wb)
                lvl = next(m for m in hw.memory if m.name == "hbm")
                if getattr(lvl, "drives_link", False):
                    # reads are charged only the host receiver share (evaluate.read_host_share), all on the die
                    from noblewoods.evaluate import read_host_share
                    h = read_host_share(hw.link("hbm_phy"))
                    f_hbm = (rb * h + wb * hb["write"]["tx"]) / (rb * h + wb) if rb * h + wb > 0 else 0.0
                else:
                    f_hbm = rf * hb["read"]["rx"] + (1 - rf) * hb["write"]["tx"]
                e_h = r.energy_by_component.get("link:hbm_phy", 0.0)
                e_i = r.energy_by_component.get("interconnect", 0.0)
                out["rows"].append({"preset": name, "model": ml, "hbm_read_fraction": round(rf, 4),
                                    "e_hbm_phy_j": e_h, "e_interconnect_j": e_i,
                                    "hbm_phy_compute_share": round(f_hbm, 4),
                                    "link_die_fraction": round((e_h * f_hbm + e_i * f_ic) / (e_h + e_i), 4)})
    finally:
        restore()
    for name in ("nvidia_h100_sxm", "google_tpu_v5e"):
        rows = [r for r in out["rows"] if r["preset"] == name and "error" not in r]
        e = sum(r["e_hbm_phy_j"] + r["e_interconnect_j"] for r in rows)
        out[name] = {"link_die_fraction": round(sum(r["link_die_fraction"] * (r["e_hbm_phy_j"] + r["e_interconnect_j"])
                                                    for r in rows) / e, 3) if e else None,
                     "per_link": {"hbm_phy": (round(sum(r["hbm_phy_compute_share"] * r["e_hbm_phy_j"] for r in rows)
                                                    / sum(r["e_hbm_phy_j"] for r in rows), 4)
                                              if sum(r["e_hbm_phy_j"] for r in rows) else None),
                                  "interconnect": round(f_ic, 4)}}
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output", type=Path, required=True, help="write the circuit-validation results as JSON")
    args = ap.parse_args(argv)
    args.output.write_text(json.dumps(spice_checks(), indent=1, default=str))


if __name__ == "__main__":
    main()
