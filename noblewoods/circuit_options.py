"""Circuit options from the measured library (circuit_library.json): which apply to a bottleneck, what each costs
and saves for given inputs, and which conditions rule an option out. Pure functions; no simulator imports.

Bottlenecks (as the levers report names them): link_energy, link_bandwidth, array_clock_energy, idle_leakage,
slow_unit, state_precision, vertical_io_count, supply_noise."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

LIB_PATH = Path(__file__).with_name("circuit_library.json")
DIE_CLOCK_GBPS = 1000.0 / 3138.0          # one bit per lane per die clock
E_WIRE_FJ_PER_MM = 55.0                    # re-sized full-swing M8 bus, ngspice


def load_library(path: Path = LIB_PATH) -> Dict[str, Any]:
    lib = json.loads(Path(path).read_text())
    lib["by_id"] = {o["id"]: o for o in lib["options"]}
    return lib


def options_for(bottleneck: str, lib: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    lib = lib or load_library()
    hits = [o for o in lib["options"] if bottleneck in o.get("bottlenecks", [])]
    if not hits:
        raise KeyError(f"no library option addresses {bottleneck!r}")
    return hits


# ------------------------------------------------------------------ links
def router_vs_bus(s_mm: float, gated: bool = False, lib=None) -> float:
    """E(s)/E_bus = 1 + (E_hop / e_wire) / s for a mesh with hops every s mm of wire."""
    lib = lib or load_library()
    hop = lib["by_id"]["noc.router_hop"]["cost"]["gated" if gated else "ungated"]["fj_per_payload_bit"]
    return 1.0 + (hop / E_WIRE_FJ_PER_MM) / s_mm


def router_path_pj_per_bit(hops: int, length_mm: float, gated: bool = False, lib=None) -> float:
    lib = lib or load_library()
    hop = lib["by_id"]["noc.router_hop"]["cost"]["gated" if gated else "ungated"]["fj_per_payload_bit"]
    return (hops * hop + length_mm * E_WIRE_FJ_PER_MM) / 1000.0


def on_die_link(bits_per_token: float, length_mm: float, shields_available: bool = True,
                a_vt_mv_um: float = 2.0, lib=None) -> Dict[str, Dict[str, Any]]:
    """Energy per token of each on-die link option for a given length, with eligibility."""
    lib = lib or load_library()
    out: Dict[str, Dict[str, Any]] = {}
    fs = lib["by_id"]["bus.fullswing.resized"]
    e_fs = fs["cost"]["energy_fj_per_bit_per_mm"] * length_mm
    out["bus.fullswing.resized"] = dict(ok=True, fj_per_bit=e_fs, j_per_token=bits_per_token * e_fs * 1e-15,
                                        note="per-mm scaling of the 14.49 mm worst-corner design")
    out["bus.fullswing.typ_sized"] = dict(ok=False, reason="misses the budget at every corner with opposite neighbours")
    ls = lib["by_id"]["bus.lowswing.shielded"]; v = ls["valid"]
    why = []
    if not shields_available:
        why.append("needs grounded shields between signals (two tracks per bit)")
    if length_mm < v["min_length_mm"]:
        why.append(f"below the {v['min_length_mm']} mm crossover, full swing is cheaper")
    sens = {r["a_vt"]: r for r in ls["sensitivity_a_vt"]}
    if a_vt_mv_um not in sens:
        why.append(f"A_VT {a_vt_mv_um} not in the measured sensitivity {sorted(sens)}")
    hops = max(1, math.ceil(length_mm / v["max_hop_mm_at_100C"]))
    if not why:
        per_hop = (sens[a_vt_mv_um]["energy_fj"] if a_vt_mv_um != 2.0 else ls["cost"]["energy_fj_per_bit"]) / ls["cost"]["hops"]
        e_ls = per_hop * hops       # each hop up to 7.25 mm costs the measured per-hop energy
        out["bus.lowswing.shielded"] = dict(ok=True, fj_per_bit=e_ls, hops=hops, j_per_token=bits_per_token * e_ls * 1e-15,
                                            tracks_per_bit=2, note="per-hop cost of the measured 7.25 mm hop")
    else:
        out["bus.lowswing.shielded"] = dict(ok=False, reason="; ".join(why))
    return out


def interposer_link(length_mm: float, rate_gbps: float, corner: str = "spice_slow", lib=None) -> Dict[str, Dict[str, Any]]:
    lib = lib or load_library()
    o = lib["by_id"]["interposer.links"]; c = o["cost"]; r = o["regimes"]
    res: Dict[str, Dict[str, Any]] = {}
    in_range = abs(length_mm - 4.0) < 1e-9 and rate_gbps in (8, 8.0)
    if length_mm >= r["no_design_at_spice_slow_8gbps_by_mm"] and rate_gbps >= 8 and corner == "spice_slow":
        return {k: dict(ok=False, reason=f"no unrepeated design keeps its eye at {length_mm} mm, {rate_gbps} Gb/s, SPICE slow")
                for k in ("unterminated", "series", "far_end_parallel", "low_swing_300mV")}
    for k in ("unterminated", "series", "far_end_parallel", "low_swing_300mV"):
        d = dict(ok=True, fj_per_bit=c[k]["energy_fj_per_bit"] if in_range else None,
                 note=None if in_range else "measured at 4 mm, 8 Gb/s; see pkg_ic/out/p4_b.json for the full grid")
        if k == "far_end_parallel":
            d.update(ok=False, reason="leaves 0.44 of VDD at the pad and its DC energy grows as 1/rate")
        if k == "series":
            d.update(ok=False, reason="the 57.5 ohm driver already exceeds Z0 (43.6 ohm): +40 % energy for the same eye")
        res[k] = d
    res["model"] = dict(lumped_valid=length_mm < r["lumped_below_mm"], rc_ladder_valid=length_mm < r["rc_ladder_valid_below_mm"],
                        transmission_line=r["lumped_below_mm"] <= length_mm < r["transmission_line_below_mm"])
    return res


# ------------------------------------------------------------------ vertical I/O
def vertical_io(kind: str, pitch_um: float, area_mm2: float, lib=None) -> Dict[str, Any]:
    """Usable signal sites and bandwidth at the die clock after power and ground (static lattice and bounce)."""
    lib = lib or load_library()
    oid = f"bond.hybrid.{pitch_um:g}um" if kind == "bond" else f"bump.micro.{pitch_um:g}um"
    if oid not in lib["by_id"]:
        raise KeyError(f"{oid} not characterized")
    c = lib["by_id"][oid]["cost"]
    pg = max(c["pg_share"]["static"], c["pg_share"]["bounce"])
    signals = c["sites_per_mm2"] * (1 - pg) * area_mm2
    return dict(option=oid, pg_share=pg, signal_sites=signals, tbps=signals * DIE_CLOCK_GBPS / 1000.0,
                tbps_per_mm2=c["sites_per_mm2"] * (1 - pg) * DIE_CLOCK_GBPS / 1000.0, signals_per_pg_pair=c["signals_per_pg_pair"])


def feed_tile_from_above(kind: str, lib=None) -> Dict[str, Any]:
    lib = lib or load_library()
    d = lib["by_id"]["pdn.ir_derate"]["cost"]
    if kind == "bump":
        return dict(ok=False, reason=f"150 um microbumps drop {d['bump_150um']['mv']} mV across the tile (+{d['bump_150um']['derate_pct']} % period) "
                                     "without a thick redistribution mesh", period_ns=d["bump_150um"]["period_ns"])
    if kind == "bond":
        return dict(ok=True, period_ns=d["bond_9um"]["period_ns"], mv=d["bond_9um"]["mv"])
    return dict(ok=True, period_ns=d["edge_fed"]["period_ns"], mv=d["edge_fed"]["mv"])


def stacked_sram(leak_nw_per_bit: float, batch: int, lib=None) -> Dict[str, Any]:
    """J/token change of a 64 MiB bonded SRAM die against the memory-end tile, interpolated in log(leakage)."""
    lib = lib or load_library()
    c = lib["by_id"]["stack.sram_64mib"]["cost"]
    if batch not in c["batches"]:
        raise KeyError(f"batch {batch} not in {c['batches']}")
    bi = c["batches"].index(batch)
    pts = sorted(((r["nw_per_bit"], r["delta_pct"][bi]) for r in c["leak_sweep"]))
    x = math.log10(leak_nw_per_bit)
    xs = [math.log10(p[0]) for p in pts]
    if x <= xs[0]:
        d = pts[0][1]
    elif x >= xs[-1]:
        d = pts[-1][1]
    else:
        for (x0, (_, y0)), (x1, (_, y1)) in zip(zip(xs, pts), zip(xs[1:], pts[1:])):
            if x0 <= x <= x1:
                d = y0 + (y1 - y0) * (x - x0) / (x1 - x0); break
    return dict(delta_pct=d, verdict="wash" if abs(d) < 0.35 else ("loss" if d > 0 else "win"))   # "within 0.3 %" at the printed precision


def two_die_clocking(period_ps: float = 3138.0, skew_ps: float = 402.0, lane_ps: float = 86.0, setup_ps: float = 18.5,
                     lib=None) -> Dict[str, Any]:
    lib = lib or load_library()
    c = lib["by_id"]["clocking.two_die"]["cost"]
    half = period_ps / 2
    opposite_ok = half > skew_ps + lane_ps + setup_ps
    return dict(choice="shared_opposite_edge" if opposite_ok else "forwarded_strobe",
                opposite_edge=c["shared_opposite_edge"], delay_buffers=c["delay_buffers"], forwarded_strobe=c["forwarded_strobe"],
                rule="opposite-edge capture works while T/2 > skew + lane + setup; else forward a strobe")


# ------------------------------------------------------------------ clock, idle, supply
def clock_tree_max_sinks(r_buf_kohm: float = 1.17, c_sink_ff: float = 1.44, slew_ps: float = 100.0) -> int:
    return int(math.floor(slew_ps / (2.2 * r_buf_kohm * c_sink_ff)))


def array_clock(baseline: str = "never_gated", batch: int = 16, lib=None) -> Dict[str, Any]:
    lib = lib or load_library()
    c = lib["by_id"]["gating.clock_gate"]["cost"]["system_j_per_token_pct"]
    key = "vs_never_gated" if baseline == "never_gated" else "vs_coarse_gated"
    return dict(j_per_token_pct=c[key][f"b{batch}"], baseline=baseline,
                note="16-22 % only against a clock that is never gated" if baseline == "never_gated" else "fine-grained gating on top of coarse gating")


def power_gate(idle_cycles: float, lib=None) -> Dict[str, Any]:
    lib = lib or load_library()
    c = lib["by_id"]["gating.power_gate"]["cost"]
    ok = idle_cycles > c["breakeven_cycles"]
    return dict(ok=ok, breakeven_cycles=c["breakeven_cycles"], wake_ns=c["wake_ns"],
                reason=None if ok else f"stretch of {idle_cycles} cycles is below the {c['breakeven_cycles']}-cycle break-even")


def simultaneous_wake(k: int, lib=None) -> Dict[str, Any]:
    lib = lib or load_library()
    c = lib["by_id"]["gating.power_gate"]["cost"]
    droop = k * c["droop_mv_per_array"]
    return dict(ok=k <= c["simultaneous_wake_limit"], droop_mv_est=droop, limit=c["simultaneous_wake_limit"],
                stagger_ns_min=c["stagger_ns_min"], avoid_ns=c["stagger_avoid_ns"])


def bounce_ok(kind: str, pitch_um: float, signals_per_pg_pair: int, lib=None) -> Dict[str, Any]:
    lib = lib or load_library()
    oid = f"bond.hybrid.{pitch_um:g}um" if kind == "bond" else f"bump.micro.{pitch_um:g}um"
    n = lib["by_id"][oid]["cost"]["signals_per_pg_pair"]
    return dict(ok=signals_per_pg_pair <= n, max_signals_per_pg_pair=n)


# ------------------------------------------------------------------ compute side
def pipeline_stage_helps(independent_chains: int, loop_cycles_after: int) -> Dict[str, Any]:
    """An extra stage on a recurrence helps only if the chains in flight still fill the lengthened loop."""
    ok = independent_chains >= loop_cycles_after
    return dict(ok=ok, reason=None if ok else f"{independent_chains} independent chains cannot fill a {loop_cycles_after}-cycle loop: "
                "the faster circuit makes a slower machine (measured: 3.48 -> 3.18 ns, -0.4/-0.8 % tok/s)")


def state_schemes(hbm_bound: bool = False, slow_heads: bool = True, lib=None) -> List[Dict[str, Any]]:
    lib = lib or load_library()
    rows = lib["by_id"]["state.storage_schemes"]["cost"]["schemes"]
    out = []
    for r in rows:
        why = None
        if r["state_time_x"] > 1.2 and not hbm_bound:
            why = f"{r['state_time_x']}x the lane work: worth it only when HBM, not the tile, bounds the state"
        out.append(dict(scheme=r["scheme"], total_pj_per_element=r["total_pj_per_element"], area_delta_pct=r["area_delta_pct"],
                        state_time_x=r["state_time_x"], ok=why is None, reason=why))
    return out


def recommend(bottleneck: str, **inputs) -> List[Dict[str, Any]]:
    """Dispatch a bottleneck to the options that apply, with costs for the given inputs where a function exists."""
    lib = load_library()
    opts = options_for(bottleneck, lib)
    out = []
    for o in opts:
        row = dict(id=o["id"], name=o["name"], verdict=o.get("verdict"), status=o.get("status"))
        if bottleneck in ("link_energy", "link_bandwidth") and o["family"] == "on_die_link" and "length_mm" in inputs:
            row["costs"] = on_die_link(inputs.get("bits_per_token", 0), inputs["length_mm"], inputs.get("shields_available", True),
                                       lib=lib).get(o["id"])
        out.append(row)
    return out
