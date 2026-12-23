"""How an architecture scales over chips: the work each chip really keeps, and a network latency measured past 4 GPUs.

Two opt-ins on top of ``vlsr.rack``, which is unchanged and stays the default:

* ``rank_step``: the step of one rank. ``rack`` splits the one-chip step ideally (tensor parallel) or keeps it whole
  (expert parallel). The model builder already knows what one rank runs: which heads, experts and widths are
  divided and which norms, routers, hyper-connections and shared weights every rank repeats. ``rank_step`` simulates that graph on the
  same chip with its collectives taken out; ``scale`` puts the network back with ``rack``.
* ``latency="gb200"``: collective times measured on an NVL72 at 2 to 64 GPUs (Shen et al. 2025, Fig. 11, read from
  the figure's vector paths: ``data/rack/gb200_allreduce.json``) instead of the terms fitted on 2 to 4 A100s.

    python -m vlsr.arch_scale MODEL CHIP --strategy ep --gpus 1,8,64 --latency gb200
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from vlsr import rack
from vlsr._resources import resource_path
from vlsr.accuracy import network

LATENCIES = ("a100", "gb200")
GB200 = resource_path() / "data" / "rack" / "gb200_allreduce.json"
A100_CHECK = resource_path() / "data" / "rack" / "a100_nccl_check.json"


# ---------------------------------------------------------------- one rank's own step

def _parallelism(strategy: str, n: int) -> Tuple[Dict[str, int], int]:
    """The builder's mesh for one rank, and how many requests' batches the whole group holds per rank batch."""
    if strategy == "tp":
        return {"tp": n}, 1
    if strategy == "ep":
        return {"dp": n, "ep": n}, n
    raise ValueError(f"rank_step: tp or ep ({strategy} runs the one-chip graph, or a stage of it)")


@contextmanager
def _rank_graph(strategy: str, n: int):
    """Every workload built inside is one rank of ``n``, without its collectives. As vlsr.roofline._enlarged_memory
    does for the hardware, this replaces the engine's workload loader while it runs: not beside another evaluation in
    the same process."""
    import vlsr.design as design

    load = design._workload
    mesh, groups = _parallelism(strategy, n)

    def one_rank(source, scenario, **kwargs):
        ranked = replace(scenario, batch=scenario.batch * groups, parallelism=replace(scenario.parallelism, **mesh))
        graph = load(source, ranked, **kwargs)
        meta = {**graph.meta, "parallelism": {"tp": 1, "pp": 1, "ep": 1, "dp": 1, "microbatches": 1}, "chips": 1,
                "collectives": {}}
        return replace(graph, ops=[op for op in graph.ops if op.kind != "collective"], batch=scenario.batch,
                       tokens_per_step=graph.tokens_per_step // groups, meta=meta)
    design._workload = one_rank
    try:
        yield
    finally:
        design._workload = load


def _short(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", "", re.sub(r"^L\d+\.", "", name))


def rank_step(model: str, chip: str, *, batch: int, context: int, phase: str = "decode", strategy: str = "tp",
              n: int = 1) -> Dict[str, Any]:
    """One rank's step on one chip, in ``rack``'s one-chip form, plus its time by operation and by binding term.
    ``n`` = 1 is the one-chip step itself."""
    from vlsr.roofline import _simulate_one_chip, enlarged_report, out_of_memory
    from vlsr import roofline
    rows: Dict[str, float] = defaultdict(float)
    bound: Dict[str, float] = defaultdict(float)
    keep = roofline.report_from_result

    def with_ops(hw, result, **kwargs):
        for op in roofline._ops(result):
            rows[_short(op["name"])] += op["time_s"]
            bound[str(op.get("bound_by"))] += op["time_s"]
        return keep(hw, result, **kwargs)

    point = dict(phase=phase, batch=batch, context=context, build=None, options=None, precision=None)

    def simulate():
        roofline.report_from_result = with_ops
        try:
            try:
                return _simulate_one_chip(model, chip, enlarge=False, **point)
            except ValueError as refused:
                if not out_of_memory(refused):
                    raise
                rows.clear(), bound.clear()
                return _simulate_one_chip(model, chip, enlarge=True, **point)
        finally:
            roofline.report_from_result = keep
    if n == 1:
        report = simulate()
    else:
        with _rank_graph(strategy, n):
            report = simulate()
    base = rack.baseline_of(report)
    base.update(strategy=strategy, ranks=n, ops=dict(rows), bound=dict(bound), hbm_bytes=next(
        (b["bytes_per_step"] for b in report["boundaries"] if b["name"] == "hbm"), None))
    return base


# ---------------------------------------------------------------- published collective times

PORT_MEASURED = 900e9                  # bytes/s per direction of the GPUs in Fig. 11 (NVL72: 1.8 TB/s both ways)
ONE_WAY_US = 0.306 + 0.792             # Shen et al. Sec. VI: L2 round trip + one remote store, the least one message costs
IN_SWITCH = ("one-shot MC", "one-shot MC (sentinel)", "two-shot MC", "LL128 MC", "RSxLD-AGxST MC")
UNICAST = ("one-shot", "one-shot (sentinel)")


@lru_cache(maxsize=None)
def published() -> Dict[str, Any]:
    return json.loads(GB200.read_text())


def _curve(name: str, size: float, g: int) -> Optional[float]:
    """Microseconds of one published curve: log-log between its message sizes and GPU counts. Past 64 GPUs it keeps the slope
    from 32 to 64; below 128 bytes it is flat; past 32 MiB it grows with the bytes."""
    data = published()
    sizes, rows = data["bytes"], {int(k): v for k, v in data["all_reduce_us"][name].items()}

    def at(row):
        if size >= sizes[-1]:
            return row[-1] * size / sizes[-1]
        x = max(math.log2(max(size, 1)) - math.log2(sizes[0]), 0)
        i = min(int(x), len(row) - 2)
        return row[i] * (row[i + 1] / row[i]) ** (x - i)
    groups = sorted(rows)
    hi = next((i for i, n in enumerate(groups) if n >= g), len(groups) - 1)
    lo = max(hi - 1, 0) if groups[hi] != g else hi
    a, b = at(rows[groups[lo]]), at(rows[groups[hi]])
    if lo == hi:
        return a
    return a * (b / a) ** ((math.log2(g) - math.log2(groups[lo])) / (math.log2(groups[hi]) - math.log2(groups[lo])))


def published_seconds(kind: str, size: float, g: int, algorithm: str) -> Optional[float]:
    """A collective's published time at a full 900 GB/s port, or None where the paper has none (reduce-scatter,
    all-gather). ASSUMPTION for all-to-all: S bytes cost what the one-shot unicast all-reduce of S / g bytes costs. Both have
    every GPU write that much to every peer and wait for every peer's flag; the reduction is the only extra."""
    if kind == "all_reduce":
        names = IN_SWITCH if algorithm == "switch" else (algorithm,)
        return min(_curve(name, size, g) for name in names) * rack.US
    if kind == "all_to_all":
        return min(_curve(name, size / g, g) for name in UNICAST) * rack.US
    if kind == "p2p":
        return ONE_WAY_US * rack.US + size / PORT_MEASURED
    return None


@contextmanager
def collective_times(latency: str):
    """Collectives inside one switched domain take their published times while this runs (``gb200``). A smaller port adds its
    bytes at rack's bandwidth efficiency. Everything between domains keeps rack's own terms."""
    if latency not in LATENCIES:
        raise ValueError(f"latency: one of {', '.join(LATENCIES)}")
    fitted = rack.flat

    def flat(kind, size, g, level, algorithm="ring"):
        row = fitted(kind, size, g, level, algorithm)
        if g < 2 or level.direct or level.name == "scale_out" or hasattr(level, "dims"):      # a torus has no measured switch
            return row
        seconds = published_seconds(kind, size, g, algorithm)
        if seconds is None:
            return row
        waiting = max(seconds - row["bandwidth_s"] * level.bytes_per_s / PORT_MEASURED, 0.0)
        label = "published (GB200 NVL72" + (", extrapolated past 64 GPUs)" if g > 64 else ")")
        return {**row, "latency_s": waiting, "seconds": waiting + row["bandwidth_s"], "label": label}
    if latency == "gb200":
        rack.flat = flat
    try:
        yield
    finally:
        rack.flat = fitted


@lru_cache(maxsize=None)
def network_range() -> Tuple[float, float]:
    """Measured over fitted time of the held-out A100 all-reduces, least and most: the range every network time carries."""
    rows = json.loads(A100_CHECK.read_text())["rows"]
    ratios = [r["measured_s"] / r["model_s"] for r in rows if r["held_out"] and r["collective"] == "all_reduce"]
    return min(ratios), max(ratios)


# ---------------------------------------------------------------- N chips

def scale(shape: Mapping[str, Any], one: Mapping[str, Any], gpus: int, *, topology: str = "nvl72", strategy: str = "tp",
          algorithm: str = "switch", port_fraction: float = 1.0, latency: str = "a100",
          rank: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``rack.rack`` with the two opt-ins. Without ``rank`` and with ``latency='a100'`` it is ``rack.rack``'s own answer, plus
    the range of the step and how busy the lanes and switch ports are."""
    split = dict(one)
    if rank is not None:
        if rank["strategy"] != strategy or rank["ranks"] != gpus:
            raise ValueError(f"rank: a {strategy} step of {gpus} chips (got {rank['strategy']}, {rank['ranks']})")
        whole = gpus if strategy == "tp" else 1             # rack multiplies by the ideal share again
        split.update(step_s=rank["step_s"] * whole, static_w=rank["static_w"],
                     energy_j_per_step=None if rank["energy_j_per_step"] is None else rank["energy_j_per_step"] * whole)
    with collective_times(latency):
        row = rack.rack(shape, split, gpus, topology, strategy, algorithm, port_fraction)
    row["scaling_efficiency"] = row["tokens_per_s"] * one["step_s"] / (gpus * one["tokens_per_step"])
    low, high = network_range()
    still = row["step_s"] - row["comm_s"]
    row["step_range_s"] = [still + row["comm_s"] * low, still + row["comm_s"] * high]
    row["efficiency_range"] = [row["scaling_efficiency"] * row["step_s"] / s for s in reversed(row["step_range_s"])]
    row.update(latency=latency, compute="rank graph" if rank is not None else "ideal")
    for level in rack.levels(topology, gpus, port_fraction):
        used = row["levels"][level.name]
        rate = level.bytes_per_s * (gpus - 1 if level.direct else 1)
        used["lane_use"] = used["bytes_per_gpu"] / (rate * row["step_s"])
        used["ports_used"], used["ports_installed"] = level.ports_used, level.switches * level.radix
    if rank is not None:
        row["assumptions"] = [a for a in row["assumptions"] if "ideal" not in a and "upper bound" not in a] + [
            "compute: one rank's own graph simulated without its collectives"]
    return row


# ---------------------------------------------------------------- what every chip repeats

def replicated(one: Mapping[str, Any], rank: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Each operation's time on the one chip, on one rank, and the share of it dividing did not remove: 0 when it fell to
    1/N, 1 when it did not fall."""
    n = rank["ranks"]
    rows = []
    for name in {**one["ops"], **rank["ops"]}:
        whole, part = one["ops"].get(name, 0.0), rank["ops"].get(name, 0.0)
        kept = (part / whole - 1 / n) / (1 - 1 / n) if whole else None
        rows.append({"op": name, "one_chip_s": whole, "rank_s": part, "kept": kept})
    return sorted(rows, key=lambda r: -r["rank_s"])


def replicated_share(one: Mapping[str, Any], rank: Mapping[str, Any]) -> float:
    """r in T(N) = C (r + (1 - r) / N), from one rank's step."""
    n = rank["ranks"]
    return (rank["step_s"] / one["step_s"] - 1 / n) / (1 - 1 / n)


# ---------------------------------------------------------------- where the network overtakes the chip

def crossover(step_s: float, r: float, count: int, fixed_s: float, per_peer_s: float = 0.0) -> Optional[float]:
    """The chip count N where ``count`` collectives of ``fixed_s + per_peer_s (N - 1)`` take as long as the chip's own
    ``C (r + (1 - r) / N)``. None: the work every chip repeats already outlasts the network, at any N."""
    a = count * per_peer_s
    b = count * (fixed_s - per_peer_s) - r * step_s
    c = -(1 - r) * step_s
    if a == 0:
        return -c / b if b > 0 else None
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)


# ---------------------------------------------------------------- copper or optics, by lane rate and length

LANE_RATES = (100, 200, 400)
CR_100G_DB = 28.5     # 802.3ck end-to-end CR channel at 26.56 GHz: diminico_3ck_01_1119.pdf (ieee802.org/3/ck/public/19_11)


@lru_cache(maxsize=None)
def cable(lane_gbps: int) -> Dict[str, Any]:
    """Loss of the Amphenol 26 AWG passive cable, its two connectors and its hosts at one lane rate's PAM4 Nyquist frequency.
    100 and 200 Gb/s: least squares on five contributed channel files (data/serdes/ieee_channels.json). 400 Gb/s:
    EXTRAPOLATED, each term as a sqrt(f) + b f through the two."""
    if lane_gbps not in LANE_RATES:
        raise ValueError(f"lane_gbps: one of {', '.join(map(str, LANE_RATES))}")
    names = ("db_per_m", "connectors_db", "host_scale")
    if lane_gbps == 400:
        low, high = cable(100), cable(200)
        out = {"ghz": 4 * low["ghz"]}
        for name in names:
            # f, 2f, 4f with y = a sqrt(f) + b f
            a = (2 * low[name] - high[name]) / (2 - math.sqrt(2))
            out[name] = 2 * a + 4 * (low[name] - a)
        return {**out, "budget_db": high["budget_db"], "basis": "EXTRAPOLATED from 100 and 200 Gb/s; 200 Gb/s budget assumed"}
    import numpy as np
    rows = json.loads((resource_path() / "data/serdes/ieee_channels.json").read_text())["rows"]
    key = {100: "53.125", 200: "106.25"}[lane_gbps]
    points, loss = [], []
    for row in rows:
        if row["archive"] != "kocsis_3dj_02_2305":
            continue
        part = row["file"].split("/")[-1].split("_")
        hosts = sum(float(part[i].replace("dBHost", "")) for i in (2, 4))
        points.append([float(part[3].replace("m26AWG", "").replace("p", ".")), 1.0, hosts])
        loss.append(row["rates"][key]["il_nyquist_db"])
    fit = dict(zip(names, map(float, np.linalg.lstsq(np.array(points), np.array(loss), rcond=None)[0])))
    reach = json.loads((resource_path() / "data/serdes/reach_crossover.json").read_text())
    budget = {100: CR_100G_DB, 200: reach["com_vs_il"]["il_at_com_3db"]}[lane_gbps]
    return {**fit, "ghz": float(key) / 2, "budget_db": budget,
            "basis": {100: "802.3ck CR channel loss", 200: "official COM code at 3 dB"}[lane_gbps]}


def copper_reach(lane_gbps: int, hosts_db: float = 8.0) -> float:
    """Metres of passive copper that fit the loss budget. ``hosts_db``: both hosts' loss at 53 GHz, as rack states it."""
    c = cable(lane_gbps)
    return max(0.0, (c["budget_db"] - c["connectors_db"] - c["host_scale"] * hosts_db) / c["db_per_m"])


def medium(lane_gbps: int, metres: float, hosts_db: float = 8.0) -> Dict[str, Any]:
    """Copper while it reaches, co-packaged optics beyond, and the energy of a bit on each (rack's own two models)."""
    from vlsr.serdes_links import predict
    c, reach = cable(lane_gbps), copper_reach(lane_gbps, hosts_db)
    loss = c["db_per_m"] * metres + c["connectors_db"] + c["host_scale"] * hosts_db
    copper, optical = predict(loss), rack.optical_pj_per_bit()
    return {"lane_gbps": lane_gbps, "metres": metres, "reach_m": reach, "loss_db": loss,
            "medium": "copper" if metres <= reach else "optics", "copper_pj_per_bit": copper,
            "optical_pj_per_bit": optical, "pj_per_bit": copper if metres <= reach else optical, "basis": c["basis"]}


# ---------------------------------------------------------------- command line

def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="python -m vlsr.arch_scale", description=__doc__.split("\n")[0])
    p.add_argument("model", help="config.json")
    p.add_argument("chip", help="chip spec YAML (a fixed junction runs in about a minute per chip count)")
    p.add_argument("--gpus", default="1,8")
    p.add_argument("--strategy", default="tp", choices=("tp", "ep"))
    p.add_argument("--algorithm", default="switch", choices=rack.ALGORITHMS)
    p.add_argument("--topology", default="nvl72", type=rack._topology)
    p.add_argument("--latency", default="a100", choices=LATENCIES)
    p.add_argument("--port-fraction", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=16, help="per chip (tp: the whole group's)")
    p.add_argument("--context", type=int, default=4096)
    a = p.parse_args(argv)
    point = dict(batch=a.batch, context=a.context)
    one = rank_step(a.model, a.chip, **point)
    shape = rack.model_shape(a.model, one["activation_format"])
    print(f"{rack.model_name(a.model)} on {one['chip']}: decode, {a.strategy}, {a.algorithm}, {a.topology}, {a.latency} latency (modelled)")
    for n in [int(x) for x in a.gpus.split(",")]:
        if n == 1:
            print(f"  N=  1  step {one['step_s'] * 1e3:7.2f} ms")
            continue
        rank = rank_step(a.model, a.chip, strategy=a.strategy, n=n, **point)
        with network(a.chip):
            r = scale(shape, one, n, topology=a.topology, strategy=a.strategy, algorithm=a.algorithm, latency=a.latency,
                      port_fraction=a.port_fraction, rank=rank)
        low, high = (1e3 * s for s in r["step_range_s"])
        up = next(iter(r["levels"].values()))
        print(f"  N={n:>3}  step {r['step_s'] * 1e3:7.2f} ms ({low:.2f} to {high:.2f})  chip {r['compute_s'] * 1e3:.2f}, network "
              f"{r['comm_s'] * 1e3:.2f}  efficiency {r['scaling_efficiency']:.0%}  {r['j_per_token'] or float('nan'):.3f} J/token  lanes busy "
              f"{up['lane_use']:.2%}")
        for row in [x for x in replicated(one, rank) if a.strategy == "tp" and (x["kept"] or 0) > 0.5][:6]:
            print(f"         repeated on every chip: {row['op']:<28} {row['rank_s'] * 1e3:.3f} of {row['one_chip_s'] * 1e3:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
