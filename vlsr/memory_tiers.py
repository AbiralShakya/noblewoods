"""``vlsr memory``: where the KV cache should live: the chip's own memory, the server's DRAM, or CXL memory.

    vlsr memory                                    Qwen3-8B on an A100, 16 users, 8k, 32k and 128k of context
    vlsr memory --users 4 --context 131072
    vlsr memory --tiers my_tiers.yaml              your own memories, in the form of data/host/memory_tiers.yaml

The chip's step comes from the simulator, with nothing of it changed. What a tier adds is worked out here, from ``data/host/memory_tiers.yaml``:

    loaded latency   unloaded + queue(u) - queue(0), queue(u) = (u s + r^2/T) / (2 (1 - r/T) (1 - u)), u the share of the peak rate in use,
                     s the time of one line on one channel, r and T the length and the period of a refresh, both from the DRAM standard
    streamed         every cached byte crosses the link for every token; the next layer's part comes while this layer computes
    taking turns     only the users that fit are active; one place is always being filled with the next user's cache
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from vlsr._resources import resource_path

LIMITS = ("In turns: the users that fit run while the next one's cache arrives, and the others wait. Otherwise every cached byte crosses the link for every token.",
          "Checked: latency under load, 3 CXL devices, predicted first: 7% off at the median from half their peak up, 45% too high near it. It hardly moves this table; the link does.",
          "Not checked: the tokens/s, pauses and joules of any row with host or CXL memory. The link's rate is scaled from a PCIe 3.0 measurement.",
          "Too low: the energy of CXL, whose controller and link are missing. Not here yet: the time to compute a new prompt, writes, flash, LPDDR, cost, models that read part of their cache.")
CHIP, MODEL, CONTEXTS, USERS = "nvidia_a100_sxm4_80gb", "qwen3_8b", (8192, 32768), 16
MOST_USED = 0.9                  # of a memory's peak rate, that a copy is given. Above it the latency has no limit; assumed


@lru_cache(maxsize=None)
def shipped() -> Dict[str, Any]:
    return yaml.safe_load(resource_path("data", "host", "memory_tiers.yaml").read_text(encoding="utf-8"))


def number(row: Mapping[str, Any], name: str) -> float:
    found = row[name]
    return float(found["value"] if isinstance(found, Mapping) else found)


# ---------------------------------------------------------------- a memory under load

def loaded_latency(tier: Mapping[str, Any], used: float, refresh: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """Latency from the CPU when ``used`` (0 to 1) of the tier's peak rate is in use: the mean, and what one read in a hundred exceeds.

    One channel is a queue with one server. Lines take ``s`` each and arrive at random; a refresh is a rare, long job that goes first (Cobham's priority queue).
    The tail is that of a queue near saturation, exponential, and never less than a whole refresh."""
    if not 0 <= used < 1:
        raise ValueError(f"loaded latency: a share of the peak rate from 0 to below 1 (got {used:g}); at the peak the queue grows until the senders stop")
    pause = refresh or shipped()["refresh"][tier["refresh"]]
    r, every = pause["busy_s"], pause["every_s"]
    line = tier["granule_bytes"] * number(tier, "channels") / number(tier, "read_bytes_per_s")
    queue = lambda u: (u * line + r * r / every) / (2 * (1 - r / every) * (1 - u))
    idle = number(tier, "latency_s")
    mean = idle + queue(used) - queue(0)
    return {"mean_s": mean, "p99_s": idle + max(r, queue(used) * math.log(100)), "used": used}


def reach(tier: Mapping[str, Any], link: Mapping[str, Any]) -> Dict[str, float]:
    """A tier as the accelerator sees it over its host link: a copy's rate, and one read's latency at that rate, both for whole layers of cache."""
    from vlsr.lookup_tables import constants
    ask = constants()["requests"]
    wire = link["bytes_per_s"] * ask["link_efficiency"]
    own = number(tier, "read_bytes_per_s")
    rate = min(wire, own * MOST_USED)
    host = number(shipped()["tiers"]["host"], "latency_s")               # the round trip was measured to the host, so what is farther than its DRAM adds to it
    load = loaded_latency(tier, rate / own)
    return {"bytes_per_s": rate, "set_by": link["name"] if wire < own * MOST_USED else "the memory", "used": rate / own,
            "first_byte_s": ask["round_trip_s"] + load["mean_s"] - host, "first_byte_p99_s": ask["round_trip_s"] + load["p99_s"] - host}


# ---------------------------------------------------------------- the chip's own step

def step(model: str, chip: Any, users: int, context: int) -> Dict[str, Any]:
    """One decode step with everything in the chip's memory, whether it fits or not: seconds, joules, and each layer's time and cached bytes read."""
    from vlsr.split_step import StepEdit, _simulate
    edit = StepEdit()
    report, result = _simulate(model, chip, edit, dict(phase="decode", batch=users, context=context, build=None, options=None, precision=None))
    held, whole = report["hooks"]["split_step"], report["summary"]
    read: Dict[Any, float] = {}
    kept: Dict[str, float] = {}
    for op in edit.workload.ops:
        for access in op.accesses:
            if access.tensor.cls == "kv_cache":
                read[op.layer] = read.get(op.layer, 0.0) + access.read_bytes
                kept[access.tensor.name] = access.tensor.bytes
    busy: Dict[Any, float] = {}
    for op in result["report"]["ops"]:
        busy[op["layer"]] = busy.get(op["layer"], 0.0) + op["time_s"]
    scale = whole["step_time_s"] / sum(busy.values())                    # the gaps between kernels, spread evenly
    layers = [(busy[layer] * scale, size) for layer, size in read.items()]
    cache = sum(kept.values())
    return {"seconds": whole["step_time_s"], "joules": whole["step_energy_j"], "idle_w": report["background"]["static_power_w"], "layers": layers, "outside_s": whole["step_time_s"] - sum(t for t, _ in layers),
            "cache_bytes": cache, "read_share": sum(size for _, size in layers) / cache if cache else 0.0, "capacity_bytes": held["capacity_bytes"],
            "other_bytes": held["needed_bytes"] - held["held_bytes"].get("kv_cache", 0.0), "memory": held["level"]}


# ---------------------------------------------------------------- placements

def streamed(own: Mapping[str, Any], seen: Mapping[str, float], share: float) -> Dict[str, float]:
    """A step that reads ``share`` of every layer's cache from the tier. The next layer's part arrives while this layer runs, so each layer takes the longer of the two."""
    parts = [size * share / seen["bytes_per_s"] for _, size in own["layers"]]
    ahead = parts[1:] + parts[:1]
    each = lambda first: own["outside_s"] + sum(max(t, wait + first) for (t, _), wait in zip(own["layers"], ahead))
    return {"seconds": each(seen["first_byte_s"]), "worst_s": each(seen["first_byte_p99_s"]), "crossed": sum(size for _, size in own["layers"]) * share}


def _joules_per_byte(tier, link) -> float:
    from vlsr.lookup_tables import constants
    return 8e-12 * (constants()["energy"]["link_pj_per_bit"]["value"] + number(tier, "read_pj_per_bit"))


def _row(name, *, refused=None, **values):
    return {"placement": name, "refused": refused, **values}


def placements(model: str, chip: Any, users: int, context: int, tiers: Mapping[str, Any], link: Mapping[str, Any]) -> Dict[str, Any]:
    """Every placement of ``users`` caches of ``context`` tokens: speed, pause, energy, capacity, or why it cannot be."""
    own = step(model, chip, users, context)
    one, left = own["cache_bytes"] / users, own["capacity_bytes"] - own["other_bytes"]
    gb = lambda size: f"{size / 1e9:,.1f} GB"
    if left <= 0:
        raise ValueError(f"memory: {model} needs {gb(own['other_bytes'])} before any cache and {chip} has {gb(own['capacity_bytes'])}. Moving the cache does not help; moving weights is not in this version")
    if abs(own["read_share"] - 1) > 1e-6:
        raise ValueError(f"memory: a step of {model} reads {own['read_share']:.0%} of its cache and picks that part as it goes. Only models that read their whole cache are in this version")
    fit = int(left // one)
    rows: List[Dict[str, Any]] = []
    loads: Dict[str, float] = {}
    if fit >= users:
        rows.append(_row("HBM", tokens_per_s=users / own["seconds"], user_tokens_per_s=1 / own["seconds"], pause_s=own["seconds"], j_per_token=own["joules"] / users, users=fit))
    else:
        rows.append(_row("HBM", refused=f"{users} caches need {gb(own['cache_bytes'])} and {gb(left)} are left beside the weights: room for {fit}", users=fit))
    layer = 2 * max(size for _, size in own["layers"])                    # two layers' caches: one in use, one arriving
    for key, tier in tiers.items():
        if "refused" in tier:
            rows.append(_row(key, refused=tier["refused"]))
            continue
        seen, room = reach(tier, link), number(tier, "capacity_bytes")
        loads[key] = one / seen["bytes_per_s"]
        per_byte = _joules_per_byte(tier, link)
        standby = number(tier, "standby_w_per_gb") * room / 1e9
        spill = max(0.0, 1 - max(0.0, left - layer) / own["cache_bytes"])
        kinds = [(key, 1.0)] + ([(f"HBM {1 - spill:.0%} + {key} {spill:.0%}", spill)] if 0 < spill < 1 and fit < users else [])
        for name, share in kinds:
            if own["cache_bytes"] * share > room:
                rows.append(_row(name, refused=f"{gb(own['cache_bytes'] * share)} do not fit in {gb(room)}"))
                continue
            if layer > left:
                rows.append(_row(name, refused=f"two layers' caches pass through HBM, {gb(layer)}, and {gb(left)} are left"))
                continue
            took = streamed(own, seen, share)
            joules = own["joules"] + own["idle_w"] * (took["seconds"] - own["seconds"]) + took["crossed"] * per_byte + standby * took["seconds"]
            rows.append(_row(name, tokens_per_s=users / took["seconds"], user_tokens_per_s=1 / took["seconds"], pause_s=took["worst_s"],
                             j_per_token=joules / users, users=int(min(room / share, room + left - layer if share < 1 else room) // one)))
        if fit < users:
            name = f"HBM in turns, {key}"
            if fit < 2:
                rows.append(_row(name, refused=f"one user runs while the next one's cache arrives, which needs room for 2 in HBM; there is room for {fit}"))
            elif own["cache_bytes"] > room:
                rows.append(_row(name, refused=f"{gb(own['cache_bytes'])} do not fit in {gb(room)}"))
            else:
                active, swap = fit - 1, one / seen["bytes_per_s"]
                few = step(model, chip, active, context)
                speed = active / few["seconds"]
                rows.append(_row(name, tokens_per_s=speed, user_tokens_per_s=speed / users, pause_s=(users - active) * swap, turn_s=active * swap,
                                 j_per_token=few["joules"] / active + (one * per_byte / swap + standby) / speed, users=int(room // one)))
    return {"model": str(model), "context": context, "users": users, "cache_bytes_a_user": one, "left_bytes": left, "step": {k: v for k, v in own.items() if k != "layers"}, "load_s": loads, "rows": rows, "best": max((r for r in rows if not r["refused"]), key=lambda r: (round(r["tokens_per_s"], 6), -r["pause_s"]), default={}).get("placement")}


# ---------------------------------------------------------------- the command

def _job(job):
    return placements(*job)


def answer(chip: Any = CHIP, model: str = MODEL, contexts=CONTEXTS, users: int = USERS, tiers: Any = None, workers: int = 3) -> Dict[str, Any]:
    """``vlsr memory`` as a dict. ``tiers`` is a path or a mapping in the form of data/host/memory_tiers.yaml; its ``link`` states a host link: {name, bytes_per_s}."""
    import multiprocessing
    from vlsr.ideas.circuits import _resolved
    from vlsr.lookup_tables import constants
    stated = yaml.safe_load(Path(tiers).read_text(encoding="utf-8")) if isinstance(tiers, (str, Path)) else tiers
    if stated is not None and not (isinstance(stated, Mapping) and set(stated) <= {"tiers", "link"} and isinstance(stated.get("tiers", {}), Mapping)):
        raise ValueError("memory: a tiers file has `tiers`, in the form of data/host/memory_tiers.yaml, and `link`: {name, bytes_per_s}")
    stated = stated or {}
    chosen = {}
    for key, row in (stated.get("tiers") or shipped()["tiers"]).items():
        chosen[key] = row = {**shipped()["tiers"].get(key, {}), **row}
        lacks = [] if "refused" in row else [n for n in ("capacity_bytes", "read_bytes_per_s", "latency_s", "granule_bytes", "channels", "refresh", "read_pj_per_bit", "standby_w_per_gb") if n not in row]
        if lacks:
            raise ValueError(f"memory: tier {key!r} does not say {', '.join(lacks)}; none is assumed")
    link = stated.get("link") or constants()["links"].get(str(chip))
    if link is None:
        raise ValueError(f"memory: nobody states a host link for {chip}, and none is assumed. State one in a --tiers file, link: {{name: ..., bytes_per_s: ...}}. With a link here: {', '.join(constants()['links'])}")
    link = {"name": "the stated link", **link}
    model_path, where = _resolved(model, chip)
    jobs = [(model_path, where, users, context, chosen, link) for context in contexts]
    if len(jobs) == 1 or workers < 2:
        found = [_job(job) for job in jobs]
    else:
        with multiprocessing.get_context("fork").Pool(min(workers, len(jobs))) as pool:
            found = pool.map(_job, jobs, chunksize=1)
    return {"chip": str(chip), "model": str(model), "users": users, "link": link, "tiers": chosen, "reach": {k: reach(t, link) for k, t in chosen.items() if "refused" not in t}, "contexts": found}


def _seconds(t: float) -> str:
    return f"{t * 1e3:,.0f} ms" if t < 1 else f"{t:,.1f} s"


def text(found: Mapping[str, Any]) -> str:
    lines = [f"Where should the KV cache of {found['model']} live? {found['chip']}, {found['users']} users generating at once"]
    for key, seen in found["reach"].items():
        tier = found["tiers"][key]
        lines.append(f"  {key}: {tier.get('what', 'as stated')}, {number(tier, 'capacity_bytes') / 1e9:,.0f} GB; {seen['bytes_per_s'] / 1e9:.1f} GB/s to the chip, set by {seen['set_by']}")
    for at in found["contexts"]:
        lines += ["", f"  {at['context']:,} tokens each: {at['cache_bytes_a_user'] / 1e9:.1f} GB a user, {at['cache_bytes_a_user'] * at['users'] / 1e9:,.0f} GB in all; {at['left_bytes'] / 1e9:,.0f} GB of HBM left beside the weights",
                  f"    {'':24s}{'tokens/s':>9s}{'each user':>11s}{'longest pause':>15s}{'J a token':>11s}{'users it holds':>16s}"]
        for r in at["rows"]:
            if r["refused"]:
                lines.append(f"    {r['placement']:24s}  cannot: {r['refused']}")
            else:
                lines.append(f"  {'>' if r['placement'] == at['best'] else ' '} {r['placement']:24s}{r['tokens_per_s']:>9,.0f}{r['user_tokens_per_s']:>11,.1f}{_seconds(r['pause_s']):>15s}{r['j_per_token']:>11.2f}{r['users']:>16,d}")
        lines.append("    First token of a user who comes back: " + ", ".join(f"{_seconds(t)} to load the cache from {k}" for k, t in at["load_s"].items()))
    return "\n".join(lines + ["", *("  " + line for line in LIMITS)])
