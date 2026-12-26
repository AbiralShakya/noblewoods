"""``vlsr memory``: where the KV cache should live: the chip's own memory, the server's DRAM, CXL memory, LPDDR or flash.

    vlsr memory                                    Qwen3-8B on an A100, 16 users, 8k, 32k and 128k of context
    vlsr memory --users 4 --context 131072
    vlsr memory --tiers my_tiers.yaml              your own memories, in the form of data/host/memory_tiers.yaml

The chip's step comes from the simulator, with nothing of it changed. What a tier adds is worked out here, from ``data/host/memory_tiers.yaml``:

    loaded latency   unloaded + queue(u) - queue(0), queue(u) = (u s + r^2/T) / (2 (1 - r/T) (1 - u)), u the share of the peak rate in use,
                     s the time of one line on one channel, r and T the length and the period of a refresh, both from the DRAM standard
    streamed         every cached byte crosses the link for every token; the next layer's part comes while this layer computes
    taking turns     only the users that fit are active; one place is always being filled with the next user's cache
    a sparse layer   reads its index in the chip's memory, then waits for the tokens it picked

docs/results/memory_tiers.md has the comparisons with measurements and one row worked by hand.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from vlsr._resources import resource_path

LIMITS = ("In turns: the users that fit run while the next one's cache arrives, and the others wait. In the other rows every token reads its cache over the link.",
          "If loads stop the work: vLLM measured prompts that way, loading and computing one after the other. The line then takes as long to run as to load.",
          "Checked, each predicted first (docs/results/memory_tiers.md):",
          "  loading a cache under vLLM, H100: the first token took 9 to 27% longer than this from 10K tokens up; loads in a row, 2% faster",
          "  every token over the link, RTX 4090: 23 to 26% longer from 100K tokens up, 60 to 68% at 10 to 20K",
          "  copies to an H100 from CXL memory: as fast as from the host, as here, but both at half the rate of another H100. Measure your link, it decides every row",
          "  latency under load, seven memories: within 15% up to 80% of the peak rate, up to 93% too high above. It hardly moves this table",
          "Not checked: turns as a whole, a model served from CXL memory or flash, the time of a new prompt, and every energy. CXL and PCIe energies are upper values.")
CHIP, MODEL, CONTEXTS, USERS = "nvidia_a100_sxm4_80gb", "qwen3_8b", (8192, 32768, 131072), 16
MOST_USED = 0.9                  # of a memory's peak rate, that a copy is given. Above it the latency has no limit; assumed


@lru_cache(maxsize=None)
def shipped() -> Dict[str, Any]:
    return yaml.safe_load(resource_path("data", "host", "memory_tiers.yaml").read_text(encoding="utf-8"))


def prompt_time(model: str, chip: str, context: int) -> Optional[Dict[str, float]]:
    """The recorded pass of one new prompt, or None when nobody ran it."""
    rows = yaml.safe_load(resource_path("data", "host", "memory_prompt_times.yaml").read_text(encoding="utf-8"))["rows"]
    return next((r for r in rows if (r["model"], r["chip"], r["context"]) == (model, chip, context)), None)


def number(row: Mapping[str, Any], name: str) -> float:
    found = row[name]
    return float(found["value"] if isinstance(found, Mapping) else found)


# ---------------------------------------------------------------- a memory under load

def loaded_latency(tier: Mapping[str, Any], used: float, refresh: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """Latency from the CPU when ``used`` (0 to 1) of the tier's peak rate is in use: the mean, and what one read in a hundred exceeds.

    One channel is a queue with one server. Lines take ``s`` each and arrive at random; a refresh is a rare, long job that goes first (Cobham's priority queue).
    The tail is that of a queue near saturation, exponential, and never less than a whole refresh."""
    if "latency_full_s" in tier:                 # a drive: many chips behind one queue, two published points and a straight line between them
        more = used * (number(tier, "latency_full_s") - number(tier, "latency_s"))
        return {"mean_s": number(tier, "latency_s") + more, "p99_s": number(tier, "latency_p99_s") + more, "used": used}
    if not 0 <= used < 1:
        raise ValueError(f"loaded latency: a share of the peak rate from 0 to below 1 (got {used:g}); at the peak the queue grows until the senders stop")
    pause = refresh or shipped()["refresh"][tier["refresh"]]
    r, every = pause["busy_s"], pause["every_s"]
    line = tier["granule_bytes"] * number(tier, "channels") / number(tier, "read_bytes_per_s")
    queue = lambda u: (u * line + r * r / every) / (2 * (1 - r / every) * (1 - u))
    idle = number(tier, "latency_s")
    mean = idle + queue(used) - queue(0)
    return {"mean_s": mean, "p99_s": idle + max(r, queue(used) * math.log(100)), "used": used}


def link_of(chip: str) -> Optional[Dict[str, Any]]:
    """The chip's host link and the rate of a large copy into it: measured, or, for a link nobody measured here, scaled from a PCIe 3.0 measurement."""
    from vlsr.lookup_tables import constants
    if found := shipped()["links"].get(chip):
        return dict(found)
    raw = constants()["links"].get(chip)
    return raw and {"name": raw["name"], "bytes_per_s": raw["bytes_per_s"] * constants()["requests"]["link_efficiency"], "basis": "derived", "source": "emogi"}


def reach(tier: Mapping[str, Any], link: Mapping[str, Any]) -> Dict[str, float]:
    """A tier as the accelerator sees it over its host link: a copy's rate, and one read's latency at that rate, both for whole layers of cache."""
    from vlsr.lookup_tables import constants
    ask = constants()["requests"]
    wire = link["bytes_per_s"]
    own, most = number(tier, "read_bytes_per_s"), tier.get("most_used", MOST_USED)
    rate = min(wire, own * most)
    host = number(shipped()["tiers"]["host"], "latency_s")               # the round trip was measured to the host, so what is farther than its DRAM adds to it
    load = loaded_latency(tier, rate / own)
    trip = link.get("round_trip_s", ask["round_trip_s"])
    first = trip + load["mean_s"] - host
    line, framed = ask["payload_bytes"], ask["payload_bytes"] + ask["header_bytes"]                 # picked tokens are read in place, a line at a time, with its header
    picks = min(rate, ask["outstanding"] * framed / first if tier["granule_bytes"] < line and link.get("kind", "pcie") == "pcie" else rate) * line / framed
    if "picks_per_s" in tier:
        picks = min(picks, number(tier, "picks_per_s") * tier["granule_bytes"])
    return {"bytes_per_s": rate, "set_by": link["name"] if wire < own * most else "the memory", "used": rate / own, "picks_per_s": picks,
            "first_byte_s": first, "first_byte_p99_s": trip + load["p99_s"] - host}


# ---------------------------------------------------------------- the chip's own step

def _longer(model: str, context: int, folder: str) -> str:
    """The model's config with room for ``context`` tokens. Rotary positions stretch (YaRN) without another byte or operation, so only the limit changes."""
    import json
    from workloads.hf import load_config
    limit = load_config(model).max_position_embeddings
    if limit >= context:
        return model
    source = Path(model) / "config.json" if Path(model).is_dir() else Path(model)
    if not source.is_file():
        raise ValueError(f"memory: {model} is made for {limit:,} tokens. For more, give the path of its config.json")
    config = json.loads(source.read_text(encoding="utf-8"))
    (config.get("text_config") or config)["max_position_embeddings"] = context
    path = Path(folder) / source.parent.name / "config.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(config))
    return str(path)


def step(model: str, chip: Any, users: int, context: int) -> Dict[str, Any]:
    """One decode step with everything in the chip's memory, whether it fits or not: seconds, joules, each layer's time and what it reads of the cache.

    A layer's cache is read ``whole`` (attention over all of it, or the index of a sparse layer) or ``picked`` (the tokens a sparse layer chose from its index)."""
    import tempfile
    from vlsr.lookup_tables import is_table
    from vlsr.split_step import StepEdit, _simulate
    point = dict(phase="decode", batch=users, context=context, build=None, options=None, precision=None)
    with tempfile.TemporaryDirectory() as folder:
        model = _longer(model, context, folder)
        edit = StepEdit()
        report, result = _simulate(model, chip, edit, point)
        held = report["hooks"]["split_step"]
        if held["needed_bytes"] - held["held_bytes"].get("kv_cache", 0.0) > held["capacity_bytes"] and any(is_table(name) for name in edit.workload.tensors()):
            edit = StepEdit(lookup="host")               # as servers do: the n-gram tables go to host memory first
            report, result = _simulate(model, chip, edit, point)
            held = report["hooks"]["split_step"]
    whole = report["summary"]
    reads: Dict[Any, Dict[str, float]] = {}
    index: Dict[str, float] = {}
    for op in edit.workload.ops:
        for access in op.accesses:
            if access.tensor.cls == "kv_cache" and access.read_bytes:
                how = "picked" if access.read_bytes < 0.999 * access.tensor.bytes and op.gather_rows else "whole"
                row = reads.setdefault(op.layer, {"whole": 0.0, "picked": 0.0})
                row[how] += access.read_bytes
                if how == "whole":
                    index[access.tensor.name] = access.tensor.bytes
    busy: Dict[Any, float] = {}
    for op in result["report"]["ops"]:
        busy[op["layer"]] = busy.get(op["layer"], 0.0) + op["time_s"]
    scale = whole["step_time_s"] / sum(busy.values())                    # the gaps between kernels, spread evenly
    if not reads:
        raise ValueError(f"memory: a step of {Path(model).parent.name or model} reads no KV cache, so there is none to place")
    layers: List[Dict[str, float]] = []
    order = sorted(k for k in busy if k is not None)
    first = order.index(min(reads))
    for layer in (*order[first:], *order[:first]):                       # a layer without a cache lengthens the one before it, round to the next step: the next cache arrives meanwhile
        if layer in reads:
            layers.append({"seconds": busy[layer] * scale, **reads[layer]})
        else:
            layers[-1]["seconds"] += busy[layer] * scale
    memory = {b["name"]: b for b in report["boundaries"]}[held["level"]]        # bytes that arrive are written here first: seconds and joules of one, as this step's own bytes have
    beside = sum(b["actual_energy_j"] or 0.0 for b in report["boundaries"] if b["level"] == "die_edge")
    landing_s, landing_j = memory["actual_time_s"] / memory["bytes_per_step"], (memory["actual_energy_j"] + beside) / memory["bytes_per_step"]
    cache, state = held["held_bytes"].get("kv_cache", 0.0), held["held_bytes"].get("recurrent_state", 0.0)
    sparse = any(row["picked"] for row in layers)
    return {"seconds": whole["step_time_s"], "joules": whole["step_energy_j"], "idle_w": report["background"]["static_power_w"], "layers": layers, "outside_s": whole["step_time_s"] - sum(r["seconds"] for r in layers),
            "sparse": sparse, "landing_s": landing_s, "landing_j": landing_j, "cache_bytes": cache, "state_bytes": state, "stays_bytes": state + (sum(index.values()) if sparse else 0.0), "read_bytes": sum(r["whole"] + r["picked"] for r in layers),
            "capacity_bytes": held["capacity_bytes"], "other_bytes": held["needed_bytes"] - cache - state, "tables_in_host": edit.lookup == "host"}


# ---------------------------------------------------------------- placements

def streamed(own: Mapping[str, Any], seen: Mapping[str, float], share: float) -> Dict[str, float]:
    """A step that reads ``share`` of the cache from the tier.

    A cache read whole is known in advance: the next layer's part arrives while this layer runs, and each layer takes the longer of the two. What arrives is written to the chip's memory first.
    Tokens a sparse layer picks are known only after its index was read: the layer waits for them, and the index stays in the chip's memory."""
    layers = own["layers"]
    if own.get("sparse"):
        wait = lambda first: sum(first + row["picked"] * share / seen["picks_per_s"] for row in layers)
        return {"seconds": own["outside_s"] + sum(r["seconds"] for r in layers) + wait(seen["first_byte_s"]), "worst_s": own["outside_s"] + sum(r["seconds"] for r in layers) + wait(seen["first_byte_p99_s"]),
                "crossed": sum(r["picked"] for r in layers) * share}
    ahead = [row["whole"] * share for row in (*layers[1:], *layers[:1])]
    each = lambda first: own["outside_s"] + sum(max(row["seconds"] + size * own.get("landing_s", 0.0), size / seen["bytes_per_s"] + first) for row, size in zip(layers, ahead))
    return {"seconds": each(seen["first_byte_s"]), "worst_s": each(seen["first_byte_p99_s"]), "crossed": sum(r["whole"] for r in layers) * share}


def in_turns(fit: int, users: int, one_bytes: float, bytes_per_s: float) -> Dict[str, float]:
    """``fit`` caches have a place in the chip's memory. One place is always being filled; the others run. A cache only grows at its end, so its copy in the tier stays good and only the new rows go back."""
    active, load = fit - 1, one_bytes / bytes_per_s
    return {"active": active, "load_s": load, "turn_s": active * load, "pause_s": (users - active) * load, "round_s": users * load}


def _joules_per_byte(tier, link) -> float:
    """Of a byte read from the tier and sent over the link. Not a number when nobody states the link's energy."""
    from vlsr.lookup_tables import constants
    wire = link.get("pj_per_bit", constants()["energy"]["link_pj_per_bit"]["value"] if link.get("kind", "pcie") == "pcie" else math.nan)
    return 8e-12 * (wire + number(tier, "read_pj_per_bit"))


def _standby(tier) -> float:
    return number(tier, "standby_w") if "standby_w" in tier else number(tier, "standby_w_per_gb") * number(tier, "capacity_bytes") / 1e9


def unreachable(key: str, tier: Mapping[str, Any], chip: str, link: Mapping[str, Any]) -> Optional[str]:
    """Why this chip cannot use the tier, or None."""
    if tier.get("refused"):
        return tier["refused"]
    needs, has = tier.get("needs", "pcie"), link.get("kind", "pcie")
    return None if needs == has else f"{tier.get('why', f'it needs a link of the kind {needs}')}; {chip} has {link['name']}"


def _row(name, tier=None, *, refused=None, **values):
    return {"placement": name, "tier": tier, "refused": refused, **values}


def _best(rows: List[Mapping[str, Any]]) -> Optional[str]:
    """The fastest placement; of those within 2% of it, the one with the shortest pause."""
    fine = [r for r in rows if not r["refused"]]
    top = max((r["tokens_per_s"] for r in fine), default=0.0)
    return min((r for r in fine if r["tokens_per_s"] >= 0.98 * top), key=lambda r: round(r["pause_s"], 9), default={}).get("placement")


def _gb(size: float) -> str:
    return f"{size / 1e9:,.1f} GB"


def placements(model: str, chip: Any, users: int, context: int, tiers: Mapping[str, Any], link: Mapping[str, Any]) -> Dict[str, Any]:
    """Every placement of ``users`` caches of ``context`` tokens: speed, pause, energy, capacity, or why it cannot be."""
    own = step(model, chip, users, context)
    left = own["capacity_bytes"] - own["other_bytes"]
    if left <= 0:
        raise ValueError(f"memory: {model} needs {_gb(own['other_bytes'])} before any cache and {chip} has {_gb(own['capacity_bytes'])}. Moving the cache does not help; moving weights is not in this version")
    stays, moves = own["stays_bytes"] / users, (own["cache_bytes"] + own["state_bytes"] - own["stays_bytes"]) / users
    one = stays + moves
    fit = int(left // one)
    rows: List[Dict[str, Any]] = []
    loads: Dict[str, float] = {}
    if fit >= users:
        rows.append(_row("HBM", tokens_per_s=users / own["seconds"], user_tokens_per_s=1 / own["seconds"], pause_s=own["seconds"], j_per_token=own["joules"] / users, users=fit))
    else:
        rows.append(_row("HBM", refused=f"{users} caches need {_gb(one * users)} and {_gb(left)} are left beside the weights: room for {fit}", users=fit))
    staging = max(r["picked"] for r in own["layers"]) if own["sparse"] else 2 * max(r["whole"] for r in own["layers"])      # what one layer picked, or two layers' caches: one in use, one arriving
    here = left - staging - users * stays                                # for the part that could move
    for key, tier in tiers.items():
        if tier.get("refused"):
            rows.append(_row(key, key, refused=tier["refused"]))
            continue
        seen, room = reach(tier, link), number(tier, "capacity_bytes")
        loads[key] = one / seen["bytes_per_s"]
        per_byte = _joules_per_byte(tier, link)
        standby = _standby(tier)
        spill = 1 - max(0.0, here) / (moves * users)
        kinds = [(f"{key}, index in HBM" if own["sparse"] else key, 1.0)] + ([(f"HBM {1 - spill:.0%} + {key} {spill:.0%}", spill)] if 0 < spill < 1 and fit < users else [])
        for name, share in kinds:
            if here < 0:
                rows.append(_row(name, key, refused=f"{_gb(users * stays + staging)} have to stay in HBM and {_gb(left)} are left"))
                continue
            if moves * users * share > room:
                rows.append(_row(name, key, refused=f"{_gb(moves * users * share)} do not fit in {_gb(room)}"))
                continue
            took = streamed(own, seen, share)
            landed = 0.0 if own["sparse"] else own["landing_j"]
            joules = own["joules"] + own["idle_w"] * (took["seconds"] - own["seconds"]) + took["crossed"] * (per_byte + landed) + standby * took["seconds"]
            most = (room + left - staging) / one if share < 1 else room / moves
            rows.append(_row(name, key, tokens_per_s=users / took["seconds"], user_tokens_per_s=1 / took["seconds"], pause_s=took["worst_s"], j_per_token=joules / users,
                             users=int(min(most, (left - staging) / stays if stays else most))))
        if fit < users:
            name = f"HBM in turns, {key}"
            if fit < 2:
                rows.append(_row(name, key, refused=f"one user runs while the next one's cache arrives, which needs room for 2 in HBM; there is room for {fit}"))
            elif one * users > room:
                rows.append(_row(name, key, refused=f"{_gb(one * users)} do not fit in {_gb(room)}: room for {int(room // one)}"))
            else:
                turn = in_turns(fit, users, one, seen["bytes_per_s"])
                few = step(model, chip, turn["active"], context)
                flow = seen["bytes_per_s"]
                speed = turn["active"] / few["seconds"] * (1 - flow * few["landing_s"])           # the loads take that share of the chip's memory
                free, work = turn["active"] / few["seconds"], few["joules"] / turn["active"]
                stall = {"tokens_per_s": free / 2, "pause_s": 2 * turn["pause_s"] - turn["load_s"], "j_per_token": work + (one * (per_byte + few["landing_j"]) + (few["idle_w"] + 2 * standby) * turn["load_s"]) / (free * turn["load_s"])}
                rows.append(_row(name, key, stall=stall, tokens_per_s=speed, user_tokens_per_s=speed / users, pause_s=turn["pause_s"], j_per_token=few["joules"] / turn["active"] + (flow * (per_byte + few["landing_j"]) + standby + few["idle_w"] * flow * few["landing_s"]) / speed,
                                 users=int(room // one), turn=turn))
    return {"model": str(model), "context": context, "users": users, "cache_bytes_a_user": one, "read_bytes_a_token": own["read_bytes"] / users, "sparse": own["sparse"], "tables_in_host": own["tables_in_host"], "left_bytes": left,
            "step": {k: v for k, v in own.items() if k != "layers"}, "load_s": loads, "rows": rows,
            "best": _best(rows)}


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
        lacks = [] if "refused" in row else [n for n in ("capacity_bytes", "read_bytes_per_s", "latency_s", "granule_bytes", "channels", "refresh", "read_pj_per_bit") if n not in row and not (n in ("refresh", "channels") and "latency_full_s" in row)]
        if "standby_w" not in row and "standby_w_per_gb" not in row:
            lacks.append("standby_w_per_gb")
        if lacks:
            raise ValueError(f"memory: tier {key!r} does not say {', '.join(lacks)}; none is assumed")
    link = stated.get("link") or link_of(str(chip))
    if link is None:
        raise ValueError(f"memory: nobody states a host link for {chip}, and none is assumed. State one in a --tiers file, as examples/memory_tiers/nw45_with_pcie4.yaml does. With a link here: " + ", ".join(dict.fromkeys([*shipped()["links"], *constants()["links"]])))
    link = {"name": "the stated link", **link}
    model_path, where = _resolved(model, chip)
    chosen = {key: {**row, **({"refused": no} if (no := unreachable(key, row, str(chip), link)) else {})} for key, row in chosen.items()}
    jobs = [(model_path, where, users, context, chosen, link) for context in contexts]
    if len(jobs) == 1 or workers < 2:
        found = [_job(job) for job in jobs]
    else:
        with multiprocessing.get_context("fork").Pool(min(workers, len(jobs))) as pool:
            found = pool.map(_job, jobs, chunksize=1)
    return {"chip": str(chip), "model": str(model), "users": users, "link": link, "tiers": chosen, "reach": {k: reach(t, link) for k, t in chosen.items() if "refused" not in t}, "contexts": [{**at, "new_prompt": prompt_time(str(model), str(chip), at["context"])} for at in found]}


def _seconds(t: float) -> str:
    return f"{t * 1e3:,.0f} ms" if t < 1 else f"{t:,.1f} s"


def _size(size: float) -> str:
    return f"{size / 1e6:,.0f} MB" if size < 1e9 else f"{size / 1e9:,.1f} GB"


def _twins(found: Mapping[str, Any], at: Mapping[str, Any]) -> Dict[str, Any]:
    """Tiers whose every row says what an earlier tier's says: {tier: (the earlier one, energy over its, minus 1)}."""
    out: Dict[str, Any] = {}
    by = {key: [r for r in at["rows"] if r["tier"] == key] for key in found["reach"]}
    for key, rows in by.items():
        for other, first in by.items():
            if other == key or other in out:
                break
            pairs = list(zip(rows, first))
            if len(rows) == len(first) and all(a.get(k) and b.get(k) and abs(a[k] / b[k] - 1) < 0.01 for a, b in pairs for k in ("tokens_per_s", "pause_s")):
                out[key] = (other, max((a["j_per_token"] / b["j_per_token"] - 1 for a, b in pairs), key=abs))
                break
    return out


def text(found: Mapping[str, Any]) -> str:
    lines = [f"Where should the KV cache of {found['model']} live? {found['chip']}, {found['users']} users generating at once"]
    for key, tier in found["tiers"].items():
        if key not in found["reach"]:
            lines.append(f"  {key}: cannot: {tier['refused']}")
            continue
        seen, size = found["reach"][key], number(tier, "capacity_bytes")
        cost = f"; ${size / 1e9 * number(tier, 'usd_per_gb'):,.0f} of DRAM" if "usd_per_gb" in tier else ""
        lines.append(f"  {key}: {tier.get('what', 'as stated')}, {size / 1e9:,.0f} GB{cost}; {seen['bytes_per_s'] / 1e9:.1f} GB/s to the chip, set by {seen['set_by']}"
                     + (" (scaled from PCIe 3.0, not measured)" if seen["set_by"] == found["link"]["name"] and found["link"].get("basis") == "derived" else ""))
    if any(at["tables_in_host"] for at in found["contexts"]):
        lines.append("  The model's n-gram tables are in host memory, as servers do: they do not fit beside the weights.")
    for at in found["contexts"]:
        lines += ["", f"  {at['context']:,} tokens each: {_size(at['cache_bytes_a_user'])} a user, of which a token reads {_size(at['read_bytes_a_token'])}; {at['cache_bytes_a_user'] * at['users'] / 1e9:,.0f} GB in all, {at['left_bytes'] / 1e9:,.0f} GB of HBM left beside the weights",
                  f"    {'':24s}{'tokens/s':>9s}{'each user':>11s}{'longest pause':>15s}{'J a token':>11s}{'users it holds':>16s}"]
        same = _twins(found, at)
        for r in at["rows"]:
            if r["tier"] in same or r["tier"] and r["tier"] not in found["reach"]:
                continue
            if r["refused"]:
                lines.append(f"    {r['placement']:24s}  cannot: {r['refused']}")
            else:
                lines.append(f"  {'>' if r['placement'] == at['best'] else ' '} {r['placement']:24s}{r['tokens_per_s']:>9,.0f}{r['user_tokens_per_s']:>11,.1f}{_seconds(r['pause_s']):>15s}{'-' if math.isnan(r['j_per_token']) else format(r['j_per_token'], '.2f'):>11s}{r['users']:>16,d}")
            if "stall" in r:
                x = r["stall"]
                lines.append(f"      {'if loads stop the work':22s}{x['tokens_per_s']:>9,.0f}{x['tokens_per_s'] / at['users']:>11,.1f}{_seconds(x['pause_s']):>15s}{'-' if math.isnan(x['j_per_token']) else format(x['j_per_token'], '.2f'):>11s}")
        for key, (other, more) in same.items():
            lines.append(f"    {key:24s}  as {other}, to 1% in speed and pause: {found['reach'][key]['set_by']} sets both. Energy {more:+.0%}")
        new = at.get("new_prompt")
        lines.append("    First token: " + (f"{_seconds(new['seconds'])} for a new prompt, simulated; " if new else "") + "for a user who comes back, the time to load the cache: " + ", ".join(f"{_seconds(t)} from {k}" for k, t in at["load_s"].items() if k not in same))
        for key in at["load_s"]:
            if new and "lifetime_write_bytes" in found["tiers"][key]:
                flow = at["cache_bytes_a_user"] / new["seconds"]
                lines.append(f"    Wear: a chip that computes prompts without a break and keeps every cache writes {flow / 1e9:.1f} GB/s to {key}, which lasts {number(found['tiers'][key], 'lifetime_write_bytes') / flow / 31.6e6:.1f} years")
    return "\n".join(lines + ["", *("  " + line for line in LIMITS)])
