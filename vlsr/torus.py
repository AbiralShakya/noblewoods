"""Torus and mesh scale-up domains for the rack model: chips wired to their neighbours, no packet switch (TPU ICI, Trainium NeuronLink).

Named where a rack topology is (vlsr.rack ``--topology``), and in no default:

    torus2d:8x8            our chips on the NVL72 domain's bandwidth per chip, split over the 4 links of an 8x8 torus
    torus3d:4x4x4+ocs      the same over 6 links, with the links that leave a 4x4x4 cube on optical circuit switches
    torus2d:16x16@v5e      a sourced machine's links (LINKS below); mesh2d and mesh3d have no wraparound
    torus2d                the squarest shape that holds the chips asked for

**All-reduce, reduce-scatter, all-gather.** ``at_once`` (the default): the data is cut into one part per axis, and part j runs over the axes in order
starting from axis j, each axis as a ring used in both directions, so every link of the machine carries data all the time. This is how Google counts it: an all-gather
takes V / (W x axes) (How to Scale Your Model, part 3). ``axes``: one axis after another with the whole buffer, both directions, which leaves the other axes idle.
A mesh axis has no wraparound, so its end chips have one link and both directions cannot help.

**All-to-all.** Every chip sends to every other by the shortest way, one axis after another; half of an even ring's farthest traffic goes each way. The time is that of the
busiest link, not of the mean one (``link_loads`` walks every route), or of the chip's own ports if that is longer.

**Latency.** One hop a time: k // 2 along a ring in both directions, k - 1 along a mesh axis. HOP_US says what a hop costs and what was measured. It is hardware
latency; the software that starts a collective is not in it, and the GB200 times that vlsr.arch_scale uses do include theirs.

**Energy.** Every link crossed costs a transmitter and a receiver, so forwarded bytes count again. All lanes stay on. There is no switch; optical circuit switches
pass light and draw a fixed OCS_W each.
"""
from __future__ import annotations

import itertools
import math
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

KINDS = {"torus2d": (2, True), "torus3d": (3, True), "mesh2d": (2, False), "mesh3d": (3, False)}
CUBE = 4                                        # TPU v4: 4x4x4 blocks, each face link on an optical circuit switch
OCS_PER_64_CHIPS = 48 / 64                      # 48 switches serve 64 cubes of 64 chips: Jouppi et al., ISCA 2023, arXiv:2304.01433
OCS_W = 108.0
OCS_SOURCE = "Palomar, 136 x 136 ports, at most 108 W: R. Urata et al., Mission Apollo, 2022, arXiv:2208.10041, and later descriptions of it"

# One link, one direction, and links per chip: vlsr/presets/hw. ``hop_us`` where the preset has its own.
LINKS: Dict[str, Dict[str, Any]] = {
    "v5e": {"bytes_per_s": 45e9, "axes": 2, "source": "google_tpu_v5e.yaml: 400 GB/s both ways over 4 ports is 50 GB/s; 45 is the rate the scaling book measures against"},
    "v4": {"bytes_per_s": 50e9, "axes": 3, "ocs": True, "source": "real/google_tpu_v4.yaml: 6 links at 50 GB/s, Jouppi et al., ISCA 2023, Table 4"},
    "v5p": {"bytes_per_s": 100e9, "axes": 3, "ocs": True, "source": "real/google_tpu_v5p.yaml: 6 links"},
    "v6e": {"bytes_per_s": 100e9, "axes": 2, "source": "real/google_tpu_v6e.yaml: 800 GB/s both ways over 4 ports"},
    "trainium2": {"bytes_per_s": 128e9, "axes": 2, "hop_us": 0.8, "source": "real/aws_trainium2.yaml: 1,024 GB/s both ways over 4 NeuronLink-v3; hop from "
                  "8.2 - 7.4 us of a 32-byte all-reduce on 4 chips and on 1 (trn2-bench)"},
}
HOP_US = 1.0
HOP_SOURCE = ("RULE OF THUMB: 'typically around 1us', How to Scale Your Model, part 3. The same page measures a 3-hop all-gather of 32 kB shards on TPU v5e at "
              "'closer to 8us', where 1 us a hop and the bytes give 3 to 5. No per-hop measurement was found")


# ---------------------------------------------------------------- shape

def parse(name: str, gpus: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """The torus a topology name asks for, or None when it names another kind of domain."""
    found = re.fullmatch(r"(torus|mesh)([23])d(?::(\d+(?:x\d+)+))?(?:@(\w+))?(\+ocs)?", str(name))
    if not found:
        return None
    kind = f"{found[1]}{found[2]}d"
    axes, wrap = KINDS[kind]
    if found[3]:
        dims = tuple(int(k) for k in found[3].split("x"))
        if len(dims) != axes or min(dims) < 2:
            raise ValueError(f"{name}: a {kind} has {axes} axes of 2 chips or more")
    else:
        from vlsr.backends.astrasim import default_dims
        dims = default_dims(gpus or 2 ** axes, f"torus{axes}d")
    links = found[4]
    if links and links not in LINKS:
        raise ValueError(f"{name}: links of {', '.join(LINKS)}")
    if links and LINKS[links]["axes"] != axes:
        raise ValueError(f"{name}: {links} chips have {2 * LINKS[links]['axes']} links, for {LINKS[links]['axes']} axes")
    ocs = bool(found[5]) or bool(links and LINKS[links].get("ocs"))
    if ocs and any(k % CUBE for k in dims):
        raise ValueError(f"{name}: optical circuit switches join {CUBE}x{CUBE}x{CUBE} cubes; each axis must be a multiple of {CUBE}")
    return {"kind": kind, "dims": dims, "wrap": wrap, "links": links, "ocs": ocs}


# ---------------------------------------------------------------- routes

def _along(a: int, b: int, k: int, wrap: bool) -> List[Tuple[List[Tuple[int, int]], float]]:
    """Ways from a to b on one axis: ([(node, +1 or -1), ...] links crossed, share of the traffic)."""
    if a == b:
        return [([], 1.0)]
    up = (b - a) % k
    if not wrap:
        step, count = (1, b - a) if b > a else (-1, a - b)
        return [([(a + step * i, step) for i in range(count)], 1.0)]
    plus, minus = [((a + i) % k, 1) for i in range(up)], [((a - i) % k, -1) for i in range(k - up)]
    if 2 * up == k:
        return [(plus, 0.5), (minus, 0.5)]
    return [(plus, 1.0)] if 2 * up < k else [(minus, 1.0)]


@lru_cache(maxsize=None)
def link_loads(dims: Tuple[int, ...], wrap: bool) -> Dict[Tuple, float]:
    """Load of every directed link in a uniform all-to-all of one byte a pair, axis by axis: {(chip, axis, direction): bytes}."""
    loads: Dict[Tuple, float] = {}
    for source in itertools.product(*map(range, dims)):
        for target in itertools.product(*map(range, dims)):
            at = list(source)
            for axis, k in enumerate(dims):
                for path, share in _along(at[axis], target[axis], k, wrap):
                    for node, direction in path:
                        chip = (*at[:axis], node, *at[axis + 1:])
                        loads[chip, axis, direction] = loads.get((chip, axis, direction), 0.0) + share
                at[axis] = target[axis]
    return loads


def busiest_link(dims: Sequence[int], wrap: bool) -> float:
    """Bytes on the busiest link for one byte a pair. ``link_loads`` gives the same by walking the routes."""
    chips = math.prod(dims)
    return max(chips * (k * k // 4) / (k * (2 if wrap else 1)) for k in dims)


def mean_hops(dims: Sequence[int], wrap: bool) -> float:
    """Links crossed by a byte of a uniform all-to-all, averaged over the other chips."""
    chips = math.prod(dims)
    total = sum(chips / k * ((k * k // 4) if wrap else (k * k - 1) / 3) for k in dims)
    return total / (chips - 1)


# ---------------------------------------------------------------- times

def _one_axis(size: float, k: int, rate: float, wrap: bool, directions: int) -> float:
    """Seconds a reduce-scatter of ``size`` bytes keeps one axis of k chips busy; an all-gather that ends with ``size`` is the same."""
    return (k - 1) / k * size / (rate * (directions if wrap else 1))


def collective(kind: str, size: float, dims: Sequence[int], rate: float, hop_s: float, wrap: bool = True, schedule: str = "at_once",
               directions: int = 2) -> Dict[str, float]:
    """Seconds of one collective, and the bytes that cross links per chip (forwarded bytes counted at every link).
    ``size``: the buffer per chip, as vlsr.rack has it. ``rate``: bytes/s of one link in one direction."""
    dims, chips = tuple(dims), math.prod(dims)
    if kind == "p2p":
        return {"latency_s": hop_s, "bandwidth_s": size / rate, "link_bytes": size, "algorithm": "neighbour"}
    if kind == "all_to_all":
        ports = (chips - 1) / chips * size / (rate * (2 if wrap else 1) * len(dims))       # a mesh corner has one link an axis
        busiest = busiest_link(dims, wrap) * size / chips / rate
        return {"latency_s": sum(k // 2 if wrap else k - 1 for k in dims) * hop_s, "bandwidth_s": max(ports, busiest),
                "link_bytes": (chips - 1) / chips * size * mean_hops(dims, wrap), "algorithm": "shortest path, axis by axis"}
    if kind not in ("all_reduce", "reduce_scatter", "all_gather"):
        raise ValueError(f"collective: {kind!r}")
    if schedule not in ("at_once", "axes"):
        raise ValueError(f"schedule: at_once or axes (got {schedule!r})")
    hops = sum(k // 2 if wrap and directions == 2 else k - 1 for k in dims)
    busy, axes = 0.0, len(dims)
    if schedule == "axes":
        left = size
        for k in dims:
            busy += _one_axis(left, k, rate, wrap, directions)
            left /= k
    else:
        for phase in range(axes):                    # part j is on axis (j + phase); the slowest part sets the phase
            busy += max(_one_axis(size / axes / math.prod(dims[(part + i) % axes] for i in range(phase)), dims[(part + phase) % axes], rate, wrap, directions)
                        for part in range(axes))
    passes = 2 if kind == "all_reduce" else 1
    return {"latency_s": passes * hops * hop_s, "bandwidth_s": passes * busy, "link_bytes": passes * (chips - 1) / chips * size,
            "algorithm": f"{'both directions' if directions == 2 and wrap else 'one direction'}, {'all axes at once' if schedule == 'at_once' else 'axis by axis'}"}


# ---------------------------------------------------------------- the rack's level

def level(name: str, gpus: int, port_fraction: float = 1.0):
    """The scale-up level of vlsr.rack for a torus name, or None when it names another kind."""
    from vlsr import rack
    shape = parse(name, gpus)
    if shape is None:
        return None
    if not 0 < port_fraction <= 1:
        raise ValueError(f"port_fraction: a share of the full port, above 0 and at most 1 (got {port_fraction:g})")
    dims, axes, machine = shape["dims"], len(shape["dims"]), LINKS.get(shape["links"] or "")
    if gpus != 1 and math.prod(dims) != gpus:
        raise ValueError(f"{name}: {'x'.join(map(str, dims))} is {math.prod(dims)} chips, not {gpus}")
    from vlsr.accuracy import choice
    chips = "nvswitch_nvlink5" if choice("switch_chips") else "nvswitch_nvlink4"          # whose lanes the links are made of; the rate is the same
    copper = rack.copper_pj_per_bit(None if machine else rack.components()["switches"][chips]["lane_gbps"])
    if machine:
        rate, how = machine["bytes_per_s"], f"links: {machine['source']}"
        lane_bits = rate * 8
    else:
        domain, switch = rack.components()["domains"]["nvl72"], rack.components()["switches"][chips]
        rate = domain["per_gpu_full_duplex_bytes_per_s"] / 2 / (2 * axes)
        how = f"links: the NVL72 domain's {rate * 2 * axes / 1e9:g} GB/s a chip each way, over {2 * axes} links"
        # the same lanes the switched rack installs on a chip: ports of 2 lanes at 100 Gb/s for 25 GB/s
        lane_bits = rate * switch["lanes"] / switch["radix"] * switch["lane_gbps"] * 1e9 / (switch["full_duplex_bytes_per_s"] / switch["radix"] / 2)
    rate, lane_bits = rate * port_fraction, lane_bits * port_fraction
    ends = 1.0 if shape["wrap"] else sum((k - 1) / k for k in dims) / axes        # a mesh leaves its edge links out
    optical = 1 / CUBE if shape["ocs"] else 0.0
    pj = (1 - optical) * copper + optical * rack.optical_pj_per_bit()
    ocs_w = OCS_PER_64_CHIPS / 64 * OCS_W * gpus if shape["ocs"] else 0.0
    notes = [how, f"hop {(machine or {}).get('hop_us', HOP_US):g} us: " + ("measured" if (machine or {}).get("hop_us") else HOP_SOURCE),
             "no packet switches; every link crossed costs a transmitter and a receiver", "collectives: both directions, all axes at once"]
    if port_fraction != 1:
        notes.append(f"scale-up port: {port_fraction:g} of the full allotment on every link")
    if shape["ocs"]:
        notes.append(f"a quarter of the links leave a cube through optical circuit switches: {ocs_w:.0f} W in all ({OCS_SOURCE})")
    return rack.TorusLevel(name=shape["kind"], gpus=gpus, bytes_per_s=rate * 2 * axes, direct=False, reduces=False, link_pj_per_bit=pj, label="model-only",
                      switches=int(gpus > 1 and ocs_w > 0), switch_w=ocs_w, radix=1, ports_used=int(ocs_w > 0), idle_bits_per_s=gpus * lane_bits * 2 * axes * ends if gpus > 1 else 0.0,
                      idle_pj_per_bit=pj, notes=notes, dims=dims, wrap=shape["wrap"], link_bytes_per_s=rate,
                      hop_s=(machine or {}).get("hop_us", HOP_US) * 1e-6)


def flat(kind: str, size: float, g: int, level) -> Dict[str, Any]:
    """One collective in the shape vlsr.rack.flat returns. ``bytes_per_gpu`` counts a byte once on every link it crosses."""
    if g < 2:
        return {"seconds": 0.0, "latency_s": 0.0, "bandwidth_s": 0.0, "bytes_per_gpu": 0.0, "algorithm": "none", "label": level.label}
    out = collective(kind, size, level.dims, level.link_bytes_per_s, level.hop_s, level.wrap)
    return {"seconds": out["latency_s"] + out["bandwidth_s"], "latency_s": out["latency_s"], "bandwidth_s": out["bandwidth_s"],
            "bytes_per_gpu": out["link_bytes"], "algorithm": out["algorithm"], "label": level.label}
