"""Rack scale: a model's time and energy from one chip to a rack of N chips.

One chip's step (time, energy, static power) comes from the full simulator (``vlsr.api.run``). This module
adds what N chips cost on top of it: the bytes each parallelism strategy moves per step (from the model config), the
time of each collective on each level of the network (alpha-beta per level), and the power of the switches, NICs and
links the rack installs. Every constant is read from ``data/rack/components.yaml`` (sourced or labelled
assumption), the A100 NV4 board's fitted NCCL terms (``examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml``) and the
sourced SerDes fit (``data/serdes``).

Levels and labels:
* ``nv4_a100``: the measured level. Four A100s, each pair joined by 4 NVLinks; collective terms fitted on our own
  nccl-tests (calibrated).
* ``dgx_h100_nvswitch`` and ``nvl72``: switched scale-up domains (bandwidths and switch counts sourced; latency
  terms transferred from the NV4 fit: model-only).
* scale-out: one 400 Gb/s NIC per GPU into a leaf-spine of 64-port switches (sourced powers; latency transferred:
  model-only).

Collective forms (S = the collective's buffer per GPU, g ranks, B = bytes/s per GPU per direction at that level,
a0, a1, eta from the fit):
* ring: latency a0 + a1 (g - 1); bytes sent per GPU 2 (g - 1)/g S (all-reduce) or (g - 1)/g S (others)
  (nccl-tests doc/PERFORMANCE.md bus-bandwidth factors).
* tree (all-reduce): latency a0 + 2 ceil(log2 g) a1/2, bytes as ring (Jeaugey 2019: double binary trees have
  "logarithmic latency" and are "as optimal as rings in terms of data sent/received").
* switch (in-network reduction, all-reduce on a level whose switch reduces): latency a0 + a1, bytes S per GPU each
  way (Ishii and Wells, Hot Chips 34, slide 10: "N+1 send, N+1 receive" against the ring's "2N").
a1/2 is one ring step: a ring all-reduce over g ranks has 2 (g - 1) steps and the fit charges a1 per peer.

Lanes stay on: a serial link sends idle symbols at line rate to keep its receiver locked, so every installed lane burns
idle_fraction x rate x pJ/bit for the whole step (``lanes_idle_j``, its own line). It covers what the other lines leave
out, and only that: the chips' own copper lanes (a switch's and a NIC's typical power already hold theirs), and the optical
engines of optical hops (both typical powers are with passive cables). Bits that moved are charged as ``link_j`` and
subtracted here. The A100 board adds nothing: its measured idle power has its links up.

``port_fraction`` sizes the scale-up port: the share of the topology's full allotment each chip installs. Bandwidth scales
with it; ports round up to whole ones, and lanes and switches follow the ports.

Pipeline parallelism sends one buffer per stage boundary: every residual vector the model carries across it. The
stages are laid out in order, so with D scale-up domains D - 1 of the N hops leave their domain through the scale-out
network and are charged there. The activation format of the one-chip run sets the width of every buffer (``--precision
activations=...``), not the dtype of the checkpoint.

A level's ``seconds`` is its own busy time. Where two levels carry one collective at once (all-to-all over several
domains) the faster one's time is hidden under the slower one's: ``overlapped_s``, left out of ``comm_s``.

Scaling efficiency is network-only: the one-chip step is split ideally over the chips that share it (TP) or kept
whole per chip (EP, PP, DP with the per-chip batch fixed), and the efficiency is achieved tokens/s over N times
the one-chip tokens/s. What the ideal split leaves out (replicated KV heads under TP, the expert reads EP saves)
is listed in each result's ``assumptions``.

Training (``phase`` train, train_fwd, train_bwd): the backward pass repeats the forward pass's collectives, on the
gradients of the same activations. Data parallelism then sums the gradients of every parameter over the chips, expert
parallelism those outside the experts. A pipeline fills and drains once per optimizer step (``bubble_s``).

A model too large for one chip: the one-chip step is that of the same chip with enough memory, and a chip count is
refused unless every chip holds its share (``memory_per_chip``).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from operator import index
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from vlsr._resources import resource_path
from vlsr import accuracy
from vlsr.accuracy import choice
from vlsr.roofline import PHASES, TRAINING_PHASES

ROOT = resource_path()          # the source checkout, or vlsr/_data in an installed wheel
COMPONENTS = ROOT / "data" / "rack" / "components.yaml"
BITS_PER_BYTE = 8
US = 1e-6
PJ = 1e-12
TOPOLOGIES = ("nv4_a100", "dgx_h100_nvswitch", "nvl72")
STRATEGIES = ("tp", "ep", "pp", "dp")
RANK_SPLITS = ("ep_tp", "pp_ep_tp")          # priced by vlsr.split_step, one simulated rank per kind of chip
ALGORITHMS = ("ring", "tree", "switch", "auto")
EXTRAPOLATED = "extrapolated (measured up to {} peers)"
COLLECTIVES = ("all_reduce", "reduce_scatter", "all_gather", "all_to_all")


@lru_cache(maxsize=None)
def components() -> Dict[str, Any]:
    return yaml.safe_load(COMPONENTS.read_text())


@lru_cache(maxsize=None)
def measured_terms() -> Dict[str, Dict[str, Any]]:
    """The NV4 board's fitted collective terms, read from the system YAML (never retyped)."""
    path = ROOT / components()["domains"]["nv4_a100"]["system"]
    system = yaml.safe_load(path.read_text())["system"]["interconnect"]
    pair = _rate(system["link_bandwidth"]) * system["links_per_pair"]
    return {"terms": system["collective_terms"], "pair_bytes_per_s": pair, "source": str(path.relative_to(ROOT))}


def _rate(text: str) -> float:
    number, unit = text[:-4], text[-4:]
    assert unit == "GB/s", text
    return float(number) * 1e9


def switch_power_w(name: str) -> Tuple[float, str]:
    """A switch's typical power and how it was obtained."""
    sw = components()["switches"][name]
    if sw.get("typical_power_w") is not None:
        return float(sw["typical_power_w"]), f"{name}: datasheet typical power"
    basis = sw["power_assumption"]
    ref = components()["switches"][basis["scale_from"]]
    power = ref["typical_power_w"] * sw["lanes"] / ref["lanes"]
    return power, f"{name}: ASSUMPTION {basis['basis']} = {power:.0f} W"


def copper_pj_per_bit(lane_gbps: Optional[int] = None) -> float:
    """Energy of a bit on copper at the assumed 15 dB; with accuracy: {copper_loss: by_length}, for a cabled rack's lanes at ``lane_gbps``, at its cable's own loss."""
    from vlsr.serdes_links import predict
    return predict(copper_loss_db(lane_gbps))


def copper_loss_db(lane_gbps: Optional[int] = None) -> float:
    media = components()["media"]
    if lane_gbps is None or not choice("copper_loss"):
        return float(media["copper_channel_loss_db"]["value"])
    from vlsr.arch_scale import medium
    run = media["in_rack_copper"]
    return medium(int(lane_gbps), float(run["metres"]), float(run["hosts_db"]))["loss_db"]


def optical_terms() -> Dict[str, float]:
    """Optical link energy per bit by term: measured engine (mean of the sourced transceivers, laser not stated), the
    laser and ring heater those rows leave out (vlsr.optical_link), and the host-to-engine XSR links (two per
    optical link: one at each end)."""
    from vlsr.optical_link import link
    from vlsr.serdes_links import energy_pj_per_bit, load_rows
    media = components()["media"]
    rows = {row["id"]: row for row in load_rows()}
    engine = sum(energy_pj_per_bit(rows[i]) for i in media["optical_rows"]) / len(media["optical_rows"])
    lh = media["optical_laser_and_heater"]
    parts = link(float(lh["rate_gbps"]), lh["modulator"], lh["laser"])["parts_pj_per_bit"]
    hops = int(media["optical_host_links_per_link"]) * energy_pj_per_bit(rows[media["optical_host_link_row"]])
    return {"engine": engine, "laser": parts["laser"], "heater": parts.get("ring_heater", 0.0), "host_links": hops}


def optical_pj_per_bit() -> float:
    return sum(optical_terms().values())


def copper_reach_m() -> Tuple[float, float]:
    """Passive copper reach (m) and its short end, read from the COM result file the components file names."""
    r = components()["media"]["copper_reach_m"]
    d = json.loads((ROOT / r["file"]).read_text())["reach_m"]
    return float(d[r["key"]]), float(d[r["range_key"]])


@dataclass
class Level:
    name: str
    gpus: int                          # group size at this level
    bytes_per_s: float                 # per GPU per direction (direct: per pair bundle)
    direct: bool                       # fully connected bundles (injection grows with peers) vs switched
    reduces: bool                      # its switch can reduce in the network
    link_pj_per_bit: float             # energy per payload bit crossing this level (all link traversals)
    label: str                         # calibrated | model-only
    switches: int = 0
    switch_w: float = 0.0
    ports_used: int = 0                # switch ports the GPUs and uplinks occupy (pro-rata switch power)
    radix: int = 0
    nics: int = 0
    nic_w: float = 0.0
    idle_bits_per_s: float = 0.0       # line rate of the installed lanes no other line holds, summed over the level
    idle_pj_per_bit: float = 0.0
    notes: List[str] = field(default_factory=list)

    def lanes_idle_w(self, moved_bits_per_s: float) -> float:
        """Power of the lanes that stay on, beyond the bits already charged as link energy."""
        fraction = float(components()["media"]["lane_idle_fraction"]["value"])
        return max(0.0, self.idle_bits_per_s - moved_bits_per_s) * fraction * self.idle_pj_per_bit * PJ

    def injection(self, g: int) -> float:
        return self.bytes_per_s * (g - 1) if self.direct else self.bytes_per_s


@dataclass
class TorusLevel(Level):
    """Chips wired to their neighbours (vlsr.torus). ``switches`` counts one block of optical circuit switches where there are any."""
    dims: Tuple[int, ...] = ()
    wrap: bool = True
    link_bytes_per_s: float = 0.0          # one link, one direction
    hop_s: float = 0.0


def scaleup_level(topology: str, gpus: int, port_fraction: float = 1.0) -> Level:
    if not 0 < port_fraction <= 1:
        raise ValueError(f"port_fraction: a share of the full port, above 0 and at most 1 (got {port_fraction:g})")
    comps = components()
    dom = comps["domains"][topology]
    if choice("switch_chips") and "published_switches" in dom:
        dom = {**dom, **dom["published_switches"]}
    copper = copper_pj_per_bit()
    if dom["kind"] == "direct_measured":
        if gpus > dom["max_gpus"]:
            raise ValueError(f"{topology}: holds at most {dom['max_gpus']} GPUs in its scale-up domain")
        if port_fraction != 1:
            raise ValueError(f"{topology}: a measured board, its ports cannot be resized")
        m = measured_terms()
        return Level(topology, gpus, m["pair_bytes_per_s"], True, False, copper, "calibrated",
                     notes=[f"collective terms fitted on nccl-tests ({m['source']})",
                            f"link energy: copper fit at {comps['media']['copper_channel_loss_db']['value']} dB "
                            "(assumed loss), one traversal per byte",
                            "always-on lanes: in the chip's measured idle power"])
    sw = comps["switches"][dom["switch"]]
    full_dir = dom["per_gpu_full_duplex_bytes_per_s"] / 2
    per_dir = full_dir * port_fraction
    size = min(gpus, dom["gpus"])
    port_dir = sw["full_duplex_bytes_per_s"] / sw["radix"] / 2
    ports = math.ceil(per_dir / port_dir)
    if dom.get("switches"):
        switches = math.ceil(dom["switches"] * size / dom["gpus"] * ports / math.ceil(full_dir / port_dir))
        how = f"{dom['switches']} switches per {dom['gpus']} GPUs (sourced)"
    else:
        switches = math.ceil(size * ports / sw["radix"])
        how = f"ASSUMPTION {dom['switch_assumption']} -> {switches}"
    if topology == "nvl72":                                       # cabled; the eight-GPU board's traces have no stated length
        copper = copper_pj_per_bit(sw["lane_gbps"])
    power, power_how = switch_power_w(dom["switch"])
    lanes = ports * sw["lanes"] // sw["radix"]
    sized = [] if port_fraction == 1 else [f"scale-up port: {port_fraction:g} of the full allotment, {ports} ports per GPU"]
    return Level(topology, size, per_dir, False, bool(sw["in_network_reduction"]), 2 * copper, "model-only",
                 switches=switches, switch_w=power, radix=sw["radix"],
                 ports_used=size * ports,
                 idle_bits_per_s=size * lanes * sw["lane_gbps"] * 1e9, idle_pj_per_bit=copper,
                 notes=sized + [how, power_how, f"always-on lanes: {lanes} per GPU per direction at {sw['lane_gbps']} Gb/s, "
                        "the chips' side", "latency terms transferred from the NV4 fit",
                        "link energy: copper fit, two traversals per byte (GPU-switch, switch-GPU)"]
                 + ([f"copper at {copper_loss_db(sw['lane_gbps']):.1f} dB: {comps['media']['in_rack_copper']['metres']:g} m of cable at {sw['lane_gbps']} Gb/s"]
                    if choice("copper_loss") and topology == "nvl72" else []))


def scaleout_level(domains: int, domain_size: int) -> Level:
    comps = components()
    so = comps["scale_out"]
    sw = comps["switches"][so["switch"]]
    nic = comps["nics"][so["nic"]]
    gpus = domains * domain_size
    nics = gpus * so["nics_per_gpu"]
    over = float(so["oversubscription"])
    radix = sw["radix"]
    media = comps["media"]
    reach = copper_reach_m()[0]
    copper, optical = copper_pj_per_bit(), optical_pj_per_bit()
    hop = copper if media["scale_out_link_length_m"]["gpu_to_leaf"] <= reach else optical
    cables = nics if hop == optical else 0                  # optical cables, two directions each
    if nics <= radix:
        switches, energy, shape, ports = 1, 2 * hop, "one switch", nics
    else:
        down = int(radix * over / (1 + over))
        leaves = math.ceil(nics / down)
        spines = math.ceil(leaves * (radix - down) / radix)
        spine_hop = copper if media["scale_out_link_length_m"]["leaf_to_spine"] <= reach else optical
        switches, energy = leaves + spines, 2 * hop + 2 * spine_hop
        ports = nics + 2 * leaves * (radix - down)
        cables += leaves * (radix - down) if spine_hop == optical else 0
        shape = f"{leaves} leaves + {spines} spines (oversubscription {over:g}:1)"
    per_dir = nic["gbps"] * 1e9 / BITS_PER_BYTE / (over if nics > radix else 1.0)
    return Level("scale_out", domains, per_dir, False, bool(sw["in_network_reduction"]), energy, "model-only",
                 switches=switches, switch_w=float(sw["typical_power_w"]), radix=radix, ports_used=ports, nics=nics, nic_w=float(nic["typical_power_w"]),
                 idle_bits_per_s=cables * 2 * nic["gbps"] * 1e9, idle_pj_per_bit=optical,
                 notes=[shape, f"{nics} x {so['nic']} at {nic['typical_power_w']} W", "latency terms transferred from the NV4 fit",
                        f"links: copper fit within {reach:.2f} m (COM reach, data/serdes/reach_crossover.json), optics beyond "
                              f"({optical:.2f} pJ/b: engine + laser + heater + two host links)"])


def _chip_count(gpus: Any) -> int:
    """A chip count: a whole number from 1 up (a bool, a fraction, zero or a negative count is no rack)."""
    try:
        count = 0 if isinstance(gpus, bool) else index(gpus)
    except TypeError:
        count = 0
    if count < 1:
        raise ValueError(f"gpus: a whole number of chips, 1 or more (got {gpus!r})")
    return count


def levels(topology: str, gpus: int, port_fraction: float = 1.0) -> List[Level]:
    gpus = _chip_count(gpus)
    from vlsr import torus
    if (ring := torus.level(topology, gpus, port_fraction)) is not None:         # opt-in: torus2d, torus3d, mesh2d, mesh3d
        return [ring]
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology: one of {', '.join(TOPOLOGIES)}")
    if topology == "nv4_a100":
        return [scaleup_level(topology, gpus, port_fraction)]
    size = components()["domains"][topology]["gpus"]
    up = scaleup_level(topology, gpus, port_fraction)
    if gpus == 1:      # one chip installs no network
        return [replace(up, switches=0, ports_used=0, idle_bits_per_s=0.0, notes=up.notes + ["one chip: no switches installed"])]
    if gpus <= size:
        return [up]
    if gpus % size:
        raise ValueError(f"{gpus} GPUs: a multiple of the {size}-GPU domain")
    domains = gpus // size
    up = replace(up, switches=up.switches * domains, ports_used=up.ports_used * domains,
                 idle_bits_per_s=up.idle_bits_per_s * domains,
                 notes=up.notes + [f"{domains} domains"])
    return [up, scaleout_level(domains, size)]


def _terms(kind: str, level: Optional["Level"] = None) -> Tuple[float, float, float]:
    t = measured_terms()["terms"][kind]
    a0, a1, eta = float(t["latency_us"]) * US, float(t["latency_per_peer_us"]) * US, float(t["bandwidth_efficiency"])
    if level is not None and level.name == "nvl72" and choice("nvlink5_latency"):
        first, each = nvlink5_terms()
        ring = measured_terms()["terms"]["all_reduce"]
        a0, a1 = a0 * first / float(ring["latency_us"]), a1 * each / float(ring["latency_per_peer_us"])
    return a0, a1, eta


@lru_cache(maxsize=None)
def nvlink5_terms() -> Tuple[float, float]:
    """(us, us per peer) of a ring all-reduce on NVLink 5, from two measurements: the smallest message at the fewest and the most GPUs
    of Shen et al.'s Fig. 11 (GB200 NVL72). Every other point is left to score it (tests/test_engine_fixes.py)."""
    data = json.loads((ROOT / "data" / "rack" / "gb200_allreduce.json").read_text())
    size, ring = data["bytes"][0], data["all_reduce_us"]["ring"]
    groups = sorted(map(int, ring))
    eta = float(measured_terms()["terms"]["all_reduce"]["bandwidth_efficiency"])
    points = [(g - 1, ring[str(g)][0] - 2 * (g - 1) / g * size / (eta * 900e9) / US) for g in (groups[0], groups[-1])]
    each = (points[1][1] - points[0][1]) / (points[1][0] - points[0][0])
    return points[0][1] - each * points[0][0], each


def measured_peers() -> int:
    """The most peers the fitted latency terms were measured at (the NV4 board: 4 GPUs, 3 peers)."""
    return int(components()["domains"]["nv4_a100"]["max_gpus"]) - 1


def _label(level: Level, g: int, grows: bool) -> str:
    """calibrated / model-only, and extrapolated where the latency term grows with more peers than were measured."""
    if grows and g - 1 > measured_peers():
        return f"{level.label}, " + EXTRAPOLATED.format(measured_peers())
    return level.label


def flat(kind: str, size: float, g: int, level: Level, algorithm: str = "ring") -> Dict[str, Any]:
    """One collective over g ranks of one level: seconds, bytes each GPU sends, and its terms.

    switch: the level's switch reduces (Hot Chips 34 slide 10; NCCL NVLS: "third-generation NVSwitch systems
    (NVLink4) with Hopper and later"). All-reduce: each GPU sends S and receives S, latency a0 + a1 (one step up,
    one down). Reduce-scatter (in-switch sum) and all-gather (in-switch multicast): S at the GPU's port, one step,
    latency a0 + a1/2."""
    if kind != "p2p" and kind not in COLLECTIVES:
        raise ValueError(f"collective: one of {', '.join(COLLECTIVES)}, p2p (got {kind!r})")
    if algorithm not in ALGORITHMS[:-1]:
        raise ValueError(f"algorithm: one of {', '.join(ALGORITHMS)} (got {algorithm!r})")
    if isinstance(level, TorusLevel):
        if g not in (1, level.gpus) and kind != "p2p":
            raise ValueError(f"{level.name}: a collective over {g} of {level.gpus} chips has no shape of its own here")
        from vlsr import torus
        return torus.flat(kind, size, g, level)
    if g < 2:
        return {"seconds": 0.0, "latency_s": 0.0, "bandwidth_s": 0.0, "bytes_per_gpu": 0.0, "algorithm": algorithm,
                "label": level.label}
    a0, a1, eta = _terms("all_to_all" if kind == "p2p" else kind, level)
    grows = True
    if kind == "p2p":
        latency, sent, grows = a0 + a1, size, False
        rate = level.bytes_per_s
    else:
        factor = 2 * (g - 1) / g if kind == "all_reduce" else (g - 1) / g
        latency, sent = a0 + a1 * (g - 1), factor * size
        rate = level.injection(g)
        if algorithm == "tree" and kind == "all_reduce":
            latency = a0 + 2 * math.ceil(math.log2(g)) * a1 / 2
        elif algorithm == "switch" and kind != "all_to_all":
            if not level.reduces:
                raise ValueError(f"{level.name}: its switch does not reduce in the network")
            latency = a0 + (a1 if kind == "all_reduce" else a1 / 2)
            sent, grows = size, False
    bandwidth = sent / (eta * rate)
    return {"seconds": latency + bandwidth, "latency_s": latency, "bandwidth_s": bandwidth, "bytes_per_gpu": sent,
            "algorithm": algorithm if kind in ("all_reduce", "reduce_scatter", "all_gather") else "direct",
            "label": _label(level, g, grows)}


def _hierarchical(kind: str, size: float, gpus: int, lv: List[Level], algorithm: str) -> Dict[str, Dict[str, Any]]:
    up = lv[0]
    if len(lv) == 1:
        return {up.name: flat(kind, size, gpus, up, algorithm)}
    out = lv[1]
    d, m = up.gpus, out.gpus
    if kind == "all_to_all":
        a0, near, eta = _terms(kind, up)
        a1 = _terms(kind)[1]
        inside, across = size * (d - 1) / gpus, size * (gpus - d) / gpus
        t_in, t_out = inside / (eta * up.bytes_per_s), across / (eta * out.bytes_per_s)
        # The latency term grows per peer: each level holds its own peers' share. The two transfers run at once.
        lat_in, lat_out = a0 + near * (d - 1), a1 * (gpus - d)
        hidden, label = min(t_in, t_out), _label(up, gpus, True)
        return {up.name: {"seconds": lat_in + t_in, "latency_s": lat_in, "bandwidth_s": t_in,
                          "overlapped_s": hidden if t_in < t_out else 0.0,
                          "bytes_per_gpu": inside, "algorithm": "direct", "label": label},
                out.name: {"seconds": lat_out + t_out, "latency_s": lat_out, "bandwidth_s": t_out,
                           "overlapped_s": hidden if t_out <= t_in else 0.0,
                           "bytes_per_gpu": across, "algorithm": "direct", "label": label}}
    if kind == "p2p":
        # The mean hop of a pipeline laid out in order: m - 1 of its hops cross from one domain to the next.
        crossing = (m - 1) / gpus
        rows = {}
        for level, share in ((up, 1 - crossing), (out, crossing)):
            hop = flat(kind, size, 2, level)
            rows[level.name] = {**hop, **{key: hop[key] * share for key in
                                          ("seconds", "latency_s", "bandwidth_s", "bytes_per_gpu")}}
        return rows
    # Inside the domain: reduce-scatter and all-gather legs (in the switch where it reduces and switch is asked);
    # tree applies to the all-reduce across domains only.
    inner_algo = "switch" if algorithm == "switch" and up.reduces else "ring"
    inner = "reduce_scatter" if kind in ("all_reduce", "reduce_scatter") else "all_gather"
    legs = [flat(inner, size, d, up, inner_algo)]
    if kind == "all_reduce":
        legs.append(flat("all_gather", size, d, up, inner_algo))
    across = flat(kind, size / d, m, out, algorithm if (algorithm != "switch" or out.reduces) else "ring")
    inside = {key: sum(leg[key] for leg in legs) for key in ("seconds", "latency_s", "bandwidth_s", "bytes_per_gpu")}
    inside.update(algorithm=inner_algo, label=max((leg["label"] for leg in legs), key=len))
    return {up.name: inside, out.name: across}


def elapsed(rows: Dict[str, Dict[str, Any]]) -> float:
    """Time a collective adds to the step: every level's busy time less what runs under a slower level."""
    return sum(row["seconds"] - row.get("overlapped_s", 0.0) for row in rows.values())


def collective(kind: str, size: float, gpus: int, lv: List[Level], algorithm: str = "ring") -> Dict[str, Dict[str, Any]]:
    """A collective over all gpus of the rack, per level. Hierarchical for reductions and gathers (reduce-scatter
    in the domain, the reduced shard across domains, all-gather in the domain); all-to-all is flat with each GPU's
    traffic split between the domain and the scale-out by peer count.

    auto: the fastest of ring, tree and (where every switched level it uses reduces) switch. NCCL chooses its
    algorithm automatically "based on the node topology and architecture" (NCCL user guide, NCCL_ALGO); this is
    the model's stand-in for that choice, not NCCL's tuning model."""
    if algorithm not in ALGORITHMS:                # rejected here too: some levels fall back to a ring by design
        raise ValueError(f"algorithm: one of {', '.join(ALGORITHMS)} (got {algorithm!r})")
    if algorithm != "auto":
        return _hierarchical(kind, size, gpus, lv, algorithm)
    best = None
    for candidate in ("ring", "tree", "switch"):
        try:
            rows = _hierarchical(kind, size, gpus, lv, candidate)
        except ValueError:
            continue
        total = elapsed(rows)
        if best is None or total < best[0]:
            best = (total, rows)
    return best[1]


# ---------------------------------------------------------------- model traffic

DTYPE_FORMATS = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def model_name(config_path: str) -> str:
    """A config's model: its folder for a Hugging Face ``config.json``, else the file's own name."""
    path = Path(config_path)
    return path.resolve().parent.name if path.name == "config.json" else path.stem


def model_shape(config_path: str, activations: Optional[str] = None) -> Dict[str, Any]:
    """The config fields the traffic needs. ``activations`` is the format the network carries (vlsr.ir.FORMAT_BITS, block
    scales included); without it, the config's own dtype.

    The layers come from the parser the one-chip step uses, so a looped model counts every pass over a layer: ``schedule``
    is the stored layer each run uses, ``moe_runs`` how many of those runs have experts, and ``hop_vectors`` the hidden
    vectors per token a pipeline cut after each run sends (residual streams and saved block residuals)."""
    from vlsr.ir import FORMAT_BITS
    from workloads.builders import _attn_res_plan
    from workloads.hf import load_config
    cfg = json.loads(Path(config_path).read_text())
    text = cfg.get("text_config", cfg)
    dtype = text.get("dtype") or text.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype")
    fmt = activations or DTYPE_FORMATS.get(dtype if dtype is not None else "bfloat16")
    if fmt not in FORMAT_BITS:
        raise ValueError(f"activation format {fmt or dtype!r}: one of {', '.join(FORMAT_BITS)}")
    model = load_config(config_path)
    runs = [model.layers[layer] for layer, _ in model.schedule]
    moe = [run.mlp for run in runs if run.mlp is not None and run.mlp.kind == "moe"]
    saved = [entry["mlp"] for entry in _attn_res_plan(model)[:-1]] if model.attn_residual else [0] * len(runs)
    heads = int(text["num_attention_heads"])
    return {"hidden": int(text["hidden_size"]), "layers": int(text["num_hidden_layers"]),
            "schedule": tuple(layer for layer, _ in model.schedule), "moe_runs": len(moe),
            "hop_vectors": tuple(model.n_streams + int(count) for count in saved),
            "experts": min((int(mlp.n_experts) for mlp in moe), default=0),
            "top_k": max((int(mlp.top_k) for mlp in moe), default=0),
            "heads": heads, "kv_heads": int(text.get("num_key_value_heads") or heads),
            "bytes": FORMAT_BITS[fmt] / BITS_PER_BYTE, "format": fmt, "name": model_name(config_path),
            "config": str(config_path)}


def _schedule(shape: Dict[str, Any]) -> Tuple[int, ...]:
    """The stored layer of each layer run; a shape written by hand runs each layer once."""
    return tuple(shape.get("schedule") or range(shape["layers"]))


def _stage_cuts(runs: int, n: int) -> List[int]:
    """Where n pipeline stages start and end in the layer runs (workloads.builders cuts them the same way)."""
    return [round(i * runs / n) for i in range(n + 1)]


def _check_heads(shape: Dict[str, Any], n: int) -> None:
    """Refuse a TP width the attention heads do not split over (workloads.builders refuses the same splits). A shape
    without head counts is not checked."""
    heads, kv = shape.get("heads"), shape["kv_heads"]
    if heads and n > heads:
        raise ValueError(f"tp: {n} chips > {heads} attention heads")
    if heads and heads % n:
        raise ValueError(f"tp: {heads} attention heads cannot be split over {n} chips")
    if heads and kv % n and n % kv:
        raise ValueError(f"tp: {kv} key/value heads cannot be split over {n} chips")


PASSES = {"train": ("train_fwd", "train_bwd"), "train_fwd": ("train_fwd",), "train_bwd": ("train_bwd",)}


def traffic(shape: Dict[str, Any], strategy: str, n: int, tokens_per_chip: int, phase: str = "decode",
            training: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Collectives per step for one strategy: list of (kind, buffer bytes per GPU, count), rack tokens per step,
    the compute share of the one-chip step each chip runs, and the stated assumptions. A training phase also gives the
    pass of each collective (``op_phases``) and the pipeline's idle time as a share of its passes (``bubble``);
    ``training`` holds the gradient bytes (vlsr.roofline hooks.training)."""
    plan = _pass_traffic(shape, strategy, n, tokens_per_chip)
    if phase not in TRAINING_PHASES:
        return plan
    one_pass, notes = plan["ops"], plan["notes"]
    if strategy == "tp":
        # The vocabulary: the parallel embedding's sum going forward, the parallel head's input gradient coming back.
        one_pass = [(kind, size, count + 1) for kind, size, count in one_pass]
        notes.append("training: one more all-reduce per pass for the parallel vocabulary; the backward pass reduces the "
                     "gradients of the same activations")
    elif strategy == "ep":
        notes.append("training: the backward pass exchanges the gradients of the same activations")
    elif strategy == "pp":
        plan["bubble"] = (n - 1) / plan["microbatches"]
        notes[-1] = (f"{n} stages, {n} microbatches of {tokens_per_chip} tokens per optimizer step: the pipeline fills and "
                     "drains once per step; stages in order, so one hop per domain boundary crosses the scale-out network")
    elif strategy == "dp":
        notes[-1] = "data parallel training: every chip holds the whole model and runs its own sequences"
    ops = [(name, op) for name in PASSES[phase] for op in one_pass]
    reduced = {"dp": "gradient_bytes", "ep": "shared_gradient_bytes"}.get(strategy)
    if reduced and "train_bwd" in PASSES[phase] and n > 1:
        size = (training or {}).get(reduced)
        if not size:
            raise ValueError(f"{strategy}: the backward pass needs the bytes of the gradients the chips sum")
        ops.append(("train_bwd", ("all_reduce", size, 1)))
        notes.append(f"one all-reduce of {size / 1e9:.3g} GB of gradients per step"
                     + (" (the parameters outside the experts)" if strategy == "ep" else "")
                     + ", after the backward pass (no overlap with it)")
    if phase == "train" and strategy != "dp":
        notes.append("the optimizer takes the same share of the one-chip step as the passes"
                     + ("" if strategy == "tp" else " (upper bound: each chip updates only the parameters it holds)"))
    plan.update(ops=[op for _, op in ops], op_phases=[name for name, _ in ops])
    return plan


def _pass_traffic(shape: Dict[str, Any], strategy: str, n: int, tokens_per_chip: int) -> Dict[str, Any]:
    """The collectives of one pass over the layers: a decode or prefill step, or either pass of a training step."""
    h, runs, width = shape["hidden"], len(_schedule(shape)), shape["bytes"]
    act = tokens_per_chip * h * width
    notes = [f"network buffers in {shape['format']} ({width:g} bytes per activation)"] if shape.get("format") else []
    if runs != shape["layers"]:
        notes.append(f"looped model: {shape['layers']} stored layers, {runs} layer runs per step, each with its collectives")
    if strategy == "tp":
        _check_heads(shape, n)
        ops = [("all_reduce", act, 2 * runs)]
        notes.append("Megatron TP: one all-reduce after the token mixer and one after the MLP/MoE per layer")
        if shape["kv_heads"] < n:
            notes.append(f"KV heads ({shape['kv_heads']}) < TP ({n}): KV is replicated; the ideal compute split "
                         "overstates the saving")
        return {"ops": ops, "rack_tokens": tokens_per_chip, "share": 1.0 / n, "microbatches": 1, "notes": notes}
    if strategy == "ep":
        if not shape["experts"]:
            raise ValueError("ep: the model has no experts")
        if n > shape["experts"]:
            raise ValueError(f"ep: {n} chips > {shape['experts']} experts")
        size = tokens_per_chip * shape["top_k"] * h * width
        ops = [("all_to_all", size, 2 * shape.get("moe_runs", runs))]
        notes.append("EP with data-parallel attention: dispatch and combine all-to-all per MoE layer, uniform routing")
        notes.append("per-chip compute kept at the one-chip step (upper bound: each chip reads only its share of the "
                     "experts, which would make EP faster than this)")
        return {"ops": ops, "rack_tokens": tokens_per_chip * n, "share": 1.0, "microbatches": 1, "notes": notes}
    if strategy == "pp":
        if n > runs:
            raise ValueError(f"pp: {n} stages > {runs} layers")
        # The mean over the stage boundaries: a model with residual streams or saved block residuals sends them all.
        vectors = shape.get("hop_vectors") or (1,) * runs
        cuts = _stage_cuts(runs, n)[1:-1]
        sent = sum(vectors[cut - 1] for cut in cuts) / len(cuts) if cuts else 1
        if sent != 1:
            notes.append(f"each stage boundary sends {sent:.3g} hidden vectors per token (residual streams, saved block "
                         "residuals)")
        notes.append(f"{n} stages, {n} microbatches of {tokens_per_chip} tokens in flight; steady state, no bubble; "
                     "stages in order, so one hop per domain boundary crosses the scale-out network")
        return {"ops": [("p2p", act * sent, n)], "rack_tokens": tokens_per_chip * n, "share": 1.0, "microbatches": n,
                "notes": notes}
    if strategy == "dp":
        notes.append("data parallel serving: no per-token collective; every chip holds the whole model")
        return {"ops": [], "rack_tokens": tokens_per_chip * n, "share": 1.0, "microbatches": 1, "notes": notes}
    raise ValueError(f"strategy: one of {', '.join(STRATEGIES)}")


# ---------------------------------------------------------------- one chip from the simulator

STATIC_GROUPS = ("static (leakage, standby)", "clock (always on)")
# Part of every stored key; bump when the meaning of a stored field changes. 3: the model and chip are named by their
# contents, and the phase, training passes and enlarged memory are stored. 2: energy_j_per_step and static_w are one
# active chip's (no idle neighbours on its board), static_w is per step in prefill too, and activation_format is stored.
BASELINE_VERSION = 3


def _identity(ref: str) -> str:
    """A model or chip in a stored key: a file by its name and a hash of its contents (every Hugging Face config is named
    config.json), anything else (a preset, a Hub id) by the whole reference."""
    path = Path(str(ref)).expanduser()
    if not path.is_file():
        return str(ref)
    return f"{model_name(str(path))}@{hashlib.sha256(path.read_bytes()).hexdigest()[:16]}"


def baseline_of(report: Dict[str, Any]) -> Dict[str, Any]:
    """The one-chip step rack() splits, from a one-chip roofline report (vlsr.roofline)."""
    if report["chips"] > 1:
        raise ValueError(f"{report['chip']}: its workload already runs on {report['chips']} chips; give a one-chip design")
    from vlsr.format_notes import said
    s, background, hooks = report["summary"], report["background"]["energy_j"], report.get("hooks") or {}
    return {"chip": report["chip"], "feasible": True, "infeasible": None, "phase": report["phase"],
            "step_s": s["step_time_s"], "tokens_per_step": report["tokens_per_step"],
            "energy_j_per_step": s["step_energy_j"],
            "static_w": background / s["step_time_s"] if background is not None else None, "power_w": s["power_w"],
            "activation_format": (hooks.get("precision") or {}).get("activations"), "formats": said(hooks.get("precision")),
            "training": hooks.get("training"), "memory": hooks.get("memory")}


# ---------------------------------------------------------------- memory per chip

PARAMETER_CLASSES = ("weight", "embedding_table", "gradient", "master_weight", "optimizer_state")


def _graph(shape: Dict[str, Any], memory: Dict[str, Any], phase: str, batch: int, parallelism: Dict[str, int]):
    from vlsr.run import ModelSource, make_scenario
    from vlsr.roofline import OPTIMIZER
    source = ModelSource(shape["config"], build=memory["build"])
    return source.workload(make_scenario(phase, batch, memory["context"], None, parallelism,
                                         memory.get("optimizer", OPTIMIZER) if phase in TRAINING_PHASES else None))


def _at_the_peak(shape: Dict[str, Any], memory: Dict[str, Any]) -> Dict[str, float]:
    """``memory``'s bytes by class. A backward pass frees each saved activation after its last use, so its activations and their gradients count at the most that is alive at once
    (vlsr.training_step.held, on the whole step: a backward pass alone does not write what the forward pass saved), not all together as the one-chip run places them."""
    held = dict(memory["resident_bytes"])
    if held.get("activation") and memory["phase"] in ("train", "train_bwd"):
        from vlsr.training_step import held as alive
        held["activation"] = min(held["activation"], alive(_graph(shape, memory, "train", memory["batch"], {}).ops)["activation"])
    return held


def _tensor_bytes(shape: Dict[str, Any], memory: Dict[str, Any], batch: int, **parallelism: int) -> Dict[str, float]:
    """Bytes one chip's tensors take by class, from the simulator's own model graph."""
    graph = _graph(shape, memory, memory["phase"], batch, parallelism)
    out: Dict[str, float] = {}
    for tensor in graph.tensors().values():
        out[tensor.cls] = out.get(tensor.cls, 0.0) + tensor.bytes
    return out


def memory_per_chip(shape: Dict[str, Any], memory: Dict[str, Any], strategy: str, n: int) -> Dict[str, float]:
    """Bytes each of n chips holds of a model that does not fit on one, beside what the chip has. ``memory`` is the
    one-chip step's residency by tensor class (vlsr.roofline hooks.memory).

    tp: each class shrinks as it does in the simulator's graph of one rank (replicated activations and KV heads stay).
    ep: the parameters shrink so; each chip keeps its own requests. pp: the parameters of the longest stage; the caches
    and activations stay whole (n microbatches in flight, each 1/n of the layers). dp: everything on every chip."""
    held = _at_the_peak(shape, memory)
    share = dict.fromkeys(held, 1.0)
    if n > 1 and strategy in ("tp", "ep"):
        batch = memory["batch"]
        whole = _tensor_bytes(shape, memory, batch)
        rank = (_tensor_bytes(shape, memory, batch, tp=n) if strategy == "tp" else
                _tensor_bytes(shape, memory, batch * n, dp=n, ep=n))
        stored = ("weight", "embedding_table")
        if strategy == "ep":
            # One copy per parameter: the graph's gradients also hold the buffers of its reduction ring.
            weights = sum(rank.get(cls, 0.0) for cls in stored) / sum(whole.get(cls, 0.0) for cls in stored)
            share.update({cls: weights for cls in PARAMETER_CLASSES if cls in held})
        share.update({cls: rank[cls] / whole[cls] for cls in held if whole.get(cls) and cls in rank
                      and (strategy == "tp" or cls in stored)})
    elif strategy == "pp":
        # A looped layer is stored once on each stage that runs it.
        schedule = _schedule(shape)
        cuts = _stage_cuts(len(schedule), n)
        stage = max(len(set(schedule[a:b])) for a, b in zip(cuts, cuts[1:])) / len(set(schedule))
        share.update({cls: stage for cls in PARAMETER_CLASSES if cls in held})
    need = memory["reserved_bytes"] + sum(size * share[cls] for cls, size in held.items())
    return {"level": memory["level"], "needed_bytes": need, "capacity_bytes": memory["capacity_bytes"],
            "one_chip_bytes": memory["reserved_bytes"] + sum(held.values())}


def _refused(chip: Any, reason: Any) -> Dict[str, Any]:
    return {"chip": str(chip), "feasible": False, "infeasible": str(reason), "step_s": None}


def _training_baseline(model: str, chip: Any, point: Dict[str, Any]) -> Dict[str, Any]:
    from vlsr.roofline import _one_chip_report, enlarged_report, out_of_memory
    try:
        try:
            report = _one_chip_report(model, chip, **point)
        except ValueError as refused:
            if not out_of_memory(refused):
                raise
            report = enlarged_report(model, chip, refused, **point)
    except ValueError as refused:             # a refused design is an answer, as in api.run
        return _refused(chip, refused)
    return baseline_of(report)


def _serving_baseline(model: str, chip: Any, point: Dict[str, Any]) -> Dict[str, Any]:
    from vlsr.step_memo import remembered
    return remembered("baseline", model, chip, point, lambda: _simulate_serving_baseline(model, chip, point))


def _simulate_serving_baseline(model: str, chip: Any, point: Dict[str, Any]) -> Dict[str, Any]:
    from vlsr import api
    from vlsr.roofline import enlarged_report, out_of_memory
    batch, context, phase = point["batch"], point["context"], point["phase"]
    from vlsr.lookup_tables import on_chip_only
    with on_chip_only():                    # this module counts each chip's share of a model that does not fit
        card = api.run(model, chip, batch=batch, context=context, phase=phase, precision=point["precision"])
    if not card.feasible and out_of_memory(card.infeasible):
        try:
            report = enlarged_report(model, chip, ValueError(card.infeasible), **point)
        except ValueError as refused:
            return _refused(card.chip, refused)
        return baseline_of(report)
    result = card.result if isinstance(card.result, dict) else {}
    mapped = int((result.get("results") or {}).get("chips") or 1)
    if mapped > 1:
        raise ValueError(f"{chip}: its workload already runs on {mapped} chips; give a one-chip design")
    tokens = batch * (context if phase == "prefill" else 1)
    formats = result.get("precision") or (result.get("workload") or {}).get("precision") or {}
    return {"chip": card.chip, "feasible": card.feasible, "infeasible": card.infeasible, "phase": phase,
            "step_s": card.step_time_s, "tokens_per_step": tokens,
            "energy_j_per_step": ((sum(v for _, v in card.energy_split) or card.energy_j_per_token) * tokens
                                  if card.energy_j_per_token else None),
            "static_w": (sum(v for g, v in card.energy_split if g in STATIC_GROUPS) * tokens / card.step_time_s
                         if card.energy_split and card.step_time_s else None),
            "power_w": card.power_w, "activation_format": formats.get("activations"), "formats": card.formats,
            "recorded_mapper": result.get("contraction_mapper")}


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one step: a reader sees the old file or the new one, never a part of either.
    A symbolic link keeps pointing at its target, and a device such as /dev/stdout is written directly."""
    path = Path(path)
    if path.parent in (Path("/dev"), Path("/dev/fd")) or (path.exists() and not path.is_file()):
        path.write_text(text, encoding="utf-8")
        return
    path = Path(os.path.realpath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    # A plain open, not tempfile: the result keeps the permissions the umask gives.
    part = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        part.write_text(text, encoding="utf-8")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


@contextmanager
def _sole_writer(folder: Path):
    """Hold the folder's advisory lock, so that two processes adding entries to one store keep both. Where the system
    has no such lock the write is still atomic, and the entry of one of two simultaneous writers may be lost."""
    try:
        import fcntl
        handle = os.open(folder, os.O_RDONLY)
    except (ImportError, OSError):
        yield
        return
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError:         # a network file system without locks
            pass
        yield
    finally:
        os.close(handle)


def _read_store(cache: Path) -> Dict[str, Any]:
    try:
        store = json.loads(cache.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"cache {cache}: not valid JSON: {error}") from error
    if not isinstance(store, dict):
        raise ValueError(f"cache {cache}: expected a JSON object of stored one-chip results")
    return store


def cache_disabled() -> bool:
    """Whether VLSR_NO_CACHE asks for a run that neither reads nor writes stored results."""
    return os.environ.get("VLSR_NO_CACHE", "").strip().lower() not in ("", "0", "false", "no")


def chip_baseline(model: str, chip: str, *, batch: int, context: int, phase: str,
                  cache: Optional[Path] = None, mapper: Optional[str] = None,
                  precision: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """One chip's step from the full simulator: seconds, joules, static watts, feasibility and the activation format it
    ran in. The energy is the chip's own: a preset's board may install more GPUs, and rack() counts chips itself. Stored results are keyed
    by the contraction mapper that produced them (the default, the pinned AccelForge, unless ``mapper`` names one).
    VLSR_NO_CACHE=1 ignores ``cache``.

    A model that does not fit is run on the same chip with enough memory; ``memory`` then says what it holds and what the
    chip has, and rack() refuses the chip counts whose shares do not fit."""
    from vlsr.design import default_contraction_mapper
    stated = mapper
    if mapper is None:
        mapper = default_contraction_mapper()
    from vlsr.engine_behaviour import tag as _behaviour_tag
    # keyed by the engine behaviour too (vlsr.engine_behaviour): an entry made before a default changed misses
    key = f"{_identity(chip)}|{_identity(model)}|{phase}|b{batch}|c{context}|{mapper}{_behaviour_tag()}-b{BASELINE_VERSION}"
    if precision:
        key += "|" + ",".join(f"{k}={v}" for k, v in sorted(precision.items()))
    if cache_disabled():
        cache = None
    store = {}
    if cache and cache.is_file():
        store = _read_store(cache)
        if key in store:
            return store[key]
    target: Any = chip
    if stated is not None and stated != default_contraction_mapper():
        # A named non-default mapper: the chip spec's own options.mapper (chip specs only; relative file bases would
        # not resolve from a mapping, so those are refused).
        from vlsr.spec import load_yaml
        spec = dict(load_yaml(Path(chip)))
        if str(spec.get("base", "")).startswith("file:"):
            raise ValueError(f"{chip}: a non-default mapper needs a chip spec without a file: base")
        spec["options"] = {**(spec.get("options") or {}), "mapper": stated}
        target = spec
    point = dict(phase=phase, batch=batch, context=context, build=None, options=None, precision=precision)
    if phase in TRAINING_PHASES:
        row = _training_baseline(model, target, point)
    else:
        row = _serving_baseline(model, target, point)
    row["mapper"] = mapper
    if cache:
        # Re-read before writing: the run takes minutes and other writers may have added entries meanwhile.
        cache.parent.mkdir(parents=True, exist_ok=True)
        with _sole_writer(cache.parent):
            store = _read_store(cache) if cache.is_file() else {}
            store[key] = row
            write_atomic(cache, json.dumps(store, indent=1, sort_keys=True))
    return row


# ---------------------------------------------------------------- the rack

def rack(shape: Dict[str, Any], one: Dict[str, Any], gpus: int, topology: str, strategy: str,
         algorithm: str = "ring", port_fraction: float = 1.0) -> Dict[str, Any]:
    """Per-level time and energy of one step on N chips, scaling efficiency, rack power, J/token, tok/s per MW."""
    lv = levels(topology, gpus, port_fraction)
    per_chip_tokens = one["tokens_per_step"]
    phase, training = one.get("phase") or "decode", one.get("training") or {}
    plan = traffic(shape, strategy, gpus, per_chip_tokens, phase, training)
    held = memory_per_chip(shape, one["memory"], strategy, gpus) if one.get("memory") else None
    if held and held["needed_bytes"] > held["capacity_bytes"]:
        raise ValueError(f"{strategy} on {gpus} chip{'s' if gpus > 1 else ''}: each chip needs "
                         f"{held['needed_bytes'] / 1e9:,.1f} GB of {held['level']} and has "
                         f"{held['capacity_bytes'] / 1e9:,.1f} GB")
    passes = {name: {"compute_s": row["time_s"] * plan["share"], "comm_s": 0.0}
              for name, row in (training.get("passes") or {}).items()}
    t_compute = one["step_s"] * plan["share"]
    # The optimizer runs after the pipeline has drained, on every stage at once.
    t_bubble = plan.get("bubble", 0.0) * (t_compute - passes.get("optimizer", {"compute_s": 0.0})["compute_s"])
    per_level = {level.name: {"seconds": 0.0, "latency_s": 0.0, "bandwidth_s": 0.0, "overlapped_s": 0.0,
                              "bytes_per_gpu": 0.0, "label": level.label, "algorithm": None} for level in lv}
    for i, (kind, size, count) in enumerate(plan["ops"]):
        if gpus < 2:
            break
        rows = collective(kind, size, gpus, lv, algorithm)
        if plan.get("op_phases"):
            passes.setdefault(plan["op_phases"][i], {"compute_s": 0.0, "comm_s": 0.0})["comm_s"] += elapsed(rows) * count
        for name, row in rows.items():
            for key in ("seconds", "latency_s", "bandwidth_s", "overlapped_s", "bytes_per_gpu"):
                per_level[name][key] += row.get(key, 0.0) * count
            per_level[name]["label"], per_level[name]["algorithm"] = row["label"], row["algorithm"]
    t_comm = elapsed(per_level)
    step = t_compute + t_comm + t_bubble
    rack_tokens = plan["rack_tokens"]
    tok_s = rack_tokens / step
    efficiency = tok_s / (gpus * per_chip_tokens / one["step_s"])
    energy, power_terms = {}, {}
    if one.get("energy_j_per_step") is not None:
        energy["chips_compute_j"] = gpus * one["energy_j_per_step"] * plan["share"]
        energy["chips_waiting_j"] = gpus * (one["static_w"] or 0.0) * (t_comm + t_bubble)
    for level in lv:
        bits = per_level[level.name]["bytes_per_gpu"] * gpus * BITS_PER_BYTE
        per_level[level.name]["link_j"] = bits * level.link_pj_per_bit * PJ
        per_level[level.name]["switch_j"] = level.switches * level.switch_w * step
        # Pro-rata: the share of the switch power of the ports this rack occupies (ports used / radix).
        per_level[level.name]["switch_j_pro_rata"] = (level.switch_w * level.ports_used / level.radix * step
                                                       if level.radix else 0.0)
        per_level[level.name]["nic_j"] = level.nics * level.nic_w * step
        # moved bits over the same lanes: each sent bit leaves one chip's lanes and enters another's (one transmitter
        # and one receiver, together one pJ/bit); on optical cables it crosses every hop the link energy counts
        hops = 1 if level.name != "scale_out" or not level.idle_pj_per_bit else level.link_pj_per_bit / level.idle_pj_per_bit
        per_level[level.name]["lanes_idle_j"] = level.lanes_idle_w(bits * hops / step) * step
        for key in ("link_j", "lanes_idle_j", "switch_j", "nic_j"):
            energy[f"{level.name}_{key}"] = per_level[level.name][key]
        power_terms[level.name] = {"switches": level.switches, "switch_w": level.switch_w, "nics": level.nics,
                                   "nic_w": level.nic_w, "notes": level.notes}
    complete = "chips_compute_j" in energy
    total = sum(energy.values())
    rack_w = total / step if complete else None
    pro_rata = total + sum(row["switch_j_pro_rata"] - row["switch_j"] for row in per_level.values())
    notes = plan["notes"] + ["compute split ideally (network-only efficiency)"]
    if held and held["one_chip_bytes"] <= held["capacity_bytes"]:
        notes.append(f"each chip holds {held['needed_bytes'] / 1e9:,.1f} of {held['capacity_bytes'] / 1e9:,.1f} GB of {held['level']} at the peak of the step; the one-chip run places "
                     "all activations and all their gradients at once and does not fit, so the step behind the split is that of the same chip with enough memory")
    elif held:
        notes.append(f"the model needs {held['one_chip_bytes'] / 1e9:,.1f} GB and one chip has "
                     f"{held['capacity_bytes'] / 1e9:,.1f} GB of {held['level']}: the one-chip step behind the split and the "
                     f"efficiency is that of the same chip with enough memory; each of the {gpus} chips holds "
                     f"{held['needed_bytes'] / 1e9:,.1f} GB")
    return {"model": shape["name"], "chip": one["chip"], "phase": phase, "gpus": gpus, "topology": topology, "strategy": strategy,
            "algorithm": algorithm, "port_fraction": port_fraction, "rack_tokens_per_step": rack_tokens, "compute_s": t_compute, "comm_s": t_comm,
            "bubble_s": t_bubble, "phases": passes or None, "memory_per_chip": held, "step_s": step, "tokens_per_s": tok_s, "scaling_efficiency": efficiency, "levels": per_level,
            "network": power_terms, "energy_j_per_step": energy if complete else None,
            "rack_power_w": rack_w, "j_per_token": total / rack_tokens if complete else None,
            "tokens_per_s_per_mw": tok_s / (rack_w / 1e6) if complete else None,
            "switch_power_pro_rata": {"rack_power_w": pro_rata / step if complete else None,
                                      "j_per_token": pro_rata / rack_tokens if complete else None,
                                      "tokens_per_s_per_mw": tok_s / (pro_rata / step / 1e6) if complete else None},
            "assumptions": notes}


def _too_many(topology: str) -> str:
    """Why ``topology_for`` gave None, with the counts that work."""
    domain = components()["domains"][topology]
    room = f"at most {domain['max_gpus']} chips" if topology == "nv4_a100" else f"up to {domain['gpus']} chips, or whole groups of {domain['gpus']}"
    return f"topology does not hold N: {topology} takes {room}"


def topology_for(n: int, topology: str) -> Optional[str]:
    """The topology a point runs on, or None where it does not exist (nv4 beyond 4 GPUs)."""
    if topology == "nv4_a100" and n > components()["domains"]["nv4_a100"]["max_gpus"]:
        return None
    if topology in TOPOLOGIES and topology != "nv4_a100" and n > 1:
        size = components()["domains"][topology]["gpus"]
        if n > size and n % size:
            return None
    return topology


# ---------------------------------------------------------------- sweep and command line

SWEEP_GPUS = (1, 2, 4, 8, 16, 32, 72)


def sweep(model: str, chip: str, *, topology: str, strategy: str, algorithm: str = "ring", batch: int = 16,
          context: int = 4096, phase: str = "decode", gpus=SWEEP_GPUS, cache: Optional[Path] = None,
          mapper: Optional[str] = None, port_fraction: float = 1.0,
          precision: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    if gpus and all(topology_for(n, topology) is None for n in gpus):          # said before the chip is simulated, which takes minutes
        return [{"gpus": n, "topology": topology, "strategy": strategy, "skipped": _too_many(topology)} for n in gpus]
    one = chip_baseline(model, chip, batch=batch, context=context, phase=phase, cache=cache, mapper=mapper,
                        precision=precision)
    if not one["feasible"]:
        return [{"gpus": n, "topology": topology, "strategy": strategy,
                 "skipped": f"one-chip baseline infeasible: {one['infeasible']}"} for n in gpus]
    shape = model_shape(model, one.get("activation_format"))
    with accuracy.network(chip):
        rows = _sweep_rows(shape, one, gpus, topology, strategy, algorithm, port_fraction)
    return [{**row, "formats": one["formats"]} if one.get("formats") and "skipped" not in row else row for row in rows]


def _sweep_rows(shape, one, gpus, topology, strategy, algorithm, port_fraction) -> List[Dict[str, Any]]:
    rows = []
    for n in gpus:
        where = topology_for(n, topology)
        if where is None:
            rows.append({"gpus": n, "topology": topology, "strategy": strategy, "skipped": _too_many(topology)})
            continue
        try:
            rows.append(rack(shape, one, n, where, strategy, algorithm, port_fraction))
        except ValueError as error:
            rows.append({"gpus": n, "topology": topology, "strategy": strategy, "skipped": str(error)})
    return rows


def _fmt(row: Dict[str, Any]) -> str:
    if "skipped" in row:
        return f"  N={row['gpus']:>3}  ({row['skipped']})"
    levels_text = "  ".join(f"{name} {v['seconds'] * 1e3:.3f} ms [{v['label']}]" for name, v in row["levels"].items())
    energy = (f"  {row['rack_power_w'] / 1e3:8.2f} kW  {row['j_per_token']:.4g} J/tok  "
              f"{row['tokens_per_s_per_mw']:,.0f} tok/s/MW" if row["j_per_token"] is not None else "  (no chip energy)")
    bubble = f", pipeline fill and drain {row['bubble_s'] * 1e3:.3f}" if row["bubble_s"] else ""
    passes = ("\n         " + "  ".join(f"{name} {v['compute_s'] * 1e3:.3f} + {v['comm_s'] * 1e3:.3f} ms"
                                        for name, v in row["phases"].items()) if row["phases"] else "")
    return (f"  N={row['gpus']:>3}  step {row['step_s'] * 1e3:8.3f} ms (compute {row['compute_s'] * 1e3:.3f}, comm "
            f"{row['comm_s'] * 1e3:.3f}{bubble})  {row['tokens_per_s']:,.1f} tok/s  eff {row['scaling_efficiency']:.1%}"
            f"{energy}\n         {levels_text}{passes}")


def _topology(name: str) -> str:
    from vlsr import torus
    if name not in TOPOLOGIES and torus.parse(name) is None:
        raise ValueError(name)
    return name


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="vlsr rack", description="a model on N chips: per-level collective time "
                                "and energy, scaling efficiency, rack power, J/token, tok/s per MW",
                                epilog="Exit codes: 0 ok, 2 invalid input, 3 physically infeasible (no chip count has "
                                "an answer), 1 an unexpected failure.")
    p.add_argument("model", help="config.json path or bundled model name (such as qwen3_8b)")
    p.add_argument("chip", help="chip spec YAML or hardware preset name")
    p.add_argument("--gpus", default=",".join(map(str, SWEEP_GPUS)), help="comma list of chip counts (default %(default)s)")
    p.add_argument("--topology", default="dgx_h100_nvswitch", type=_topology,
                   help=f"network between the chips: {', '.join(TOPOLOGIES)}, or a torus such as torus2d:8x8, torus3d:4x4x4+ocs or "
                        "torus2d:16x16@v5e (vlsr/torus.py; default %(default)s)")
    p.add_argument("--strategy", default="tp", choices=STRATEGIES + RANK_SPLITS,
                   help="how the step is split: tensor, expert, pipeline or data parallel (default %(default)s); ep_tp: experts over all chips "
                        "and the dense parts by tensor over groups; pp_ep_tp: pipeline stages of such chips")
    p.add_argument("--group", type=int, default=8, help="ep_tp, pp_ep_tp: chips that share the dense parts by tensor (default %(default)s)")
    p.add_argument("--stages", type=int, default=None, help="pp_ep_tp: pipeline stages (default: chips / group)")
    p.add_argument("--optimizer", choices=("adamw", "muon", "sgdm", "lion"), default=None,
                   help="--phase train with each chip's own share simulated: the optimizer (default adamw)")
    p.add_argument("--recompute", choices=("layers",), default=None, help="the same: keep each layer's input only and run it forward again before its backward pass")
    p.add_argument("--zero", action="store_true", help="the same: shard master weights and moments over the data-parallel chips (ZeRO stage 1)")
    p.add_argument("--formats", choices=("released", "native", "chip"), default=None,
                   help="simulate each chip's own share of the model (vlsr.split_step) in the checkpoint's formats: released widens narrow "
                        "weights as the reference code does, native multiplies MXFP4 weights as they are where the chip can; chip: the chip's "
                        "own formats. --batch is then sequences per chip for every strategy")
    p.add_argument("--expert-tokens", choices=("distribution", "busiest_rank"), default=None,
                   help="simulate each chip's own share with the binomial number of tokens an expert gets, or with the tokens of the chip that gets the most, which the "
                        "others wait for, in place of the rounded average (docs/EXPERT_ROUTING.md)")
    p.add_argument("--algorithm", default="ring", choices=ALGORITHMS,
                   help="collective algorithm; auto takes the fastest (default %(default)s)")
    p.add_argument("--port-fraction", type=float, default=1.0,
                   help="scale-up port per chip as a share of the topology's full allotment (bandwidth, lanes, switches)")
    p.add_argument("--phase", default="decode", choices=PHASES,
                   help="train: forward, backward and the optimizer; train_fwd, train_bwd: one pass of it")
    p.add_argument("--batch", type=int, default=16, help="per-chip batch (TP: the whole rack's batch; default %(default)s)")
    p.add_argument("--context", type=int, default=4096, help="context length (default 4096)")
    p.add_argument("--precision", action="append", default=[], metavar="K=V[,K=V]",
                   help="workload precision, e.g. activations=nvfp4 (sets the network's bytes too; not for chip specs)")
    p.add_argument("--cache", default=None, help="JSON cache of one-chip simulator results")
    p.add_argument("--no-cache", action="store_true",
                   help="neither read nor write --cache (same as VLSR_NO_CACHE=1)")
    p.add_argument("--accuracy", action="append", default=[], metavar="OPTION=CHOICE",
                   help="a correction from vlsr/accuracy.py for the network, such as nvlink5_latency=fitted (repeatable)")
    p.add_argument("--json-out", default=None, metavar="FILE", help="write the rows as JSON here")
    p.add_argument("--json", action="store_true",
                   help="print one JSON object on stdout and write no file unless --json-out names it")
    a = p.parse_args(argv)
    pairs = [item for text in a.precision for item in text.split(",") if item]
    if any("=" not in item for item in pairs):
        p.error("--precision: give K=V[,K=V]")
    if any("=" not in item for item in a.accuracy):
        p.error("--accuracy: give OPTION=CHOICE")
    precision = {key.strip(): value.strip() for key, value in (item.split("=", 1) for item in pairs)}
    if a.formats or a.strategy in RANK_SPLITS or a.optimizer or a.recompute or a.zero or a.expert_tokens:
        with accuracy.scope(dict(item.split("=", 1) for item in a.accuracy)):
            return _rank_splits(a, precision or None)
    with accuracy.scope(dict(item.split("=", 1) for item in a.accuracy)):
        rows = sweep(a.model, a.chip, topology=a.topology, strategy=a.strategy, algorithm=a.algorithm, batch=a.batch,
                     context=a.context, phase=a.phase, gpus=[int(x) for x in a.gpus.split(",")],
                     cache=Path(a.cache) if a.cache and not a.no_cache else None, port_fraction=a.port_fraction,
                     precision=precision or None)
    formats = next((r["formats"] for r in rows if r.get("formats")), "")
    print(f"{model_name(a.model)} on {Path(a.chip).stem}: {a.phase}, {a.strategy}, {a.algorithm}, {a.topology}" + (f", {formats}" if formats else ""))
    for row in rows:
        print(_fmt(row))
    notes = next((r["assumptions"] for r in rows if "assumptions" in r), [])
    for note in notes:
        print(f"  assumption: {note}")
    if a.json_out:
        from vlsr import strict_json

        write_atomic(Path(a.json_out), strict_json.dumps(rows, indent=1))
    return 0


def _rank_splits(a, precision) -> int:
    """The command line's rows with every chip's own share simulated (vlsr.split_step)."""
    from vlsr import split_step
    from vlsr.roofline import _with_optimizer
    rows = []
    for n in (int(x) for x in a.gpus.split(",")):
        stages = a.stages or max(1, n // a.group) if a.strategy == "pp_ep_tp" else 1
        try:
            rows.append(split_step.split_rack(a.model, a.chip, chips=n, split=a.strategy, group=a.group, stages=stages, topology=a.topology,
                                              algorithm=a.algorithm, batch=a.batch, context=a.context, phase=a.phase, precision=precision,
                                              formats=None if a.formats in (None, "chip") else a.formats, port_fraction=a.port_fraction,
                                              recompute=a.recompute, zero=a.zero, expert_tokens=a.expert_tokens, build=_with_optimizer(None, a.optimizer, a.phase)))
        except ValueError as refused:
            rows.append({"gpus": n, "topology": a.topology, "strategy": a.strategy, "skipped": str(refused)})
    print(f"{model_name(a.model)} on {Path(a.chip).stem}: {a.phase}, {a.strategy}, {a.algorithm}, {a.topology}, each chip's own share simulated")
    for row in rows:
        print(_fmt(row) if "skipped" in row else split_step.format_split(row))
    for note in next((r["assumptions"] for r in rows if "assumptions" in r), []):
        print(f"  assumption: {note}")
    if a.json_out:
        from vlsr import strict_json

        write_atomic(Path(a.json_out), strict_json.dumps(rows, indent=1))
    return 0


def level_media(level: Level) -> List[Dict[str, Any]]:
    """The hops a byte crosses on one level, each copper or optics, with its length and energy per bit: copper within
    the COM reach (copper_reach_m), optics beyond (data/rack/components.yaml media)."""
    media = components()["media"]
    reach = copper_reach_m()[0]
    copper, optical = copper_pj_per_bit(), optical_pj_per_bit()
    if choice("copper_loss") and level.name == "nvl72":
        copper = level.idle_pj_per_bit                          # one traversal at the rack's own cable loss
    if level.name == "scale_out":
        lengths = media["scale_out_link_length_m"]
        hops = [("GPU to leaf", lengths["gpu_to_leaf"])] * 2
        if level.switches > 1:
            hops += [("leaf to spine", lengths["leaf_to_spine"])] * 2
    elif level.direct:
        hops = [("chip to chip (board)", None)]
    else:
        hops = [("GPU to switch (in rack)", None)] * 2
    out = []
    for name, length in hops:
        optics = length is not None and length > reach
        out.append({"hop": name, "length_m": length, "medium": "optics" if optics else "copper",
                    "pj_per_bit": optical if optics else copper,
                    "basis": (f"{length:g} m > copper reach {reach:.2f} m (COM)" if optics else
                              f"{length:g} m within copper reach {reach:.2f} m (COM)" if length is not None else
                              "in-rack copper (scale-up domain)")})
    return out
