"""Very Large Scale Roofline: one step, itemized by every boundary data crosses, in time and in energy.

The Scaling Book's roofline (time floor = bytes / bandwidth, FLOPs / peak) extended down to the array's operands and
the on-die wires and up to the rack, and from time to energy (energy floor = bytes x energy per bit, FLOPs x energy
per op, plus background power x step time). Beside each floor sits what the engine actually charged that boundary in
the step, so the gap between the step and its floors is itemized. Schema: vlsr/roofline_schema.py and
docs/roofline_schema.md.

Rows come from the declared hardware (rates, energies per bit and their sources) and the engine's per-operation
result (bytes by memory level, time terms and energy by component), never from model or chip names.
"""
from __future__ import annotations

import re
import copy
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from vlsr.roofline_schema import LEVELS, SCHEMA_VERSION

# train is one optimizer step: forward, backward and the parameter update; train_fwd and train_bwd are its two passes.
TRAINING_PHASES = ("train", "train_fwd", "train_bwd")
PHASES = ("decode", "prefill", *TRAINING_PHASES)
OPTIMIZER = "adamw"
_PJ = 1e-12
_LINK_LEVEL = {"wire_2d": "on_die_bus", "noc": "on_die_bus", "interposer_25d": "die_edge",
               "hybrid_bond_3d": "die_to_die", "microbump_3d": "die_to_die", "serdes": "package_board",
               "offchip": "package_board"}
_LINK_SERVES = {"interposer_25d": ("package_25d",), "microbump_3d": ("stacked_3d",), "hybrid_bond_3d": ("stacked_3d",),
                "offchip": ("off_package",), "serdes": ("off_package",)}
_BACKGROUND_PREFIXES = ("static", "clock", "grid_loss")


def _sub(a, b):
    return None if a is None or b is None else a - b


def _div(a, b):
    return None if a is None or not b else a / b


def _boundary(name, level, *, present=True, bytes_per_step=None, bandwidth=None, bandwidth_source=None,
              pj_per_bit=None, energy_source=None, actual_time=None, actual_energy=None, provenance="engine", note="",
              charged_bytes=None, timed_bytes=None, energy_floor=None):
    """``charged_bytes``: the bytes that cost energy, where they are fewer than the bytes that take time.
    ``timed_bytes``: the bytes that take time, where a full-duplex link carries the rest at once the other way.
    ``energy_floor``: the row's floor in J, where its bytes do not all cost ``pj_per_bit``."""
    e_bit = None if pj_per_bit is None else pj_per_bit * _PJ
    t_floor = _div(bytes_per_step if timed_bytes is None else timed_bytes, bandwidth) if bytes_per_step is not None else None
    charged = bytes_per_step if charged_bytes is None else charged_bytes
    e_floor = (energy_floor if energy_floor is not None else
               None if charged is None or e_bit is None else charged * 8 * e_bit)
    return {"name": name, "level": level, "present": present, "bytes_per_step": bytes_per_step,
            "bandwidth_bytes_per_s": bandwidth or None, "bandwidth_source": bandwidth_source,
            "energy_per_bit_j": e_bit, "energy_per_bit_source": energy_source,
            "time_floor_s": t_floor, "energy_floor_j": e_floor, "actual_time_s": actual_time,
            "actual_energy_j": actual_energy, "time_gap_s": _sub(actual_time, t_floor),
            "energy_gap_j": _sub(actual_energy, e_floor), "provenance": provenance,
            "evidence": _evidence(provenance, bandwidth_source, energy_source), "note": note}


_CHARACTERIZED = ("characteriz", "openram", "openroad", "liberty", "ngspice", "spice", "routed", "sta report")


def _evidence(provenance, *sources):
    """The evidence class of a row's constants, from its provenance and the text of its sources."""
    text = " ".join(str(s).lower() for s in sources if s)
    if "extrapolat" in text:
        return "extrapolated"
    if provenance == "calibrated":
        return "measured-validated"
    if provenance == "engine" and _formula(text):
        return "derived"
    if provenance in ("assumption", "not_modelled"):
        return "assumption"
    if provenance == "spice" or any(k in text for k in _CHARACTERIZED):
        return "characterized"
    if provenance in ("datasheet", "paper"):
        return "published"
    return "derived"


_NOT_CALIBRATED = re.compile(r"\b(?:not|never|un)[ -]?(?:[\w-]+[ -])?calibrat\w*")


def _formula(text):
    """A closed form that says it was not calibrated, whatever tools its inputs came from."""
    return "analytical" in text and bool(_NOT_CALIBRATED.search(text))


def _provenance(*sources):
    """Worst provenance among the sources of a row's constants (a missing constant is not_modelled)."""
    order = ("not_modelled", "assumption", "calibrated", "paper", "spice", "datasheet", "engine")
    tags = []
    for s in sources:
        if s is None:
            tags.append("not_modelled")
            continue
        low = str(s).lower()
        if _formula(low):
            tags.append("engine")
            continue
        low = _NOT_CALIBRATED.sub("", low)
        tags.append("calibrated" if "calibrat" in low or "fitted" in low or "fit on" in low else
                    "assumption" if "assum" in low else
                    "spice" if "spice" in low or "ngspice" in low else
                    "datasheet" if "datasheet" in low or "jesd" in low or "jedec" in low else
                    "paper" if any(k in low for k in ("micro", "isscc", "isca", "et al", "paper", "proceedings", "thesis",
                                                     "published")) else
                    "engine")
    return min(tags, key=order.index) if tags else "engine"


def _ops(result):
    ops = ((result or {}).get("report") or {}).get("ops")
    if ops is None:
        raise ValueError("roofline: the result has no per-operation report; evaluate with detail='operation_times'")
    return ops


def _sum_terms(ops, key):
    vals = [o.get("terms_s", {}).get(key) for o in ops]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


def _sum_energy(ops, key):
    vals = [(o.get("energy_by_component") or {}).get(key) for o in ops]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


def _asserted_source(result, path):
    row = (((result or {}).get("hardware") or {}).get("asserted") or {}).get(path) or {}
    return row.get("source")


def _device_bandwidth(result, level):
    row = (((result or {}).get("hardware") or {}).get("memory") or {}).get(level.name) or {}
    peak = (row.get("bandwidth") or {}).get("device_peak_bytes_per_s")
    if peak:
        return float(peak)
    bw = level.bandwidth_bytes_per_s
    return float(bw) if bw else None


def _charged_bytes(hw, level, ops):
    """Bytes of a level that cost array energy. A ``staging_access: fill`` level (a GPU's L2) writes a byte passing
    between a farther level and the requester once and serves the requester from the fill buffer: the ledger counts the
    fill and the read, the engine charges the fill alone."""
    return _bytes(ops, level) - _staged_bytes(hw, level, ops)


def _bytes(ops, level):
    return sum(float((o.get("bytes_by_level") or {}).get(level.name, 0.0)) for o in ops)


def _staged_bytes(hw, level, ops, homes=None):
    """Bytes other levels pass through a staging level, counted once (its ledger holds a write and a read of each)."""
    homes = [m.name for m in hw.memory if level.name in (m.staged_through or ()) and (homes is None or m.name in homes)]
    total = 0.0
    for o in ops:
        by_level = o.get("bytes_by_level") or {}
        total += min(sum(float(by_level.get(name, 0.0)) for name in homes), float(by_level.get(level.name, 0.0)) / 2)
    return total


def _links_of(level):
    return (level.link,) if isinstance(level.link, str) else tuple(level.link or ())


def _link_directions(ops, name):
    """(bytes toward compute, bytes back) the engine moved over a link in the step, or None without a link ledger."""
    rows = [o["bytes_by_link"][name] for o in ops if name in (o.get("bytes_by_link") or {})]
    if not rows:
        return None
    return tuple(sum(float(row.get(key) or 0.0) for row in rows) for key in ("read_bytes", "write_bytes"))


def _memory_energy_floor(hw, level, ops, charged):
    """A level whose writes cost other than its reads (DRAM): its floor in J at each direction's own energy, and how the
    bytes were split. The direction comes from a link only this level uses; without one, every byte takes the cheaper."""
    read, write = level.energy_pj_per_bit, level.write_energy_pj_per_bit
    if read is None or write is None or write == read:
        return None, ""
    for name in _links_of(level):
        if [m.name for m in hw.memory if name in _links_of(m)] != [level.name]:
            continue
        moved = _link_directions(ops, name)
        if moved and abs(sum(moved) - charged) <= 1e-6 * charged:
            return ((moved[0] * read + moved[1] * write) * 8 * _PJ,
                    f"; {moved[1] / 1e9:.3f} GB of it written, at {write:.3f} pJ/bit")
    return charged * min(read, write) * 8 * _PJ, f"; writes cost {write:.3f} pJ/bit, and the floor takes the cheaper direction"


def _prefetched(result, level_or_link, hw):
    """Whether this level or link carries weights streamed ahead under earlier kernels (options.weight_prefetch): the
    engine takes that time off the kernel that reads them and shows it on no other, so summed terms miss it."""
    cfg = ((((result or {}).get("report") or {}).get("options") or {}).get("weight_prefetch") or {})
    source = next((m for m in hw.memory if m.name == cfg.get("source", "hbm")), None) if cfg else None
    return source is not None and (level_or_link == source.name or level_or_link in _links_of(source))


def _with_prefetch(row, result, hw):
    """A prefetched row's busy time is at least its bytes over its rate: those bytes did cross it during the step."""
    if (row["actual_time_s"] is not None and row["time_floor_s"] is not None
            and row["actual_time_s"] < row["time_floor_s"] and _prefetched(result, row["name"], hw)):
        row.update(actual_time_s=row["time_floor_s"], time_gap_s=0.0,
                   note=row["note"] + "; busy time includes weights streamed ahead during earlier kernels, at the full rate")
    return row


def _memory_rows(hw, result, ops):
    rows, on_die_seen = [], 0
    level_bytes = {}
    for level in hw.memory:
        b = _bytes(ops, level)
        level_bytes[level.name] = b
        if level.location == "on_die":
            kind = "local_sram" if on_die_seen == 0 else "on_die_bus"
            on_die_seen += 1
            note = ("the SRAM next to the compute units" if kind == "local_sram" else
                    "a shared on-die SRAM reached over the on-die network; bytes are its reads and writes")
        else:
            kind = "hbm"
            note = f"{level.technology or 'DRAM'} devices ({level.location}): array, TSV and base die"
        charged = None
        if level.staging_access == "fill":
            charged = _charged_bytes(hw, level, ops)
            note += (f"; staged bytes are written and read but charged one array access (the fill), so the energy floor "
                     f"is over {charged / 1e9:.3f} GB")
        e_floor, how = _memory_energy_floor(hw, level, ops, b if charged is None else charged)
        note += how
        bw = _device_bandwidth(result, level)
        pj = level.energy_pj_per_bit
        e_src = (_asserted_source(result, f"memory.{level.name}.energy_pj_per_bit") or level.source or None
                 if pj is not None else None)
        if pj is not None and e_src == level.source and str(level.technology).lower().startswith("hbm4"):
            # The level's source describes its pins. No HBM4 device energy has been published.
            e_src = "Assumption: the HBM3E device energy (CMU SAFARI currents) applied to HBM4, for which none is published"
        rows.append(_with_prefetch(_boundary(
            level.name, kind, bytes_per_step=b, bandwidth=bw, bandwidth_source=level.source or None,
            pj_per_bit=pj, energy_source=e_src, charged_bytes=charged, energy_floor=e_floor,
            actual_time=_sum_terms(ops, f"memory:{level.name}"), actual_energy=_sum_energy(ops, f"memory:{level.name}"),
            provenance=_provenance(level.source if bw else None, e_src),
            note=note + ("" if pj is not None else "; energy per bit not stated for this chip")), result, hw))
        controller = _sum_energy(ops, f"memory_controller:{level.name}")
        if controller is not None:
            rows.append(_boundary(
                f"memory_controller:{level.name}", "die_edge", bytes_per_step=b, actual_energy=controller,
                actual_time=None, provenance="engine",
                note="the memory controller in front of this level: energy as the engine charges it "
                     "(no per-bit constant, so no floor of its own)"))
    return rows, level_bytes


def _link_rows(hw, ops, level_bytes, result=None):
    rows = []
    routed = {n for level in hw.memory
              for n in ((level.link,) if isinstance(level.link, str) else (level.link or ()))}
    for name, link in (hw.links or {}).items():
        carried = [level for level in hw.memory
                   if name in ((level.link,) if isinstance(level.link, str) else (level.link or ()))]
        b = sum(level_bytes.get(level.name, 0.0) for level in carried)
        # A far byte staged through a "fill" level on the same link crosses it once, already counted on the far level.
        b -= sum(2 * _staged_bytes(hw, level, ops, {m.name for m in carried}) for level in carried
                 if level.staging_access == "fill")
        implied = ""
        if name not in routed:
            # A link no level names (e.g. a GPU's HBM PHY): it physically carries the bytes of the off-die levels
            # with no named link whose placement its kind serves.
            serves = _LINK_SERVES.get(link.kind, ())
            b = sum(level_bytes.get(level.name, 0.0) for level in hw.memory
                    if level.link is None and level.location in serves)
            implied = "; no memory level routes over it in the engine, so its bytes are those of the levels it serves"
        bw = link.bandwidth_bytes_per_s or None
        e_src = (_asserted_source(result, f"links.{name}.energy_pj_per_bit") or link.source or None
                 if link.energy_pj_per_bit is not None else None)
        moved = _link_directions(ops, name)
        timed = None
        if moved and not link.shared_directions and max(moved) < b:
            timed = max(moved)           # full duplex: the two directions run at once, each at the link's bandwidth
            implied += f"; full duplex, so the time floor is over the busier direction's {timed / 1e9:.3f} GB"
        energy, e_floor = _sum_energy(ops, f"link:{name}"), None
        if (energy is not None and link.activity is not None and link.switching_pj_per_toggle
                and link.energy_pj_per_bit is not None and energy < b * 8 * link.energy_pj_per_bit * _PJ):
            # The engine prices these wires at the bit activity of the data (below the characterized one here).
            e_floor = energy
            implied += f"; the data toggles less than that ({energy / (b * 8 * _PJ):.4g} pJ/bit), which sets the energy floor"
        rows.append(_with_prefetch(_boundary(
            name, _LINK_LEVEL.get(link.kind, "package_board"), bytes_per_step=b, bandwidth=bw,
            bandwidth_source=link.source or None, pj_per_bit=link.energy_pj_per_bit, energy_source=e_src,
            timed_bytes=timed, energy_floor=e_floor,
            actual_time=_sum_terms(ops, f"link:{name}"), actual_energy=energy,
            provenance=_provenance(link.source if bw else None, e_src),
            note=f"{link.kind} link; bytes are those of the memory levels routed over it"
                 + (f"; energy at bit activity {link.activity:g}" if link.activity is not None else "") + implied),
            result, hw))
    return rows


def _sent_bytes(ops, crossings):
    """Bytes one chip sends per step, by network path. Operation records carry a collective's traffic as
    ``collective_by_link``: path -> wire bytes, one count per link a byte crosses (chip to switch to chip is two)."""
    sent = defaultdict(float)
    for o in ops:
        for name, path in (o.get("collective_by_link") or {}).items():
            sent[name] += float(path.get("wire_bytes") or 0.0) / crossings(name)
    return dict(sent)


def _network_rows(hw, ops, chips):
    ic = hw.system.interconnect
    within = (hw.system.collective_hierarchy or {}).get("within") or {}

    def crossings(name):
        topology = within.get("topology") if name == "within" and within else ic.topology
        return 2 if topology == "switch" else 1

    sent = _sent_bytes(ops, crossings)
    b = sum(sent.values())
    bw = (ic.link_bandwidth_bytes_per_s or 0) * (ic.links_per_chip or 0) or None
    # One row holds every path; its floors are those of one bandwidth and one energy per bit, so with several networks
    # (inside and between packages) the bytes are reported without them.
    single = len(sent) <= 1 and not within
    pj = ic.energy_pj_per_bit * crossings("") if single and ic.energy_pj_per_bit is not None else None
    bw = bw if single else None
    scale_up = _boundary(
        "interconnect", "scale_up", present=chips > 1, bytes_per_step=b, bandwidth=bw,
        bandwidth_source=ic.source or None, pj_per_bit=pj,
        energy_source=(ic.source or None) if pj is not None else None,
        actual_time=_sum_terms(ops, "interconnect"), actual_energy=_sum_energy(ops, "interconnect"),
        provenance=_provenance(ic.source if bw else None, ic.source if pj is not None else None),
        note=(("bytes each chip sends over the step's collectives; energy per bit covers every link a sent bit crosses"
               + ("" if single else "; several networks ("
                  + ", ".join(f"{name} {v / 1e9:.4g} GB" for name, v in sorted(sent.items())) + "), so no single floor"))
              if chips > 1 else "one chip: no scale-up traffic"))
    scale_out = _boundary("network_levels", "scale_out", present=False, bytes_per_step=0.0, provenance="not_modelled",
                          note="one chip: no scale-out traffic (N chips: roofline_report(chips=N), vlsr.rack)")
    rack = _boundary("rack", "rack", present=False, provenance="not_modelled",
                     note="one chip: no rack network (N chips: roofline_report(chips=N), vlsr.rack)")
    return [scale_up, scale_out, rack]


def _matrix(unit):
    return unit.kind in ("systolic", "tensor_core", "matrix")


def _unit_peak(unit, fmt):
    if _matrix(unit):
        peaks = []
        for part in str(fmt).split("/"):      # a mixed pair (activations/weights): the faster rate bounds it
            try:
                peaks.append(unit.peak_macs_per_s(part))
            except Exception:  # a format the unit does not run
                continue
        macs = max(peaks, default=None)
        return 2.0 * macs if macs else None
    if unit.flops_per_cycle:
        return unit.flops_per_cycle * unit.count * unit.freq_ghz * 1e9
    return None


def _unit_energy_per_flop(unit, fmt):
    parts = [p for p in str(fmt).split("/") if p in (unit.energy_pj_per_mac or {})]
    if parts:                                 # a mixed pair: the cheaper format's energy bounds it
        return min(unit.energy_pj_per_mac[p] for p in parts) / 2 * _PJ
    if unit.energy_pj_per_flop is not None:
        return unit.energy_pj_per_flop * _PJ
    return None


def _compute_rows(hw, ops):
    rows = []
    for unit in hw.compute:
        flops, t_floor, e_floor, by_fmt = 0.0, 0.0, 0.0, defaultdict(float)
        t_ok = e_ok = True
        for o in ops:
            units = o.get("units") or ()
            if unit.name not in units or not o.get("flops"):
                continue
            matrices = [u for u in hw.compute if u.name in units and _matrix(u)]
            if len(units) == 1:
                share = 1.0
            elif o.get("kind") != "vector" and matrices:
                # A contraction's (or a fused kernel's) FLOPs are its MACs, done on the matrix unit; a vector unit
                # beside it in the same kernel (an epilogue, a softmax) does element work its FLOP count leaves out.
                share = (1.0 / len(matrices)) if _matrix(unit) else 0.0
            else:
                terms = {u: (o.get("terms_s") or {}).get(f"compute:{u}", 0.0) or 0.0 for u in units}
                total = sum(terms.values())
                share = terms.get(unit.name, 0.0) / total if total else 1.0 / len(units)
            f = float(o["flops"]) * share
            if not f:
                continue
            fmt = o.get("compute_fmt") or ""
            flops += f
            by_fmt[fmt] += f
            peak = _unit_peak(unit, fmt)
            e = _unit_energy_per_flop(unit, fmt)
            if peak:
                t_floor += f / peak
            else:
                t_ok = False
            if e is not None:
                floor = f * e
                charged = (o.get("energy_by_component") or {}).get(f"compute:{unit.name}")
                if len(units) > 1 and _matrix(unit) and charged is not None:
                    # A fused kernel's FLOP count can include its softmax's few element FLOPs, done beside the array.
                    floor = min(floor, float(charged))
                e_floor += floor
            else:
                e_ok = False
        if not flops:
            continue
        main = max(by_fmt, key=by_fmt.get)
        peak, e = _unit_peak(unit, main), _unit_energy_per_flop(unit, main)
        actual_t = _sum_terms(ops, f"compute:{unit.name}")
        actual_e = _sum_energy(ops, f"compute:{unit.name}")
        t_floor = t_floor if t_ok else None
        e_floor = e_floor if e_ok else None
        how = "floors summed per operation at each operation's own format and the unit's peak"
        if not _matrix(unit):
            # A vector unit has one rate per element-operation class; its roofline is the sum over classes of
            # count / class rate, which is the engine's compute term, and its energy is count x pJ per class.
            t_floor, e_floor = actual_t, actual_e
            peak = (unit.flops_per_cycle * unit.count * unit.freq_ghz * 1e9) or None   # declared FMA-rate peak
            effective = flops / actual_t if actual_t else None
            e = flops and actual_e / flops if actual_e is not None else e
            how = ("vector roofline: sum over element-operation classes of count / class rate (the engine's term), "
                   "since transcendental, divide and compare classes carry no FLOPs; peak = flops_per_cycle x count x "
                   f"clock (FMA rate); effective {effective / 1e9 if effective else 0:.2f} GFLOP/s over the busy time; "
                   "energy per FLOP is the step's effective value")
        src = getattr(unit, "source", "") or None
        rows.append({"unit": unit.name, "flops_per_step": flops, "peak_flops_per_s": peak, "peak_source": src,
                     "energy_per_op_j": e, "energy_per_op_source": src if e is not None else None,
                     "time_floor_s": t_floor, "energy_floor_j": e_floor, "actual_time_s": actual_t,
                     "actual_energy_j": actual_e, "time_gap_s": _sub(actual_t, t_floor),
                     "energy_gap_j": _sub(actual_e, e_floor),
                     "provenance": _provenance(src if peak else None, src if e is not None else None),
                     "evidence": _evidence(_provenance(src if peak else None, src if e is not None else None), src),
                     "note": f"{unit.kind}; peak and energy per FLOP quoted at {main or 'its'} format "
                             f"({by_fmt[main] / flops:.0%} of its FLOPs); {how}"})
    return rows


def _background(hw, result, step_time, components):
    static_w = hw.package.static_power_w
    leak = sum(float(getattr(u, "leakage_w", 0.0) or 0.0) for u in hw.compute) + \
        sum(float(m.leakage_w or 0.0) for m in hw.memory)
    power = None if static_w is None else float(static_w) + leak
    actual = None
    if components:
        vals = [v for k, v in components.items() if k.startswith(_BACKGROUND_PREFIXES)]
        actual = sum(vals) if vals else None
    energy = actual if actual is not None else (power * step_time if power is not None else None)
    by_component = ({k: v / step_time for k, v in components.items() if k.startswith(_BACKGROUND_PREFIXES)}
                    if components and step_time else {})
    asserted = (((result or {}).get("hardware") or {}).get("asserted") or {}).get("package.static_power_w") or {}
    static_src = asserted.get("source") or hw.package.source or None
    from vlsr.same_traffic import waiting_w
    modes = ((((result or {}).get("report") or {}).get("options") or {}).get("array_clock_gating") or {}).get("power_modes")
    standing = sum(v for k, v in (components or {}).items() if k == "static" or k.startswith("static:"))
    return {"waiting_w": waiting_w(standing, step_time, modes), "static_power_w": power if power is not None else (actual / step_time if actual and step_time else None),
            "static_power_source": static_src if static_w is not None else
            ("engine (static, clock and delivery-loss energy over the step)" if actual is not None else None),
            "step_time_s": step_time, "energy_j": energy, "by_component_w": by_component,
            "provenance": _provenance(static_src if static_w is not None else None)
            if actual is None else "engine",
            "evidence": _evidence(_provenance(static_src if static_w is not None else None)
                                  if actual is None else "engine", static_src),
            "note": "leakage, standby, always-on clock and power-delivery loss over the step"
                    + ("" if energy is not None else "; not stated for this chip")}


def _components_per_step(result):
    """One chip's energy per step by component (vlsr.evaluate.Report.energy_by_component: "one chip, one step")."""
    comp = ((result or {}).get("results") or {}).get("energy_by_component")
    return {k: float(v) for k, v in comp.items() if isinstance(v, (int, float))} if comp else None


def _bound_name(key):
    """The report row a per-operation bound_by key belongs to (memory:X / link:X -> X; compute:U[:class] -> compute:U)."""
    parts = str(key).split(":")
    if parts[0] in ("memory", "link", "memory_controller") and len(parts) > 1:
        return parts[1] if parts[0] != "memory_controller" else f"memory_controller:{parts[1]}"
    if parts[0] in ("compute", "logic_ingress") and len(parts) > 1:
        return f"compute:{parts[1]}"
    return str(key)


def _time_bound(ops):
    """Step time each row bounds: the sum over operations of the time of those whose slowest term is that row."""
    out = defaultdict(float)
    for o in ops:
        if o.get("bound_by") is not None:
            out[_bound_name(o["bound_by"])] += float(o.get("time_s") or 0.0)
    return dict(out)


def _top(d):
    """(largest key, its value, margin over the second as a fraction of the largest)."""
    if not d:
        return None, None, None
    v = sorted(d.items(), key=lambda kv: -kv[1])
    margin = (v[0][1] - v[1][1]) / v[0][1] if len(v) > 1 and v[0][1] else None
    return v[0][0], v[0][1], margin


def _planned_by(result, ops):
    """Which mapper planned how many seconds of the step, and the warning that goes with a missing AccelForge."""
    from vlsr.design import missing_mapper_note
    seconds: Dict[str, float] = {}
    for op in ops:
        name = op.get("mapper") or ("analytic" if op.get("units") else "none")
        seconds[name] = seconds.get(name, 0.0) + (op.get("time_s") or 0.0)
    default = result.get("contraction_mapper")
    note = missing_mapper_note()
    return {"default_for_arrays": default, "seconds_planned_by": seconds, **({"warning": note} if note else {})}


def report_from_result(hw, result: Mapping[str, Any], *, model: str, chip: str, phase: str, batch: int,
                       context: int) -> Dict[str, Any]:
    """Build the roofline report from a HardwareSpec and an evaluate_config result with operation times."""
    ops = _ops(result)
    res = result.get("results") or {}
    step = float(res["step_time_s"])
    tokens = int(res.get("tokens_per_step_system") or (batch if phase == "decode" else batch * context))
    chips = int(res.get("chips") or getattr(hw.system, "chips", 1) or 1)       # the chips the step runs on
    idle = ((res.get("thermal_detail") or {}).get("installed_idle") or {})
    components = _components_per_step(result)
    jpt = res.get("j_per_token") or res.get("energy_j_per_token")
    # Every row is one chip's, so the step energy is one chip's too. The simulator's J/token covers the whole installed
    # board: it also pays for the GPUs the step leaves idle, which are not this chip's to carry.
    step_energy = ((jpt * tokens - float(idle.get("energy_j") or 0.0)) / chips if jpt else
                   sum(components.values()) if components else None)

    register = _boundary("operands", "register", bytes_per_step=None, provenance="not_modelled",
                         note="operand registers inside the compute units: their energy is inside the per-MAC and "
                              "per-operation energies (compute rows); no separate byte count")
    mem_rows, level_bytes = _memory_rows(hw, result, ops)
    rows = [register, *mem_rows, *_link_rows(hw, ops, level_bytes, result), *_network_rows(hw, ops, chips)]
    order = {lvl: i for i, lvl in enumerate(LEVELS)}
    rows.sort(key=lambda r: order[r["level"]])
    compute = _compute_rows(hw, ops)
    background = _background(hw, result, step, components)

    # Ties (a PHY and the memory behind it share bytes and rate) go to the row with the more complete constants.
    floors = [(r["time_floor_s"], r["energy_per_bit_j"] is not None, r["name"]) for r in rows
              if r["time_floor_s"] is not None]
    floors += [(c["time_floor_s"], True, f"compute:{c['unit']}") for c in compute if c["time_floor_s"] is not None]
    t_floor, _, binding = max(floors) if floors else (0.0, False, "none")
    time_bound = _time_bound(ops)
    tb_name, tb_time, tb_margin = _top(time_bound)
    e_floors = [r["energy_floor_j"] for r in rows if r["energy_floor_j"] is not None]
    e_floors += [c["energy_floor_j"] for c in compute if c["energy_floor_j"] is not None]
    e_floor = (sum(e_floors) + (background["energy_j"] or 0.0)) if (e_floors or background["energy_j"]) else None
    attributed = [r["actual_energy_j"] for r in rows if r["actual_energy_j"] is not None]
    attributed += [c["actual_energy_j"] for c in compute if c["actual_energy_j"] is not None]
    unattributed = None
    if step_energy is not None:
        unattributed = step_energy - sum(attributed) - (background["energy_j"] or 0.0)
    missing = sorted({r["name"] for r in rows if r["present"] and r["bytes_per_step"] and r["energy_per_bit_j"] is None
                      and r["level"] != "register"})
    precision = ((result.get("workload") or {}).get("precision") or {}) if isinstance(result, Mapping) else {}
    assumptions = [str(a) for a in (res.get("assumptions_used") or [])][:0]
    if missing:
        assumptions.append("No energy per bit stated for: " + ", ".join(missing) + " (no energy floor for them).")
    if idle.get("idle_rank_slots"):
        assumptions.append(f"The hardware installs {idle['installed_rank_slots']} chips and the step uses {chips}: the "
                           f"{idle['idle_rank_slots']} idle ones ({idle['power_w']:.0f} W) are in no energy or power here.")
    assumptions.append("actual_time_s of a row is its busy time: the sum over operations of the time that boundary "
                       "or unit alone would take (the engine's per-operation term); operations overlap terms, so "
                       "busy times do not add to the step.")
    return {"schema_version": SCHEMA_VERSION, "model": model, "chip": chip, "phase": phase, "batch": batch,
            "context": context, "chips": chips, "tokens_per_step": tokens,
            "boundaries": rows, "compute": compute, "background": background,
            "summary": {"step_time_s": step, "step_energy_j": step_energy,
                        "tokens_per_s": tokens / step if step else None,
                        "j_per_token": step_energy * chips / tokens if step_energy is not None and tokens else None,
                        "power_w": step_energy * chips / step if step_energy is not None and step else None,
                        "time_floor_s": t_floor,
                        "binding_floor": binding, "floor_limited_by": binding,
                        "time_bound_by": tb_name, "time_bound_s": tb_time, "time_bound_margin": tb_margin,
                        "time_bound_by_row_s": time_bound,
                        # binding_boundary: kept as an alias of floor_limited_by (its meaning before the split).
                        "binding_boundary": binding, "energy_floor_j": e_floor,
                        "time_gap_s": step - t_floor,
                        "energy_gap_j": _sub(step_energy, e_floor), "energy_unattributed_j": unattributed},
            "hooks": {**({"precision": dict(precision)} if precision else {}), "mapper": _planned_by(result, ops)},
            "assumptions": assumptions}


ALGORITHMS = {"ring": "ring", "tree": "tree", "in_switch": "switch", "switch": "switch", "auto": "auto"}


def _rack_evidence(label):
    low = str(label).lower()
    return ("extrapolated" if "extrapolat" in low else "measured-validated" if "calibrated" in low else
            "assumption" if "assum" in low else "derived")


def rack_report(one: Mapping[str, Any], model: str, *, chips: int, topology: str = "nvl72", strategy: str = "tp",
                algorithm: str = "ring") -> Dict[str, Any]:
    """The roofline of one step on ``chips`` chips: the one-chip report's rows split over the chips as
    vlsr.rack splits the step (TP: ideal share; EP/PP/DP: whole per chip), plus one row per network level with
    its bytes per chip, bandwidth, energy per bit, copper or optics per hop, and the time and energy vlsr.rack
    charges. One chip returns the one-chip report unchanged."""
    from vlsr import rack
    if chips == 1:
        return dict(one)
    if one["chips"] > 1:
        raise ValueError(f"roofline: the step already runs on {one['chips']} chips; give a one-chip design to put on "
                         f"{chips}")
    algo = ALGORITHMS[algorithm]
    s1 = one["summary"]
    bg = one["background"]
    base = rack.baseline_of(one)
    shape = rack.model_shape(model, ((one.get("hooks") or {}).get("precision") or {}).get("activations"))
    r = rack.rack(shape, base, chips, topology, strategy, algo)
    share = r["compute_s"] / s1["step_time_s"]
    objs = {lv.name: lv for lv in rack.levels(topology, chips)}

    def scaled(row, keys):
        return {**row, **{k: (row[k] * share if row.get(k) is not None else None) for k in keys}}

    keys = ("bytes_per_step", "time_floor_s", "energy_floor_j", "actual_time_s", "actual_energy_j", "time_gap_s",
            "energy_gap_j")
    rows = [scaled(b, keys) for b in one["boundaries"] if b["level"] not in ("chip_to_chip", "scale_up", "scale_out", "rack")]
    compute = [scaled(c, ("flops_per_step", "time_floor_s", "energy_floor_j", "actual_time_s", "actual_energy_j",
                          "time_gap_s", "energy_gap_j")) for c in one["compute"]]
    for name, lv in r["levels"].items():
        obj = objs[name]
        where = "chip_to_chip" if obj.direct else "scale_out" if name == "scale_out" else "scale_up"
        bw = obj.injection(chips if where != "scale_out" else obj.gpus)
        energy = (lv["link_j"] + lv["lanes_idle_j"] + lv["switch_j_pro_rata"] + lv["nic_j"]) / chips
        media = rack.level_media(obj)
        row = _boundary(name, where, bytes_per_step=lv["bytes_per_gpu"], bandwidth=bw,
                        bandwidth_source="; ".join(obj.notes) or None, pj_per_bit=obj.link_pj_per_bit,
                        energy_source="data/rack/components.yaml media (COM reach, sourced SerDes and optics fits)",
                        actual_time=lv["seconds"], actual_energy=energy, provenance="engine",
                        note=f"{lv['algorithm'] or algo} {strategy} collectives, {obj.gpus} ranks; per chip; hops: "
                             + ", ".join(f"{h['hop']} {h['medium']} {h['pj_per_bit']:.2f} pJ/b" for h in media)
                             + f"; switch power pro rata to {obj.ports_used} of {obj.switches * obj.radix} ports"
                             + (f"; {obj.nics} NICs" if obj.nics else "")
                             + (f"; always-on lanes {lv['lanes_idle_j'] / chips:.3g} J" if lv["lanes_idle_j"] else "")
                             + (f"; {lv['overlapped_s'] * 1e3:.3g} ms of it runs under the slower level's transfer"
                                if lv["overlapped_s"] else ""))
        row["evidence"] = _rack_evidence(lv["label"])
        row["media"] = media
        rows.append(row)
    order = {lvl: i for i, lvl in enumerate(LEVELS)}
    rows.sort(key=lambda x: order[x["level"]])
    step = r["step_s"]
    static_w = base["static_w"]
    background = {**bg, "step_time_s": step, "energy_j": static_w * step if static_w is not None else None,
                  "note": bg["note"] + "; paid over the rack step (chips wait during the collectives"
                                       + (" and the pipeline's fill and drain)" if r["bubble_s"] else ")")}
    # Binding: the chip's share of the step against each network level's time.
    net = {name: lv["seconds"] - lv["overlapped_s"] for name, lv in r["levels"].items()}
    chip_time = r["compute_s"]
    binding = max(net, key=net.get) if net and max(net.values()) > chip_time else s1["binding_floor"]
    # Time-bound: the chip's per-row bound time times its share of the step, against each network level's time.
    tb = {k: v * share for k, v in (s1.get("time_bound_by_row_s") or {}).items()}
    tb.update(net)
    if r["bubble_s"]:
        tb["pipeline_bubble"] = r["bubble_s"]
    tb_name, tb_time, tb_margin = _top(tb)
    floors = [(x["time_floor_s"], x["name"]) for x in rows if x["time_floor_s"] is not None]
    floors += [(c["time_floor_s"], f"compute:{c['unit']}") for c in compute if c["time_floor_s"] is not None]
    t_floor, floor_name = max(floors) if floors else (0.0, "none")
    pr = r["switch_power_pro_rata"]
    per_chip_energy = pr["j_per_token"] * r["rack_tokens_per_step"] / chips if pr["j_per_token"] is not None else None
    background_j = background["energy_j"] or 0.0
    e_floors = [x["energy_floor_j"] for x in [*rows, *compute] if x["energy_floor_j"] is not None]
    e_floor = sum(e_floors) + background_j if e_floors or background_j else None
    attributed = sum(x["actual_energy_j"] for x in [*rows, *compute] if x["actual_energy_j"] is not None)
    unattributed = _sub(per_chip_energy, attributed + background_j)
    return {**one, "chips": chips, "tokens_per_step": r["rack_tokens_per_step"], "boundaries": rows,
            "compute": compute, "background": background,
            "summary": {"step_time_s": step, "step_energy_j": per_chip_energy,
                        "tokens_per_s": r["tokens_per_s"], "j_per_token": pr["j_per_token"],
                        "power_w": pr["rack_power_w"], "time_floor_s": t_floor,
                        "binding_floor": floor_name, "floor_limited_by": floor_name,
                        "time_bound_by": tb_name, "time_bound_s": tb_time, "time_bound_margin": tb_margin,
                        "time_bound_by_row_s": tb,
                        # binding_boundary: kept with its meaning before the split (a network level when its time
                        # exceeds the chip's share of the step, else the chip's floor-limiting row).
                        "binding_boundary": binding, "energy_floor_j": e_floor,
                        "time_gap_s": step - t_floor, "energy_gap_j": _sub(per_chip_energy, e_floor),
                        "energy_unattributed_j": unattributed},
            "rack": {"gpus": chips, "topology": r["topology"], "strategy": strategy, "algorithm": algo,
                     "compute_s": r["compute_s"], "comm_s": r["comm_s"], "bubble_s": r["bubble_s"], "step_s": step,
                     "phases": r["phases"], "memory_per_chip": r["memory_per_chip"],
                     "tokens_per_s": r["tokens_per_s"], "scaling_efficiency": r["scaling_efficiency"],
                     "j_per_token": pr["j_per_token"], "j_per_token_full_switch_power": r["j_per_token"],
                     "rack_power_w": pr["rack_power_w"], "rack_power_w_full_switch_power": r["rack_power_w"],
                     "tokens_per_s_per_mw": pr["tokens_per_s_per_mw"],
                     "tokens_per_s_per_mw_full_switch_power": r["tokens_per_s_per_mw"],
                     "switch_power_accounting": "j_per_token, rack_power_w, tokens_per_s_per_mw: switch power pro rata "
                                                "to the ports this rack uses; *_full_switch_power: every installed "
                                                "switch's whole power",
                     "source": "vlsr.rack.rack on this report's one-chip step"},
            "assumptions": list(one["assumptions"]) + list(r["assumptions"]) + [
                "per-chip rows are the one-chip rows times the chip's share of the step (vlsr.rack's split)",
                "step_energy_j is per chip (rack energy with switch power pro rata to the ports used, over the chips)"]}


def roofline_report(model: str, chip, *, phase: str = "decode", batch: int = 1, context: int = 4096,
                    build: Optional[Mapping[str, Any]] = None, options: Optional[Mapping[str, Any]] = None,
                    precision: Optional[Mapping[str, str]] = None, chips: int = 1, topology: str = "nvl72",
                    strategy: str = "tp", algorithm: str = "ring", optimizer: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate one step of ``model`` on ``chip`` (a chip spec, a design or hardware YAML, or a preset name) and
    return its roofline report (vlsr.roofline_schema.RooflineReport). ``build`` and ``options`` are merged
    into the workload's build options and the run options (e.g. ``{"sampling_implementation": "gumbel_max"}``,
    ``{"exclude_terms": ["launch"]}``); ``precision`` into workload.precision (``{"weights": "bf16"}``).
    ``chips`` > 1 adds the network from vlsr.rack (``topology`` nv4_a100 | dgx_h100_nvswitch | nvl72, ``strategy``
    tp | ep | pp | dp, ``algorithm`` ring | tree | in_switch) to the one chip's step (rack_report). ``phase`` is one of
    PHASES. ``optimizer`` (training phases) is adamw (default), muon (five iterations unless ``build`` gives muon_ns_iterations), sgdm or lion.
    A model too large for one chip runs on ``chips`` whose shares of it fit (rack.memory_per_chip)."""
    point = dict(phase=phase, batch=batch, context=context, build=_with_optimizer(build, optimizer, phase), options=options, precision=precision)
    from vlsr.lookup_tables import on_chip_only
    try:
        with on_chip_only() if int(chips) > 1 else nullcontext():      # a split does its own memory accounting
            one = _one_chip_report(model, chip, **point)
    except ValueError as refused:
        if int(chips) == 1 or not out_of_memory(refused):
            if out_of_memory(refused):
                if phase in ("train", "train_bwd"):
                    return _at_its_peak(model, chip, refused, **point)
                from vlsr.memory_advice import explain
                explain(refused, model, chip, phase=phase, batch=batch, context=context, precision=precision, build=point["build"])
            raise
        one = enlarged_report(model, chip, refused, **point)
    local = Path(str(model)).expanduser()
    from vlsr import accuracy
    with accuracy.network(chip):
        return rack_report(one, str(local.resolve()) if local.exists() else str(model), chips=int(chips),
                           topology=topology, strategy=strategy, algorithm=algorithm)


def _at_its_peak(model, chip, refused, **point):
    """A training step the engine refused because it places every activation and all their gradients at once. What is alive at once decides (rack.memory_per_chip, as for many chips):
    the report of the same chip with enough memory where that fits, else ``refused`` with that one count and what would make it fit."""
    from vlsr import rack
    from vlsr.memory_advice import explain
    one = enlarged_report(model, chip, refused, **point)
    local = Path(str(model)).expanduser()
    held = rack.memory_per_chip(rack.model_shape(str(local.resolve()) if local.exists() else str(model)), one["hooks"]["memory"], "dp", 1)
    need, have = held["needed_bytes"], held["capacity_bytes"]
    if need <= have:
        one["assumptions"].append(f"memory: {need / 1e9:,.1f} of {have / 1e9:,.1f} GB of {held['level']} at the peak of the step; saved activations are freed after their last use")
        return one
    before = refused.args = (f"the step needs {need / 1e9:,.1f} GB of {held['level']} at its peak and the chip has {have / 1e9:,.1f} GB",)
    explain(refused, model, chip, **{k: point[k] for k in ("phase", "batch", "context", "precision", "build")})
    if refused.args != before:                  # the advice opens with the same count by component: one total, not two
        refused.args = (refused.args[0][len(before[0]) + 2:],)
    raise refused


def out_of_memory(reason) -> bool:
    """Whether a refusal (an exception, or the text a chip spec's runner keeps of one) is about memory capacity."""
    from vlsr.mappers.base import CapacityError
    return isinstance(reason, CapacityError) or any(
        text in str(reason) for text in ("CapacityError", "fits in no memory level", "fits in no placement level",
                                         "B free"))


def enlarged_report(model, chip, refused, **point):
    """The one-chip report of a model that does not fit, on the same chip with enough memory. When more memory does not
    help, ``refused`` (the original refusal) stands."""
    try:
        return _one_chip_report(model, chip, enlarge=True, **point)
    except ValueError:
        raise refused from None


@contextmanager
def _enlarged_memory():
    """Evaluate on the declared chip with its largest memory level 4,096 times as large, at the same rates, energies and
    static power. Yields a dict that receives that level's name and its real capacity per chip. Only for a one-chip step
    that vlsr.rack then splits: the real capacity is checked against each chip's share there. It replaces the engine's
    hardware loader while it runs, as vlsr.chipspec.runner does, so not beside another evaluation in the same process."""
    import vlsr.design as design
    from vlsr.mappers.base import level_capacity
    load, real = design._load_design_hardware, {}

    def enlarged(*args, **kwargs):
        hw = load(*args, **kwargs)
        level = max((m for m in hw.memory if m.kind != "cache"), key=lambda m: level_capacity(hw, m))
        real.update(level=level.name, capacity_bytes=level_capacity(hw, level))
        return replace(hw, memory=[replace(m, capacity_bytes=m.capacity_bytes * 4096) if m is level else m
                                   for m in hw.memory])
    design._load_design_hardware = enlarged
    try:
        yield real
    finally:
        design._load_design_hardware = load


TRAINING_CHOICES = ("optimizer", "muon_ns_iterations")     # the build keys a chip spec's training step also takes


def _with_optimizer(build, optimizer, phase):
    """``build`` with the optimizer in it, where every caller and the stored-step key already carry it. None keeps ``build``: AdamW."""
    if optimizer is None:
        return build
    from workloads.optimizers import ALL, MUON_STEPS
    if phase not in TRAINING_PHASES:
        raise ValueError(f"optimizer: applies to {', '.join(TRAINING_PHASES)}, not to phase {phase}")
    if optimizer not in ALL:
        raise ValueError(f"optimizer: one of {', '.join(ALL)}")
    return {**({"muon_ns_iterations": MUON_STEPS} if optimizer == "muon" else {}), **(build or {}), "optimizer": optimizer}


def _training_workload(build=None):
    """The workload fields a training step needs beside the point. ``hybrid_training`` is the general backward pass (the
    same step as the dense one where both exist) and 64 the Gated DeltaNet chunk length of the reference kernels."""
    build = dict(build or {})
    optimizer = build.pop("optimizer", OPTIMIZER)
    return {"optimizer": optimizer, "build": {"hybrid_training": True, "gdn_chunk_size": 64, **build}}


def _train_chip_spec(compiled, model, phase, batch, context, build=None):
    """One training pass on a chip spec, in bf16 (vlsr.chipspec's runner builds inference workloads only)."""
    from vlsr.design import evaluate_config
    workload = {"model": model, "phase": phase, "batch": batch, "context": context, **_training_workload(build),
                "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
    if compiled.kind != "design":
        config = {"hardware": copy.deepcopy(compiled.hardware), "workload": workload, "options": {}}
        if compiled.exclude_terms:
            config["options"]["exclude_terms"] = list(compiled.exclude_terms)
        if (compiled.spec.get("options") or {}).get("mapper"):
            config["options"]["mapper"] = compiled.spec["options"]["mapper"]
        return evaluate_config(config, detail="operation_times", config_dir=compiled.base_path.parent)
    from vlsr import node_scaling, packaging_compare
    from vlsr.chipspec import runner
    edits = compiled.design_edits
    path = compiled.base_path.with_name(f"{edits.get('package_kind', compiled.base_path.stem)}.yaml")
    with runner._design_scope(edits), node_scaling.use(edits.get("node_nm"), clock_basis=edits.get("clock_basis")):
        config = packaging_compare._design(str(path), "decode", "shared", None, batch)
        runner._mutate(config, compiled, model)
        config["workload"] = workload
        if compiled.exclude_terms:
            config.setdefault("options", {})["exclude_terms"] = list(compiled.exclude_terms)
        return evaluate_config(config, detail="operation_times", config_dir=path.parent)


def _require_feasible(name, result):
    res = result.get("results") or {}
    if not res.get("feasible", True):
        why = [*(res.get("infeasibility_reasons") or ()), *(res.get("unverified_reasons") or ())]
        if not why:                               # neither: the energy, and with it every power limit, is unchecked
            missing = (res.get("metric_coverage") or {}).get("step_energy")
            why = [f"Step energy unavailable. Missing {', '.join(missing)}" if missing else
                   res.get("feasibility_status") or "the run gives no reason"]
        raise ValueError(f"roofline: {name} is infeasible at this point: {'; '.join(map(str, why))}")


def _training_passes(result, optimizer=OPTIMIZER):
    """What the N-chip step needs of a training step: each pass's time and dynamic energy, and the bytes of the
    parameter gradients, all of them and those of the parameters outside the experts."""
    passes = {}
    for op in _ops(result):
        row = passes.setdefault(op["phase"], {"time_s": 0.0, "dynamic_energy_j": 0.0})
        row["time_s"] += op["time_s"]
        row["dynamic_energy_j"] += op.get("energy_j") or 0.0
    # Passes that overlap (concurrent kernels) share the step in proportion to their kernel time.
    scale = result["results"]["step_time_s"] / sum(row["time_s"] for row in passes.values())
    for row in passes.values():
        row["time_s"] *= scale
    gradients = {t["tensor"]: float(t.get("logical_bytes") or t["bytes"]) for t in result["report"]["residency"]
                 if t["cls"] == "gradient"}
    return {"optimizer": optimizer, "passes": passes, "gradient_bytes": sum(gradients.values()),
            "shared_gradient_bytes": sum(b for name, b in gradients.items() if ".experts." not in name)}


def _resident(result, real, *, phase, batch, context):
    """What the enlarged level holds, by tensor class, beside the capacity the chip really has there."""
    by_class = defaultdict(float)
    for t in result["report"]["residency"]:
        if t["level"] == real["level"]:
            held = t.get("allocated_bytes")
            by_class[t["cls"]] += float(t["bytes"] if held is None else held)
    level = next(row for row in result["report"]["levels"] if row["name"] == real["level"])
    build = ((result["report"].get("provenance") or {}).get("build_options") or {}).get("stated") or {}
    return {**real, "resident_bytes": dict(by_class),
            "reserved_bytes": level["reserved_staging_bytes"] + level["reserved_scratch_bytes"],
            "phase": phase, "batch": batch, "context": context, "build": dict(build)}


def _one_chip_report(model, chip, *, enlarge=False, **point):
    from vlsr.step_memo import remembered
    return remembered("report", model, chip, {**point, "enlarge": enlarge},
                      lambda: _simulate_one_chip(model, chip, enlarge=enlarge, **point))


def _simulate_one_chip(model, chip, *, phase, batch, context, build, options, precision, enlarge):
    if phase not in PHASES:
        raise ValueError(f"phase: one of {', '.join(PHASES)}")
    local = Path(str(model)).expanduser()
    model_ref = str(local.resolve()) if local.exists() else str(model)
    with _enlarged_memory() if enlarge else nullcontext() as real:
        hw, result, name, process = _evaluate_one(model_ref, chip, phase, batch, context, build, options, precision)
    if enlarge or phase in TRAINING_PHASES:
        _require_feasible(name, result)
    rep = report_from_result(hw, result, model=model_ref, chip=name, phase=phase, batch=batch, context=context)
    if bounded := result["results"].get("bounded_inputs"):
        from vlsr.lookup_bound import lines
        rep["assumptions"] = [*lines(bounded), *rep["assumptions"]]
    if local.exists() and "activations" not in (precision or {}):
        from workloads.hf import load_config
        if load_config(model_ref).weight_dtype is None and (rep["hooks"].get("precision") or {}).get("activations") == "bf16":
            rep["assumptions"].insert(0, "The model's config states no number format (torch_dtype): BF16 is assumed.")
    if process:
        # Process provenance of a scaled node (consumers ignore unknown hooks keys): what each value rests on.
        from vlsr.node_scaling import provenance_lines
        rep["hooks"]["process"] = process
        rep["assumptions"] = provenance_lines(process) + rep["assumptions"]
    if phase in TRAINING_PHASES:
        optimizer = (build or {}).get("optimizer", OPTIMIZER)
        rep["hooks"]["training"] = _training_passes(result, optimizer)
        rep["assumptions"].append(f"training: {optimizer}, one microbatch, every activation kept for the backward pass "
                                  "(no recomputation); tokens are the sequences' tokens")
    if enlarge:
        rep["hooks"]["memory"] = _resident(result, real, phase=phase, batch=batch, context=context)
        if "optimizer" in (build or {}):
            rep["hooks"]["memory"]["optimizer"] = build["optimizer"]
    return rep


def _evaluate_one(model_ref, chip, phase, batch, context, build, options, precision):
    """(hardware, evaluate_config result, chip name, node-scaling provenance or None) of one step on one chip."""
    from vlsr import api
    from vlsr.design import _hardware_config, _load_design_hardware, evaluate_config
    from vlsr.lookup_bound import bounding

    training = phase in TRAINING_PHASES
    data, base_dir = api._read(chip)
    if data is not None and api._is_chip_spec(data):
        from vlsr.chipspec import compile_chip
        from vlsr.chipspec.runner import hardware_spec
        if set(build or ()) - set(TRAINING_CHOICES if training else ()) or options or precision:
            raise ValueError("roofline: chip specs carry their own options; give build/options in the spec")
        compiled = compile_chip(chip)
        if training:
            from vlsr import node_scaling
            result = _train_chip_spec(compiled, model_ref, phase, batch, context, build)
            process = node_scaling.provenance(compiled.design_edits.get("node_nm"),
                                              compiled.design_edits.get("clock_basis"), (compiled.design_edits.get("accuracy") or {}).get("node_chain"))
            return hardware_spec(compiled, model_ref, batch, context), result, compiled.name, process
        row = compiled.evaluate(model_ref, batch, context, phase=phase, keep_result=True)
        if not row.get("result") or not row.get("feasible"):
            raise ValueError(f"roofline: {compiled.name} is infeasible at this point: {row.get('error')}")
        return (hardware_spec(compiled, model_ref, batch, context, phase), row["result"], compiled.name,
                row.get("process"))
    if data is None:
        if isinstance(chip, str) and chip in api.preset_names():
            data = {"hardware": {"extends": chip}}
        else:
            raise ValueError(f"roofline: chip {chip!r}: give a chip spec, a design or hardware YAML, or a preset name")
    if "hardware" not in data:
        data = {"hardware": data}
    config = copy.deepcopy(data)
    workload = dict(config.get("workload") or {})
    workload.update(model=model_ref, phase=phase, batch=batch, context=context)
    if training:
        # A training step samples no token, so a serving design's sampler choice does not apply to it.
        kept = {k: v for k, v in (workload.get("build") or {}).items() if not k.startswith("sampling_")}
        workload.update(_training_workload({**kept, **(build or {})}))
        build = None
    if precision:
        workload["precision"] = {**(workload.get("precision") or {}), **dict(precision)}
    if build:
        workload["build"] = {**(workload.get("build") or {}), **dict(build)}
    config["workload"] = workload
    if options:
        config["options"] = {**(config.get("options") or {}), **dict(options)}
    root = base_dir or Path.cwd()
    result = evaluate_config(config, detail="operation_times", config_dir=root)
    name = str(config["hardware"].get("name") or (Path(str(chip)).stem if not isinstance(chip, Mapping) else "chip"))
    if (result.get("report") or {}).get("ops") is None:         # a partial answer carries its reason, not a step
        raise ValueError(f"roofline: {name} gives no step at this point: {api._why_not(result.get('results') or {})}")
    with bounding() if result["results"].get("bounded_inputs") else nullcontext():
        hw = _load_design_hardware(_hardware_config(config, root))      # the hardware that step was priced on
    return hw, result, name, None


def format_report(rep: Mapping[str, Any]) -> str:
    """Plain-text table of a roofline report (the CLI's output)."""
    def ms(x):
        return "-" if x is None else f"{x * 1e3:.3f}"

    def mj(x):
        return "-" if x is None else f"{round(x * 1e3, 2) + 0.0:.2f}"      # + 0.0: never "-0.00"

    def gb(x):
        return "-" if x is None else f"{x / 1e9:.3f}"

    s = rep["summary"]
    from vlsr.format_notes import said
    formats = said((rep.get("hooks") or {}).get("precision"))
    lines = [f"{rep['model']} on {rep['chip']}: {rep['phase']}, batch {rep['batch']}, context {rep['context']}" + (f", {formats}" if formats else ""),
             f"step {ms(s['step_time_s'])} ms, {mj(s['step_energy_j'])} mJ; gap to the floor {ms(s['time_gap_s'])} ms; "
             f"energy floor {mj(s['energy_floor_j'])} mJ",
             "",
             f"{'level':<14}{'boundary':<34}{'GB/step':>9}{'TB/s':>10}{'pJ/bit':>8}{'t floor ms':>11}"
             f"{'t busy ms':>10}{'E floor mJ':>11}{'E actual mJ':>12}  evidence"]
    if rep.get("rack"):
        k = rep["rack"]
        lines.insert(1, f"{k['gpus']} chips, {k['topology']}, {k['strategy']}, {k['algorithm']}: step {ms(k['step_s'])} ms "
                        f"(chip share {ms(k['compute_s'])}, network {ms(k['comm_s'])}"
                        + (f", pipeline fill and drain {ms(k['bubble_s'])}" if k["bubble_s"] else "")
                        + f"), {k['tokens_per_s']:,.1f} tok/s, "
                        f"scaling efficiency {k['scaling_efficiency']:.1%}; per-chip rows below")
        if k.get("j_per_token"):
            lines.insert(2, f"energy, switch power pro rata to the ports used: {k['j_per_token']:.4g} J/token, "
                            f"{k['rack_power_w'] / 1e3:.2f} kW; whole installed switches: "
                            f"{k['j_per_token_full_switch_power']:.4g} J/token, "
                            f"{k['rack_power_w_full_switch_power'] / 1e3:.2f} kW")
    elif s.get("tokens_per_s"):
        n = rep.get("chips", 1)
        lines.insert(1, f"{n} chip{'s' if n != 1 else ''}: {s['tokens_per_s']:,.1f} tok/s"
                        + (f", {s['j_per_token']:.4g} J/token, {s['power_w']:.1f} W" if s.get("j_per_token") else
                           " (no energy model for this chip)"))
    at = 3 if rep.get("rack") and rep["rack"].get("j_per_token") else 2
    lines.insert(at, f"floor-limited by: {s.get('floor_limited_by', s.get('binding_floor'))} "
                     f"({ms(s['time_floor_s'])} ms: the largest whole-step bytes/bandwidth or FLOPs/peak floor)")
    if s.get("time_bound_by"):
        mg = s.get("time_bound_margin")
        lines.insert(at + 1, f"time-bound by: {s['time_bound_by']} ({ms(s['time_bound_s'])} ms of the step's operations are "
                             f"bound there" + (f", {100 * mg:.0f} % ahead of the next" if mg is not None else "") + ")")
    if warned := ((rep.get("hooks") or {}).get("mapper") or {}).get("warning"):
        lines.insert(1, warned)
    for r in rep["boundaries"]:
        if not r["present"]:
            lines.append(f"{r['level']:<14}{r['name']:<34}{'(none)':>9}  {r['note']}")
            continue
        bw = "-" if not r["bandwidth_bytes_per_s"] else f"{r['bandwidth_bytes_per_s'] / 1e12:.2f}"
        pj = "-" if r["energy_per_bit_j"] is None else f"{r['energy_per_bit_j'] / _PJ:.3f}"
        lines.append(f"{r['level']:<14}{r['name'][:33]:<34}{gb(r['bytes_per_step']):>9}{bw:>10}{pj:>8}"
                     f"{ms(r['time_floor_s']):>11}{ms(r['actual_time_s']):>10}{mj(r['energy_floor_j']):>11}"
                     f"{mj(r['actual_energy_j']):>12}  {r.get('evidence', r['provenance'])}")
        for h in r.get("media") or ():
            lines.append(f"{'':<16}hop: {h['hop']}, {h['medium']}, {h['pj_per_bit']:.2f} pJ/bit ({h['basis']})")
    training = (rep.get("hooks") or {}).get("training")
    if training:
        at_n = (rep.get("rack") or {}).get("phases")
        lines += ["", "passes, ms: " + ", ".join(
            f"{name} {ms(row['compute_s'])} + network {ms(row['comm_s'])}" for name, row in at_n.items()) if at_n else
            "passes: " + ", ".join(f"{name} {ms(row['time_s'])} ms, {mj(row['dynamic_energy_j'])} mJ dynamic"
                                   for name, row in training["passes"].items())]
    lines += ["", f"{'compute unit':<14}{'GFLOP':>10}{'TFLOP/s':>11}{'pJ/FLOP':>9}{'t floor ms':>11}{'t busy ms':>10}"
                  f"{'E floor mJ':>11}{'E actual mJ':>12}  evidence"]
    for c in rep["compute"]:
        pk = "-" if not c["peak_flops_per_s"] else f"{c['peak_flops_per_s'] / 1e12:.2f}"
        pe = "-" if c["energy_per_op_j"] is None else f"{c['energy_per_op_j'] / _PJ:.3f}"
        lines.append(f"{c['unit']:<14}{c['flops_per_step'] / 1e9:>10.3f}{pk:>11}{pe:>9}{ms(c['time_floor_s']):>11}"
                     f"{ms(c['actual_time_s']):>10}{mj(c['energy_floor_j']):>11}{mj(c['actual_energy_j']):>12}"
                     f"  {c.get('evidence', c['provenance'])}")
    b = rep["background"]
    pw = "-" if b["static_power_w"] is None else f"{b['static_power_w']:.1f}"
    lines += ["", f"background: {pw} W x {ms(b['step_time_s'])} ms = {mj(b['energy_j'])} mJ ({b.get('evidence', b['provenance'])})"]
    if b.get("by_component_w"):
        lines.append("  by source: " + ", ".join(f"{k} {v:.3f} W" for k, v in
                                                   sorted(b["by_component_w"].items(), key=lambda kv: -kv[1])))
    if s.get("energy_unattributed_j") is not None:
        lines.append(f"energy not attributed to a row: {mj(s['energy_unattributed_j'])} mJ")
    lines += [f"note: {a}" for a in rep["assumptions"]]
    return "\n".join(lines)
