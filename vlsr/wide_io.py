"""Wide vertical interface for memory stacked on the logic die (opt-in tier knob ``wide_io``).

A stacked DRAM declared with HBM pins (2,048 DQ at 8 Gb/s) uses about 3 % of its footprint's microbump
sites at 50 um pitch (case_studies/cs3, step 3.2). ``wide_io`` sizes the interface from the footprint instead:

    sites    = footprint area x 10^6 / pitch_um^2                     (bump density at the attachment pitch)
    pg_share = max(2 / k^2 with k = round(150 um / pitch),            (static IR lattice, docs/POWER_DELIVERY.md)
                   2 / (N + 2))                                       (switching noise, pkg_ic/RESULTS.md P2:
                                                                       N = 43-56 signals per P/G pair, microbumps)
    signals  = floor64(sites x signal_fraction x (1 - pg_share))     (DQ lanes per stack, whole 64-bit channels)
    io_bw    = signals x lane_rate / 8
    bandwidth = min(io_bw, core_bandwidth)

When the DRAM core limits (core_bandwidth < io_bw), the pins run at the core's rate,
lane_rate_eff = core_bandwidth x 8 / signals: the Wide I/O practice of matching the interface frequency
to the global bitline bandwidth (Lee et al., "Simultaneous Multi-Layer Access", ACM TACO 12(4) 2015, §2.3).

Inputs (all explicit; none has a default except N and the 150 um lattice pitch, which have sources):
* ``signal_fraction``: share of the footprint's sites given to the memory interface (the rest: the DRAM's
  own supply, TSV keep-outs, mechanical and thermal dummies). A design assumption; state its range.
* ``lane_rate_gbps``: per-pin rate. Public points: Wide I/O 2 0.8 Gb/s per pin (SK hynix, 512 I/Os at
  800 Mb/s, 51.2 GB/s, cdrinfo.com Sep 2014); HBM4 8 Gb/s (JEDEC JESD270-4, the catalog's rate).
* ``core_bandwidth``: what the DRAM core can deliver per stack, bytes/s. Public points: HBM4 core matched to
  its 2,048 x 8 Gb/s pins, 2.048 TB/s (JESD270-4); SMLA's multi-layer access ~4x a layer-at-a-time core
  (Lee et al. 2015, contribution 1); one hybrid-bonded DRAM layer 1.38 TB/s over 602.22 mm^2, 2.29 GB/s/mm^2
  (Niu et al., ISSCC 2022, 29.1).
* ``signals_per_pg_pair``: default 43 (the conservative end of P2's 43-56 for microbumps).
* ``lane_standby`` (optional): ``{w_per_added_dq, source}``. Without it the DRAM standby estimate scales with the
  pseudochannel count the widened pins imply (each added DQ carries a whole HBM pseudochannel's IDD2N share). With
  it, the stack keeps its declared interface's standby and each DQ beyond that interface adds ``w_per_added_dq``
  (vlsr.dram_published_energy.estimated_energy): the extra pins are I/O on the same banks and core, not new
  pseudochannels with their own periphery.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

from vlsr.spec import parse_bandwidth

KEYS = {"signal_fraction", "lane_rate_gbps", "core_bandwidth", "signals_per_pg_pair", "lane_standby", "source",
        "assumptions"}
CHANNEL_BITS = 64                  # the DRAM timing model populates whole 64-bit channels (HBM pseudochannel pairs)
STATIC_LATTICE_UM = 150.0          # docs/POWER_DELIVERY.md: one P/G pair per k x k sites, k = round(150 um / p)


def wide_io_rates(outline_mm: Sequence[float], pitch_um: float, spec: Mapping[str, Any], field: str) -> Dict[str, Any]:
    if not isinstance(spec, Mapping) or set(spec) - KEYS:
        raise ValueError(f"{field}: wide_io takes {sorted(KEYS)}")
    for key in ("signal_fraction", "lane_rate_gbps", "core_bandwidth"):
        if key not in spec:
            raise ValueError(f"{field}.{key}: required (state it with its source or as a labelled assumption)")
    frac = float(spec["signal_fraction"])
    rate = float(spec["lane_rate_gbps"])
    core = float(parse_bandwidth(spec["core_bandwidth"]))
    n_pair = float(spec.get("signals_per_pg_pair", 43))
    if not (0 < frac <= 1 and rate > 0 and core > 0 and n_pair >= 1 and pitch_um > 0
            and all(map(math.isfinite, (rate, core, n_pair, pitch_um)))):
        raise ValueError(f"{field}: signal_fraction in (0, 1], positive finite lane rate, core bandwidth and pitch, "
                         "signals_per_pg_pair at least 1")
    area = float(outline_mm[0]) * float(outline_mm[1])
    sites = area * 1e6 / pitch_um ** 2
    k = max(1, round(STATIC_LATTICE_UM / pitch_um))
    static_share, bounce_share = 2.0 / k ** 2, 2.0 / (n_pair + 2.0)
    pg = max(static_share, bounce_share)
    signals = int(sites * frac * (1.0 - pg)) // CHANNEL_BITS * CHANNEL_BITS
    if signals < CHANNEL_BITS:
        raise ValueError(f"{field}: the footprint leaves fewer than {CHANNEL_BITS} signal sites")
    io_bw = signals * rate * 1e9 / 8
    bandwidth = min(io_bw, core)
    rate_eff = bandwidth * 8 / (signals * 1e9)
    return {"data_io_bits": signals, "lane_rate_gbps": rate_eff, "bandwidth_bytes_per_s": bandwidth,
            "io_bandwidth_bytes_per_s": io_bw, "core_bandwidth_bytes_per_s": core, "sites": sites,
            "pg_share": pg, "static_pg_share": static_share, "bounce_pg_share": bounce_share,
            "limit": "core" if core < io_bw else "pins",
            "statement": (f"wide_io: {area:g} mm^2 x {sites / area:.0f} sites/mm^2 at {pitch_um:g} um x signal "
                          f"fraction {frac:g} x (1 - P/G {pg:.3f} = max(static {static_share:.3f}, bounce "
                          f"{bounce_share:.3f} at {n_pair:g} per pair)) = {signals} DQ; pins {io_bw / 1e12:.3f} TB/s "
                          f"at {rate:g} Gb/s, core {core / 1e12:.3f} TB/s; delivered {bandwidth / 1e12:.3f} TB/s "
                          f"at {rate_eff:.4g} Gb/s per pin ({'core' if core < io_bw else 'pin'}-limited).")}
