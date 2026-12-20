"""Cross-kernel weight prefetch (opt-in, ``options.weight_prefetch``).

The evaluator runs kernels one after another, so while a vector-only kernel runs the HBM path
(device, controller, bus) sits idle. With this option a prefetch engine streams the weights of the
next HBM-bound kernel from the source level (HBM) into a staging level (on-die SRAM) during the idle
HBM time of the kernels before it; the target kernel then reads those bytes from the staging level
instead of the source, and its source-path time shrinks.

Assumptions (every one is a policy of this option, recorded in ``Report.options``):

1. **Targets.** A target is a kernel whose time is set by the source path: its largest source-path
   term (``memory:<source>`` or ``link:<name>`` on the source's link path) exceeds every other term.
   Only bytes of tensors of class ``weight`` that the kernel reads from the source are prefetched
   (no KV cache, state, activations or embedding rows: those are written during the step or
   addressed by data).
2. **Dependencies.** Weights at fixed addresses can stream at any time. A target containing a
   ``gather`` op reads rows chosen by data (MoE experts picked by the router): its window opens only
   after every kernel it depends on (``_Kernel.deps``) has finished.
3. **One buffer, in order.** The staging buffer serves one target at a time, in program order: the
   window of target j is the kernels strictly after the previous target and strictly before j
   (and after j's dependency gate). Windows are therefore disjoint and each kernel's idle time is
   claimed at most once.
4. **Idle time.** In window kernel i the engine may stream for ``dur_i - max(source-path terms_i,
   staging-level term_i)``: only while neither the source path nor the staging SRAM port is used by
   the kernel itself (no sharing inside a kernel; conservative).
5. **Rate.** The prefetch stream runs at the target's own effective source-path rate
   (source bytes of j / largest source-path term of j: device stream, controller and bus limits
   included), capped by the staging level's bandwidth.
6. **Capacity.** At most ``staging_bytes`` are in flight per target (default: the staging level's
   capacity left after residency, staging copies and scratch).
7. **How much.** Only what shortens the target is fetched: p = min(needed, capacity, weight bytes,
   rate x window idle), needed = min(B_j (1 - rest_j / h_j), (h_j - s_j) / (h_j / B_j + 1 / bw_stg)),
   where h_j is the source-path term, rest_j the largest other term, s_j the staging term and B_j the
   kernel's source bytes (the second bound stops where reading the staged copy would bind instead).
8. **Target time.** The source-path terms scale by (1 - p/B_j); the staging term grows by
   p / staging bandwidth (reading the staged copy); the kernel time drops by
   h_j - max(h_j', rest_j') and never below its other terms.
9. **Energy.** Each prefetched byte is written once into the staging level and each useful one read
   once from it: 8 x ``energy_pj_per_bit`` of the staging level per write and per read. Prefetch hides
   latency; it does **not** reduce source (HBM) energy: every useful byte still crosses the device,
   controller and bus once (earlier), so their energy is unchanged, and every wasted byte (below)
   adds one source read plus the link path and one staging write. Charged to the target kernel.
   Computed at the nominal clock (first pricing).
10. **Speculative gathers and hit rate h** (``speculate_gathers: true``, ``hit_rate``; non-speculative
   targets have h = 1). The rows a gather will read are only known after its gating op, so a speculative
   engine fetches a predicted set of which a fraction h is used. ``hit_rate`` is an input (to be measured
   from routing traces). Two standard models, chosen by ``speculation``:

   * ``overfetch`` (default): fetch a superset large enough that every row the kernel reads is staged;
     to stage u useful bytes the engine moves f = u / h (at most W / h), wasting f - u = u (1 - h) / h.
   * ``demand``: fetch a predicted set the size of the real one (f <= W); u = h f of it is used, and
     the misses (the remaining W - u of the target's bytes) are fetched on demand after the gating op,
     so their source-path time stays on the target kernel (exposed). Wasted = f - u = (1 - h) f.

   In both, **every fetched byte occupies the source path**: the window's idle source time must carry f,
   not u (u = h x rate x idle at most), and the staging capacity must hold f. Wasted bytes cost HBM
   time as well as energy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

WEIGHT_CLASSES = ("weight",)
SPECULATION_MODES = ("overfetch", "demand")
LAST: Dict[str, Any] = {}          # summary of the latest application (for drivers that keep no Report)


@dataclass
class PrefetchConfig:
    source: str = "hbm"
    staging: str = "sram"
    staging_bytes: Optional[float] = None
    speculate_gathers: bool = False
    hit_rate: float = 1.0
    speculation: str = "overfetch"
    classes: Tuple[str, ...] = WEIGHT_CLASSES

    @classmethod
    def parse(cls, value: Any) -> Optional["PrefetchConfig"]:
        if value in (None, False):
            return None
        if value is True:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError("options.weight_prefetch: expected true or a mapping {source, staging, staging_bytes}")
        unknown = set(value) - {"source", "staging", "staging_bytes", "enabled",
                                "speculate_gathers", "hit_rate", "speculation", "classes"}
        if unknown:
            raise ValueError(f"options.weight_prefetch: unknown keys {sorted(unknown)}")
        if value.get("enabled", True) is False:
            return None
        hr = float(value.get("hit_rate", 1.0))
        if not (0.0 < hr <= 1.0):
            raise ValueError("options.weight_prefetch.hit_rate must be in (0, 1]")
        mode = value.get("speculation", "overfetch")
        if mode not in SPECULATION_MODES:
            raise ValueError(f"options.weight_prefetch.speculation must be one of {SPECULATION_MODES}")
        classes = tuple(value.get("classes", WEIGHT_CLASSES))
        return cls(source=value.get("source", "hbm"), staging=value.get("staging", "sram"),
                   staging_bytes=value.get("staging_bytes"),
                   speculate_gathers=bool(value.get("speculate_gathers", False)),
                   hit_rate=hr, speculation=mode, classes=classes)


@dataclass
class PrefetchPlan:
    """Result of one application at one clock."""
    targets: List[Dict[str, Any]] = field(default_factory=list)
    bytes_total: float = 0.0        # useful bytes (served to the target from staging)
    fetched_total: float = 0.0      # all bytes moved over the source path (useful + wasted)
    saved_s: float = 0.0


def _source_terms(terms: Mapping[str, float], source_keys: Sequence[str]) -> float:
    return max((float(terms.get(k, 0.0)) for k in source_keys), default=0.0)


def plan(durations: Sequence[float], terms: Sequence[Mapping[str, float]], *,
         source_bytes: Sequence[float], weight_bytes: Sequence[float], gate: Sequence[int],
         source_keys: Sequence[str], staging_key: str, staging_bw: float, capacity: float,
         hit: Optional[Sequence[float]] = None, mode: str = "overfetch"
         ) -> Tuple[List[float], List[Dict[str, float]], PrefetchPlan]:
    """Pure planning step (no evaluator types), unit-testable.

    durations[i], terms[i]: kernel i's priced time and terms. source_bytes[i]: bytes kernel i moves at
    the source level; weight_bytes[i]: the part that is prefetchable weights. gate[i]: index of the last
    kernel the window of i must wait for (-1 = none). hit[i]: fraction of kernel i's fetched bytes it uses
    (1 for weights at fixed addresses; the speculative hit rate otherwise); mode: "overfetch" or "demand"
    (module docstring, item 10). Every fetched byte f, useful or not, occupies the source path in the
    window and the staging capacity; the target's source terms shrink only by the useful u = hit x f.
    Returns new durations, new terms, the plan."""
    if mode not in SPECULATION_MODES:
        raise ValueError(f"mode must be one of {SPECULATION_MODES}")
    n = len(durations)
    new_d = list(durations)
    new_t = [dict(t) for t in terms]
    idle = []
    for i in range(n):
        h = _source_terms(terms[i], source_keys)
        s = float(terms[i].get(staging_key, 0.0))
        idle.append(max(0.0, float(durations[i]) - max(h, s)))
    out = PrefetchPlan()
    prev_target = -1
    for j in range(n):
        h = _source_terms(terms[j], source_keys)
        B, W = source_bytes[j], weight_bytes[j]
        if h <= 0 or B <= 0 or W <= 0:
            continue
        rest = max((float(v) for k, v in terms[j].items()
                    if k not in source_keys and k != "memory_completion"), default=0.0)
        if h <= rest:
            continue
        rate = min(B / h, staging_bw) if staging_bw else B / h
        needed = B * (1.0 - rest / h)
        if staging_bw:                                 # balance: h (1 - p/B) = s + p / staging_bw
            s0 = float(terms[j].get(staging_key, 0.0))
            needed = min(needed, max(0.0, (h - s0) / (h / B + 1.0 / staging_bw)))
        lo = max(prev_target, gate[j])
        window = list(range(j - 1, lo, -1))            # nearest first: shortest staging residency
        room = rate * sum(idle[i] for i in window)     # bytes the idle source path can carry
        hj = 1.0 if hit is None else float(hit[j])
        if not 0.0 < hj <= 1.0:
            raise ValueError("hit rates must be in (0, 1]")
        f_cap = W / hj if mode == "overfetch" else W   # overfetch stages all W; demand fetches a W-sized guess
        f = min(needed / hj, f_cap, capacity, room)    # fetched bytes: all of them use source time and capacity
        p = hj * f                                     # useful bytes
        prev_target = j
        if p <= 0:
            continue
        left = f / rate
        for i in window:                               # claim idle time, nearest kernel first
            take = min(idle[i], left)
            idle[i] -= take
            left -= take
            if left <= 0:
                break
        frac = 1.0 - p / B
        for k in source_keys:
            if k in new_t[j]:
                new_t[j][k] = float(new_t[j][k]) * frac
        stage_read = p / staging_bw if staging_bw else 0.0
        new_t[j][staging_key] = float(new_t[j].get(staging_key, 0.0)) + stage_read
        h2 = h * frac
        rest2 = max(rest, float(new_t[j][staging_key]))
        cut = max(0.0, h - max(h2, rest2))
        new_d[j] = float(durations[j]) - cut
        out.targets.append(dict(index=j, bytes=p, fetched=f, wasted=f - p, hit=hj, saved_s=cut,
                                window=len(window), gated=gate[j] >= 0))
        out.bytes_total += p
        out.fetched_total += f
        out.saved_s += cut
    return new_d, new_t, out


class WeightPrefetch:
    """Binds the pure plan to an evaluation: kernels, levels, residency."""

    def __init__(self, hw, wl, kernels, cfg: PrefetchConfig, *, free_bytes: Mapping[str, float], level, link_path):
        self.cfg = cfg
        src, stg = level(hw, cfg.source), level(hw, cfg.staging)
        self.source_keys = (f"memory:{src.name}", *(f"link:{name}" for name in link_path(src)))
        self.staging_key = f"memory:{stg.name}"
        self.staging_bw = float(stg.bandwidth_bytes_per_s or 0.0)
        self.capacity = float(cfg.staging_bytes if cfg.staging_bytes is not None
                              else max(0.0, free_bytes.get(stg.name, 0.0)))
        # A wasted byte costs one source read plus every link on the source's path (the same path a useful
        # byte takes; useful bytes cost nothing extra there, they only cross it earlier).
        links = getattr(hw, "links", {}) or {}
        self.path_pj_per_byte = {f"link:{name}": 8 * float(getattr(links.get(name), "energy_pj_per_bit", None) or 0.0)
                                 for name in link_path(src)}
        self.source_pj_per_byte = 8 * float(src.energy_pj_per_bit or 0.0)
        self.pj_per_byte = 2 * 8 * float(stg.energy_pj_per_bit or 0.0)   # one write + one read
        tensors = wl.tensors()
        self.source_bytes, self.weight_bytes, self.gate, self.is_speculative = [], [], [], []
        for k in kernels:
            per_t = k.access.get(src.name, {})
            self.source_bytes.append(sum(tr.bytes for tr in per_t.values()))
            self.weight_bytes.append(sum(tr.bytes for t, tr in per_t.items()
                                         if t in tensors and tensors[t].cls in cfg.classes))
            indexed = any(wl.ops[i].kind == "gather" for i in k.ops)
            spec = indexed and cfg.speculate_gathers
            self.is_speculative.append(spec)
            self.gate.append(-1 if spec else (max(k.deps) if indexed and k.deps else -1))
        self.kernels = kernels
        self.charged = False
        self.last: Optional[PrefetchPlan] = None

    def apply(self, durs, all_terms, bounds, dyn: Dict[str, float]):
        hit = [self.cfg.hit_rate if spec else 1.0 for spec in self.is_speculative]
        new_d, new_t, p = plan(durs, all_terms, source_bytes=self.source_bytes, weight_bytes=self.weight_bytes,
                               gate=self.gate, source_keys=self.source_keys, staging_key=self.staging_key,
                               staging_bw=self.staging_bw, capacity=self.capacity, hit=hit,
                               mode=self.cfg.speculation)
        rows = []
        for i, (old, t) in enumerate(zip(all_terms, new_t)):
            if new_d[i] == durs[i] and t == dict(old):
                rows.append(old)
                continue
            row = type(old)(t, old.clock_reservations, old.transfer_service) if hasattr(old, "clock_reservations") \
                else t
            rows.append(row)
            if bounds is not None:
                bounds[i] = max(((k, v) for k, v in t.items() if k != "memory_completion"),
                                key=lambda kv: kv[1], default=(bounds[i], 0))[0]
        if not self.charged:                       # energy once, at the first (nominal) pricing
            key = self.staging_key
            src_key = self.source_keys[0]
            wasted_total = 0.0
            for tgt in p.targets:
                idx = tgt["index"]
                useful_b = tgt["bytes"]
                # Wasted bytes (overfetch: u (1 - h) / h; demand: (1 - h) f) were planned against source
                # time in plan(); here they pay one source read + link path and one staging write each.
                wasted_b = tgt["wasted"]
                wasted_total += wasted_b
                e_stg = (useful_b * self.pj_per_byte + wasted_b * (self.pj_per_byte * 0.5)) * 1e-12
                e_src = wasted_b * self.source_pj_per_byte * 1e-12
                k = self.kernels[idx]
                k.energy[key] = k.energy.get(key, 0.0) + e_stg
                dyn[key] = dyn.get(key, 0.0) + e_stg
                if e_src > 0:
                    k.energy[src_key] = k.energy.get(src_key, 0.0) + e_src
                    dyn[src_key] = dyn.get(src_key, 0.0) + e_src
                for lk, pj in self.path_pj_per_byte.items():
                    e_lk = wasted_b * pj * 1e-12
                    if e_lk > 0:
                        k.energy[lk] = k.energy.get(lk, 0.0) + e_lk
                        dyn[lk] = dyn.get(lk, 0.0) + e_lk
            self.charged = True
            self.wasted_bytes = wasted_total
            self.energy_j = (p.bytes_total * self.pj_per_byte
                             + wasted_total * (self.pj_per_byte * 0.5 + self.source_pj_per_byte
                                               + sum(self.path_pj_per_byte.values()))) * 1e-12
        self.last = p
        LAST.clear(); LAST.update(self.summary())
        return new_d, rows

    def summary(self) -> Dict[str, Any]:
        p = self.last or PrefetchPlan()
        return {"source": self.cfg.source, "staging": self.cfg.staging, "staging_bytes": self.capacity,
                "staging_bandwidth_bytes_per_s": self.staging_bw, "staging_pj_per_byte": self.pj_per_byte,
                "targets": len(p.targets), "gated_targets": sum(t["gated"] for t in p.targets),
                "speculation": self.cfg.speculation, "hit_rate": self.cfg.hit_rate,
                "bytes": p.bytes_total, "fetched_bytes": p.fetched_total,
                "wasted_bytes": getattr(self, "wasted_bytes", 0.0), "saved_s": p.saved_s, "energy_j": getattr(self, "energy_j", 0.0)}
