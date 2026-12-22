"""Opt-in kernel count per IR op for GPU presets (hardware meta ``kernel_counts``).

The B300 run (validation/gpu_blackwell, run 20261217_210015) showed that a real stack's kernel granularity differs from
VLSR' op granularity, and the per-kernel floor (ComputeUnit.min_kernel_us) is paid per *launched* kernel:
* transformers' routed MoE is a per-expert loop: 23.7 us per expert at b1 and b16, ~5 kernels per expert plus index
  and scatter kernels (RESULTS.md s1, F1);
* fla's GDN recurrent step is one fused kernel for state decay, kv memory, delta, state update and readout.

Each rule sets the launched-kernel count of the kernels whose op names match (layer prefix ``L<n>.`` stripped):
    meta:
      kernel_counts:
        rules:
          - {match: "experts\\.(gate_up|down)", per: instances}          # one GEMM per expert instance (op.count)
          - {match: "experts\\.act", per: experts, kernels: 1}           # per touched expert (layer's experts.select rows)
          - {match: "experts\\.select", per: experts, kernels: 3}       # per-expert index / where / scatter
          - {fuse: "state_decay|kv_mem|delta|state_update|readout|state_store", kernels: 1}  # one kernel per layer group
          - {match: "router_topk", kernels: 4}                           # softmax, topk, sum, divide
``per: instances`` = kernels x op.count; ``per: experts`` = kernels x the same layer's experts.select gather rows;
``fuse``: the first matching op of each layer carries ``kernels``, the rest launch none (their modelled time is kept;
only the per-kernel floor and launch are shared)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping

LAST: Dict[str, Any] = {}
_LAYER = re.compile(r"^(L\d+\.)")


def _split(name: str):
    m = _LAYER.match(name)
    return (m.group(1), name[m.end():]) if m else ("", name)


def counts(op_names: List[str], op_counts: List[float], gather_rows: List[float], spec: Mapping[str, Any],
           unused: List[str] | None = None) -> List[float]:
    """Launched kernels per op (None = rule-free, keep 1). ``unused`` collects the rules that set no op's count: on the
    stack a file was measured on, that is a rule whose op was renamed."""
    rules = list(spec.get("rules", []))
    experts: Dict[str, float] = {}
    for name, rows in zip(op_names, gather_rows):
        layer, base = _split(name)
        if base == "experts.select" and rows:
            experts[layer] = float(rows)
    out: List[Any] = [None] * len(op_names)
    seen_fuse = set()
    fired = set()
    for i, name in enumerate(op_names):
        layer, base = _split(name)
        for ri, r in enumerate(rules):
            if "fuse" in r and re.fullmatch(r["fuse"], base):
                fired.add(ri)
                out[i] = 0.0 if (layer, ri) in seen_fuse else float(r.get("kernels", 1))
                seen_fuse.add((layer, ri))
                break
            if "match" in r and re.fullmatch(r["match"], base):
                fired.add(ri)
                n = float(r.get("kernels", 1))
                if r.get("per") == "instances":
                    n *= max(float(op_counts[i] or 1), 1.0)
                elif r.get("per") == "experts":
                    n *= experts.get(layer, 1.0)
                out[i] = n
                break
    if unused is not None:
        unused.extend(r.get("fuse") or r.get("match") for ri, r in enumerate(rules) if ri not in fired)
    return out


def apply(hw, wl, kernels) -> None:
    """Set each IR kernel's extra_kernels from the rules (a kernel of several fused ops takes their sum)."""
    LAST.clear()
    spec = (getattr(hw, "meta", None) or {}).get("kernel_counts")
    if not spec:
        return
    ops = wl.ops
    per_op = counts([o.name for o in ops], [getattr(o, "count", 1) for o in ops],
                    [getattr(o, "gather_rows", 0.0) or 0.0 for o in ops], spec, unused := [])
    changed = 0
    for k in kernels:
        vals = [per_op[i] for i in k.ops]
        if all(v is None for v in vals):
            continue
        n = sum(1.0 if v is None else v for v in vals) if len(vals) > 1 else vals[0]
        k.extra_kernels = n - 1.0
        changed += 1
    LAST.update(unused_rules=unused, kernels_changed=changed, kernels_per_step=sum(k.n_kernels for k in kernels))
