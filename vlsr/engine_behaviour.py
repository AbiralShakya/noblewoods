"""The engine's behaviour version and the effective lowering choices, folded into every persistent cache key.

A cached simulator result (an anchor, a stored point) is only valid for the engine behaviour that produced it. The
spec hash covers what a chip spec states; it does not cover a default that changed inside the engine. So:

* ``ENGINE_BEHAVIOUR`` is bumped whenever a default lowering or an evaluator rule changes what a run returns for an
  unchanged spec. Its history says what each bump changed.
* ``effective_choices`` are the lowering choices a run uses after defaults (``BuildOptions`` fields whose default
  changed or may change), so a run that states one explicitly and a run that inherits it as a default key the same
  way only when they lower the same way.

``tag(...)`` gives the suffix every cache key carries ("-v2-l<hash>"); old entries without it simply miss.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional

# Results stored as version 6 before the merge into vlsr were made with a different attention-softmax multiply count (one
# per output element; here one per probability), so they are close to, not identical to, what this engine returns.
ENGINE_BEHAVIOUR = 12
HISTORY = {
    1: "everything before Dec 20 2026 15:00 EST: fp32 matmuls on arrays without fp32 widened and split every operand "
       "(now fp32_matmul_lowering=legacy_resplit); the GDN q/k l2norm a separate pass (now gdn_qk_l2norm=separate_pass)",
    2: "Dec 20 2026: fp32_matmul_lowering=dtype (e98722d) and gdn_qk_l2norm=in_kernel (3f6d207) are the defaults",
    3: "Dec 20 2026: AccelForge joined kernels overlap the stream with compute when two waves fit in local SRAM, or "
       "with double-buffered PE registers (staged), instead of serial service (fb3bfea)",
    4: "the folded BF16 64x64 mesh records (2c16d5d) on their own branch; no stored result was made as version 4",
    5: "Dec 21 2026 (cloud-backward): backward passes only. A residual add's backward is no kernel (autograd hands one "
       "gradient to both inputs), and a fused attention_bwd kernel loads each input once. Qwen3-0.6B backward on the A100 "
       "at 4,096 tokens: HBM 39.28 -> 36.70 GB, 96.90 -> 96.04 ms. Pipeline and other attention layers rebuild their scores inside that "
       "kernel, and Gated DeltaNet's backward has both gradients of each chunk product (it had one). Forward, serving "
       "and optimizer results are unchanged",
    6: "Dec 21 2026 (cloud-rack): rack energy has a new line, the installed lanes that stay on (lanes_idle_j); rack times "
       "and every other line are unchanged. One-chip results are unchanged. rack gains port_fraction (default 1)",
    # 7 was never merged under that number; its change is 9.
    8: "Dec 23 2026 (use-circuits): energy, and time only where a power limit holds the clock (B200 prefill 0.8% slower). HBM3, HBM3E and HBM4 carry random data: +0.577 pJ a bit in the stack, read and written, and on "
       "H100, B200, B300 and MI300X +0.207 a bit read for the DRAM's pins, a write energy of its own (1.70 + 0.577, it was the read's) and the opened row. "
       "accuracy.hbm_data: zeros gives the old transfer. nw45_vlsr_realistic, Qwen3-8B decode, 16 users: 232.1 -> 237.1 mJ a token at 263.0 tokens/s",
    9: "Dec 23 2026: a die over its power or junction limit runs at the fastest clock that meets it, to 1/128, and no longer at the next halving "
       "(now accuracy.clock_search=halving). A die within its limits, and a board whose limit is stated in its preset, are unchanged",
    10: "Dec 23 2026: energy of our own chips below 50 C. SRAM leakage at 25 C is 0.81 of what it is at 50 C and not 1.17: two of the five sampled macros carried a "
        "current that falls with temperature and is not leakage. nw45_vlsr_realistic at 25 C draws 0.60 W less: Qwen3-8B decode, 16 users, 243.5 -> 241.2 mJ a token. "
        "Also the compute energy of H100 (-0.3%), B200 and the B300 files that borrow from it (-0.5%), split again from the power limit after the change of 8",
    11: "Dec 25 2026: a matrix kernel that widens or scales its own operands (format recipes) pays a matrix kernel's launch, 7.7 us on the A100 preset, and no longer a scalar "
        "kernel's 16.9. Only runs that charge launches and use a quantized recipe change",
    12: "Dec 26 2026: our own designs, where recurrent state or caches fill a memory on the die. The step is priced with them placed first, as before, and with working buffers and partial sums "
        "placed first, and the faster is kept (vlsr/working_room.py). nw45_vlsr_realistic, Qwen4-35B-A3B decode, 16 users: 305.6 -> 337.6 tokens/s; nw45_vlsr3 changes by 0.1%",
}
# BuildOptions fields that select a lowering; their defaults are read from BuildOptions itself.
LOWERING_FIELDS = ("fp32_matmul_lowering", "gdn_qk_l2norm")


def default_choices() -> Dict[str, Any]:
    from workloads.builders import BuildOptions
    opts = BuildOptions()
    return {k: getattr(opts, k) for k in LOWERING_FIELDS}


def effective_choices(stated: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Defaults, overridden by the build options a run states (workload.build or a chip spec's choices)."""
    out = default_choices()
    for k in LOWERING_FIELDS:
        if stated and stated.get(k) is not None:
            out[k] = stated[k]
    return out


def tag(choices: Optional[Mapping[str, Any]] = None) -> str:
    c = dict(choices or effective_choices())
    digest = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]
    return f"-v{ENGINE_BEHAVIOUR}-l{digest}"


def provenance(choices: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    return {"engine_behaviour": ENGINE_BEHAVIOUR, "lowering": dict(choices or effective_choices()),
            "cache_tag": tag(choices)}
