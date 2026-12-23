"""Should generation run on last year's accelerator? One request on a server of eight A100s and one of eight H100s: time, dollars and joules.

    python -m vlsr.ideas.library.study_architecture_fleet            # VLSR's answer, a minute
    python -m vlsr.ideas.library.study_architecture_fleet measured   # beside the two servers of Patel et al., ISCA 2024

Prices, request sizes and link rates are the paper's (Tables I and III, Section III). The model is Llama 3.1 70B, which has the layers, width and heads of the
Llama 2 70B they ran and four times its vocabulary.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Tuple

SERVERS = {"A100": ("nvidia_a100_sxm4_80gb", 17.6, 2 / 3), "H100": ("nvidia_h100_sxm", 38.0, 1.0)}        # preset, dollars an hour (Table I), link rate over the H100's 450 GB/s each way
REQUESTS = {"coding": (1500, 13), "conversation": (1020, 129)}                                            # median prompt and output tokens (Section III-A)
MODEL = "llama3_1_70b"


def step(point: Tuple[str, str, int]) -> Dict[str, Any]:
    from vlsr import bundled, rack
    server, phase, context = point
    chip, _, port = SERVERS[server]
    return rack.sweep(bundled.model(MODEL), chip, topology="dgx_h100_nvswitch", strategy="tp", batch=1, context=context, phase=phase, gpus=(8,), port_fraction=port,
                      precision=dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16"))[0]


def answers() -> List[Dict[str, Any]]:
    from concurrent.futures import ProcessPoolExecutor
    points = [(server, phase, prompt + (out // 2 if phase == "decode" else 0)) for server in SERVERS for prompt, out in REQUESTS.values() for phase in ("prefill", "decode")]
    with ProcessPoolExecutor(4) as pool:
        found = dict(zip(points, pool.map(step, points)))
    rows = []
    for server, (_, dollars, _) in SERVERS.items():
        for request, (prompt, out) in REQUESTS.items():
            first, each = found[server, "prefill", prompt], found[server, "decode", prompt + out // 2]
            joules = lambda r: sum(v for k, v in r["energy_j_per_step"].items() if k.startswith("chips"))              # the accelerators alone
            time = first["step_s"] + (out - 1) * each["step_s"]
            rows.append({"server": server, "request": request, "first token, ms": first["step_s"] * 1e3, "each token, ms": each["step_s"] * 1e3, "network in it, ms": each["comm_s"] * 1e3,
                         "request, ms": time * 1e3, "dollars/1000": time / 3600 * dollars * 1e3, "Wh": (joules(first) + (out - 1) * joules(each)) / 3600})
    return rows


def ratios(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """H100 over A100."""
    by = {(r["server"], r["request"]): r for r in rows}
    return [{"request": q, **{k: by["H100", q][k] / by["A100", q][k] for k in rows[0] if k not in ("server", "request", "network in it, ms")}} for q in REQUESTS]


def main(*asked: str) -> None:
    from vlsr.ideas.library.machine_published import show
    rows = answers()
    print("One request, alone on the server\n" + show(rows) + "\n\nH100 over A100\n" + show(ratios(rows)))


if __name__ == "__main__":
    main(*sys.argv[1:])
