"""One chip's step and its share of a 64-chip expert split on the realistic chip, for torus_accounting.py. About a minute each.

usage: python repro/architecture_review/rank_steps.py"""
import json
from concurrent.futures import ProcessPoolExecutor

from points import CHIPS, HERE, MODELS, REAL

CHIP = str(CHIPS / f"{REAL}.yaml")


def step(n):
    from vlsr import arch_scale
    kw = {"strategy": "ep", "n": n} if n > 1 else {"strategy": "tp", "n": 1}
    s = arch_scale.rank_step(str(MODELS["qwen4"]), CHIP, batch=16, context=4096, phase="decode", **kw)
    s.pop("ops", None)
    return n, s


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        out = {str(n): s for n, s in pool.map(step, (1, 64))}
    (HERE / "rank_steps.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print({k: (v["step_s"], v["energy_j_per_step"], v["static_w"]) for k, v in out.items()})
