"""Price every design of predict.py (or those named) at every point with both mappers, in parallel, resuming from the cache.

    OMP_NUM_THREADS=1 python repro/fixed_area/run.py --workers 4 [--phase decode] [--mapper accelforge analytic] [--designs ports tall]"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import study
from predict import SETS


def go(job):
    start = time.time()
    return job, study.point(job[1:]), time.time() - start


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--phase", nargs="*", default=["decode", "prefill"])
    p.add_argument("--batch", nargs="*", type=int, default=[1, 16, 64])
    p.add_argument("--mapper", nargs="*", default=["accelforge", "analytic"])
    p.add_argument("--set", default="designs", choices=list(SETS))
    p.add_argument("--designs", nargs="*")
    p.add_argument("--models", nargs="*", default=list(study.MODELS))
    p.add_argument("--heavy", action="store_true", help="also the prompts of the dense models with AccelForge: over 5 minutes and up to 3 GB each")
    a = p.parse_args()
    DESIGNS = SETS[a.set]
    a.designs = a.designs or list(DESIGNS)
    jobs = [(f"{n}|{mp}", study.design(**DESIGNS[n], mapper=None if mp == "accelforge" else mp), m, ph, b)
            for ph, b in study.POINTS if ph in a.phase and b in a.batch for n in a.designs for mp in a.mapper for m in a.models
            if a.heavy or not (ph == "prefill" and mp == "accelforge" and m != "qwen4_35b_a3b")]
    print(len(jobs), "points", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(go, j) for j in jobs]):
            (name, _, m, ph, b), r, s = f.result()
            print(name, m, ph, b, r.get("refused", "")[:160] or f"{r['tokens'] / r['step_s']:.2f} tok/s {1e3 * r['energy_j'] / r['tokens']:.2f} mJ", f"{s:.0f} s", flush=True)
