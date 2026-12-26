"""The server of ``vlsr traffic`` against the mean wait of M/M/1 and M/D/1, over enough requests for 1%. Two minutes on two cores.  python repro/traffic/queues.py"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from test_traffic import queue  # noqa: E402

N = 400_000


def one(job):
    load, exponential, seed = job
    arrive, prompt, got = queue(load, N, exponential, seed)
    return load, exponential, sum(got.first_s[k] - arrive[k] - prompt[k] / 1000 for k in range(N)) / N


if __name__ == "__main__":
    found = {}
    with Pool(2) as pool:
        for load, exponential, wait in pool.imap_unordered(one, [(l, e, s) for l in (0.3, 0.9) for e in (True, False) for s in range(2 if l < 0.5 else 8)]):
            found.setdefault((load, exponential), []).append(wait)
    for (load, exponential), waits in sorted(found.items()):
        wait, formula = sum(waits) / len(waits), load / (1 - load) * (1 if exponential else 0.5)
        print(f"{'M/M/1' if exponential else 'M/D/1'} at {load}: {len(waits) * N:,} requests wait {wait:.4f} service times, formula {formula:.4f}, {wait / formula - 1:+.2%}")
