"""Importance sampling against plain counting, where plain counting can still see the failures: the StrongARM latch of comparator.py at two sigma of input.

    python repro/ideas_circuits/sampling.py [OUT.json]         about a minute
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comparator import TYPICAL, deck                          # noqa: E402
from vlsr.ideas.characterize import Mismatch, failure         # noqa: E402

if __name__ == "__main__":
    how, early = dict(input=0.0844, cm=0.9, look="1.035n"), lambda v: v["early"]
    m = Mismatch(deck(1.0, timed=False), early, TYPICAL, **how)
    n = 1500
    wrong = int((np.array(m.many(np.random.default_rng(11).standard_normal((n, len(m.names))))) < 0).sum())
    f = failure(deck(1.0, timed=False), early, TYPICAL, samples=200, **how)
    print(f"counted {wrong} of {n}: {wrong / n:.2%} +- {math.sqrt(wrong) / n:.2%}; importance sampling {f.probability:.2%} +- {f.probability * f.error:.2%} from {f.simulations} runs, nearest failure {f.sigmas:.2f} sigma")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({"counted": wrong, "of": n, "importance": f.__dict__}, indent=1) + "\n")
