"""One product on two arrays at once, cut so that both end together.

    from vlsr.ideas import compare
    from vlsr.ideas.library.machine_five import two_arrays
    from vlsr.ideas.library.machine_two_units import share
    print(compare(share("mlp.*|.*proj", 0.8), "smollm2_135m", two_arrays(), phase="prefill", batch=1, context=1024))

The rows of a product are independent, so a part of them can run on the other array. Both parts read the whole matrix, once each: on a memory-bound product
this costs more than it saves, and the comparison says so.
"""
from vlsr.ideas import Idea
from vlsr.ideas.library.machine_five import SCORES, WEIGHTS
from vlsr.ideas.memory import dataflow, split


def share(ops: str, first: float) -> Idea:
    def chip(spec):
        spec = dataflow(spec, rf"({ops})\.first", WEIGHTS, unit="weights")
        return dataflow(spec, rf"({ops})\.second", SCORES, unit="scores")
    return Idea(f"{first:.0%} of the rows on one array, the rest on the other", step=lambda s: split(s, ops, "M", {"first": first, "second": 1 - first}, granule=64), chip=chip,
                assumes=("The parts start together and the product ends with the later one.",))
