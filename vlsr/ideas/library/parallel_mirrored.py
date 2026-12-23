"""Balanced causal ring with whole chunks (arXiv:2411.01783, "Load Balanced Sharding"): cut the prompt in 2 P chunks and give rank r the r-th from each end.

A late chunk sees much and its early partner little, so every rank has the same work in every round, and tokens stay in chunks of S / 2P instead of being dealt one by one."""
from vlsr.ideas import Idea
from vlsr.ideas.library.parallel_context import rotate
from vlsr.ideas.parallel import split
from vlsr.ideas.schedule import Attention, Cluster, Schedule


def mirrored_ring(layer: Attention, machine: Cluster) -> Schedule:
    P = machine.chips
    chunk = layer.tokens // (2 * P)
    own = [(range(r * chunk, (r + 1) * chunk), range((2 * P - 1 - r) * chunk, (2 * P - r) * chunk)) for r in range(P)]
    return rotate("mirrored ring", layer, own, rounds=P, wraps=True)


IDEA = Idea("4 chips, mirrored ring", step=lambda s: split(s, context=4, how=mirrored_ring), source="arXiv:2411.01783",
            assumes=("the prompt divides into 8 equal chunks", "attention skips every pair the mask hides"))
