"""The keys stay where they are and the queries travel (pass-Q of arXiv:2411.01783): cheap when a long cached prompt meets a short question, since what moves goes with the queries.

Written from "Write your own schedule" in docs/results/ideas_parallel.md, as a check of that page. Each rank holds parts of everyone's outputs, which go home at the end and are merged there."""
from vlsr.ideas.schedule import Attend, Attention, Cluster, Phase, Schedule, Send


def travelling_queries(layer: Attention, machine: Cluster) -> Schedule:
    P = machine.chips
    own = [range(r, layer.tokens, P) for r in range(P)]
    phases = []
    for j in range(P):                      # in round j rank r works on the queries of rank r - j
        work = [Attend(r, own[(r - j) % P], own[r]) for r in range(P)]
        on = [Send(r, (r + 1) % P, "q", own[(r - j) % P]) for r in range(P)] if j + 1 < P else []
        phases.append(Phase(f"round {j}", on, work))
    home = [Send(r, (r - j) % P, "out", own[(r - j) % P]) for r in range(P) for j in range(1, P)]
    return Schedule("travelling queries", layer, own, [*phases, Phase("outputs home", home)])
