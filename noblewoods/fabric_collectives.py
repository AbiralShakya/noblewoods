"""Two-level collectives for contiguous groups of independent package ranks."""
from dataclasses import dataclass

from noblewoods.backends import register_backend
from noblewoods.backends.builtin import AlphaBeta, alpha_beta
from noblewoods.mappers.base import EvaluationError

# Use the evaluator unit conventions for link-energy accounting.
from noblewoods.evaluate import BITS_PER_BYTE, PJ
from noblewoods.spec import Interconnect


@dataclass(frozen=True)
class LinkCost:
    name: str
    seconds: float
    wire_bytes: float
    energy_j: float


class Hierarchy(AlphaBeta):
    name = "fabric_hierarchy"
    model = "two-level intra-package/inter-package collectives with concurrent outer rank stripes"

    def link_costs(self, op, payload, ranks, interconnect, system=None, stack=None):
        if stack:
            raise EvaluationError("the hierarchical fabric does not use single-tier calibrated collective stacks")
        config = system.collective_hierarchy
        local = config["ranks_per_package"]
        inside = Interconnect(**config["within"])
        kind = op.collective
        steps = []

        def add(label, operation, group, size, link):
            if group <= 1:
                return
            time = alpha_beta(operation, size, group, link)
            steps.append(LinkCost(label, time["time_s"], time["wire"],
                                  time["wire"] * BITS_PER_BYTE * PJ * link.energy_pj_per_bit))

        if kind == "p2p":
            # Without a rank-coordinate pair, price the worst physical route.
            outside = interconnect if ranks > local else inside
            add("between" if ranks > local else "within", kind, ranks, payload, outside)
        elif ranks <= local:
            add("within", kind, ranks, payload, inside)
        elif ranks % local:
            raise EvaluationError(f"{ranks} collective ranks do not fill a {local}-rank package group")
        else:
            outer = ranks // local
            if kind == "all_reduce":
                add("within", "reduce_scatter", local, payload, inside)
                add("between", "all_reduce", outer, payload / local, interconnect)
                add("within", "all_gather", local, payload, inside)
            elif kind == "reduce_scatter":
                add("within", kind, local, payload, inside)
                add("between", kind, outer, payload / local, interconnect)
            elif kind == "all_gather":
                add("between", kind, outer, payload / local, interconnect)
                add("within", kind, local, payload, inside)
            elif kind == "all_to_all":
                raise EvaluationError("inter-package hierarchical all-to-all needs an explicit rank routing model")
            else:
                raise EvaluationError(f"unsupported hierarchical collective {kind!r}")
        self.last_source = self.model
        return steps

    def collective_time(self, op, nccl_bytes, npus, interconnect, system=None, stack=None):
        return sum(c.seconds for c in self.link_costs(op, nccl_bytes, npus, interconnect, system, stack))


def register():
    register_backend("collective", Hierarchy.name, Hierarchy)
