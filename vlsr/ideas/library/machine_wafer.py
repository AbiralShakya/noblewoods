"""A wafer has distances: on a mesh, a product waits for its input to cross the cores and for its sums to come back.

    from vlsr.ideas import compare
    from vlsr.ideas.library.machine_wafer import distance
    print(compare(distance(360), "llama3_1_8b", "cerebras_wse3", batch=1, context=4096, build={"sampling_implementation": "gumbel_max"}))

The preset reads every core's SRAM at the sum of all local rates. The idea adds the mesh and says how a product is laid out on ``side`` x ``side`` cores:
the matrix stays, the input goes down the columns, partial sums go along the rows. A layer has its own region; one request visits them in turn.
"""
from vlsr.ideas import Idea
from vlsr.ideas.machine import add, mesh
from vlsr.ideas.memory import dataflow, hardware, with_hardware


def lay_out(chip, side: int, memory: str, network: str, products: int, carried="auto"):
    """Every product and every row reduction of a step on a square of cores that own all the memory."""
    chip = dataflow(chip, ".*", [
        {"level": memory, "remote": True, "keep": ["A", "C"], "spread": [["N", f"min(N, {side})", "y"], ["K", f"min(K, {side})", "x"]], "via": network},
        {"level": memory, "for": [["G", "rest"], ["M", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["K", f"min(K, {products})"]]}], carried=carried)
    return dataflow(chip, ".*(norm|softmax).*", [                      # S: the sum of a row, T: the same number going back to every core of the row
        {"level": memory, "remote": True, "keep": ["S", "T"], "spread": [["N", f"min(N, {side})", "x"], ["M", f"min(M, {side})", "y"]], "via": network},
        {"level": memory, "for": [["M", "rest"], ["N", "rest"]], "spread": [["N", f"min(N, {products})"]]}], kind="vector")


def distance(side: int, reduce: str = "two_phase") -> Idea:
    def chip(spec):
        hw = hardware(spec)
        hw.setdefault("meta", {})["node_nm"] = 5                       # Hot Chips 2024, slide 29: TSMC 5 nm
        cores = hw["compute"][0]["count"]
        spec = add(with_hardware(spec, hw), mesh("fabric", side, side, bytes_per_clock=4, stop_mm=(46225 / cores) ** 0.5, ramp=2, reduce=reduce), through=[])
        return lay_out(spec, side, hw["memory"][0]["name"], "fabric", int(hw["compute"][0]["vector_rates"]["fma"]))
    return Idea(f"a mesh between the cores, {side} x {side} a layer", chip=chip,
                source="arXiv:2404.15888 (router and ramp clocks), arXiv:2502.04563 (layout), Hot Chips 2024 (32 bits a link)",
                assumes=("Router and ramp clocks were found on the WSE-2.", "Moving a layer's output to the next region is not counted.", "The inputs of q, k and v stay in the cores after the first of them."))
