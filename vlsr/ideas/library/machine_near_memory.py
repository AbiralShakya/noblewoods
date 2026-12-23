"""Attention beside the DRAM: keys and values do not cross the interface.

    from vlsr.ideas import compare
    from vlsr.ideas.library.machine_five import two_arrays
    from vlsr.ideas.library.machine_near_memory import attention_below
    print(compare(attention_below(), "llama3_1_8b", two_arrays(), batch=1, context=4096))

SIMD and a scratchpad go on the base die of the HBM stacks, where the DRAM's own vias carry ``vias`` times what the pins do. The two products of attention move
there; the query comes down through the interface and the result goes back up. The DRAM energy of a bit stays: only the interface is saved.
"""
from vlsr.ideas import Idea
from vlsr.ideas.machine import add, resize, simd, sram
from vlsr.ideas.memory import dataflow
from vlsr.spec import parse_bandwidth


def attention_below(lanes: int = 256, stacks: int = 8, vias: float = 4.0) -> Idea:
    def chip(spec):
        pins = next(m for m in spec["memory"] if m["name"] == "phy")["bandwidth"]
        spec = resize(spec, "hbm", bandwidth=vias * parse_bandwidth(pins))
        spec = add(spec, simd("below", lanes, count=stacks, runs=["matmul"], packed={"bf16": 2}, at="hbm"))
        spec = add(spec, sram("scratch", "2MiB", count=stacks, bytes_per_clock=2048, at="hbm"))
        return dataflow(spec, "(qk|pv)", unit="below", nest=[
            {"level": "hbm", "for": [["M", "rest"]], "spread": [["G", f"min(G, {stacks})", "units"]]},           # up to four queries share a read of the keys
            {"level": "scratch", "for": [["G", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["M", "min(M, 4)"], ["N", f"min(N, {lanes // 2})"]], "keep": ["A", "C"]}])
    return Idea("attention on the base die", chip=chip, source="placement as in arXiv:2403.00579 (NeuPIMs) without its in-DRAM arithmetic",
                assumes=(f"The vias of a stack carry {vias:g} times its pins.", "The base die is on the same process as the logic die, and its heat is not checked."))
