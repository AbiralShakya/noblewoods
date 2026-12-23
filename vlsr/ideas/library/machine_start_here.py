"""Bring your own machine: copy this file, change the parts and the nest, run it.

    python -m vlsr.ideas.library.machine_start_here

The machine: 1,024 cores on a mesh, each with its own SRAM. The product C[M,N] = A[M,K] B[K,N] is laid out so that the output stays and both inputs travel.
"""
from vlsr.ideas import Idea, compare, dataflow, machine, parts_table, resize
from vlsr.ideas.machine import EVERYTHING, mesh, simd, sram

SIDE = 32


def mine():
    # 1. Parts. Area, energy, leakage and latency come from the process pack; what the pack does not have (DRAM, a PHY) is stated with its source.
    chip = machine("mine", node=7, clock_ghz=1.0, parts=[
        simd("core", lanes=16, count=SIDE * SIDE, packed={"bf16": 2, "int8": 4}),
        sram("local", "4MiB", count=SIDE * SIDE, bytes_per_clock=192, resident=EVERYTHING, workspace="1MiB"),      # tensors live here; 1 MiB stays free for tiles
        mesh("noc", SIDE, SIDE, bytes_per_clock=32, stop_mm=1.2)])
    # 2. The loop nest, from the outside in. Every loop is over a dimension of the product; "rest" is what the other loops leave.
    return dataflow(chip, ".*", [
        {"level": "local", "remote": True, "keep": ["A", "B"], "via": "noc",                                     # the other cores' SRAM, over the mesh:
         "for": [["G", "rest"], ["K", f"min(K, {SIDE})"]],                                                       # one turn for each block of K
         "spread": [["M", f"min(M, {SIDE})", "y"], ["N", f"min(N, {SIDE})", "x"]]},                              # rows and columns of C over the cores
        {"level": "local", "for": [["M", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["K", "min(K, lanes)"]]}])   # inside a core: as many products as its lanes take


if __name__ == "__main__":
    for part in parts_table(mine()):
        print({k: part[k] for k in ("part", "count", "area_mm2", "leakage_w", "energy_pj", "energy_per", "latency_ns")})
    # 3. A change, priced exactly as the original.
    found = compare(Idea("half the wires", chip=lambda chip: resize(chip, "noc", bytes_per_clock=16)), "smollm2_135m", mine(), phase="prefill", batch=1, context=1024)
    print(found)
    # 4. The tables: operations, resources, traffic, occupancy, working_set, mapping. Each is a list of rows for pandas.
    for row in [r for r in found.tables()["mapping"] if r["side"] == "after"][:4]:
        print(row["operation"], f"{row['utilization']:.0%} busy, then", row["blocked_by"])
