"""Five machines that are not the systolic chip, as inputs only. Each is a list of parts and a loop nest; nothing in the engine knows their names.

    from vlsr.ideas.library.machine_five import FIVE
    vlsr.tables("smollm2_135m", FIVE["cores"](), phase="decode", context=1024)

HBM figures are stated: 3.9 pJ a bit at the DRAM and 1.6 TB/s for two HBM3 stacks (JEDEC JESD238A, 819 GB/s a stack), and 0.4 pJ a bit for the interface
(vlsr/presets/fabric). The energy at the DRAM is Ayna's for HBM3 reads (docs/DRAM_ENERGY.md).
"""
from vlsr.ideas.machine import EVERYTHING, array, bus, dram, link, machine, mesh, registers, simd, sram
from vlsr.ideas.memory import dataflow

STACKS = dict(pj_per_bit=3.5, source="HBM3 reads at the DRAM without its interface, docs/DRAM_ENERGY.md")
PINS = dict(pj_per_bit=0.4, source="HBM interface at both ends, vlsr/presets/fabric")


def cores(side: int = 64):
    """Many cores, each with its own SRAM, on a mesh. No HBM: a core's bytes are here or in another core."""
    chip = machine("cores", node=7, clock_ghz=1.0, parts=[
        simd("core", 8, count=side * side, packed={"bf16": 2, "int8": 4}),
        sram("local", "1MiB", count=side * side, bytes_per_clock=96, resident=EVERYTHING, workspace="64KiB"),
        mesh("noc", side, side, bytes_per_clock=32, stop_mm=0.7)])
    return dataflow(chip, ".*", [
        {"level": "local", "remote": True, "keep": ["A", "C"], "spread": [["N", f"min(N, {side})", "y"], ["K", f"min(K, {side})", "x"]], "via": "noc"},
        {"level": "local", "for": [["G", "rest"], ["M", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["K", "min(K, lanes)"]]}])


def wide(units: int = 8, lanes: int = 1024):
    """One shared buffer and a few very wide SIMD units with a register file. A row of the output is a vector; the weights stay in registers while the rows of
    the input go by."""
    chip = machine("wide", node=7, clock_ghz=1.0, parts=[
        simd("vector", lanes, count=units, packed={"bf16": 2, "int8": 4}),
        registers("regs", 4 * lanes * 64, count=units, bytes_per_clock=16 * lanes),
        sram("buffer", "256MiB", bytes_per_clock=16384, resident=["activation", "kv_cache", "gradient"], workspace="128MiB"),
        link("phy", "1.6TB/s", **PINS),
        dram("hbm", "48GiB", "1.6TB/s", through=["phy", "buffer"], **STACKS)])
    return dataflow(chip, ".*", [
        {"level": "hbm", "for": [["G", "rest"], ["M", "fit"]]},
        {"level": "buffer", "for": [["N", "rest"], ["K", "fit"]], "spread": [["N", f"min({units}, ceil(N / lanes))"]]},
        {"level": "regs", "for": [["M", "rest"], ["K", "rest"]], "spread": [["N", "min(N, lanes)"]], "keep": ["B", "C"]}])


WEIGHTS = [                                                            # weight stationary: four arrays of 128 x 128
    {"level": "hbm", "for": [["M", "fit"]]},
    {"level": "buffer", "for": [["K", "rest"], ["N", "rest"]], "spread": [["N", "min(4, ceil(N / 128))", "units"]], "keep": ["A", "C"]},
    {"level": "sums", "for": [["M", "rest"]], "spread": [["K", "min(K, 128)", "y"], ["N", "min(N, 128)", "x"]], "via": "array", "keep": ["C"], "sums": 8},
    {"level": "pe", "keep": ["B"]}]
SCORES = [                                                             # output stationary: four arrays of 64 x 64
    {"level": "hbm", "for": [["G", "rest"], ["M", "rest"]]},
    {"level": "buffer", "for": [["N", "rest"]], "spread": [["N", "min(4, ceil(N / 64))", "units"], ["M", "min(M, 64)", "y"], ["N", "min(N, 64)", "x"]], "via": "array"},
    {"level": "pe", "for": [["K", "rest"]], "keep": ["C"]}]


def two_arrays():
    """A weight-stationary array for the products with weights and an output-stationary one for attention, on one buffer. They may run at the same time."""
    chip = machine("two_arrays", node=7, clock_ghz=1.0, parts=[
        array("weights", 128, 128, count=4, format="bf16", load_rows=16, beside=["scores"]),
        array("scores", 64, 64, count=4, format="bf16", dataflow="output_stationary"),
        simd("vector", 128, count=4, runs=["vector", "gather"]),
        sram("sums", "1MiB", count=4, bytes_per_clock=1024),
        sram("buffer", "256MiB", bytes_per_clock=8192, resident=["activation", "gradient"], workspace="128MiB"),
        link("phy", "1.6TB/s", **PINS),
        dram("hbm", "48GiB", "1.6TB/s", through=["phy", "buffer"], **STACKS)])
    chip = dataflow(chip, r".*(proj|gate_up|down|lm_head).*", WEIGHTS, unit="weights")
    return dataflow(chip, r"(qk|pv).*", SCORES, unit="scores")


def base_die(lanes: int = 256):
    """A logic die with arrays, and SIMD on the base die of the HBM stacks. The base die reads the DRAM through its own vias, four times as wide as the pins,
    and never crosses the interface; attention runs there."""
    chip = machine("base_die", node=7, clock_ghz=1.0, parts=[
        array("mxu", 128, 128, count=4, format="bf16", load_rows=16, beside=["below"]),
        simd("vector", 128, count=4, runs=["vector", "gather"]),
        simd("below", lanes, count=8, runs=["matmul"], packed={"bf16": 2}, at="hbm"),
        sram("sums", "1MiB", count=4, bytes_per_clock=1024),
        sram("scratch", "2MiB", count=8, bytes_per_clock=2048, at="hbm"),
        sram("buffer", "256MiB", bytes_per_clock=8192, resident=["activation", "gradient"], workspace="128MiB"),
        link("phy", "1.6TB/s", **PINS),
        dram("hbm", "48GiB", "6.4TB/s", through=["phy", "buffer"], **STACKS)])
    chip = dataflow(chip, r".*(proj|gate_up|down|lm_head).*", [
        {"level": "hbm", "for": [["M", "fit"]]},
        {"level": "buffer", "for": [["K", "rest"], ["N", "rest"]], "spread": [["N", "min(4, ceil(N / 128))", "units"]], "keep": ["A", "C"]},
        {"level": "sums", "for": [["M", "rest"]], "spread": [["K", "min(K, 128)", "y"], ["N", "min(N, 128)", "x"]], "via": "array", "keep": ["C"], "sums": 8},
        {"level": "pe", "keep": ["B"]}], unit="mxu")
    return dataflow(chip, r"(qk|pv).*", [
        {"level": "hbm", "for": [["M", "rest"]], "spread": [["G", "min(G, 8)"]]},
        {"level": "scratch", "for": [["G", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["N", "min(N, lanes)"]], "keep": ["A", "C"]}], unit="below")


def fabric(side: int = 16):
    """A reconfigurable machine: compute and memory units on a switched mesh, HBM at its edge. The loops laid out in space are the program."""
    chip = machine("fabric", node=7, clock_ghz=1.6, parts=[
        simd("pcu", 32, count=side * side, packed={"bf16": 2, "int8": 4}),
        sram("pmu", "1MiB", count=side * side, bytes_per_clock=128, resident=["activation", "gradient", "kv_cache"], workspace="512KiB"),
        mesh("switch", side, side, bytes_per_clock=64, stop_mm=1.2),
        link("phy", "1.6TB/s", **PINS),
        dram("hbm", "48GiB", "1.6TB/s", through=["phy", "pmu"], **STACKS)])
    return dataflow(chip, ".*", [
        {"level": "hbm", "for": [["G", "rest"], ["N", "fit"], ["K", "fit"]], "spread": [["N", f"min(N, {side})", "y"], ["K", f"min(K, {side})", "x"]], "via": "switch"},
        {"level": "pmu", "for": [["M", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["K", "min(K, lanes)"]]}])


FIVE = {f.__name__: f for f in (cores, wide, two_arrays, base_die, fabric)}
