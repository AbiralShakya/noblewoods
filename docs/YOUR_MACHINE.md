# One operation on a machine of your own

For someone with a chip, a loop nest or a microbenchmark and no language model. Everything here is Python; the same dictionaries can be saved as YAML and given to `vlsr run --hw`.

## 1. One product on a chip that ships

```python
from vlsr.ideas import operation, price
print(price("tenstorrent_wormhole_n150", [operation("gemm", m=2048, n=2048, k=2048, fmt="bf16")]))
# operation                       time  of peak  operands in       waited for
# gemm                        116.7 us     100%  l1                compute:fpu
# note: fpu states no launch time, so none is counted
```

`m, n, k`: C[m,n] = A[m,k] B[k,n]. `found.operations` holds the rows: time, energy, bytes at every memory, what the multipliers waited for. A step of a whole model on the same chip is
`vlsr run --hw NAME --model NAME`.

**Read this before quoting that 100%.** A chip that has only rates and sizes is priced at those rates. The table says what that leaves out, how large it was where we could measure it, and how to put it in.

| Left out unless you say it | Size seen | How to say it |
|---|---|---|
| Where the operands start. The nearest memory with room is assumed | a third of the peak for 512 cubed on the n150, not 99% | `place(chip, "weight", "gddr6")`, `place(chip, "activation", "gddr6")` |
| Distance, and one lane shared by many | up to 150 times on a wafer | a `mesh` or `bus` part, and a nest that names it in `via` |
| A result that leaves only when it is finished | 24% at 2,048 cubed from DRAM | a nest |
| Time to launch an operation | 8 us on two Tenstorrent chips; presets say so when it is unknown | `launch_overhead_us` on the compute unit |
| Operands entering the multipliers slower than the SRAM's banks can read | 1.7 times in BF16 on the n150 | a `registers` part between the SRAM and the unit, with that rate |
| Clocks lost at every turn of a loop: a call, a handshake, an instruction's start | 5 clocks a tile on the n150 | `"start": 5` on that level of the nest |
| Chiplets or cores that agree before each block | 31 clocks a position between 32 chiplets, which made the answer 4 to 25 times too fast | `"start": 31` on the level that spreads over them |
| Messages that wait for an answer before the next is sent | 5 to 240 times between the two extremes on 32 chiplets | `"overlap": "none"` on the level below: one tile in flight. Nothing between one and all can be said yet |
| Bank conflicts, arbitration, two operations on one network | not measured | cannot be said |

[The study these numbers are from](studies/architecture.md).

## 2. Changing a chip that ships

```python
from vlsr.ideas import add, place, resize
from vlsr.ideas.machine import mesh
chip = {"extends": "tenstorrent_wormhole_n150"}
for unit in ("fpu", "sfpu", "riscv_gather"):          # units that share a memory keep the same count
    chip = resize(chip, unit, count=64)
chip = place(chip, "weight", "gddr6")
chip = add(chip, mesh("noc", 8, 8, bytes_per_clock=32, stop_mm=1.5, hop=9))
```

`vlsr.ideas.memory.hardware(chip)` opens a preset as a dictionary with every field in it; edit any of them, such as `launch_overhead_us`. A part added to a preset is derived at 45 nm unless the preset
states `meta.node_nm`, and its energy comes on top of the preset's. Several presets charge the whole board's power to the multipliers, so an added part can push such a chip over its power limit:
`price(..., exclude=("thermal", "power_limit"))` leaves the limit out, and the printout says when a limit holds the clock down.

## 3. A machine from numbers in a paper

`machine(...)` derives area, energy and latency from the process pack, which has 45, 16, 7, 5 and 3 nm (16 is checked against one chip in [the study](studies/architecture.md)). For a chip whose rates are published, write the rows yourself.
[study_architecture_chiplets.py](../vlsr/ideas/library/study_architecture_chiplets.py) does this for a package of 36 chiplets in 40 lines: `package()` is the machine, `nest()` the schedule.
What a row needs: `name`, `capacity`, `bandwidth` (all copies together, bytes a second), `energy_pj_per_bit` (`None` if unknown: then no energy is reported, only time), and under `meta.nests.levels` how many copies there are.

An operation in a narrow integer format needs `accumulator_fmt`, such as `{"int8": "int24"}`. Without it a partial sum is counted at the size of the finished value, a third or a quarter of what crosses the wires.

## 4. A loop nest

A list of levels from the outside in. The fields of a level:

| Field | Meaning |
|---|---|
| `level` | the memory |
| `for` | loops at this level, outermost first: `[["K", "rest"], ["M", 128]]`. A size is a number, `"rest"`, `"fit"` (searched) or an expression over the dimensions and `lanes` |
| `spread` | loops laid out in space below it, each on an axis of `via` |
| `via` | the network of that fan-out |
| `keep` | the tensors it holds: `A`, `B`, `C`. An empty list is a level that only fans out |
| `remote` | the same memory in the other copies, reached over `via` |
| `overlap` | how a tile arrives while the one before is worked on: `stream`, `tile` (a double buffer), `none` |
| `start` | clocks a turn costs before its work |
| `sums` | separate partial sums for one block, added at the end |

A nest that does not cover a dimension, does not fit, or names something that does not exist is refused with the reason. `dataflow(chip, "gemm", nest)` attaches it; `price` and `compare` then use it.
What the count was checked against: [ideas_machine.md](results/ideas_machine.md).
