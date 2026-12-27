# Does the tall array still win once its feeding is laid out?

26 December 2026, in progress. RTL, scripts and how to run them: [array_slice](../../physical/openroad/array_slice/README.md). Predictions, written first: [array_layout.md](../predictions/array_layout.md). Everything here is a layout of a slice in open tools and its simulation; no chip exists.

## Where it stands

| | A: 64 rows, 1 sum access | C: 64 rows, 2 accesses | B: 128 rows, 16 loaded a clock, 2 accesses |
|---|---|---|---|
| Columns | 8 | 8 | 4 |
| Period before routing, slow (estimated wires) | 6.24 ns | 6.26 ns | 6.21 ns |
| Global routing at 60% cells | clean | **fails, 316 tracks over** | running |
| Detailed routing | 0 violations | not reached | not reached |
| Period, slow library, extracted wires | **6.32 ns** | | |
| Period, typical | 1.87 ns the logic, 1.95 the SRAM macro's own cycle | | |

- **A is set by its multiply-add**, not by feeding. The weight bus needs 3.19 ns of the slow clock, the climb of the sums into the cells 3.90, the SRAM read as half a clock 3.58.
- **C's ports are free in time and not in wires.** All 87 overflowing cells lie on one line, at the foot of the macro nearest the mesh: its macros stand 8 deep where A's stand 4, and the tool put the multiplexers up by the mesh, so both macros' read lanes run past the others.
  A wider channel is queued. It is a verdict on this floorplan, not on C.
- **B needed help.** The clock-tree tool hung 123 clock pins on buffers up to 3.7 mm away, which cost 1.6 ns of hold. Moved to the nearest leaf, it closes before routing. B also has clock gates of at most 32 flip-flops; A and C do not.

## A, as routed

1.16 mm2 of core, 0.19 of it macros. 11.4 mm of wire a multiplier.

| Part | Cells, um2 | Wire, mm |
|---|---:|---:|
| Multiply-add cells, 512 | 486,759 | 3,340 |
| Activation skew, 16,640 bits | 80,741 | 266 |
| Loader: skew, repeaters | 23,335 | 219 |
| Loader: bus down the columns | | **1,188** |
| Sums: registers, multiplexers, lanes | 4,014 | 247 |
| Clock tree | 2,091 | 389 |

The loader is 4% of the cells and **24% of the wire**: 2.32 mm of bus past each multiplier. Clock skew is 0.38 ns typical and 0.83 slow. Four paths miss hold at the slow library, by 17 ps at worst; none at typical. The routed gates gave 544 correct sums of 544.

**Energy**, typical library, 25 C, from 32 clocks of the routed gates with Gaussian operands; 99.96% of pins annotated. Glitches with each cell type's mean delay, all of them counted, which SPICE does not support (it kept 42% in our INT8 cell).

| A | No glitches | With all glitches |
|---|---:|---:|
| 16 vectors a tile, half the slots used, pJ a multiply-add | 2.50 | 3.26 |
| 2 vectors a tile, a quarter used | 4.19 | 5.13 |
| The SRAM's accesses, on top | 0.13 | |
| Clock alone, array at rest, pJ a clock | 187 | |
| To load one weight, 8 columns | 1.96 pJ | |

With 16 vectors the activation skew takes 17% of the energy and the loader 3%. With 2 vectors the loader takes 21%.

## On the chip

The engine left out the activation skew. At the measured 4.85 um2 a bit and 60% use, with BF16 derived (twice the bits, three clocks a row):

| | Die used before | With feeding | Tokens/s, 16 users | mJ a token, before and with |
|---|---:|---:|---:|---:|
| Eight 64x64 | 821 mm2 | 829.0 | 305.6 | 186.8, 187.3 |
| Four 128x64 | 824 | **838.8 of 840** | 351.2 | 173.5, 174.4 |

The ratio stays 1.149, with B's period taken as equal to A's, which is not measured yet. B's triangle takes 15 mm2 and leaves 1.2. Any other cost of B, such as the wider channel, no longer fits. A clock 5% longer takes 4.6% of B's tokens/s.

Option: `accuracy: {array_feeding: laid_out}`, off by default; its B values are provisional until B is routed.

## Misses so far

| Predicted | Found |
|---|---|
| C7: without registers beside the macros the SRAM read sets A's period, 6.8 to 7.5 ns | it does not: 3.58 ns, with 2.6 to spare |
| C3, C4: C's lanes do not double and it routes | they do, and it does not |
| Skew 0.15 to 0.25 ns typical | 0.38 |

## Traps we fell into

- A flow without timing-driven placement left C at 6.83 ns and A at 6.32 before routing. The gap was one badly sized cell. With it, 6.26 and 6.24.
- OpenSTA matched one pin in eight of a VCD whose names hold brackets, and guessed the rest without an error. Check the count it prints.
