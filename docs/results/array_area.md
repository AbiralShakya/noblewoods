# Arrays at the area of our own slices: the split again (Dec 27, 2026, UTC)

**With the arrays at the area our slices need, D is no longer the best split at 16 users and more, and "ports, loader and lanes rather than more multipliers" holds only for the hybrid model in INT8, and there for the first eight arrays.** Twice the multipliers, each array with its ports and loader, and three times the lanes give **1.22 times D** on Qwen4-35B-A3B at 16 users (AccelForge; 1.24 analytic mapper).
That order is kept in 99 of 100 assumed scenarios if each chip may be wrong by x1.04 by itself, in 91 at x1.10 and 75 at x1.22, so it is not settled. At one user D stays level with the best.
**The 1.22 chip fits only if the BF16 mesh grows by less than 3.6% in layout,** and our routed cell is 12 to 21% larger than the synthesized one used here: with it the chip needs 862 to 884 of 840 mm2. With twice the lanes in place of three times it takes 760 mm2 and gives **1.15**. That is the figure to rely on. Of the 1.22, the second 512 ports give 4 to 5%: with D's 512 the same chip gives 1.18.

**More multipliers without more lanes and loader: it depends on the model.** Twenty arrays with the ports each that the baseline gives its eight (640, 757 mm2) run at **0.84** of D on the hybrid model in INT8, level with D in BF16, and at **1.13** times D on Qwen3-8B, 1.17 on Muse Glimmer (AccelForge; 0.85, 1.03 and 1.17 with the analytic mapper). At D's own area, twelve arrays with their ports, 8-row loaders and the baseline's lanes (549 mm2) give 0.88 on the hybrid model and 1.14 on Qwen3-8B.
**So: for the hybrid model in INT8, ports, loader and lanes come before a ninth array. For a dense model, ports and then arrays; loader and lanes last.** An earlier version of this page said that more multipliers lose at all; its control, the last row but one below, has half the ports each that it claimed. A skeptic with only this repository found it.

**The engine's array is 2.1 to 2.2 times too large, and most of it is an accident of synthesis.** The stored BF16 cell holds a 24 x 24 bit multiplier where 8 x 8 bits are ever used.

Areas are **estimates from slices of 8 INT8 columns (routed) or 4 BF16 columns (synthesis only)**, 60% cell use. Speeds are simulations with both mappers, or the spreadsheet of [what_vlsr_adds.md](what_vlsr_adds.md) where it says "screen" (analytical estimate). No such chip exists. Predictions, committed first: [array_area.md](../predictions/array_area.md).

**Energies "at the same traffic" on this page are from before 27 December 2026 and charge the chip that waits up to 4% too much**, since they leave its arrays on ([what was wrong](../ERRORS.md#a-chip-that-waits-mended)). Speeds and "never idle" energies stand.

## Why the two areas differ

<!-- table:areas -->

| mm2 an array, 64 rows, by the slices at 60% | INT8 mesh | BF16 mesh | Both | The engine | Eight arrays: freed |
|---|---:|---:|---:|---:|---:|
| A, 8 rows loaded | 8.1 | 18.7 | **26.8** | 59.9 | 265 |
| D, 16 rows loaded | 9.9 | 20.2 | **30.1** | 63.4 | 267 |

<!-- end -->

Without the refresh buffer. For eight arrays it is some 265 of the 840 mm2, in A and D alike.

**BF16, um2 of cells a multiplier:**

| | um2 | What it is |
|---|---:|---|
| Stored 8 x 8 block, routed ([record](../../data/openroad/nangate45_gemmini_blocks.json)) | 10,169 | layout |
| The same cell written again, module by module, hierarchy kept | 9,528 | synthesis, 6% under the stored one |
| The same, hierarchy dissolved | 5,873 | **3,655 less: the flow's** |
| and its weights on a bus, not stepping down the array | 5,389 | 484 less: counted twice today |
| Our slice's cell | 4,880 to 4,960 | synthesis; clock gates where Gemmini has enable multiplexers, and no tags |
| Our cell routed alone, for typical and for slow | 5,491, 5,893 | layout |

- **The multiplier.** Gemmini widens both BF16 operands to FP32 in modules of their own before the multiply-add. 16 of 24 bits of each are then always zero. The stored block was synthesized with its hierarchy kept (`SYNTH_HIERARCHICAL = 1`, [make_assembly_config.py](../../physical/openroad/gemmini/make_assembly_config.py)), so the multiply-add never saw that and got all 24 x 24 bits.
  That part alone, multiplier and adder: 3,849 um2 against 700 for 8 x 8. Nothing on the chip needs it: products and sums are the same.
- **The weight chain is a real part of Gemmini's cell, but not of this chip.** The engine charges a broadcast loader with its bus and skew registers on top, and our slice has that bus inside.
- **Not the clock.** Our cell meets the engine's 3.138 ns typical: 2.80 to 2.95 ns routed alone, and the INT8 slices 1.96.
- **Cell use, 49 against 60%.** The INT8 slices route at 60% with everything in them. For BF16 that is not shown yet.

**INT8:** 1,230 um2 stored, 941 (A) and 954 (D) routed in the slices. The weight chain is 115 by synthesis. The other 170 to 180 we did not take apart: tags, enable multiplexers and the way the adder is built. No multiplier is too wide here.

**What our slices lack.** The tags Gemmini carries (two bits and a shift amount) are not needed by this program. What is missing is repair: the BF16 figure has no clock tree and no hold or load repair. Our cell alone grew 2 to 9% from synthesis to layout.

## The split again

Every chip is complete: 512 KiB of refresh buffer for A and 768 for the rest, activation and loader skew, a region of local SRAM an array. Local SRAM and its ports grow with the arrays. The bus from the HBM controllers does not. "Halfway" is half of the correction.

**Screen,** 13,050 splits, of which 7,088 fit at the slices' area, analytical estimate:

<!-- table:screen -->

| Best of the screen, over D | today's | halfway | the slices' |
|---|---|---|---|
| Qwen4-35B-A3B, 16 users | 1.01: 16 of 64x32, 16 rows, lanes x2 | 1.13: 11 of 128x32, 16 rows, lanes x2.5 | 1.23: 8 of 128x64, 16 rows, lanes x3 |
| Qwen4-35B-A3B, 1 user | 1.04: 12 of 64x32, 32 rows, lanes x3.5 | 1.05: 14 of 64x32, 32 rows, lanes x4 | 1.05: 17 of 64x32, 32 rows, lanes x5 |
| Qwen4-35B-A3B, 64 users | 1.02: 8 of 128x32, 32 rows, lanes x2 | 1.18: 11 of 128x32, 16 rows, lanes x2.5 | 1.34: 8 of 128x64, 16 rows, lanes x3 |
| Qwen3-8B, 16 users | 1.00: 16 of 64x32, 16 rows, lanes x2.5 | 1.21: 12 of 128x32, 16 rows, lanes x2 | 1.50: 32 of 64x32, 8 rows, lanes x3.5 |
| Qwen4-35B-A3B, 16 users, BF16 | 1.01: 16 of 64x32, 16 rows, lanes x2 | 1.10: 11 of 64x64, 8 rows, lanes x2.5 | 1.18: 32 of 64x32, 8 rows, lanes x3.5 |
| Qwen3-8B, 16 users, BF16 | 1.05: 20 of 64x32, 8 rows, lanes x1 | 1.33: 26 of 64x32, 8 rows, lanes x1.5 | 1.76: 11 of 128x64, 8 rows, lanes x1.5 |

<!-- end -->

**The best of them and controls, by the engine.** The mark is the largest error of its own each side may have while 95 of 100 assumed scenarios keep the order: none, x1.22; `b`, x1.10; `a`, x1.04; `=`, not even that ([COMPARE.md](../COMPARE.md)).

<!-- table:at_slices -->

| Arrays at the slices' area; tokens/s for D, then times D, AccelForge / analytic | Used, mm2 | Qwen4-35B-A3B, 16 users | Qwen4-35B-A3B, 1 user | Qwen4-35B-A3B, 64 users | Qwen3-8B, 16 users | Qwen4-35B-A3B, 16 users, BF16 | Qwen3-8B, 16 users, BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 559 | 510 / 504 | 154 / 154 | 669 / 657 | 404 / 419 | 298 / 302 | 245 / 276 |
| 8 of 128x64, 16 rows, lanes x3 | 828 | 1.22a / 1.24a | 0.99= / 0.99= | 1.33b / 1.36b | 1.51b / 1.57b | 1.16a / 1.17a | 1.48b / 1.63b |
| 16 of 128x32, 16 rows, lanes x2.5 | 809 | 1.17= / 1.18= | 0.85= / 0.88= | 1.28a / 1.31a | 1.45b / 1.54b | 1.13= / 1.14= | 1.44b / 1.61b |
| 16 of 64x64, 8 rows, lanes x3.5 | 840 | 1.15= / 1.16= | 0.84a / 0.88= | 1.24a / 1.26a | 1.50b / 1.52b | 1.17= / 1.16= | 1.66b / 1.65b |
| 8 of 128x64, 16 rows, lanes x2 | 760 | 1.15a / 1.16a | 0.97= / 0.98= | 1.22a / 1.24a | 1.51b / 1.50b | 1.13= / 1.13a | 1.47b / 1.58b |
| 16 of 64x64, 16 rows, lanes x2.5 | 824 | 1.12= / 1.13= | 0.86= / 0.89= | 1.20a / 1.22a | 1.52b / 1.48b | 1.16= / 1.15= | 1.68b / 1.62b |
| 12 of 64x64, 8 rows, lanes x4 | 754 | 1.11= / 1.12= | 0.86a / 0.91= | 1.17= / 1.19a | 1.20= / 1.30a | 1.10= / 1.11= | 1.31a / 1.36b |
| 14 of 64x64, 16 rows, lanes x3 | 792 | 1.11= / 1.12= | 0.87= / 0.92= | 1.18a / 1.20a | 1.34a / 1.39b | 1.12= / 1.13= | 1.46b / 1.46b |
| 8 of 64x64, twice D's ports, lanes x5.5 | 789 | 1.07= / 1.09= | 1.01= / 1.01= | 1.10= / 1.12a | 1.08= / 1.11= | 1.04= / 1.04= | 1.05= / 1.02= |
| 11 of 64x64, 8 rows, lanes x2.5 | 625 | 1.06= / 1.07= | 0.87= / 0.90= | 1.10= / 1.11= | 1.12= / 1.21a | 1.07= / 1.07= | 1.21a / 1.25a |
| 10 of 64x64, 16 rows, lanes x2.5 | 625 | 1.04= / 1.05= | 0.94= / 0.97= | 1.06= / 1.07= | 1.17= / 1.14= | 1.05= / 1.05= | 1.21a / 1.17a |
| 11 of 128x64, 8 rows, lanes x1.5 | 833 | 0.94= / 0.96= | 0.81a / 0.84a | 0.83a / 0.96= | 1.04= / 1.09= | 0.99= / 1.01= | 1.41b / 1.24= |
| 20 of 64x64, old ports and lanes | 757 | 0.70b / 0.71b | 0.71b / 0.77a | 0.65b / 0.66b | 0.72b / 0.67b | 0.91= / 0.84= | 1.10= / 0.83a |
| A | 558 | 0.61b / 0.61b | 0.76a / 0.76a | 0.57 / 0.57 | 0.65b / 0.54 | 0.74a / 0.69b | 0.86a / 0.67b |

<!-- end -->

<!-- table:at_half -->

| Arrays at halfway area; tokens/s for D, then times D, AccelForge / analytic | Used, mm2 | Qwen4-35B-A3B, 16 users | Qwen4-35B-A3B, 1 user | Qwen4-35B-A3B, 64 users | Qwen3-8B, 16 users | Qwen4-35B-A3B, 16 users, BF16 | Qwen3-8B, 16 users, BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 692 | 510 / 504 | 154 / 154 | 669 / 657 | 404 / 419 | 298 / 302 | 245 / 276 |
| 11 of 128x32, 16 rows, lanes x2.5 | 838 | 1.09= / 1.12= | 0.83a / 0.91= | 1.15= / 1.19= | 1.07= / 1.27a | 1.06= / 1.07= | 1.03= / 1.25a |
| 6 of 128x64, 16 rows, lanes x2 | 832 | 1.08= / 1.11= | 0.87= / 0.98= | 1.12= / 1.16= | 1.17a / 1.30a | 1.07= / 1.08= | 1.13= / 1.30a |
| 11 of 64x64, 8 rows, lanes x2.5 | 807 | 1.06= / 1.07= | 0.87= / 0.90= | 1.10= / 1.11= | 1.12= / 1.21a | 1.07= / 1.07= | 1.21a / 1.25a |
| 10 of 64x64, 16 rows, lanes x2.5 | 792 | 1.04= / 1.05= | 0.94= / 0.97= | 1.06= / 1.07= | 1.17= / 1.14= | 1.05= / 1.05= | 1.21a / 1.17a |

<!-- end -->

<!-- table:at_today -->

| Arrays at today's area; tokens/s for D, then times D, AccelForge / analytic | Used, mm2 | Qwen4-35B-A3B, 16 users | Qwen4-35B-A3B, 1 user | Qwen4-35B-A3B, 64 users | Qwen3-8B, 16 users | Qwen4-35B-A3B, 16 users, BF16 | Qwen3-8B, 16 users, BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 826 | 510 / 504 | 154 / 154 | 669 / 657 | 404 / 419 | 298 / 302 | 245 / 276 |
| 8 of 64x64, twice D's ports, lanes x2 | 816 | 0.99= / 1.01= | 0.99= / 0.99= | 0.99= / 1.01= | 1.08= / 1.05= | 1.00= / 1.00= | 1.05= / 0.99= |
| 8 of 128x32, 32 rows, lanes x2 | 824 | 0.99= / 1.01= | 0.96= / 1.00= | 0.99= / 1.02= | 0.91= / 1.04= | 0.97= / 0.98= | 0.82a / 0.99= |
| 16 of 64x32, 16 rows, lanes x2 | 817 | 0.98= / 0.99= | 0.88= / 0.89= | 0.99= / 1.01= | 1.05= / 1.05= | 0.99= / 0.99= | 1.03= / 0.99= |
| A | 823 | 0.61b / 0.61b | 0.76a / 0.76a | 0.57 / 0.57 | 0.65b / 0.54 | 0.74a / 0.69b | 0.86a / 0.67b |

<!-- end -->

- **"20 of 64x64, old ports and lanes" has 16 ports an array where the baseline has 32.** With 32 each it gives 0.84 / 0.85 on the hybrid model and 1.13 / 1.03 on Qwen3-8B at 16 users, INT8.
- **At today's area D stands.** Three other splits lie within 2% of it at 16 users.
- **What the freed area buys, one way each.** All of it in ports and lanes, eight arrays kept: 1.07. In arrays with their ports and lanes: 1.22. In arrays with the baseline's ports each and its total of lanes: 0.84; with half those ports: 0.70.
- **128 rows beat twice as many arrays of 64,** 1.22 to 1.15: half as many tiles read and write their sums. The 128-row array was laid out in INT8 only.
- **The 16-row loader matters less with more arrays.** From 11 arrays on, 8 rows a clock already fill the bus: 11 x 512 bytes against its 5,431.
- **The bus is now the limit.** It sets 46% of D's step at 16 users and 64% of the best split's. That is why the hybrid model gains 1.22 and the dense one 1.51.
- **One user:** a tile there serves one token and waits for the bus. More arrays only wait longer, down to 0.84. D or eight taller arrays.
- **BF16 weights:** 1.16 on the hybrid model and 1.48 on Qwen3-8B, the same direction.
- **If the BF16 mesh grows by over 3.6% in repair,** the best split no longer fits: it has 11.5 mm2 to spare and 315 mm2 of BF16 meshes. With twice the lanes in place of three times it does, and gives 1.15: the row "8 of 128x64, 16 rows, lanes x2".

**Energy,** by the engine, with leakage at the smaller cells:

<!-- table:energy -->

| At the slices' area, INT8 weights, over D: energy never idle, same traffic (AccelForge) | Qwen4-35B-A3B, 16 users | Qwen4-35B-A3B, 1 user | Qwen4-35B-A3B, 64 users | Qwen3-8B, 16 users | Watts at 16 users, hybrid |
|---|---:|---:|---:|---:|---:|
| 10 of 64x64, 16 rows, lanes x2.5 | 0.99, 1.01 | 1.08, 1.05 | 0.98, 1.00 | 0.96, 1.02 | 72 |
| 11 of 64x64, 8 rows, lanes x2.5 | 1.06, 1.08 | 1.20, 1.12 | 1.01, 1.06 | 0.97, 1.02 | 79 |
| 8 of 64x64, twice D's ports, lanes x5.5 | 1.02, 1.05 | 1.06, 1.07 | 1.00, 1.04 | 0.99, 1.02 | 76 |
| 12 of 64x64, 8 rows, lanes x4 | 1.07, 1.11 | 1.27, 1.18 | 1.02, 1.09 | 0.97, 1.04 | 83 |
| 14 of 64x64, 16 rows, lanes x3 | 1.00, 1.04 | 1.23, 1.15 | 0.96, 1.04 | 0.93, 1.04 | 77 |
| 16 of 64x64, 8 rows, lanes x3.5 | 1.06, 1.12 | 1.37, 1.26 | 1.01, 1.10 | 0.91, 1.06 | 85 |
| 16 of 64x64, 16 rows, lanes x2.5 | 0.99, 1.03 | 1.23, 1.15 | 0.96, 1.04 | 0.87, 1.02 | 77 |
| 16 of 128x32, 16 rows, lanes x2.5 | 1.02, 1.09 | 1.29, 1.20 | 0.97, 1.08 | 0.95, 1.08 | 83 |
| 8 of 128x64, 16 rows, lanes x3 | 1.02, 1.10 | 1.20, 1.19 | 0.95, 1.07 | 0.94, 1.09 | 87 |
| 8 of 128x64, 16 rows, lanes x2 | 1.03, 1.09 | 1.18, 1.17 | 0.97, 1.05 | 0.93, 1.08 | 82 |
| 11 of 128x64, 8 rows, lanes x1.5 | 1.31, 1.28 | 1.57, 1.41 | 1.42, 1.30 | 1.23, 1.24 | 86 |
| 20 of 64x64, old ports and lanes | 1.28, 1.08 | 1.47, 1.23 | 1.30, 1.05 | 1.20, 1.04 | 63 |
| D | 137 mJ | 426 mJ | 100 mJ | 193 mJ | 70 |

<!-- end -->

At the same traffic the best split takes 7 to 10% **more** than D at 16 and 64 users and 19% more at one. The engine still charges the stored cells' energy and clock for every multiply-add, so these figures are on the high side for all rows. A die at 87 W and not 70 was priced at a fixed 25 C.

## Against the predictions

- **Right:** the hierarchy's part, 3,000 to 4,000 um2; the dissolved cell, 5,500 to 6,500; D within 3% of the best at today's area; 1.09 to 1.12 halfway; 16 arrays fit at the slices' area; Qwen3-8B 1.5 to 1.8; BF16 weights 1.10 to 1.25.
- **Wrong:** 1.22 to 1.24 at 16 users, not 1.25 to 1.40. The best is eight 128x64 arrays, not 14 to 16 of 64x64, and halfway 11 of 128x32, not 10 of 64x64.
- **Wrong:** one user, 0.99 and not 1.10 to 1.20: more arrays do not help a tile that waits for the bus.
- **Wrong:** the weight chain is 484 um2, not 600 to 900 (INT8 115, not 200).
- **Near:** the cell with its hierarchy kept, 9,528 where 8,500 to 9,500 was predicted; 64 users, 1.33 and 1.36 where 1.35 to 1.55 was.

## Not covered

- A routed BF16 slice, 128 rows in BF16, and whole arrays. Wires between 16 arrays and their SRAM.
- The stored cell was written again from Gemmini's and Rocket Chip's sources, not elaborated from them, and synthesized with today's tools. The tool's own default recipe gives 12,630 um2 with the hierarchy and 8,080 without: other figures, the same cause.
- The wider bus and small read requests of [the_chip.md](the_chip.md), which would help these splits more than D.
- Prompts, Muse Glimmer, heat.

## Reproduce

```bash
bash repro/array_area/stored_cell.sh WORK                                    # the cells, half a minute; docker, and HardFloat in WORK
python repro/array_area/array_area_split.py screen                           # half a minute
OMP_NUM_THREADS=1 python repro/array_area/array_area_split.py price 14       # about six minutes; needs AccelForge and Ramulator
python repro/array_area/array_area_split.py --write                          # the tables of this page
pytest tests/test_array_area_split.py
```
