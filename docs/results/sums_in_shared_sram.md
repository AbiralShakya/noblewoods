# What do partial sums in the shared SRAM cost? Unfinished

27 December 2026 (UTC). **Stopped before the layout.** Parts 1 and 2 are done; nothing below was laid out, so whether the path routes, its period and its energy are not known. Predictions, written first: [sums_in_shared_sram.md](../predictions/sums_in_shared_sram.md).

**The longer wait costs A nothing that matters.** Its 337.6 tokens/s with dense products' sums in shared SRAM become 337.6 at 2, 6 and 8 clocks more, and 336.0 at 256 more (simulation, Qwen4-35B-A3B, 16 users, INT8, AccelForge). If the wires can be had, 1.46 stands for D over that A. For the A we laid out, whose sums stay beside the array, it is 1.61.

## The wait, in the engine

An experiment in one process (`repro/sums_path/engine.py`): sums in the shared SRAM wait E clocks longer for a block's next fold and at the end of a product. State and caches are in HBM.

| A, tokens/s | E = 0 | 2 | 6 | 8 | 16 | 32 | 64 | 128 | 256 | Sums kept local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 users | 337.60 | 337.60 | 337.60 | 337.59 | 337.57 | 337.52 | 337.28 | 336.70 | 336.02 | 305.73 |
| 64 users | 424.32 | 424.32 | 424.32 | 424.32 | 424.32 | 424.32 | 424.31 | 424.30 | 424.18 | 374.92 |

- At one user A gives 113.72 either way: nothing there waits for the sums' ports.
- **D does not use the path:** 148.49, 491.87 and 651.66 tokens/s at 1, 16 and 64 users, with or without it. It has as many ports beside the array.
- The gain is all in dense products with weights. No expert product changes.

## The wait, in RTL

`physical/openroad/sums_path/slice.v` is A's slice with a second home for the sums: F registers each way and two macros a column pair, chosen tile by tile. A far sum comes back R + 3 + 2F clocks after it is read, an odd number, so two banks never meet. Every sum is exact when the blocks in turn cover that distance, in dense and short tiles, all far or mixed with local ones (9 programs); 3 programs with too few blocks fail, as they must (`check_rtl.sh`, 4 columns).

## The wires, by hand

Analytical estimates, in the predictions: 1.0 to 2.0 mm one way if the sums keep to the 64 shared macros nearest the array, and about 8.7 mm if they may lie anywhere in its eighth, 3.7 of them not charged by the engine. 4,096 data wires take 37% of metal 6 over 64 columns. +0.09 to +0.53 pJ a multiply-add.

The nearest 64 macros are, in wires, the second set of ports that D has. A could have the same from the half of its own local macros that rests, the split called "ports", 365.7 tokens/s: against that D is 1.35.

## Open

- The layout: a floorplan at 1 to 2 mm and one at 8.7 mm, through the common flow.
- The energy of the wires in a whole step.
