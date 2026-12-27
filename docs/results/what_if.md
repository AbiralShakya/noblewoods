# What if one part of the chip were free? (Dec 26, 2026)

**Infinite memory bandwidth makes our baseline 2% faster.** No single part gives more than 1.31 times, on any chip or at any number of users here. Speed waits for several parts in turn, so making one of them free only hands the wait to the next.

Qwen4-35B-A3B, decode, 4,096 tokens, INT8 weights. A simulation by this repository's engine, then arithmetic on its times. No such chip exists. Predictions, written first: [what_if.md](../predictions/what_if.md).
`python repro/what_if/what_if.py --users 1,16,64` makes every number of the two tables, in about a minute and a half.

## How

Each operation takes as long as the slowest thing it waits for, plus the pauses of the memory's refresh. Take one of those away, see what is slowest next, and add the operations up again:

$$t = \sum_i \max_{b \,\ne\, \text{free}} t_{i,b}$$

The plan of the step is kept, so a new plan could find a little more. The partial sums stay in the SRAM beside each array, as in our RTL.

## Times as fast, 16 users

| Free | Baseline | All sum ports | Ports, loader, lanes ("the split") |
|---|---:|---:|---:|
| Memory bandwidth: HBM, its wires, its refresh | 1.02 | 1.03 | 1.04 |
| The same, and the bus across the die | 1.02 | 1.03 | **1.22** |
| The SRAM beside the arrays | **1.21** | 1.04 | 1.05 |
| The shared SRAM | 1.00 | 1.00 | 1.00 |
| Multipliers and their weight loader | 1.13 | 1.18 | 1.07 |
| Vector lanes | 1.18 | **1.22** | 1.07 |
| *Step, ms* | *52.35* | *43.77* | *32.56* |

**A check.** Free SRAM gives the baseline 1.21. Really doubling its ports gave 1.20 in a run of its own ([fixed_area.md](fixed_area.md)). The ports already take nearly all there is.

**The largest entry moves.** SRAM on the baseline, the lanes once the ports are fixed, the bus once the loader and lanes are. That is the order in which the split was found.

## One and 64 users

| Free | Baseline, 1 user | The split, 1 | Baseline, 64 | The split, 64 |
|---|---:|---:|---:|---:|
| Memory bandwidth | 1.03 | 1.04 | 1.01 | 1.03 |
| The same, and the bus | 1.03 | 1.15 | 1.02 | 1.16 |
| The SRAM beside the arrays | 1.03 | 1.01 | **1.31** | 1.07 |
| Multipliers and their loader | **1.24** | **1.16** | 1.09 | 1.08 |
| Vector lanes | 1.18 | **1.16** | 1.23 | 1.07 |

One user waits for weights to be loaded; 64 users wait for sums.

## Questions a pencil answers

- **Free multiplication energy?** The arrays' own work is 203 of the 2,989 mJ of a baseline step: 7% less. Leakage, clocks and memory on standby are 71%.
- **Ten times the shared SRAM on the same die?** 16 MiB take 196 mm2 at 45 nm, so 160 MiB take 1,960, more than two whole dies. Here the shared SRAM is not waited for at all: 1.00.
- **Every expert on the die?** 40 layers of 256 experts of 3 MiB are 30 GiB. At 12.2 mm2 a MiB that is some 376,000 mm2, more than five wafers of 300 mm. (Estimates from this chip's SRAM area.)

## Against the predictions

| | Predicted | Found, baseline and split |
|---|---|---|
| Memory bandwidth | 1.00 to 1.03; 1.00 to 1.03 | 1.02; **1.04, miss** |
| And the bus | 1.00 to 1.05; about 1.19 | 1.02; 1.22 |
| The SRAM beside the arrays | 1.20 to 1.28; 1.00 to 1.05 | 1.21; 1.05 |
| Multipliers and loader | 1.10 to 1.30; 1.05 to 1.20 | 1.13; 1.07 |
| Vector lanes | 1.22 to 1.28; 1.10 to 1.16 | **1.18, miss; 1.07, miss** |
| No part gives 1.3 | at 16 users | true; 1.31 at 64 users |

The lanes' misses have one cause: I took all of their time away and forgot the bus and SRAM behind them. The refresh was missing from the first run and was put with the memory before this page was written.

## What it does not say

It gives a limit for one part at a time under the present plan. It says nothing of what a part costs, and two parts freed together can give more than the product of the two. HBM bandwidth is not the limit **of this chip and model**; a chip with more arrays, or one without experts' small tiles, may differ.
