# Changes to our own array: does the simulator beat a spreadsheet?

27 December 2026 (UTC). Clocks are RTL simulation of one array; predictions (a) and (b) are analytical estimates, (c) is this repository's engine. Nothing here is laid out. Predictions, cases and scheduler were committed first: [array_changes_blind.md](../predictions/array_changes_blind.md).

**No, not in any way that matters for choosing an array. The equation with the sum ports does as well as the engine, except for one missing line, and with that line it is as good everywhere in the first set. For the time of an array, the contribution is the equation and not the simulator.**

$$t = \max\left(M,\ \frac{R}{r},\ \frac{8\,CMA}{P}\right)\ \text{clocks a tile, and a turn of }B\text{ blocks lasts at least } hR + 2$$

$h$ is 1 for INT8 and 3 for BF16; $B$ counts the blocks that may take turns. The other symbols are in [fixed_area.md](fixed_area.md#the-equation).

## Score

39 changes to rows (32, 64, 128), rows loaded (4, 8, 16), sum ports (x1, x2), tokens (1, 2, 4, 16), format and products in turn, each against 64 rows, 8 loaded, ports x1. Chip-wide multipliers, macros and work are the same in every case. Error factor: the larger over the smaller of predicted and RTL clocks.

| Predictor | Median error | Worst error | Direction right | Pairs ordered right |
|---|---:|---:|---:|---:|
| (a) roofline: multipliers and loader | 1.018 | **4.01** | 28 of 39 | 92 of 133 |
| (b) and the sum ports | 1.012 | 1.58 | 38 of 39 | 124 of 133 |
| **(b) and the wait for a sum** | 1.011 | **1.08** | **39 of 39** | **133 of 133** |
| **(c) engine** | **1.004** | **1.06** | 37 of 39 | 128 of 133 |
| (c) engine, not told that products go one at a time | 1.004 | 1.55 | 36 of 39 | 120 of 133 |

Direction is faster, slower or the same, and less than 3% is the same. The engine's two misses are ties that it calls 4% apart.

- **The sum ports are the term that a plain roofline lacks.** It takes 11 directions wrong. It says that 4 times the loader and half the rows help where the sums bind, and that doubling rows or ports does nothing at 16 tokens, where the RTL is twice as fast.
- **The wait is the term that (b) lacks**, and it shows only when a product is finished before the next begins. In BF16 a sum needs 194 clocks to come back on 64 rows. One product has 32 blocks of 4 clocks, 128. The faster loader then gives 1.31 times, not 2. On 128 rows with 16 loaded and 4 tokens, the array is 1.51 times **slower** than the start, and (b) calls it equal.
- **Both terms are arithmetic.** The engine has them because someone wrote them in. Its own default mixes all products and misses the wait as (b) does.
- **The engine's 3 to 4% where sums bind** comes from the first fold. It needs no old sum, so the engine leaves the read out; the array still spends the clock.

## With the memory in it

The array of [array_rtl.md](array_rtl.md): its own sequencer, 256 KiB of stripe buffer, HBM with refresh, a 1.127 TB/s bus. A late weight stops it, so no table sets its clocks. 11 changes, INT8. (a) and (b) are given the bus.

| Predictor | Median error | Worst error | Direction right |
|---|---:|---:|---:|
| (a) | 1.129 | 3.34 | 9 of 11 |
| (b), with or without the wait | 1.091 | 1.14 | 11 of 11 |
| **(c) engine with its refresh rule** | **1.023** | **1.035** | 11 of 11 |

**Here the engine is better in size and equal in direction.** The gain is one rule: the buffer does not cover HBM's refresh. That rule is a line of arithmetic too, and its 130 ns was set from this same HBM model, so this is agreement, not independent proof. Loading 16 rows into 64 gives 1.58 times in RTL, 1.66 by (b), 1.61 by (c).

## What it means for the split of 840 mm2

- **Between multipliers, sum ports and loader the spreadsheet is enough**, with four checks: tokens, loader, sum ports, wait. Add the bus and refresh for a figure within 4%.
- **A 16-row loader needs products mixed in BF16.** Without it, a third of its clocks are waits. For INT8 on 64 rows the loss is 6%.
- **Arrays of 32 rows are the first to run out of sum ports**: at x1 from 2 tokens with 8 rows loaded, and from 1 with 16. At 16 tokens they need x2 to equal 64 rows at x1.
- What the engine may add is what one array does not show: the other operations of a step, energy and area. This test says nothing about those.

## Every case

Clocks of one array. "Against its start" is times as fast as 64 rows, 8 loaded, x1 with the same tokens and format.

| Case | RTL clocks | (a) | (b) | (b) and wait | (c) | Against its start: RTL | (a) | (b) | (c) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| int8 64 rows, 8 loaded, ports x1, 1 tokens | 16,531 | 16,384 | 16,384 | 16,384 | 16,510 | start | start | start | start |
| int8 64 rows, 8 loaded, ports x1, 2 tokens | 16,533 | 16,384 | 16,384 | 16,384 | 16,510 | start | start | start | start |
| int8 64 rows, 8 loaded, ports x1, 4 tokens | 16,557 | 16,384 | 16,384 | 16,384 | 16,510 | start | start | start | start |
| int8 64 rows, 8 loaded, ports x1, 16 tokens | 33,005 | 16,384 | 32,768 | 32,768 | 31,744 | start | start | start | start |
| bf16 64 rows, 8 loaded, ports x1, 1 tokens | 33,011 | 32,768 | 32,768 | 32,768 | 32,992 | start | start | start | start |
| bf16 64 rows, 8 loaded, ports x1, 2 tokens | 33,011 | 32,768 | 32,768 | 32,768 | 32,992 | start | start | start | start |
| bf16 64 rows, 8 loaded, ports x1, 4 tokens | 33,013 | 32,768 | 32,768 | 32,768 | 32,992 | start | start | start | start |
| bf16 64 rows, 8 loaded, ports x1, 16 tokens | 33,085 | 32,768 | 32,768 | 32,768 | 32,992 | start | start | start | start |
| int8 64 rows, 4 loaded, ports x1, 1 tokens | 32,915 | 32,768 | 32,768 | 32,768 | 32,894 | 0.50 | 0.50 | 0.50 | 0.50 |
| int8 32 rows, 4 loaded, ports x1, 1 tokens | 16,501 | 16,384 | 16,384 | 16,384 | 16,478 | 1.00 | 1.00 | 1.00 | 1.00 |
| int8 32 rows, 8 loaded, ports x1, 1 tokens | 8,317 | 8,192 | 8,192 | 8,192 | 8,286 | 1.99 | 2.00 | 2.00 | 1.99 |
| int8 32 rows, 16 loaded, ports x1, 1 tokens | 8,317 | 4,096 | 8,192 | 8,192 | 8,064 | 1.99 | 4.00 | 2.00 | 2.05 |
| int8 32 rows, 16 loaded, ports x2, 1 tokens | 4,239 | 4,096 | 4,096 | 4,096 | 4,190 | 3.90 | 4.00 | 4.00 | 3.94 |
| int8 32 rows, 16 loaded, ports x2, 1 tokens, **one product at a time** | 4,719 | 4,096 | 4,096 | 4,352 | 4,442 | 3.50 | 4.00 | 4.00 | 3.72 |
| int8 128 rows, 8 loaded, ports x2, 1 tokens | 32,979 | 32,768 | 32,768 | 32,768 | 32,958 | 0.50 | 0.50 | 0.50 | 0.50 |
| int8 128 rows, 4 loaded, ports x1, 1 tokens | 65,747 | 65,536 | 65,536 | 65,536 | 65,726 | 0.25 | 0.25 | 0.25 | 0.25 |
| int8 64 rows, 16 loaded, ports x1, 1 tokens, **one product at a time** | 8,847 | 8,192 | 8,192 | 8,448 | 8,814 | 1.87 | 2.00 | 2.00 | 1.87 |
| int8 64 rows, 16 loaded, ports x1, 1 tokens | 8,339 | 8,192 | 8,192 | 8,192 | 8,318 | 1.98 | 2.00 | 2.00 | 1.98 |
| int8 64 rows, 16 loaded, ports x1, 2 tokens | 8,401 | 8,192 | 8,192 | 8,192 | 8,318 | 1.97 | 2.00 | 2.00 | 1.98 |
| int8 32 rows, 8 loaded, ports x1, 2 tokens | 16,517 | 8,192 | 16,384 | 16,384 | 16,128 | 1.00 | 2.00 | 1.00 | 1.02 |
| int8 32 rows, 8 loaded, ports x2, 2 tokens | 8,317 | 8,192 | 8,192 | 8,192 | 8,286 | 1.99 | 2.00 | 2.00 | 1.99 |
| int8 64 rows, 4 loaded, ports x2, 2 tokens | 32,915 | 32,768 | 32,768 | 32,768 | 32,894 | 0.50 | 0.50 | 0.50 | 0.50 |
| int8 64 rows, 16 loaded, ports x1, 4 tokens | 16,557 | 8,192 | 16,384 | 16,384 | 15,872 | 1.00 | 2.00 | 1.00 | 1.04 |
| int8 32 rows, 4 loaded, ports x1, 4 tokens | 32,925 | 16,384 | 32,768 | 32,768 | 32,256 | 0.50 | 1.00 | 0.50 | 0.51 |
| int8 32 rows, 16 loaded, ports x2, 4 tokens | 16,517 | 8,192 | 16,384 | 16,384 | 16,128 | 1.00 | 2.00 | 1.00 | 1.02 |
| int8 128 rows, 8 loaded, ports x1, 4 tokens | 32,981 | 32,768 | 32,768 | 32,768 | 32,958 | 0.50 | 0.50 | 0.50 | 0.50 |
| int8 128 rows, 16 loaded, ports x1, 4 tokens | 16,597 | 16,384 | 16,384 | 16,384 | 16,574 | 1.00 | 1.00 | 1.00 | 1.00 |
| int8 64 rows, 8 loaded, ports x2, 4 tokens | 16,533 | 16,384 | 16,384 | 16,384 | 16,510 | 1.00 | 1.00 | 1.00 | 1.00 |
| int8 32 rows, 8 loaded, ports x1, 16 tokens | 65,741 | 16,384 | 65,536 | 65,536 | 64,512 | 0.50 | 1.00 | 0.50 | 0.49 |
| int8 32 rows, 8 loaded, ports x2, 16 tokens | 32,941 | 16,384 | 32,768 | 32,768 | 32,256 | 1.00 | 1.00 | 1.00 | 0.98 |
| int8 64 rows, 4 loaded, ports x2, 16 tokens | 16,573 | 16,384 | 16,384 | 16,384 | 16,510 | 1.99 | 1.00 | 2.00 | 1.92 |
| int8 128 rows, 4 loaded, ports x2, 16 tokens | 32,993 | 32,768 | 32,768 | 32,768 | 32,958 | 1.00 | 0.50 | 1.00 | 0.96 |
| int8 128 rows, 16 loaded, ports x2, 16 tokens | 16,637 | 16,384 | 16,384 | 16,384 | 16,574 | 1.98 | 1.00 | 2.00 | 1.92 |
| bf16 64 rows, 16 loaded, ports x1, 1 tokens, **one product at a time** | 25,263 | 16,384 | 16,384 | 24,832 | 25,040 | 1.31 | 2.00 | 2.00 | 1.32 |
| bf16 64 rows, 16 loaded, ports x1, 1 tokens | 16,627 | 16,384 | 16,384 | 16,384 | 16,608 | 1.99 | 2.00 | 2.00 | 1.99 |
| bf16 128 rows, 8 loaded, ports x1, 1 tokens | 65,971 | 65,536 | 65,536 | 65,536 | 65,952 | 0.50 | 0.50 | 0.50 | 0.50 |
| bf16 32 rows, 16 loaded, ports x1, 1 tokens, **one product at a time** | 12,911 | 8,192 | 8,192 | 12,544 | 12,604 | 2.56 | 4.00 | 4.00 | 2.62 |
| bf16 32 rows, 16 loaded, ports x2, 2 tokens, **one product at a time** | 12,911 | 8,192 | 8,192 | 12,544 | 12,604 | 2.56 | 4.00 | 4.00 | 2.62 |
| bf16 32 rows, 16 loaded, ports x2, 2 tokens | 8,367 | 8,192 | 8,192 | 8,192 | 8,320 | 3.95 | 4.00 | 4.00 | 3.97 |
| bf16 64 rows, 4 loaded, ports x1, 2 tokens | 65,779 | 65,536 | 65,536 | 65,536 | 65,760 | 0.50 | 0.50 | 0.50 | 0.50 |
| bf16 128 rows, 16 loaded, ports x1, 4 tokens, **one product at a time** | 49,969 | 32,768 | 32,768 | 49,408 | 49,504 | 0.66 | 1.00 | 1.00 | 0.67 |
| bf16 128 rows, 16 loaded, ports x1, 4 tokens | 33,205 | 32,768 | 32,768 | 32,768 | 33,184 | 0.99 | 1.00 | 1.00 | 0.99 |
| bf16 64 rows, 16 loaded, ports x2, 4 tokens, **one product at a time** | 25,265 | 16,384 | 16,384 | 24,832 | 25,040 | 1.31 | 2.00 | 2.00 | 1.32 |
| bf16 32 rows, 8 loaded, ports x1, 4 tokens | 32,949 | 16,384 | 32,768 | 32,768 | 32,256 | 1.00 | 2.00 | 1.00 | 1.02 |
| bf16 32 rows, 8 loaded, ports x1, 16 tokens | 65,741 | 32,768 | 65,536 | 65,536 | 64,512 | 0.50 | 1.00 | 0.50 | 0.51 |
| bf16 32 rows, 8 loaded, ports x2, 16 tokens | 32,957 | 32,768 | 32,768 | 32,768 | 32,896 | 1.00 | 1.00 | 1.00 | 1.00 |
| bf16 128 rows, 8 loaded, ports x1, 16 tokens | 33,245 | 32,768 | 32,768 | 32,768 | 33,184 | 1.00 | 1.00 | 1.00 | 0.99 |

| Case | RTL | (a) | (b) | (b) and wait | (c) | stalls | wrong sums |
|---|---:|---:|---:|---:|---:|---:|---:|
| int8 64 rows, 8 loaded, ports x1, 1 tokens | 17,766 | 16,384 | 16,384 | 16,384 | 17,490 | 1,161 | 0 of 4,096 |
| int8 64 rows, 8 loaded, ports x1, 4 tokens | 17,766 | 16,384 | 16,384 | 16,384 | 17,490 | 1,161 | 0 of 16,384 |
| int8 64 rows, 8 loaded, ports x1, 16 tokens | 33,084 | 16,384 | 32,768 | 32,768 | 31,744 | 23 | 0 of 32,768 |
| int8 64 rows, 16 loaded, ports x1, 1 tokens | 11,247 | 9,883 | 9,883 | 9,883 | 10,865 | 2,830 | 0 of 4,096 |
| int8 64 rows, 16 loaded, ports x1, 1 tokens, **one product at a time** | 11,237 | 9,883 | 9,883 | 9,883 | 10,865 | 2,332 | 0 of 4,096 |
| int8 64 rows, 4 loaded, ports x1, 1 tokens | 33,035 | 32,768 | 32,768 | 32,768 | 32,894 | 22 | 0 of 4,096 |
| int8 32 rows, 8 loaded, ports x1, 1 tokens | 11,154 | 9,883 | 9,883 | 9,883 | 10,865 | 2,813 | 0 of 2,048 |
| int8 32 rows, 16 loaded, ports x2, 1 tokens | 11,163 | 9,883 | 9,883 | 9,883 | 10,865 | 6,900 | 0 of 2,048 |
| int8 128 rows, 8 loaded, ports x1, 1 tokens | 33,163 | 32,768 | 32,768 | 32,768 | 32,958 | 22 | 0 of 8,192 |
| int8 64 rows, 16 loaded, ports x2, 4 tokens | 11,247 | 9,883 | 9,883 | 9,883 | 10,865 | 2,830 | 0 of 16,384 |
| int8 32 rows, 8 loaded, ports x1, 4 tokens | 32,975 | 9,883 | 32,768 | 32,768 | 32,256 | 26 | 0 of 8,192 |
| int8 128 rows, 16 loaded, ports x1, 4 tokens | 17,871 | 16,384 | 16,384 | 16,384 | 17,551 | 1,130 | 0 of 32,768 |
| int8 32 rows, 8 loaded, ports x2, 16 tokens | 32,991 | 16,384 | 32,768 | 32,768 | 32,256 | 26 | 0 of 16,384 |
| int8 64 rows, 4 loaded, ports x2, 16 tokens | 16,651 | 16,384 | 16,384 | 16,384 | 16,510 | 22 | 0 of 32,768 |

The second table is the set with memory.

## Checks

- Every one of the finished sums is right in all 47 scheduled cases and all 14 with memory. In seven controls the tiles follow each other as (b) assumes, without waiting: every sum is wrong but one of 16,384, which is right by chance.
- Icarus Verilog 12 gives the same clocks and sums as Verilator 5 in the four cases that finished there, three of them with waits. Two more were stopped for time (`run.py icarus` finishes them, over five minutes).
- None of the 39 is in array_rtl, tile_schedule, sum_ports or full_rate. INT8, 128 rows, 16 loaded, 16 tokens, x2 is there at x1, and 128 rows cannot use the second set. In the second set three starts are not new in kind.

## Against the prediction

- Right: (a) wrong by up to 4; (b) and (c) within 4% of each other outside the seven cases that finish one product at a time; medians below 1.03; (b) with the wait as good as (c); all controls fail.
- **Miss:** I expected (b) to be at most 1.5 times too fast in those seven. It is 1.58. I expected (b) to get no more directions right than (c). It gets one more.
- **Miss:** with memory, (a) and (b) were to be 6 to 12% too fast. It is 8 to 14%.

## Limits

- **The RTL does not find the clocks a tile; the schedule does.** Our scheduler starts each tile at the first clock that breaks no rule, and those rules include the terms of (b). The RTL shows that the table works. So the first set tests whether the equation is complete, not each term from nothing. The second set takes the same clocks a tile as an input and adds its own waits.
- At 32 rows and x1 the limit of half of the macros a clock is the chip's, kept by the schedule. The RTL would allow more.
- One sum a block. More sums a block also remove the wait, at the cost of local SRAM ([attention_rtl.md](attention_rtl.md)).
- Activations come from elsewhere; reading them from the same macros costs ports ([full_rate.md](full_rate.md)). The engine's analytic mapper would charge them there, and is asked here for the sums alone.
- BF16 cells multiply integers with BF16's delays, as in full_rate.md.
- The engine's chip has 2 MiB of shared SRAM here: sixteen arrays of 32 rows with 8 rows loaded and 16 MiB need 842 mm2.
- With memory, an array of 32 rows is given the 16 pseudochannels of one of eight arrays, twice its share. The bus binds first.
- Random operands, one product shape of 2,048 by 1,024. Longer products make the start and end smaller.

```bash
python repro/array_changes/run.py            # both sets and the scores, from what is stored; delete rtl.json to run it all, about six minutes on 4 cores. Needs verilator 5 and g++
python repro/array_changes/predict.py /tmp/again.json     # the first set's predictions again, half a minute
```
