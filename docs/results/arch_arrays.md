# Changing the matrix array: shape, weight buffering, dataflow (Dec 22, 2026)

**64 rows is already the right height for decode on this chip.** Taller arrays gain at most 9% there, only at batch 64, and lose at
batch 1 and 16. [Prefill](#prefill) is where they pay: 128 rows adds 4% to 17%.
Everything here is modelled: no such chip exists, and only the sizes marked routed below were laid out.

Tok/s on `nw45_vlsr` at 25 C, 4,096 context. Every row has the same 32,768 int8 multipliers, vector lanes, SRAM and HBM.

| Array (int8 rows x columns) | Arrays | Qwen4-35B-A3B b1 | b16 | b64 | Qwen3.5-2B b1 | b16 | b64 | Held back at b64 (35B) by |
|---|---|---|---|---|---|---|---|---|
| 16x16 | 128 | 246 | 334 | 445 | 658 | 1,077 | 1,121 | local SRAM |
| 32x32 | 32 | 336 | 498 | 577 | 1,044 | 1,875 | 1,988 | local SRAM |
| 32x64 | 16 | 336 | 501 | 581 | **1,113** | 2,059 | 2,148 | local SRAM |
| 32x128 | 8 | 313 | 488 | 575 | 1,079 | 2,158 | 2,236 | local SRAM |
| 64x32 | 16 | **345** | **625** | 774 | 982 | 2,786 | 2,765 | local SRAM |
| **64x64 (today)** | 8 | 332 | 624 | 779 | 954 | **2,992** | 2,962 | local SRAM |
| 64x128 | 4 | 316 | 622 | 778 | 776 | 2,974 | 2,890 | local SRAM |
| 128x32 | 8 | 275 | 601 | 806 | 592 | 2,740 | 3,049 | arrays |
| 128x64 | 4 | 281 | 601 | **807** | 561 | 2,830 | **3,230** | arrays |
| 128x128 | 2 | 255 | 595 | 802 | 454 | 2,652 | 3,105 | arrays |
| 128x256 | 1 | 207 | 534 | 740 | 326 | 2,316 | 2,843 | arrays, then the bus |
| 256x32 | 4 | 191 | refused | refused | 253 | 2,121 | 2,799 | does not fit in local SRAM |
| 256x128 | 1 | 175 | 454 | 654 | 208 | 1,785 | 2,412 | arrays, then the bus |
| 256x256 | 1 | refused: needs 1,218 mm2, the die is 840 | | | | | | |

The bf16 mesh beside each array has half the columns. J/token follows run time (0.260, 0.123 and 0.091 today on the 35B); its lowest
value is 0.090 at 128x64, batch 64. Rows, joules and per-boundary times: [arch_arrays.json](arch_arrays.json).

## What would surprise you

**1. Rows decide it; columns hardly matter.** On the 35B, 32x32, 32x64 and 32x128 are within 3% of each other at batch 16 and 64. A
weight-stationary array adds up K in blocks of R, and each block rereads and rewrites the partial sums: 8/R bytes per multiply. Our
local SRAM gives 3,213 bytes a cycle to 32,768 multipliers, so it keeps up only above **82 rows** (8 x 32,768 / 3,213). Below that a
short array waits for the accumulator, not for weights or arithmetic. The rule was written before the runs, and the crossing falls
between 64 and 128 rows as it says. To use another chip, put in its own SRAM rate and multiplier count.

**2. In a mixture-of-experts model, a bigger batch does not feed the array.** At batch 64 with 8 of 256 experts per token, an expert
sees two tokens on average. So the expert kernels pay for loading weights at every batch size: going from 64 to 128 rows takes them
from 2.7 to 5.0 ms at batch 16, which cancels the gain everywhere else (8.8 to 7.5 ms). Attention during decode has the same problem:
each sequence brings its own keys and values, so one row streams through per head. The dense 2B model at batch 64 is where tall
arrays pay (+9%).

**3. Past 128 rows the wires take over, because an array's edge grows slower than its area.** The controller bus reaches each array
through a corridor as wide as the array's own tile. With the same silicon in fewer arrays, total bus bandwidth falls as the square
root of their number: 4.08 TB/s for 8 arrays, 2.04 for 2, 1.44 for one. The single 128x256 array is bus-bound at batch 1.

## Prefill

Batch 1, tok/s of prompt. Same chips, same multipliers.

| Array | 35B, 4k | 35B, 32k | 2B, 4k | 2B, 32k |
|---|---|---|---|---|
| 16x16 | 722 | 672 | 1,561 | not run |
| 32x32 | 1,278 | 1,162 | 2,622 | not run |
| 32x64 | 1,312 | 1,193 | 2,747 | 1,443 |
| 32x128 | 1,319 | 1,204 | 2,777 | not run |
| 64x32 | 1,744 | 1,570 | 3,774 | not run |
| **64x64 (today)** | 1,792 | 1,615 | 3,851 | 1,885 |
| 64x128 | 1,799 | 1,627 | 3,863 | not run |
| 128x32 | **2,019** | **1,775** | 4,435 | not run |
| 128x64 | 2,005 | 1,765 | 4,497 | **1,962** |
| 128x128 | 1,992 | 1,755 | 4,513 | not run |
| 128x256 | 1,936 | 1,718 | 4,475 | not run |
| 256x32 | 1,918 | 1,713 | 4,649 | not run |
| 256x128 | 1,936 | 1,703 | **4,747** | not run |

- **The 82-row rule holds, and the penalty for height is gone.** At 32 rows local and shared SRAM hold the arrays back; at 128 the arrays
  themselves do. A 4k prompt gives each expert 128 rows on average, which hides weight loading: expert time falls from 531 to 395 ms at
  128 rows, where in decode it doubled. A single 256x128 array beats today's here and runs at a half to a fifth of its speed in
  batch-1 decode.
- **Above 128 rows there is little left:** the 35B loses 3-4% and the 2B gains up to 6%.
- **Long prompts blunt the gain:** +12% at 4k and +9% at 32k on the 35B, +17% and +4% on the 2B. On the 35B, attention grows from 10% to
  20% of the time, and most of its SRAM traffic does not shrink with rows (4,082 to 3,752 ms).
  On the 2B it is over half the time and gets 5% slower at 128 rows.
- **So the choice is a serving choice.** Going from 64x64 to 128x64 buys 12% on 4k prompts for 15% off batch-1 decode and 4% off batch 16.

## Weight buffering (64x64, Qwen4-35B-A3B, tok/s)

| Option | b1 | b16 | b64 |
|---|---|---|---|
| Today: 32 rows a cycle, second weight register, folds back to back | 332 | 624 | 779 |
| 16 rows a cycle | 277 | 573 | 752 |
| 8 rows | 196 | 487 | 665 |
| 4 rows | 123 | 369 | 533 |
| 1 row (Gemmini's own shift chain) | 38 | 135 | 244 |
| Second register, but the array drains after every fold | 20 | 70 | 124 |
| One register: load, compute, drain | 20 | 69 | 123 |

**The second weight register buys 1%. Starting the next fold before the last one drains buys 6x at batch 64 and 17x at batch 1.** They
are usually described as one feature. A drain is 126 cycles, and most folds here do 1 to 64 cycles of work.

## Dataflow (64x64, tok/s)

| | 35B b1 | b16 | b64 | 2B b1 | b16 | b64 |
|---|---|---|---|---|---|---|
| Weight-stationary (today) | 332 | 624 | 779 | 954 | 2,992 | 2,962 |
| Output-stationary | 44 | 212 | 397 | 97 | 1,187 | 2,432 |
| Whichever is faster, kernel by kernel (upper bound) | 332 | 625 | 824 | 954 | 2,996 | 3,158 |

- Output-stationary puts the batch on the rows, so experts and attention leave most rows idle. Experts go from 8 to 86 ms at batch 64.
- For plain matrix products at batch 64 it wins, since no partial sums leave the array. A chip able to do both would gain at most 6-7%.
  That bound ignores the mode switch and the extra registers.
- It also costs 6% more array area. Our bf16 multiplier-adder takes three cycles, so each PE needs three sums in flight, twice over.
- The engine fuses attention only on weight-stationary arrays. That is part of the attention loss, not of the expert loss.
- **Row-stationary is refused.** It saves work by sliding a filter row ([Eyeriss](https://doi.org/10.1109/JSSC.2016.2616357)), which a
  matrix multiply does not have. AccelForge's mapping here has no such mode and we have no PE with a scratchpad.

## Constant area, and 256x256 at 7 nm

Area per multiplier falls from 14,832 um2 at 16x16 to 13,790 at 64x64 and 13,533 at 256x256. So constant area is nearly constant
multipliers: the space of eight 64x64 arrays holds 119 of 16x16 (7% fewer multipliers), 31 of 32x32 (3% fewer), two 128x128 or one
128x256. No ranking above would change. Energy per multiply moves by under 1%.

At 7 nm (predictive) 256x256 fits, with 65,536 multipliers and twice the local SRAM and requested bus. Qwen4-35B-A3B, tok/s:

| | b1 | b16 | b64 |
|---|---|---|---|
| 16 of 64x64 | 308 | 758 | 990 |
| 4 of 128x128 | 312 | 744 | 1,015 |
| 1 of 256x256 | 195 | 571 | 830 |

## How each size was priced, and the check

Each mesh is composed from our routed 8x8 block. Against meshes we did route:

| Check | Area | Power | Clock period |
|---|---|---|---|
| int8 16, 32, 64 square, blocks joined in a routed top | within 0.1% | within 0.6% | ours 1.7-1.8% short |
| bf16 16 and 32 square, the same way | within 0.1% | within 2.1% | ours 3.7% and 6.1% short |
| Four meshes placed and routed as one block | ours 12-56% large | energy per multiply within 2.1% | ours up to 19% short |

No mesh above 64 rows was routed. The loader, accumulator and removed or added registers are hand values scaled by size.

## Against the prediction ([written first](../predictions/arch_arrays.md))

| | Predicted | Got | |
|---|---|---|---|
| 35B, b1, 16 / 32 / 128 rows | 248 / 330 / 260 | 246 / 336 / 255-281 | right |
| 35B, b16, 128 rows | 652 | 595-601 | miss: experts were assumed to see the whole batch |
| 35B, b64, 16 / 32 / 128 rows | 358 / 560 / 860 | 445 / 577 / 802-807 | 16 rows a miss |
| 2B, b16, 16 / 32 rows | 1,527 / 2,271 | 1,077 / 1,875 | miss: narrow arrays reread inputs from shared SRAM |
| 256 rows, b16 (35B) | 652 (upper bound) | 454 or refused | miss |
| Drain every fold, b1 / b16 / b64 | 14 / 179 / 514 | 20 / 70 / 124 | direction right, size wrong for the same expert reason |
| Output-stationary, b1 / b16 / b64 | 27 / 328 / 860 | 44 / 212 / 397 | miss: predicted a win at b64 |

| Prefill, 35B, 128 rows, 4k / 32k | 2,022 / 1,939 | 1,992-2,019 / 1,755-1,775 | 4k right; 32k high: I scaled attention's traffic as partial sums |
| Prefill, 35B, 16 / 32 rows, 4k | 665 / 1,202 | 722 / 1,278-1,319 | 6-10% low |
| Prefill, 2B, 128 rows, 4k / 32k | +9% / +9% | +15-17% / +4% | miss, both ways |
| Prefill, 35B, 256 rows | up to 3% above 128 | 3-4% below | miss |
| 256x32 may be refused in prefill | | it ran | miss |

## What is weak

- **Clock.** Every size runs at 3.138 ns. The routed bf16 mesh slows by 2.5% from 16 to 32 rows. If that continues, the 3-4% gain of 128
  rows on the 35B is inside the error. Treat 64 and 128 rows as tied there.
- **The bus** enters each array from one side. Feeding a big array from two sides would soften finding 3.
- **SRAM regions.** The engine lets an array use one SRAM region's ports. With fewer than 8 arrays I merge regions, one per array, at the same
  capacity and ports. Without that, 128x128 on the 2B at batch 16 reads 2,188 instead of 2,652.
- **Not priced:** skew and deskew registers at the array edge, power-grid drop, and the pipeline registers a loader bus over 64 rows would need.
- Prefill is batch 1 only, and Qwen3.5-2B at 32k covers three shapes: one point takes over 20 minutes and 3 GB to simulate.

## Run it

```bash
python tools/array_sweep.py shape --designs 64x64 128x64 --models qwen4_35b_a3b --batches 16 --jobs 2     # about a minute
```

In a chip file (fields and limits: `vlsr/array_design.py`):

```yaml
compute:
  arrays:
    count: 4
    shape: [128, 64]                    # powers of two, 16 to 256
    dataflow: weight_stationary         # or output_stationary
    weight_load: {rows_per_cycle: 32, mode: broadcast, buffer: pipelined}     # or double, single; or mode: shift_chain
    accumulator: hand
    bus_bytes_per_cycle: 16384          # optional: do not let the new weight ports resize the bus
```

A file with none of `shape`, `dataflow`, `buffer` or `bus_bytes_per_cycle` runs exactly as before, and stating today's array gives the
same tok/s and J/token to the last digit at all six points.
