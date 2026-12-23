# Prediction: changing the matrix array itself (Dec 22, 2026)

Written before any changed array was run. Known when this was written: the unchanged `nw45_vlsr` runs at 25 C and 4,096
context (batch 1, 16, 64), their per-operation times, and the engine's source. Nothing below was fitted to a changed run.

Added at 3:22 PM ET, when this work moved onto the `additions` branch: the text below is as first written, against the older branch.
On `additions` the unchanged chip gives 331.5, 624.0 and 778.8 tok/s on Qwen4-35B-A3B and 953.9, 2,991.5 and 2,961.7 on Qwen3.5-2B
(batch 1, 16, 64), within 0.5% of the "known" column, so the predictions stand unchanged. By then I had seen trial runs on the
older branch: the batch-1 shapes, 16, 32 and 128 rows at batch 16, and output-stationary. The predictions were not revised.

## What is held constant

`nw45_vlsr` has 8 arrays of 64x64 int8 (each with a 64x32 bf16 mesh), so 32,768 int8 multipliers. The sweep keeps that total,
the vector lanes, the 2 MiB local SRAM and its 1.024 TB/s port, the shared SRAM, the bus and the HBM. An R x C array has a bf16
mesh of R x C/2, as today.

## The hand rule

A weight-stationary array adds up K in blocks of R. Every block after the first reads and rewrites the 32-bit partial sums:

    partial-sum bytes per multiply = 2 x 4 / R
    local SRAM delivers 1.024e12 / 0.31867e9 = 3,213 bytes per cycle
    arrays do 32,768 multiplies per cycle
    SRAM time = array time  when  R = 8 x 32,768 / 3,213 = 82 rows

Below about 82 rows the local SRAM holds the arrays back. Above it, more rows cannot help. Columns do not enter at all.

Loading weights: the widest broadcast loader we routed writes 32 rows per cycle. An 8-bit, 32-row bus takes 72 um of wiring over
a 51 um wide column, so it already needs two metal layers; I do not allow wider. Then an R-row array loads in R/32 cycles
(1 at 32 rows, 2 at 64, 4 at 128, 8 at 256). A fold lasts max(batch, load), so this only matters when batch is small.

## Predicted tok/s (scaling each operation's array and local-SRAM time, all else unchanged)

| Model, batch | R=16 | R=32 | R=64 (known) | R=128 | R=256 |
|---|---|---|---|---|---|
| Qwen4-35B-A3B, 1 | 248 | 330 | 332 | 260 | 167 |
| Qwen4-35B-A3B, 16 | 320 | 483 | 624 | 652 | 652 |
| Qwen4-35B-A3B, 64 | 358 | 560 | 779 | 860 | 860 |
| Qwen3.5-2B, 1 | 728 | 1,137 | 958 | 619 | 335 |
| Qwen3.5-2B, 16 | 1,527 | 2,271 | 2,992 | 3,013 | 3,013 |
| Qwen3.5-2B, 64 | 1,519 | 2,254 | 2,962 | 3,082 | 3,082 |

Not in the table: unused rows and columns when a matrix does not divide evenly, and fill and drain. Both hurt large arrays, so
the R=256 column is an upper bound. Shapes of equal R and different C should differ by a few percent only.

- Best shape: about 128 rows at batch 16 and above, 32 to 64 rows at batch 1.
- A 256x256 pair of meshes is 885 mm2 at 45 nm. It does not fit the 840 mm2 die: it should be refused.

## Weight buffering, 64x64, Qwen4-35B-A3B tok/s

| Option | batch 1 | batch 16 | batch 64 |
|---|---|---|---|
| Today: next weights load during this fold, folds back to back, 32 rows/cycle | 332 | 624 | 779 |
| Two weight registers, but the array drains between folds | 14 | 179 | 514 |
| One weight register: load, compute, drain in turn | 14 | 177 | 511 |
| Today's, with one row per cycle | 27 | 328 | 779 |

So the second register alone buys almost nothing (under 2%); issuing folds back to back buys nearly all of it.

## Dataflow, 64x64 output-stationary, Qwen4-35B-A3B tok/s

M (the batch) sits on the rows, so at batch 1 only 1 of 64 rows works. No partial sums leave the array.

Predicted 27 at batch 1, 328 at batch 16, 860 at batch 64, if fused kernels stay fused. The engine only fuses kernels on
weight-stationary arrays, so the real run may be worse.

Bf16 output-stationary needs three accumulators per multiplier, because our bf16 multiplier-adder takes three cycles and each sum
feeds itself.

## Area and energy

The block composition gives 14.8, 14.1, 13.7, 13.6 and 13.5 thousand um2 per multiplier position at 16, 32, 64, 128 and 256
square: 7% from 16 to 64, 2% from 64 to 256. Energy per multiply moves by under 1%. J/token should therefore follow run time:
static and clock power are most of it.

---

# Prefill (added Dec 22, 2026, about 4:25 PM ET, before any changed array ran prefill)

Known: the unchanged chip's prefill at batch 1 (Qwen4-35B-A3B 1,792 tok/s at 4k and 1,615 at 32k; Qwen3.5-2B 3,851 at 4k; the 2B at 32k
was still running), its per-operation times, and all the decode results. Same method: scale each matrix kernel's partial-sum time by 64/R.

What is different from decode: thousands of rows stream through every fold, 128 per expert at 4k. Loading weights (at most 8 cycles)
and filling the mesh (at most about 900) are hidden, so the penalty on tall arrays should vanish. The 82-row rule should decide
everything, except where a kernel keeps its partial sums in the shared SRAM, which is twice as fast: there the crossing is at 41 rows.

| Tok/s, batch 1 | R=16 | R=32 | R=64 (known) | R=128 | R=256 |
|---|---|---|---|---|---|
| Qwen4-35B-A3B, 4k | 665 | 1,202 | 1,792 | 2,022 | 2,070 |
| Qwen4-35B-A3B, 32k | 568 | 1,043 | 1,615 | 1,939 | 1,994 |
| Qwen3.5-2B, 4k | 1,517 | 2,666 | 3,851 | 4,190 | 4,203 |
| Qwen3.5-2B, 32k, relative to R=64 | 0.39 | 0.69 | 1 | 1.09 | 1.09 |

- Tall arrays win everywhere: +13% to +20% on the 35B, +9% on the 2B. 256 rows adds under 3% more and is an upper bound.
- Arrays of equal height should be within 3% of each other. The bus should not bind, even with one array.
- 256x32 may be refused, as it was in decode, because its partial sums do not fit beside the staging buffers.
