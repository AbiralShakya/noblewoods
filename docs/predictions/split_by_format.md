# How 840 mm2 divide in each number format: prediction

Written on 26 December 2026, 6:58 PM Pacific, before any split but A and D was priced by the engine in a 4-bit format or on a chip with a BF16 mesh only.
**Read before:** [fixed_area.md](../results/fixed_area.md), [array_area.md](../results/array_area.md) (INT8 and BF16 at the slices' area), [array_layout_bf16.md](../results/array_layout_bf16.md), and tokens/s of A and D in the 4-bit formats without D's larger buffer: 312.4 and 587.3 with INT4 weights, 302.9 and 567.0 in NVFP4.
**Run before:** the spreadsheet over 13,050 splits in each format (analytical estimate, [format_split.py](../../repro/split_by_format/format_split.py)), checked on the INT8 and BF16 points of array_area.md: within 7% of the engine at 16 and 64 users on the hybrid model, 10 to 33% too fast at one.

## The equation at each format's widths

An expert's larger product has 2,048 inputs and N = 1,024 outputs. Weights a clock it can be given, D's arrays:

$$\min\left(A\,C\,r,\ \ \frac{8\,N R}{hR + 2},\ \ \frac{8 \times 5{,}431}{b}\right)$$

r rows loaded a clock, 8 sums a block, h clocks a row (1, in BF16 3), b bits a weight on the bus of 5,431 bytes. C is 64, in BF16 32.

| | b | Loader, A C r | Wait for a sum | Bus |
|---|---:|---:|---:|---:|
| INT8, FP8 | 8 | 8,192 | 7,944 | **5,431** |
| NVFP4 | 4.5 | 8,192 | **7,944** | 9,655 |
| MXFP4 | 4.25 | 8,192 | **7,944** | 10,223 |
| INT4 weights | 4 | 8,192 | **7,944** | 10,862 |
| BF16 | 16 | 4,096 | **2,703** | 2,716 |

A dense tile of 16 users takes max(16, R/r, 8CMA/P) clocks: 16, 4, 16 in INT8 and the 4-bit formats, 16, 4, 8 in BF16. With full ports the tokens bind, so dense products want multipliers in every format.

**So:** the bus binds experts above 8 x 5,431 / 7,944 = 5.5 bits a weight, the wait for a sum below. Halving the bytes gives the experts 1.46 times and not 2.

## What I expect at the slices' area, Qwen4-35B-A3B, 16 users

| Format | Split | Over A in the same format | Over D |
|---|---|---:|---:|
| INT8, FP8 | 8 of 128x64, 16 rows loaded, lanes x3 | 2.0 | 1.22 |
| INT4 weights | the same arrays with 32 rows loaded, lanes x2.5 | 2.55, between 2.4 and 2.7 | 1.35 |
| NVFP4 | the same, lanes x3 | 2.5, between 2.35 and 2.65 | 1.34 |
| MXFP4 | the same | 2.55, between 2.4 and 2.7 | 1.36 |
| BF16, its own mesh only | 23 of 64x64, 8 rows, lanes x3 | 1.6, between 1.45 and 1.75 | 1.2 |

Why 32 rows in 4 bits: an expert's second product, 512 inputs, has 4 folds on 128 rows and 8 sums, so it never waits and can use the whole bus, 10,862 weights a clock. That needs more loader than 8,192.

- **What the smaller 4-bit cells buy:** next to nothing at 16 users on the hybrid model (under 3% over INT4 weights in INT8 cells), 5 to 10% on Qwen3-8B, where an eleventh array fits.
- **Qwen3-8B:** 8 of 128x64 or 11 of 128x64 with 8 rows, in every format; over A 2.3 to 2.8 in INT8 and 4 bits, 2.0 to 2.5 in BF16.
- **At today's area:** within 8% of D in every format but BF16, whose missing INT8 mesh lets 15 arrays of 128x32 in: 1.10 to 1.15 over D.
- **Energy at the same traffic:** no order kept at any size.

## The control that could refute it

1. The INT8 split with 32 rows loaded and not 16 must gain nothing in INT8 (under 2%) and something in each 4-bit format (3 to 8%).
2. A bus 1.5 times as wide must bring INT8 over 1.15 and the 4-bit formats under 1.12.
3. If the 4-bit formats give the experts more than 1.55 times INT8's rate on D, the wait is not what binds, and the equation is wrong.
