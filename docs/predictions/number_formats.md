# Prediction: number formats, end to end, on nw45_vlsr

Written Dec 22 2026 before any format block was measured and before any system point other than today's baseline was run.
One exception: the FP4 cell was routed once to debug the flow, and its area (6,002 um2 for 16 cells) was seen. No power was.

Conditions: `nw45_vlsr`, fast mode (25 C), Qwen4-35B-A3B decode at 4,096 tokens. Baseline: 331.93 and 624.04 tok/s, 0.2598 and
0.1232 J/token at batch 1 and 16. Formats today: INT8 weights and activations, BF16 KV cache, FP32 recurrent state, INT32 and
FP32 accumulators.

## 1. How many bits a sum needs

A sum of K products of integers with |a| <= A and |w| <= B is at most K A B. A signed register of W bits holds +-(2^(W-1) - 1).
So W = floor(log2(K A B)) + 2.

| cells | A, B | sum over | largest sum | bits |
|---|---|---|---:|---:|
| INT8 x INT8, inside the 64-row mesh | 127, 127 | 64 | 1,032,256 | 21 |
| INT8 x INT8, accumulator SRAM | 127, 127 | 2,048 | 33,032,192 | 26 |
| INT8 x INT8, accumulator SRAM | 127, 127 | 4,096 | 66,064,384 | 27 |
| INT4 weight x INT8, mesh | 7, 127 | 64 | 56,896 | 17 |
| INT4 weight x INT8, SRAM | 7, 127 | 4,096 | 3,641,344 | 23 |
| MXFP4 (E2M1, units of 1/2), one block | 12, 12 | 32 | 4,608 | 14 |
| NVFP4 (E2M1, units of 1/2), one block | 12, 12 | 16 | 2,304 | 13 |
| FP8 E4M3 (units of 2^-9), mesh | 229,376 each | 64 | 3.37e12 | 43 |
| MXFP8 E4M3, one block | 229,376 each | 32 | 1.68e12 | 42 |

Two widths matter, not one: the register each cell adds into sees at most 64 rows, and only the accumulator SRAM sees all of K.
INT32 is 11 bits too wide in the first and 5 or 6 in the second.

## 2. Circuits (4 x 4 cells, NanGate45, routed, 3.138 ns; same operands in every format)

Flip-flops per cell. Gemmini's cell holds the sum, a weight chain and two weight registers all at accumulator width, plus 16
other bits: 16 + 4W. A weight-stationary-only cell holds 16 + W + 3 x weight bits.

| block | flip-flops | area | idle clock | energy per MAC |
|---|---:|---:|---:|---:|
| Gemmini cell, 32 to 27 bits | 144 to 124 | -12 % | -14 % | -7 % |
| Gemmini cell, 32 to 21 bits | 144 to 100 | -24 % | -31 % | -15 % |
| INT4 x INT8, 17 bits (against INT8, 32 bits, same cell) | 45 / 72 | -45 % | -38 % | -55 % |
| FP4, 14 bits (same) | 38 / 72 | -60 % | -47 % | -75 % |
| FP8 E4M3, 43 bits (same) | 83 / 72 | +80 % | +15 % | +70 % |

Block foot (scale, convert, FP32 add): MXFP4 6 pJ per block of 32 = 0.19 pJ/MAC. NVFP4 8 pJ per block of 16 = 0.5 pJ/MAC.
MXFP8 10 pJ per 32 = 0.3 pJ/MAC. So NVFP4's scales should cost more than its multipliers.

## 3. System

Baseline terms used: at batch 16 the expert read is 8.70 of 25.64 ms and bound by HBM; its bytes cost 46.6 pJ/B through every
boundary. INT8 array MACs are about 4 % of energy, HBM traffic about 24 %.

| change | tok/s, batch 1 | tok/s, batch 16 | J/token, batch 1 | J/token, batch 16 |
|---|---:|---:|---:|---:|
| INT accumulator 21 bits in the mesh, 27 in SRAM | 0 % | +1.4 % | -1.6 % | -2.5 % |
| FP32 to FP24 accumulator in attention | +1.7 % | +2.8 % | under 1 % | -1.5 % |
| INT4 weights, unpacked by wiring, INT8 activations | +20 % | +22 % | -29 % | -26 % |
| MXFP4 weights unpacked on the vector lanes, INT8 arithmetic | slower | -63 % (49 ms of converts: 16 G weights / 326 G/s) | worse | worse |
| MXFP4 weights and activations in FP4 cells | +19 % | +18 % | -28 % | -25 % |
| NVFP4, same | +18 % | +16 % | -26 % | -23 % |
| MXFP8 weights and activations in FP8 cells | -2 % | -2.5 % | +3 % | +5 % |
| BF16 weights and activations | about -40 % | about -36 % | +60 % | +60 % |
| Recurrent state FP32 to BF16 | 0 % | 0 % | 0 % | -1.3 % |
| KV cache BF16 to INT8 | 0 % | 0 % | under 1 % | -0.8 % |

So: the largest saving is stored weight width, at the HBM boundary, on the expert read. The MAC format itself is worth under
5 % of energy. A narrower integer accumulator is free (exact, never overflows) at 21 bits in the mesh and 26 or 27 in SRAM.

## Addendum, Dec 22, 3:25 PM ET

The work moved to the `additions` branch, whose defaults differ (sampler, softmax form), so its own baseline is used below.
Seen before this was written, on the earlier branch with unmodified INT8 cells: BF16 recurrent state made batch 16 5.7 % slower and
1.5 % more energy, because its casts take vector-lane slots; INT8 KV cache 9 % slower for the same reason; INT4 weights widened
on the lanes 101 tok/s (6 times slower, not 2 to 3). Those three predictions above are misses. A BF16 copy of the model does not fit in
two HBM4 stacks.

New prediction, before any run: with one port converter per lane (`compute.special_units.port_converters: {count: 1024}`), the
casts overlap the lane work, so BF16 state costs no time and saves 1.3 % energy at batch 16, and INT8 KV costs no time. Int4 has no
port converter, so INT4 weights widened on the lanes stay slow.
