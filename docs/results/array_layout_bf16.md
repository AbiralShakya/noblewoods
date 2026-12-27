# Does split D hold in BF16?

27 December 2026 (UTC), in progress. A layout of a slice in open tools, and simulations; no chip exists. Predictions, written first: [array_layout_bf16.md](../predictions/array_layout_bf16.md). RTL, scripts and how to run them: [array_slice_bf16](../../physical/openroad/array_slice_bf16/README.md).

D is 64 rows with twice the sum ports and 16 weight rows loaded a clock, 2.5 times the lanes and 2 MiB of shared SRAM ([fixed_area.md](fixed_area.md)). Its 1.61 is with INT8 weights.

**In simulation D's gain shrinks in BF16 and does not vanish: 1.33 on Qwen4-35B-A3B and 1.15 on Qwen3-8B, against 1.61 and 1.52 in INT8. The layout is still running.**

## In tokens

Simulation by the repository's engine, `nw45_vlsr_realistic`, decode, 16 users, 4,096 tokens, 25 C. BF16: weights, activations and products; the cache is BF16 in every row.

| Tokens/s, and over A | Qwen4-35B-A3B, INT8 | Qwen4-35B-A3B, BF16 | Qwen3-8B, INT8 | Qwen3-8B, BF16 |
|---|---:|---:|---:|---:|
| A | 305.6 | 213.7 | 261.0 | 210.3 |
| A with all the ports | 365.6, 1.20 | 222.8, **1.04** | 334.3, 1.28 | 218.0, **1.04** |
| D without its lanes | 410.1, 1.34 | 256.5, 1.20 | 391.5, 1.50 | 241.0, 1.15 |
| D without its loader | 428.9, 1.40 | 243.0, 1.14 | 337.5, 1.29 | 218.9, 1.04 |
| D without its ports | 388.8, 1.27 | 268.1, 1.25 | 273.9, 1.05 | 218.2, 1.04 |
| **D** | **491.3, 1.61** | **283.8, 1.33** | **395.8, 1.52** | **242.1, 1.15** |
| A, mJ a token | 186.8 | 337.0 | 241.2 | 390.2 |
| D, with all its changes, mJ a token | 140.7 | 286.4 | 196.6 | 369.4 |

**Why.** A dense tile of $M$ tokens on 64 x 32 BF16 cells waits $8 \cdot 32 \cdot 8 M / 2048 = M$ clocks for its FP32 sums at today's ports, which is how long it computes. INT8 waits $2M$. So the added ports have no dense product to speed up. What is left is attention, whose keys and values come from the same SRAM: ports and loader together take it from 25.3 to 15.7 ms a step on Qwen3-8B, neither alone does.
The loader still helps the experts, until the bus from the HBM controllers is full: it sets 31 of D's 56 ms a step.

Energy is a step's without idle time. The BF16 weights of Qwen4-35B-A3B need 113 GB and the chip's two stacks hold 103, so all its BF16 rows have stacks of 16 dice in place of 12.

**At the BF16 cell's own slow period.** The engine gives the BF16 mesh 3.138 ns typical and 6.02 slow, 1.92 times. The same circuit laid out for NanGate45's slow library takes 8.35 ns ([one_corner.md](one_corner.md)). The BF16 mesh sets the clock of the whole die, also when the weights are INT8, since attention runs in it:

| Tokens/s | A | D | D over A |
|---|---:|---:|---:|
| Qwen4-35B-A3B, INT8, at 8.35 ns | 223.7 | 359.3 | 1.61 |
| Qwen4-35B-A3B, BF16, at 8.35 ns | 157.6 | 207.9 | 1.32 |
| Qwen3-8B, INT8, at 8.35 ns | 188.3 | 289.9 | 1.54 |
| Qwen3-8B, BF16, at 8.35 ns | 151.8 | 176.3 | 1.16 |

The clock takes 26 to 28% off both chips and leaves their ratio. The vector lane is slower still at that library, 10.77 ns, and is not counted here.

## The cell alone

A 2 x 2 block asked for 6.2 ns against the slow and fast libraries, extracted wires (`results/cell_alone_6p2.txt`):

| Registers inside | Slow | Typical | Placed cells, um2 a cell |
|---|---:|---:|---:|
| 2, the engine's cell | **8.17 ns** | 2.80 | 5,893 |
| 3 | 6.79 | 2.29 | 6,576 |

Neither meets 6.2 at the slow library. At typical both are under the engine's 3.138. Asking for 6.2 in place of 7.5 took 2% off the two-register cell.

## The layouts so far

RTL: every sum of both forms equals the exact one, 4,408 in seven programs, each product exact and each addition rounded once to FP32; no port conflict. One block too few gives 190 of 192 and 380 of 384 wrong, and one changed bit of one operand is caught (`check_rtl_bf16.sh`).

| 64 x 32 mesh with its feeding, mm2, at 60% cell use, from synthesis (an estimate, before repair and clock tree) | A | D |
|---|---:|---:|
| Cells: 4,960 um2 (D 4,880) each | 10.16 | 10.00 |
| Activation skew, 97,792 bits | 0.45 | 0.45 |
| Loader skew | 0.51 | 1.45 |
| All standard cells | 11.2 | 12.1 |
| The mesh, at 60% | **18.7** | **20.1** |
| What the engine charges: routed 8 x 8 block at 49% use, loader, activation skew | 46.8 | 48.7 |

The engine charges 2.4 to 2.5 times the area, for A and D alike. Most of it is the stored block: its cell is 10,185 um2 where ours, the same arithmetic, is 5,490 to 5,890 when routed alone. For eight arrays that is over 200 mm2 of the 840.

Early global routing, from the placed blocks: D has no overflow, metal 4 at 56% and metal 6 at 61%. The baseline, in the narrower block its rule gives, is still short of tracks after seven extra passes and is laid out again in D's width.
