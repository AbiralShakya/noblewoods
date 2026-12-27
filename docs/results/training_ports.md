# Training does not need the ports (Dec 27, 2026)

**In a training pass twice the partial-sum ports are worth almost nothing: 1.00 to 1.01 times on two dense models, 1.05 on the forward pass of one with experts, 1.10 at its full depth. An array has half as many BF16 columns as INT8 columns, so 32 ports carry every sum it makes. An earlier page said 1.2 to 1.4 for some passes; that was our planner.**

The pair of [fair_baseline.md](fair_baseline.md): eleven 64x64 arrays, 32 or 64 ports each, 835 mm2, 45 nm. One sequence of 4,096 tokens in BF16, the first four layers. Simulations; no chip exists. Prediction, written first: [training_ports.md](../predictions/training_ports.md). `python repro/training_ports/run.py run`.

## By hand

| A 64x64 array, each clock | INT8 | BF16 |
|---|---:|---:|
| Columns in use | 64 | 32 |
| Sums read and written, 4 bytes each way | 512 B | 256 B |
| 32 ports of 8 bytes carry | 256 B | 256 B |
| So 32 ports are | half of what it needs | **just enough** |
| Activations read, 64 rows | 64 B | 128 B |

**Just enough leaves no room for anything else.** If the activations are read through the same ports, a BF16 product needs 384 bytes a clock, and 32 ports take 1.5 times as long as the multipliers. They need not be. The shared SRAM carries 372 bytes a clock for each of the eleven arrays and activations take 128.

## What was wrong

Our engine ran a product and its activation function as one kernel wherever it could. Those kernels are planned by the simpler of two mappers, which reads activations through the ports beside the array. Apart, the other mapper plans the product. It reads activations from the shared SRAM, and 32 ports then keep up: in one feed-forward product the multipliers take 55 ms and the sums' ports 55.

`choices: {epilogue: faster}` in a chip file now prices a pair both ways and keeps the faster. The default is still `fused`, so that published numbers stand until they are run again.

<!-- table:passes -->

| | Pass, four layers | Fused, as published: s with 32 and 64 ports | Times as fast | Each product in its faster form | Times as fast | The same, sums beside the arrays only | Times as fast | 32 ports, faster form over fused |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | forward | 2.45, 1.89 | **1.30** | 1.91, 1.88 | **1.01** | 1.91, 1.88 | **1.01** | 1.28 |
|  | backward | 3.69, 3.67 | **1.00** | 3.69, 3.67 | **1.00** | 3.69, 3.67 | **1.00** | 1.00 |
| Muse Glimmer 30B | forward | 5.48, 4.12 | **1.33** | 4.13, 4.11 | **1.00** | 4.13, 4.11 | **1.00** | 1.33 |
|  | backward | 8.25, 8.24 | **1.00** | 8.25, 8.24 | **1.00** | 8.25, 8.24 | **1.00** | 1.00 |
| Qwen4-35B-A3B | forward | 1.41, 1.09 | **1.29** | 1.13, 1.08 | **1.05** | 1.13, 1.08 | **1.05** | 1.24 |
|  | backward | does not fit |  | does not fit |  | does not fit |  | |

<!-- end -->

- **The plain chip gains most from the better plan:** its forward pass runs 1.24 to 1.33 times as fast, the last column. No silicon is involved.
- Qwen4-35B-A3B's 1.05 is over the 1.03 I predicted.
- "Sums beside the arrays only" is what our RTL and layouts have. It gives the same.
- What the faster form costs: more reads of weights from HBM, 545 GB in place of 154 for a forward pass of these four layers of Qwen3-8B, at about the same energy.
- **Not run:** batches of more than one sequence, other shapes of array, a training step on many chips. Qwen4-35B-A3B's backward pass does not fit the chip's memory.
