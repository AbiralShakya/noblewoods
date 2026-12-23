# A product fused with its element work: what may overlap

An option, off by default: `accuracy: {fused_stages: in_series}` in a chip file. Prediction, written first: [fused_stages.md](../predictions/fused_stages.md). Everything here is modelled, `nw45_vlsr` at 25 C.

**The engine was too cautious.** An array reads and writes its own partial sums while it multiplies. Alone, a product takes the larger of its array time and its SRAM time. Fused with a gate or a softmax it was charged
the sum. Only the element work has to wait.

## From the circuit

Each array has 64 single-port SRAM macros and uses 32 a clock: 256 bytes a 500 MHz clock, 402 bytes in one array clock (318.7 MHz).

| bytes an array clock | BF16, 32 columns | INT8, 64 columns |
|---|---|---|
| input streamed again for each column tile | 128 | 64 |
| partial sums read | 128 | 256 |
| partial sums written | 128 | 256 |
| total, of 402 | **384: fits beside the array** | **576: the array waits for the port** |

A sum is final only after the last pass over its row, so a gate or a softmax starts then. An array's share of the SRAM does not hold the sums of two output tiles, so the lanes are not overlapped with the next tile's product.

    time = max(array, what the products move) + max(lanes, what the lanes move), stage after stage

**Checked word by word** (`vlsr/derivations/fused_stage_sim.py`): one array, one port, every read before its row and every write before the next read of it.

| tile | simulated, port clocks | larger of the two | sum of the two |
|---|---|---|---|
| BF16, 1,024 rows, 384 passes, input streamed | 617,308 | 616,956 | 1,206,268 |
| BF16, 1,024 rows, 64 passes, input from HBM | 103,178 | 102,826 | 167,850 |
| INT8, 4,096 rows, 64 passes, input streamed | 587,271 | 585,728 | 997,032 |

## What it changes

| step on `nw45_vlsr` | before | after | speed | predicted |
|---|---|---|---|---|
| Qwen3-8B, training step, 1 x 1,024 | 7,216 ms | 6,395 ms | 1.13 times | 6,396 ms |
| its forward pass | 2,441 ms | 1,621 ms | **1.51 times** | 1,620 ms |
| Qwen3-8B, prefill, 1 x 4,096 | 610 tok/s | 845 tok/s | **1.38 times** | about 1.3 times |
| Qwen3-8B, decode, 1 x 4,096 | 280.5 tok/s | 293.8 tok/s | 1.05 times | no change |
| Qwen3-8B, decode, 16 x 4,096 | 722.6 tok/s | 722.6 tok/s | none | not predicted |
| Qwen4-35B-A3B, training step, 1 x 1,024 | 13,408 ms | 13,273 ms | 1.01 times | 13,273 ms |
| Qwen4-35B-A3B, prefill, 1 x 4,096 | 1,792 tok/s | 1,936 tok/s | 1.08 times | not predicted |
| Qwen4-35B-A3B, decode, 16 x 4,096 | 624.1 tok/s | 646.7 tok/s | 1.04 times | 1.04 times |

`mlp.gate_up` of Qwen3-8B, forward, 1 x 1,024: 38.99 ms before, 20.32 after: 19.74 for the array and 0.58 for the gate. Its twin in the backward pass, never fused, was always 19.74.
Energy per operation does not change; leakage and clocks follow the shorter step (Qwen3-8B prefill: 0.105 to 0.092 J a token).

**Two places had the same fault.** Kernels priced member by member charged the sum outright. Kernels the mapper plans as one (prefill, decode attention) already ran the array beside its stream, but gave the whole SRAM port to the element work's
stage. The option splits the port by who moves the bytes. I found the second only when the prefill did not move, and had not predicted it: that is also why Qwen3-8B's decode at one user gained 5% where I said none.

## Limits

- The matrix passes of an attention kernel planned as one still count as a single stage, as before.
- No effect on the GPU presets, whose files state their own overlap; `accuracy:` refuses them.
- Every published `nw45_vlsr` number so far is from the cautious rule.
