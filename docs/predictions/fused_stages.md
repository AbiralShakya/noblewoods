# Prediction: what may overlap in a product fused with its element work

Written on Dec 22 2026 before the option was built. The engine's kernel tables with the option off, and the cycle-level check of one array
(`vlsr/derivations/fused_stage_sim.py`), had been seen. The new numbers had not.

**The suspicion.** On `nw45_vlsr` a product alone takes the larger of its array time and its local SRAM time. Fused with an activation or a softmax it takes the sum:
38.99 ms for `mlp.gate_up` of Qwen3-8B (1 x 1,024 tokens, forward), against 19.74 for the same product in the backward pass.

**From the circuit.** The local traffic is the array's own: the input streamed again for each column tile, and partial sums read and written as each row passes. In BF16 that is 128 + 128 + 128 bytes an
array clock; the port moves 256 bytes a 500 MHz clock, 402 an array clock. It fits beside the array (94%). In INT8 it is 64 + 256 + 256 = 576 and does not: the array waits for the port, and the port sets the time.
Either way they run together, or no sum could ever be added. The element work cannot: a score or a gate is final only after the last pass over its row. So

    time = max(array, everything the products move) + max(lanes, what the lanes move)      stage after stage

Two output tiles do not fit an array's share of the SRAM (its sums already exceed it), so the lanes are not overlapped with the next tile's product.

**Expected, by applying that line by hand to the tables:**

| step | now | expected | speed |
|---|---|---|---|
| Qwen3-8B, whole training step, 1 x 1,024 | 7,216 ms | 6,396 ms | 1.13 times |
| its forward pass | 2,441 ms | 1,620 ms | 1.51 times |
| Qwen4-35B-A3B, whole training step, 1 x 1,024 | 13,408 ms | 13,273 ms | 1.01 times |
| Qwen4-35B-A3B, decode, 16 x 4,096 | 25.64 ms | 24.6 ms | 1.04 times |
| Qwen3-8B, decode, 1 x 4,096 | 3.57 ms | 3.57 ms | no change: its attention is mapped as one plan already |
| Qwen3-8B, prefill, 1 x 4,096 | gate_up 22.5 ms a layer | 12.6 + about 0.5 | about 1.3 times |

Energy: the work does not change, leakage and clocks follow the step. The GPU presets fuse with their own rules and state the overlap; I expect no change there and will leave the option to chips built from circuits.
