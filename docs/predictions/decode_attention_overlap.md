# Loads and compute inside a GPU decode attention kernel: predictions (Dec 22 2026)

Written before the option ran. Already seen: the published numbers, the current engine's times, and one current kernel in parts (below).

**What is wrong now.** The H100 preset says `fusion.overlap.attention: true`. For a fused kernel the engine reads that as: the last operand byte arrives, then all the compute runs. Llama-3.1-8B, 256 users, 2,048 cached tokens,
one layer's attention: HBM 688.5 us + tensor cores 139.1 + softmax 12.5 = 841 us. The A100, B200 and B300 descriptions say `tiled` instead: a later tile loads while an earlier one computes. So the sum is on the H100 and MI300X only.

**What the kernels do.** One query a sequence, a long cache, blocks of 64 to 176 keys (sources in docs/results/decode_attention_overlap.md):

- A100: the copy of a block's values runs under `Q K^T`; the copy of the next keys runs under softmax and `P V`.
- H100: a producer warpgroup copies keys and values into two buffers, ahead of the warpgroup that computes.
- Not overlapped: the first block's load, the last block's softmax and `P V`, the write of the output, and the second kernel that combines a split cache.

So the kernel takes the longer of its bytes and its compute, plus one block at each end. That is `tiled`.

| Test | Now | With `tiled`, predicted |
|---|---|---|
| H100, Llama-3.1-8B, time for each cached token, bf16 (vLLM: 4.37e-5 ms) | 5.33e-5, +22% | 4.40e-5, +1% |
| The same, FP8 cache and FP8 products (2.37e-5) | 2.70e-5, +14% | 2.2e-5, -7% |
| A100, our runs, time for each cached token at 32 users, `true` against `tiled` | | `tiled` within 5%; `true` 30 to 40% too slow |
| A100, our 14 decode steps | already `tiled` | `true` is worse on every step of 8 users or more |
| H100, NVIDIA's table, Llama-3.1-8B FP8, 128 in 4,096 out (13,731 tokens/s) | 0.93 of it | 1.09 |
| The same, 128 in 2,048 out (21,841) | 1.03 | 1.19 |

The table's rates include the host's work between steps, which is not in the model, so after the change I expect to be above them by 5 to 25% where decode dominates. If a row stays below, the sum was not the cause.
Users at once are not published. I derive them: 95% of the memory left after the weights, FP8 cache as the checkpoint declares, room for each request's full length (`GUARANTEED_NO_EVICT`), at most 2,048.
