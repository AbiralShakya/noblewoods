# Prediction: very large models on many chips, and the backward pass

Part A was written on Dec 22 2026 before any new split or released-format run. Bytes and FLOPs below are hand counts from each `config.json`; times are those
counts over a rate. Misses are kept at the end.

**Already seen, so not blind.** The refusal in the task (290.5 and 250.2 GB per chip), `docs/results/arch_models/tables.md`, and
`docs/results/number_formats.md`, which says that casting 4-bit weights on our vector lanes is 4 to 11 times slower than widening them by wiring.

## A1. Where the 210 GB comes from

Kimi-K3.1-Pro has 2,722.7 B expert parameters and 56.9 B others. In the released formats that is 1,446.5 GB (MXFP4, 4.25 bits a value) and 113.8 GB (BF16).

| copied to every chip under expert parallelism | parameters | BF16 |
|---|---|---|
| Kimi Delta Attention, 69 layers | 30.61 B | 61.2 GB |
| shared experts, 92 layers | 12.16 B | 24.3 GB |
| latent attention, 24 layers | 5.76 B | 11.5 GB |
| down and up projections around the experts | 4.73 B | 9.5 GB |
| embedding and head | 2.35 B | 4.7 GB |
| first dense layer, routers, norms | 1.33 B | 2.7 GB |
| **all** | **56.9 B** | **113.8 GB** |

`vlsr rack` took the share 113.8 / 1,560.3 = 7.3% from the released formats and applied it to the run's own total, which is INT8 (the default): 7.3% of 2,779.7 GB
is 202.8 GB, plus 7.6 GB of recurrent state and 2.2 GB of cache, less rounding: the 210 GB. The two formats were mixed. With one format throughout, a chip copies 56.9 GB in INT8 or 113.8 GB as released.
Predicted need per chip, 64 chips, 16 requests each at 4,096 tokens: **146 GB as released** and **109 GB in INT8**. Both fit a B200 (193.3 GB); INT8 does not fit `nw45_vlsr` (103.1 GB) until the dense parts are split.

## A2. Decode, batch 16 a chip, 4,096 tokens, released formats, B200 (6.69 TB/s sustained)

Chip time is HBM bytes over 6.69 TB/s, times 1.1 for kernels bound by something else. The network is quoted apart because its latency terms are being changed elsewhere.

| | HBM bytes a step | chip time | network, ring terms as they are today | tokens/s |
|---|---|---|---|---|
| Kimi, one chip with enough memory | 111.5 dense + 362.3 experts + 19 state, cache, buffers = 493 GB | 81 ms | none | 197 |
| Kimi, 64 chips, experts dealt out, dense copied | 111.5 + 22.6 + 19 = 153 GB | 25 ms | 184 all-to-alls x 0.36 ms = 66 ms | 11,300 |
| Kimi, 64 chips, experts dealt out, dense split over groups of 8 | 23.5 + 22.6 + 19 = 65 GB | 11 ms | 66 + about 280 small reductions x 0.05 = 80 ms | 11,300 |
| Kimi, 8 stages of 8 chips, tensor and expert parallel inside | 1/8 of the layers a stage | 1.5 to 3 ms a stage | 23 all-to-alls and 35 reductions among 8 = 3 ms | |
| GLM-5.3-Flash, one chip with enough memory | 14.0 + 110.5 + 6 = 131 GB | 21 ms | none | 750 |
| GLM-5.3-Flash, 72 chips, experts dealt out | 14.0 + 4.2 + 6 = 24 GB | 4 ms | about 150 x 0.40 = 60 ms | 18,000 |

GLM has 288 experts, which 64 does not divide: it needs 72, 48, 36 or 32 chips.

**The network binds every flat split, through latency, not bytes.** An all-to-all of 1.8 MB takes 2 us of wire time at 900 GB/s and 350 us of the start-up terms fitted on
four A100s and extrapolated to 64 peers. Stages of small groups should win by several times.

## A3. Our chip, `nw45_vlsr` (4.1 TB/s of HBM4, 10.4 T INT8 MAC/s, half that in BF16)

Kimi needs 1.76 T MAC a step of 16 tokens: 168 ms in INT8 with full arrays. I expect about 60% use: 280 ms, 57 tokens/s on one chip with enough memory, arrays binding.
As released, the arrays run in BF16 at half rate and the vector lanes cast 681 G expert values: seconds, not milliseconds. GLM in INT8: 28 ms at full use, about 50 ms, 320 tokens/s.

## A4. Speed of the per-layer answer

An operation's price depends on its shape and bytes, not on its layer number, so 93 layers of 4 kinds need 4 prices. I expect 5 to 20 times less time where the mapper dominates, and
identical results to the last bit for every operation in a repeated layer, except where the engine looks across layers (prefetch, kernel merging, chip temperature).
