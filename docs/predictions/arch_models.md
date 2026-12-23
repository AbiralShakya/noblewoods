# Prediction: token mixers side by side on the same silicon

Written and committed before any swapped model was run. Cost only; nothing here is about quality.

**Base.** Qwen3.5-2B (2,048 wide, 24 layers, dense 6,144 feed-forward, tied 248,320 vocabulary). It is the one model whose kernels we have measured on
an A100, and it fits in 80 GB; Qwen4-35B-A3B in bf16 does not. Every layer gets the same mixer, sized to the 14.68 M parameters of Qwen3.5-2B's own
attention: MLA and DSA by query rank (exact), GDN -1.4%, KDA +1.5%, Mamba-2 +0.6% by head count. `docs/results/arch_models/make_variants.py`.

**Already seen, so not blind.** The unswapped hybrid on `nw45_vlsr`: decode 958 tok/s (batch 1, 4k), 2,992 (batch 16, 4k), 491 (batch 16, 32k), and the
last one's per-kernel terms: one attention layer is bound by the arrays (3.65 ms) while its HBM time is 0.29 ms. A100 decode of the hybrid at 4k: 262
and 3,409. Prefill of the hybrid on `nw45_vlsr`, batch 1, 4k: 3,851, seen after the prefill numbers below were worked out and not used in them. Everything below is computed by hand from those and from op counts.

## Counts per layer, one decoded token, S tokens of context

| mixer | bytes read from the cache or state | matrix FLOP in the mixer beyond projections | vector FLOP on the state |
|---|---|---|---|
| GQA, 8 heads, 2 KV heads, 256 wide | 2 x 2 x 256 x 2 B = 2,048 S | 2 x 2 x 8 x 256 S = 8,192 S | |
| MLA, 16 heads, latent 512 + 64 | 576 x 2 B = 1,152 S | 2 x 16 x (576 + 512) S = 34,816 S | |
| DSA = MLA on at most 2,048 tokens + index | 1,152 min(S, 2,048) + 256 S | 34,816 min(S, 2,048) + 2 x 8 x 128 S | |
| GDN, 11 heads, 128 x 128 fp32 | 720,896 read, the same written | 0 | 7 x 180,224 = 1.26 M |
| KDA, 11 heads | the same | 0 | about the same |
| Mamba-2, 36 heads, 64 x 128 fp32 | 1,179,648 read, the same written | 0 | 5 x 294,912 = 1.47 M |

The state equals GQA's cache at S = 352 (GDN) and 576 (Mamba-2) tokens; counting the write back, at 704 and 1,152.

## Reasoning

**Our chips, decode.** Attention there is not a bandwidth problem. A cached key is loaded into an array as if it were a weight and then meets only the
query heads that share it: 4 for GQA 4:1. From the seen point, 3.65 ms / (16 x 32,768 keys x 1,024 elements) over 8 arrays of 64 x 64 at 319 MHz is
about 71 cycles a fold, nearly all fixed. MLA loads 1,088 elements per key instead of 1,024 and streams 16 queries instead of 4, about 83 cycles:
**MLA should be about 1.24 times slower than GQA per key although it reads 0.56 times the bytes and does 4.25 times the FLOP.** GQA costs about 9 ns per key,
layer and sequence at 32k (3 ns at 4k). DSA's index is 2 folds per 64 keys, 0.9 ns per key. A recurrent state costs
1.26 M / 0.65 TFLOP/s = 1.9 us whatever S is, bound by the vector units: cheaper than GQA beyond a few hundred tokens.

**A100, decode.** 312 TFLOP/s against 2 TB/s: 153 FLOP a byte. GQA needs 4 and MLA 30, so both are bound by HBM and MLA wins by its bytes. The recurrent
state is bound by HBM too (0.7 us), then by the fixed cost of its kernels.

**Prefill.** Queries are plentiful, so arrays fill. GQA is 4,096 S^2 FLOP a layer, MLA 5,120 S^2. DSA keeps 2,048 keys but its index scores every key, 1,024 S^2
in fp32, plus about 12.5 S^2 vector operations. An A100 has 19.5 TFLOP/s of fp32: at 128k the index alone should take 3 to 4 times what full
attention takes. **DSA prefill at 128k should be slower than GQA on the A100** and about twice as fast on our chips, whose arrays accumulate bf16 products in fp32.

## Decode, batch 16, tokens per second

| | nw45 4k | nw45 32k | nw45 128k | A100 4k | A100 32k | A100 128k |
|---|---|---|---|---|---|---|
| GQA | 1,900 | 140 | does not fit (103 GB of cache) | 2,900 | 900 | does not fit |
| MLA | 1,700 | 110 | 28 | 3,000 | 1,300 | 450 |
| DSA | 2,000 | 880 | 300 | 2,500 | 2,100 | 1,300 |
| GDN, KDA | 3,700 | 3,700 | 3,700 | 3,300 | 3,300 | 3,300 |
| Mamba-2 | 3,600 | 3,600 | 3,600 | 3,200 | 3,200 | 3,200 |

`nw7_vlsr`: about 1.14 times `nw45_vlsr` (its clock ratio). Batch 64: only the recurrent mixers fit at 128k; GQA does not fit at 32k.
Bound: arrays for GQA, MLA and DSA on our chips; vector units for the recurrent parts; HBM for everything on the A100.

## Prefill, one sequence, tokens per second on nw45_vlsr

| | 4k | 32k | 128k |
|---|---|---|---|
| GQA | 5,000 | 3,000 | 1,250 |
| MLA | 4,900 | 2,700 | 1,050 |
| DSA | 4,900 | 4,400 | 2,800 |
| GDN, KDA, Mamba-2 | 5,200 | 5,200 | 5,200 |

## Blocks, on the unswapped hybrid at 4k

| swap | expected |
|---|---|
| dense 6,144 to 8 of 128 experts of 768 (same active parameters) | batch 1 within 5%. Batch 16 touches 82 of 128 experts, 18.6 GB a step instead of 1.8: about half the speed, HBM-bound. Batch 64 nearly all, 29 GB |
| 4 hyper-connection streams (Qwen4's) | 10 to 20% slower on our chips, vector units; on the A100 10 to 30%, from added kernels at batch 1 |
| 4 mHC streams | 5 to 15% slower, same places |
| 12 stored layers run twice | same step within 2%: a second pass reads its weights again and has its own cache. Only capacity halves |

## Added before the final runs: what the first pass had already shown

The first pass ran on the launch-aka2 engine. It was stopped when the base changed to `additions`, and every point was run again there. By then I had seen
that the array argument above rests on a mapper limit, not on the hardware: beyond the length whose scores fit local SRAM, the engine waits a full
224-cycle drain between key blocks. `choices: {attention_folds: overlapped}` removes the wait. Its first values, also seen: GQA at 32k 269 tok/s at
batch 1 and 352 at batch 16, bound by the bus. The table above is left as it was written.

**Regenerated boundary study, not yet run.** Qwen4-35B-A3B on `nw45_final` and `nw45_vlsr`, 4k and 32k, batch 1 and 16. The old study (behaviour 3) was on a chip bound
by its vector units everywhere. `nw45_vlsr` has more vector banks and is bound by HBM at batch 16, so I expect:

| change | nw45_final | nw45_vlsr |
|---|---|---|
| 4 streams to 1 | +11 to 15% tok/s as before | +8 to 15% |
| all sparse attention | +7 to 15% | within 5%, may be negative: the index reads more bytes |
| all Gated DeltaNet | -2 to -4% | within 3% |
| coarse or fine experts | within 2% | within 3%; HBM bytes do not change |
| vocabulary 248k to 152k | +3 to 4% | +2 to 6% |
