# Token mixers on the same silicon

Change only the token mixer of one model, keep its width, depth and parameters, and see which circuit pays. This is a cost comparison. It says nothing
about how well any of these models would learn. No chip here has been built and every number is modelled, with dies at 25 C.

**Base:** Qwen3.5-2B (2,048 wide, 24 layers, dense), chosen because its kernels are the ones measured on an A100 and it fits in 80 GB. Each variant puts one
mixer in all 24 layers, sized within 1.5% of the 14.68 M parameters of its own attention layer.

## Decode, batch 16, tokens per second

| mixer in every layer | bytes read per layer and token, S tokens of context | nw45_vlsr 4k | 32k | 128k | A100 4k | 32k | 128k |
|---|---|---|---|---|---|---|---|
| GQA, 4 query heads per KV head | 2,048 S | 2,670 | 139 (**352** overlapped) | no fit | 2,907 | 869 | no fit |
| MLA, latent 512 + 64 | 1,152 S | 1,131 | 179 | 46 | 3,169 | 1,300 | 430 |
| DSA, best 2,048 tokens | 1,152 min(S, 2,048) + 256 S | 1,314 | 946 | 462 | 2,828 | 2,006 | 953 |
| Gated DeltaNet | 0.72 MB, and written back | 3,312 | 3,312 | 3,312 | 4,033 | 4,033 | 4,033 |
| KDA | 0.72 MB, and written back | 3,249 | 3,249 | 3,249 | 3,863 | 3,863 | 3,863 |
| Mamba-2 | 1.18 MB, and written back | 3,418 | 3,418 | 3,418 | 3,903 | 3,903 | 3,903 |

"Overlapped" is a new option, off by default (finding 2). "No fit": 103 GB of cache does not fit beside the weights. Every batch, chip and prefill point, with
energy and the binding circuit: [tables](arch_models/tables.md).

## What would surprise an ML systems researcher

**1. MLA is a trade of bytes for arithmetic, and the chip decides whether it pays.** It reads 0.56 times GQA's bytes and does 4.25 times its attention
FLOP: 16 heads on a 576-wide row, against 4 heads sharing each 256-wide one. The A100 has 153 FLOP for every byte of HBM bandwidth, so bytes are all that matter
and MLA is 1.5 times faster at 32k. `nw45_vlsr` has about 5. There the arrays bind and MLA is about half as fast as GQA with overlapped blocks, using 1.6 times
the energy (0.41 against 0.26 J). By hand, a perfect MLA mapping would only tie on `nw45_vlsr`; on `nw7_vlsr` it would still lose.

**2. Our long-context attention results were a mapper limit, not the hardware.** Past the context whose scores fit an array's local SRAM (between 8k and 32k
tokens), the engine takes keys in blocks and lets the array drain, 224 cycles, before each next block. Its short-context plan already overlaps those drains by keeping a
few extra partial-sum rows, about 4 KB. `choices: {attention_folds: overlapped}` applies the same rule. At 32k:

| decode, 32k | shipped | overlapped |
|---|---|---|
| Qwen3.5-2B as released, nw45_vlsr, batch 1 / 16 | 169 / 491 tok/s | 604 / 1,673 |
| Qwen3-8B, batch 16 | 31 | 72 |
| Nemotron-Cascade-3 (Mamba-2 + GQA), batch 16 | 279 | 437 |
| Muse-Glimmer-30B, batch 16 | 116 | 173 |
| Qwen4-35B-A3B, batch 16 | 618 | 618 (reads 2,048 keys, never this plan) |

At 4k and batch 1 the option also gives GQA 8% more. The binding boundary for GQA moves from the arrays to the memory bus. Do not quote "attention is array-bound at 32k on our chips" from the shipped plan.

**3. DSA makes decode cheap and prefill dear on a GPU.** Attention keeps 2,048 tokens, but the index still scores every earlier one, in fp32, as
[the reference code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v32/modular_deepseek_v32.py) does (`q.float()`, `k.float()`).
An A100 has 19.5 TFLOP/s of fp32 against 312 of bf16. At 32k its prefill is 9,035 tok/s against 24,950 for plain GQA. On `nw45_vlsr`, whose arrays accumulate bf16
products in fp32, DSA prefills faster than GQA: 1,527 against 701.

## Prefill, one sequence, tokens per second

| | nw45_vlsr 4k | 32k | A100 4k | 32k | 128k |
|---|---|---|---|---|---|
| GQA | 2,918 | 701 | 69,828 | 24,950 | 7,721 |
| MLA | 3,044 | 846 | 59,093 | 16,063 | 4,571 |
| DSA | 2,926 | 1,527 | 40,478 | 9,035 | not priced |
| Gated DeltaNet | 4,649 | 4,622 | 92,906 | 93,262 | 93,573 |
| KDA | 4,549 | 4,521 | 90,416 | 90,144 | 90,436 |
| Mamba-2 | 4,293 | 4,342 | 87,661 | 89,235 | 89,476 |

**The A100 recurrent prefill rows are too fast.** The recurrence kernels take 56% less time than measured ([kernel check](gpu_timing_power.md)). KDA, Mamba-2, MLA and DSA kernels have
never been measured here on any GPU.

## Which boundary binds, and which circuit pays

One decode step at batch 16, the mixers alone.

| | nw45_vlsr | A100 |
|---|---|---|
| GQA, 4k | memory bus 73% | HBM 92% |
| GQA, 32k | matrix arrays 100% shipped; memory bus 96% overlapped | HBM 99% |
| MLA, 32k | matrix arrays 100% | HBM 94% |
| DSA, 32k | local SRAM 52%, matrix arrays 41% | tensor cores 51% (fp32 index), kernel start 25%, HBM 24% |
| Gated DeltaNet and KDA | vector lanes about 60%, local SRAM 36% | HBM 70 to 80%, kernel start 19 to 29% |
| Mamba-2 | vector lanes 71%, matrix arrays 29% | HBM 84% |

The recurrent state is vector work on our chips and memory traffic on a GPU: a faster vector unit helps one and not the other. A straight line through GQA's 4k and 32k points
crosses Gated DeltaNet at about 500 tokens on the A100 and about 2,900 on `nw45_vlsr` (overlapped).

## One block changed instead of the mixer

Qwen3.5-2B as released, decode at 4k, tok/s at batch 1 / 16 / 64.

| change | nw45_vlsr | A100 |
|---|---|---|
| none | 954 / 2,992 / 2,962 | 267 / 3,468 / 8,628 |
| dense to 8 of 128 experts, same active parameters | 694 / 1,293 / 1,945 | 251 / 1,032 / 2,623 |
| 4 hyper-connection streams (Qwen4's) | 688 / 2,311 / 2,321 | 191 / 2,595 / 7,063 |
| 4 mHC streams (DeepSeek V4's) | 477 / 2,140 / 2,297 | 199 / 2,706 / 7,288 |
| 12 stored layers run twice | 977 / 2,992 / 3,090 | 250 / 3,321 / 8,420 |

- **MoE saves capacity per active parameter, not bandwidth.** A batch of 16 touches about 82 of the 128 experts, so HBM reads 10 times the feed-forward weights.
- **mHC halves batch 1 on our chips.** It normalizes one 8,192-wide fp32 row per token, a serial sum that takes 8.1 us for one token or for sixteen, twice a layer.
- **Looping is free in time.** The A100's 4 to 6% loss is an artefact: the GPU file's kernel-merging rules do not recognise looped layer names, so
  residual adds become kernels of their own. Inkling's A100 numbers carry the same error.

Released models as they are, up to Kimi-K3.1-Pro, are in the [tables](arch_models/tables.md). Those larger than one chip are priced with its memory enlarged.

## Against the prediction

[Written first](../predictions/arch_models.md). Decode at batch 16: the A100 rows landed within 10% for GQA and MLA and within 27% for the rest (recurrent mixers were 22% faster than I said).
On `nw45_vlsr`, GQA and DSA at 32k and the recurrent rows were within 13%. Misses:

- **MLA on our chips:** I expected 1.24 times GQA's time per key, from the cost of loading keys. Loading takes 2 cycles; the 16 query cycles dominate. At 4k I said 1,700 tok/s, it is 1,131; at 32k 110, it is 179.
- **GQA at 4k:** 1,900 predicted, 2,670. I extrapolated from the wrong plan.
- **Attention prefill on our chips:** GQA at 32k 3,000 predicted, 701. I counted FLOP; local SRAM binds.
- **DSA on our chips away from 32k:** 2,000 predicted at 4k, 1,314; 300 at 128k, 462.
- **MoE at batch 1:** within 5% predicted, 27% slower on `nw45_vlsr`. **mHC:** 5 to 15% predicted, 22 to 50% found.

## What is weak

- MLA and DSA are priced by the general fused path, not the attention plan GQA gets. Their array time matches a hand count, but score and value products do not overlap, so they
  may be up to 2 times too slow on our chips.
- The size of GQA's prefill time on our chips is unchecked by hand. GQA at 128k was not run there: the mapper needed 40 minutes for 32k.
- DSA prefill at 128k is not priced: the engine holds the whole index score matrix (550 GB), which a blocked kernel would not.
- Widths come from published models, but a designer would re-tune heads and ranks for each mixer. Matching parameters is one fair rule among several.
- Operation counts were checked by hand, at least three for each mixer, in `tests/test_arch_models.py`.

## Try it

```bash
vlsr roofline docs/results/arch_models/configs/mla/config.json docs/results/arch_models/nw45_vlsr_long_context.yaml --batch 16 --context 32768
```

To change your own model, add a `vlsr_swap` block to its `config.json`; the fields are in `workloads/architecture_swap.py`:

```json
"vlsr_swap": {"mixer": {"type": "mla", "n_heads": 16, "q_nope_head_dim": 128, "rope_head_dim": 64, "v_head_dim": 128,
                        "q_lora_rank": 1408, "kv_lora_rank": 512}, "layers": [3, 7, 11, 15, 19, 23]}
```

Rebuild: `python docs/results/arch_models/make_variants.py`, `python docs/results/arch_models/run.py CHIP OUT PHASE:BATCH:CONTEXT:MODEL ...`, `python docs/results/arch_models/report.py`.
