# Loads and compute inside a GPU decode attention kernel (Dec 22 2026)

**The H100 preset charges decode attention for its bytes and then for its compute. The kernels do both at once.** The engine already has the right rule, `fusion.overlap.attention: tiled`, and the A100, B200 and B300 descriptions
use it. The H100 and MI300X presets do not. This page tests that one word on the H100. It is an option; the preset has not changed.

```bash
vlsr run --hw examples/systems/calibrated/h100_tiled_attention.yaml --model llama3_1_8b --phase decode --batch 64 --seq 2048 --build sampling_implementation=gumbel_max
vlsr run --hw nvidia_h100_sxm ... --set fusion.overlap.attention=tiled        # the same on any description
python repro/decode_attention/score.py                                        # every number below, in a second; repro/decode_attention/run.sh reruns them (20 minutes)
```

## The cause

`overlap: true` on a fused kernel means: wait for the last operand byte, then do all of the compute. Llama-3.1-8B, 256 users, 2,048 cached tokens, one layer: 688.5 us of HBM + 139.1 of tensor cores + 12.5 of softmax = 841 us.
`tiled` means: load a later tile while computing an earlier one. Then the kernel takes the longest of the three, and a first access.

## What the kernels do

One query a sequence against a long cache. The query heads that share a key head are packed into one block of 64 rows (4 of 64 used on Llama-3.1-8B), and the block walks the cache 64 to 176 keys at a time.
Source: [vllm-project/flash-attention](https://github.com/vllm-project/flash-attention) at b995998b.

| Step for one block of keys | A100, FlashAttention-2 (`csrc/flash_attn/src/flash_fwd_kernel.h`, main loop) | H100, FlashAttention-3 (`hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`) |
|---|---|---|
| Load keys | starts before the softmax of the block before; runs under that softmax and `P V` | a producer warpgroup, two buffers ahead (`kStages = 2`) |
| `Q K^T` | after its keys arrive; the values load meanwhile | the compute warpgroup, after its keys arrive |
| Load values | runs under `Q K^T` | the producer warpgroup |
| Softmax, `P V` | after the values arrive; the next keys load meanwhile | `P V` of the block before runs under this block's softmax |

**What does not overlap.** The first block's load, the last block's softmax and `P V` (under a microsecond), and writing the output. When there are fewer blocks of queries than processors, the cache is split between
processors and a second small kernel adds the parts. The serving descriptions charge that kernel's start.

**So the bytes decide.** On the H100 the compute is 22% of the HBM time in this kernel, even with 60 of every 64 query rows empty. It fits under the loads.

## Scores

"In turn" is `true`, "overlapped" is `tiled`. Error is ours / published or measured - 1. Nothing was fitted.

**One kernel's cost, H100.** Llama-3.1-8B, one user, time for each cached token, 1e-5 ms ([vLLM blog, Apr 22 2026](https://vllm.ai/blog/2026-04-22-fp8-kvcache)).

| | Published | In turn | | Overlapped | |
|---|---:|---:|---:|---:|---:|
| bf16 cache | 4.37 | 5.33 | +22% | 4.40 | +1% |
| FP8 cache and products | 2.37 | 2.70 | +14% | 2.20 | -7% |

**The A100, our own runs** (Qwen3.5-2B, vLLM 0.35, `data/validation/a100_vllm_graph.json`). Its description already overlaps; here it runs both ways. Time for each cached token of each user, ns:

| Users | Measured | In turn | | Overlapped | |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.15 | 7.46 | -9% | 6.54 | **-20%** |
| 4 | 7.39 | 7.81 | +6% | 7.03 | -5% |
| 8 | 7.03 | 7.74 | +10% | 7.03 | 0% |
| 16 | 6.94 | 7.75 | +12% | 7.03 | +1% |
| 32 | 6.95 | 7.73 | +11% | 7.03 | +1% |
| 64 | 7.28 | 7.82 | +7% | 7.12 | -2% |
| 128 | 7.99 | 8.42 | +5% | 7.72 | -3% |

Whole steps, 8 users or more, 10 points: in turn 3% median, 6% worst; overlapped 1% median, 3% worst. The bytes alone take 7.03 ns at the card's measured stream rate, and the kernel reaches that from 8 to 32 users.
With one user the kernel is slower than its bytes, and neither rule says why.

**NVIDIA's table, H100, Llama-3.1-8B FP8** ([TensorRT-LLM v0.20.0](https://github.com/NVIDIA/TensorRT-LLM/blob/v0.20.0/docs/source/performance/perf-overview.md)), output tokens/s. Users are derived (see the end).

| Tokens in, out | Users | Published | In turn | | Overlapped | |
|---|---:|---:|---:|---:|---:|---:|
| 128, 128 | 2,048 | 27,688 | 36,360 | +31% | 37,880 | **+37%** |
| 128, 2,048 | 509 | 21,841 | 21,190 | -3% | 24,200 | +11% |
| 128, 4,096 | 262 | 13,731 | 12,220 | -11% | 14,120 | +3% |
| 500, 2,000 | 443 | 17,833 | 16,820 | -6% | 19,310 | +8% |
| 1,000, 1,000 | 554 | 15,271 | 14,980 | -2% | 16,960 | +11% |
| 1,000, 2,000 | 369 | 13,798 | 12,950 | -6% | 14,920 | +8% |
| 1,024, 2,048 | 360 | 13,386 | 12,670 | -5% | 14,600 | +9% |
| 2,048, 128 | 509 | 3,415 | 3,957 | +16% | 4,186 | +23% |
| 5,000, 500 | 201 | 3,395 | 3,365 | -1% | 3,721 | +10% |
| 20,000, 2,000 | 50 | 1,345 | 1,153 | -14% | 1,323 | -2% |

**This table does not choose between the two.** The median error is 6% in turn and 9% overlapped. In turn is below the published rate on eight rows of ten, although we leave out the host's work and should be above it. Overlapped is above it on nine.

## Why a check can show the H100 much slower than NVIDIA's rate

Most of that gap is the cache format, not this rule. NVIDIA's checkpoint declares an FP8 cache (`kv_cache_quant_algo: FP8`). With `--format fp8` the cache is bf16, so half as many requests fit. 128 in and 2,048 out, on the bare preset, decode only:

| | Users | In turn | Overlapped |
|---|---:|---:|---:|
| `--format fp8`, bf16 cache | 254 | 13,221 (0.61 of 21,841) | 15,406 (0.71) |
| `--format fp8-kv8`, as the checkpoint | 509 | 23,473 (1.07) | 27,208 (1.25) |

## Against the predictions

| Test | Predicted | Result |
|---|---|---|
| H100, bf16 and FP8 slopes | +1%, -7% | +1%, -7% |
| A100 at 32 users, overlapped | within 5% | +1% |
| A100 at 32 users, in turn | 30 to 40% too slow | 11%: **miss** |
| A100, 8 users or more: in turn worse on every step | every one | eight of ten; at 16 users with 4,096 tokens in turn is better, and at 128 with 8,192 they tie |
| 128 in, 4,096 out: before, after | 0.93, 1.09 | 0.89, 1.03 |
| 128 in, 2,048 out | 1.03, 1.19 | 0.97, 1.11 |

The miss is a fact about the A100 description. It rounds a query block up to 16 rows, the shape of one tensor instruction. The kernel's block has 64 rows. So the description counts a quarter of the kernel's compute. When loads and compute
overlap, that changes no time here, since loads take longer either way.

## If it became the default

The evidence says it should, on the H100. The source describes it, the slope test and the A100 runs agree, and NVIDIA's table does not contradict it. **We have not changed the preset.** It would move, with Qwen3-8B, 4,096 tokens, bf16:

| | In turn | Overlapped | |
|---|---:|---:|---:|
| H100, decode, 1 user, tokens/s | 170.9 | 172.5 | +0.9% |
| H100, decode, 16 users | 1,699 | 1,835 | +8.0% |
| H100, decode, 64 users | 3,074 | 3,543 | +15.3% |
| H100, prompt, 1 user | 51,025 | 51,657 | +1.2% |
| MI300X, decode, 16 users | 2,535 | 2,596 | +2.4% |
| MI300X, prompt, 1 user | 66,555 | 66,555 | 0 |

- Every H100 decode figure with a fused attention kernel, more with more users and longer caches, and its energy, since background power is paid for less time. Models with no attention do not move.
- In this repository: the H100 column of docs/NUMBER_FORMATS.md, and the H100 rows of docs/results/gpu_attention_schedule.md marked "before".
- The preset states the rule twice on some chips (`attn`, `attention`); a test requires the two to agree, so both must change.
- Tests: 13 test files that use the two presets were run with `attention: tiled` in both. No H100 number is pinned. The MI300X has one that moves: `tests/test_a100_perf.py`, Qwen3-8B decode, 203.45 to 203.82 tokens/s. A second check requires
  `attn` and `attention` to agree. Nothing else moved; `test_physical_floor.py` did not finish in 15 minutes, and passed up to there apart from a case that needs a model file we did not have offline.


## What is weak

- NVIDIA's table does not say how many requests ran at once. We derive it: 95% of the memory left after the weights, an FP8 cache as the checkpoint declares, and room for every request's full length, which is that tool's rule.
  The table includes the host's work between steps and we do not, so our rates should be above it. The two single-kernel tests (time for each cached token) do not have this problem.
- NVIDIA's table was not measured with FlashAttention-3 but with TensorRT-LLM's own attention kernels, whose source we have not read for this.
- `tiled` leaves out the last block's compute, about 0.8 us of a 400 us kernel.
- **Other chips with the same setting.** `attention: true` is also in the presets of the MI300X, Gaudi 3, TPU v4, v5e, v5p and v6e, Trainium2 and both Tenstorrent cards, and the sources quoted beside it mostly describe kernels that load
  ahead. We have no measured decode for any of them, so nothing here tests them. On a Tenstorrent core, one thread does the arithmetic, so matrix and vector work may really take turns; loads are a separate question.
- **Other fused kernels.** `gemm_epilogue: true` on the H100 and TPU v5e has the same rule: the product and its activation wait for the last weight. Not tested here.
