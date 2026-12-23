# Sanity sweep: mistakes that are visible at a glance

Run on 22 December 2026. Predictions, written first: [sanity_sweep.md](../predictions/sanity_sweep.md). Nothing here is measured by us; published numbers carry their source.

```bash
python repro/sanity_sweep.py run --grid full --mapper analytic --sampler gumbel_max --workers 4    # stop and rerun to resume
python repro/sanity_sweep.py check --weights --benchmarks                                          # every flag, one line a kind
```

**What was covered.** 16 models, 14 real chip presets, decode, prefill and training at 16 users: all of it. Seven formats at 16 users for four models. 1 and 64 users, and each chip with twice the memory bandwidth, twice the matrix rate, a clock 1.25 times as fast and half the context, for three models (Llama 3.1 8B, Qwen4 35B, Qwen3 0.6B). 2,164 points: 588 ran, 1,407 were refused, 169 were left out because fewer users already did not fit. After the fixes, the seven chips that refused most were run again: 448 points, 242 ran.
Not covered: the eight `fabric_*` presets and prefill on `nw45_vlsr` and `nw7_vlsr`, at 5 to 25 minutes a point; formats and scaled chips on the other twelve models. Of the array chips 8 decode points ran, with no flag but fused kernels. With `--mapper analytic` a systolic chip can read slower than with AccelForge installed (last row of the open table).

## Fixed

| Flag | What was wrong | Now |
|---|---|---|
| TPU v4, v5p, v6e and Trainium2 refused every model; H100 refused any embedding row of exactly 2,048 bytes; TPU v5e refused rows of any other size | The vendor does not publish how fast a short random read is served, or how fast the scratchpad is. The lookup is 16 rows in a step of gigabytes. | Priced from the memory's own timing at the slow end, with the range and the tokens/s at both ends (`vlsr/lookup_bound.py`) |
| `vlsr roofline` answered "the result has no per-operation report; evaluate with detail='operation_times'" | The reason was in the partial result and was not read | The reason |
| Gaudi 3 and Trainium2 refused the default format | The default is INT8, which neither multiplies | FP8 E4M3 on a chip without INT8, with a warning. A format that was asked for is still refused. |
| Prefill of Qwen3.5 2B and Qwen4 35B refused on every chip | The recurrent chunk length had no default. The interface, the training step and the split step already used 64. | 64, the reference kernels' own, stated in the assumptions |
| `vlsr run` refused TPU v4 where a design file ran it | The same missing scratchpad rate is refused in three places in three wordings, and the first fix caught one | Every refusal of a value nobody publishes is answered. Checked on 14 presets through `vlsr run`, `vlsr.run`, `vlsr roofline` and the workbench's evaluator; only Groq refuses, for memory |
| RDL and silicon-bridge wiring could not run from a chip file | The report compiled the hardware again without the package's technology | It passes it on |
| `test_derivations_memory_depth` failed on public main and passes on f1c3a5f2 | The export records a fingerprint of `vlsr/design.py`, which had changed. The numbers had not. | Fingerprint updated |

**No point that ran has moved.** Ten full reports (every field, 12 to 22 MB each) are the same to the last bit before and after: B200, H100 twice, A100, MI300X, TPU v5e, Blackhole, WSE-3, `fabric_hbm`, and a training step on B200.

### The bound on a lookup

A read opens a whole page. At the slow end each page is opened, read and closed before the next one on its channel, with every burst at the same-bank spacing:

$$t_{\text{page}} = \max\big(t_{RC},\; t_{RCD} + (n-1)\,t_{CCD,L} + t_{RTP} + t_{RP}\big), \qquad n = \frac{1{,}024\ \text{B}}{32\ \text{B}} = 32.$$

| | Page | Share of the pins' rate, slow end | Fast end (Ramulator 2.1, all banks) |
|---|---:|---:|---:|
| HBM2, 2.4 Gb/s | 137 ns | 39% | 98% |
| HBM2e, 3.2 Gb/s | 130 ns | 31% | 91% |
| HBM3, 6.4 Gb/s | 119 ns | 34% | 83% |

The scratchpads matter more than the lookups. On TPUs the bandwidth is 7 times HBM (what the TPU book gives for TPU7x), and up to 22 times (its earlier example for v5e). Elsewhere it is twice HBM's rate, since every byte is written in and read out.
What is still a guess: that a v4, v5p or v6e has the ratio of a TPU7x.

Llama 3.1 8B, INT8 (FP8 on Trainium2), 4,096 tokens, 16 users, tokens/s at the slow and the fast end of every range:

| | Decode | Prefill | Lookup, share of a decode step |
|---|---:|---:|---:|
| TPU v4 | 780 to 782 | 13,715 to 16,527 | 0.002% |
| TPU v5p | 1,705 to 1,709 | 32,505 to 50,034 | 0.002% |
| TPU v6e | 871 to 873 | 32,883 to 64,309 | 0.001% |
| Trainium2 | 1,546 to 1,557 | 28,391 to 36,419 | 0.001% |

Decode does not care. **Prefill does: up to a factor of two rests on a scratchpad bandwidth nobody publishes.**

## Open: real mistakes, not fixed here

| Flag | Evidence | Size |
|---|---|---|
| **WSE-3, one user.** The wafer has no travel time. The report and the workbench now say so | Llama 3.1 8B in 16 bits: 394,010 tokens/s simulated, [1,800 published](https://www.cerebras.ai/press-release/cerebras-launches-the-worlds-fastest-ai-inference). A layer takes 0.08 us; at one core a cycle, one crossing of the wafer is about 1 us | 219 times too fast |
| **WSE-3, prompts.** Attention scores are stored whole | Llama 3.1 8B, 16 prompts of 4,096: 4,447 tokens/s in prefill against 669,860 in decode. 34 GB of scores go to the external memory. The preset allows no fused attention | prefill 151 times slower than decode |
| **Fused kernels last the sum of their parts** | `fusion.overlap: true` ends the kernel after its last byte *plus* all its compute. `tiled`, which overlaps them, is set only on the B200. H100 decode attention: 848 us = HBM 388 + vector 304 + tensor 156 | Llama 3.1 8B on H100 at 0.65 to 0.74 times NVIDIA's published rate |
| **Default sampler on GPUs** | A100, Llama 3.1 8B, 16 users: 176 tokens/s, and 1,707 with `gumbel_max`. 5,035 of 5,486 kernels sample | 9.7 times too slow |
| **Training memory** | SmolLM2 135M, 16 sequences of 4,096: "needs 289 GB". Refused on MI300X: Llama 3.1 8B, 4 x 8,192, which [AMD publishes](https://www.amd.com/en/developer/resources/rocm-hub/ai-cloud-development/performance-results.html) at 9,134 tokens/s a GPU | runs that exist are refused |
| ~~DeepSeek-V4.1-Flash weight~~, fixed the same day | 495.2 GB against the checkpoint's 501.4. The lookup tables' scales, one byte for 32 values, are missing: 6.14 GB | 1.2% too light |
| **Weights narrowed role by role** | `weights=int4` with BF16 products, B200, decode: 1.94 times as long as BF16 on Llama 70B. A separate pass widens the weights. The named format `int4-awq` widens in the kernel | up to 1.9 times too slow |
| **Causal attention on Gaudi 3 rereads everything** | Llama 3.1 8B prefill: 17,430 tokens/s, against 90,971 on the H100. Attention reads 139 bytes of SRAM a score. A causal prompt is handed over as 4,096 products of one row each, and the output-stationary array then shares nothing between rows | about 5 times too slow |
| **`vlsr run` and `vlsr.run` disagree on the H100** | SmolLM2 135M, 2 users, BF16: 465 against 6,313 tokens/s. One charges kernel launches, the other does not | 14 times on a small model, 6% on Qwen3 8B |
| ~~Qwen4 35B on H100 in FP8~~, the circular dependency is fixed | Refused: "depends on a later op". The input quantizer sits between a gate and the product it is fused with. Passed on with the cause | refused |
| **Qwen4 35B on WSE-3, TPU v5p, Trainium2 and Gaudi 3** | Refused for a missing integer-compare rate, for the hash of a table lookup | refused |
| **The mapper changes the answer** | `nw45_vlsr`, Qwen3 0.6B, 16 users: 3,437 tokens/s with AccelForge installed, 2,263 without. A warning says so | 1.5 times |

## Real effects, and choices that surprise

- **HBM bandwidth typed over a preset does little.** `memory.hbm.bandwidth_bytes_per_s` doubled on the B200 gives 15% more tokens/s. The PHY keeps its 7.7 TB/s and becomes the limit, as the report says. A faster HBM needs its links raised too.
- **INT8 is slower than BF16 on Tenstorrent** (1.06 to 1.58 times in prefill): the vendor's tables give INT8 half BF16's multiply rate. BFP8 and FP8 are the fast 8-bit formats there.
- **INT4 weights slow a prompt on GPUs** (`int4-awq`, 1.3 times BF16 on H100 and B200): widening every weight takes tensor-kernel time that a prompt does not win back in memory traffic. In decode it is even.
- **Extra small kernels cost more than they save on the A100**, whose preset includes launch time: Qwen3 0.6B in `int8` decodes 1.3 times slower than in BF16.
- **Qwen3 0.6B weighs 0.31 GB less than its files.** The checkpoint stores the tied output head twice.
- **70B on one WSE-3 is slow** (51 tokens/s): 44 GB of SRAM does not hold it. Cerebras uses four wafers.
- **Groq refuses every model on one chip**, as it should: 230 MB of SRAM.
- **Faster arrays do not help a B200 or an MI300X prefill**: both sit at their power limit. The clock falls instead.
- **No energy** on WSE-3, Wormhole and the TPUs v4, v5e, v5p, v6e and Trainium2: the vendors publish none. The report says "unavailable", not zero.
- **Kernels longer than 1.15 times their slowest part** that are not fused attention are short ones: first bytes and fixed ramps of 0.1 to 0.6 us on kernels of the same length.

## Against published throughput

A full server: one decode step a token, shared by the sequences in flight, plus each request's prompt. Launch, scheduling and tokenizing are left out, so it should read high. Nothing is fitted.

| Point | Published | Simulated | Ratio |
|---|---:|---:|---:|
| H100, Llama 3.1 8B FP8, 128 in, 2,048 out | [22,714](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.0.0/docs/source/performance/perf-overview.md) | 15,627 | **0.69** |
| the same, 1,000 in, 1,000 out | 15,220 | 11,317 | 0.74 |
| the same, 2,048 in, 128 out | 3,450 | 3,810 | 1.10 |
| the same, 2,048 in, 2,048 out | 9,305 | 6,082 | **0.65** |
| B200, Llama 70B NVFP4, 128 in, 2,048 out | 9,922 | 9,545 | 0.96 |
| the same, 1,000 in, 1,000 out | 7,007 | 6,638 | 0.95 |
| the same, 2,048 in, 128 out | 1,339 | 1,871 | 1.40 |
| the same, 2,048 in, 2,048 out | 4,783 | 3,766 | 0.79 |
| MI300X, Llama 70B FP8, 8,000 in, 1,000 out, 7 users, all tokens counted | [1,985](https://inferencex.semianalysis.com/run/llama-3-3-70b-on-mi300x) | 2,320 | 1.17 |
| WSE-3, Llama 3.1 8B BF16, one user | [1,800](https://www.cerebras.ai/press-release/cerebras-launches-the-worlds-fastest-ai-inference) | 374,972 | **208** |

Below 1 is worse than it looks: the simulator leaves out work the server does, so 0.65 is at least 35% too slow. The MI300X page says it is an unofficial copy of InferenceX, and its users a GPU are worked out from its own two numbers.

## Predictions, kept

- **Wrong: the 8B on H100 reads slow, not fast.** Fused attention is the reason.
- **Wrong: two weights are off, not none.** DeepSeek-V4.1-Flash is 1.2% light. Qwen3 0.6B's file holds the output head twice.
- **Wrong: far more than 5% of kernel time lasts over 1.15 times its slowest part.** On most GPU points it is 25 to 97%, almost all fused attention.
- **Wrong: no accelerator reads under a quarter of its rating at full load** at 16 users. One GPU point does with one user: H100, Qwen3 0.6B, 157 W of 700.
- Right: parts add up to the step in time and in energy on every point. No NaN, no negative value, nothing above its peak or its power limit.
- Right: on native formats narrower is faster. FP8 takes 0.53 to 0.97 of BF16's step in decode and NVFP4 0.32 to 0.93 (`recipe:` formats, four models, four GPUs).
- Right: 70B in BF16 is refused on 80 GB, and at least two refusals did not say what to do. There were five.
- Wrong: twice the arrays never made a preset slower, nor did any other change. It does on our own chip: [more_is_never_slower.md](more_is_never_slower.md).
- Right: more users never lower decode. In prefill they lose up to 6% (H100, Qwen3 0.6B, 1 to 16 users).
