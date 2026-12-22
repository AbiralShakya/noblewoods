# A100 32k decode miss: diagnosis (Qwen3.5-2B, vLLM 0.35, CUDA graphs, one A100 80GB PCIe)

**Verdict.** VLSR does not undercount bytes at 32k. It counts *more* bytes than a fused decode moves (40.8 GB
against 32.0 GB at batch 64, the extra being the recurrent state read and written once per unfused op), and it
streams them at the preset's achievable 1,748 GB/s. The measured GPU, by the same byte count, moved them at
367-529 GB/s at batch 16-64 (19-27 % of the card's 1,935 GB/s peak), against 811-993 GB/s at 4k. The miss is
therefore not an accounting bug. It is one of two things the run cannot separate, and no code was changed for it:

1. **The measurement is not steady-state decode at batch B** (decode time = a 65-token run minus a separate
   1-token run, each re-prefilling B x 32k tokens, so at 32k the "decode" is a 1.3-5.6 s difference of two
   12-52 s runs whose prefill steps are interleaved with other requests' decode steps).
2. **vLLM's long-context decode attention (or the recurrent-state kernel) runs far below HBM bandwidth** on this
   model at 32k: GQA 8:2, head_dim 256, hybrid KV/state page layout.

A GPU profile that separates them is specified in section 5. No fudge factor was fitted.

The `validation/a100_prod/`, `predict/` and `prod_bench.py` paths below are the study's own records, which are not in this
repository. The scored comparison is in `data/validation/a100_vllm_graph.json`.

## 1. Bytes a decode step moves, by hand (from the model config)

Model config: `validation/a100_prod/results/a100_pcie_first/q35/model_config.json` (same as `predict/qwen35_2b/config.json`).
24 layers, `layer_types`: 6 `full_attention` (every 4th), 18 `linear_attention`; hidden 2048, intermediate 6144,
vocab 248,320 (tied embedding, so the LM head reads the full 248,320 x 2048 matrix); full attention 8 query heads
with an output gate, 2 KV heads, head_dim 256; linear attention 16 key and 16 value heads of 128, conv kernel 4,
`mamba_ssm_dtype` float32. Every term of the hand count is reproduced below.

* **Weights, read once per step whatever the batch.** MLP 3 x 2048 x 6144 = 37.75 M per layer x 24 = 906.0 M.
  Full attention per layer, q with its output gate 8 x 256 x 2 x 2048 + k, v 2 x 2 x 256 x 2048 + o 8 x 256 x 2048
  = 14.68 M, x 6 = 88.1 M.
  Linear attention in_proj_qkvz 2048 x (6144 + 2048) + in_proj_ba 2048 x 32 + conv 6144 x 4 + out 2048 x 2048
  = 21.06 M, x 18 = 379.1 M. Body 1.373 B + LM head 0.509 B = **1.882 B parameters, 3.763 GB in bf16**.
* **KV, full-attention layers only.** 2 (K, V) x 2 heads x 256 x 2 B x 6 layers = **12,288 B per token per
  sequence**; at 32,768 tokens 0.403 GB per sequence.
* **Recurrent state, linear-attention layers.** 16 heads x 128 x 128 x 4 B x 18 = **18.87 MB per sequence**
  (fp32) plus 0.66 MB conv state; read once and written once by a fused decode kernel: 39.1 MB per sequence.

**HBM bandwidth of the card used.** NVIDIA A100 datasheet (nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf, p.1,
Specifications, "GPU Memory Bandwidth" row): 1,555 / **1,935** / 1,555 / 2,039 GB/s for 40GB PCIe / **80GB PCIe** /
40GB SXM / 80GB SXM; Max TDP 250 / **300** / 400 / 400 W. The run got **80GB PCIe** (RESULTS.md). The prediction used
the `nvidia_a100_sxm4_80gb` preset: 2,039 GB/s x stream efficiency 0.857296 (BabelStream Copy on an SXM4-80GB) =
**1,748 GB/s**. Scaled by the same efficiency the PCIe card gives 1,659 GB/s, 5.1 % less: a 5 % term, not 2-3x.

| ctx | batch | weights GB | KV GB | state r+w GB | total GB | floor at 1,935 GB/s (ms) | measured step (ms) = B / tok/s | measured / floor | achieved GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32k | 1 | 3.763 | 0.403 | 0.039 | 4.205 | 2.17 | 4.18 | 1.92 | 1,006 |
| 32k | 4 | 3.763 | 1.611 | 0.156 | 5.530 | 2.86 | 6.49 | 2.27 | 852 |
| 32k | 16 | 3.763 | 6.442 | 0.625 | 10.831 | 5.60 | 20.48 | **3.66** | **529** |
| 32k | 64 | 3.763 | 25.770 | 2.501 | 32.034 | 16.56 | 87.23 | **5.27** | **367** |
| 4k | 1 | 3.763 | 0.050 | 0.039 | 3.853 | 1.99 | 3.88 | 1.95 | 993 |
| 4k | 4 | 3.763 | 0.201 | 0.156 | 4.121 | 2.13 | 4.22 | 1.98 | 976 |
| 4k | 16 | 3.763 | 0.805 | 0.625 | 5.194 | 2.68 | 5.55 | 2.07 | 935 |
| 4k | 64 | 3.763 | 3.221 | 2.501 | 9.486 | 4.90 | 11.70 | 2.39 | 811 |

At batch 1 the ratio (1.9-2.0) is the same at 4k and 32k: the per-kernel floor (about 360 kernels at 3-5 us,
1.1-1.8 ms) that compare.md already adds. The ratio then grows with KV bytes only at 32k.

**Marginal cost of KV bytes, measured.** Between two batch sizes at the same context the weights cancel:

| ctx | batches | extra bytes (GB) | extra time (ms) | marginal GB/s |
|---:|---|---:|---:|---:|
| 4k | 16 -> 64 | 4.29 | 6.15 | 698 |
| 32k | 1 -> 4 | 1.33 | 2.31 | 574 |
| 32k | 4 -> 16 | 5.30 | 13.99 | 379 |
| 32k | 16 -> 64 | 21.20 | 66.75 | **318** |

So in this measurement each extra 32k-token KV byte costs about 5.5x what HBM bandwidth allows (1,748 / 318), and
aggregate throughput is flat from batch 16 to 64 (781 -> 734 tok/s): the measured system is not HBM-bound at 32k.

## 2. VLSR' own breakdown for the same points

Verification run with `detail=True`, the same design as `predict/predict_a100.py` graph mode
(`nvidia_a100_sxm4_80gb`, `exclude_terms: [launch]`, bf16). Tokens/s match the stored predictions exactly
(340.9 / 929.7 / 1,925.7 / 2,637.4).

| point | NW step (ms) | NW HBM GB: KV / state / weights+rest / total | HBM-bound time (ms) | other (memory completion) |
|---|---:|---|---:|---:|
| 32k b1 | 2.93 | 0.403 / 0.000 / 3.727 / 4.130 | 2.44 | 0.47 |
| 32k b4 | 4.30 | 1.648 / 0.495 / 3.816 / 5.959 | 3.53 | 0.77 |
| 32k b16 | 8.31 | 6.593 / 2.315 / 4.008 / 12.917 | 7.48 | 0.83 |
| 32k b64 | 24.27 | 26.377 / 9.664 / 4.721 / 40.761 | 23.33 | 0.88 |
| 4k b64 | 10.76 | 3.300 / 9.664 / 4.192 / 17.156 | 9.83 | 0.88 |

* Every large op (qk, pv, the state ops, the MLP, the LM head) is HBM-bound at 1,680-1,748 GB/s.
* **KV** matches the hand count within 2.4 % (26.38 against 25.77 GB at b64).
* **Recurrent state is over-counted, not under-counted**: 9.66 GB against 2.50 GB at b64, because the IR prices
  `state_decay`, `state_update`, `state_store` (2.42 GB each) and `readout`, `kv_mem` (1.21 GB each) as separate
  HBM-resident ops, where a fused recurrent decode kernel reads and writes the state once. At batch 1 the state
  (18.9 MB) is resident on chip and costs no HBM bytes. Fixing this would make VLSR *faster* at batch 64
  (about 4 ms less) and widen the 32k gap, so it is not the cause; it is recorded as an open modelling question
  (it also inflates the 4k b64 prediction, which nevertheless lands 8 % above the measurement).
* Weights + activations 3.7-4.7 GB against 3.76 GB of weights: consistent.

So VLSR' byte accounting is right or high at every point, and its time is its bytes at the preset bandwidth.

## 3. What the measurement actually times (prod_bench.py, lines 112-119)

For each (batch B, context C): `gen(prompts, 1)` (prefill plus one token, time t_pre), then `gen(prompts, 65)`
with prefix caching off (a full re-prefill plus 64 more tokens, time t_all); decode time = t_all - t_pre;
tok/s = 64 B / decode time.

| point | prefill run t_pre (s) | decode = difference (s) | ratio |
|---|---:|---:|---:|
| 4k b64 | 4.33 | 0.75 | 5.8 |
| 32k b16 | 11.47 | 1.31 | 8.8 |
| 32k b64 | 46.51 | 5.58 | 8.3 |

Two problems at 32k:
* **Interleaving (hypothesis; the run's engine log must confirm chunked prefill and its token budget).** With
  chunked prefill, a scheduler puts running requests' decode tokens into the same steps as later requests'
  prefill chunks, so in the 65-token run most requests generate most of their 64 tokens *inside*
  the 46 s prefill, in mixed steps that run the prefill-capable attention path with piecewise (not full) CUDA
  graphs; the difference t_all - t_pre is "extra time those decode tokens added to mixed steps plus the tail", not
  64 steady decode steps at batch B. At 4k the prefill is 8x shorter per request and the tail is most of the run;
  at 32k each request needs several chunks, so the overlap is much larger. Whether this makes the number high or
  low depends on the chunk budget and on how mixed-batch attention performs, which the run did not record.
* **Difference of large numbers.** A 2 % run-to-run change in a 46.5 s prefill is 0.93 s, 17 % of the 5.58 s
  decode figure. The four 32k prefill rates agree within 2 % (45.1-46.0 k tok/s), so this alone bounds an error of
  about +-20 %, not 3x.

The energy figures are affected the same way (decode energy is also a difference of two runs) and, at 4k b64,
imply 0.0614 J x 5,469 tok/s = 336 W, above the PCIe card's 300 W TDP, which suggests NVML energy was summed over
more than the one GPU used (prod_bench sums every GPU the job sees; the job had four). Treat the energy anchors as
unverified until that is checked.

## 4. Diagnosis

| candidate | evidence | status |
|---|---|---|
| VLSR miscounts bytes | hand count 32.0 GB, NW 40.8 GB at b64 (KV within 2.4 %, state 3.9x high) | **ruled out** as the cause (wrong direction) |
| SXM preset on a PCIe card | 2,039 vs 1,935 GB/s | real, **5 %** of a 2.2-3.4x gap |
| KV capacity / preemption | vLLM reported 162 concurrent 32k requests | ruled out (by the run) |
| measurement = mixed prefill/decode difference | decode is 11-12 % of the run at 32k; no step-level timing recorded | **open**, cannot be excluded from the data |
| long-context decode attention far below HBM bandwidth | marginal 318 GB/s per extra KV byte at 32k vs 698 at 4k | **open**, needs a profile |
| recurrent-state (GDN) kernel slow at large batch | 2.5 GB at b64 should cost 1.3 ms; 4k b64 is already 2.4x its floor | open, needs a profile |
| power cap / clock throttling at 300 W | no clock or throttle reasons logged; energy accounting suspect | open, needs a profile |

No code change and no fitted factor: the accounting is right, and what remains must be measured.

## 5. What a GPU profile must measure to settle it

One A100 80GB **PCIe** (record `nvidia-smi -q` product name, memory clock, power limit), same vLLM 0.35, same model,
32k context, batch 16 and 64, plus 4k batch 64 as the control:

1. **Steady decode with no prefill in the window.** Prefill all B requests first (e.g. generate 1 token), then time
   only steps whose scheduled batch is B decode tokens and zero prefill tokens: per-step wall time from vLLM's
   scheduler/iteration stats or an nsys timeline (`nsys profile --trace=cuda,nvtx`), median over >= 32 steps. If
   this step time is close to VLSR' 8.3 / 24.3 ms (plus about 1.4 ms of per-kernel floor), the miss was the
   benchmark; fix prod_bench (measure TPOT over the all-decode window) and rerun the comparison.
2. **Per-kernel time and DRAM bytes in those steps** (Nsight Compute on one replayed decode step, or nsys with
   CUDA-graph node tracing): for the attention kernel, the recurrent-state kernel, the MLP GEMMs and the LM head,
   `gpu__time_duration.sum`, `dram__bytes_read.sum`, `dram__bytes_write.sum`,
   `dram__throughput.avg.pct_of_peak_sustained_elapsed`, grid size (CTAs against 108 SMs), and the kernel name, which
   says which attention backend vLLM chose (FlashAttention 2, FlashInfer or Triton) and whether it splits the KV
   sequence (flash-decoding) for batch x KV-heads = 32-128 work items. Expected if attention is the cause: attention
   kernel DRAM throughput well under 50 % of peak at 32k with bytes ~= 6 layers x B x 32k x 2,048 B.
3. **vLLM's KV layout for this hybrid model**: the attention block size it chose (hybrid models align the attention
   page to the recurrent-state page) and the attention backend, from the engine's startup log.
4. **Clocks and power** during the decode window: `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,
   clocks_throttle_reasons.active --format=csv -lms 100`, and NVML energy for the one GPU index used only.

Decision rule: if (1) lands within 15 % of VLSR plus the per-kernel floor, the model stands and the
benchmark is fixed. If (1) reproduces about 87 ms at b64, then (2) names the kernel; VLSR should then model
that kernel's achieved bandwidth from its measured DRAM throughput (a sourced per-kernel efficiency for
long-sequence decode attention with its stated parallelism), not a fudge factor on the whole step.

## 6. Open

* A100 80GB PCIe preset (1,935 GB/s, 300 W) does not exist; the validation used the SXM part. Not added here (out of
  this study's scope); the 5 % it moves should be applied before the next comparison.
* Unfused recurrent-state traffic (3.9x the fused bytes at batch 64) is a mapping question for the evaluator owner.
