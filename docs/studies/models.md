# Three questions from a model designer

I design language models and train them on many chips. Before today I had not used VLSR. I took three questions whose answers were measured
and published, asked VLSR for its answer first, and only then put the measurement beside it.

This file is written in the order the work was done. Hand predictions were committed before VLSR was run, and VLSR's answers before any
measurement was read. Where I had already seen part of a published answer, that is said next to the question.

Every run states its formats (`precision=`, the checkpoint's BF16), so that a change of the default format does not move these numbers. For questions 1
and 3 stating them changes nothing, to the last digit. For question 2 it does: the first run was in INT8 without saying so, and is corrected there.

## What I had to open the source for

Each item is a place where the README and the docs were not enough to get on. They are defects in the docs or in the interface.

1. **The ideas API is not in the README, the user guide or the docs index.** `vlsr.ideas` (`Idea`, `compare`) is the way to change one thing, and nothing
   in the README points to it. I found it only because I was told where to look. *Fixed on this branch: a row in the README's documentation table.*
2. **`vlsr run --phase train` without `--optimizer`** stops with `training needs scenario.optimizer in (...)`. That names an internal field rather than
   the flag. `vlsr rack` defaults to AdamW, so the two commands differ. *Fixed on this branch: AdamW by default.*
3. **The same training step has three memory answers.** Llama 3.1 8B, one H100, 8,192 tokens. `vlsr run` (2 sequences): "needs 234.6 GB", and in the
   same message "6.643e+11 B resident per rank". `vlsr rack --strategy dp` (1 sequence a chip, 8 chips): 404.4 GB a chip. The same with `--formats chip`:
   141.4 GB. With `--recompute layers --zero`: 107.1 GB. No page says why the counts differ.
   *Fixed in part on 26 December 2026: `vlsr rack` and `vlsr roofline` count activations at the most that is alive at once, 234.6 GB here, and `roofline` gives one total. `vlsr run` still prints both.*
4. **`vlsr rack --phase train --formats released`** stops with "released and native are for inference". `--recompute` and `--zero` act only with
   `--formats chip`, and the help text says "the same" without saying so.
5. **Refusals say "Ask: recompute: layers" and "Ask: train_format: precision-aware-bf16".** `vlsr run` has no flag by those names, and the docs do not
   say where to write them. They are fields of `vlsr.split_step.StepEdit`, which I found in `docs/results/training_memory.md` and then in the source. *Fixed on this branch: the refusal says where its fields go.*
6. **No FSDP (ZeRO-3).** `--zero` is stage 1: only master weights and moments are sharded. The most common way to train a dense model under 100B
   parameters cannot be described.
7. **`split(step, context=4, how=ring)` on a training step at the default precision** fails with
   `ValueError: 'L29.qk.bwd_d0.operand.0' is not in list`, a bare `list.index` error. It works when every role is given as bf16. *Fixed since: the cast of the scores' gradient is split with the scores.*
8. **`compare()` refuses an idea whose "before" side does not fit the chip**, even when fitting is what the idea is for (recomputation, sharding).
   The way around it, `vlsr.roofline._enlarged_memory`, is private. *Fixed since: `compare(..., enough_memory=True)`.*
9. **`compare()` does not report memory held.** Peak memory is the first number a trainer looks at. `vlsr.training_step.held()` computes it, and I found
   it by reading the source. *Fixed on this branch: `Side.held()`.*
10. **Muon on `vlsr run` needs `--muon-ns-iterations`.** `vlsr.roofline.roofline_report` defaults to 5. The two entry points differ. *Fixed on this branch: 5.*
11. **`vlsr run --hw examples/systems/nvidia_b300_sxm6_pytorch_train.yaml --model qwen3_8b --phase train --batch 1 --seq 4096` prints the chip as `nvidia_b200`.** The B300 file extends a B200 record.
    The name in the output is the base preset's.
12. **A 48B model does not run on one H100 at all** (`vlsr run` refuses at 98 GB), and nothing on the command line gives "the same chip with enough
    memory", the comparison a cost question needs. `vlsr rack` does it for some strategies.
13. **An idea that edits a chip file whose `extends` is a file beside it** failed with "unknown hardware reference
    'nvidia_b300_sxm6_vllm_graph_energy.yaml'": `compare()` handed the edited mapping on without its folder. *Fixed on this branch.*
14. **`compare()` cannot price an optimizer step alone**: `roofline_report` has no phase `optimizer`, though `vlsr run --phase optimizer` has. The whole
    step's passes (`report["hooks"]["training"]["passes"]`) are the way round, and no page says so.
15. **The B300 training file is one GPU** (`system.chips: 1`), so any split on it needs a chip edit back to the board's eight.
16. **`export.capture`, and so `compare()`, on a hardware file priced a BF16 checkpoint in INT8 weights, activations and products** unless `precision` was
    given, and the report did not say which formats it used. My first answer to question 2 was in INT8 for that reason. Every run here now states `precision`.

## Question 1. What does a GPU hold when FSDP trains an 8B model?

**Why it matters.** Peak memory sets the largest micro-batch and context a run can use. Choosing between FSDP, ZeRO-1 with tensor parallelism,
selective or full recomputation starts with this number. Memory is VLSR's largest known fault (`docs/results/ideas_parallel.md`: 7 to 73% too low for
context-parallel attention); this question is training memory on whole steps, not that data.

**Measured, not yet read.** TorchTitan (arXiv:2410.06511 v3, Tables 1 and 2; the same rows in `docs/benchmarks/llama3_h100_202412_torchtitan.md` of
the TorchTitan repository). Llama 3.1 8B, FSDP over 8 GPUs (Table 1) and over 128 GPUs (Table 2), H100 with 96 GB of HBM2e at 500 W, local batch 2,
bf16 mixed precision, selective activation checkpointing, AdamW. I use the plain FSDP rows only. The rows with `torch.compile` are left out, because
predicting what kernel fusion does is outside this study. I read the throughput column when I first opened the tables (6,258 and 5,645 tokens/s a
GPU), so throughput is not blind. The memory column was masked and has not been read.

**By hand.** TorchTitan at that commit: sequence 8,192, so 16,384 tokens a GPU. FSDP2 keeps FP32 sharded parameters, FP32 sharded gradients and two
FP32 moments, 16 bytes a parameter over `g` GPUs. Its selective policy `op` saves the outputs of every second matrix product in a layer (the count
restarts in each layer: `wq`, `wv`, `w1` and `w2` are kept, `wk`, `wo` and `w3` recomputed), the attention output and its log-sum-exp, and the layer
input. The loss casts the bf16 logits to FP32 before `cross_entropy`, which keeps its FP32 log-softmax for the backward pass.

| per GPU | bytes | GiB |
|---|---|---:|
| FP32 parameters, gradients, two moments, 8.03 B parameters / 8 | 16 x 8.03e9 / 8 | 14.96 |
| saved per token and layer: input 8,192 B, four products 47,104 B, attention output 8,192 B, log-sum-exp 128 B; x 32 layers x 16,384 tokens | 33.3e9 | 31.0 |
| logits: bf16 4.2 GB, the FP32 copy 8.4 GB, the FP32 log-softmax 8.4 GB, together at the end of the forward pass | 21.0e9 | 19.6 |
| two unsharded bf16 layers, the bf16 output layer, an FP32 gradient bucket | about 2.5e9 | 2.3 |
| **allocated, at the end of the forward pass** | | **about 68** |

TorchTitan logs `max_memory_reserved`, which adds the caching allocator's spare blocks, typically 5 to 15%.
**Prediction: Table 1, FSDP row: 72 GiB, range 64 to 80. Table 2: 14.0 GiB less**, since only the sharded state changes (16 bytes x 8.03e9 x (1/8 - 1/128)).
The difference is the robust part; the absolute value rests on the logits and the selective policy.

**What I expect of VLSR.** It cannot say this as shipped: no FSDP, no per-operation selective recomputation (item 6). I expect to have to write both.

**VLSR's answer as shipped.** It refuses or overcounts, and cannot be told what the run does (items 3 to 6 above):

| command | answer |
|---|---|
| `vlsr run --hw nvidia_h100_sxm --model llama3_1_8b --phase train --optimizer adamw --batch 2 --seq 8192` | refused: needs 234.6 GB |
| `vlsr rack llama3_1_8b nvidia_h100_sxm --gpus 8 --strategy dp --phase train --batch 1 --context 8192` | refused: 404.4 GB a chip |
| the same with `--formats chip --zero --recompute layers` | refused: 107.1 GB a chip |

**VLSR's answer with four edits I wrote** (`vlsr/ideas/library/study_models_fsdp.py`), committed before the memory column was read:

```python
from vlsr.ideas.library.study_models_fsdp import fsdp, selective, eager_loss, halves, out_of_place, peak, OP_POLICY
step = fsdp(selective(eager_loss(out_of_place(halves(step, "mlp_up"))), OP_POLICY), 8)      # step: the one-GPU training step, 2 x 8,192 tokens
peak(step)                                                                                  # vlsr.training_step.held, with the total
```

- `halves`: the builder packs gate and up in one tensor, and the policy keeps one of them.
- `out_of_place`: the builder rotates queries and keys in place, so "the output of `wq`" and "the rotated queries" were one tensor.
- `selective`: `recompute_layers` with a set of kept tensors (one new argument, off by default: a small engine change).
- `eager_loss`: `cross_entropy(logits.float(), labels)` on bf16 logits, in place of the builder's fused loss.
- `fsdp`: ZeRO-3 with the root and the last layer left whole, one unit gathered ahead.

| GiB a GPU, at the peak (the start of the backward pass) | 8 GPUs | 128 GPUs |
|---|---:|---:|
| FP32 shards: parameters 3.74, gradients 3.74, moments 7.48 | 14.96 | 0.94 |
| kept per layer: inputs 4.0, `wq` 4.0, `wv` 1.0, `w1` 14.0, attention output 4.0 | 27.00 | 27.00 |
| the loss: FP32 log-softmax, its gradient, the logits' gradient | 23.48 | 23.48 |
| gathered bf16: output layer 0.98, the last layer 0.41, the rest | 1.64 | 1.64 |
| **the edited step** (`peak`) | **67.08** | **53.06** |
| not expressible: `w2`'s outputs, saved by the policy and never read, 4.0; the gathered embedding, held by FSDP until the end of the backward pass, 0.98 | 4.98 | 4.98 |
| **VLSR plus the two terms by hand** | **72.1** | **58.1** |

- **Two allocations the step cannot hold.** A tensor's life ends at its last read. A saved output that no backward operation reads (`w2`'s, which the
  policy saves because it saves every second product), and a buffer a framework frees on its own schedule (FSDP2 reshards the root only after the whole
  backward pass) have no read to end at. Both are added by hand above.
- **What the edited step gives that my page did not:** the total is close to my page's (72.1 against 68), and the step found where my page was wrong: the
  loss peaks at the start of the backward pass (23.5 GiB), not at the end of the forward pass (19.6).
- TorchTitan logs `max_memory_reserved`, which is the allocator's peak, not the tensors'. The edited step predicts allocated bytes.
- **Time, not blind** (I had read 6,258 tokens/s). The edited step on `nvidia_h100_sxm` with 8 GPUs (`compare(Idea(..., step=...), "llama3_1_8b", "nvidia_h100_sxm",
  phase="train", batch=2, context=8192)`, enough memory): 2.87 s, **5,701 tokens/s a GPU**, of which 0.28 s is the layers run again and 0.12 s the
  all-gathers and reduce-scatters, priced as if nothing overlapped them. The preset is a 700 W H100 SXM5 with HBM3; TorchTitan's ran at 500 W with HBM2e.

**Against the measurement.** Table 1 and Table 2, plain FSDP rows: **81.9 GiB on 8 GPUs, 67.0 on 128** (the repository's copy of the tables:
82.4 and 67.0).

| GiB a GPU | 8 GPUs | 128 GPUs | difference |
|---|---:|---:|---:|
| measured, `max_memory_reserved` | 81.9 | 67.0 | 14.9 |
| by hand, committed first | 72 (64 to 80) | 58 | 14.0 |
| VLSR as shipped | refused: 107 to 404 GB | | |
| VLSR, the edited step | 67.1 (**-18%**) | 53.1 (**-21%**) | 14.0 (-6%) |
| VLSR, the edited step and the two terms by hand | 72.1 (**-12%**) | 58.1 (**-13%**) | 14.0 (-6%) |

- **The sharded state is right; something of about 9 to 10 GiB that does not shard is missing.** The difference between 8 and 128 GPUs, which is only
  the FP32 shards, comes out within 6%. The gap to the measurement is 9.8 GiB on 8 GPUs and 8.9 on 128: the same at both scales, so it sits with the
  activations or the framework, not the state.
- **The likeliest holder is not a tensor at all.** TorchTitan logs the caching allocator's reserved peak. The gap is 14% and 15% of the predicted
  allocated peak. FSDP2 allocates its gathered parameters and its reduce-scatter buffers on streams of their own, whose blocks the default stream does not
  reuse. The table does not separate reserved from allocated, and I did not fit the gap: an allocated peak, which TorchTitan also logs (`max_active_gib`), would
  settle it.
- **Ranked by size, what stopped VLSR from giving this answer itself:** no FSDP (the shipped counts are 1.2 to 4.6 times the measurement); no selective policy
  (full recomputation gives 44 GiB, none 100); the loss as the program writes it (the fused loss is 7.8 GiB lighter than `cross_entropy(logits.float())`);
  lifetimes that end at the last read (5.0 GiB); the allocator (about 10 GiB, not modelled).
- **Time, not blind.** 5,701 tokens/s a GPU against 6,258 measured, -9%, on a 700 W preset of a different memory against a 500 W card. On 128 GPUs
  (16 nodes of 8, `parallel.networked` with 50 GB/s cards and 20 us a message, a guess): 5,391 against 5,645, -4.5%. From 8 to 128 GPUs VLSR loses 5.4%,
  the measurement 9.8%, with every collective in series with the passes.

```bash
python -m vlsr.ideas.library.study_models_fsdp           # the peaks on 8 and 128 GPUs, in 2 s; --time adds the steps, 25 s
```

## Question 2. How much faster is a 3:1 linear-attention hybrid than all-MLA at a million tokens?

**Why it matters.** Hybrids of linear attention and full attention are sold on long-context serving. A designer choosing the ratio needs to know what
fraction of the full-attention cost is left, and why. That decides whether 3:1 is worth its quality risk against 1:1 or 7:1.

**Measured.** Kimi Linear (arXiv:2510.26692 v2, Figure 7): Kimi Linear 48B-A3B (27 layers, 7 MLA and 20 KDA) against an MLA model of the same
layers and heads, batch 1. (a) prefill time against prompt length, (b) time per output token against context length. The text gives 2.3x decode at
1M, the figure 2.2x. Figure 1(b) gives MLA's time per output token at 1M as 11.48 ms. **I read the 1M ratios (2.9x prefill, 2.2 to 2.3x decode) and
the 11.48 ms in a search summary before predicting**, so the 1M points are not blind. The labelled ratios at other lengths were masked and have not
been read. The paper does not name the GPU or the number of GPUs.

**By hand**, from the released config (`docs/studies/models/kimi_linear_48b/config.json`, Hub commit e1df551a). Active parameters about 3.09 B (6.2 GB
in bf16). MLA keeps 576 numbers a token and layer, 1,152 B. The KDA state is 20 x 32 x 128 x 128 x 4 B = 41.9 MB, read and written each token.

| context | all-MLA, GB read a token | hybrid | bandwidth-bound ratio |
|---|---:|---:|---:|
| 4k | 5.9 | 6.3 | 0.94 |
| 128k | 9.9 | 7.3 | 1.36 |
| 512k | 22.1 | 10.4 | 2.12 |
| 1M | 38.4 | 14.7 | **2.61** |

At 1M the MLA side is 38.4 GB / 3.35 TB/s = 11.5 ms on one H100-class GPU, close to the published 11.48 ms. If the model is split by tensor
parallelism, every GPU holds the whole latent cache (MLA has one latent shared by all heads), the weights divide and the ratio rises to 3.6.
**Prediction, decode: 2.6 at 1M on one GPU, at most 3.6 on any split.** The measured 2.2 to 2.3 is below both. So the hybrid loses about 0.8 ms a token
to something that is not bytes: 27 layers x about 30 us, which looks like per-kernel fixed cost at batch 1.

Prefill at 1M is arithmetic. MLA prefill (not absorbed) does 2 x 32 x (192 + 128) = 20,480 FLOPs a visible pair: 1.13e16 a layer. The hybrid has 7 of
the 27 such layers. Linear layers add 2 x 3.09e9 x 1M = 6.2e15, and KDA's chunks 6e13. **Prediction, prefill at 1M: 3.65** if both run at one rate.
The measured 2.9 needs the hybrid's non-attention work to run at about a third of the attention rate.

**VLSR's answer**, committed before the masked labels were read. Two configs, the released one and the same with `full_attn_layers` set to all 27,
on `examples/systems/nvidia_h100_sxm_vllm_graph.yaml` (CUDA graphs, vLLM's kernels) with enough memory:

```bash
python -m vlsr.ideas.library.study_models_hybrid decode     # and: prefill; --tiled for the fused attention's loads beside its products
```

**Correction, made after the measurements were read.** That first run did not state the formats, and through `export.capture` a hardware file was then
priced with INT8 weights, activations and products and a BF16 cache, not the checkpoint's BF16. Nothing in the report said so (item 16). The tables below are
the same runs with `precision` stated as the checkpoint's (BF16, the KDA state in FP32), nothing else changed. The INT8 ratios of the first run are kept
in the last column of each table for the record.

| context | decode, MLA ms | hybrid ms | MLA / hybrid | `tiled`: MLA ms | hybrid ms | MLA / hybrid | first run, INT8: preset, `tiled` |
|---|---:|---:|---:|---:|---:|---:|---|
| 4k | 4.13 | 4.73 | 0.87 | 4.10 | 4.72 | 0.87 | 0.87, 0.86 |
| 128k | 6.26 | 5.28 | 1.19 | 5.42 | 5.06 | 1.07 | 1.27, 1.13 |
| 256k | 8.46 | 5.85 | 1.45 | 6.79 | 5.42 | 1.25 | 1.58, 1.35 |
| 512k | 12.86 | 6.99 | 1.84 | 9.53 | 6.13 | 1.56 | 2.03, 1.71 |
| 1M | 21.67 | 9.27 | **2.34** | 15.00 | 7.54 | **1.99** | 2.54, 2.18 |

| prompt | prefill, MLA s | hybrid s | MLA / hybrid | first run, INT8 |
|---|---:|---:|---:|---:|
| 4k | 0.0727 | 0.0747 | 0.97 | 1.06 |
| 128k | 11.78 | 4.08 | 2.88 | 3.25 |
| 512k (run after the labels were read) | 176.9 | 49.9 | 3.54 | 3.68 |
| 1M | 700.3 | 189.6 | **3.69** | 3.77 |

- **The preset's decode attention is the sum of its parts.** At 1M one MLA layer's attention lasts its HBM time plus its tensor-core time plus its CUDA-core
  time. That is the open fault in `docs/results/sanity_sweep.md`. With `fusion.overlap.attention: tiled` it lasts the longest of them, and MLA's 1M step
  falls from 21.67 to 15.00 ms.
- **At 4k the hybrid is slower** (0.87): its KDA projections hold more weights than MLA's, and it runs more kernels.
- **Prefill** is bound by the CUDA cores (the softmax's exponentials) plus the tensor cores, added: 3.69 at 1M against my 3.65. `tiled` overlaps loads, not
  the softmax with the products, and changes nothing there. One H100 would take 700 s for MLA's 1M prompt, so the paper's figure (latencies under a
  minute) was measured on several GPUs, which it does not name. Only the ratio can be compared.

**Against the measurement.** The labelled ratios of Figure 7: prefill 2.3x at 512k and 2.9x at 1M; decode 1.8x at 512k and 2.2x at 1M (the text says 2.3x).

| | measured | by hand | VLSR, BF16, preset | error | VLSR, BF16, `tiled` | error | first run, INT8: preset, `tiled` |
|---|---:|---:|---:|---:|---:|---:|---|
| decode, 512k | 1.8 | 2.12 | 1.84 | **+2%** | 1.56 | -14% | +13%, -5% |
| decode, 1M | 2.2 (text 2.3) | 2.61 | 2.34 | **+6% (+2%)** | 1.99 | -10% (-13%) | +15%, -1% |
| prefill, 512k | 2.3 | 3.6 | 3.54 | **+54%** | | | +60% |
| prefill, 1M | 2.9 | 3.65 | 3.69 | **+27%** | | | +30% |
| MLA decode at 1M, ms, if Figure 1(b)'s 11.48 is batch 1 on one H100-class GPU | 11.48 | 11.5 | 21.67 | +89% | 15.00 | +31% | |

- **The decode ratio comes out within 2 to 6% with the preset, and 10 to 14% low with the loads overlapped.** I would not read the first as the better
  model. Its MLA step is 89% longer than the one published time, so the ratio agrees through two errors of the same sign in the numerator and the
  denominator. The hand count of bytes alone is 18 to 19% high. What VLSR adds to it is every kernel the bytes leave out, and with them the crossover:
  below about 100k tokens the hybrid is the slower model at batch 1. The figure has no label there, so this is not checked.
- **The first run's "within 5%" was a result of 8-bit weights.** Weights are a larger share of the hybrid's bytes than of MLA's, so halving them raised the
  ratio. With the checkpoint's format the preset's rule and the overlapped rule trade places.
- **Prefill does not come out, and the miss says what is missing.** If the hybrid's time were 7/27 of MLA's attention and nothing else, the ratio would be
  3.7 at both lengths. Measured, it is 2.3 and 2.9. Solving the two points for a hybrid made of the MLA layers plus a part linear in length: on one H100 that
  part is about 32 s at 512k and 62 s at 1M, so it is linear (17 s at 512k if MLA's attention really runs twice as fast as the preset's sum of
  exponentials and products). VLSR prices everything in the hybrid that is not MLA attention at 5.0 and 10.0 s. **The linear-time work of the hybrid,
  KDA's chunked prefill and the experts, is 3 to 6 times dearer in the measurement than in VLSR.** That is the wrong conclusion a designer would draw from
  VLSR: it says the 3:1 hybrid cuts a 512k prompt to 28% of all-MLA's; the paper measured 43%.
- What I cannot separate: which of KDA's kernels, the experts or the serving stack carries those seconds. The recurrent depth bound of
  `docs/results/recurrent_prefill_depth.md` (chunks walked in order) gives 8,192 chunks x 1.87 us = 15 ms a layer at 512k, far too little. The paper does not
  name the GPU or how many were used, so absolute times are not compared except the one line above.

## Question 3. What does Muon cost over AdamW when whole layers are spread over the data-parallel ranks?

**Why it matters.** Muon's orthogonalization is cubic in a matrix's width and needs the whole matrix on one GPU. Some groups report it as a large
share of the step at scale, which is the case made for Dion and Dion3. NVIDIA reports near parity on 8 GB300s with a layer-wise distributed
optimizer. Which is right decides whether a team adopts it.

**Measured.** NVIDIA Technical Blog, "Advancing Emerging Optimizers for Accelerated LLM Training with NVIDIA Megatron", 22 April 2026, Table 1:
Qwen3-30B-A3B on 8 GB300, DP8 EP8, MXFP8, Megatron-Bridge 26.02, model TFLOP/s a GPU, AdamW against Muon. The setup rows of
`docs/performance-summary-archive.md` in NVIDIA-NeMo/Megatron-Bridge, 26.02: global batch 512, micro-batch 8, 4,096 tokens. **I read the Muon column's
split, "686 model plus 35 Muon", before predicting.** The AdamW column has not been read.

**By hand.** A GPU processes 512 x 4,096 / 8 = 262,144 tokens a step. Model FLOPs a token are about 2.3e10, so 6.0e15 a GPU and a step, 8.8 s at
686 TFLOP/s. Newton-Schulz on an `a x b` matrix (`a <= b`) costs `4 a^2 b + 2 a^3` an iteration. Five iterations, with the attention projections and
every expert's `gate_up` (1,536 x 2,048) and `down` (768 x 2,048) as matrices: 1.04e15 FLOPs for the whole model a step, or 5.7e14 if gate and up are
separate. Each GPU does an eighth: 7e13 to 1.3e14. At 60 to 80% of the GB300's 2.5 PFLOP/s in bf16 that is 0.04 to 0.09 s. AdamW's own update reads and
writes about 30 bytes for each of 3.8e9 parameters a GPU, 16 ms, and Muon's elementwise part a little less. **Prediction: Muon's step is 0.4 to 1.0%
longer; AdamW's throughput is 1.00 to 1.01 times Muon's.**

**A count that does not agree.** The published split says Muon's FLOPs are 35 / 686 = 5.1% of the model's. Mine are 0.9 to 1.7%. Either Megatron
counts Muon's work differently, or the step it describes is not the one above. I write this down before seeing the AdamW column.

**VLSR's answer**, committed before the AdamW column was read.

```bash
python -m vlsr.ideas.library.study_models_optimizer      # 20 s
```

`examples/systems/nvidia_b300_sxm6_pytorch_train.yaml` with 8 GPUs on its NVLink, BF16 products (VLSR has no MXFP8 training step), all 128 experts on
the GPU with balanced routing, eight micro-batches of 8 x 4,096 tokens, then `shard_optimizer(step, 8)`:

| per GPU and step | AdamW | Muon |
|---|---:|---:|
| forward + backward, 8 micro-batches | 5.085 s | 5.088 s |
| optimizer, its eighth of the parameters | 0.018 s | 0.073 s |
| all-gather of the new weights, 61 GB in bf16 | 0.059 s | 0.059 s |
| step | 5.162 s | 5.220 s |

- **Muon's step is 1.1% longer, 58 ms.** On the published step, which is longer (below), the same 58 ms would be 0.6 to 0.7%. The engine counts 5.71e14
  Newton-Schulz FLOPs a step, the same as my count with gate and up as separate matrices, and runs them at 1.2 PFLOP/s in bf16 on these shapes
  (768 x 2,048 for each expert, 256 of them a layer).
- **What VLSR adds to the hand count** is the achieved rate on these shapes and AdamW's own memory-bound update (18 ms). That moves the answer from my 0.4 to
  1.0% to 1.1%. The question did not need more.
- **The step itself is too short.** 5.09 s of forward and backward is 1.19 PFLOP/s of model FLOPs in BF16, against 686 TFLOP/s published for the run in MXFP8.
  The experts' all-to-all, routing and permutation are not in this step.

**Against the measurement.** Table 1: AdamW 713 TFLOP/s a GPU, Muon 721, of which 686 is the model and 35 Muon's own work. The same row of the
Megatron-Bridge summary, 26.02: 30,411 tokens/s a GPU at 700 TFLOP/s, so Megatron counts 2.30e10 model FLOPs a token, as I did.

| | AdamW step | Muon step | Muon's extra time | Muon / AdamW, throughput |
|---|---:|---:|---:|---:|
| measured (262,144 tokens a GPU at 713 and 686 model TFLOP/s) | 8.46 s | 8.79 s | **0.33 s** | **0.962** |
| by hand | | | 0.04 to 0.09 s | 0.990 to 0.996 |
| VLSR | 5.16 s | 5.22 s | 0.058 s | 0.989 |

- **The conclusion holds, the number does not.** Muon costs 3.9% of throughput, which NVIDIA calls near parity. VLSR and my hand count both say about 1%:
  the extra time is **5.7 times too small**. VLSR's whole step is also 39% too short (5.16 against 8.46 s), so on its own step VLSR's 1.1% is 3.4 times too small.
- **The published split says where to look.** 35 TFLOP/s of Muon over an 8.79 s step is 3.1e14 FLOPs a GPU a step: 4.3 times VLSR's 5.7e14 / 8 = 7.1e13, and 2.4 times
  a count with each expert's gate and up orthogonalized as one 1,536 x 2,048 matrix. Megatron Core's own defaults (NVIDIA/Megatron-LM main, read on 23 December 2026, not the 26.02 release:
  `megatron/core/optimizer/optimizer_config.py`, `muon_split_qkv = True`, `muon_num_ns_steps = 5`, `muon_fp32_matmul_prec = "medium"`, `muon_ns_batch_size = 1`)
  split the attention projections, and none of its Muon options splits an expert's `fc1` (gate and up), so the fused shape is the likely one. That is 1.9 times the FLOPs of the
  experts' Newton-Schulz in VLSR's step. The rest of the factor I cannot place from the published numbers.
- **What VLSR left out that a user can change, and what not.** The shapes are the builder's (gate and up apart): no option, and an idea would have to
  rewrite the optimizer's operations. VLSR also runs a layer's 256 expert matrices as one batched product; Megatron's default orthogonalizes one matrix at
  a time (`muon_ns_batch_size = 1`), about 1,500 matrices a GPU a step. This chip file excludes the gaps between kernels. Neither is a field a user sets.
- **What a page of hand calculation did not give, and VLSR did:** the achieved rate of those small products and AdamW's own update. Neither mattered here:
  the miss is in what the program does, not in how fast the chip does it.

## What VLSR gave that a page of hand calculation did not

| question | the page | VLSR | what VLSR added |
|---|---|---|---|
| 1, FSDP memory | 68 GiB allocated, with one slip | 72.1 with two terms by hand | the peak where it is (the start of the backward pass, not the end of the forward), and a count I could test byte for byte. Only after I wrote four edits. Nothing as shipped. |
| 2, hybrid decode | 2.6 at 1M, +19% | 2.34, +6% (overlapped loads: 1.99, -10%) | every kernel the bytes leave out, and with them the crossover: below about 100k tokens the hybrid is slower at batch 1; the ratio agrees partly through errors that cancel |
| 2, hybrid prefill | 3.65 at 1M, +26% | 3.69, +27% | nothing: both count arithmetic, and the measured hybrid spends 3 to 6 times longer on its linear-time work |
| 3, Muon | 0.4 to 1.0% | 1.1% | the achieved rate on 768 x 2,048 products, and AdamW's own update; both miss a measured 3.9% |

## Ideal assumptions met, their size here, and whether a user can change them

| assumption | where | size on the question | a user can change it |
|---|---|---|---|
| a tensor lives until its last read; no allocator | 1 | 5.0 GiB of buffers that live longer; about 10 GiB of allocator reserve (not separated) | no: the step has no "free here" |
| the step is the builder's program: gate and up packed, queries rotated in place, a fused loss | 1, 3 | 4 GiB (rope), 7.8 GiB (loss), 1.9 times the experts' Newton-Schulz FLOPs | by an edit of the step, as here; no option |
| a fused kernel's parts in turn: loads, then products, then exponentials | 2 | MLA's 1M decode step 21.67 against 15.00 ms; prefill attention, products and exponentials added, up to 2 times | decode: `fusion.overlap.attention: tiled`; prefill: no option found |
| collectives beside nothing | 1, 3 | 0.12 of 2.87 s (FSDP); 0.059 of 5.2 s (the weights' all-gather) | `options.comm_overlap` |
| no experts' all-to-all, routing or permutation in a training step on one GPU | 3 | part of a step 39% too short | no |
| many small matrices as one product (256 experts' Newton-Schulz at once) | 3 | unknown, likely most of the 5.7 times | no |
| enough memory, since the model does not fit one GPU | 2, 3 | none in time; the measured runs used several GPUs | `vlsr.roofline._enlarged_memory`, private |
| the GPU of the measurement | 2 | unknown hardware: only ratios compared | the chip file |
| BF16 products for an MXFP8 run | 3 | the step's matrix time up to 2 times too long, yet the step is 39% too short | no MXFP8 training step |

## The gaps, ranked by how many of these questions they block

1. **What a training program keeps and frees** (questions 1 and 3, and every training memory question). Sharding beyond the optimizer, a policy of what to
   save, buffers a framework holds, and the allocator. FSDP and the selective policy are now edits (`vlsr/ideas/library/study_models_fsdp.py`); held-until
   and the allocator are not expressible.
2. **The step is one program, not the user's** (1, 2, 3). Packed tensors, in-place updates, fused losses, which matrices an optimizer treats as one, which
   are run together. Each answer here needed an edit or a hand term for it.
3. **Prefill of linear-attention hybrids** (2). The hybrid's linear-time work is 3 to 6 times cheaper in VLSR than in the measurement. This study cannot
   say which kernel holds it; `docs/results/recurrent_prefill_depth.md` already finds the recurrence kernels 42 to 56% too fast on an A100, which is not
   enough to explain it.
4. **Expert-parallel training on one GPU's share** (3): the all-to-all and its permutations are missing, and the step is 39% short.
5. **Small things a user trips on** (all): formats chosen for the user and not printed (item 16), `compare()` with a model that does not fit, an optimizer
   step alone, context splits of a training step at the default precision (item 7).

## Verdict

Would I use VLSR next week? **Yes, for two things.** First, decode at long context: comparing mixers by what each reads, on a chip I can edit, with every
kernel counted. Its ratio came within 2 to 6% of the published one, where my count of bytes was 19% high, though its absolute MLA step is too long and I
would check that before quoting it. Second, memory books: once a step is
edited to be my program, `held()` and the step's own lifetimes let me check a peak byte by byte, and see which term moves when I change the policy.

**What would make me close it:** prefill of a hybrid, where it is 27 to 54% too optimistic about exactly the model I would be choosing; training memory,
where the shipped commands disagree with each other by a factor of four and refuse a run that fits on 8 GPUs; and MoE training time, 39% short. Each is
the kind of number I would put in a paper, and in each the shipped answer is not one I could defend.
