# Eight accelerators on one public benchmark, predicted first

Dec 22 2026. Can VLSR put real machines with different memories in the right order, and by the right ratio?

**Benchmark.** MLPerf Inference v5.1 and v6.0, datacenter, closed division, llama3.1-8b, Offline: 778 prompt tokens on average, 128 generated, generated tokens counted. The measured value is the best submission of each accelerator, divided by the accelerators
in it. That division is ours, not a metric of MLPerf or verified by MLCommons. MLPerf is a trademark of the MLCommons Association.

**Prediction.** `blind_predictions.json`, committed (9b75b68) before the results were read. Engine: public main at 728e79d, where decode attention is still charged as the sum of its parts. Two things were not blind: one B200 result for this benchmark and the
Llama-2-70B results had turned up in a search. Nothing was fitted to them.

## Result

| | Memory | Measured | Ours | Ours / measured | Software |
|---|---|---:|---:|---:|---|
| B300 SXM | HBM3E, 8 TB/s | 20,843 | 33,104 | 1.59 | TensorRT-LLM |
| B200 SXM | HBM3E, 7.7 | 20,050 | 29,367 | 1.46 | TensorRT-LLM |
| H200 SXM | HBM3E, 4.8 | 8,255 | 10,525 | 1.28 | TensorRT-LLM |
| H200 NVL | HBM3E, 4.8 | 6,649 | 9,452 | 1.42 | TensorRT-LLM |
| RTX PRO 6000 Server | GDDR7, 1.6 | 6,248 | 6,744 | 1.08 | TensorRT-LLM |
| H100 SXM | HBM3, 3.35 | 5,777 | 10,029 | 1.74 | vLLM |
| RTX PRO 4500 | GDDR7, 0.8 | 2,341 | 3,177 | 1.36 | TensorRT-LLM |
| L40S | GDDR6, 0.86 | 1,642 | 3,369 | 2.05 | vLLM |

| | Order right | A ratio of two is off by |
|---|---:|---:|
| **Engine, all eight** | 25 of 28 | x1.32 |
| Peak FLOP/s alone | 24 | x1.45 |
| Memory bandwidth alone | 25 | x1.62 |
| Geometric mean of the two | **27** | **x1.28** |
| **Engine, the six on TensorRT-LLM** | **15 of 15** | **x1.21** |
| Geometric mean, same six | 15 | x1.26 |

- **Every speed is too high, by 1.47 on average.** The engine prices kernels. It has no scheduler, no empty batch slots and no tokenizer.
- **Two datasheet numbers rank these machines as well as the engine does.** The engine's use is what they cannot give: which operation waits on what. On this evidence it is not a better ranking tool for GPUs.
- **All three wrong pairs set a vLLM submission against a TensorRT-LLM one.** Software is worth about 1.4 times here, more than most hardware gaps. With one stack the order is right throughout.
- **For a choice between two bought machines, a predicted gap under about 36% is not evidence** (one stack), or 58% (different stacks). `vlsr compare` carries a larger one of the same kind, x1.29 a side, sized on [published changes](comparison_error.md): 95 of 100 scenarios then need a gap of 81% before any other error.

## How each was predicted

One request costs its share of a prefill and 128 decode steps: $r = 128 / (t_p / 8 + 128\, t_d(n) / n)$, with 8 prompts a prefill and $n$ requests in flight, as many as 90% of memory holds, at most 2,048. About 60 to 67% of the time is prefill.

H100, B200 and B300 are the repository's vLLM graph files. The other five are those files with datasheet numbers changed: SMs, clock, multiply-adds an SM, memory size and rate (`blind_ranking.py`). Left as they were, and so wrong for the graphics chips: L2 size and rate,
shared memory, kernel start time. Formats: FP8 on Hopper and Ada, NVFP4 on Blackwell, 8-bit cache, as submitted.

## Limits

- Six of eight are one vendor's newest two generations, and all eight are one vendor's. No TPU, AMD or Intel data-centre part has a result here that we also have a preset for.
- One model, one scenario, mostly prefill. Llama-2-70B was left out because its numbers had been seen.
- H100 and L40S rest on one submission each.

## Against the prediction

Order right in at least 25 of 28: 25. Ratios off by about x1.3: x1.32. Speeds too high by 1.2 to 1.6: 1.08 to 2.05, **three of eight outside**.

```bash
python repro/architecture_review/blind_ranking.py predict
python repro/architecture_review/blind_ranking.py score v5.1.json v6.0.json      # summary_results.json of github.com/mlcommons/inference_results_v5.1 and _v6.0
```
