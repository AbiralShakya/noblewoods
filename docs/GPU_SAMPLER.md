# The token sampler on a GPU

**A GPU preset (A100, H100, B200, MI300X) decodes with `gumbel_max`, the one-pass sampler of a serving stack.** Add `--build sampling_policy=greedy` for temperature 0. TPUs, array chips and our own designs keep `streaming`.

`streaming` is a tree of small reductions. It suits a chip whose on-die memory cannot hold a row of scores. On a GPU each piece of the tree is a kernel of its own, and in the eager launch mode each pays a launch.
Until 22 December 2026 it was the default on GPUs too. `--build sampling_implementation=streaming` gives those numbers back to the last bit (`tests/test_a100_perf.py`). `vlsr run` still prints a NOTE when a sampler takes a fifth or more of a GPU step.

| A100, Qwen3-8B, 16 users, 4,096 tokens, `vlsr run` | Kernels | Step | Tokens/s | Largest limit |
|---|---:|---:|---:|---|
| `streaming`, the old default | 6,501, of which 5,958 sample | 108 ms | 148 | launch, 87% |
| `gumbel_max`, the default now | 544 | 14.4 ms | 1,114 | HBM, 99% |

## What serving stacks launch

Read from the source on Dec 22 2026: vLLM `main` at 874babd (`vllm/v1/worker/gpu/sample/`), SGLang `main` at 67121d9 (`srt/layers/sampler.py`, `kernels/ops/sampling/`). Penalties, log-probabilities and guided decoding add kernels.

| | Greedy | Sampled, no top-k or top-p | Sampled with top-k or top-p |
|---|---|---|---|
| vLLM | 2 kernels, a partial maximum per 1,024-token piece and a combine (`gumbel_sample`; the noise is skipped at temperature 0). `greedy_argmax` has the same two | the same 2, plus 1 when the temperature is not 1 | adds the filter, or one FlashInfer rejection sampler in place of all of it |
| SGLang | 1 kernel (`argmax_jit`) | softmax with temperature, then an exponential draw, a clamp, a division and an argmax: about 5 PyTorch kernels | one FlashInfer kernel after the softmax |

VLSR's `gumbel_max` is one kernel over the row, so it leaves out one launch of vLLM's two and about four of SGLang's: 8 to 30 us a step in eager mode, less than 0.3% of the step above.
Neither stack launches a tree. We counted kernels by reading code, not with a profiler.

## Two defaults that differed

Python's `vlsr.run` used to start a GPU preset from INT8 and gave 1,592 tokens/s for this point. It now starts from the checkpoint's own format, as the command line does: 1,114. See [number formats](NUMBER_FORMATS.md).
