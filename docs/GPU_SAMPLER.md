# The token sampler on a GPU

**On a GPU preset, add `--build sampling_implementation=gumbel_max`** (and `--build sampling_policy=greedy` for temperature 0). From Python, `vlsr.run(..., build={"sampling_implementation": "gumbel_max"})`.
In a design file, `workload: {build: {sampling_implementation: gumbel_max}}`.

VLSR's default sampler, `streaming`, is a tree of small reductions. It suits a chip whose on-die memory cannot hold a row of scores. On a GPU each piece of the tree is a kernel of its own, and in the default eager
launch mode each pays a launch. The default is unchanged, because other work depends on it. `vlsr run` prints a NOTE when the sampler takes a fifth or more of a GPU step.

| A100, Qwen3-8B, 16 users, 4,096 tokens, `vlsr run` | Kernels | Step | Tokens/s | Largest limit |
|---|---:|---:|---:|---|
| Default sampler | 6,501, of which 5,958 sample | 108 ms | 148 | launch, 87% |
| `gumbel_max` | 544 | 14.4 ms | 1,114 | HBM, 99% |

## What serving stacks launch

Read from the source on Dec 22 2026: vLLM `main` at 874babd (`vllm/v1/worker/gpu/sample/`), SGLang `main` at 67121d9 (`srt/layers/sampler.py`, `kernels/ops/sampling/`). Penalties, log-probabilities and guided decoding add kernels.

| | Greedy | Sampled, no top-k or top-p | Sampled with top-k or top-p |
|---|---|---|---|
| vLLM | 2 kernels, a partial maximum per 1,024-token piece and a combine (`gumbel_sample`; the noise is skipped at temperature 0). `greedy_argmax` has the same two | the same 2, plus 1 when the temperature is not 1 | adds the filter, or one FlashInfer rejection sampler in place of all of it |
| SGLang | 1 kernel (`argmax_jit`) | softmax with temperature, then an exponential draw, a clamp, a division and an argmax: about 5 PyTorch kernels | one FlashInfer kernel after the softmax |

VLSR's `gumbel_max` is one kernel over the row, so it leaves out one launch of vLLM's two and about four of SGLang's: 8 to 30 us a step in eager mode, less than 0.3% of the step above.
Neither stack launches a tree. We counted kernels by reading code, not with a profiler.

## Two defaults that differ

`vlsr run` prices a checkpoint in its own format, bf16 for Qwen3-8B. `vlsr.run` in Python starts from the design defaults, int8 weights and activations, and gives 1,592 tokens/s for the same point. Pass `precision=` to compare them.
