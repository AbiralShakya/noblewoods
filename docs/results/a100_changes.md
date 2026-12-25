# Does VLSR predict what a change does? One A100, our own runs

A change is a time after one edit over the time before it. This page scores the changes inside A100 runs whose steps were predicted before they were measured. The changes themselves were scored afterwards, on 25 December 2026, and those that share a step are not independent.

| Runs | Changes | VLSR, median | Worst | Counting operations, median | Worst |
|---|---:|---:|---:|---:|---:|
| Training steps, two models, all changes | 18 | 2.0% | 7.2% | | |
| The 12 of them that can be counted by hand | 12 | 1.7% | 6.8% | 24.3% | 83.1% |
| Serving, held out | 9 | 0.9% | 10.7% | | |
| **Serving, the first attempt** | 16 | **23.4%** | **95.5%** | | |

The first attempt at serving was bad. VLSR said a batch of 64 would take 4.0 times as long as a batch of 1 at 4,096 tokens, and it took 2.0. That run was then used to set two constants, a start-up time for each kernel and the engine's kernel counts, and the held-out runs followed with new predictions.

`python repro/a100_changes.py` prints everything below.

## Why two models of different size take the same time

Llama-3.2-1B has twice the parameters of Qwen3-0.6B. On this A100, one training sequence of 2,048 tokens takes 43.7 ms forward against 42.8. Counting operations says 1.83 times as long; the measured ratio is 1.02 and VLSR's was 0.98.

| Forward pass, ms | Qwen3-0.6B | Llama-3.2-1B |
|---|---:|---:|
| Matrix products at 312 TFLOP/s | 7.8 | 16.2 |
| Matrix products, measured | 13.0 | 22.3 |
| Attention, measured | 4.3 | 2.4 |
| **Everything else, measured** | **25.5** | **19.1** |
| Kernels of everything else | 1,683 | 719 |
| Total | 42.8 | 43.7 |

- **Most of Qwen's time is not its matrix products.** 60% goes to copies, conversions between BF16 and FP32, normalizations and additions, each a separate kernel in eager PyTorch that reads a tensor from memory and writes it back. On Llama it is 44%.
- **Depth costs more than parameters do.** Qwen has 28 thin layers and Llama 16 wide ones. The small kernels and the attention come once a layer. Qwen also normalizes its queries and keys, about 5 ms of the 25.5.
- **Small matrices use the GPU less well.** Qwen's products run at 60% of the peak rate and Llama's at 73%.

So Llama's extra 9 ms of matrix products are paid for by 8 ms less of attention and everything else. None of this shows in a parameter count, or in a count of operations.

## Limits

One GPU, eager PyTorch 2.14, two models of the plain kind for training and one hybrid for serving. The time is GPU kernel time. VLSR used its calibrated A100 files: the bare preset prices a compiled step and gives a third to a half of these times. The kernel groups were read from the profiler's traces of the same runs, which are not in this repository.

## Training steps

| Edit | From | To | Part | Measured | VLSR | Error | Counting operations |
|---|---|---|---|---:|---:|---:|---:|
| longer context | qwen3_0p6b, 1 x 2,048 | qwen3_0p6b, 1 x 8,192 | forward | 4.196 | 3.929 | -6.4% | 5.975 |
| longer context | qwen3_0p6b, 1 x 2,048 | qwen3_0p6b, 1 x 8,192 | backward | 4.374 | 4.220 | -3.5% | 5.975 |
| longer context | llama3_2_1b, 1 x 2,048 | llama3_2_1b, 1 x 4,096 | forward | 1.858 | 1.867 | +0.5% | 2.103 |
| longer context | llama3_2_1b, 1 x 2,048 | llama3_2_1b, 1 x 4,096 | backward | 1.890 | 1.929 | +2.1% | 2.103 |
| batch 1 to 2 | llama3_2_1b, 1 x 4,096 | llama3_2_1b, 2 x 4,096 | forward | 1.857 | 1.827 | -1.6% | 2.000 |
| batch 1 to 2 | llama3_2_1b, 1 x 4,096 | llama3_2_1b, 2 x 4,096 | backward | 1.841 | 1.829 | -0.6% | 2.000 |
| the same tokens in one sequence, not two | qwen3_0p6b, 2 x 4,096 | qwen3_0p6b, 1 x 8,192 | forward | 1.134 | 1.132 | -0.2% | 1.283 |
| the same tokens in one sequence, not two | qwen3_0p6b, 2 x 4,096 | qwen3_0p6b, 1 x 8,192 | backward | 1.161 | 1.168 | +0.6% | 1.283 |
| another model | qwen3_0p6b, 1 x 2,048 | llama3_2_1b, 1 x 2,048 | forward | 1.021 | 0.983 | -3.7% | 1.826 |
| another model | qwen3_0p6b, 1 x 2,048 | llama3_2_1b, 1 x 2,048 | backward | 0.998 | 0.959 | -3.9% | 1.826 |
| another model | qwen3_0p6b, 2 x 4,096 | llama3_2_1b, 2 x 4,096 | forward | 0.952 | 0.966 | +1.5% | 1.649 |
| another model | qwen3_0p6b, 2 x 4,096 | llama3_2_1b, 2 x 4,096 | backward | 0.921 | 0.936 | +1.6% | 1.649 |
| AdamW to Muon | qwen3_0p6b, 1 x 2,048 | the same | whole step | 1.726 | 1.630 | -5.6% |  |
| AdamW to Muon | qwen3_0p6b, 1 x 8,192 | the same | whole step | 1.183 | 1.161 | -1.8% |  |
| AdamW to Muon | qwen3_0p6b, 2 x 4,096 | the same | whole step | 1.209 | 1.186 | -1.9% |  |
| AdamW to Muon | llama3_2_1b, 1 x 2,048 | the same | whole step | 2.712 | 2.531 | -6.7% |  |
| AdamW to Muon | llama3_2_1b, 1 x 4,096 | the same | whole step | 1.974 | 1.859 | -5.9% |  |
| AdamW to Muon | llama3_2_1b, 2 x 4,096 | the same | whole step | 1.547 | 1.487 | -3.9% |  |

VLSR: median 2.0%, worst 7.2%, 18 changes.

## Serving, held out

Qwen3.5-2B under vLLM, users and tokens of context.

| Edit | From | To | Part | Measured | VLSR | Error | Counting operations |
|---|---|---|---|---:|---:|---:|---:|
| longer context | 8 users, 8,192 | 8 users, 16,384 | decode step | 1.106 | 1.107 | +0.1% |  |
| larger batch | 8 users, 8,192 | 32 users, 8,192 | decode step | 1.487 | 1.481 | -0.4% |  |
| larger batch | 8 users, 8,192 | 128 users, 8,192 | decode step | 3.667 | 3.343 | -8.8% |  |
| larger batch | 8 users, 16,384 | 32 users, 16,384 | decode step | 1.723 | 1.730 | +0.4% |  |
| larger batch | 8 users, 16,384 | 128 users, 16,384 | decode step | 5.060 | 4.590 | -9.3% |  |
| longer context | 32 users, 8,192 | 32 users, 16,384 | decode step | 1.282 | 1.294 | +0.9% |  |
| larger batch | 32 users, 8,192 | 128 users, 8,192 | decode step | 2.466 | 2.258 | -8.4% |  |
| larger batch | 32 users, 16,384 | 128 users, 16,384 | decode step | 2.937 | 2.653 | -9.6% |  |
| longer context | 128 users, 8,192 | 128 users, 16,384 | decode step | 1.527 | 1.520 | -0.4% |  |

VLSR: median 0.9%, worst 10.7%, 9 changes.

## Serving, the first attempt

| Edit | From | To | Part | Measured | VLSR | Error | Counting operations |
|---|---|---|---|---:|---:|---:|---:|
| longer context | 1 users, 4,096 | 1 users, 32,768 | decode step | 1.063 | 1.084 | +2.0% |  |
| larger batch | 1 users, 4,096 | 4 users, 4,096 | decode step | 1.038 | 1.280 | +23.3% |  |
| larger batch | 1 users, 4,096 | 16 users, 4,096 | decode step | 1.273 | 1.824 | +43.3% |  |
| larger batch | 1 users, 4,096 | 64 users, 4,096 | decode step | 2.035 | 3.979 | +95.5% |  |
| larger batch | 1 users, 32,768 | 4 users, 32,768 | decode step | 1.193 | 1.467 | +23.0% |  |
| larger batch | 1 users, 32,768 | 16 users, 32,768 | decode step | 2.010 | 2.833 | +40.9% |  |
| larger batch | 1 users, 32,768 | 64 users, 32,768 | decode step | 5.324 | 8.274 | +55.4% |  |
| longer context | 4 users, 4,096 | 4 users, 32,768 | decode step | 1.222 | 1.242 | +1.7% |  |
| larger batch | 4 users, 4,096 | 16 users, 4,096 | decode step | 1.226 | 1.425 | +16.2% |  |
| larger batch | 4 users, 4,096 | 64 users, 4,096 | decode step | 1.961 | 3.108 | +58.5% |  |
| larger batch | 4 users, 32,768 | 16 users, 32,768 | decode step | 1.685 | 1.931 | +14.6% |  |
| larger batch | 4 users, 32,768 | 64 users, 32,768 | decode step | 4.465 | 5.640 | +26.3% |  |
| longer context | 16 users, 4,096 | 16 users, 32,768 | decode step | 1.679 | 1.684 | +0.3% |  |
| larger batch | 16 users, 4,096 | 64 users, 4,096 | decode step | 1.599 | 2.182 | +36.5% |  |
| larger batch | 16 users, 32,768 | 64 users, 32,768 | decode step | 2.649 | 2.921 | +10.3% |  |
| longer context | 64 users, 4,096 | 64 users, 32,768 | decode step | 2.782 | 2.255 | -19.0% |  |

VLSR: median 23.4%, worst 95.5%, 16 changes.
