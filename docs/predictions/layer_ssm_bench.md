# A layer nobody here has modelled: prediction (26 December 2026)

Written and committed before the results file was opened. Predictions: `repro/layer_blind/predictions.json`, from `repro/layer_blind/ssm_bench.py`.

**The measurement.** github.com/Continum-Computing/ssm-bench, commit 90a333d, `profiling/results/a100-modal-2026-10-10/benchmark_results.json`, field `latency_stats.median_ms`: 36 points on one
A100-SXM4-40GB, eager PyTorch 2.14.1, BF16, batch 1, width 256, 512 to 4,096 tokens, state 64, 128 and 256, timed with CUDA events around the whole call. Three layers: a selective state-space recurrence with a
dense state matrix in a Python loop over tokens, the same as four loops, and one-head softmax attention without a mask. The attention does not depend on the state size, so its 12 points are 4 with three repeats.

**What I had seen.** The code, and the settings in `metadata.json` with every decimal number hidden. One sentence of prose came through: the recurrence is "1000-1500x slower" than the attention and limited by
kernel launches. So the size of that ratio is not blind. No time was seen, and nothing was changed after reading it.

**How the numbers come out.** `--eager`: each call is a kernel. The A100 file for eager PyTorch, with 1,555 GB/s of memory for the 40 GB part (datasheet). The launch times are the file's own, 7.7 us for a product and
16.9 us for an element-wise call, fitted on LLMCompass's timings of single PyTorch calls.

| Layer | 512 tokens | 1,024 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|
| Attention, ms | 0.086 | 0.086 | 0.10 | 0.23 |
| Recurrence, ms, any state | 76 | 153 | 305 | 611 |
| Four loops, ms, any state | 111 | 222 | 444 | 888 |

By hand: a token of the recurrence is 4 products and 7 element-wise calls, 4 x 7.7 + 7 x 16.9 = 149 us, and 512 of them are 76 ms. Its arithmetic and bytes do not matter at these sizes. Attention at 4,096 tokens
makes a 34 MB matrix of scores and passes over it four times, about 170 MB at 1.4 TB/s, plus the products.

**Expected misses.** The launch times were fitted on calls timed one by one, so back to back they are probably too long: the loops should come out too slow, by up to two times. Python's own time for indexing is not
counted and pulls the other way. Attention at 512 and 1,024 tokens is all launches and has the same weakness. I trust the order, that the loops grow in proportion to tokens, and that the state size does not matter.

## What was measured (opened after the commit above)

`python repro/layer_blind/score.py` prints all 36 points.

| Layer | Points | Off at the median | Worst | |
|---|---:|---:|---:|---|
| Recurrence, a Python loop | 12 | x 1.12 | x 1.18 | too fast on every point |
| The same in four loops | 12 | x 1.01 | x 1.33 | 147.8 ms at 512 tokens, state 256, where the other two states took 105 and 112 |
| **Attention, one head, no mask** | 12 | **x 1.79** | **x 1.99** | too fast on every point: 0.44 ms measured at 4,096 tokens, 0.23 predicted |

- The loops are a test of two launch times and of the count of calls, 11 and 15 a token, and of nothing else. I expected them too slow, by up to two times; they were not.
- The attention is wrong, and I did not know why. ([Later](../results/layer_attention_miss.md): half of what was missing is found.) Launches cannot explain it: the engine lets them overlap with the work, and added in full they would still give only 0.31 ms at 4,096 tokens. Nothing was changed after seeing this.
- So for a layer whose time is in its kernels, the only one here that is, this command was off by almost two times.
- `--eager` in the text above is `vlsr layer --time` since: the command counts, and times only when asked.
