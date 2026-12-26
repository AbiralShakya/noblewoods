# Why `vlsr layer --time` priced plain attention at half its time

Three causes account for 103 of the 210 us that were missing at 4,096 tokens, and 107 us stay without one. All three were faults of ours: the cache, a launch time and the softmax. 26 December 2026.

The prediction and the miss are on [their own page](../predictions/layer_ssm_bench.md): 0.23 ms said, 0.44 measured, one head of 256, no mask, 4,096 tokens, eager PyTorch 2.14, BF16, on an A100 of 40 GB. Everything below was worked out after the
measurement was known. No number was fitted to it: each comes from the source named beside it.

| At 4,096 tokens | us | From |
|---|---:|---|
| As predicted | 233 | |
| The softmax reads its scores from memory | +27 | We let a 34 MB matrix wait in the 40 MB cache. `workloads/eager.py` had already found that PyTorch's values do not stay there, and this command did not use that |
| A product takes 21 us to launch, not 7.7 | +41 | Our file's 7.7 us was fitted on products 12,288 wide, where a launch is a few percent. LLMCompass's same file times products 64, 128 and 256 wide at 30 to 36 us, and no fit had used them |
| The softmax loads, computes and stores in turn, and takes each exponential twice | +35 | PyTorch's own kernel, `SoftMax.cu` at v2.14.0. We had one exponential, and arithmetic hidden behind the loads |
| **As priced now** | **336** | |
| Not explained | 107 | |
| **Measured** | **443** | |

What was asked about and is not the cause:

- **The 40 GB card's memory**, 1,555 GB/s for 2,039, was in the prediction. It is worth 26 us.
- **Data type:** BF16 in both, and FP16 would run at the same rates. **Mask:** none, and we counted the whole matrix. **Eager or compiled:** eager in both, a kernel for each call.
- **Warm-up:** ten runs before, a hundred timed. The fastest and the median are 1% apart at 4,096 tokens.

## The softmax, against measurements it was not made from

LLMCompass's A100 timings, less the 13 us that their smallest one takes, against the kernel as counted now.

| Rows x length | Measured, us | Counted, us |
|---|---:|---:|
| 4,096 x 1,024 | 14 | 12 |
| 4,096 x 2,048 | 37 | 26 |
| 4,096 x 4,096 | 69 | 80 |
| 4,096 x 8,192 | 142 | 156 |
| 4,096 x 16,384 | 264 | 309 |

## What is left is in the products

The 107 us would close if the two products with the matrix of scores took 2.2 times as long as we say. Another A100 benchmark of attention written out this way
([fxmarty/efficient-attention-benchmark](https://github.com/fxmarty/efficient-attention-benchmark), 135 points, FP16, 80 GB) shows the same: where launches decide we are at 1.18 of the measured time, and then the wider the head, the more is missing.

| Points | Priced over measured, median | Range |
|---|---:|---|
| Under 0.2 ms, all launches | 1.18 | 0.73 to 1.30 |
| Heads 32 wide | 0.85 | 0.74 to 0.97 |
| Heads 64 wide | 0.78 | 0.52 to 0.86 |
| Heads 128 wide | 0.65 | 0.54 to 0.78 |

A likely part is that a product with a narrow inner side and a large result stores the result after its loop, not during it. LLMCompass's product of queries and keys (192 of 2,048 x 128 x 2,048) took 1,881 us: 2,024 if loop, conversion and store are
added up, 1,187 as we price it. Here that would be 35 of the 107 us. One measurement is not enough to change the model, so it is not in.

## What changed

`vlsr layer --time` only. No chip file and no other command moved. The same 36 points, priced again:

| | Predicted | Now |
|---|---|---|
| Attention | x 1.79 at the median, x 1.99 at worst, too fast | x 1.17, x 1.32 |
| Recurrence, a Python loop | x 1.12, x 1.18, too fast | x 1.21, x 1.31, too slow |
| The same in four loops | x 1.01, x 1.33 | x 1.24, x 1.34, too slow |

**The loops got worse.** Their first score was partly luck: products launched too fast and element-wise calls too slow, and the two cancelled. The loops themselves give 20 us for a product and 12.5 for another call on that machine, against 21 and
16.9 in our file. A launch is the work of the host's processor, so it differs from one machine to the next.

`python repro/layer_blind/score.py` and `python repro/layer_blind/written_out_attention.py` print the tables.
