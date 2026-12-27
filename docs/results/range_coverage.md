# Do the 90% ranges hold 90% of measurements? (Dec 26 2026)

**This page led to a change, made the same evening:** each side of a comparison now has an error of its own that never cancels, and the network row follows the latency. Its size, its test on held-out sets and what it does to our own chips: [comparison_error.md](comparison_error.md). Everything below describes the ranges before it. `score.py` reads today's error file, so four of its figures have moved with the network row: the typical range of the first set is now x 1.17 and of the collectives x 4.38, the first set asks for x1.61 where the page says x1.66, and all 96 GB200 rings are inside. The shares of the changes inside are the same.

**For a change of setup, no: 90% ranges held 10 of 35 held-out speed ratios (29%, 90% interval 16% to 44%). For absolute times they held 124 of 133 (93%, 88% to 96%), leaving out one large set that would drown the rest, but on whole servers at most 48 of 58 (83%). For energy there are 6 points of one GPU and one model.**
Ranges are simulation; measured values are measurements by others or our own A100 runs. Predictions, written first: [range_coverage.md](../predictions/range_coverage.md).

    python repro/range_coverage/score.py            every number here, about 10 s; --points lists each point
    python repro/range_coverage/price.py 4          prices the setups again, about 10 minutes on four cores; price_tpu.py does the TPU passes

**No range of our own 45 nm chips has a measurement behind it.** That covers every table of [fixed_area.md](fixed_area.md), every `nw45` and `nw7` row, and the split called D: its 1.61 over the base, and each "clear", "likely" or "tied". Nothing below can be carried over to them as a percentage.

## Result

No prediction was stored with a 90% range. So each range is today's: the predicted value is the frozen one, and the width comes from today's engine and error file, by the rule of `vlsr compare`. That file was written on 22 December 2026, before the published changes were read.

| Kind | Group | Points | Sources | Typical range, either way | Inside | 90% interval of that share | 90% of errors are under | Widen by |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Speed ratio | published changes 1 | 18 | 5 | x 1.14 | 4 (22%) | 8% to 44% | x 3.57 | none does |
| Speed ratio | published changes 2 | 17 | 11 | x 1.07 | 6 (35%) | 17% to 58% | x 1.68 | 21 |
| Speed ratio | **all published changes** | 35 | 16 | x 1.12 | 10 (29%) | 16% to 44% | x 1.93 | 21 |
| Speed ratio | own changes, serving | 7 | 1 | x 1.02 | 5 (71%) | 34% to 95% | x 1.11 | 5.2 |
| Speed ratio | own changes, training | 12 | 1 | x 1.03 | 9 (75%) | 47% to 93% | x 1.04 | 1.6 |
| Absolute time | decode, held-out run | 6 | 1 | x 1.66 | 6 (100%) | 61% to 100% | x 1.08 | 0.11 |
| Absolute time | training steps | 24 | 1 | x 1.49 | 24 (100%) | 88% to 100% | x 1.15 | 0.37 |
| Absolute time | TPU forward passes | 31 | 2 | x 1.51 | 25 (81%) | 65% to 91% | x 1.68 | 1.1 |
| Absolute time | kernel groups in training | 48 | 1 | x 1.49 | 45 (94%) | 85% to 98% | x 1.35 | 0.75 |
| Absolute time | launch-bound loops | 24 | 1 | x 1.39 | 24 (100%) | 88% to 100% | x 1.18 | 0.5 |
| Absolute time | **all of these** | 133 | 6 | x 1.49 | 124 (93%) | 88% to 96% | x 1.40 | 0.82 |
| Absolute time | collectives, sizes left out of the fit | 165 | 1 | x 2.10 | 165 (100%) | 98% to 100% | x 1.30 | 0.35 |
| Energy | joules of the held-out decode run | 6 | 1 | x 1.76 | 6 (100%) | 61% to 100% | x 1.08 | 0.11 |

"Widen by" multiplies the width of every range, in logs, until 90% of the points are inside; under 1 means the ranges are wider than they need to be. Points of one source are not independent, so the binomial intervals are too narrow.
The 19 changes of our own are not in the headline: they share steps, and the engine was built around that software. The 165 collective times are left out of the headline: one run, one GPU board, and a range of x 2.10 where errors are under x 1.30.

**Whole servers do worse.** Three more held-out sets were not priced for this page. At the widest range a GPU step can have, x 2.32 either way, they give an upper bound: Llama 2 70B on eight A100s or H100s, 7 of 8; one A100 under vLLM of 2026, 22 of 27; busy PCIe A100 servers, 19 of 23. A server has queues and host work, and no error row covers them.

## Why ratios fail and times do not

`vlsr compare` gives both designs the same error where they share a boundary. If both wait on that boundary throughout, the error cancels exactly and the range has almost no width: for 4 of 35 ratios it is under 1% either way. The measurement has software, start-up and tile effects that do not cancel.
Case c09, a 34B model against a 6B one in eager PyTorch: predicted 5.73, range 5.72 to 5.75, measured 1.90. A range near zero stays near zero when it is multiplied, so "widen by 21" is no repair. Ratios need an error that is added, not one that is scaled.

An absolute time carries the whole error of its boundary and x 1.22 for the machine, about x 1.5 to 2.1 either way. That is wide enough for most, and for our own runs it is too wide: 90% of the errors of the training steps are under x 1.15.
The six TPU passes outside are SmolLM2-135M on TPU v4, all measured slower than the range allows. They are small kernels, which the preset gives no start-up time.

## Which points count

| Points | Held out? | Proof |
|---|---|---|
| Published A100 changes, 18 and 17 | yes | Git: predictions 1d32c38 before answers 1873747; ba75c17 before 94a846b |
| Loops over tokens, ssm-bench, 24 | yes | Git: predictions f9e217d before measurements 8f97d59 |
| Decode, held-out run, 6 times | yes | Text: registered in a commit that is not in the public history |
| The same, joules, 6 | left out of the fit, not blind | Text: today's joules, constants from other runs |
| Training steps, 24; kernel groups, 48 | yes, when predicted; the groups later chose the engine's tile rule | Text: registered in commits that are not in the public history |
| TPU v4 and v6e, 31 | yes | Text: no TPU timing was used to set anything |
| A100 collectives, 165 | left out of the fit, same run | `held_out` in the stored data |
| Our own changes, 7 serving and 12 training | the steps, yes; the changes were scored afterwards | [a100_changes.md](a100_changes.md) |
| MLPerf, 8 accelerators | **no**: the machine's x 1.22 comes from them | the error file |
| Matmul, softmax, layer norm, GELU on the A100, 25 | **no**: errors of arrays and lanes come from them | the error file |
| Ring on GB200, 96 | **no**: the network's x 1.5 comes from it | the error file |
| Decode, first run, 8 | **no**: two constants were fitted to it afterwards | the stored data |
| TPU v1, power | **no**: read before ours was worked out | [tpu_v1_power.md](tpu_v1_power.md) |
| [real_memory.md](real_memory.md), 5 rows | dropped: no error row covers a host link or a disk, so there is no range | the error file |

Even the points the errors were sized from are held badly: 5 of 8 accelerators and 21 of 96 ring times (default latency). The ring's x 1.5 was sized with a fitted latency that is an option, not the default. Of TPU v1's power, idle and the total are inside; the work, 12 W measured against 31.7, is outside.

**Ranges that were frozen with a prediction**, none of them called 90%: the request rate and times of a 33B model on an A100, 4 of 9 inside; "too fast by 1.2 to 1.6" on eight accelerators, 5 of 8.

## Proposed change to the engine, made since

All four points are in the engine now ([how, and the test](comparison_error.md)). As they were proposed:

1. **Give each side of every comparison an error of its own that never cancels**, whatever boundaries it shares. Today a machine for sale gets x 1.22, and only when the two chips differ. With the machine's x 1.22 on each side, 28 of 35 published changes would be inside (80%). To hold 90% of the first set it has to be x 1.66; that number, set on the first, then holds 17 of 17 of the second, which is more than 90%, so it may be too wide. Both sets together give x 1.29.
2. The size depends on whose software runs. Our own changes, with the software the engine was built around, need x 1.04.
3. **Our own chips have no measured value for it.** The report should say so and show the verdict at several sizes. With x 1.04 a side a gap must be over 10% for 95 of 100 scenarios to keep the order; with x 1.22, over 59%; both before any other error. D's 61% over the base passes the first easily and sits at the edge of the second; the tall array's 15% passes the first and not the second. These sizes come from GPUs and are not evidence about D.
4. Use the default latency's error for the default latency: the network row should be x 2.4 unless `accuracy.nvlink5_latency` is set. That is the median miss on the same 96 points, so it is a fit and needs a new test.

## Proposed wording, applied since

[wording.patch](../../repro/range_coverage/wording.patch) changes text only: `vlsr compare`'s report, five pages and the script behind one of their tables say "fraction of assumed scenarios that keep the order" where "clear" or a percentage could be read as confidence. `git apply repro/range_coverage/wording.patch`. It touches `vlsr/compare.py`, so stored results may ask to be rebuilt; the 11 tests of `tests/test_compare.py` pass with it.

## Against the prediction

| | Expected | Found |
|---|---:|---:|
| Speed ratio, the published changes | 45%, between 30 and 60; widen by 2 to 4 | **29%** (**outside**); widen by 21: **miss** |
| Absolute time | 85%, between 70 and 95; widen by 1 to 1.5 | 93% without the collectives; widen by 0.82 |
| Energy | 90%, too few points | 6 of 6, too few points |

I did not foresee that shared errors cancel to nothing. 6 of the 25 published changes outside are within 10% of the measurement: there the prediction is good and the range claims too much.

## Limits

- [ERRORS.md](../ERRORS.md) lists more held-out misses that have no range here: wafers, chiplets, Tenstorrent cards and TPU v1's speed, many of them off by 2 or more. The share for absolute times is one for GPUs and TPUs only, and would be lower with them.
- The width is today's and the predicted value is older. Engine fixes since then moved some steps; the published changes over several GPUs are the ones most affected.
- `vlsr compare` compares chips, not setups. Applying its rule to two setups on one chip is our extension. It is the same formula, and the case where nothing is built differently.
- Kernel groups and collectives use the range of a time that waits on one boundary throughout, the narrowest they can have.
- All the ratios are of one kind of GPU, the A100, and all of language models. Only d30 sets two boards against each other, both A100s, and it is inside. The eight accelerators set the error and cannot test it. Four ratios of an H100 over an A100, predicted first ([architecture](../studies/architecture.md)), are off by 1.33 at most; the machines' x 1.22 alone gives x 1.59, so all four are inside. The two energy ratios of the same test are off by 1.6 and 2.0. They are not in the table, because their setups are not stored as commands.
