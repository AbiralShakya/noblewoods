# Predictions: one step on many chips

Written 23 December 2026, before any code for `vlsr/ideas/parallel.py` and before any run on more than one chip. The second part, the numbers for the blind test, is added in a later commit, before its
answers are read.

## What was already known when this was written

These cannot be blind tests, and the results page must say so.

- **Striped Attention, arXiv:2311.09431.** All results. The three numbers at 262,144 tokens were given with the task. I then tried to print only the configuration columns of the appendix, the filter was
  wrong, and I saw every speedup in it.
- **Llama 3 405B, arXiv:2411.01783.** Time to first token on 8, 16 and 32 GPUs, given with the task.
- **Sliding-window article** (learningmachine.ai, 22 December 2026). Read up to the end of "Experimental setup", with the page cut there by a script. Its Figure 8 (a roofline) is read, as allowed.
  Two things in that part touch the blind figures. The summary says the authors' method improves on popular frameworks at windows of 8k to 32k and stays competitive with an optimized one. A caveat says that
  with NCCL's defaults the direct fetch pulls ahead of the hybrid at 16k, and that in a stack of four layers it matches or beats the hybrid up to 16k, by up to 12%, and the hybrid leads only at 64k.
  Figures 9, 11 and 13 and the text of "Results" are not read.

## The verbs

A step is split by saying who holds what, who computes what, and what moves when.

**`Schedule`.** A list of phases, one after another. A phase holds sends and attention work that run at the same time. A send is (from, to, tensor, tokens, heads, wire). Three rules are checked, not assumed:

1. a rank sends only what it holds when the phase starts (or, in a phase declared as a stream, what reaches it during the phase);
2. every query meets every key it may see exactly once, and the key is on the rank before the phase that reads it;
3. a rank never receives the same thing twice, and in a backward pass every partial gradient is added into its owner exactly once.

**Price of a phase**: the busiest directed wire, or the attention, whichever is longer,

$$t = \max\Big(\max_{w}\big(\alpha_w + b_w/B_w\big),\; F/R\Big),$$

with `b_w` the bytes on wire `w`, `B_w` its rate, `F` the FLOPs of the busiest rank and `R` the achieved rate of attention, an input with a source. Wires are per GPU and per direction: NVLink out and in, NIC out and in. A send
between nodes that changes position takes an NVLink hop to the GPU on the right rail first.

**`split`.** Tensor, expert and pipeline splits are rebuilt by the model builder for one rank. A context split builds the step at `n = S/P` tokens a rank and replaces each attention by the pairs the schedule gives the slowest rank.

**`communicate`.** One collective or one phase's busiest wire after a named operation, priced over the machine's own links.

## Algebra

`S` tokens, `P` ranks, `n = S/P`, window `W`, head width `d_h`, `h` query heads, `g` key-value heads, 2 bytes a number.

| Split of causal full attention | Pairs of the busiest rank, share of `S(S+1)/2` | Bytes a rank receives, a layer |
|---|---|---|
| contiguous, all-gather or ring | `(2P-1)/P^2` (exactly `[n^2 (P-1) + n(n+1)/2] / [S(S+1)/2]`) | `(P-1) n * 2 g d_h * 2` |
| striped | `(n+1)/(S+1)`, about `1/P` | the same |
| all-to-all over heads | `1/P` | `(P-1)/P * n * (2h + 2g) d_h * 2` when `P` divides `g` |

The all-to-all moves less than the ring when `(h + g)/P < g`. Backward, each method moves the same bytes the other way: a gathered key returns as a gradient. A ring that carries keys forward carries their
gradient sums back; its busiest wire is unchanged.

Contiguous against striped, with attention time `A` (balanced) and other time `O` a rank: `(O + (2 - 1/P) A) / (O + A)`. At most 1.875 for 8 ranks and 1.75 for 4.

## Sliding window: Figure 8, which is known

One block is `n` tokens of keys and values: 8,192 x 2 x 8 x 128 x 2 B = 33.55 MB. `u = W/n`. The attention of a rank is `4 h d_h n W` FLOPs, 65,536 `u` FLOPs for each byte of a block. NVLink is nine times a NIC.
Effective blocks through the busiest NIC, from schedules written out by hand for 64 GPUs on 8 nodes:

| | blocks | 8k | 32k | 128k | the article |
|---|---|---:|---:|---:|---|
| point-to-point | `u` | 65,536 | 65,536 | 65,536 | the same |
| all-gather, rails and NVLink streamed together | 7 | 9,362 | 37,449 | 149,797 | the same |
| all-to-all over heads, there and back | 14 | 4,681 | 18,725 | 74,898 | the same |
| Long | `ceil(u/8) + v/9`, `v` = 1, 4, **14** | 58,982 | 181,484 | **294,912** | 277,564 at 128k |
| Short, own-node sends beside the rails | `u/8 + (7/8 + 7u/8)/9` | 205,156 | **265,843** | **287,063** | 251,658 and 270,600 |

So I expect to agree at 12 of 15 points and to be 6% higher at three. At a window of 16 blocks two of them arrive on the GPU's own rail and never use NVLink, which `u/9` does not subtract. In Short, a block cut in eight keeps one
piece on the reader's own rail, so gathering `u` blocks takes `7u/8`. If my schedules give `u` instead, my reading is wrong, not theirs.

## Inputs for the blind figures, chosen now

| Input | Value | Source |
|---|---|---|
| attention forward, 128-wide heads, H100, bf16 | causal: 292, 423, 521, 579, 602, 616 TFLOP/s at 512 to 16,384 tokens | FlashAttention-3, arXiv:2407.08608, bar labels of the causal 128 figure |
| a window of `W` | read at `2W` causal tokens (the same mean keys a query), flat past 16,384 | my rule |
| attention backward | no mask: 316, 424, 501, 542, 559, 561 TFLOP/s at 512 to 16,384, of 2.5 times the forward FLOPs | the same paper; there is no causal backward figure |
| NVLink, one GPU, one direction | 367 GB/s point to point, 365 all-gather, 351 all-to-all, 360 reduce-scatter | NCCL 2.32.3 published H100 NVL8 peaks, docs/perf in the NCCL repository. The article used 2.32.7 |
| NIC | 49 GB/s | 392 Gb/s by perftest on one 400 Gb/s rail, NCCL issue 2409. NCCL's own overhead is not in it |
| start of a phase | 20 us | my guess: small-message floors of 12 to 23 us are reported inside one H100 node; none found between nodes |

Overlap: none for the fetch-then-attend methods, as the article says of its own. The ring sends beside its attention.
Not modelled: how NCCL cuts messages into chunks and channels, its tuning, kernels that wait for each other on the host, the merging of a ring's partial outputs beyond its memory traffic, jitter over 128 calls.

By hand, forward, 64 query heads, window 8k: attention 2.20 TFLOP at 616 is 3.57 ms. Point-to-point adds 0.70 ms: **515 TFLOP/s**. Short adds 86 + 160 + 60 us: **567**. Long adds 685 + 91 + 40 us: **501**.
All-gather on 64 GPUs adds 7 blocks, 4.8 ms: **263**. With 16 query heads the same transfers weigh four times as much: 347, 460, 322 and 97.

## Other checks, known answers

- Qwen3 0.6B, forward, 4,096 tokens, one A100: 33.1 ms, of which attention 11.8 and the output head 5.5. Four ranks, contiguous all-gather: attention 11.8 x 7/16 = 5.2, the rest 21.3/4 = 5.3, and 28 all-gathers of 16.8 MB:
  about 12 to 13 ms. Striped: 2.95 instead of 5.2.
- Striped over contiguous ring, 8 A100s, 262,144 tokens, 4 ranks of context: I expect 1.6 to 1.7 against 1.41, 1.45 and 1.43 measured, too high because the ideal rule does not see tiles that are half masked, nor JAX's costs.
- 405B on H100, 128,000 tokens: attention `(2 - 1/P)` does not appear, because that code balances its shards. Two nodes of 8 against one: 1.9 to 2.0 times, measured 2.0.
