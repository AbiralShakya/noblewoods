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

## The blind figures, predicted before reading them

Run with `python repro/ideas_parallel.py predict`; every point is in [ideas_parallel_blind.json](ideas_parallel_blind.json). TFLOP/s a GPU, forward FLOPs `4 h d n W`, backward 2.5 times that. The time is the communication plus the attention;
only the ring overlaps the two. Of the things a roofline leaves out, this has the achieved attention rate, the published NCCL bandwidth inside a node, the wire rate of a card and a guessed 20 us a phase. It has no NCCL overhead between nodes.

**Which schedule stands for which program.** Theirs: Short up to a window of one block, Long above. LM-engine: the ring, fetching again in the backward pass. TorchTitan: all-gather, reusing. Transformer Engine: all-gather, fetching again, and
all-to-all. DeepSpeed: all-to-all. MagiAttention: point-to-point or Long; I do not model its overlap, so it should beat the row it is compared with.

### Figure 9: 32 GPUs, 8k tokens a GPU, the hybrid against the direct fetch

| window | heads | hybrid forward | direct forward | ratio | hybrid backward | direct backward | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k | 16 | 382 | 321 | 1.19 | 425 | 392 | 1.08 |
| 4k | 16 | 428 | 336 | 1.28 | 473 | 422 | 1.12 |
| 8k | 16 | 457 | 344 | 1.33 | 496 | 434 | 1.14 |
| 16k | 16 | 408 | 346 | 1.18 | 473 | 437 | 1.08 |
| 32k | 16 | 472 | 347 | 1.36 | 505 | 438 | 1.15 |
| 64k | 16 | 517 | 348 | 1.49 | 524 | 438 | 1.20 |
| 2k | 32 | 460 | 413 | 1.11 | 460 | 440 | 1.05 |
| 4k | 32 | 500 | 431 | 1.16 | 505 | 474 | 1.06 |
| 8k | 32 | 524 | 442 | 1.19 | 526 | 489 | 1.08 |
| 16k | 32 | 491 | 443 | 1.11 | 513 | 491 | 1.05 |
| 32k | 32 | 534 | 444 | 1.20 | 531 | 492 | 1.08 |
| 64k | 32 | 562 | 445 | 1.26 | 542 | 492 | 1.10 |
| 2k | 64 | 513 | 482 | 1.06 | 480 | 468 | 1.02 |
| 4k | 64 | 546 | 502 | 1.09 | 523 | 506 | 1.03 |
| 8k | 64 | 567 | 514 | 1.10 | 542 | 522 | 1.04 |
| 16k | 64 | 547 | 516 | 1.06 | 536 | 524 | 1.02 |
| 32k | 64 | 572 | 516 | 1.11 | 546 | 524 | 1.04 |
| 64k | 64 | 588 | 517 | 1.14 | 551 | 524 | 1.05 |

### Figure 13: every method, forward / backward

Backward is the reusing one, except for the ring and in the last column. `-`: heads do not divide over the GPUs.

| GPUs | window | heads | hybrid | ring | all-gather | all-to-all | direct | all-gather, fetched again, backward |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 8k | 16 | 457 / 496 | 473 / 424 | 158 / 272 | - | 344 / 434 | 180 |
| 32 | 8k | 32 | 524 / 526 | 602 / 476 | 251 / 366 | 183 / 301 | 442 / 489 | 272 |
| 32 | 8k | 64 | 567 / 542 | 602 / 507 | 357 / 442 | 223 / 341 | 514 / 522 | 366 |
| 32 | 16k | 16 | 408 / 473 | 535 / 429 | 251 / 367 | - | 346 / 437 | 272 |
| 32 | 16k | 32 | 491 / 513 | 609 / 482 | 357 / 444 | 280 / 390 | 443 / 491 | 367 |
| 32 | 16k | 64 | 547 / 536 | 609 / 514 | 452 / 495 | 325 / 423 | 516 / 524 | 444 |
| 32 | 32k | 16 | 472 / 505 | 573 / 432 | 357 / 444 | - | 347 / 438 | 367 |
| 32 | 32k | 32 | 534 / 531 | 612 / 486 | 452 / 495 | 380 / 458 | 444 / 492 | 444 |
| 32 | 32k | 64 | 572 / 546 | 612 / 518 | 521 / 526 | 421 / 480 | 516 / 524 | 495 |
| 64 | 8k | 16 | 457 / 496 | 473 / 424 | 91 / 180 | - | 344 / 434 | 107 |
| 64 | 8k | 32 | 524 / 526 | 602 / 476 | 158 / 273 | - | 442 / 489 | 180 |
| 64 | 8k | 64 | 567 / 542 | 602 / 507 | 252 / 366 | 166 / 281 | 514 / 522 | 273 |
| 64 | 16k | 16 | 408 / 473 | 535 / 429 | 158 / 273 | - | 346 / 437 | 180 |
| 64 | 16k | 32 | 491 / 513 | 609 / 482 | 252 / 367 | - | 443 / 491 | 273 |
| 64 | 16k | 64 | 547 / 536 | 609 / 514 | 357 / 444 | 260 / 374 | 516 / 524 | 367 |
| 64 | 32k | 16 | 472 / 505 | 573 / 432 | 252 / 367 | - | 347 / 438 | 273 |
| 64 | 32k | 32 | 534 / 531 | 612 / 486 | 357 / 444 | - | 444 / 492 | 367 |
| 64 | 32k | 64 | 572 / 546 | 612 / 518 | 452 / 496 | 363 / 448 | 516 / 524 | 444 |
| 128 | 8k | 16 | 457 / 496 | 473 / 424 | 49 / 108 | - | 344 / 434 | 60 |
| 128 | 8k | 32 | 524 / 526 | 602 / 476 | 91 / 180 | - | 442 / 489 | 108 |
| 128 | 8k | 64 | 567 / 542 | 602 / 507 | 158 / 273 | - | 514 / 522 | 180 |
| 128 | 16k | 16 | 408 / 473 | 535 / 429 | 91 / 181 | - | 346 / 437 | 108 |
| 128 | 16k | 32 | 491 / 513 | 609 / 482 | 158 / 273 | - | 443 / 491 | 181 |
| 128 | 16k | 64 | 547 / 536 | 609 / 514 | 252 / 368 | - | 516 / 524 | 273 |
| 128 | 32k | 16 | 472 / 505 | 573 / 432 | 158 / 273 | - | 347 / 438 | 181 |
| 128 | 32k | 32 | 534 / 531 | 612 / 486 | 252 / 368 | - | 444 / 492 | 273 |
| 128 | 32k | 64 | 572 / 546 | 612 / 518 | 358 / 444 | - | 516 / 524 | 368 |

### Figure 11: memory

I do not know what its axes are. Fetched keys and values cost 4,096 B a token: a window of 2k, 8k, 16k, 32k and 64k holds 8, 34, 67, 134 and 268 MB a layer beside the 34 MB a GPU owns, whatever the length of the sequence. The ring holds one
block and receives another, 67 MB at any window. All-gather holds 1.04, 2.11 and 4.26 GB for 32, 64 and 128 GPUs. With queries, outputs and gradients, GB a layer, forward / backward, 64 GPUs:

| heads | window | hybrid | all-gather | all-to-all | direct |
|---:|---|---:|---:|---:|---:|
| 16 | 8k | 0.14 / 0.25 | 2.21 / 2.55 | - | 0.13 / 0.23 |
| 16 | 16k | 0.20 / 0.37 | 2.21 / 2.58 | - | 0.17 / 0.30 |
| 16 | 32k | 0.27 / 0.50 | 2.21 / 2.65 | - | 0.23 / 0.44 |
| 32 | 8k | 0.21 / 0.35 | 2.28 / 2.65 | - | 0.20 / 0.34 |
| 32 | 16k | 0.27 / 0.47 | 2.28 / 2.68 | - | 0.23 / 0.40 |
| 32 | 32k | 0.34 / 0.60 | 2.28 / 2.75 | - | 0.30 / 0.54 |
| 64 | 8k | 0.34 / 0.55 | 2.42 / 2.85 | 0.83 / 1.26 | 0.34 / 0.54 |
| 64 | 16k | 0.40 / 0.67 | 2.42 / 2.89 | 0.83 / 1.26 | 0.37 / 0.60 |
| 64 | 32k | 0.47 / 0.81 | 2.42 / 2.95 | 0.83 / 1.26 | 0.44 / 0.74 |

### Where I expect to be wrong

- **The ring, too fast.** It overlaps perfectly here and merges its partial outputs for nothing. Each merge moves the outputs through memory, a few percent a round, and each round is a smaller kernel. The summary already says the authors beat it.
- **All-gather and all-to-all, too fast, more so on 128 GPUs.** 49 GB/s is what a card does alone. NCCL's all-to-all between many nodes gets less.
- **16 query heads, too fast for every method.** Calls last 1 to 2 ms, so 20 us a phase and whatever the host adds matter most there.
- **The hybrid within 15%**, forward, at 64 heads. Backward I trust less: no causal backward rate is published.
- **Order of the methods, 64 GPUs and 64 heads, forward**: hybrid, direct fetch, all-gather, all-to-all, at every window. The hybrid leads the direct fetch at every window from 2k to 64k, by 1.06 to 1.49, least at
  16k (1.06 to 1.18), where Long has just taken over and moves whole blocks.
- If the direct fetch wins anywhere, the cause is overlap or start-up time, which this model gives to neither.

## A design the article names and nobody has timed: predicted by hand before it was written down as a schedule

Written after the blind figures were scored. The article suggests, as future work, trading tokens for heads inside a node and fetching only the window between nodes. Inside a node, GPU `p` takes 1/8 of the heads for all
the node's tokens. The keys it then lacks are those of the same heads, held by GPU `p` of the node before: every fetch is on a rail, and each card carries 1/8 of the window.

For `u = W/n` blocks, `q`, `kv` and `out` bytes a token, a link of 351 GB/s and a card of 49 GB/s, forward:

$$t = \underbrace{\tfrac78\,n\,\frac{q + kv}{351}}_{\text{to heads}} + \underbrace{\frac{u}{8}\cdot\frac{n\,kv}{49}}_{\text{rails}} + \underbrace{\tfrac78\,n\,\frac{out}{351}}_{\text{to tokens}} + 3 \times 20\ \mu s.$$

The link's part does not depend on the window, and the card's part is Short's. So it should win when heads are few and the window long:

| forward, TFLOP/s a GPU | 8k | 16k | 32k | 64k |
|---|---:|---:|---:|---:|
| 16 query heads, this design | 427 | **485** | **521** | **540** |
| 16 query heads, best of the others | 457 (Short) | 485 (Short) | 500 (Short) | 517 (Long) |
| 64 query heads, this design, 32k | | | 570 | |
| 64 query heads, best of the others | | | 582 (Short) | |

It cannot run with more than 8 GPUs a node, or fewer than 8 key-value heads without copies.
