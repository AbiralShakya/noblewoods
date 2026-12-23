# One step on many chips

`split` turns a step into the step of its busiest chip under tensor, expert, pipeline or context parallelism. A context split takes a schedule: who holds which tokens, who computes which pairs, what is sent over which wire,
and what runs at the same time. The schedule is checked, then priced. Predictions, committed first: [ideas_parallel.md](../predictions/ideas_parallel.md).
Code: `vlsr/ideas/schedule.py`, `vlsr/ideas/parallel.py`, `vlsr/ideas/library/parallel_*.py`. Tests: `tests/test_ideas_parallel.py`.

| Check | Blind | Result |
|---|---|---|
| Sliding-window attention on 32 to 128 H100s, 162 speeds of eight programs | yes | median error -0% to +13% for the six programs that fetch once, trade heads, or are MagiAttention; **+24% and +37%** for two |
| The same, peak memory, 162 points | yes | medians **7% to 73% too low** |
| Roofline of the same article, 15 points | no | 9 equal, 3 lower by 0.8 to 12.5%, 3 higher by 6%, each explained by a count |
| Llama 3 405B, first token of 128,000 tokens, 8 to 32 H100s | no | speedups 1.99, 1.41, 3.91, 1.77 against 2.00, 1.40, 3.84, 2.12; times 6 to 23% too short |
| Striped over contiguous ring, training, 8 A100s, 15 points | no | 9 to 31% too high; 4 to 10% with the program's own masking tiles |
| One rank against the builder's cached prefill | no | every operation's FLOPs, shape and bytes equal |
| Schedules over two H100 nodes, engine against hand count | no | every transfer's time equal |

## Blind: sliding-window attention over 32 to 128 GPUs

Source: [learningmachine.ai](https://learningmachine.ai/blog/cross-node-context-parallelism/), 22 December 2026, Figures 9, 11 and 13. 8,192 tokens a GPU, 8 key-value heads of 128, 16 to 64 query heads, windows of 8k to 32k. One number is the FLOPs of
a forward and a backward call over their time. The article was read to the end of its setup section, the predictions were committed, then the results were read. Two sentences in the part read first bear on the answer; the predictions page quotes them.

```bash
python repro/ideas_parallel.py score --all      # every point
```

| Program | Schedule | Points | Median | Least | Most |
|---|---|---:|---:|---:|---:|
| DeepSpeed, Ulysses | all-to-all | 9 | -0% | -3% | +6% |
| Transformer Engine, Ulysses | all-to-all | 9 | +1% | -0% | +8% |
| TorchTitan, Ulysses | all-to-all | 9 | +3% | -2% | +15% |
| TorchTitan, all-gather | all-gather, kept for the backward pass | 27 | +7% | +4% | +16% |
| Direct fetch (Figure 9) | point-to-point | 18 | +9% | +4% | +33% |
| MagiAttention | point-to-point or Long | 27 | +12% | +2% | +27% |
| The article's hybrid (Figure 9) | Short to one block, then Long | 18 | +17% | +9% | +79%, a point the article marks as unstable; the next largest is +24% |
| The article's hybrid | Short to one block, then Long | 27 | +13% | +5% | +20% |
| Transformer Engine, all-gather | all-gather, fetched twice | 27 | **+24%** | +12% | +38% |
| LM-engine, ring | ring beside attention | 27 | **+37%** | +31% | +54% |

Of two programs measured more than 30% apart the faster was predicted faster in 105 of 105 pairs, 10 to 30% apart in 58 of 82, closer in 39 of 56.

Against the simplest predictor: the best single number for all 162 points of Figure 13, chosen after seeing them, has a median absolute error of 16%; these predictions have 13%, and 6% once one common factor is taken out. So most of the
error is a shared optimism of about 13%, and what the schedules add is the differences between programs: 62 of 162 points are within 10%, 114 within 20%, and the correlation of the logarithms is 0.97.

**What is in these numbers.** Attention's achieved rate (FlashAttention-3's published H100 speeds, arXiv:2407.08608), NCCL's published bandwidth inside a node, 49 GB/s a card (perftest), 20 us a phase (a guess), and the overlap each schedule states.
**What is not.** NCCL between nodes: chunks, channels, tuning. The host. Copies into one buffer. Anything a rank could start before the slowest rank ends its phase.
The two inputs without a good source hardly matter: from 0 to 100 us a phase the hybrid's median error goes from +14% to +7%, from 49 to 40 GB/s a card from +13% to +11% (`repro/ideas_parallel.py inputs`).

### Misses

- **LM-engine, +37%.** I let the ring send beside its attention. With the two in turn the error is +18% on 64 GPUs. What is left is 0.4 to 0.7 ms for each round and 16 heads, which is how merging partial outputs would grow. That is a reading, not a proof.
- **Transformer Engine's all-gather, +24%.** It takes 6 to 8 ms longer than predicted at every head count and window on 64 GPUs. A cost that ignores both is not attention. It goes with the gathered bytes, and its memory is twice TorchTitan's.
- **The hybrid leads at 16k: wrong.** Predicted 3 to 11% ahead of the direct fetch at 32 GPUs, measured 1 to 2% behind. The direct fetch came out 4% too fast there and the hybrid 8 to 17%. I do not know why the hybrid loses more.
- **From 32k to 64k the direct fetch slows by 6 to 7%** and the hybrid by up to 5%, at every head count but one. The attention rate used here stops at 16,384 keys and stays flat.
- **Memory.** The schedule counts what must be held. The hybrid's measured peak grows by 5.2 copies of the window's keys, not 2: a joined copy, its gradient and 32-bit sums would make 5. Use `memory()` as a floor.

### Its roofline, from the schedules

FLOPs for each effective byte through the busiest card, 64 GPUs, 64 query heads. All agree with the article within 0.02% except:

| Point | Here | Article | Why |
|---|---:|---:|---|
| Long, 128k | 294,914 | 277,564 | 2 of 16 blocks arrive on the reader's own rail, so 14 cross its link |
| Short, 32k and 128k | 265,844 and 287,065 | 251,658 and 270,600 | one piece in eight arrives on the reader's own rail, and transfers inside the node run beside the rails |
| All-to-all, 8k, 32k, 128k | 4,645, 18,140, 65,536 | 4,681, 18,725, 74,898 | a rank computes the whole sequence, whose first tokens see less than a window. My own hand count missed this too |

## Where each method wins

`python repro/ideas_parallel.py where`. TFLOP/s a GPU, forward and backward, 64 GPUs, 16 query heads, unless the row says otherwise. The ring runs without overlap.

| | ring | all-gather | point-to-point | Short | Long |
|---|---:|---:|---:|---:|---:|
| window 2k | 153 | 43 | 369 | **412** | 188 |
| 8k | 346 | 141 | 404 | **484** | 386 |
| 16k | 349 | 226 | 407 | **503** | 453 |
| 64k | 351 | 415 | 408 | 519 | 522 |
| 256k | 352 | 525 | 408 | 523 | 523 |
| whole sequence | 366 | **549** | 423 | 529 | 526 |
| 16k, cards of 12 GB/s | 165 | 85 | 218 | **445** | 305 |
| 16k, cards of 196 GB/s | 484 | 226 | 519 | 503 | 515 |
| 16k, 32k tokens a GPU | 437 | 227 | 521 | **552** | 466 |

Differences under about 10% are smaller than the errors above and should be read as ties.

**A change of rank the article did not test: Long takes over too early.** It uses Short up to one block and Long beyond. On the wires, for a window of `u` blocks (`u` up to 7, eight GPUs a node) and a link `r` times as fast as a card,

$$\text{Short: } \frac{7}{8r} + \max\Big(\frac u8, \frac ur\Big) + \frac{7u}{8r}, \qquad \text{Long: } 1 + \frac ur \qquad\Rightarrow\qquad \text{Short is faster while } u < \frac{8r}{7} - 1 .$$

With `r` of 7.5 to 9, as here, that is every window shorter than a node: at 16k Short is predicted 11% ahead with 16 query heads and 3% with 64. With cards twice as fast (`r` = 3.7) it is 3 blocks. The article's own Figure 8 has Short ahead at 32k, and
its hybrid slows from 412 to 387 TFLOP/s between 8k and 16k, where it changes to Long. Not measured: Short at 16k.

**Heads inside a node, windows between nodes** (`library/parallel_heads_in_node.py`), which the article names as future work: 524 TFLOP/s against Short's 512 at 32k and 16 heads, 503 each at 16k, and behind Short at 8k (464 against 484). A tie within our error.

## Through the engine

Qwen3 0.6B, forward, bf16, four A100s joined pairwise (`examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml`, whose collective times were measured). Modelled, ms:

| | 4,096 tokens | 32,768 tokens | attention at 32,768 |
|---|---:|---:|---:|
| one chip | 33.1 | 923 | 753 |
| tensor | 14.9 | 272 | 188 |
| all-gather, tokens in order | 13.6 | 392 | 329 |
| ring, in order | 11.7 | 377 | 329 |
| ring, striped | 10.8 | 236 | 189 |
| all-to-all over heads | 11.4 | 245 | 188 |
| pipeline, between two results | 12.4 | 264 | 188 |

Reproduce with `python repro/ideas_parallel_known.py splits`. In order, the last rank's attention is 1.7497 times a balanced rank's; by hand `2 - 1/P` = 1.75. By hand for the all-gather I had 12 to 13 ms at 4,096 tokens.

`python repro/ideas_parallel_known.py llama405b`: **Llama 3 405B** (arXiv:2411.01783, table of TP and CP configurations), 128,000 tokens, on H100s set to the paper's 800 TFLOP/s and 2.4 TB/s, FP8 products, its own mirrored sharding:

| GPUs | Split | Measured | Here | Error | Speedup, measured | Here |
|---:|---|---:|---:|---:|---:|---:|
| 8 | tensor 8 | 42.0 s | 33.1 | -21% | | |
| 16 | tensor 8, context 2 | 21.0 | 16.6 | -21% | 2.00 | 1.99 |
| 16 | tensor 16 | 29.9 | 23.5 | -22% | 1.40 | 1.41 |
| 32 | tensor 8, context 4 | 11.0 | 8.5 | -23% | 3.84 | 3.91 |
| 32 | tensor 32 | 19.8 | 18.7 | -6% | 2.12 | 1.77 |

The same share is missing everywhere but at tensor 32, where the network is too slow here: 8.1 s, more than at 16. An all-reduce goes through each node, then between nodes, then back, one after another.

`python repro/ideas_parallel_known.py striped --all`: **Striped Attention** (arXiv:2311.09431, appendix, 2 x 4 mesh), speedup over the ring in order:

| Tokens | 1B: measured, here, with tiles | 3B | 7B |
|---:|---|---|---|
| 16,384 | 0.95, 1.24, 0.98 | 0.94, 1.22, 0.98 | 0.94, 1.17, 0.99 |
| 65,536 | 1.22, 1.54, 1.34 | 1.23, 1.52, 1.33 | 1.23, 1.46, 1.30 |
| 262,144 | 1.41, 1.60, 1.53 | 1.45, 1.59, 1.51 | 1.43, 1.60, 1.53 |

The engine skips every hidden pair. That program skips a tile of 2,048 queries by 4,096 keys only when all of it is hidden, which removes the gain on short sequences. The tile size is the paper's; I added the column after seeing the misses.

## Write your own schedule

A schedule is a function of an `Attention` (tokens, heads, kv_heads, head_dim, window) and a `Cluster` (nodes, per_node, link, nic) that returns a `Schedule`.

```python
from vlsr.ideas import Idea, compare
from vlsr.ideas.parallel import split
from vlsr.ideas.schedule import Attend, Cluster, Phase, Schedule, Send, Wire

def neighbours(layer, machine):                        # every rank fetches all earlier shards, straight from their owners
    P, n = machine.chips, layer.tokens // machine.chips
    own = [range(r * n, (r + 1) * n) for r in range(P)]
    fetch = Phase("fetch", [Send(a, r, "kv", own[a]) for r in range(P) for a in range(r)])
    attend = Phase("attend", work=[Attend(r, own[r], range(0, (r + 1) * n)) for r in range(P)])
    return Schedule("neighbours", layer, own, [fetch, attend])

compare(Idea("4 chips", step=lambda s: split(s, context=4, how=neighbours)), "qwen3_0p6b", "examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml", phase="train_fwd", context=8192)
```

1. **Owners.** One set of tokens a rank: a `range`, with a step if you like, or a tuple of ranges. Queries, keys, values and outputs of those tokens live there.
2. **Phases** run one after another. Sends and work in one phase run at the same time, so work can only read what arrived in an earlier phase. A phase with `stream=True` may pass on what is still arriving.
3. **`Send(src, dst, tensor, tokens, heads=None, over=None)`.** `"q"` and `"kv"` are copies. `"out"` is a sum: sending it moves the sender's part and adds it to the receiver's. `over="rail"` insists on one rail and fails if the two chips are on different ones.
4. **`Attend(rank, queries, keys, heads=None)`** computes every visible pair of the two sets in one call. The mask is the layer's.
5. **`check()`** raises when a pair is missing or repeated, a key has not arrived, something arrives twice, a sender does not hold what it sends, or a part of an output never reaches its owner. `split` calls it.
6. **`backward()`** is derived: copies return as sums. `cost(cluster, rate)`, `intensity(cluster)`, `memory()`, `unread()` and `crossings(cluster)` answer without the engine. `apart()` is the same schedule without overlap.
7. **In the engine**, each rank must own the same number of tokens. For several nodes give `split` a `machine=Cluster(...)` and the chip `parallel.networked(spec, nodes, ...)`.

`library/parallel_mirrored.py` owns tokens as pairs of chunks. `library/parallel_travelling_queries.py` (queries move, keys stay) was written from this section alone, as a test of it, though by the author of the section. It found two mistakes
in the translation to the engine, results that overwrote each other, which the tests now look for.

To change one transfer and not the whole layer, use `communicate(step, after, kind, size, chips, sends=, into=, beside=)`.

## What an expert would object to

1. **"The attention rate is somebody's best benchmark, and yours is a sliding window, not a causal mask."** Yes. It is read at the mean number of keys a query sees. The all-to-all rows test it best: at a window of 32k attention is 73 to 80% of their predicted time and the nine
   points are within 3%. No causal or sliding backward speed is published; the unmasked one is used.
2. **"Phases in lock-step are not how NCCL runs."** They bound the time from above for a given rate: a rank that has its keys waits here for the slowest wire. Every median is still too fast or even, so what is missing is larger than what this adds.
3. **"One rank is not a machine."** `split` prices the rank with the most attention, and charges each phase its busiest wire even if that wire is another rank's. Priced one by one on four A100s, the chosen rank was the slowest for four schedules (114 against 90, 67 and 43 ms for the
   all-gather in order).
4. **"The checker proves your schedule, not the program's."** Right. The mapping from programs to schedules is a claim, written down before scoring, and it was wrong about LM-engine's overlap.
5. **"Overlap is free here."** A transfer beside a kernel shares the memory port, and a step is never shorter than what the port must move, but the kernel is not slowed while both run. In the 32,768-token ring a transfer needs the port for 10 of the 3,361 us its round lasts. Under a kernel limited by memory this would be too kind.

## Not modelled, or wrong

- Context splits of recurrent, sparse-indexed or convolutional layers, decode, and pipelines of context ranks: refused with a reason.
- `pipeline` gives the time between two results. Filling and draining are in `vlsr rack`.
- Expert splits assume uniform routing, as the builder does.
- Copying fetched keys next to a rank's own is charged as memory traffic of the transfer, not as a kernel.
- A training step keeps every activation (a known limit): the Striped Attention steps were priced with more memory than an A100 has.
- Energy of transfers is reported only where the chip file states it. The A100 board used above does not.
- Changed in the engine: one option, off unless a step asks, that lets a transfer share a memory port with a kernel; and `compare()` skips replays of asserted inputs (40.6 s to 2.9 s for a forward step on the A100). Whole reports of four chips are the same to the last bit as
  before.
