# How architectures scale from 1 to 72 chips, and beyond a rack

**These are estimates, and they do not support choosing a network.** No rack was measured, and neither of the two inputs that decide the result was measured either:

- **The time of an all-to-all comes from an all-reduce curve.** Nobody we know of has published an all-to-all on this network. We take the published time of an all-reduce and assume an exchange costs the same for its share of the bytes. Every row split by experts rests on that.
- **The power of the switches is scaled from another product**, an InfiniBand switch, by its number of lanes. It could be half as much or one and a half times. Every joule a token with a network in it rests on that.

With one choice of latency the expert split of Qwen4-35B-A3B over 64 chips keeps 57% of the speed, with the other 150%. A result that turns on an assumption we did not measure cannot rank one network over another, or a switch against a torus.
What the page can support is the part inside each chip: which work divides when a model is split, and which does not.

`vlsr/arch_scale.py` adds two opt-ins beside `vlsr rack`, which is unchanged: each chip's own share of the model, simulated, instead of an ideal split;
and collective times published for a GB200 NVL72.

Decode at batch 16 and 4,096 tokens on `nw45_vlsr` (fast mode, 25 C), NVLink-5 class network, in-switch reduction. The chip is not built and
no rack was measured: **every result here is modelled.** Prediction, committed first: [arch_scale.md](../predictions/arch_scale.md).
All tables: [arch_scale_tables.md](arch_scale_tables.md). The prediction was made on an earlier base (its one-chip steps are the same here); every number below is from
this one.

Made again on 26 December 2026 with one engine for every step: no time moved, and energy a token rose by up to 5%, because HBM is now charged for random data. **The all-to-all of every expert row is modelled from
an all-reduce curve, and the switch's power is scaled from another product**; the tables page says how.

Efficiency is tokens per second over N times one chip's. The range is the error of our collectives on held-out A100 runs (measured time is
0.81 to 1.77 times the fit). It does not cover moving those numbers to another chip.

| model | split | `vlsr rack` today | each chip's real work, A100 latency | same, GB200 published latency | J/token: 1 chip, full port, 1/8 port |
|---|---|---:|---:|---:|---:|
| Qwen3-8B, dense | tensor, 16 | 58% | 37% (31 to 39) | 45% (42 to 46) | 0.161, 0.915, 0.390 |
| Qwen3.5-2B, dense hybrid | tensor, 8 | 50% | 36% (28 to 39) | 51% (47 to 52) | 0.031, 0.209, 0.081 |
| Mixtral-8x7B | tensor, 16 | 82% | 69% (62 to 71) | 77% (74 to 77) | 0.387, 1.627, 0.708 |
| Mixtral-8x7B | expert, 8 | 96% | 155% (147 to 158) | 167% (166 to 167) | 0.387, 0.813, 0.332 |
| Qwen4-35B-A3B | tensor, 16 | 59% | 22% (20 to 23) | 25% (24 to 25) | 0.127, 1.821, 0.713 |
| Qwen4, one residual stream | tensor, 16 | 58% | 27% (23 to 28) | 31% (30 to 32) | 0.121, 1.361, 0.529 |
| Qwen4, all attention | tensor, 16 | 63% | 18% (17 to 19) | 20% (20 to 20) | 0.144, 2.661, 1.030 |
| Qwen4-35B-A3B | expert, 64 | 48% | 57% (38 to 65) | 150% (147 to 151) | 0.127, 0.306, 0.104 |

## What is surprising

**1. Splitting Qwen4 over 16 chips stalls on the chip, not the network.** An ideal split would take 1.60 ms; a chip really takes 6.17, and the
network adds 0.27 to 1.10. Two things do not divide:

- Mixing four residual streams: 2.7 ms on every chip, at any chip count. With one stream the chip takes 4.57 ms.
- Attention, because Qwen4 has 2 key-value heads. Past 2 chips each rank reads a whole head: 2.81 ms falls to 1.05 at 8 chips, then 1.02 at 16.
  With attention in every layer this alone is 4.2 ms.

The Gated DeltaNet recurrent state is the opposite. It splits by head almost perfectly (3.62 to 0.24 ms), so for tensor parallelism it scales
better than attention with few key-value heads.

**2. Expert parallelism beats 100%, because a group reads each expert once.** Alone, a chip reads 102 of 256 experts per layer for 128
assignments. In a group of 64 it owns 4 and serves everyone's tokens to them, so HBM traffic falls from 18.3 to 5.9 GB per step. `vlsr rack`
charges the full one-chip step, which is why it says 48%. This is a batching gain, not free speed: one chip at batch 128 reaches 878 tok/s,
and 8 chips at batch 16 reach 822 each. But the 8 chips finish a step in 19.5 ms and the one chip in 146.

**3. The network's latency, not its bandwidth, decides whether 64 chips work, and ours was measured on old software.** Published all-reduce times
on a GB200 NVL72 ([Shen et al.](http://spcl.inf.ethz.ch/Publications/.pdf/shen-low-latency-nccl.pdf), Fig. 11) let us test the fit where we had
only extrapolated:

| 64 KiB ring all-reduce | 2 GPUs | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| ours, fitted on 2 and 4 A100s (us) | 13.8 | 27.4 | 54.5 | 108.6 | 216.7 | 433.1 |
| published, GB200 (us) | 6.0 | 11.6 | 23.3 | 45.0 | 88.7 | 175.5 |
| ratio | 2.29 | 2.37 | 2.34 | 2.41 | 2.44 | 2.47 |

The shape holds to 64 GPUs; the constant is 2.4 times too slow. Our tree is wrong in shape: it grows with log N, while NCCL's tree on this machine
costs the same as its ring. For an all-to-all over 64 chips we extrapolate 353 us; the closest published pattern takes 6. That alone moves
Qwen4 at 64 chips from 57% to 150%.

## When does the network overtake the chip?

With C the one-chip step, r the share every chip repeats, and L collectives of `a0 + a1 (N - 1)` each:

`L (a0 + a1 (N - 1)) = C (r + (1 - r) / N)`, so for small r about `N = sqrt(C / (L a1))`.

In-switch reduction has no a1 term, so N = (1 - r) C / (L a0 - r C), and **if r C is more than L a0 the network never overtakes**.

| | hand formula | model |
|---|---:|---:|
| Qwen3.5-2B, ring, A100 latency | 4.8 | 4.7 |
| Qwen3-8B, ring, A100 latency | 8.2 | 7.9 |
| Qwen3-8B, ring, GB200 latency | 14.6 | 14.3 |
| Qwen4, ring, A100 latency | 12.1 | 12.1 |
| Mixtral, ring, A100 latency | 13.4 | 13.5 |
| Qwen4, expert parallel, A100 latency | 37.7 | 38.0 |
| Qwen4, expert parallel, GB200 latency | above 64 | above 64 |
| every model, in-switch reduction | never, or above its heads | not reached |

r here comes from the largest simulated rank, so this checks the formula's form. With r counted by hand beforehand the answers were 4.2, 6.9, 11.1,
10.0, 12.8 and 37.

## Port, lanes, switches

Qwen4, 64 chips, expert parallel, GB200 latency. Lanes and switches stay powered whether used or not.

| port | switches | lanes busy | step | switches J/token | total J/token |
|---|---:|---:|---:|---:|---:|
| full | 36 | 0.13% | 17.10 ms | 0.225 | 0.306 |
| 1/8 | 5 | 1.06% | +1.7% | 0.032 | 0.104 |
| 1/16 | 3 | 2.07% | +3.6% | 0.019 | 0.092 |

With a small port the 64-chip group uses less energy per token than one chip alone (0.127). Tensor parallelism never does.

## Copper and optics

| lane rate | passive copper reach, light to heavy hosts | past it |
|---|---|---|
| 100 Gb/s | 4.3 to 3.2 m (the 802.3ck objective is 2 m, with heavier hosts) | optics |
| 200 Gb/s | 1.48 to 0.45 m | optics |
| 400 Gb/s, EXTRAPOLATED | 0.2 m to none | optics |

Copper costs 1.3 to 2.2 pJ/bit where it reaches, optics 5.7. For 64 chips at a full port, always on, that is 1.8 kW against 5.3. The switches take
13.4. So optics everywhere adds about 0.06 J/token at a full port and 0.007 at one-eighth: size the port first.

## Beyond one rack

Expert parallelism across 8-chip domains at 64 to 256 chips is 20% to 56% efficient with our per-peer latency carried over the scale-out network,
and about 122% if only the bytes counted. That gap is latency nobody here has measured. Data and pipeline parallelism stay at 100% for
throughput. Neither shortens a user's token, and data parallelism puts the whole model on every chip.

## Training: EXTRAPOLATED

One sequence of 4,096 tokens per chip, 8-chip domains, one 400 Gb/s port per chip, fp32 gradients, ring.

| | 8 chips | 64 | 512 |
|---|---:|---:|---:|
| Qwen3-8B on B300: gradient sync (159 ms of chip work) | 212 ms | 483 ms | 513 ms |
| data parallel efficiency | 43% (30 to 48) | 25% (16 to 29) | 24% (15 to 28) |
| 8 pipeline stages, then data parallel | 59% | 31% | 30% |
| Qwen3-0.6B on A100: data parallel efficiency | 87% (80 to 89) | 75% (63 to 79) | 74% (61 to 78) |

- The cost arrives on leaving the domain, then stops growing: 64 to 512 chips adds 6%. More tokens per chip shrink it in proportion.
- A pipeline does not save scale-out traffic: a chip sends one-eighth of the gradients over its own port either way. It trades the
  in-domain sync for 107 ms of filling and draining at 8 microbatches.
- Qwen4 training does not fit data or expert parallel on B300s at this setting (495 GB per chip at 256 chips, 288 available).

## Predictions that missed

| | predicted | result | why |
|---|---:|---:|---|
| Qwen4 tensor 16, chip ms | 4.6 | 6.17 | I did not count key-value heads as repeated |
| Qwen3-8B tensor 16 | 1.63 | 2.76 | small tiles fill the arrays poorly, and key-value projections stop shrinking |
| Mixtral expert 8 | 25 | 39.2 | HBM fell as predicted; its expert arithmetic, 24 ms, did not fall at all |
| Qwen4 expert 64, 1/8 port | +3.5% | +1.7% | activations travel as int8 on this chip; I assumed twice the bytes |
| in-switch crossover, Qwen3-8B | 30 chips | never | r is 6 to 7%, not 1.2% |

Right: Qwen4 expert parallel, 19.0 and 16.3 ms predicted, 18.99 and 16.64 found; HBM bytes 9.4 and 5.9 GB; 64 to 512 chips, 6%.

## What is weak

- The GB200 all-to-all is an ASSUMPTION: S bytes cost what the paper's one-shot all-reduce of S/N bytes costs. The paper has no all-to-all.
- GB200 times are a GPU's software. Our chip has none, so its latency could be lower or higher.
- Routing is uniform. A skewed router makes one chip the slowest. By hand, chance alone at 64 chips gives the busiest one about 20% more expert
  work, 3% of the step.
- 100 Gb/s reach uses the standard's loss budget, not a COM run. 400 Gb/s has no channel data at all.
- NVSwitch power is scaled from another switch (0.5 to 1.5 times).

## Run it

```bash
python -m vlsr.arch_scale examples/chips/qwen4_35b_a3b_config.json repro/inputs/nw45_vlsr_fast.yaml --strategy ep --gpus 1,64 --latency gb200
python repro/arch_scale.py        # every table, from stored runs, in seconds
```
