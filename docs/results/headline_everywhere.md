# Twice the sum ports in every kind of work (Dec 27, 2026)

**Narrower than it sounds: it is a serving gain, with 8 users or more or with a long context. There twice the ports make generation 1.11 to 1.84 times as fast, and a prompt 1.5 to 1.6 times. In training it is not settled and may be nothing: 1.07 for a whole step with one mapper, more with the other. Cut the tensors over 64 chips and 1.07 to 1.11 is left, 1.02 to 1.06 once a network's time is added. At the same traffic it saves next to no energy.**

The pair of [fair_baseline.md](fair_baseline.md): eleven 64x64 arrays, 2 MiB of shared SRAM, 835 mm2 on both sides, 45 nm, the engine's clock of 6.02 ns, INT8 weights. One has 32 partial-sum ports an array and one has 64. Nothing else differs.
Speeds and energies are **simulations** by this engine; the network is an **estimate**; energies of slices are an **estimate from layout**. No such chip exists. Predictions, written first: [headline_everywhere.md](../predictions/headline_everywhere.md).
`python repro/headline_everywhere/run.py energy`, then `work`, `scale` and `map`, each of which resumes; without a word it makes the tables and the figure.

## Where they pay: users and context

![Speed of the chip with 64 ports over the one with 32, by users and context, on three models, with the line the equation draws](headline_everywhere.svg)

Decode. A point is one run of both chips by the engine. **The ports pay over 5% at every point with 8 users or more.** Below that it depends on the context. There are two ways to gain, and I had foreseen one.

**1. Many users share a tile.** A tile of a dense product holds an array for the longest of its waits, in clocks, for M users, R = 64 rows, r = 8 rows of weights loaded a clock, C = 64 columns and P bytes a clock through an array's ports:

$$t = \max\left(M,\ \frac{R}{r},\ \frac{8CM}{P}\right) = \max(M,\ 8,\ 2M)\ \text{with 32 ports},\quad \max(M,\ 8)\ \text{with 64}$$

So the first equation says: from 5 users on. The engine says from 6, since it may keep the sums in the shared SRAM, which makes 1.4M to 1.5M of the 2M. That also caps the gain of a dense product near 1.4 to 1.5 until the sums outgrow the 2 MiB.

**2. Attention reads a long cache.** Keys, values and scores pass through the same ports, at any number of users. Alone, attention gains 1.1 to 1.6 times. It counts once it is a large part of the step: when all users together hold about 10,000 tokens on Qwen3-8B and 50,000 on Muse Glimmer, three of whose four layers read a short window. **So "one user gains nothing" holds at 4,096 tokens only: at 32,768 one user of Qwen3-8B gains 1.11.** Qwen4-35B-A3B reads selected tokens, so context changes nothing there.

The solid line was drawn before the runs. The dashed one is a second rule, fitted to the first 38 points and then tested on others. Grey: the caches do not fit the chip's 103 GB, or the context is past the model's own limit.

<!-- table:map -->

| Engine, then the equation | Context | 1 | 2 | 3 | 4 | 5 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1,024 | 1.00, 1.00 |  | 1.01, 1.00 | 1.01, 1.00 | 1.02, 1.14 (!) | 1.36, 1.58 | 1.48, 1.68 |  | 1.53, 1.71 | 1.53, 1.71 |
|  | 4,096 | 1.02, 1.00 | 1.03, 1.00 | 1.06, 1.00 (!) | 1.05, 1.00 (!) | 1.07, 1.10 | 1.32, 1.37 | 1.36, 1.42 |  | 1.38, 1.44 | 1.39, 1.44 |
|  | 16,384 | 1.07, 1.00 (!) |  | 1.13, 1.00 (!) | 1.11, 1.00 (!) | 1.12, 1.05 (!) | 1.23, 1.15 | 1.20, 1.17 | 1.22, 1.17 | no room | no room |
|  | 32,768 | 1.11, 1.00 (!) |  | 1.16, 1.00 (!) | 1.14, 1.00 (!) | 1.14, 1.03 (!) | 1.21, 1.09 | 1.16, 1.09 | no room | no room | no room |
| Muse Glimmer 30B | 1,024 | 1.00, 1.00 |  | 1.01, 1.00 | 1.02, 1.00 | 1.06, 1.16 | 1.49, 1.68 | 1.62, 1.80 |  | 1.84, 1.82 | 1.67, 1.82 |
|  | 4,096 | 1.01, 1.00 | 1.02, 1.00 | 1.02, 1.00 | 1.03, 1.00 | 1.08, 1.15 | 1.47, 1.62 | 1.60, 1.73 |  | 1.82, 1.75 | 1.66, 1.75 |
|  | 16,384 | 1.01, 1.00 |  | 1.05, 1.00 (!) | 1.05, 1.00 (!) | 1.11, 1.14 | 1.46, 1.54 | 1.57, 1.62 | 1.64, 1.64 | 1.79, 1.64 |  |
|  | 32,768 | 1.02, 1.00 |  | 1.08, 1.00 (!) | 1.08, 1.00 (!) | 1.14, 1.12 | 1.45, 1.46 | 1.54, 1.52 |  | 1.76, 1.54 |  |
|  | 65,536 | 1.04, 1.00 |  | 1.12, 1.00 (!) | 1.12, 1.01 (!) | 1.19, 1.10 | 1.44, 1.35 | 1.51, 1.40 |  | 1.73, 1.41 | no room |
| Qwen4-35B-A3B | 1,024 | 1.00, 1.01 |  | 1.02, 1.02 | 1.02, 1.02 | 1.04, 1.05 (!) | 1.11, 1.13 | 1.14, 1.15 |  | 1.19, 1.20 | 1.25, 1.25 |
|  | 4,096 | 1.01, 1.02 | 1.02, 1.03 | 1.03, 1.03 | 1.04, 1.04 | 1.06, 1.07 | 1.13, 1.15 | 1.16, 1.17 |  | 1.22, 1.22 | 1.28, 1.27 |
|  | 16,384 | 1.01, 1.02 |  | 1.03, 1.03 | 1.04, 1.04 | 1.06, 1.07 | 1.13, 1.15 | 1.16, 1.17 | 1.19, 1.19 | 1.21, 1.22 | no room |
|  | 32,768 | 1.01, 1.02 |  | 1.03, 1.03 | 1.04, 1.04 | 1.06, 1.07 | 1.13, 1.15 | 1.16, 1.17 |  | no room | no room |
|  | 65,536 | 1.01, 1.02 |  | 1.03, 1.03 | 1.04, 1.04 | 1.06, 1.07 | 1.13, 1.14 | 1.15, 1.16 |  | no room | no room |

The first equation is on the right side of 5% at 88 of 106 points (! marks the others). The second rule, on the two models it is for, at 65 of 69.

<!-- end -->

## Energy

Decode, 4,096 tokens. Two numbers are 32 and 64 ports, then their ratio.

- **Never idle, 7 to 24% less at 16 and 64 users.** None of that is work saved. The step is shorter, so leakage and memory standby are paid for less long.
- **At the same traffic, the same energy, within 3%** (4% with the slices). Both chips do the same work, and the faster one then waits.
- **With the INT8 products as the routed slices took them, the answer stays.** The slice with two ports takes 2.79 pJ a multiply-add against 3.10 at 16 users, since it holds its clock half as long, and 184 pJ a clock at rest against 177. The slices take less than the engine charges, so a token is cheaper on both sides.

**The last column is what the library printed until 27 December 2026, wrong by up to 4%; it is [mended](../ERRORS.md#a-chip-that-waits-mended).** It charged a waiting chip the mean leakage *during* its step. In a step the engine switches the arrays off whenever they pause, so a chip that pauses often looks as if it idled at 30.8 W, and one that hardly pauses at 32.9. Both are the same silicon: 33.5 W with everything on, 27.4 with the arrays off. The column before it uses 27.4 on both sides.

The slices are 8 columns of INT8, routed, typical library, with every glitch counted ([array_layout.md](array_layout.md), "C through the common flow"). The two-port one still had 14 loads and 5 slews over their limits. One and 64 users lie outside the two points that were measured, 2 and 16 vectors a tile.

Both chips have eleven arrays instead of the published chip's eight.

<!-- table:energy -->

| | Users | Speed | mJ a token, never idle | Same traffic, arrays off while it waits | The same, INT8 products as the slices were laid out | Same traffic, as `against` printed it |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | 1.02 | 980.6, 973.3: 0.993 | 980.6, 980.5: 1.000 | 791.6, 796.1: 1.006 | 1.001 |
|  | 16 | 1.36 | 220.3, 190.2: 0.863 | 220.3, 213.4: 0.969 | 205.2, 196.7: 0.959 | 0.988 |
|  | 64 | 1.38 | 200.0, 176.7: 0.883 | 200.0, 199.4: 0.997 | 186.8, 183.8: 0.983 | 1.021 |
| Muse Glimmer 30B | 1 | 1.01 | 3,046.7, 3,040.7: 0.998 | 3,046.7, 3,046.6: 1.000 | 2,410.2, 2,426.3: 1.007 | 1.000 |
|  | 16 | 1.60 | 484.1, 402.6: 0.832 | 484.1, 484.5: 1.001 | 433.9, 427.5: 0.985 | 1.035 |
|  | 64 | 1.82 | 457.2, 348.3: 0.762 | 457.2, 453.9: 0.993 | 408.2, 399.2: 0.978 | 1.040 |
| Qwen4-35B-A3B | 1 | 1.01 | 529.0, 526.3: 0.995 | 529.0, 528.9: 1.000 | 418.9, 420.9: 1.005 | 1.001 |
|  | 16 | 1.16 | 169.6, 157.8: 0.930 | 169.6, 168.2: 0.991 | 145.1, 144.3: 0.995 | 1.000 |
|  | 64 | 1.22 | 126.0, 114.4: 0.908 | 126.0, 125.2: 0.994 | 110.7, 109.6: 0.990 | 1.004 |

<!-- end -->

## A prompt and a training step

One sequence of 4,096 tokens. Four layers were run, one of each group, and repeated to the model's depth with the output head once. The one prompt that was also run whole gives the same 1.52. Prompts are INT8, training is BF16.

- **A prompt gains 1.5 to 1.6.** 4,096 tokens share each tile. The feed-forward product runs in one piece with its activation function and keeps its sums beside the arrays, so it gains nearly 2 times; the others may keep them in the shared SRAM and gain 1.4.
- **Training: the gain is the mapper's more than the chip's.** BF16 has half the columns, so 32 ports just feed the sums, as the equation says. What more there is comes from activations read through the same ports, half as much again. The analytic mapper reads them so, and the ports are worth 1.3 to 1.4 on both passes. AccelForge keeps the sums in the shared SRAM and fetches weights from HBM again and again (398 GB in place of 4 for one product). Then the array's ports are not used, both chips are level, and the 32-port chip runs a backward pass 1.5 times as fast as under the other plan.
- **So the 1.16 to 1.27 of a forward pass is no firmer.** Four fifths of that time are products only the analytic mapper planned. With a plan like AccelForge's for them, about 1.01 would be left (by hand, Qwen3-8B).
- **The optimizer** (AdamW) works on the lanes and HBM: no sums, no gain.
- Training Qwen4-35B-A3B does not fit: even four layers with their gradients need 161 GB, and the chip has 103.

<!-- table:work -->

| | Work | Equation | Engine, AccelForge where it has a plan: s, 32 and 64 ports | Times as fast | Of the 32-port chip's time, planned by the analytic mapper | Analytic mapper for all | Energy, never idle, four layers |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | prompt | 1.66 | 9.66, 6.33 | **1.52** | 0% | 1.72 | 0.79 |
|  | forward | 1.01 | 13.73, 11.27 | **1.22** | 83% | 1.36 | 0.92 |
|  | backward | 1.00 | 21.91, 21.75 | **1.01** | 6% | 1.37 | 1.00 |
|  | forward, backward, optimizer | - | 42.26, 39.64 | **1.07** | 33% | - | 0.97 |
| Muse Glimmer 30B | prompt | 1.79 | 29.07, 18.08 | **1.61** | 6% | 1.84 | 0.81 |
|  | forward | 1.00 | 42.41, 33.40 | **1.27** | 84% | 1.42 | 0.91 |
|  | backward | 1.00 | 70.76, 70.58 | **1.00** | 2% | 1.41 | 1.00 |
|  | forward, backward, optimizer | - | 135.08, 125.89 | **1.07** | 31% | - | 0.97 |
| Qwen4-35B-A3B | prompt | 1.43 | 4.84, 3.21 | **1.51** | 11% | 1.44 | 0.81 |
|  | forward | 1.05 | 6.17, 5.33 | **1.16** | 78% | 1.28 | 0.92 |
|  | backward | 1.05 | does not fit | | | | |
|  | forward, backward, optimizer | - | does not fit | | | | |

<!-- end -->

## From 1 to 64 chips

**The network's times are estimates, and no such rack exists.** One comes from a fit on A100s, one from figures published for GB200. The chip's own share is a simulation: each chip gets its own rows, heads and experts. 4,096 tokens; 16 users in all where tensors are cut, 16 a chip where experts are dealt out.

- **Cut the tensors, and the gain shrinks:** on Qwen3-8B 1.36, 1.27 and 1.07 on 1, 8 and 64 chips. The users stay 16, but each chip's piece of a product has fewer blocks of columns than arrays. Arrays then stand idle, and the multipliers' own time is what is left. The network adds the same time to both sides and takes most of the rest: 1.02 to 1.06 at 64 chips.
- **With more users as well, it does not shrink:** at 8 chips with 16 users each, 1.46.
- **Deal the experts out, and it grows:** 1.16, 1.23, 1.34. An expert on n chips serves n/2 tokens, and from about 8 chips on its tiles wait for sums and no longer for weights. It stops at 16 chips, where lanes and multipliers bind. The slower network takes it back to 1.16 at 64 chips, the faster leaves 1.34.
- **`against` cannot show this.** It divides the one-chip step evenly, so it prints 1.16 at 8 chips and 1.09 at 64 for the same experts: the wrong direction.

Both chips have eleven arrays instead of the published chip's eight.

<!-- table:scale -->

| | Chips | Equation | One chip's share, ms: 32 ports, 64 | Chips alone | With the A100 fit | With GB200's published times | 32 ports wait for | 64 ports wait for |
|---|---|---:|---:|---:|---:|---:|---|---|
| Qwen3-8B | 1 | 1.42 | 50.9, 37.4 | **1.36** | | | | |
| | 2, tensors cut | 1.41 | 26.7, 19.4 | **1.37** | 1.35 (1.0 ms) | 1.36 (0.5 ms) | sum ports 73%, shared SRAM 25% | multipliers 96%, lanes 4% |
| | 8, tensors cut | 1.31 | 9.5, 7.5 | **1.27** | 1.17 (4.0 ms) | 1.22 (1.7 ms) | sum ports 72%, shared SRAM 16% | multipliers 92%, lanes 8% |
| | 16, tensors cut | 1.16 | 8.4, 7.4 | **1.13** | 1.06 (8.0 ms) | 1.09 (3.4 ms) | multipliers 55%, sum ports 30% | multipliers 92%, lanes 8% |
| | 64, tensors cut | 1.04 | 6.4, 5.9 | **1.07** | 1.02 (16.4 ms) | 1.03 (6.9 ms) | multipliers 74%, sum ports 15% | multipliers 90%, lanes 10% |
| | 8, tensors cut, 16 users a chip | 1.33 | 63.7, 43.7 | **1.46** | 1.42 (4.1 ms) | 1.44 (1.8 ms) | sum ports 91%, lanes 7% | multipliers 90%, lanes 10% |
| Muse Glimmer 30B | 1 | 1.73 | 127.4, 79.6 | **1.60** | | | | |
| | 2, tensors cut | 1.69 | 67.2, 43.1 | **1.56** | 1.54 (1.5 ms) | 1.55 (0.6 ms) | sum ports 66%, shared SRAM 28% | multipliers 75%, sum ports 18% |
| | 8, tensors cut | 1.47 | 22.2, 16.5 | **1.35** | 1.26 (5.8 ms) | 1.30 (2.5 ms) | sum ports 64%, shared SRAM 21% | multipliers 86%, lanes 14% |
| | 16, tensors cut | 1.32 | 16.0, 13.5 | **1.19** | 1.10 (11.5 ms) | 1.14 (4.8 ms) | multipliers 37%, sum ports 37% | multipliers 84%, lanes 16% |
| | 64, tensors cut | 1.12 | 10.7, 9.6 | **1.11** | 1.03 (23.3 ms) | 1.06 (9.7 ms) | multipliers 55%, sum ports 20% | multipliers 79%, lanes 21% |
| Qwen4-35B-A3B | 1 | 1.17 | 43.2, 37.2 | **1.16** | | | | |
| | 2, tensors cut | 1.15 | 25.4, 22.3 | **1.14** | 1.13 (1.3 ms) | 1.14 (0.6 ms) | sum ports 30%, lanes 28% | lanes 32%, bus 32% |
| | 8, tensors cut | 1.14 | 13.7, 12.1 | **1.13** | 1.09 (5.0 ms) | 1.11 (2.4 ms) | multipliers 35%, sum ports 32% | multipliers 53%, lanes 36% |
| | 16, tensors cut | 1.14 | 11.9, 10.7 | **1.11** | 1.06 (9.9 ms) | 1.07 (4.6 ms) | multipliers 40%, lanes 33% | multipliers 51%, lanes 37% |
| | 8, experts dealt out | 1.26 | 32.8, 26.6 | **1.23** | 1.20 (3.8 ms) | 1.23 (0.2 ms) | sum ports 54%, lanes 34% | lanes 41%, multipliers 31% |
| | 16, experts dealt out | 1.36 | 32.4, 24.2 | **1.33** | 1.26 (7.3 ms) | 1.33 (0.2 ms) | sum ports 58%, lanes 34% | lanes 45%, multipliers 31% |
| | 64, experts dealt out | 1.38 | 32.3, 24.1 | **1.34** | 1.16 (28.2 ms) | 1.34 (0.5 ms) | sum ports 58%, lanes 34% | lanes 46%, multipliers 35% |

<!-- end -->

## How sure

Of 100 assumed scenarios, how many keep the order when each side also has an error of its own of x1.04, x1.10 or x1.22 ([COMPARE.md](../COMPARE.md)). 95 is clear. Nobody knows which size is right, since neither chip was built.

- **Speed at 16 users:** clear at x1.04 on all three models, at x1.10 on Muse Glimmer only, at x1.22 on none. Prompts: clear at x1.04 and x1.10 on all three, 89 to 91 at x1.22.
- **Energy never idle:** clear on Muse Glimmer at 64 users and x1.04, nowhere else.
- **Energy at the same traffic:** settled nowhere, with the library's waiting power as here or the right one. The two chips are level.

<!-- table:verdict -->

| 64 ports over 32 | Users | Speed | kept | Energy, never idle | kept | Energy, same traffic | kept |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | 1.021 | 61, 54, 52 | 0.993 | 51, 49, 49 | 1.001 | 52, 51, 51 |
|  | 16 | 1.362 | 98, 93, 80 | 0.863 | 87, 74, 62 | 0.988 | 51, 50, 49 |
|  | 64 | 1.381 | 99, 96, 83 | 0.883 | 87, 71, 61 | 1.021 | 64, 57, 54 |
| Muse Glimmer 30B | 1 | 1.006 | 53, 51, 50 | 0.998 | 48, 49, 48 | 1.000 | 50, 50, 50 |
|  | 16 | 1.600 | 100, 99, 92 | 0.832 | 94, 81, 67 | 1.035 | 71, 60, 56 |
|  | 64 | 1.817 | 100, 99, 96 | 0.762 | 99, 89, 74 | 1.040 | 74, 62, 56 |
| Qwen4-35B-A3B | 1 | 1.012 | 55, 52, 51 | 0.995 | 49, 49, 49 | 1.001 | 51, 51, 50 |
|  | 16 | 1.162 | 98, 83, 68 | 0.930 | 78, 64, 56 | 1.000 | 48, 48, 48 |
|  | 64 | 1.217 | 99, 89, 73 | 0.908 | 85, 68, 59 | 1.004 | 54, 52, 51 |

<!-- end -->

## Against the predictions

| | Predicted | Found |
|---|---|---|
| 1. Energy never idle | 6 to 20% less at 16 and 64 users; within 2% at one | 7 to 17% at 16, **up to 24% at 64, miss**; under 1% at one |
| 2. Same traffic | within 1% | **up to 3% less, miss**, on Qwen3-8B at 16 users, where the arrays' clock runs less; the rest within 1% |
| 3. The slices' energies | move the ratio by under 1% | **by up to 1.6%, miss** |
| 4. Prompts | 1.66, 1.79, 1.43, within 15% | 1.52, 1.61, 1.51: 8% and 10% under, 6% over |
| 5. Forward pass | engine 1.1 to 1.4 | 1.16 to 1.27, for a reason that may not last |
| 6. Backward pass, default mapper | 1.00 to 1.10 | 1.00 to 1.01 |
| 7. Whole training step | 1.00 to 1.15; the optimizer 1.00 | 1.07; 1.00 |
| 8. Tensors cut, 1, 8 and 64 chips | Qwen3-8B 1.42, 1.31, 1.04; Muse Glimmer 1.73, 1.47, 1.12; Qwen4-35B-A3B 1.17, 1.14 to 16 | 1.36, 1.27, 1.07; 1.60, 1.35, 1.11; 1.16, 1.13, 1.11 |
| 9. The same with 16 users a chip | shrinks nearly as much: 1.33 at 8 chips | **no: 1.46, miss.** With 128 users the sums outgrow the shared SRAM |
| 10. Experts dealt out, 1, 8, 64 | grows: 1.17, 1.26, 1.38; 1.17 with the slower network | 1.16, 1.23, 1.34; 1.16 |
| 11. The map | right side of 5% at 90% of points, misses next to the line | **83%, miss.** I left attention out |
| The second rule, before its tests: Qwen3-8B, 1 user, 16,384 and 32,768 | 1.07, 1.11 | 1.07, 1.11 |
| Qwen3-8B, 2 and 3 users, 4,096 | 1.04, 1.06 | 1.03, 1.06 |
| Muse Glimmer, 1 user, 32,768 and 65,536 | 1.03, 1.05 | 1.02, **1.04, just under** |
| 12. Verdicts at 16 users | Muse Glimmer clear, clear, likely; Qwen3-8B clear, clear, less | the first right; Qwen3-8B 98, **93, miss**, 80 |

None of the three things that would have made the headline wrong was found: no point with 8 users or more under 5%, no slower chip, and no more energy at the same traffic, once the waiting chip's power is counted right.

## Where `vlsr.study` made me leave it

The pair itself, its map and both mappers took one line each: `change(chip={"array.ports": 64})`. These did not:

1. **Energy at the same traffic is wrong** for chips whose arrays pause for different shares of a step (`vlsr/same_traffic.py`, `idle_w`). Proposed: all leakage and standby, less the arrays where the engine gates them, one number for a chip. By hand, it turns round the example in [COMPARE.md](../COMPARE.md): `nw45_vlsr2` then takes less energy than the published chip at the same traffic, and not more. Not mended here, since stored results rest on it.
2. **Many chips.** `scale=` divides the one-chip step evenly. I ran each chip's share with `vlsr.split_step`.
3. **The verdict on energy.** `against` judges speed only. I called `vlsr.compare.judge` on the study's kept numbers.
4. **Energy by part, and the share of time the arrays are off,** are not in a result's public fields. Nor is there a `replace` for a routed array slice, whose numbers are pJ at two loads and pJ a clock.
5. **The whole-step equation** behind `turns_at` cannot be asked for by itself. `turns_at` moves one knob, and a map needs two.
6. **A training step** of Qwen3-8B or larger: a pass of the whole model takes a quarter of an hour, and the study does not know that its layers repeat. I set `layers` to 4.

**Outside the library:** `repro/the_chip/layout_energy.py` counts only products marked `int8`. The feed-forward product fused with its activation function is marked `bf16/int8`, so the script leaves out 48% of Qwen3-8B's INT8 multiply-adds. The layout columns of [the_chip.md](the_chip.md) need another run.

## Not shown

- **Requests that arrive at random,** and the time to a first token under load. Latency here is the step's own: at 16 users a token takes 37.4 ms on Qwen3-8B and not 50.9.
- **A slower clock.** Speeds fall on both sides alike ([closed_loop.md](closed_loop.md)).
- **Pipelines, and training on many chips.** Only one chip was trained here.
- **A layout of BF16 with two ports,** and energies of attention from a layout.
- **Links' energy.** The energies are one chip's.
- Arrays at their real size, about half the engine's: both chips would hold more of them.
