# Twice the sum ports in every kind of work (Dec 27, 2026)

**Narrower than it sounds: it is a serving gain, with 8 users or more or with a long context. There twice the ports make generation 1.11 to 1.83 times as fast, and a prompt 1.3 to 1.5 times. Training gains next to nothing on dense models, and 1.10 on the forward pass of the one with experts. Cut the tensors over 64 chips and 1.00 to 1.03 is left on dense models. Deal the experts of a large model out, and the gain grows to 1.34. At the same traffic it saves next to no energy.**

**Run again the same evening** with each product in one kernel with its activation function or apart, whichever is faster ([training_ports.md](training_ports.md)). The first runs had every pair in one kernel and larger gains: 1.36 and 1.60 at 16 users on the dense models, 1.07 to 1.11 at 64 chips, and a training step that looked unsettled. They are kept in `results_fused.json`.

The pair of [fair_baseline.md](fair_baseline.md): eleven 64x64 arrays, 2 MiB of shared SRAM, 835 mm2 on both sides, 45 nm, the engine's clock of 6.02 ns, INT8 weights. One has 32 partial-sum ports an array and one has 64. Nothing else differs.
Speeds and energies are **simulations** by this engine; the network is an **estimate**; energies of slices are an **estimate from layout**. No such chip exists. Predictions, written first: [headline_everywhere.md](../predictions/headline_everywhere.md).
`python repro/headline_everywhere/run.py energy`, then `work`, `scale` and `map`, each of which resumes; without a word it makes the tables and the figure.

## Where they pay: users and context

![Speed of the chip with 64 ports over the one with 32, by users and context, on three models, with the line the equation draws](headline_everywhere.svg)

Decode. A point is one run of both chips by the engine. **The ports pay over 5% at every point with 8 users or more.** Below that it depends on the context. There are two ways to gain, and I had foreseen one.

**1. Many users share a tile.** A tile of a dense product holds an array for the longest of its waits, in clocks, for M users, R = 64 rows, r = 8 rows of weights loaded a clock, C = 64 columns and P bytes a clock through an array's ports:

$$t = \max\left(M,\ \frac{R}{r},\ \frac{8CM}{P}\right) = \max(M,\ 8,\ 2M)\ \text{with 32 ports},\quad \max(M,\ 8)\ \text{with 64}$$

So the first equation says: from 5 users on. The engine says from 6 to 8, since it may keep the sums in the shared SRAM, which makes 1.4M to 1.5M of the 2M. That also caps the gain of a dense product near 1.4 to 1.5 until the sums outgrow the 2 MiB, as they do on Muse Glimmer at 64 users.

**2. Attention reads a long cache.** Keys, values and scores pass through the same ports, at any number of users. Alone, attention gains 1.1 to 1.6 times. It counts once it is a large part of the step: when all users together hold about 10,000 tokens on Qwen3-8B and 50,000 on Muse Glimmer, three of whose four layers read a short window. **So "one user gains nothing" holds at 4,096 tokens only: at 32,768 one user of Qwen3-8B gains 1.11.** Qwen4-35B-A3B reads selected tokens, so context changes nothing there.

The solid line was drawn before the runs. The dashed one is a second rule, fitted to the first 38 points and then tested on others. Grey: the caches do not fit the chip's 103 GB, or the context is past the model's own limit.

<!-- table:map -->

| Engine, then the equation | Context | 1 | 2 | 3 | 4 | 5 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1,024 | 1.00, 1.00 |  | 1.01, 1.00 | 1.01, 1.00 | 1.02, 1.14 (!) | 1.34, 1.58 | 1.38, 1.68 |  | 1.38, 1.71 | 1.38, 1.71 |
|  | 4,096 | 1.02, 1.00 | 1.03, 1.00 | 1.07, 1.00 (!) | 1.06, 1.00 (!) | 1.07, 1.10 | 1.30, 1.37 | 1.29, 1.42 |  | 1.28, 1.44 | 1.28, 1.44 |
|  | 16,384 | 1.08, 1.00 (!) |  | 1.13, 1.00 (!) | 1.11, 1.00 (!) | 1.12, 1.05 (!) | 1.22, 1.15 | 1.17, 1.17 | 1.23, 1.17 | no room | no room |
|  | 32,768 | 1.11, 1.00 (!) |  | 1.16, 1.00 (!) | 1.14, 1.00 (!) | 1.15, 1.03 (!) | 1.20, 1.09 | 1.14, 1.09 | no room | no room | no room |
| Muse Glimmer 30B | 1,024 | 1.00, 1.00 |  | 1.01, 1.00 | 1.01, 1.00 | 1.01, 1.16 (!) | 1.39, 1.68 | 1.45, 1.80 |  | 1.83, 1.82 | 1.36, 1.82 |
|  | 4,096 | 1.01, 1.00 | 1.02, 1.00 | 1.02, 1.00 | 1.02, 1.00 | 1.03, 1.15 (!) | 1.38, 1.62 | 1.44, 1.73 |  | 1.82, 1.75 | 1.38, 1.75 |
|  | 16,384 | 1.02, 1.00 |  | 1.05, 1.00 (!) | 1.06, 1.00 (!) | 1.07, 1.14 | 1.38, 1.54 | 1.43, 1.62 | 1.67, 1.64 | 1.79, 1.64 |  |
|  | 32,768 | 1.03, 1.00 |  | 1.08, 1.00 (!) | 1.09, 1.00 (!) | 1.11, 1.12 | 1.38, 1.46 | 1.43, 1.52 |  | 1.76, 1.54 |  |
|  | 65,536 | 1.04, 1.00 |  | 1.12, 1.00 (!) | 1.13, 1.01 (!) | 1.17, 1.10 | 1.39, 1.35 | 1.42, 1.40 |  | 1.73, 1.41 | no room |
| Qwen4-35B-A3B | 1,024 | 1.00, 1.01 |  | 1.02, 1.02 | 1.02, 1.02 | 1.04, 1.05 (!) | 1.11, 1.13 | 1.14, 1.15 |  | 1.19, 1.20 | 1.25, 1.25 |
|  | 4,096 | 1.01, 1.02 | 1.02, 1.03 | 1.03, 1.03 | 1.04, 1.04 | 1.06, 1.07 | 1.13, 1.15 | 1.16, 1.17 |  | 1.21, 1.22 | 1.28, 1.27 |
|  | 16,384 | 1.01, 1.02 |  | 1.03, 1.03 | 1.04, 1.04 | 1.06, 1.07 | 1.13, 1.15 | 1.16, 1.17 | 1.18, 1.19 | 1.21, 1.22 | no room |
|  | 32,768 | 1.01, 1.02 |  | 1.03, 1.03 | 1.04, 1.04 | 1.06, 1.07 | 1.13, 1.15 | 1.15, 1.17 |  | no room | no room |
|  | 65,536 | 1.01, 1.02 |  | 1.03, 1.03 | 1.04, 1.04 | 1.06, 1.07 | 1.12, 1.14 | 1.15, 1.16 |  | no room | no room |

The first equation is on the right side of 5% at 86 of 106 points (! marks the others). The second rule, on the two models it is for, at 67 of 69.

<!-- end -->

## Energy

Decode, 4,096 tokens. Two numbers are 32 and 64 ports, then their ratio.

- **Never idle, 7 to 24% less at 16 and 64 users.** None of that is work saved. The step is shorter, so leakage and memory standby are paid for less long.
- **At the same traffic, the same energy, within 4%** (5% with the slices). Both chips do the same work, and the faster one then waits.
- **With the INT8 products as the routed slices took them, the answer stays.** The slice with two ports takes 2.79 pJ a multiply-add against 3.10 at 16 users, since it holds its clock half as long, and 184 pJ a clock at rest against 177. The slices take less than the engine charges, so a token is cheaper on both sides.

**The last column is what the library printed until 27 December 2026, wrong by up to 4%; it is [mended](../ERRORS.md#a-chip-that-waits-mended).** It charged a waiting chip the mean leakage *during* its step. In a step the engine switches the arrays off whenever they pause, so a chip that pauses often looks as if it idled at 30.8 W, and one that hardly pauses at 32.9. Both are the same silicon: 33.5 W with everything on, 27.4 with the arrays off. The column before it uses 27.4 on both sides.

The slices are 8 columns of INT8, routed, typical library, with every glitch counted ([array_layout.md](array_layout.md), "C through the common flow"). The two-port one still had 14 loads and 5 slews over their limits. One and 64 users lie outside the two points that were measured, 2 and 16 vectors a tile.

Both chips have eleven arrays instead of the published chip's eight.

<!-- table:energy -->

| | Users | Speed | mJ a token, never idle | Same traffic, arrays off while it waits | The same, INT8 products as the slices were laid out | Same traffic, as `against` printed it |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | 1.02 | 913.3, 906.0: 0.992 | 913.3, 913.2: 1.000 | 745.6, 750.1: 1.006 | 1.000 |
|  | 16 | 1.29 | 213.2, 186.6: 0.875 | 213.2, 204.9: 0.961 | 198.3, 189.6: 0.956 | 0.961 |
|  | 64 | 1.28 | 193.4, 175.7: 0.909 | 193.4, 192.5: 0.996 | 180.5, 177.4: 0.983 | 0.996 |
| Muse Glimmer 30B | 1 | 1.01 | 2,896.3, 2,890.3: 0.998 | 2,896.3, 2,896.2: 1.000 | 2,309.7, 2,325.8: 1.007 | 1.000 |
|  | 16 | 1.44 | 455.2, 394.0: 0.866 | 455.2, 452.3: 0.994 | 405.5, 398.8: 0.983 | 0.994 |
|  | 64 | 1.82 | 454.1, 345.5: 0.761 | 454.1, 449.8: 0.990 | 405.6, 396.5: 0.977 | 0.991 |
| Qwen4-35B-A3B | 1 | 1.01 | 527.3, 524.6: 0.995 | 527.3, 527.3: 1.000 | 417.9, 419.9: 1.005 | 1.000 |
|  | 16 | 1.16 | 169.4, 157.7: 0.931 | 169.4, 167.8: 0.991 | 144.8, 144.0: 0.994 | 0.991 |
|  | 64 | 1.21 | 125.8, 114.4: 0.910 | 125.8, 124.9: 0.993 | 110.5, 109.4: 0.990 | 0.994 |

<!-- end -->

## A prompt and a training step

One sequence of 4,096 tokens. Four layers were run, one of each group, and repeated to the model's depth with the output head once. The one prompt that was also run whole gives the same 1.52. Prompts are INT8, training is BF16.

- **A prompt gains 1.3 to 1.5.** 4,096 tokens share each tile. The plain chip keeps the sums of its dense products in the shared SRAM, and what is left to gain there is 1.3 to 1.4.
- **Training gains next to nothing on the dense models.** BF16 has half the columns, so 32 ports just feed the sums. What more there was came from activations read through the same ports, in products that ran in one kernel with their activation function. Apart, they read them from the shared SRAM. [training_ports.md](training_ports.md) has the count by hand. "Analytic mapper for all" shows what that plan would cost: do not read it as a gain of the ports. Qwen4-35B-A3B keeps 1.10 on a forward pass, all of it in its experts.
- **The optimizer** (AdamW) works on the lanes and HBM: no sums, no gain.
- Training Qwen4-35B-A3B does not fit: even four layers with their gradients need 161 GB, and the chip has 103.

<!-- table:work -->

| | Work | Equation | Engine, AccelForge where it has a plan: s, 32 and 64 ports | Times as fast | Of the 32-port chip's time, planned by the analytic mapper | Analytic mapper for all | Energy, never idle, four layers |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | prompt | 1.66 | 8.48, 6.33 | **1.34** | 0% | - | 0.84 |
|  | forward | 1.01 | 11.48, 11.26 | **1.02** | 17% | 1.36 | 1.00 |
|  | backward | 1.00 | 21.70, 21.55 | **1.01** | 6% | 1.38 | 1.00 |
|  | forward, backward, optimizer | - | 39.80, 39.43 | **1.01** | 8% | - | 1.00 |
| Muse Glimmer 30B | prompt | 1.79 | 23.90, 18.08 | **1.32** | 0% | - | 0.86 |
|  | forward | 1.00 | 33.54, 33.31 | **1.01** | 6% | 1.42 | 0.96 |
|  | backward | 1.00 | 65.97, 65.79 | **1.00** | 2% | 1.43 | 1.00 |
|  | forward, backward, optimizer | - | 121.42, 121.01 | **1.00** | 3% | - | 0.99 |
| Qwen4-35B-A3B | prompt | 1.43 | 4.79, 3.15 | **1.52** | 7% | - | 0.81 |
|  | forward | 1.05 | 5.79, 5.29 | **1.10** | 17% | 1.28 | 0.98 |
|  | backward | 1.05 | does not fit | | | | |
|  | forward, backward, optimizer | - | does not fit | | | | |

<!-- end -->

## From 1 to 64 chips

**The network's times are estimates, and no such rack exists.** One comes from a fit on A100s, one from figures published for GB200. The chip's own share is a simulation: each chip gets its own rows, heads and experts. 4,096 tokens; 16 users in all where tensors are cut, 16 a chip where experts are dealt out.

- **Cut the tensors, and the gain shrinks:** on Qwen3-8B 1.29, 1.19 and 1.00 on 1, 8 and 64 chips. The users stay 16, but each chip's piece of a product has fewer blocks of columns than arrays. Arrays then stand idle, and the multipliers' own time is what is left. The network adds the same time to both sides: 1.00 to 1.02 at 64 chips.
- **With more users as well, it does not shrink:** at 8 chips with 16 users each, 1.40.
- **Deal the experts out, and it grows:** 1.16, 1.23, 1.34. An expert on n chips serves n/2 tokens, and from about 8 chips on its tiles wait for sums and no longer for weights. It stops at 16 chips, where lanes and multipliers bind. The slower network takes it back to 1.16 at 64 chips, the faster leaves 1.34.
- **`against` cannot show this.** It divides the one-chip step evenly, so in the first runs it printed 1.16 at 8 chips and 1.09 at 64 for the same experts: the wrong direction.

Both chips have eleven arrays instead of the published chip's eight.

<!-- table:scale -->

| | Chips | Equation | One chip's share, ms: 32 ports, 64 | Chips alone | With the A100 fit | With GB200's published times | 32 ports wait for | 64 ports wait for |
|---|---|---:|---:|---:|---:|---:|---|---|
| Qwen3-8B | 1 | 1.42 | 47.0, 36.3 | **1.29** | | | | |
| | 2, tensors cut | 1.41 | 24.3, 18.6 | **1.31** | 1.29 (1.0 ms) | 1.30 (0.5 ms) | shared SRAM 52%, sum ports 43% | multipliers 94%, lanes 6% |
| | 8, tensors cut | 1.31 | 7.7, 6.5 | **1.19** | 1.11 (4.0 ms) | 1.15 (1.7 ms) | sum ports 45%, shared SRAM 40% | multipliers 89%, lanes 11% |
| | 16, tensors cut | 1.16 | 6.7, 6.4 | **1.04** | 1.02 (8.0 ms) | 1.02 (3.4 ms) | multipliers 69%, shared SRAM 21% | multipliers 90%, lanes 10% |
| | 64, tensors cut | 1.04 | 5.7, 5.7 | **1.00** | 1.00 (16.4 ms) | 1.00 (6.9 ms) | multipliers 87%, lanes 11% | multipliers 89%, lanes 11% |
| | 8, tensors cut, 16 users a chip | 1.33 | 57.9, 41.2 | **1.40** | 1.37 (4.1 ms) | 1.39 (1.8 ms) | sum ports 88%, lanes 8% | multipliers 88%, lanes 12% |
| Muse Glimmer 30B | 1 | 1.73 | 111.2, 77.1 | **1.44** | | | | |
| | 2, tensors cut | 1.69 | 57.2, 40.7 | **1.40** | 1.39 (1.5 ms) | 1.40 (0.6 ms) | shared SRAM 77%, sum ports 14% | multipliers 75%, sum ports 15% |
| | 8, tensors cut | 1.47 | 17.9, 14.8 | **1.22** | 1.16 (5.8 ms) | 1.19 (2.5 ms) | shared SRAM 62%, sum ports 18% | multipliers 83%, lanes 17% |
| | 16, tensors cut | 1.32 | 13.2, 11.8 | **1.12** | 1.06 (11.5 ms) | 1.08 (4.8 ms) | multipliers 45%, shared SRAM 38% | multipliers 81%, lanes 19% |
| | 64, tensors cut | 1.12 | 9.3, 9.1 | **1.03** | 1.01 (23.3 ms) | 1.02 (9.7 ms) | multipliers 63%, lanes 22% | multipliers 77%, lanes 23% |
| Qwen4-35B-A3B | 1 | 1.17 | 43.1, 37.2 | **1.16** | | | | |
| | 2, tensors cut | 1.15 | 25.1, 22.1 | **1.14** | 1.13 (1.3 ms) | 1.13 (0.6 ms) | lanes 29%, sum ports 29% | lanes 33%, bus 32% |
| | 8, tensors cut | 1.14 | 13.3, 11.9 | **1.11** | 1.08 (5.0 ms) | 1.10 (2.4 ms) | multipliers 38%, lanes 33% | multipliers 52%, lanes 37% |
| | 16, tensors cut | 1.14 | 11.7, 10.5 | **1.11** | 1.06 (9.9 ms) | 1.08 (4.6 ms) | multipliers 38%, lanes 34% | multipliers 50%, lanes 38% |
| | 8, experts dealt out | 1.26 | 32.6, 26.5 | **1.23** | 1.20 (3.8 ms) | 1.23 (0.2 ms) | sum ports 53%, lanes 34% | lanes 41%, multipliers 31% |
| | 16, experts dealt out | 1.36 | 32.2, 24.2 | **1.33** | 1.25 (7.3 ms) | 1.33 (0.2 ms) | sum ports 57%, lanes 34% | lanes 45%, multipliers 31% |
| | 64, experts dealt out | 1.38 | 32.1, 24.0 | **1.34** | 1.16 (28.2 ms) | 1.33 (0.5 ms) | sum ports 57%, lanes 34% | lanes 46%, multipliers 35% |

<!-- end -->

## How sure

Of 100 assumed scenarios, how many keep the order when each side also has an error of its own of x1.04, x1.10 or x1.22 ([COMPARE.md](../COMPARE.md)). 95 is clear. Nobody knows which size is right, since neither chip was built.

- **Speed at 16 users:** clear at x1.04 on all three models, at x1.10 on Muse Glimmer only, at x1.22 on none.
- **Energy never idle:** clear on Muse Glimmer at 64 users and x1.04, nowhere else.
- **Energy at the same traffic:** settled nowhere, with the library's waiting power as here or the right one. The two chips are level.

<!-- table:verdict -->

| 64 ports over 32 | Users | Speed | kept | Energy, never idle | kept | Energy, same traffic | kept |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | 1.024 | 62, 55, 52 | 0.992 | 51, 49, 49 | 1.000 | 48, 48, 49 |
|  | 16 | 1.295 | 95, 88, 75 | 0.875 | 85, 71, 61 | 0.961 | 64, 56, 52 |
|  | 64 | 1.285 | 99, 92, 77 | 0.909 | 80, 66, 58 | 0.996 | 47, 48, 48 |
| Muse Glimmer 30B | 1 | 1.006 | 53, 51, 50 | 0.998 | 48, 49, 49 | 1.000 | 49, 49, 49 |
|  | 16 | 1.441 | 99, 97, 86 | 0.866 | 89, 74, 62 | 0.994 | 47, 48, 48 |
|  | 64 | 1.815 | 100, 99, 96 | 0.761 | 98, 89, 74 | 0.991 | 48, 49, 48 |
| Qwen4-35B-A3B | 1 | 1.012 | 55, 52, 51 | 0.995 | 49, 49, 49 | 1.000 | 48, 49, 49 |
|  | 16 | 1.158 | 97, 82, 68 | 0.931 | 78, 63, 56 | 0.991 | 52, 50, 50 |
|  | 64 | 1.211 | 99, 89, 73 | 0.910 | 84, 68, 58 | 0.994 | 50, 50, 49 |

<!-- end -->

## Against the predictions

| | Predicted | Found |
|---|---|---|
| 1. Energy never idle | 6 to 20% less at 16 and 64 users; within 2% at one | 7 to 13% at 16, **up to 24% at 64, miss**; under 1% at one |
| 2. Same traffic | within 1% | **up to 4% less, miss**, on Qwen3-8B at 16 users, where the arrays' clock runs less; the rest within 1% |
| 3. The slices' energies | move the ratio by under 1% | **by up to 1.6%, miss** |
| 4. Prompts | 1.66, 1.79, 1.43, within 15% | 1.34, 1.32, 1.52: **19% and 26% under, miss**; 6% over |
| 5. Forward pass | engine 1.1 to 1.4 | **1.01 to 1.10, miss on the dense models.** The first runs had 1.16 to 1.27, from a slower plan |
| 6. Backward pass, default mapper | 1.00 to 1.10 | 1.00 to 1.01 |
| 7. Whole training step | 1.00 to 1.15; the optimizer 1.00 | 1.01; 1.00 |
| 8. Tensors cut, 1, 8 and 64 chips | Qwen3-8B 1.42, 1.31, 1.04; Muse Glimmer 1.73, 1.47, 1.12; Qwen4-35B-A3B 1.17, 1.14 to 16 | 1.29, 1.19, 1.00; 1.44, 1.22, 1.03; 1.16, 1.11, 1.11 |
| 9. The same with 16 users a chip | shrinks nearly as much: 1.33 at 8 chips | **no: 1.40, miss.** With 128 users the sums outgrow the shared SRAM |
| 10. Experts dealt out, 1, 8, 64 | grows: 1.17, 1.26, 1.38; 1.17 with the slower network | 1.16, 1.23, 1.34; 1.16 |
| 11. The map | right side of 5% at 90% of points, misses next to the line | **81%, miss.** I left attention out |
| The second rule, before its tests: Qwen3-8B, 1 user, 16,384 and 32,768 | 1.07, 1.11 | 1.08, 1.11 |
| Qwen3-8B, 2 and 3 users, 4,096 | 1.04, 1.06 | 1.03, 1.07 |
| Muse Glimmer, 1 user, 32,768 and 65,536 | 1.03, 1.05 | 1.03, **1.04, just under** |
| 12. Verdicts at 16 users | Muse Glimmer clear, clear, likely; Qwen3-8B clear, clear, less | the first right; Qwen3-8B 95, **88, miss**, 75 |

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
