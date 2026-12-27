# Twice the sum ports in every kind of work (Dec 27, 2026)

HEADLINE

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

The solid line was drawn before the runs. The dashed one is a second rule, fitted to the first 38 points and then tested on others.

<!-- table:map -->
<!-- end -->

## Energy

Decode, 4,096 tokens. Two numbers are 32 and 64 ports, then their ratio.

- **Never idle, 7 to 24% less at 16 and 64 users.** None of that is work saved. The step is shorter, so leakage and memory standby are paid for less long.
- **At the same traffic, the same energy, within 3%** (4% with the slices). Both chips do the same work, and the faster one then waits.
- **With the INT8 products as the routed slices took them, the answer stays.** The slice with two ports takes 2.79 pJ a multiply-add against 3.10 at 16 users, since it holds its clock half as long, and 184 pJ a clock at rest against 177. The slices take less than the engine charges, so a token is cheaper on both sides.

**The last column is what the library prints, and it is wrong by up to 4%.** It charges a waiting chip the mean leakage *during* its step. In a step the engine switches the arrays off whenever they pause, so a chip that pauses often looks as if it idled at 30.8 W, and one that hardly pauses at 32.9. Both are the same silicon: 33.5 W with everything on, 27.4 with the arrays off. The column before it uses 27.4 on both sides.

The slices are 8 columns of INT8, routed, typical library, with every glitch counted ([array_layout.md](array_layout.md), "C through the common flow"). The two-port one still had 14 loads and 5 slews over their limits. One and 64 users lie outside the two points that were measured, 2 and 16 vectors a tile.

<!-- table:energy -->
<!-- end -->

## A prompt and a training step

WORK_TEXT

<!-- table:work -->
<!-- end -->

## From 1 to 64 chips

**The network's times are estimates, and no such rack exists.** One comes from a fit on A100s, one from figures published for GB200. The chip's own share is a simulation: each chip gets its own rows, heads and experts. 4,096 tokens; 16 users in all where tensors are cut, 16 a chip where experts are dealt out.

- **Cut the tensors, and the gain shrinks:** on Qwen3-8B 1.36, 1.27 and 1.07 on 1, 8 and 64 chips. The users stay 16, but each chip's piece of a product has fewer blocks of columns than arrays. Arrays then stand idle, and the multipliers' own time is what is left. The network adds the same time to both sides and takes the rest: 1.02 to 1.03 at 64 chips.
- **With more users as well, it does not shrink:** at 8 chips with 16 users each, 1.46.
- **Deal the experts out, and it grows:** 1.16, 1.23, 1.34. An expert on n chips serves n/2 tokens, and from about 8 chips on its tiles wait for sums and no longer for weights. It stops at 16 chips, where lanes and multipliers bind. The slower network takes it back to 1.16 at 64 chips, the faster leaves 1.34.
- **`against` cannot show this.** It divides the one-chip step evenly, so it prints 1.16 at 8 chips and 1.09 at 64 for the same experts: the wrong direction.

<!-- table:scale -->
<!-- end -->

## How sure

Of 100 assumed scenarios, how many keep the order when each side also has an error of its own of x1.04, x1.10 or x1.22 ([COMPARE.md](../COMPARE.md)). 95 is clear. Nobody knows which size is right, since neither chip was built.

- **Speed at 16 users:** clear at x1.04 on all three models, at x1.10 on Muse Glimmer only, at x1.22 on none.
- **Energy never idle:** clear on Muse Glimmer at 64 users and x1.04, nowhere else.
- **Energy at the same traffic:** settled nowhere. The two chips are level.

<!-- table:verdict -->
<!-- end -->

## Against the predictions

PREDICTIONS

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
