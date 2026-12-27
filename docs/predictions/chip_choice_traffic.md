# Prediction: which chip an operator would pick under real arrivals

Written on 27 December 2026, 00:16 UTC, while the steps were being priced and before any price, rate or energy under traffic was read.
Everything here is an analytical estimate by hand from pages already in this repository; what it predicts is a simulation.

**What I had seen.** [fixed_area.md](../results/fixed_area.md): decode at 1, 16 and 64 users for base, tall and D, a prompt of 4,096 tokens on each (base 987 tokens/s with AccelForge, 650 with the analytic mapper; tall 1.13 and 1.54 times that; D 1.39 and 1.80), and energy when never idle and at the same traffic. The head of `nw45_vlsr2.yaml`. Its prompts I had not seen: I take 1.25 and 1.8 times base.

**The traffic, fixed before any run.** Poisson arrivals. Three kinds of request: 60% of 512 prompt and 256 answer tokens, 25% of 1,024 and 512, 15% of 4,096 and 128. Mean 1,178 in, 301 out.
**The limits.** 99% of requests get the first token within 10 s and the rest at 200 ms a token or faster. 200 ms a token is about the pace of silent reading (238 words a minute). 10 s is the usual limit for holding a reader's attention, and these chips need 4 to 6 s to read the longest prompt alone, so the common 2 s cannot be met by any of them. Swept: 5, 10, 20, 40 s and 50, 100, 200, 400 ms.
**The scheduler.** `vlsr traffic`'s, 64 places, no host time. Each chip gets the better of 512 and 2,048 tokens a step.

## The estimate

One request takes 1,178 / (prompt rate) + 301 / (decode rate near 64 users) seconds of the chip. The limits leave about 75% of that capacity.

| Qwen4-35B-A3B | Seconds a request, AccelForge / analytic | Highest rate, requests/s | Against base |
|---|---:|---:|---:|
| base | 2.05 / 2.7 | 0.36 / 0.28 | 1 |
| tall | 1.8 / 1.9 | 0.42 / 0.39 | 1.15 / 1.4 |
| nw45_vlsr2 | 1.5 / 1.6 | 0.48 / 0.47 | 1.35 / 1.7 |
| D | 1.4 / 1.5 | 0.55 / 0.50 | 1.5 / 1.8 |

1. **D holds the highest rate at every limit in the sweep on Qwen4-35B-A3B.** Prompts take more of the chip than answers do. nw45_vlsr2 comes within 15%.
2. D's 2 MiB of shared SRAM does not make it lose to base on prompts: its lanes and ports give back more than the SRAM costs. If it loses anywhere it is to nw45_vlsr2, in traffic of mostly prompts.
3. **At the same offered rate, with idle power charged, no chip saves a clear amount.** All four within 7% at any rate base can hold. D lowest or tied, since 14 MiB less SRAM leaks less than its extra lanes do. At a tenth of base's highest rate idle power is over 70% of the energy.
4. So the choice does not turn round on energy with load. It turns on capacity: above base's highest rate only the faster chips count.
5. When a fleet may switch chips off, every chip runs near its highest rate, and D takes 15 to 25% less a token than base.
6. **Under a power cap the order shrinks.** Busy, base draws about 57 W and D and nw45_vlsr2 about 69 W. At a cap of 45 W I expect all four within 10%. D's lead comes back above 60 W.
7. Qwen3-8B: base takes about 14 s to read 4,096 tokens (analytic mapper), so it misses 10 s at any rate. D, at 7 s, holds some rate. nw45_vlsr2 is level with D or ahead of it, because dense prompts want multipliers and it has a quarter more.

What would prove the main claim wrong: nw45_vlsr2 above D by 3% or more at the stated limits on Qwen4-35B-A3B, or base more than 5% below D in energy at the same rate.
