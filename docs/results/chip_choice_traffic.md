# Which chip would an operator pick? (Dec 26, 2026)

**Every rate, watt and joule here is a simulation by this repository's engine and its queue. No such chip exists.** The [prediction](../predictions/chip_choice_traffic.md) was committed before any price was read; [its score](#the-prediction-scored) is below.
D is the best split of [fixed_area.md](fixed_area.md). An 8-column INT8 slice of its array routes and meets the period of the base's slice at slow and typical ([array_layout_d.md](array_layout_d.md)). BF16 and 64 columns are not laid out, so what is said of D is still an upper bound.

**The answer, Qwen4-35B-A3B. Below what the base chip can hold, the choice hardly matters: the four chips are within 8% in energy a token. Above it, capacity decides: D holds 0.67 requests a second, nw45_vlsr2 0.60, the 128x64 chip 0.48 and the base 0.32. The choice turns round under a power cap: at 45 to 55 W a chip the 128x64 chip serves the most, and D the least or nearly so. From 65 W D leads again.**

## Regimes

Qwen4-35B-A3B, AccelForge, one chip, 99% of requests within 10 s to the first token and 200 ms a token after it.

| Situation | Pick | By how much | Why |
|---|---|---|---|
| Up to 0.32 requests/s a chip | any of the four | energy within 8%, base and D within 5% | All idle at 32 to 33 W and do the same arithmetic |
| 0.32 to 0.48 | 128x64, nw45_vlsr2 or D | at 0.47: 404, 435 and 427 mJ a token | Base misses the limits. The 128x64 chip is 5% lower than D, a tie at this model's accuracy |
| 0.48 to 0.60 | nw45_vlsr2 or D | 357 mJ each at 0.59 | The 128x64 chip misses the limits |
| 0.60 to 0.67 | D | the only one that holds it | |
| Many chips, sized for a peak, none switched off | D | 14.8 chips for 10 requests/s against 16.6, 20.9 and 31.0; at a quarter of the peak 0.67 kW against 0.76, 0.89 and 1.21 | Fewer chips idle |
| The same, chips switched off when not needed | D | at a quarter of the peak 0.24 kW against 0.26, 0.30 and 0.40 | Each chip left on runs near its highest rate |
| Power cap of 45 to 55 W a chip | 128x64; nw45_vlsr2 with the analytic mapper | 0.17, 0.28, 0.41 requests/s against D's 0.11, 0.24, 0.36 | It moves the fewest joules a prompt; see below |
| Cap of 60 W | nw45_vlsr2 or D | 0.53 each | |
| Cap of 65 W and more, or a rack budget | D | 9.9 requests/s a kW at best, against 9.0, 7.7 and 5.6 | |
| D's ports do not close at full width | nw45_vlsr2 | 10% below D in rate | Its 128-row array and loader are not laid out either |

## What was asked of them

- **Arrivals:** Poisson, 1,000 requests, the first 100 left out. Three draws; all chips see the same draw.
- **Lengths**, prompt and answer tokens: 60% 512 and 256, 25% 1,024 and 512, 15% 4,096 and 128. Mean 1,178 and 301. An assumed mix, not a trace.
- **200 ms a token** is the pace of silent reading: [238 words a minute](https://doi.org/10.1016/j.jml.2019.104047) is about 190 ms a token at 1.33 tokens a word.
- **10 s to the first token** is the usual [limit for holding attention](https://www.nngroup.com/articles/response-times-3-important-limits/). The common 2 s is out of reach: these chips need 3 to 4 s to read 4,096 tokens with nothing else to do.
- **Scheduler:** the queue of [`vlsr traffic`](traffic.md), 64 places, no host time. Each chip gets the best of 512, 2,048 and 4,096 tokens a step.
- **Idle policy:** clocks off, HBM in standby, never powered off. That is 31.8 to 32.7 W. A fleet may switch whole chips off in the one row that says so; waking them is not charged.

## The highest rate, and the limits swept

Requests a second on Qwen4-35B-A3B, AccelForge.

| First token, each later token | base | 128x64 | nw45_vlsr2 | D |
|---|---:|---:|---:|---:|
| 5 s, 50 ms | 0.09 | 0.19 | 0.25 | 0.29 |
| 5 s, 200 ms | 0.09 | 0.26 | 0.37 | 0.45 |
| 10 s, 50 ms | 0.14 | 0.23 | 0.31 | 0.34 |
| 10 s, 100 ms | 0.26 | 0.34 | 0.43 | 0.46 |
| **10 s, 200 ms** | **0.32** | **0.48** | **0.60** | **0.67** |
| 10 s, 400 ms | 0.40 | 0.55 | 0.69 | 0.75 |
| 20 s, 200 ms | 0.32 | 0.49 | 0.63 | 0.69 |
| 40 s, 400 ms | 0.44 | 0.63 | 0.76 | 0.84 |
| stated limits, three draws | 0.27 to 0.32 | 0.41 to 0.48 | 0.50 to 0.60 | 0.56 to 0.67 |
| no 4,096-token prompts | 0.47 | 0.69 | 0.87 | 0.97 |
| only 4,096-token prompts | 0.03 | 0.06 | 0.08 | 0.10 |

- The order is the same at all 16 limits, in every draw and in both other mixes. The lead over base grows as the limits tighten: 1.9 times at 40 s and 400 ms, 2.1 at the stated ones, 4.9 at 5 s and 200 ms.
- **D's 2 MiB of shared SRAM does not cost it the prompts.** It reads 4,096 tokens in 2.99 s where base takes 4.15, so 1.39 times as fast. nw45_vlsr2 takes 3.10 s and the 128x64 chip 3.69 s. Its lanes and ports give back more than the SRAM did.
- D is only 1.6 times base when 16 users decode, and 2.1 times here. Reading prompts takes a large part of the chip's time, and a slow chip's queue grows faster than its load.

## Energy at the same offered rate

mJ a token of answer, idle power charged. In brackets: requests in the batch. `*`: misses a limit.

| Requests/s | base | 128x64 | nw45_vlsr2 | D |
|---|---:|---:|---:|---:|
| 0.032 | 3,583 (0.1) | 3,602 (0.1) | 3,673 (0.1) | 3,549 (0.1) |
| 0.081 | 1,602 (0.4) | 1,612 (0.3) | 1,653 (0.3) | 1,587 (0.3) |
| 0.161 | 917 (1.0) | 927 (0.8) | 959 (0.7) | 918 (0.6) |
| 0.242 | 671 (2.0) | 682 (1.5) | 712 (1.2) | 683 (1.0) |
| 0.316 | 543 (4.1) | 557 (2.5) | 587 (1.8) | 566 (1.6) |
| 0.469 | 373* (34) | 404 (8.0) | 435 (4.6) | 427 (3.7) |
| 0.592 | 348* (60) | 321* (28) | 357 (11) | 357 (7.8) |
| 0.661 | 347* (61) | 286* (58) | 321* (20) | 326 (12) |

**D is lowest only when nearly idle, and base passes it from 0.16 requests a second on.** A faster chip answers sooner, so fewer requests share a step, and each step reads the weights again for fewer tokens.
A test of that reason: let no decode step start sooner than 50 ms after the last. The batches come back together, and at 0.316 requests a second D goes from 4.2% above base to 0.2% above it, at 0.242 from 1.8% above to 0.2% below. The price is rate: D paced this way holds 0.57 and not 0.67. So pace when the queue is short, not always.

At 0.032 requests a second over 90% of the power is idle power, whatever the design. Lower HBM standby or logic that switches off is worth more there than any split of the die.

## A power cap

A step that would draw more than the cap is stretched until it draws the cap, and pays static power for the longer time. That is a slower clock at the same voltage. Lowering the voltage too would help every chip and is not modelled.

| Cap, W | base | 128x64 | nw45_vlsr2 | D |
|---|---:|---:|---:|---:|
| 45 | 0.12 | **0.17** | 0.13 | 0.11 |
| 50 | 0.24 | **0.28** | 0.26 | 0.24 |
| 55 | 0.31 | **0.41** | 0.37 | 0.36 |
| 60 | 0.32 | 0.46 | **0.53** | **0.53** |
| 65 | 0.32 | 0.48 | 0.58 | **0.64** |
| 70 | 0.32 | 0.48 | 0.59 | **0.68** |

Over three draws the 128x64 chip leads D every time at 45, 50 and 55 W (at 50 W: 0.28, 0.24, 0.23 against 0.24, 0.18, 0.15), and D leads it every time at 60 and 65 W.

At 45 W speed no longer counts, only joules that move and static watts. For a prompt of 4,096 tokens D moves 92 J and the 128x64 chip 87; while reading, D leaks and stands by at 32.5 W and the other at 31.6. So D has 12.5 W left to work with against 13.4, and needs 7.3 s for the prompt alone against 6.5. With a limit of 10 s that small gap becomes a third of the rate.
At 40 W no chip meets the limits.

## The other mapper, and Qwen3-8B

Requests a second at the stated limits, analytic mapper. Qwen3-8B was priced with this mapper only.

| | base | 128x64 | nw45_vlsr2 | D |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 0.19 | 0.40 | 0.51 | 0.56 |
| the same, three draws | 0.08 to 0.19 | 0.33 to 0.40 | 0.41 to 0.51 | 0.48 to 0.56 |
| the same, cap of 45 W | 0.17 | 0.17 | 0.18 | 0.12 |
| the same, cap of 55 W | 0.19 | 0.37 | 0.41 | 0.37 |
| the same, cap of 65 W | 0.19 | 0.40 | 0.49 | 0.55 |
| Qwen3-8B | 0 | 0.09 | 0.11 | 0.16 |
| the same, three draws | 0 | 0.04 to 0.09 | 0.04 to 0.11 | 0.06 to 0.16 |
| the same, 20 s to the first token | 0.07 | 0.17 | 0.19 | 0.23 |
| the same, no 4,096-token prompts | 0.19 | 0.43 | 0.45 | 0.51 |
| the same, cap of 55 W | 0 | 0.09 | 0.10 | 0.08 |

- The order by rate holds in every row without a cap. The energy at the same rate stays within 6% on Qwen4-35B-A3B at any rate base holds.
- Under a tight cap both mappers put D behind. They differ on who leads: the 128x64 chip with AccelForge, nw45_vlsr2 by a little with the analytic mapper. Read the pick there as "a 128-row chip", not as one of the two.
- Qwen3-8B reads slowly: base needs about 14 s for 4,096 tokens, so it can hold no rate at 10 s. The three draws of its 10 s row spread widely, because D itself needs about 7 s of the 10. The row at 20 s is the safer one.

## The prediction, scored

| Predicted | Found | |
|---|---|---|
| D highest at every limit, nw45_vlsr2 within 15% | At all 16, in both mappers; 10% at the stated limits | held |
| Rates 0.36, 0.42, 0.48, 0.55; D 1.5 times base | 0.32, 0.48, 0.60, 0.67; 2.1 times | order held, sizes missed |
| 2 MiB of shared SRAM does not make D lose on prompts to base | 1.39 times as fast as base | held |
| Energy within 7% at any rate base holds | 8% at base's highest | missed, narrowly |
| D lowest or tied; base never more than 5% below it | Lowest up to 0.08 requests/s, then base, by up to 4% | held as a tie, wrong in direction |
| Idle over 70% of the energy at a tenth of base's rate | Over 90% | held |
| Chips switched off: D 15 to 25% below base a token | 40% (326 against 543) | missed: base has to run with small batches to meet its limits |
| Cap of 45 W: all within 10% | D a third below the 128x64 chip | **missed** |
| D's lead back above 60 W | From 65 W | held |
| Qwen3-8B: base misses 10 s at any rate, D holds some | 0 and 0.16 | held |
| Qwen3-8B: nw45_vlsr2 level with D or ahead | D ahead by half | **missed** |

## What it means for the split

Below about a third of a request a second the split does not matter to the bill; idle power does. The case for ports, loader and lanes is capacity: fewer chips for the same peak. It fails where the chip is held to about 55 W or less, because the split buys speed and not fewer joules.

## Known limits

- The queue's step times were 17 to 24% too short on one busy A100 ([traffic.md](traffic.md)); no server on these chips can be compared. An error common to all four keeps the order. Energy gaps under 5% are ties.
- Base reads 2,048 tokens in 2.82 s and 4,096 in 4.15 under AccelForge. That is a change of plan by the mapper, which is why base wants steps of 4,096 tokens. The analytic mapper does not show it.
- `vlsr traffic` cannot price Qwen4-35B-A3B by itself today: the engine refuses a prompt of one token (`indexer_scores`). Here a decode step for one user stands in for it.
- The registers the layout found, waking a chip, prompts that share a beginning, and the web server are left out.

## To run it again

```
python repro/chip_choice/run.py                    # one to two minutes for each model and mapper, from the stored prices
python repro/chip_choice/price.py accelforge       # the prices again, about ten minutes
```

D as a chip file is [`nw45_split_d.yaml`](../../repro/chip_choice/nw45_split_d.yaml). All rates, limits and runs are in [`results.json`](../../repro/chip_choice/results.json).
