# Which chip and which spread give the most useful tokens per megawatt?

27 December 2026 (UTC). **Network times, switch power and the overhead factor are estimates, and so is every other number here; no rack was measured.** [Prediction](../predictions/megawatt.md), committed first.

**On the estimate, the chip decides and the spread does not help. Chip E, each one alone, reading and generating together, gives 5,800 useful tokens/s a kilowatt; D gives 3,300 and A 1,500. Dealing the experts over 64 chips gives 3 to 11% less, tensor groups of 8 give a quarter.**
E fits only at the array area of our slices ([array_area.md](../results/array_area.md)), which is not settled. At the engine's area the answer is D.

## Held fixed

Qwen4-35B-A3B in INT8, so its quality. Poisson arrivals of the mix of [chip_choice_traffic.md](../results/chip_choice_traffic.md): 1,178 tokens in and 301 out on average, assumed and not a trace. 99% of requests within 10 s to the first token and 200 ms a token. A token is useful if its server holds those limits. 64 places a chip.
Facility power is 1.2 times that of chips, idle ones and HBM standby included, and switches (374 W each; an eighth of the full port). A kilowatt below is before the 1.2.

| Chip | Spread | Useful tokens/s a chip | W a chip: chips + switches | **Tokens/s a kW** | At a quarter of the load | Chips in 1 MW | Chips for a million tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| A | alone | 51 | 34 | 1,490 | 440 | 24,400 | 19,700 |
| | tp 8 | 41 | 33 + 48 | 500 | 130 | 10,300 | 24,700 |
| | read apart, ep 64 | 28 | 29 + 2 | 920 | 240 | 27,400 | 35,600 |
| D | alone | 148 | 45 | **3,300** | 1,110 | 18,600 | 6,700 |
| | tp 8 | 71 | 36 + 48 | 840 | 220 | 9,900 | 14,100 |
| | read apart, ep 64 | 122 | 35 + 5 | 3,030 | 830 | 20,700 | 8,200 |
| **E** | **alone** | **342** | **59** | **5,820** | **1,970** | **14,200** | **2,900** |
| | tp 8 | 125 | 44 + 48 | 1,350 | 370 | 9,000 | 8,000 |
| | read apart, each alone | 290 | 53 | 5,480 | 1,800 | 15,800 | 3,500 |
| | read apart, ep 64 | 312 | 50 + 10 | 5,190 | 1,570 | 13,900 | 3,200 |
| 11 of 128x64 (training chip) | alone | 291 | 55 | 5,270 | 1,750 | 15,100 | 3,400 |
| | read apart, ep 64 | 246 | 46 + 10 | 4,420 | 1,280 | 14,900 | 4,100 |

One draw of arrivals. Over four draws E alone gives 4,400 to 5,800, E with ep 64 4,300 to 5,200, D alone 2,700 to 3,400 and A alone 850 to 1,500. The order of the chips, and E alone ahead of ep 64, hold in each.

## Why

- **The chip.** A request costs $1178\,W_p/r_p + 301\,W_d/r_d$ joules. E reads 2,380 tokens/s at 53 W and A 704 at 33: reading alone is 26 J against 56. The limits widen that: a prompt of 4,096 tokens takes A 6 of its 10 s, so A runs almost empty.
- **ep 64.** A rack step on E takes half as long as 32 users on one chip. But the reading has to go to other chips: 140 readers for 64 that generate. To keep 9 s they may be busy only three quarters of the time. That and the switches cost more than the rack saves.
- **tp 8.** Each step repeats work on every chip, and a group of eight needs one switch, which draws more than its eight chips.

## Where it turns

| Conclusion | Turns when |
|---|---|
| E alone beats ep 64 | **Not with the network time.** With none at all ep 64 gives 5,280. With 5, 10 and 28 ms more a step (28 is the A100 fit) it gives 4,340, 3,780 and 2,450. It turns if switches draw under a third of what we assume; without any, ep 64 leads by 6% |
| A chip alone beats tp 8 | Never here: without any switch tp 8 gives 2,820 on E |
| E beats A for the same work | It reverses if the number of chips is the same. At 0.1 requests/s a chip A draws 31.6 W, D 32.3 and E 35.3. **So A wins at every rate it can hold, up to 0.17 requests/s a chip, if you cannot buy fewer chips.** Sized for one peak, E needs a seventh of the chips and wins at any load |
| Any order | Not with the overhead factor: it multiplies all rows. 50 W of host a chip leaves E alone first (3,150 against 2,830 for ep 64, 1,560 for D) |

**The busiest chip.** With even routing it costs ep 64 2% on E. With the measured picks of this model the busiest of 64 chips has 2.4 times the mean, and ep 64 falls 15%, to 4,440. Copies of the busiest experts can win back at most those 15%. So replication does not change the answer.

## What cannot be answered today

- **A rack that reads and generates together under ep.** All its chips wait for each other at every layer, so one long prompt holds up 63 others. `vlsr/traffic.py` has no server whose chips do different work in one step. That is the arrangement most likely to beat a chip alone.
- **Whether the network is right.** The two estimates of an all-to-all over 64 chips are 61 times apart.
- **A real trace**, prompts that share a beginning, failures, and spare chips.
- **Host, cooling and power conversion** as they are: one factor and one constant stand for them. Moving a cache from reader to writer is free here.
- **The energy level.** The estimate is 23 to 35% low a token on A. With the engine's prices D gave 9.9 requests/s a kilowatt, which is 3,000 tokens/s against 3,300 here, and A 1,700 against 1,490.

**What the library lacks,** which is why the script has 81 lines and not 60: `traffic.Shape` cannot give readers and writers different step tables or chips, no function turns `estimate` into a step table, and nothing adds switches to a server's watts.

## Against the prediction

- **Right:** the chip matters more than the spread; the training chip is never first; ep 64 gains nothing on A and D; the busiest chip's 2% and 15%; the overhead; A below E chip for chip.
- **Wrong:** I expected ep 64 to win on E by up to 1.15 and to turn at 10 ms. It loses at any network time, because I left out that readers must idle to meet their limit.
- **Too small:** E over D 1.2 to 1.4, found 1.8; D over A 1.4 to 1.6, found 2.2. tp 8 loses three quarters, not half.
- **Queue:** 10 to 30% off all, I said. It takes 54% off A, 28% off D and nothing off E.

```bash
OMP_NUM_THREADS=1 PYTHONPATH=. python repro/megawatt/megawatt.py          # one minute on 16 cores
```
