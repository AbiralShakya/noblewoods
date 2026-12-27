# Prediction: useful tokens per megawatt

Written 26 December 2026, 7:23 PM Pacific, from `vlsr.estimate` and arithmetic, before any queue ran. Every number is an analytical estimate; no rack was measured. Result: [megawatt.md](../experiments/megawatt.md).

**A request** is the mean of [chip_choice_traffic.md](../results/chip_choice_traffic.md): 1,178 tokens in, 301 out. It costs

$$J = 1178\,\frac{W_p}{r_p} + 301\,\frac{W_d + W_{net}}{r_d},$$

with $r$ tokens a second and $W$ watts of one chip, for reading ($p$) and generating ($d$). Useful tokens per kilowatt are $301 / J$, before any overhead. INT8, 32 users a chip where a chip decodes; a rack of 64 with an eighth of the full port: 5 switches, 30.6 W a chip; a group of 8 needs one switch, 48 W a chip. Network times as published for a GB200 rack.

| | $r_p$; $W_p$ | $r_d$ alone; $W_d$ | $r_d$ at ep 64; $W_d$ | tokens/s a kW: alone | tp 8, 64 users | ep 64 to generate |
|---|---:|---:|---:|---:|---:|---:|
| A | 704; 33 | 349; 43 | 425; 36 | 3,210 | 1,380 | 2,890 |
| D | 1,269; 39 | 580; 54 | 809; 45 | 4,590 | 2,020 | 4,570 |
| E | 2,380; 53 | 741; 65 | 1,339; 60 | **5,670** | 2,650 | **6,380** |
| 11 of 128x64 | 2,132; 50 | 623; 59 | 1,007; 53 | 5,280 | 2,220 | 5,640 |

1. **The chip matters more than the distribution.** E over D 1.2 to 1.4, D over A 1.4 to 1.6, whatever the distribution. The training chip is never first.
2. **ep 64 for generating, with separate chips to read, is worth at most 1.15 times** on E and nothing on A and D, in tokens per kilowatt. In chips it is worth more: 1.25 times fewer on E.
3. **tp 8 loses by half:** eight chips share a switch that draws as much as they do.
4. **The network turns it.** On E, ep 64 equals the chip alone when the exchanges of a step take 10 ms: the published curve gives 0.5, the A100 fit 28.
5. **Busiest chip:** 1 to 2% fewer tokens per kilowatt with even routing. With measured routing and no replication more, up to 15% on decode.
6. **The queue** takes 10 to 30% off all of these, more off A, because the limits hold before the batch is full.
7. **Reversal by load:** with as many chips of each kind, A uses less than E below about 0.3 requests a second a chip: 26.7 W idle against 30.0, and the same joules moved. With as few chips as the peak needs, A never does.
8. **An overhead factor changes no order**, since it multiplies everything. A constant for each chip (host, fans) favours the fastest chip and the rack less.
