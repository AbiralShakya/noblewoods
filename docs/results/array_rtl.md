# One array in RTL against the engine

Dec 22 2026. The question: when the engine gives a time for a product on `nw45_vlsr_realistic`, would the hardware it describes take that time, and is 128x64 really the better shape?

I wrote one array with everything that feeds it, ran one expert layer and one dense product, and compared clocks. Prediction, committed first: [PREDICTIONS.md](../../repro/architecture_review/PREDICTIONS.md), part A.

## Result

Clocks for one of eight (or four) arrays, Qwen4-35B-A3B layer 0, 16 users. Error is engine / RTL - 1.

| | Engine 64x64 | RTL | Error | Engine 128x64 | RTL | Error |
|---|---:|---:|---:|---:|---:|---:|
| `experts.gate_up`, 26 experts of 2 tokens | 13,453 | 14,492 | -7.2% | 13,517 | 14,584 | -7.3% |
| `experts.gate_up`, 76 experts of 1 token | 39,053 | 41,855 | -6.7% | 39,117 | 41,929 | -6.7% |
| `experts.down`, 2 tokens | 6,797 | 7,369 | -7.8% | 6,861 | 7,480 | -8.3% |
| `experts.down`, 1 token | 19,597 | 21,049 | -6.9% | 19,661 | 21,141 | -7.0% |
| **All expert products** | 78,898 | 84,765 | **-6.9%** | 79,154 | 85,134 | **-7.0%** |
| **Dense, `in_proj_qkv`**, 2,048 x 8,192, 16 tokens | 16,385 | 16,700 | **-1.9%** | 8,388 | 8,604 | **-2.5%** |

| 128x64 over 64x64, whole chip | Engine | RTL |
|---|---:|---:|
| Expert products | 1.00 times faster | 1.00 |
| Dense product | 1.95 | 1.94 |

- **The ranking holds.** The taller array gains nothing on experts and about a factor of two on dense products, in the RTL as in the engine.
- **The engine is 2 to 8% fast, by nearly the same amount for both shapes.** Almost all of it is one cause, below, and it is now an option.
- 786,432 finished sums were compared with exact products: none wrong. With the read-back distance below removed on purpose, all of the 6,656 checked are wrong, so the check can fail.

## Where the clocks go

The time between two tiles is what the engine says: $\max\left(M,\ \tfrac{R}{r},\ \tfrac{2M}{a}\right)$ clocks, for $M$ tokens a tile, $R$ rows, $r$ rows loaded a clock and $a$ accesses to a column of sums a clock.
That is 8 clocks for the experts on both shapes, and 32 or 16 for the dense product. The rest is outside the formula:

| Extra clocks | Experts | Dense |
|---|---|---|
| Refresh gaps the weight buffer does not cover | 6 to 7% | 0 |
| Loader ramp, first request, last sums read out | 0.3 to 2.4% | 1.9 to 2.5% |

**Refresh.** The loaders are slower than the HBM behind them, so the engine sees no cost from refresh. But all channels stop for 490 ns every 3.9 us (twelve 32 Gb dice), and the loaders use 0.68 TB/s. Riding out the gap takes
$(490 + 130)\ \text{ns} \times 0.68\ \text{TB/s} = 422\ \text{KB}$, where 130 ns is the time a requested byte holds its place before it arrives. The chip has 256 KiB.

| Buffer, whole chip | All channels refresh together | Each on its own | The engine's new rule, together |
|---|---:|---:|---:|
| 128 KiB | +12.9% | +124% | +11.0% |
| **256 KiB (the chip)** | **+6.9%** | **+41%** | **+6.0%** |
| 512 KiB | 0.0% | +0.1% | 0.0% |
| 1 or 2 MiB | 0.0% | +0.2% | 0.0% |

Extra clocks on 76 single-token experts, 64x64. So **512 KiB is enough either way at this chip's speed**. An earlier note asked for 2 MB; that was for the full HBM rate, which these loaders cannot take. Per-bank refresh was not run.

**In the engine:** `accuracy: {hbm_refresh_gap: counted}` adds the wait, `counted_512k` also doubles the buffer (19 mm2 more of flip-flops, with their energy and leakage). Off by default. The 130 ns was set from the latency and tile service in
the RTL's HBM model, not fitted to the table.

| `nw45_vlsr_realistic`, tok/s | As it is | `counted` | `counted_512k` |
|---|---:|---:|---:|
| 1 user | 115.4 | 112.2 | not run |
| 16 users | 302.8 | 296.4 | 302.8 |
| 16 users, 128x64 | 349.2 | 340.8 | not run |

The RTL's extra clocks, carried to every product the arrays or the sums' SRAM limit, give 293.5 and 337.2.

## A rule the engine does not check

A sum cannot be read back until it has left the array and been written: a block's next tile must start at least $R + 2$ clocks after its last. Tiles of other blocks fill the wait, so $B$ blocks must take turns with

$$B \cdot \text{spacing} \ge R + 2.$$

At 8 clocks that is 9 blocks for 64 rows and **17 for 128**. One expert's first product has 16. A 128-row array must therefore interleave two experts, with both sets of activations at hand and
8.7 KB of sums. The compiler can do it, and the runs above do. A schedule that finishes one expert at a time would lose 2 clocks in 130; one that finishes one block at a time would take 130 clocks a tile, not 8.

## What is in the RTL

`repro/architecture_review/rtl/array_top.sv`: the mesh with two weight registers a cell and a travelling swap bit; the skewed loader (8 or 16 rows a clock); one SRAM column of sums for each mesh column with one access a macro a clock, and a flag that
goes up if a read and a write ever meet; the skewed activation feeder; and a ring that takes 256-byte stripes in any order. The array stalls as a whole when a weight group is late.
`harness.cpp` holds the program and the HBM model: 16 pseudochannels an array, 0.778 of the pin rate between refreshes, random extra delay, 100 ns of latency, then the bus.

- **Group order.** Eight groups of a tile go on the bus 9 clocks apart (17 for 16 rows), between groups of seven other tiles. HBM requests are made in that order, so no buffer is spent on turning tiles into diagonals. The chosen experts are known by then.
- **Reading out costs nothing extra.** The first tile of a block needs no old sum, so its read slot carries the last block's result out.

## Limits

- INT8 only. The bf16 mesh, attention and the vector lanes are not in it.
- Clock-level behaviour, not a laid-out design: the 6.02 ns clock is the engine's. The skew registers are written as a ring for simulation speed; the synthesizable form is a triangle of flip-flops.
- The activation feeder never waits. Shared SRAM is under 7% busy in these products.
- One layer of one model at one batch.
- HBM service here is a queue model tuned to nothing, not Ramulator.

## Against the prediction

| Predicted | Found |
|---|---|
| Experts 1 to 6% slower in RTL | 7.5% in total: **miss**. I had assumed a 410 ns refresh; this stack's is 490. At 410 it was 5.2% |
| Dense 1 to 3% slower | 1.9 and 2.6%. My first run gave 3.5 to 4.3%, because it interleaved more blocks than it had to and then read more sums out at the end |
| 128x64: dense 1.9 to 2.0 times faster, experts within 4% | 1.94 and 1.00 |
| 128 rows need two experts interleaved | yes |
| 2 MB of buffer if channels refresh apart | 512 KiB: **miss**, wrong rate |

## Run it

```bash
python repro/architecture_review/array_rtl.py      # 2 minutes with the builds, then 30 seconds; needs verilator 5 and g++
python repro/architecture_review/buffer_rtl.py     # a minute
```
