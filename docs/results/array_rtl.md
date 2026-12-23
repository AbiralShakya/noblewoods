# One array in RTL against the engine

Dec 22 2026. The question: when the engine gives a time for a product on `nw45_vlsr_realistic`, would the hardware it describes take that time, and is 128x64 really the better shape?

I wrote one array with everything that feeds it, ran one expert layer and one dense product, and compared clocks. Prediction, committed first: [PREDICTIONS.md](../../repro/architecture_review/PREDICTIONS.md), part A.

## Result

Clocks for one of eight (or four) arrays, Qwen4-35B-A3B layer 0, 16 users. Error is engine / RTL - 1.

| | Engine 64x64 | RTL | Error | Engine 128x64 | RTL | Error |
|---|---:|---:|---:|---:|---:|---:|
| `experts.gate_up`, 26 experts of 2 tokens | 13,453 | 14,233 | -5.5% | 13,517 | 14,265 | -5.2% |
| `experts.gate_up`, 76 experts of 1 token | 39,053 | 41,056 | -4.9% | 39,117 | 41,060 | -4.7% |
| `experts.down`, 2 tokens | 6,797 | 7,285 | -6.7% | 6,861 | 7,338 | -6.5% |
| `experts.down`, 1 token | 19,597 | 20,649 | -5.1% | 19,661 | 20,691 | -5.0% |
| **All expert products** | 78,898 | 83,223 | **-5.2%** | 79,154 | 83,354 | **-5.0%** |
| **Dense, `in_proj_qkv`**, 2,048 x 8,192, 16 tokens | 16,385 | 17,084 | **-4.1%** | 8,388 | 8,684 | **-3.4%** |

| 128x64 over 64x64, whole chip | Engine | RTL |
|---|---:|---:|
| Expert products | 1.00 times faster | 1.00 |
| Dense product | 1.95 | 1.97 |

- **The ranking holds.** The taller array gains nothing on experts and about a factor of two on dense products, in the RTL as in the engine.
- **The engine is 3 to 7% fast on every row, by nearly the same amount for both shapes.**
- 786,432 finished sums were compared with exact products: none wrong. With the read-back distance below removed on purpose, all of the 6,656 checked are wrong, so the check can fail.

Carried to every product the arrays or the sums' SRAM limit, at 16 users: 302.8 tok/s becomes about 294 (64x64) and 349.2 about 340 (128x64). Those are the chip files of that day; with attention in overlapped blocks and fused stages in series they give 313.5 and 361.0. This extends two measured kinds of product to all of them.

## Where the clocks go

The time between two tiles is what the engine says: $\max\left(M,\ \tfrac{R}{r},\ \tfrac{2M}{a}\right)$ clocks, for $M$ tokens a tile, $R$ rows, $r$ rows loaded a clock and $a$ accesses to a column of sums a clock.
That is 8 clocks for the experts on both shapes, and 32 or 16 for the dense product. The rest is outside the formula:

| Extra clocks | Experts | Dense |
|---|---|---|
| Refresh gaps the weight buffer does not cover | 4.4% | 0 |
| Loader ramp, first request, last sums read out | 0.4 to 2.4% | 3.4 to 4.1% |

**Refresh.** The controller bus (1.13 TB/s) is slower than the HBM behind it, so the engine sees no cost from refresh. But all channels stop for 410 ns every 3.9 us, and the loaders use 0.68 TB/s. Riding out the gap takes
$410\ \text{ns} \times 0.68\ \text{TB/s} = 279\ \text{KB}$. The chip has 256 KiB, part of it still filling.

| Buffer, whole chip | All channels refresh together | Each on its own |
|---|---:|---:|
| 128 KiB | +10.4% | +94% |
| **256 KiB (the chip)** | **+4.7%** | **+23%** |
| 512 KiB | 0.0% | +0.1% |
| 1 or 2 MiB | 0.0% | +0.2% |

Extra clocks on 76 single-token experts, 64x64. So **512 KiB is enough either way at this chip's speed**. An earlier note asked for 2 MB; that was for the full HBM rate, which this bus cannot carry. At flip-flop density 256 KiB costs 19 mm2, so
the second half would cost about as much, and I have not checked that it fits. Per-bank refresh was not run.

## A rule the engine does not check

A sum cannot be read back until it has left the array and been written: a block's next tile must start at least $R + 2$ clocks after its last. Tiles of other blocks fill the wait, so $B$ blocks must take turns with

$$B \cdot \text{spacing} \ge R + 2.$$

At 8 clocks that is 9 blocks for 64 rows and **17 for 128**. One expert's first product has 16. A 128-row array must therefore interleave two experts, with both sets of activations at hand and
8.7 KB of sums. The compiler can do it, and the runs above do. A schedule that finishes one expert at a time would lose 2 clocks in 130; one that finishes one block at a time would take 130 clocks a tile, not 8.

## What is in the RTL

`repro/architecture_review/rtl/array_top.sv`: the mesh with two weight registers a cell and a travelling swap bit; the skewed loader (8 or 16 rows a clock); one SRAM column of sums for each mesh column with one access a macro a clock, and a flag that
goes up if a read and a write ever meet; the skewed activation feeder; and a ring that takes 256-byte stripes in any order. The array stalls as a whole when a weight group is late.
`harness.cpp` holds the program and the HBM model: 16 pseudochannels an array, 0.755 of the pin rate between refreshes, random extra delay, 100 ns of latency, then the bus.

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
| Experts 1 to 6% slower in RTL | 5.0 to 5.5% in total, one row 7% |
| Dense 1 to 3% slower | 3.5 to 4.3%: **miss**. Reading out the last sums was left out |
| 128x64: dense 1.9 to 2.0 times faster, experts within 4% | 1.97 and 1.00 |
| 128 rows need two experts interleaved | yes |
| 2 MB of buffer if channels refresh apart | 512 KiB: **miss**, wrong rate |

## Run it

```bash
python repro/architecture_review/array_rtl.py      # 2 minutes with the builds, then 30 seconds; needs verilator 5 and g++
python repro/architecture_review/buffer_rtl.py     # a minute
```
