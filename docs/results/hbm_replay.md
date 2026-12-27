# Weight streams replayed through Ramulator, with tiles that wait (Dec 26, 2026)

**Every figure is a simulation unless marked.** Ramulator 2.1's HBM4 model, 64 channels, drives a tile schedule through a finite buffer. No such chip or HBM4 part was measured. Predictions, committed first: [hbm_replay.md](../predictions/hbm_replay.md). Qwen4-35B-A3B, 16 users.

**D still gains over the baseline, but its buffer is too small, and with staggered refresh the gain on experts is gone.**

1. **Buffer for no stall:** 512 KiB for the baseline's experts, 640 KiB for D's with hashed banks, 768 KiB without. Both chips have 256 KiB. Dense products need 128 KiB (baseline) and 256 KiB (D), so the gain from the ports stands.
2. **At 256 KiB, all channels refreshing together,** experts take 9% more clocks on the baseline and 11 to 15% on D. The engine charges 6% and 8%: it is 3 to 7 points too kind. D keeps 1.59 to 1.62 times the baseline's tokens/s; the engine says 1.62.
3. **At 256 KiB, each channel refreshing at its own time,** the experts take 63% and 120% more. Both chips then run them equally slowly, and D's 1.62 falls to 1.31. At 1 MiB the loss is about 2% on both.
4. **D never takes 1.36 TB/s.** The bus from the controllers carries 0.90, so a tile takes 6 clocks and not 4. All buffers for D above are for 0.90. A bus wide enough for the loader would need 1 MiB.

## What sets the limit

All-bank refresh stops a channel for 490 ns every 3.9 us. A saturated channel in Ramulator delivers nothing for 532 ns, since its rows must be closed and opened again. The arrays go on for as long as the buffer lasts:

$$\text{buffer} \ge (t_{\text{gap}} + t_{\text{arrive}}) \times \text{rate}$$

| | Clocks a tile | Rate, TB/s | Estimate with 490 + 130 ns, KiB (analytical) | Replay, KiB |
|---|---:|---:|---:|---:|
| Baseline, dense | 32 | 0.17 | 103 | 128 |
| D, dense | 16 | 0.34 | 206 | 256 |
| Baseline, experts | 8 | 0.68 | 412 | 512 |
| D, experts, behind the bus | 6.03 | 0.90 | 546 | 640 |
| D, experts, no bus limit | 4.1 | 1.32 | 799 | 1,024 |

The replay ran only the sizes in the tables below, so its column is the first size that works, not the exact need. The estimate is a little low: it leaves out the 42 ns of closing and opening rows.
HBM's bandwidth is not the limit. A sequential stream gets 70% of the pins' 4.1 TB/s in our driver; the repository's stored Ramulator table says 68%.

When channels refresh at different times, some channel is always closed, and 256-byte stripes put every tile in many channels. The tiles wait for the slowest. A buffer that covers one gap covers this too.

## Extra clocks

Percent over the clocks with every weight there. "Spread": array $a$ starts its expert $a$ tiles later. "In step": all start at tile 0. "Page": the engine's address map. "Xor": the bank is XORed with three row bits.

| Extra clocks, % | 64 KiB | 128 KiB | 256 KiB | 384 KiB | 512 KiB | 640 KiB | 768 KiB | 1024 KiB | 1536 KiB | 2048 KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline, experts, spread, xor |  | 14.1 | 9.0 | 3.4 | 0.4 |  | 0.4 |  |  |  |
| Baseline, experts, spread, page |  | 14.6 | 9.4 |  | 0.4 |  | 0.4 |  |  |  |
| Baseline, experts, in step, page |  |  | 15.7 |  | 6.5 |  |  | 1.2 |  |  |
| Baseline, experts, spread, xor, **channels apart** |  |  | 63.3 |  | 1.7 |  |  | 1.7 |  |  |
| Baseline, dense | 7.1 | 0.2 | 0.2 |  |  |  |  |  |  |  |
| D, experts, spread, xor |  |  | 11.0 | 7.5 | 3.7 | 0.5 | 0.5 | 0.5 |  | 0.5 |
| D, experts, spread, page |  |  | 15.2 |  | 7.1 | 3.5 | 0.8 | 0.8 |  | 0.8 |
| D, experts, in step, page |  |  | 44.5 |  | 12.4 |  |  | 1.6 |  |  |
| D, experts, spread, xor, **channels apart** |  |  | 120.2 |  | 19.8 |  |  | 2.3 |  |  |
| D, dense | 13.3 | 6.7 | 0.4 |  |  |  |  |  |  |  |
| D, experts, spread, xor, no bus limit |  |  | 14.7 |  | 9.5 |  | 3.7 | 0.8 | 0.8 |  |
| Baseline, experts, spread, xor, **all 102 experts** |  |  | 8.4 |  | 0.0 |  |  |  |  |  |
| D, experts, spread, xor, **all 102 experts** |  |  | 12.0 |  |  |  |  | 0.0 |  |  |

- **In step is the trap.** Every expert is a 3 MiB record that starts in channel 0, so eight arrays in step read eight tiles from the same 8 of 64 channels. At 256 KiB that costs D 44% where a spread start costs 15%. The spread costs only a different start count for each array.
- **Bank conflicts.** An expert covers 24 pages in each pseudochannel, half of its 48 banks, so any two experts fall on the same banks or on the other half. That takes 4 points from D at 256 KiB, and moves the size it needs from 640 to 768 KiB. The baseline hardly notices.

## Against the engine

| Tokens/s, 16 users | Baseline | D | D over baseline |
|---|---:|---:|---:|
| Engine today, 256 KiB | 300.5 | 485.7 | 1.62 |
| Replay, 256 KiB, together, spread, xor | 297.2 | 480.4 | 1.62 |
| the same, page map | 296.8 | 471.9 | 1.59 |
| the same, in step | 290.3 | 420.2 | 1.45 |
| Replay, 256 KiB, channels apart, xor | 249.4 | 327.4 | **1.31** |
| Replay, enough buffer (512 and 640 KiB), together | 306.6 | 503.0 | 1.64 |

These are the engine's steps with only the time of the experts replaced. The analytic mapper made them (AccelForge was not installed here; it gives 305.6 and 491.3). Dense products keep the engine's time: at 256 KiB the replay adds under 0.5%.

**What it costs.** The engine prices the buffer in registers, 18.8 mm2 for 256 KiB (analytical estimate). D with 640 KiB uses about 808 of 840 mm2, with 768 KiB about 818, with 1 MiB about 836. So D's free area pays for its buffer, and little is left. For the split of the die: operand delivery is loader, bus **and** buffer, and D as written pays only for the first.

## What was replayed

- **Dense:** half of `in_proj_qkv`, 2,048 inputs by 8,192 outputs, 2,048 tiles of 4 KiB in the order they are used.
- **Experts:** 8 whole experts, one an array, each a 3 MiB record (512 tiles of the first product, 256 of the second). The engine counts 102 different experts a layer.
- **Whole layer:** all 102, see the last rows of the table. Which experts are picked is not in the engine; ours are 102 random ones. The whole layer loses 8.4% (baseline) and 12.0% (D) at 256 KiB, so the 8-expert runs stand for it.
- The address map is the engine's: 256-byte stripes over 128 pseudochannels, then 1 KiB pages. FR-FCFS, 128 reads queued a channel, open rows, stack-ID gap 3 clocks: the settings of the stored table.
- A chunk of weights is asked for when the buffer has room for it, and its room is free when the arrays take it. All eight arrays wait together. A tile also waits for the sum it adds to, 66 clocks.

## Not covered

- 60 ns of controller and wires is an assumption, on top of Ramulator's latency. With 0 ns in its place the loss at 256 KiB is 7% and 9% (baseline, D), with 120 ns 11% and 14%; at 512 and 640 KiB it stays under 2%.
- KV-cache reads, writes of results, and per-bank refresh. Per-bank refresh could remove most of the gap and was not run.
- One seed of picks. Dense products were run only with refresh together.
- Whether HBM4 controllers refresh together or apart is a design choice; the engine assumes together.
- Row timings are Ramulator's guesses at vendor values. D's ports and loader have no finished layout.
- The buffer's own ports and the order it gives bytes back in are assumed to keep up.

## Against the prediction

- **Right:** dense sizes; 512 KiB for the baseline's experts; D keeps its gain at 256 KiB with refresh together; 1 MiB without the bus limit.
- **Wrong:** D's experts need 640 to 768 KiB, not 1 MiB. Staggered refresh costs 63% and 120%, not 40% and 65%, and 2.3% on D at 1 MiB, not under 2%. Bank conflicts cost D 4 points, not under 1. The engine is 3 to 7 points off, not within 2.
- The repository's RTL found 41% for the baseline with staggered refresh, where this finds 63%. Not explained.

## Reproduce

```bash
sh physical/ramulator/install.sh              # once, about 80 s; needs cmake, g++ and Python's headers
python repro/hbm_replay/run.py inputs         # tiles, bytes, clock and bus from the engine
python repro/hbm_replay/run.py                # every run and the tables, about ten minutes on 4 cores
python repro/hbm_replay/run.py stream D experts 1000      # the address stream as CSV
```
