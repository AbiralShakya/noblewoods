# Predictions, written before each run (Dec 22 2026, evening)

## A. One array in RTL: mesh, skewed loader, partial-sum SRAM, activation feeder, HBM stripes

Chip: `nw45_vlsr_realistic` (64x64, 8 rows a clock, 8 arrays) and the same with 128x64 (16 rows, 4 arrays). One array clock is 6.03 ns.
SRAM: 256 one-access ports of 8 bytes a chip, so one 4-byte access a column a clock on 64x64 and two on 128x64.

By hand, the clocks from one tile to the next are `max(M, R / rows per clock, 2 M / accesses per column)` for M tokens a tile.

| | M | 64x64 | 128x64 |
|---|---|---|---|
| Expert products, 16 users | 1 or 2 | 8 | 8 |
| Dense products, 16 users | 16 | 32 | 16 |

- An output block cannot be read back until its last sum has left the array: at least R + 2 clocks. Tiles of B different blocks must be interleaved, with B x spacing > R + 2.
  With one expert's 16 blocks at 8 clocks that is 128 clocks, enough for 64 rows and 2 short for 128. I expect 128x64 to need blocks of two experts interleaved.
- RTL against the engine, whole operations: expert products 1 to 6% slower, dense product 1 to 3% slower. The extra is the ramp, the drain and refresh gaps the buffer does not cover.
- Ranking: dense 1.9 to 2.0 times faster per chip on 128x64; experts within 4% of each other.

## B. `vlsr compare`

128x64 over 64x64 on the realistic chip: +5, +15, +21% at 1, 16 and 64 users. I expect tied, likely, clear. The two differ in arrays, SRAM traffic and bus use.

## C. Shared SRAM and the HBM buffer

- Taking the 16 MiB away sends the recurrent state and activations to HBM. At 16 users the state (1 GiB) already lives there, so I expect under 3% in speed and under 3% in energy, against about 196 mm2.
  At one user the state is 63 MB, also too large, so under 5%.
- Independent refresh, all-bank, 410 ns: about 2 MB of buffer to keep the full rate; with per-bank refresh far less, under 256 KB.

## D. Attacks

- One HBM stack for Qwen3-8B: holds on the realistic chip because the bus (1.13 TB/s) is below one stack's delivered rate (1.39 TB/s at 0.68 of the pins). It should break when the controller queues 64
  requests in place of 128 (0.57 of the pins, 1.17 TB/s: a 3% margin), and on the published chip (4.08 TB/s bus) one stack should lose 35 to 50%.
- Torus: the ratio of 4.7 is mostly switch power at a full port. With 18 switches and an eighth of the port I expect the ratio to fall below 1.5, and the sign to survive.

## E. Eight accelerators, MLPerf Inference llama3.1-8b Offline

Numbers: `blind_predictions.json`, from the engine on `origin/main` at 728e79d (with decode attention still charged as a sum of its parts), committed before any result but one was read.

- **Not blind:** while looking for the files I saw one B200 result for this benchmark, 160,403 tok/s for eight (20,050 each), and v5.1/v6.0 results for Llama-2-70B. Nothing here was changed after that except one mistake found by hand
  before any run was scored: graphics Blackwell SMs do FP4 at 2,048 multiply-adds a clock, not 4,096 (NVIDIA's 4 PFLOPS counts sparsity).
- Best result of each accelerator is the measured value, since submissions differ in tuning. H100 and L40S were submitted with vLLM only, the rest with TensorRT-LLM.
- I expect the order right in at least 25 of 28 pairs, ratios between machines off by about x1.3, and every speed too high by 1.2 to 1.6, since the engine has no scheduler, no idle batch slots and no request arrival.
