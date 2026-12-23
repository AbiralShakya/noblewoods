# Attention on our arrays: the best plan was not on the list

Prediction, written first: [attention_plans.md](../predictions/attention_plans.md). Everything is modelled, at 45 nm and 25 C.

**By hand.** Qwen3-8B, 16 users, 4,096 tokens: a layer has 65,536 tiles of 64 x 32. With 8 rows loaded a cycle a tile takes 8 cycles, so 8 arrays need 65,536 cycles: 395 us at 166 MHz. The engine took 876 us.

**The mapper does pick the fastest legal plan.** The plan of the hand count was legal and slower, because of 2 MiB of SRAM:

| Plan, 8 arrays | Array cycles | SRAM a wave | Waves in flight | Arrays | Kernel | HBM read a layer |
|---|---:|---:|---:|---:|---:|---:|
| The 4 query heads that share a key head, together | 72,704 | 1.65 MB | 1: arrays, then softmax | 438 us | 1,092 us | 0.27 GB |
| Two and two: each key is loaded twice | 145,408 | 0.83 MB | 2, overlapped | 876 us | **924 us, chosen** | 0.54 GB |
| Together, in key blocks, draining after every 32 keys | 552,960 | 0.98 MB | 2 | 3,332 us | 3,562 us | 0.27 GB |
| Together, in key blocks, `attention_folds: overlapped` | 79,846 | 1.05 MB | 2 | 481 us | **688 us** | 0.27 GB |
| Together, one score buffer, `score_buffers: in_place` | 72,704 | 0.60 MB | 2 | 438 us | 704 us | 0.27 GB |

- Heads are spread over all 8 arrays in every plan. None stands idle.
- 72,704 is the hand count and 32 drains of 224 cycles, 11% more.
- **4 arrays take as long as 8** (926 us): half the waves need half the SRAM, so two waves of the first plan fit. **6 arrays are slower than 4** (1,226 us): they fall back to two and two, and 256 half groups leave the last wave of 43 mostly empty.
- What limits attention next is the SRAM port: 103 bytes for every score. About 20 of them write the running maximum and sum back to SRAM, which lane registers could hold.

## The whole step

`nw45_vlsr_realistic`, decode, 4,096 tokens. "Now" is the file as it was; "overlapped" also has `fused_stages: in_series`, which adds nothing to Qwen3-8B here.

| | Users | 64x64, now | 64x64, overlapped | 128x64, now | 128x64, overlapped |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B, tok/s (mJ a token) | 1 | 63.8 (1,031) | 66.8 (1,009) | 55.5 (1,166) | 55.5 (1,166) |
| | 16 | 230.7 (287) | **263.0 (232)** | 328.5 (218) | 328.5 (218) |
| | 64 | 236.1 (270) | **270.4 (215)** | 358.6 (194) | 358.6 (194) |
| Qwen4-35B-A3B, tok/s (mJ a token) | 1 | 115.4 (510) | 118.9 (502) | 120.7 (500) | 124.4 (492) |
| | 16 | 302.8 (184) | 313.5 (180) | 349.2 (170) | 361.0 (167) |
| | 64 | 367.3 (139) | 382.6 (136) | 443.6 (124) | 462.2 (122) |

- Four 128x64 arrays gain nothing on Qwen3-8B: two waves of the good plan already fit.
- At one user eight 64x64 arrays beat four of 128x64 on Qwen3-8B. The advice for taller arrays holds from 16 users up.
- `in_place` instead of `overlapped`: 260.6 tok/s and 231 mJ at 16 users. With both: 263.0.

## Predictions, kept

- Right: 704 us (700 predicted), 260.6 tok/s (260), the cache read once, no gain from both at 4,096 tokens.
- Wrong: the energy. 231 mJ a token, not 265. I counted the HBM reads and forgot that a shorter step leaks less.
- Wrong: one user gains 5% on Qwen3-8B with `overlapped`, where I said under 3%.
- Right: Qwen4-35B-A3B gains under 5%.

## Against the array in RTL

[array_rtl.md](array_rtl.md) ran products with weights, not attention. Two of its findings carry over.

- The engine is 3 to 7% fast on every product it ran. Nothing here corrects for that.
- **A rule the engine does not check: a sum cannot be read back for R + 2 clocks.** The score product is safe, with 128 blocks of keys to take turns. The value product is not. Each of its 4 output blocks takes 64 tiles in a row on 64 rows (32 on 128 rows), 8 clocks apart, so the same sums come round after 32 clocks and need 66 (130 on 128 rows).

By hand, in clocks a wave:

| | Engine | Chain of read-backs, one sum a block |
|---|---:|---:|
| 64x64: 512 tiles of 8 | 4,096 | 63 x 66 = 4,158 |
| 128x64: 256 tiles of 8 | 2,048 | 31 x 130 = 4,030 |

With two waves in flight the next wave's scores fill the gaps, which is enough on 64 rows (1.5% over) and **not on 128, where attention's array time would double**. The way out is to keep several sums for each output block and add them at the end: 2 on 64 rows, 5 on 128, 512 bytes each. A compiler can do it. The engine neither requires it nor charges it, and it has not been run in RTL.

## Should the default change?

For it: the mapper still takes the fastest plan, no point below got slower, and the extra partial sums are charged (a few hundred bytes a bank). A chip's own compiler would use them. At 32,768 tokens the default is 15.1 tokens/s and `overlapped` 68.2, on Qwen3-8B with 16 users.
Against it: the overlapped key-block plans replace the draining ones, so a wave that only just fits twice could lose its partner to the extra sums (not seen here; keeping both kinds on the list would rule it out). Every published number of an array chip with attention moves, and attention has not been run in RTL.

`score_buffers: in_place` stays an option. It helps a chip that cannot have the first, and adds 0 to 1% to one that has it.

```yaml
choices: {attention_folds: overlapped}          # and score_buffers: in_place
```
