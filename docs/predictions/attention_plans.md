# Attention on our arrays: which plan, and why not the fastest

Written on 22 December 2026 at 9:15 PM Pacific, after reading the plans the mapper compares and before writing any code.

## What was read off first (not a prediction)

`nw45_vlsr_realistic`, Qwen3-8B, 16 users, 4,096 tokens, one layer. The mapper builds nine plans. Two matter:

| Plan | Array cycles | Alone | Local SRAM a wave, 8 arrays | Waves that fit in 2 MiB | Kernel |
|---|---:|---:|---:|---:|---:|
| All 4 queries of a key head together | 72,704 (the hand count's 65,536 and 32 drains of 224) | 438 us | 1.65 MB | 1 | 438 + 654 of SRAM port = 1,092 us |
| 2 and 2 | 145,408: every key is loaded twice | 876 us | 0.83 MB | 2 | 924 us |

One wave means the arrays wait while the softmax runs. Two waves overlap. So the mapper takes the plan that does the array work twice. With 4 arrays two waves of the first plan fit, and the kernel takes the same 926 us.

Each wave holds every score three times in 32 bits: the raw score, the exponential, the scaled score and later the probability. Each of these replaces the one before, element by element.

## Option: one score buffer, written in place

`choices: {score_buffers: in_place}`. Off by default. Port traffic, arithmetic and drains stay as they are; only the bytes held change, from three buffers to one.

| Qwen3-8B, 16 users, 4,096 tokens | Now | Predicted |
|---|---:|---:|
| Attention, a layer | 924 us | 700 us: the SRAM port's 654, and 1/16 of the stream and of the arrays |
| Tokens/s | 230.7 | 260 |
| Cache read a step | 19.3 GB | 9.66 GB |
| Energy a token | 287 mJ | 265 mJ |
| 4, 6, 8 arrays, attention a layer | 926, 1,226, 924 us | 926, 720, 700 us: never slower with more arrays |

- With `attention_folds: overlapped` as well: within 5% of either alone at 4,096 tokens, since the SRAM port is the limit in both.
- At 32,768 tokens the whole row does not fit in either form, so only `overlapped` helps there.
- 1 user: under 3%, because one wave of 8 arrays holds all the work. 64 users: the same share as 16.
- Qwen4-35B-A3B gains less, under 5%: a quarter of its layers have attention.
