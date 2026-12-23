# Prediction: how architectures scale from 1 to 72 chips and beyond

Written before any multi-chip run. Inputs already known: each model's one-chip step on `nw45_vlsr` (fast mode, decode, batch 16,
4,096 tokens) with its time by operation, and the published all-reduce curves in `data/rack/gb200_allreduce.json`.

## 1. What tensor parallelism leaves on every chip

The builder repeats norms, residual adds, hyper-connection mixing, the router, the expert combine and the attention indexer on every
rank. Their one-chip time over the step is the replicated share r. One rank then takes `T(N) = C (r + (1 - r) / N)`.

| model | C (ms) | replicated (ms) | r | T(8) | T(16) | ideal T(16) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B (dense, GQA) | 22.14 | 0.27 | 1.2% | 3.0 | 1.63 | 1.38 |
| Qwen3.5-2B (dense, Gated DeltaNet hybrid; 8 heads) | 5.35 | 0.10 | 1.9% | 0.76 | | |
| Mixtral-8x7B (8 large experts, GQA) | 65.67 | 0.44 | 0.7% | 8.6 | 4.5 | 4.10 |
| Qwen4-35B-A3B (256 experts, hybrid, 4 residual streams) | 25.64 | 3.2 | 12.5% | 6.0 | 4.6 | 1.60 |
| Qwen4, all attention | 30.45 | 3.6 | 11.8% | 7.0 | 5.3 | 1.90 |
| Qwen4, one residual stream | 24.18 | 1.75 | 7.2% | 4.5 | 3.1 | 1.51 |

Likely miss: at 16 chips an expert's 512-wide layer is 32 wide on 64-wide arrays, so expert products stop shrinking.

## 2. Expert parallelism reads each expert once for the whole group

At batch 16 one chip touches 256 (1 - (31/32)^16) = 102 experts per layer for 128 assignments. With N chips the group brings 16 N
tokens and each chip owns 256/N experts, so it reads `(256/N)(1 - (31/32)^(16N))`: 31.5 at 8 and 4 at 64. The expert read is 8.70 of
Qwen4's 25.64 ms and scales with that. Fewer experts with more rows each also use the arrays better (about 1 ms at 64).

| | chip step, today's rule | predicted | HBM bytes per step |
|---|---:|---:|---:|
| Qwen4, 8 chips | 25.64 | 19.0 | 18.3 to 9.4 GB |
| Qwen4, 64 chips | 25.64 | 16.3 | 18.3 to 5.9 GB |
| Mixtral, 8 chips | 65.67 | about 25 | 63 to about 14 GB |

So per-chip throughput rises above the one-chip value before the network is counted. Chip energy per token at 64: 35-40% lower.

## 3. Where the network overtakes the chip

L collectives per step (two per layer), latency a0 + a1 (N - 1) for a ring, constant for in-switch reduction.

- In-switch: `N* = (1 - r) C / (T_net - r C)`; never, if the replicated work r C is larger than T_net.
- Ring: `L a1 N^2 + (L (a0 - a1 + 2 S / (eta B)) - r C) N - (1 - r) C = 0`; for small r, `N* = sqrt(C / (L a1))`.
- Expert parallel: `N* = 1 + (T_chip(N*) / L - a0) / a1`.

| | A100 terms, ring | A100 terms, in-switch | GB200 published, ring | GB200, in-switch |
|---|---:|---:|---:|---:|
| Qwen4, tensor | 10.0 | never | 19.7 (over 16 heads) | never |
| Qwen3-8B, tensor | 6.9 | 30 | 11.1 | 93 (over 32 heads) |
| Qwen3.5-2B, tensor | 4.2 | 9.3 (over 8 heads) | | |
| Mixtral, tensor | 12.8 | 151 (over 32 heads) | | |
| Qwen4, expert | 37 | | beyond 64 | |

## 4. Our 4-GPU latency against 64 published GPUs (seen before writing this; a check, not a prediction)

Ring at 64 KiB: ours over published 2.29, 2.37, 2.34, 2.41, 2.44, 2.47 at 2, 4, 8, 16, 32, 64 GPUs.

Expert parallelism at 64 chips: our all-to-all term extrapolates to 353 us each. ASSUMPTION for the published option: an all-to-all of S
bytes costs what the paper's one-shot unicast all-reduce of S/N bytes costs, since both have every GPU write that much to every
peer and wait for every flag. That is 7.6 us. Predicted Qwen4 step at 64 chips: 44.6 ms on A100 terms (57% efficiency), 16.9 ms on
GB200 terms (152%).

## 5. Port, energy, idle lanes (64 chips, expert parallel, GB200 terms)

Full port: 36 switches x 373.5 W x 16.9 ms / 1,024 tokens = 0.22 J/token, against 0.075 for the chips; total about 0.32. Lanes carry
0.3% of what they could. One-eighth port: 5 switches, about 0.13 J/token, step 3.5% longer (more than the 1.1% found with the slow
latency, because the bytes now weigh more).

## 6. Copper's reach by lane rate

From the Amphenol cable files already in `data/serdes/ieee_channels.json`, read at 26.6 GHz: 4.3 dB/m, 5.1 dB connectors, hosts 0.61 of
their 53 GHz loss.

| lane | budget | reach, light to heavy hosts |
|---|---|---|
| 100 Gb/s | 28.5 dB (802.3ck CR channel, diminico_3ck_01_1119) | 4.3 to 3.2 m; the standard's own objective is 2 m with its heavier hosts |
| 200 Gb/s | 26.5 dB (our COM result) | 1.48 to 0.47 m |
| 400 Gb/s | 26.5 dB, loss extrapolated as a sqrt(f) + b f: EXTRAPOLATED | about 0.3 m or none |

## 7. Training (EXTRAPOLATED), 8, 64, 512 chips in 8-chip domains with one 400 Gb/s port each

Gradient all-reduce, hierarchical. With G bytes: inside 8, 2(7/8) G / (0.601 x 450 GB/s). Beyond, the cross-domain part is
2 (m-1)/m (G/8) / (0.601 x 50 GB/s), which stops growing with m. So sync time about doubles from 8 to 64 chips and rises only about 6%
from 64 to 512. A pipeline of 8 stages with 8 microbatches loses 7/8 of a pass-pair's time to filling and draining.

Range on every network time: measured / fitted on the held-out A100 all-reduce points spans 0.81 to 1.77.
