# Scaling tables on `nw45_vlsr_realistic`

**These are estimates, and they do not support choosing a network.** Two inputs decide the result and neither was measured:

- **The all-to-all is modelled from an all-reduce curve.** We have found no published all-to-all on this network. Under *GB200 latency*, sending S bytes to N chips costs what the published
  all-reduce of S / N bytes costs. Under *A100 latency* it is our fit to runs on 2 to 4 GPUs, carried to more. Every `ep` row rests on one of these.
- **The switch's power is scaled from another product.** NVIDIA does not publish it for this switch. We take the 747 W of a Quantum-2 InfiniBand switch (QM9700) by its number of lanes: 374 W a chip, and it could be half
  or one and a half times that. Every joule a token with a network in it rests on this.

Everything is an estimate: no rack ran this, and our chip does not exist. **Every row comes from one engine and one chip file**, one chip and rank alike: made 2026-12-26 by `python repro/arch_scale.py --chip realistic --simulate`,
engine behaviour 11, commit fbea939, accelforge. Efficiency is tokens a second over N times those of one chip in the same column of the same table. Above 100% means that N chips hold N
batches and each reads fewer experts for more tokens; it is a bigger batch, not a better network.

Reading: [link_physics.md](link_physics.md), section 3. The other chip: [arch_scale_tables.md](arch_scale_tables.md).

### Decode, batch 16 (per chip for ep), 4,096 tokens, in-switch reduction, full NVLink-5 port

| model | split | one chip ms | chip ms, rack's rule | chip ms, own graph | network ms, A100 / GB200 | efficiency today | own graph, A100 latency | own graph, GB200 latency | J/token, one chip | J/token, full port | J/token, 1/8 port |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | tp 8 | 61.31 | 7.66 | 9.60 | 1.00 / 0.21 | 89% | 72% (67% to 74%) | 78% (77% to 78%) | 0.241 | 1.471 | 0.513 |
| Qwen3-8B (dense, GQA) | tp 16 | 61.31 | 3.83 | 8.21 | 1.00 / 0.32 | 79% | 42% (38% to 43%) | 45% (44% to 45%) | 0.241 | 2.321 | 0.855 |
| Qwen3-8B (dense, GQA) | tp 32 | 61.31 | 1.92 | 6.27 | 1.00 / 0.45 | 66% | 26% (24% to 27%) | 29% (27% to 29%) | 0.241 | 3.667 | 1.201 |
| Qwen3.5-2B (dense, GDN hybrid) | tp 8 | 12.64 | 1.58 | 3.31 | 0.66 / 0.12 | 71% | 40% (35% to 41%) | 46% (45% to 46%) | 0.046 | 0.506 | 0.171 |
| Mixtral-8x7B (8 experts, GQA) | tp 8 | 107.17 | 13.40 | 14.77 | 0.88 / 0.19 | 94% | 86% (82% to 87%) | 90% (89% to 90%) | 0.476 | 2.328 | 0.866 |
| Mixtral-8x7B (8 experts, GQA) | tp 16 | 107.17 | 6.70 | 9.82 | 0.88 / 0.28 | 88% | 63% (59% to 64%) | 66% (65% to 67%) | 0.476 | 2.860 | 1.123 |
| Mixtral-8x7B (8 experts, GQA) | ep 8 | 107.17 | 107.17 | 103.64 | 3.03 / 0.17 | 97% | 100% (98% to 101%) | 103% (103% to 103%) | 0.476 | 1.920 | 0.650 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | 52.35 | 6.54 | 15.21 | 1.10 / 0.20 | 86% | 40% (38% to 41%) | 42% (42% to 43%) | 0.187 | 2.262 | 0.754 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | 52.35 | 3.27 | 13.05 | 1.10 / 0.27 | 75% | 23% (22% to 23%) | 25% (24% to 25%) | 0.187 | 3.576 | 1.282 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 8 | 52.35 | 52.35 | 38.83 | 3.80 / 0.21 | 93% | 123% (115% to 125%) | 134% (134% to 134%) | 0.187 | 0.721 | 0.245 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 16 | 52.35 | 52.35 | 38.46 | 7.29 / 0.24 | 88% | 114% (102% to 118%) | 135% (135% to 135%) | 0.187 | 0.651 | 0.235 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 32 | 52.35 | 52.35 | 38.46 | 14.27 / 0.32 | 79% | 99% (82% to 105%) | 135% (134% to 135%) | 0.187 | 0.650 | 0.205 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 64 | 52.35 | 52.35 | 38.46 | 28.22 / 0.46 | 65% | 79% (59% to 85%) | 135% (133% to 135%) | 0.187 | 0.651 | 0.190 |
| Qwen4, all attention | tp 8 | 60.11 | 7.51 | 22.03 | 1.10 / 0.20 | 87% | 32% (31% to 33%) | 34% (34% to 34%) | 0.210 | 3.247 | 1.072 |
| Qwen4, all attention | tp 16 | 60.11 | 3.76 | 20.86 | 1.10 / 0.27 | 77% | 17% (16% to 17%) | 18% (18% to 18%) | 0.210 | 5.642 | 1.999 |
| Qwen4, all attention | ep 64 | 60.11 | 60.11 | 46.22 | 28.22 / 0.46 | 68% | 81% (62% to 87%) | 129% (128% to 129%) | 0.210 | 0.781 | 0.228 |
| Qwen4, one residual stream | tp 8 | 49.04 | 6.13 | 11.32 | 1.10 / 0.20 | 85% | 49% (46% to 50%) | 53% (53% to 53%) | 0.177 | 1.698 | 0.572 |
| Qwen4, one residual stream | tp 16 | 49.04 | 3.07 | 9.72 | 1.10 / 0.27 | 74% | 28% (26% to 29%) | 31% (30% to 31%) | 0.177 | 2.678 | 0.957 |
| Qwen4, one residual stream | ep 64 | 49.04 | 49.04 | 35.15 | 28.22 / 0.46 | 63% | 77% (58% to 85%) | 138% (136% to 138%) | 0.177 | 0.596 | 0.174 |

### 128 requests: one chip, or 8 chips that split the experts (1/8 port, GB200 latency)

|  | step ms | tok/s per chip | chips J/token | HBM GB per chip per step |
|---|---|---|---|---|
| 1 chip, batch 128 | 301.93 | 424 | 0.116 | 58.9 |
| 8 chips, batch 16 each | 39.29 | 407 | 0.127 | 9.4 |
| 1 chip, batch 16 | 52.35 | 306 | 0.187 | 18.2 |

### What a rank repeats under tensor parallelism (ms on one chip, then on each rank)

| model | chips | r | chip time over ideal | hyper-connections | attention over the KV cache | router | expert combine | indexer | norms, residual adds | recurrent state | expert reads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | 16 | 7.6% | 114% |  | 26.25 to 4.21 |  |  |  | 0.67 to 0.55 |  |  |
| Qwen3.5-2B (dense, GDN hybrid) | 8 | 15.6% | 109% |  | 1.86 to 1.23 |  |  |  | 0.29 to 0.22 | 2.22 to 0.29 |  |
| Mixtral-8x7B (8 experts, GQA) | 16 | 3.1% | 47% |  | 23.33 to 3.74 | 0.24 to 0.24 | 0.14 to 0.14 |  | 0.47 to 0.47 |  |  |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | 16 | 19.9% | 299% | 5.56 to 5.57 | 6.30 to 2.62 | 0.53 to 0.53 | 0.28 to 0.28 | 0.28 to 0.24 | 0.31 to 0.05 | 6.95 to 0.46 |  |
| Qwen4, all attention | 16 | 30.4% | 455% | 5.13 to 5.48 | 25.03 to 10.47 | 0.53 to 0.53 | 0.29 to 0.29 | 1.09 to 0.97 | 0.21 to 0.05 |  |  |
| Qwen4, one residual stream | 16 | 14.5% | 217% | 2.33 to 2.33 | 6.30 to 2.62 | 0.53 to 0.53 | 0.28 to 0.28 | 0.28 to 0.24 | 0.31 to 0.05 | 6.95 to 0.46 |  |

### Chip count where the network takes as long as the chip

| model | split | latency | hand formula | model |
|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | tp, ring | a100 | 16.3 | 16.6 |
| Qwen3-8B (dense, GQA) | tp, ring | gb200 | 31.7 | 31.6 |
| Qwen3-8B (dense, GQA) | tp, switch | a100 | never | above 32 |
| Qwen3-8B (dense, GQA) | tp, switch | gb200 | never | above 32 |
| Qwen3.5-2B (dense, GDN hybrid) | tp, ring | a100 | above 8 | above 8 |
| Qwen3.5-2B (dense, GDN hybrid) | tp, ring | gb200 | above 8 | above 8 |
| Qwen3.5-2B (dense, GDN hybrid) | tp, switch | a100 | never | above 8 |
| Qwen3.5-2B (dense, GDN hybrid) | tp, switch | gb200 | never | above 8 |
| Mixtral-8x7B (8 experts, GQA) | tp, ring | a100 | above 16 | above 16 |
| Mixtral-8x7B (8 experts, GQA) | tp, ring | gb200 | above 16 | above 16 |
| Mixtral-8x7B (8 experts, GQA) | tp, switch | a100 | never | above 16 |
| Mixtral-8x7B (8 experts, GQA) | tp, switch | gb200 | never | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp, ring | a100 | above 16 | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp, ring | gb200 | above 16 | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp, switch | a100 | never | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp, switch | gb200 | never | above 16 |
| Qwen4, all attention | tp, ring | a100 | above 16 | above 16 |
| Qwen4, all attention | tp, ring | gb200 | above 16 | above 16 |
| Qwen4, all attention | tp, switch | a100 | never | above 16 |
| Qwen4, all attention | tp, switch | gb200 | never | above 16 |
| Qwen4, one residual stream | tp, ring | a100 | above 16 | above 16 |
| Qwen4, one residual stream | tp, ring | gb200 | above 16 | above 16 |
| Qwen4, one residual stream | tp, switch | a100 | never | above 16 |
| Qwen4, one residual stream | tp, switch | gb200 | never | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep, all-to-all | a100 | above 64 | above 64 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep, all-to-all | gb200 | above 64 | above 64 |

### Ring, tree and in-switch reduction

| model | split | reduction | network ms, A100 | network ms, GB200 | efficiency, A100 | efficiency, GB200 |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | ring | 4.35 | 1.85 | 33% | 38% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | tree | 2.19 | 1.90 | 38% | 38% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | switch | 1.10 | 0.20 | 40% | 42% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | ring | 8.68 | 3.54 | 15% | 20% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | tree | 2.73 | 3.67 | 21% | 20% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | switch | 1.10 | 0.27 | 23% | 25% |
| Qwen3-8B (dense, GQA) | tp 32 | ring | 15.60 | 6.38 | 9% | 15% |
| Qwen3-8B (dense, GQA) | tp 32 | tree | 2.95 | 6.51 | 21% | 15% |
| Qwen3-8B (dense, GQA) | tp 32 | switch | 1.00 | 0.45 | 26% | 29% |

### Port size, GB200 latency

| model, split | port | switches | switch ports used | step ms | chips J/token | switches J/token | idle lanes J/token | lanes busy | total J/token |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 1 | 5 | 288/320 | 15.41 (+0.0%) | 0.382 | 1.799 | 0.0815 | 0.02% | 2.262 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.5 | 3 | 144/192 | 15.42 (+0.0%) | 0.382 | 1.080 | 0.0408 | 0.04% | 1.502 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.25 | 2 | 72/128 | 15.43 (+0.1%) | 0.382 | 0.720 | 0.0204 | 0.08% | 1.122 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.125 | 1 | 40/64 | 15.45 (+0.2%) | 0.382 | 0.361 | 0.0113 | 0.15% | 0.754 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.0625 | 1 | 24/64 | 15.48 (+0.5%) | 0.383 | 0.361 | 0.0068 | 0.30% | 0.751 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 1 | 9 | 576/576 | 13.32 (+0.0%) | 0.637 | 2.798 | 0.1409 | 0.02% | 3.576 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.5 | 5 | 288/320 | 13.32 (+0.0%) | 0.638 | 1.555 | 0.0705 | 0.04% | 2.263 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.25 | 3 | 144/192 | 13.33 (+0.1%) | 0.638 | 0.934 | 0.0352 | 0.09% | 1.607 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.125 | 2 | 80/128 | 13.35 (+0.3%) | 0.639 | 0.623 | 0.0196 | 0.17% | 1.282 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.0625 | 1 | 48/64 | 13.39 (+0.5%) | 0.640 | 0.313 | 0.0118 | 0.35% | 0.965 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 1 | 36 | 2304/2304 | 38.92 (+0.0%) | 0.114 | 0.511 | 0.0257 | 0.06% | 0.651 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.5 | 18 | 1152/1152 | 38.96 (+0.1%) | 0.114 | 0.256 | 0.0129 | 0.12% | 0.383 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.25 | 9 | 576/576 | 39.04 (+0.3%) | 0.115 | 0.128 | 0.0064 | 0.23% | 0.249 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.125 | 5 | 320/320 | 39.21 (+0.7%) | 0.115 | 0.072 | 0.0036 | 0.47% | 0.190 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.0625 | 3 | 192/192 | 39.54 (+1.6%) | 0.116 | 0.043 | 0.0022 | 0.93% | 0.161 |
| Qwen3-8B (dense, GQA), tp 32 | 1 | 18 | 1152/1152 | 6.72 (+0.0%) | 0.702 | 2.823 | 0.1421 | 0.08% | 3.667 |
| Qwen3-8B (dense, GQA), tp 32 | 0.5 | 9 | 576/576 | 6.73 (+0.1%) | 0.702 | 1.413 | 0.0711 | 0.16% | 2.187 |
| Qwen3-8B (dense, GQA), tp 32 | 0.25 | 5 | 288/320 | 6.74 (+0.4%) | 0.704 | 0.787 | 0.0356 | 0.31% | 1.527 |
| Qwen3-8B (dense, GQA), tp 32 | 0.125 | 3 | 160/192 | 6.78 (+0.9%) | 0.706 | 0.475 | 0.0198 | 0.62% | 1.201 |
| Qwen3-8B (dense, GQA), tp 32 | 0.0625 | 2 | 96/128 | 6.85 (+1.9%) | 0.712 | 0.320 | 0.0120 | 1.22% | 1.044 |

### Copper or co-packaged optics (pJ/bit)

| lane | both hosts, at 53 GHz | copper reach m | 0.5 m | 1 m | 2 m | 3 m | loss budget |
|---|---|---|---|---|---|---|---|
| 100 Gb/s | 8 dB | 4.31 | copper 1.31 | copper 1.43 | copper 1.67 | copper 1.90 | 802.3ck CR channel loss |
| 100 Gb/s | 16 dB | 3.16 | copper 1.58 | copper 1.70 | copper 1.94 | copper 2.18 | 802.3ck CR channel loss |
| 200 Gb/s | 8 dB | 1.48 | copper 1.69 | copper 1.90 | optics 5.70 | optics 5.70 | official COM code at 3 dB |
| 200 Gb/s | 16 dB | 0.45 | optics 5.70 | optics 5.70 | optics 5.70 | optics 5.70 | official COM code at 3 dB |
| 400 Gb/s | 8 dB | 0.18 | optics 5.70 | optics 5.70 | optics 5.70 | optics 5.70 | EXTRAPOLATED from 100 and 200 Gb/s; 200 Gb/s budget assumed |
| 400 Gb/s | 16 dB | 0.00 | optics 5.70 | optics 5.70 | optics 5.70 | optics 5.70 | EXTRAPOLATED from 100 and 200 Gb/s; 200 Gb/s budget assumed |

### 64 chips, every lane on: links against switches

|  | pJ/bit | kW, full port | J/token, full port | J/token, one-eighth port |
|---|---|---|---|---|
| copper, 200 Gb/s at 1 m | 1.90 | 1.75 | 0.0667 | 0.0083 |
| co-packaged optics | 5.70 | 5.25 | 0.1997 | 0.0250 |
| the switches themselves |  | 13.45 | 0.5111 | 0.0710 |

### Qwen4 beyond one switched domain

| split | network | chip ms | network ms | of it between domains (bytes alone) | efficiency | with bytes alone between domains | J/token |
|---|---|---|---|---|---|---|---|
| ep 8 | dgx_h100_nvswitch, 1 domain(s) | 38.83 | 0.25 |  | 134% (133% to 134%) | 134% | 0.595 |
| ep 64 | dgx_h100_nvswitch, 8 domain(s) | 38.46 | 28.84 | 25.08 (0.66) | 78% (58% to 85%) | 122% | 1.160 |
| ep 128 | dgx_h100_nvswitch, 16 domain(s) | 38.13 | 56.79 | 53.03 (0.71) | 55% (38% to 62%) | 123% | 1.793 |
| ep 256 | dgx_h100_nvswitch, 32 domain(s) | 38.13 | 112.63 | 108.86 (0.73) | 35% (22% to 41%) | 123% | 2.831 |
| dp 72 | nvl72, 1 domain(s) | 52.35 | 0.00 |  | 100% (100% to 100%) | 100% | 0.917 |
| dp 144 | nvl72, 2 domain(s) | 52.35 | 0.00 | 0.00 (0.00) | 100% (100% to 100%) | 100% | 1.166 |
| pp 8 | nvl72, 1 domain(s) | 52.35 | 0.01 |  | 100% (100% to 100%) | 100% | 0.985 |
| pp 32 | nvl72, 1 domain(s) | 52.35 | 0.04 |  | 100% (100% to 100%) | 100% | 0.909 |
