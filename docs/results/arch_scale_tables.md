# Scaling tables on `nw45_vlsr_fast`

**These are estimates, and they do not support choosing a network.** Two inputs decide the result and neither was measured:

- **The all-to-all is modelled from an all-reduce curve.** We have found no published all-to-all on this network. Under *GB200 latency*, sending S bytes to N chips costs what the published
  all-reduce of S / N bytes costs. Under *A100 latency* it is our fit to runs on 2 to 4 GPUs, carried to more. Every `ep` row rests on one of these.
- **The switch's power is scaled from another product.** NVIDIA does not publish it for this switch. We take the 747 W of a Quantum-2 InfiniBand switch (QM9700) by its number of lanes: 374 W a chip, and it could be half
  or one and a half times that. Every joule a token with a network in it rests on this.

Everything is an estimate: no rack ran this, and our chip does not exist. **Every row comes from one engine and one chip file**, one chip and rank alike: made 2026-12-26 by `python repro/arch_scale.py --simulate`,
engine behaviour 11, commit fbea939, accelforge. Efficiency is tokens a second over N times those of one chip in the same column of the same table. Above 100% means that N chips hold N
batches and each reads fewer experts for more tokens; it is a bigger batch, not a better network.

Reading: [arch_scale.md](arch_scale.md). The other chip: [arch_scale_tables_realistic.md](arch_scale_tables_realistic.md).

### Decode, batch 16 (per chip for ep), 4,096 tokens, in-switch reduction, full NVLink-5 port

| model | split | one chip ms | chip ms, rack's rule | chip ms, own graph | network ms, A100 / GB200 | efficiency today | own graph, A100 latency | own graph, GB200 latency | J/token, one chip | J/token, full port | J/token, 1/8 port |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | tp 8 | 22.14 | 2.77 | 3.84 | 1.00 / 0.21 | 74% | 57% (49% to 60%) | 68% (66% to 69%) | 0.161 | 0.682 | 0.288 |
| Qwen3-8B (dense, GQA) | tp 16 | 22.14 | 1.38 | 2.76 | 1.00 / 0.32 | 58% | 37% (31% to 39%) | 45% (42% to 46%) | 0.161 | 0.915 | 0.390 |
| Qwen3-8B (dense, GQA) | tp 32 | 22.14 | 0.69 | 2.15 | 1.00 / 0.45 | 41% | 22% (18% to 23%) | 27% (23% to 28%) | 0.161 | 1.532 | 0.585 |
| Qwen3.5-2B (dense, GDN hybrid) | tp 8 | 5.35 | 0.67 | 1.20 | 0.66 / 0.12 | 50% | 36% (28% to 39%) | 51% (47% to 52%) | 0.031 | 0.209 | 0.081 |
| Mixtral-8x7B (8 experts, GQA) | tp 8 | 65.67 | 8.21 | 9.05 | 0.88 / 0.19 | 90% | 83% (77% to 84%) | 89% (87% to 89%) | 0.387 | 1.538 | 0.635 |
| Mixtral-8x7B (8 experts, GQA) | tp 16 | 65.67 | 4.10 | 5.07 | 0.88 / 0.28 | 82% | 69% (62% to 71%) | 77% (74% to 77%) | 0.387 | 1.627 | 0.708 |
| Mixtral-8x7B (8 experts, GQA) | ep 8 | 65.67 | 65.67 | 39.21 | 3.03 / 0.17 | 96% | 155% (147% to 158%) | 167% (166% to 167%) | 0.387 | 0.813 | 0.332 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | 25.64 | 3.20 | 7.10 | 1.10 / 0.20 | 74% | 39% (35% to 40%) | 44% (43% to 44%) | 0.127 | 1.136 | 0.423 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | 25.64 | 1.60 | 6.17 | 1.10 / 0.27 | 59% | 22% (20% to 23%) | 25% (24% to 25%) | 0.127 | 1.821 | 0.713 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 8 | 25.64 | 25.64 | 18.99 | 3.80 / 0.21 | 87% | 113% (100% to 116%) | 134% (132% to 134%) | 0.127 | 0.378 | 0.144 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 16 | 25.64 | 25.64 | 17.67 | 7.29 / 0.24 | 78% | 103% (84% to 109%) | 143% (142% to 144%) | 0.127 | 0.323 | 0.132 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 32 | 25.64 | 25.64 | 16.98 | 14.27 / 0.32 | 64% | 82% (61% to 90%) | 148% (146% to 149%) | 0.127 | 0.311 | 0.113 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 64 | 25.64 | 25.64 | 16.64 | 28.22 / 0.46 | 48% | 57% (38% to 65%) | 150% (147% to 151%) | 0.127 | 0.306 | 0.104 |
| Qwen4, all attention | tp 8 | 30.45 | 3.81 | 10.26 | 1.10 / 0.20 | 78% | 34% (31% to 34%) | 36% (36% to 37%) | 0.144 | 1.606 | 0.584 |
| Qwen4, all attention | tp 16 | 30.45 | 1.90 | 9.21 | 1.10 / 0.27 | 63% | 18% (17% to 19%) | 20% (20% to 20%) | 0.144 | 2.661 | 1.030 |
| Qwen4, all attention | ep 64 | 30.45 | 30.45 | 21.46 | 28.22 / 0.46 | 52% | 61% (43% to 69%) | 139% (137% to 139%) | 0.144 | 0.389 | 0.130 |
| Qwen4, one residual stream | tp 8 | 24.18 | 3.02 | 5.71 | 1.10 / 0.20 | 73% | 44% (39% to 46%) | 51% (50% to 51%) | 0.121 | 0.916 | 0.339 |
| Qwen4, one residual stream | tp 16 | 24.18 | 1.51 | 4.57 | 1.10 / 0.27 | 58% | 27% (23% to 28%) | 31% (30% to 32%) | 0.121 | 1.361 | 0.529 |
| Qwen4, one residual stream | ep 64 | 24.18 | 24.18 | 15.18 | 28.22 / 0.46 | 46% | 56% (37% to 64%) | 155% (151% to 155%) | 0.121 | 0.280 | 0.096 |

### 128 requests: one chip, or 8 chips that split the experts (1/8 port, GB200 latency)

|  | step ms | tok/s per chip | chips J/token | HBM GB per chip per step |
|---|---|---|---|---|
| 1 chip, batch 128 | 145.85 | 878 | 0.077 | 62.4 |
| 8 chips, batch 16 each | 19.46 | 822 | 0.086 | 9.4 |
| 1 chip, batch 16 | 25.64 | 624 | 0.127 | 18.3 |

### What a rank repeats under tensor parallelism (ms on one chip, then on each rank)

| model | chips | r | chip time over ideal | hyper-connections | attention over the KV cache | router | expert combine | indexer | norms, residual adds | recurrent state | expert reads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | 16 | 6.6% | 99% |  | 8.66 to 1.10 |  |  |  | 0.36 to 0.29 |  |  |
| Qwen3.5-2B (dense, GDN hybrid) | 8 | 11.3% | 79% |  | 0.63 to 0.26 |  |  |  | 0.15 to 0.12 | 1.16 to 0.15 |  |
| Mixtral-8x7B (8 experts, GQA) | 16 | 1.6% | 24% |  | 7.70 to 0.98 | 0.13 to 0.13 | 0.07 to 0.07 |  | 0.25 to 0.25 |  | 30.28 to 1.89 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | 16 | 19.0% | 285% | 2.62 to 2.73 | 2.85 to 1.06 | 0.32 to 0.32 | 0.15 to 0.15 | 0.11 to 0.10 | 0.16 to 0.03 | 3.62 to 0.24 | 8.70 to 0.55 |
| Qwen4, all attention | 16 | 25.6% | 384% | 2.67 to 2.67 | 11.40 to 4.24 | 0.32 to 0.32 | 0.15 to 0.15 | 0.44 to 0.37 | 0.11 to 0.03 |  | 8.70 to 0.55 |
| Qwen4, one residual stream | 16 | 13.5% | 203% | 1.19 to 1.19 | 2.85 to 1.06 | 0.32 to 0.32 | 0.15 to 0.14 | 0.11 to 0.08 | 0.16 to 0.03 | 3.62 to 0.24 | 8.70 to 0.55 |

### Chip count where the network takes as long as the chip

| model | split | latency | hand formula | model |
|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | tp, ring | a100 | 8.2 | 7.9 |
| Qwen3-8B (dense, GQA) | tp, ring | gb200 | 14.6 | 14.3 |
| Qwen3-8B (dense, GQA) | tp, switch | a100 | never | above 32 |
| Qwen3-8B (dense, GQA) | tp, switch | gb200 | never | above 32 |
| Qwen3.5-2B (dense, GDN hybrid) | tp, ring | a100 | 4.8 | 4.7 |
| Qwen3.5-2B (dense, GDN hybrid) | tp, ring | gb200 | above 8 | above 8 |
| Qwen3.5-2B (dense, GDN hybrid) | tp, switch | a100 | above 8 | above 8 |
| Qwen3.5-2B (dense, GDN hybrid) | tp, switch | gb200 | never | above 8 |
| Mixtral-8x7B (8 experts, GQA) | tp, ring | a100 | 13.4 | 13.5 |
| Mixtral-8x7B (8 experts, GQA) | tp, ring | gb200 | above 16 | above 16 |
| Mixtral-8x7B (8 experts, GQA) | tp, switch | a100 | never | above 16 |
| Mixtral-8x7B (8 experts, GQA) | tp, switch | gb200 | never | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp, ring | a100 | 12.1 | 12.1 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp, ring | gb200 | above 16 | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp, switch | a100 | never | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp, switch | gb200 | never | above 16 |
| Qwen4, all attention | tp, ring | a100 | above 16 | above 16 |
| Qwen4, all attention | tp, ring | gb200 | above 16 | above 16 |
| Qwen4, all attention | tp, switch | a100 | never | above 16 |
| Qwen4, all attention | tp, switch | gb200 | never | above 16 |
| Qwen4, one residual stream | tp, ring | a100 | 9.9 | 9.9 |
| Qwen4, one residual stream | tp, ring | gb200 | above 16 | above 16 |
| Qwen4, one residual stream | tp, switch | a100 | never | above 16 |
| Qwen4, one residual stream | tp, switch | gb200 | never | above 16 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep, all-to-all | a100 | 37.7 | 38.0 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep, all-to-all | gb200 | above 64 | above 64 |

### Ring, tree and in-switch reduction

| model | split | reduction | network ms, A100 | network ms, GB200 | efficiency, A100 | efficiency, GB200 |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | ring | 4.35 | 1.85 | 28% | 36% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | tree | 2.19 | 1.90 | 35% | 36% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | switch | 1.10 | 0.20 | 39% | 44% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | ring | 8.68 | 3.54 | 11% | 16% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | tree | 2.73 | 3.67 | 18% | 16% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | switch | 1.10 | 0.27 | 22% | 25% |
| Qwen3-8B (dense, GQA) | tp 32 | ring | 15.60 | 6.38 | 4% | 8% |
| Qwen3-8B (dense, GQA) | tp 32 | tree | 2.95 | 6.51 | 14% | 8% |
| Qwen3-8B (dense, GQA) | tp 32 | switch | 1.00 | 0.45 | 22% | 27% |

### Port size, GB200 latency

| model, split | port | switches | switch ports used | step ms | chips J/token | switches J/token | idle lanes J/token | lanes busy | total J/token |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 1 | 5 | 288/320 | 7.30 (+0.0%) | 0.246 | 0.851 | 0.0386 | 0.04% | 1.136 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.5 | 3 | 144/192 | 7.30 (+0.1%) | 0.246 | 0.511 | 0.0193 | 0.08% | 0.777 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.25 | 2 | 72/128 | 7.31 (+0.2%) | 0.246 | 0.341 | 0.0097 | 0.16% | 0.597 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.125 | 1 | 40/64 | 7.33 (+0.5%) | 0.247 | 0.171 | 0.0054 | 0.32% | 0.423 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.0625 | 1 | 24/64 | 7.37 (+1.0%) | 0.247 | 0.172 | 0.0032 | 0.63% | 0.423 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 1 | 9 | 576/576 | 6.44 (+0.0%) | 0.400 | 1.353 | 0.0681 | 0.05% | 1.821 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.5 | 5 | 288/320 | 6.44 (+0.1%) | 0.400 | 0.752 | 0.0341 | 0.09% | 1.187 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.25 | 3 | 144/192 | 6.45 (+0.2%) | 0.401 | 0.452 | 0.0170 | 0.18% | 0.870 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.125 | 2 | 80/128 | 6.47 (+0.5%) | 0.402 | 0.302 | 0.0095 | 0.36% | 0.713 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.0625 | 1 | 48/64 | 6.51 (+1.1%) | 0.403 | 0.152 | 0.0057 | 0.72% | 0.561 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 1 | 36 | 2304/2304 | 17.10 (+0.0%) | 0.070 | 0.225 | 0.0113 | 0.13% | 0.306 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.5 | 18 | 1152/1152 | 17.14 (+0.2%) | 0.070 | 0.113 | 0.0057 | 0.27% | 0.189 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.25 | 9 | 576/576 | 17.23 (+0.7%) | 0.071 | 0.057 | 0.0028 | 0.53% | 0.130 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.125 | 5 | 320/320 | 17.39 (+1.7%) | 0.071 | 0.032 | 0.0016 | 1.06% | 0.104 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.0625 | 3 | 192/192 | 17.72 (+3.6%) | 0.072 | 0.019 | 0.0010 | 2.07% | 0.092 |
| Qwen3-8B (dense, GQA), tp 32 | 1 | 18 | 1152/1152 | 2.60 (+0.0%) | 0.385 | 1.092 | 0.0549 | 0.20% | 1.532 |
| Qwen3-8B (dense, GQA), tp 32 | 0.5 | 9 | 576/576 | 2.61 (+0.3%) | 0.386 | 0.548 | 0.0275 | 0.40% | 0.961 |
| Qwen3-8B (dense, GQA), tp 32 | 0.25 | 5 | 288/320 | 2.63 (+1.0%) | 0.387 | 0.306 | 0.0138 | 0.80% | 0.708 |
| Qwen3-8B (dense, GQA), tp 32 | 0.125 | 3 | 160/192 | 2.66 (+2.3%) | 0.391 | 0.186 | 0.0077 | 1.58% | 0.585 |
| Qwen3-8B (dense, GQA), tp 32 | 0.0625 | 2 | 96/128 | 2.73 (+5.0%) | 0.397 | 0.127 | 0.0047 | 3.07% | 0.530 |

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
| copper, 200 Gb/s at 1 m | 1.90 | 1.75 | 0.0293 | 0.0037 |
| co-packaged optics | 5.70 | 5.25 | 0.0878 | 0.0110 |
| the switches themselves |  | 13.45 | 0.2246 | 0.0312 |

### Qwen4 beyond one switched domain

| split | network | chip ms | network ms | of it between domains (bytes alone) | efficiency | with bytes alone between domains | J/token |
|---|---|---|---|---|---|---|---|
| ep 8 | dgx_h100_nvswitch, 1 domain(s) | 18.99 | 0.25 |  | 133% (132% to 134%) | 133% | 0.316 |
| ep 64 | dgx_h100_nvswitch, 8 domain(s) | 16.64 | 28.84 | 25.08 (0.66) | 56% (38% to 64%) | 122% | 0.813 |
| ep 128 | dgx_h100_nvswitch, 16 domain(s) | 16.47 | 56.79 | 53.03 (0.71) | 35% (22% to 41%) | 122% | 1.424 |
| ep 256 | dgx_h100_nvswitch, 32 domain(s) | 16.39 | 112.63 | 108.86 (0.73) | 20% (12% to 24%) | 123% | 2.491 |
| dp 72 | nvl72, 1 domain(s) | 25.64 | 0.00 |  | 100% (100% to 100%) | 100% | 0.485 |
| dp 144 | nvl72, 2 domain(s) | 25.64 | 0.00 | 0.00 (0.00) | 100% (100% to 100%) | 100% | 0.607 |
| pp 8 | nvl72, 1 domain(s) | 25.64 | 0.01 |  | 100% (100% to 100%) | 100% | 0.519 |
| pp 32 | nvl72, 1 domain(s) | 25.64 | 0.04 |  | 100% (100% to 100%) | 100% | 0.482 |

### Training, EXTRAPOLATED: batch 1 x 4,096 tokens per chip, 8-chip domains, one 400 Gb/s port per chip, ring

| model | split | chip ms | network ms | of it between domains | pipeline fill and drain ms | efficiency |
|---|---|---|---|---|---|---|
| Qwen3-0.6B on A100 | dp 8 | 106.57 | 15.48 | 0.00 | 0.00 | 87% (80% to 89%) |
| Qwen3-0.6B on A100 | dp 64 | 106.57 | 35.26 | 17.41 | 0.00 | 75% (63% to 79%) |
| Qwen3-0.6B on A100 | dp 512 | 106.57 | 37.81 | 19.96 | 0.00 | 74% (61% to 78%) |
| Qwen3-0.6B on A100 | pp 8 | 106.57 | 0.77 | 0.00 | 84.24 | 56% (55% to 56%) |
| Qwen3-0.6B on A100 | pp 8 x dp 8 | 106.57 | 18.18 | 17.41 | 84.24 | 51% |
| Qwen3-0.6B on A100 | pp 8 x dp 64 | 106.57 | 20.73 | 19.96 | 84.24 | 50% |
| Qwen3-8B on B300 | dp 8 | 158.70 | 212.05 | 0.00 | 0.00 | 43% (30% to 48%) |
| Qwen3-8B on B300 | dp 64 | 158.70 | 482.65 | 238.55 | 0.00 | 25% (16% to 29%) |
| Qwen3-8B on B300 | dp 512 | 158.70 | 512.84 | 268.74 | 0.00 | 24% (15% to 28%) |
| Qwen3-8B on B300 | pp 8 | 158.70 | 2.38 | 0.00 | 106.58 | 59% (59% to 59%) |
| Qwen3-8B on B300 | pp 8 x dp 8 | 158.70 | 240.93 | 238.55 | 106.58 | 31% |
| Qwen3-8B on B300 | pp 8 x dp 64 | 158.70 | 271.12 | 268.74 | 106.58 | 30% |
| Qwen4-35B-A3B on B300 | dp 8 |  |  |  |  | does not fit: needs 1,072.8 GB of hbm and has 287.8 GB |
| Qwen4-35B-A3B on B300 | dp 64 |  |  |  |  | does not fit: needs 1,072.8 GB of hbm and has 287.8 GB |
| Qwen4-35B-A3B on B300 | dp 512 |  |  |  |  | does not fit: needs 1,072.8 GB of hbm and has 287.8 GB |
| Qwen4-35B-A3B on B300 | ep 8 |  |  |  |  | does not fit: needs 565.5 GB of hbm and has 287.8 GB |
| Qwen4-35B-A3B on B300 | ep 64 |  |  |  |  | does not fit: needs 502.1 GB of hbm and has 287.8 GB |
| Qwen4-35B-A3B on B300 | ep 256 |  |  |  |  | does not fit: needs 495.3 GB of hbm and has 287.8 GB |
| Qwen4-35B-A3B on B300 | pp 8 | 618.94 | 4.53 | 0.00 | 323.97 | 65% (65% to 65%) |
