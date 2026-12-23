# Scaling tables on nw45_vlsr_realistic

Made 2026-12-22 by `python repro/arch_scale.py --chip realistic --simulate` on engine 728e79d; modelled. Reading: [link_physics.md](link_physics.md), section 3. The older chip's: [arch_scale_tables.md](arch_scale_tables.md).

### Decode, batch 16 (per chip for ep), 4,096 tokens, in-switch reduction, full NVLink-5 port

| model | split | one chip ms | chip ms, rack's rule | chip ms, own graph | network ms, A100 / GB200 | efficiency today | own graph, A100 latency | own graph, GB200 latency | J/token, one chip | J/token, full port | J/token, 1/8 port |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | tp 8 | 69.34 | 8.67 | 10.93 | 1.00 / 0.21 | 90% | 73% (68% to 74%) | 78% (77% to 78%) | 0.287 | 1.648 | 0.559 |
| Qwen3-8B (dense, GQA) | tp 16 | 69.34 | 4.33 | 8.21 | 1.00 / 0.32 | 81% | 47% (43% to 48%) | 51% (49% to 51%) | 0.287 | 2.316 | 0.850 |
| Qwen3-8B (dense, GQA) | tp 32 | 69.34 | 2.17 | 6.74 | 1.00 / 0.45 | 69% | 28% (25% to 29%) | 30% (29% to 31%) | 0.287 | 3.891 | 1.252 |
| Qwen3.5-2B (dense, GDN hybrid) | tp 8 | 13.58 | 1.70 | 3.32 | 0.66 / 0.12 | 72% | 43% (38% to 44%) | 49% (48% to 50%) | 0.047 | 0.507 | 0.170 |
| Mixtral-8x7B (8 experts, GQA) | tp 8 | 110.78 | 13.85 | 15.51 | 0.88 / 0.19 | 94% | 84% (81% to 85%) | 88% (87% to 88%) | 0.500 | 2.415 | 0.879 |
| Mixtral-8x7B (8 experts, GQA) | tp 16 | 110.78 | 6.92 | 9.59 | 0.88 / 0.28 | 89% | 66% (62% to 67%) | 70% (69% to 70%) | 0.500 | 2.790 | 1.091 |
| Mixtral-8x7B (8 experts, GQA) | ep 8 | 110.78 | 110.78 | 110.78 | 3.03 / 0.17 | 97% | 97% (95% to 98%) | 100% (100% to 100%) | 0.500 | 2.070 | 0.713 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | 52.84 | 6.61 | 16.01 | 1.10 / 0.20 | 86% | 39% (37% to 39%) | 41% (40% to 41%) | 0.184 | 2.367 | 0.781 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | 52.84 | 3.30 | 13.88 | 1.10 / 0.27 | 75% | 22% (21% to 22%) | 23% (23% to 23%) | 0.184 | 3.780 | 1.342 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 8 | 52.84 | 52.84 | 40.12 | 3.80 / 0.21 | 93% | 120% (113% to 122%) | 131% (130% to 131%) | 0.184 | 0.741 | 0.249 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 16 | 52.84 | 52.84 | 40.08 | 7.29 / 0.24 | 88% | 112% (100% to 115%) | 131% (130% to 131%) | 0.184 | 0.675 | 0.242 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 32 | 52.84 | 52.84 | 40.08 | 14.27 / 0.32 | 79% | 97% (81% to 102%) | 131% (130% to 131%) | 0.184 | 0.674 | 0.210 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 64 | 52.84 | 52.84 | 40.08 | 28.22 / 0.46 | 65% | 77% (59% to 84%) | 130% (129% to 131%) | 0.184 | 0.675 | 0.195 |
| Qwen4, all attention | tp 8 | 64.96 | 8.12 | 24.58 | 1.10 / 0.20 | 88% | 32% (31% to 32%) | 33% (33% to 33%) | 0.215 | 3.590 | 1.165 |
| Qwen4, all attention | tp 16 | 64.96 | 4.06 | 22.78 | 1.10 / 0.27 | 79% | 17% (16% to 17%) | 18% (17% to 18%) | 0.215 | 6.106 | 2.133 |
| Qwen4, all attention | ep 64 | 64.96 | 64.96 | 52.20 | 28.22 / 0.46 | 70% | 81% (64% to 87%) | 123% (123% to 124%) | 0.215 | 0.874 | 0.249 |
| Qwen4, one residual stream | tp 8 | 49.72 | 6.22 | 12.14 | 1.10 / 0.20 | 85% | 47% (44% to 48%) | 50% (50% to 51%) | 0.174 | 1.806 | 0.599 |
| Qwen4, one residual stream | tp 16 | 49.72 | 3.11 | 10.54 | 1.10 / 0.27 | 74% | 27% (25% to 27%) | 29% (28% to 29%) | 0.174 | 2.879 | 1.017 |
| Qwen4, one residual stream | ep 64 | 49.72 | 49.72 | 36.96 | 28.22 / 0.46 | 64% | 76% (57% to 83%) | 133% (132% to 133%) | 0.174 | 0.623 | 0.180 |

### 128 requests: one chip, or 8 chips that split the experts (1/8 port, GB200 latency)

|  | step ms | tok/s per chip | chips J/token | HBM GB per chip per step |
|---|---|---|---|---|
| 1 chip, batch 128 | 309.41 | 414 | 0.120 | 67.7 |
| 8 chips, batch 16 each | 40.59 | 394 | 0.127 | 9.4 |
| 1 chip, batch 16 | 52.84 | 303 | 0.184 | 18.3 |

### What a rank repeats under tensor parallelism (ms on one chip, then on each rank)

| model | chips | r | chip time over ideal | hyper-connections | attention over the KV cache | router | expert combine | indexer | norms, residual adds | recurrent state | expert reads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | 16 | 6.0% | 89% |  | 34.28 to 4.21 |  |  |  | 0.67 to 0.55 |  |  |
| Qwen3.5-2B (dense, GDN hybrid) | 8 | 13.7% | 96% |  | 2.72 to 1.23 |  |  |  | 0.29 to 0.22 | 2.22 to 0.29 |  |
| Mixtral-8x7B (8 experts, GQA) | 16 | 2.6% | 39% |  | 30.47 to 3.74 | 0.24 to 0.24 | 0.14 to 0.14 |  | 0.47 to 0.47 |  |  |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | 16 | 21.4% | 320% | 5.37 to 5.57 | 7.44 to 3.15 | 0.66 to 0.66 | 0.28 to 0.28 | 0.28 to 0.24 | 0.31 to 0.05 | 6.95 to 0.46 |  |
| Qwen4, all attention | 16 | 30.7% | 461% | 5.13 to 5.13 | 29.59 to 12.61 | 0.66 to 0.66 | 0.29 to 0.29 | 1.08 to 0.96 | 0.21 to 0.05 |  |  |
| Qwen4, one residual stream | 16 | 15.9% | 239% | 2.33 to 2.33 | 7.44 to 3.15 | 0.66 to 0.66 | 0.28 to 0.28 | 0.28 to 0.22 | 0.31 to 0.05 | 6.95 to 0.46 |  |

### Chip count where the network takes as long as the chip

| model | split | latency | hand formula | model |
|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | tp, ring | a100 | 17.3 | 16.7 |
| Qwen3-8B (dense, GQA) | tp, ring | gb200 | above 32 | above 32 |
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
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | ring | 4.35 | 1.85 | 32% | 37% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | tree | 2.19 | 1.90 | 36% | 37% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | switch | 1.10 | 0.20 | 39% | 41% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | ring | 8.68 | 3.54 | 15% | 19% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | tree | 2.73 | 3.67 | 20% | 19% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | switch | 1.10 | 0.27 | 22% | 23% |
| Qwen3-8B (dense, GQA) | tp 32 | ring | 15.60 | 6.38 | 10% | 17% |
| Qwen3-8B (dense, GQA) | tp 32 | tree | 2.95 | 6.51 | 22% | 16% |
| Qwen3-8B (dense, GQA) | tp 32 | switch | 1.00 | 0.45 | 28% | 30% |

### Port size, GB200 latency

| model, split | port | switches | switch ports used | step ms | chips J/token | switches J/token | idle lanes J/token | lanes busy | total J/token |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 1 | 5 | 288/320 | 16.21 (+0.0%) | 0.389 | 1.892 | 0.0858 | 0.02% | 2.367 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.5 | 3 | 144/192 | 16.21 (+0.0%) | 0.389 | 1.136 | 0.0429 | 0.04% | 1.568 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.25 | 2 | 72/128 | 16.22 (+0.1%) | 0.390 | 0.757 | 0.0214 | 0.07% | 1.169 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.125 | 1 | 40/64 | 16.24 (+0.2%) | 0.390 | 0.379 | 0.0119 | 0.14% | 0.781 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.0625 | 1 | 24/64 | 16.28 (+0.4%) | 0.391 | 0.380 | 0.0072 | 0.29% | 0.778 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 1 | 9 | 576/576 | 14.15 (+0.0%) | 0.658 | 2.973 | 0.1497 | 0.02% | 3.780 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.5 | 5 | 288/320 | 14.15 (+0.0%) | 0.658 | 1.652 | 0.0749 | 0.04% | 2.385 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.25 | 3 | 144/192 | 14.16 (+0.1%) | 0.658 | 0.992 | 0.0374 | 0.08% | 1.688 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.125 | 2 | 80/128 | 14.18 (+0.2%) | 0.659 | 0.662 | 0.0208 | 0.16% | 1.342 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.0625 | 1 | 48/64 | 14.22 (+0.5%) | 0.661 | 0.332 | 0.0125 | 0.33% | 1.005 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 1 | 36 | 2304/2304 | 40.54 (+0.0%) | 0.116 | 0.532 | 0.0268 | 0.06% | 0.675 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.5 | 18 | 1152/1152 | 40.58 (+0.1%) | 0.116 | 0.266 | 0.0134 | 0.11% | 0.396 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.25 | 9 | 576/576 | 40.67 (+0.3%) | 0.116 | 0.133 | 0.0067 | 0.23% | 0.257 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.125 | 5 | 320/320 | 40.83 (+0.7%) | 0.117 | 0.074 | 0.0037 | 0.45% | 0.195 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.0625 | 3 | 192/192 | 41.16 (+1.5%) | 0.118 | 0.045 | 0.0023 | 0.89% | 0.165 |
| Qwen3-8B (dense, GQA), tp 32 | 1 | 18 | 1152/1152 | 7.19 (+0.0%) | 0.718 | 3.021 | 0.1521 | 0.07% | 3.891 |
| Qwen3-8B (dense, GQA), tp 32 | 0.5 | 9 | 576/576 | 7.20 (+0.1%) | 0.718 | 1.512 | 0.0761 | 0.15% | 2.307 |
| Qwen3-8B (dense, GQA), tp 32 | 0.25 | 5 | 288/320 | 7.22 (+0.4%) | 0.720 | 0.842 | 0.0381 | 0.29% | 1.600 |
| Qwen3-8B (dense, GQA), tp 32 | 0.125 | 3 | 160/192 | 7.25 (+0.8%) | 0.723 | 0.508 | 0.0212 | 0.58% | 1.252 |
| Qwen3-8B (dense, GQA), tp 32 | 0.0625 | 2 | 96/128 | 7.32 (+1.8%) | 0.728 | 0.342 | 0.0128 | 1.15% | 1.083 |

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
| copper, 200 Gb/s at 1 m | 1.90 | 1.75 | 0.0694 | 0.0087 |
| co-packaged optics | 5.70 | 5.25 | 0.2080 | 0.0260 |
| the switches themselves |  | 13.45 | 0.5324 | 0.0739 |

### Qwen4 beyond one switched domain

| split | network | chip ms | network ms | of it between domains (bytes alone) | efficiency | with bytes alone between domains | J/token |
|---|---|---|---|---|---|---|---|
| ep 8 | dgx_h100_nvswitch, 1 domain(s) | 40.12 | 0.25 |  | 131% (130% to 131%) | 131% | 0.611 |
| ep 64 | dgx_h100_nvswitch, 8 domain(s) | 40.08 | 28.84 | 25.08 (0.66) | 77% (58% to 83%) | 119% | 1.186 |
| ep 128 | dgx_h100_nvswitch, 16 domain(s) | 39.75 | 56.79 | 53.03 (0.71) | 55% (38% to 62%) | 119% | 1.822 |
| ep 256 | dgx_h100_nvswitch, 32 domain(s) | 39.75 | 112.63 | 108.86 (0.73) | 35% (22% to 40%) | 119% | 2.861 |
| dp 72 | nvl72, 1 domain(s) | 52.84 | 0.00 |  | 100% (100% to 100%) | 100% | 0.921 |
| dp 144 | nvl72, 2 domain(s) | 52.84 | 0.00 | 0.00 (0.00) | 100% (100% to 100%) | 100% | 1.172 |
| pp 8 | nvl72, 1 domain(s) | 52.84 | 0.01 |  | 100% (100% to 100%) | 100% | 0.990 |
| pp 32 | nvl72, 1 domain(s) | 52.84 | 0.04 |  | 100% (100% to 100%) | 100% | 0.913 |
