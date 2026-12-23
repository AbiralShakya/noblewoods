# Scaling tables on nw45_vlsr_realistic

Made 2026-12-22 by `python repro/arch_scale.py --chip realistic --simulate` on engine 1bf64b5 with overlapped key blocks and series stages in the chip file; modelled. Reading: [link_physics.md](link_physics.md), section 3. The older chip's: [arch_scale_tables.md](arch_scale_tables.md).

### Decode, batch 16 (per chip for ep), 4,096 tokens, in-switch reduction, full NVLink-5 port

| model | split | one chip ms | chip ms, rack's rule | chip ms, own graph | network ms, A100 / GB200 | efficiency today | own graph, A100 latency | own graph, GB200 latency | J/token, one chip | J/token, full port | J/token, 1/8 port |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | tp 8 | 60.84 | 7.60 | 9.49 | 1.00 / 0.21 | 88% | 73% (68% to 74%) | 78% (77% to 79%) | 0.232 | 1.451 | 0.504 |
| Qwen3-8B (dense, GQA) | tp 16 | 60.84 | 3.80 | 8.21 | 1.00 / 0.32 | 79% | 41% (38% to 42%) | 45% (43% to 45%) | 0.232 | 2.316 | 0.850 |
| Qwen3-8B (dense, GQA) | tp 32 | 60.84 | 1.90 | 6.27 | 1.00 / 0.45 | 66% | 26% (24% to 27%) | 28% (27% to 29%) | 0.232 | 3.656 | 1.190 |
| Qwen3.5-2B (dense, GDN hybrid) | tp 8 | 12.58 | 1.57 | 3.31 | 0.66 / 0.12 | 70% | 40% (35% to 41%) | 46% (45% to 46%) | 0.045 | 0.505 | 0.170 |
| Mixtral-8x7B (8 experts, GQA) | tp 8 | 103.21 | 12.90 | 14.23 | 0.88 / 0.19 | 94% | 85% (82% to 86%) | 89% (89% to 90%) | 0.451 | 2.239 | 0.829 |
| Mixtral-8x7B (8 experts, GQA) | tp 16 | 103.21 | 6.45 | 9.59 | 0.88 / 0.28 | 88% | 62% (58% to 63%) | 65% (64% to 66%) | 0.451 | 2.788 | 1.090 |
| Mixtral-8x7B (8 experts, GQA) | ep 8 | 103.21 | 103.21 | 103.21 | 3.03 / 0.17 | 97% | 97% (95% to 98%) | 100% (100% to 100%) | 0.451 | 1.906 | 0.641 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | 51.03 | 6.38 | 15.06 | 1.10 / 0.20 | 85% | 39% (37% to 40%) | 42% (41% to 42%) | 0.180 | 2.237 | 0.744 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | 51.03 | 3.19 | 13.01 | 1.10 / 0.27 | 74% | 23% (21% to 23%) | 24% (24% to 24%) | 0.180 | 3.561 | 1.274 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 8 | 51.03 | 51.03 | 38.31 | 3.80 / 0.21 | 93% | 121% (113% to 123%) | 132% (132% to 133%) | 0.180 | 0.711 | 0.240 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 16 | 51.03 | 51.03 | 38.27 | 7.29 / 0.24 | 87% | 112% (100% to 116%) | 133% (132% to 133%) | 0.180 | 0.647 | 0.233 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 32 | 51.03 | 51.03 | 38.27 | 14.27 / 0.32 | 78% | 97% (80% to 102%) | 132% (131% to 132%) | 0.180 | 0.646 | 0.203 |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | ep 64 | 51.03 | 51.03 | 38.27 | 28.22 / 0.46 | 64% | 77% (58% to 84%) | 132% (131% to 132%) | 0.180 | 0.647 | 0.188 |
| Qwen4, all attention | tp 8 | 58.97 | 7.37 | 21.89 | 1.10 / 0.20 | 87% | 32% (31% to 32%) | 33% (33% to 33%) | 0.204 | 3.222 | 1.061 |
| Qwen4, all attention | tp 16 | 58.97 | 3.69 | 20.23 | 1.10 / 0.27 | 77% | 17% (17% to 17%) | 18% (18% to 18%) | 0.204 | 5.470 | 1.936 |
| Qwen4, all attention | ep 64 | 58.97 | 58.97 | 46.21 | 28.22 / 0.46 | 68% | 79% (61% to 85%) | 126% (125% to 127%) | 0.204 | 0.780 | 0.227 |
| Qwen4, one residual stream | tp 8 | 47.91 | 5.99 | 11.19 | 1.10 / 0.20 | 84% | 49% (46% to 50%) | 53% (52% to 53%) | 0.171 | 1.676 | 0.563 |
| Qwen4, one residual stream | tp 16 | 47.91 | 2.99 | 9.66 | 1.10 / 0.27 | 73% | 28% (26% to 28%) | 30% (30% to 30%) | 0.171 | 2.660 | 0.950 |
| Qwen4, one residual stream | ep 64 | 47.91 | 47.91 | 35.15 | 28.22 / 0.46 | 63% | 76% (56% to 83%) | 135% (133% to 135%) | 0.171 | 0.595 | 0.173 |

### 128 requests: one chip, or 8 chips that split the experts (1/8 port, GB200 latency)

|  | step ms | tok/s per chip | chips J/token | HBM GB per chip per step |
|---|---|---|---|---|
| 1 chip, batch 128 | 295.57 | 433 | 0.116 | 67.7 |
| 8 chips, batch 16 each | 38.78 | 413 | 0.124 | 9.4 |
| 1 chip, batch 16 | 51.03 | 314 | 0.180 | 18.3 |

### What a rank repeats under tensor parallelism (ms on one chip, then on each rank)

| model | chips | r | chip time over ideal | hyper-connections | attention over the KV cache | router | expert combine | indexer | norms, residual adds | recurrent state | expert reads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, GQA) | 16 | 7.7% | 116% |  | 25.78 to 4.21 |  |  |  | 0.67 to 0.55 |  |  |
| Qwen3.5-2B (dense, GDN hybrid) | 8 | 15.8% | 110% |  | 1.80 to 1.23 |  |  |  | 0.29 to 0.22 | 2.22 to 0.29 |  |
| Mixtral-8x7B (8 experts, GQA) | 16 | 3.2% | 49% |  | 22.91 to 3.74 | 0.24 to 0.24 | 0.14 to 0.14 |  | 0.47 to 0.47 |  |  |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | 16 | 20.5% | 308% | 5.37 to 5.57 | 6.30 to 2.62 | 0.53 to 0.53 | 0.28 to 0.28 | 0.28 to 0.24 | 0.31 to 0.05 | 6.95 to 0.46 |  |
| Qwen4, all attention | 16 | 29.9% | 449% | 5.13 to 5.13 | 25.03 to 10.47 | 0.53 to 0.53 | 0.29 to 0.29 | 1.08 to 0.96 | 0.21 to 0.05 |  |  |
| Qwen4, one residual stream | 16 | 14.8% | 223% | 2.33 to 2.33 | 6.30 to 2.62 | 0.53 to 0.53 | 0.28 to 0.28 | 0.28 to 0.22 | 0.31 to 0.05 | 6.95 to 0.46 |  |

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
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | tree | 2.19 | 1.90 | 37% | 38% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 8 | switch | 1.10 | 0.20 | 39% | 42% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | ring | 8.68 | 3.54 | 15% | 19% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | tree | 2.73 | 3.67 | 20% | 19% |
| Qwen4-35B-A3B (256 experts, GDN hybrid) | tp 16 | switch | 1.10 | 0.27 | 23% | 24% |
| Qwen3-8B (dense, GQA) | tp 32 | ring | 15.60 | 6.38 | 9% | 15% |
| Qwen3-8B (dense, GQA) | tp 32 | tree | 2.95 | 6.51 | 21% | 15% |
| Qwen3-8B (dense, GQA) | tp 32 | switch | 1.00 | 0.45 | 26% | 28% |

### Port size, GB200 latency

| model, split | port | switches | switch ports used | step ms | chips J/token | switches J/token | idle lanes J/token | lanes busy | total J/token |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 1 | 5 | 288/320 | 15.26 (+0.0%) | 0.375 | 1.781 | 0.0807 | 0.02% | 2.237 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.5 | 3 | 144/192 | 15.26 (+0.0%) | 0.375 | 1.069 | 0.0404 | 0.04% | 1.485 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.25 | 2 | 72/128 | 15.27 (+0.1%) | 0.376 | 0.713 | 0.0202 | 0.08% | 1.109 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.125 | 1 | 40/64 | 15.29 (+0.2%) | 0.376 | 0.357 | 0.0112 | 0.15% | 0.744 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 8 | 0.0625 | 1 | 24/64 | 15.33 (+0.5%) | 0.377 | 0.358 | 0.0067 | 0.30% | 0.741 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 1 | 9 | 576/576 | 13.27 (+0.0%) | 0.632 | 2.789 | 0.1404 | 0.02% | 3.561 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.5 | 5 | 288/320 | 13.28 (+0.0%) | 0.632 | 1.550 | 0.0702 | 0.04% | 2.252 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.25 | 3 | 144/192 | 13.29 (+0.1%) | 0.633 | 0.931 | 0.0351 | 0.09% | 1.599 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.125 | 2 | 80/128 | 13.31 (+0.3%) | 0.634 | 0.621 | 0.0195 | 0.18% | 1.274 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), tp 16 | 0.0625 | 1 | 48/64 | 13.35 (+0.5%) | 0.635 | 0.312 | 0.0117 | 0.35% | 0.958 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 1 | 36 | 2304/2304 | 38.73 (+0.0%) | 0.113 | 0.509 | 0.0256 | 0.06% | 0.647 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.5 | 18 | 1152/1152 | 38.77 (+0.1%) | 0.113 | 0.255 | 0.0128 | 0.12% | 0.380 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.25 | 9 | 576/576 | 38.86 (+0.3%) | 0.113 | 0.128 | 0.0064 | 0.24% | 0.247 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.125 | 5 | 320/320 | 39.02 (+0.7%) | 0.114 | 0.071 | 0.0036 | 0.47% | 0.188 |
| Qwen4-35B-A3B (256 experts, GDN hybrid), ep 64 | 0.0625 | 3 | 192/192 | 39.35 (+1.6%) | 0.114 | 0.043 | 0.0022 | 0.93% | 0.160 |
| Qwen3-8B (dense, GQA), tp 32 | 1 | 18 | 1152/1152 | 6.72 (+0.0%) | 0.691 | 2.823 | 0.1421 | 0.08% | 3.656 |
| Qwen3-8B (dense, GQA), tp 32 | 0.5 | 9 | 576/576 | 6.73 (+0.1%) | 0.691 | 1.413 | 0.0711 | 0.16% | 2.176 |
| Qwen3-8B (dense, GQA), tp 32 | 0.25 | 5 | 288/320 | 6.74 (+0.4%) | 0.693 | 0.787 | 0.0356 | 0.31% | 1.516 |
| Qwen3-8B (dense, GQA), tp 32 | 0.125 | 3 | 160/192 | 6.78 (+0.9%) | 0.696 | 0.475 | 0.0198 | 0.62% | 1.190 |
| Qwen3-8B (dense, GQA), tp 32 | 0.0625 | 2 | 96/128 | 6.85 (+1.9%) | 0.701 | 0.320 | 0.0120 | 1.22% | 1.033 |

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
| copper, 200 Gb/s at 1 m | 1.90 | 1.75 | 0.0663 | 0.0083 |
| co-packaged optics | 5.70 | 5.25 | 0.1988 | 0.0248 |
| the switches themselves |  | 13.45 | 0.5086 | 0.0706 |

### Qwen4 beyond one switched domain

| split | network | chip ms | network ms | of it between domains (bytes alone) | efficiency | with bytes alone between domains | J/token |
|---|---|---|---|---|---|---|---|
| ep 8 | dgx_h100_nvswitch, 1 domain(s) | 38.31 | 0.25 |  | 132% (132% to 133%) | 132% | 0.586 |
| ep 64 | dgx_h100_nvswitch, 8 domain(s) | 38.27 | 28.84 | 25.08 (0.66) | 76% (57% to 83%) | 120% | 1.157 |
| ep 128 | dgx_h100_nvswitch, 16 domain(s) | 37.94 | 56.79 | 53.03 (0.71) | 54% (37% to 61%) | 120% | 1.790 |
| ep 256 | dgx_h100_nvswitch, 32 domain(s) | 37.94 | 112.63 | 108.86 (0.73) | 34% (21% to 40%) | 120% | 2.830 |
| dp 72 | nvl72, 1 domain(s) | 51.03 | 0.00 |  | 100% (100% to 100%) | 100% | 0.892 |
| dp 144 | nvl72, 2 domain(s) | 51.03 | 0.00 | 0.00 (0.00) | 100% (100% to 100%) | 100% | 1.135 |
| pp 8 | nvl72, 1 domain(s) | 51.03 | 0.01 |  | 100% (100% to 100%) | 100% | 0.959 |
| pp 32 | nvl72, 1 domain(s) | 51.03 | 0.04 |  | 100% (100% to 100%) | 100% | 0.885 |
