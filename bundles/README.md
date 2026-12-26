# Bundles

One folder an experiment, made by `python repro/claim_bundles.py`. What is in one: [docs/BUNDLES.md](../docs/BUNDLES.md). Run one again and compare every number: `vlsr bundle --check bundles/NAME`.

Generating text at 4,096 tokens of context, INT8 with a BF16 cache, 25 C. Speed and energy are estimates, the floor is a floor. *Same traffic*: both chips get a batch at the pace of the slower one, and the one that waits pays leakage and memory standby. The last column is the share of the step that the analytic mapper planned although AccelForge is installed: work of the arrays, and work of the vector lanes.

| Model | Users | Chip | tokens/s | Over `nw45_vlsr_realistic` | Floor, share of the step | mJ a token, never idle | Same traffic | `nw45_vlsr_realistic` then | Share of the step not planned by AccelForge |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| qwen4_35b_a3b | 1 | [`nw45_vlsr_realistic`](nw45_vlsr_realistic.qwen4_35b_a3b.b1/README.md) | 113.7 | 1.000 | 35% | 527.8 | 527.8 | 527.8 | 10% arrays, 17% vector |
| qwen4_35b_a3b | 1 | [`nw45_vlsr_realistic_128`](nw45_vlsr_realistic_128.qwen4_35b_a3b.b1/README.md) | 113.5 | 0.998 | 35% | 536.6 | 536.6 | 528.3 | 9% arrays, 13% vector |
| qwen4_35b_a3b | 1 | [`nw45_vlsr2`](nw45_vlsr2.qwen4_35b_a3b.b1/README.md) | 125.9 | 1.107 | 39% | 530.3 | 558.0 | 527.8 | 10% arrays, 13% vector |
| qwen4_35b_a3b | 16 | [`nw45_vlsr_realistic`](nw45_vlsr_realistic.qwen4_35b_a3b.b16/README.md) | 305.6 | 1.000 | 48% | 186.8 | 186.8 | 186.8 | 52% arrays, 20% vector |
| qwen4_35b_a3b | 16 | [`nw45_vlsr_realistic_128`](nw45_vlsr_realistic_128.qwen4_35b_a3b.b16/README.md) | 351.2 | 1.149 | 36% | 173.5 | 186.8 | 186.8 | 58% arrays, 23% vector |
| qwen4_35b_a3b | 16 | [`nw45_vlsr2`](nw45_vlsr2.qwen4_35b_a3b.b16/README.md) | 435.3 | 1.424 | 44% | 157.9 | 188.7 | 186.8 | 58% arrays, 19% vector |
| qwen4_35b_a3b | 64 | [`nw45_vlsr_realistic`](nw45_vlsr_realistic.qwen4_35b_a3b.b64/README.md) | 374.9 | 1.000 | 59% | 139.7 | 139.7 | 139.7 | 42% arrays, 24% vector |
| qwen4_35b_a3b | 64 | [`nw45_vlsr_realistic_128`](nw45_vlsr_realistic_128.qwen4_35b_a3b.b64/README.md) | 453.9 | 1.211 | 43% | 124.9 | 139.3 | 139.7 | 49% arrays, 29% vector |
| qwen4_35b_a3b | 64 | [`nw45_vlsr2`](nw45_vlsr2.qwen4_35b_a3b.b64/README.md) | 556.9 | 1.485 | 53% | 114.0 | 141.2 | 139.7 | 50% arrays, 24% vector |
| qwen3_8b | 1 | [`nw45_vlsr_realistic`](nw45_vlsr_realistic.qwen3_8b.b1/README.md) | 64.3 | 1.000 | 47% | 1,058.5 | 1,058.5 | 1,058.5 | 0% arrays, 1% vector |
| qwen3_8b | 1 | [`nw45_vlsr_realistic_128`](nw45_vlsr_realistic_128.qwen3_8b.b1/README.md) | 54.5 | 0.847 | 40% | 1,204.2 | 1,204.2 | 1,149.3 | 0% arrays, 1% vector |
| qwen3_8b | 1 | [`nw45_vlsr2`](nw45_vlsr2.qwen3_8b.b1/README.md) | 66.0 | 1.027 | 48% | 1,118.6 | 1,132.1 | 1,058.5 | 0% arrays, 1% vector |
| qwen3_8b | 16 | [`nw45_vlsr_realistic`](nw45_vlsr_realistic.qwen3_8b.b16/README.md) | 261.0 | 1.000 | 73% | 241.2 | 241.2 | 241.2 | 0% arrays, 1% vector |
| qwen3_8b | 16 | [`nw45_vlsr_realistic_128`](nw45_vlsr_realistic_128.qwen3_8b.b16/README.md) | 326.7 | 1.252 | 83% | 222.5 | 247.8 | 241.2 | 0% arrays, 2% vector |
| qwen3_8b | 16 | [`nw45_vlsr2`](nw45_vlsr2.qwen3_8b.b16/README.md) | 378.1 | 1.449 | 71% | 210.3 | 249.5 | 241.2 | 0% arrays, 1% vector |
| qwen3_8b | 64 | [`nw45_vlsr_realistic`](nw45_vlsr_realistic.qwen3_8b.b64/README.md) | 269.4 | 1.000 | 75% | 222.0 | 222.0 | 222.0 | 0% arrays, 1% vector |
| qwen3_8b | 64 | [`nw45_vlsr_realistic_128`](nw45_vlsr_realistic_128.qwen3_8b.b64/README.md) | 355.6 | 1.320 | 90% | 197.6 | 227.2 | 222.0 | 0% arrays, 2% vector |
| qwen3_8b | 64 | [`nw45_vlsr2`](nw45_vlsr2.qwen3_8b.b64/README.md) | 399.4 | 1.483 | 75% | 189.1 | 228.9 | 222.0 | 0% arrays, 1% vector |

Engine: behaviour 11, source aaca1db7a1d9, accelforge.
