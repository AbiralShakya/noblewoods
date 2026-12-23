# Headline numbers before and after the changes of 23 December 2026

At 4,096 tokens, for the chips that run the step, `vlsr roofline`'s speed and energy. Everything is modelled. `python repro/headline_numbers.py run FILE.json` makes a set, `table BEFORE.json AFTER.json` compares two.

## GPUs: the checkpoint's own format in place of INT8

`vlsr roofline`, `compare`, `vlsr.run`, the tables and the workbench started a GPU preset from INT8 weights and products with a BF16 cache. They now price the checkpoint as it was released, BF16 for these two models, as the command line did
([NUMBER_FORMATS.md](../NUMBER_FORMATS.md)). Before is INT8, after is BF16, on one engine (behaviour 8).

| Chip | Model | Step | Before: tokens/s, energy a token | After | Speed | Energy |
|---|---|---|---:|---:|---:|---:|
| `nvidia_a100_sxm4_80gb` | qwen3_8b | decode, 1 | 132.3, 1,441 mJ | 109, 2,353 mJ | x 0.823 | x 1.633 |
| `nvidia_a100_sxm4_80gb` | qwen3_8b | decode, 16 | 1,592, 169.6 mJ | 1,114, 244.9 mJ | x 0.700 | x 1.444 |
| `nvidia_a100_sxm4_80gb` | qwen3_8b | decode, 64 | 2,396, 116.7 mJ | 2,063, 139.5 mJ | x 0.861 | x 1.196 |
| `nvidia_a100_sxm4_80gb` | qwen3_8b | prefill, 1 | 32,083, 10.61 mJ | 17,990, 18.23 mJ | x 0.561 | x 1.718 |
| `nvidia_a100_sxm4_80gb` | qwen4_35b_a3b | decode, 1 | 49.2, 1,955 mJ | 46.04, 2,410 mJ | x 0.936 | x 1.233 |
| `nvidia_a100_sxm4_80gb` | qwen4_35b_a3b | decode, 16 | 763.1, 224.2 mJ | 745.6, 327.6 mJ | x 0.977 | x 1.461 |
| `nvidia_a100_sxm4_80gb` | qwen4_35b_a3b | decode, 64 | 2,460, 105.5 mJ | 1,419, 181.3 mJ | x 0.577 | x 1.719 |
| `nvidia_a100_sxm4_80gb` | qwen4_35b_a3b | prefill, 1 | 21,975, 9.127 mJ | 21,975, 13.44 mJ | x 1.000 | x 1.473 |
| `nvidia_h100_sxm` | qwen3_8b | decode, 1 | 314.2, 676.7 mJ | 170.9, 1,279 mJ | x 0.544 | x 1.891 |
| `nvidia_h100_sxm` | qwen3_8b | decode, 16 | 2,371, 97.02 mJ | 1,699, 139.1 mJ | x 0.717 | x 1.433 |
| `nvidia_h100_sxm` | qwen3_8b | decode, 64 | 3,527, 68.02 mJ | 3,074, 82.04 mJ | x 0.872 | x 1.206 |
| `nvidia_h100_sxm` | qwen3_8b | prefill, 1 | 83,331, 7.541 mJ | 49,683, 12.68 mJ | x 0.596 | x 1.682 |
| `nvidia_h100_sxm` | qwen4_35b_a3b | decode, 1 | 423.5, 368 mJ | does not fit |  |  |
| `nvidia_h100_sxm` | qwen4_35b_a3b | decode, 16 | 1,169, 131.2 mJ | does not fit |  |  |
| `nvidia_h100_sxm` | qwen4_35b_a3b | decode, 64 | 1,381, 110.4 mJ | does not fit |  |  |
| `nvidia_h100_sxm` | qwen4_35b_a3b | prefill, 1 | 93,640, 4.782 mJ | does not fit |  |  |
| `nvidia_b200` | qwen3_8b | decode, 1 | 810.3, 667.1 mJ | 422.7, 1,280 mJ | x 0.522 | x 1.919 |
| `nvidia_b200` | qwen3_8b | decode, 16 | 6,160, 93.64 mJ | 4,290, 134.4 mJ | x 0.696 | x 1.436 |
| `nvidia_b200` | qwen3_8b | decode, 64 | 9,190, 65.02 mJ | 7,904, 77.21 mJ | x 0.860 | x 1.187 |
| `nvidia_b200` | qwen3_8b | prefill, 1 | 157,103, 6.365 mJ | 99,551, 9.799 mJ | x 0.634 | x 1.539 |
| `nvidia_b200` | qwen4_35b_a3b | decode, 1 | 1,392, 338.8 mJ | 803.2, 613.1 mJ | x 0.577 | x 1.810 |
| `nvidia_b200` | qwen4_35b_a3b | decode, 16 | 3,413, 136.4 mJ | 2,006, 226.1 mJ | x 0.588 | x 1.658 |
| `nvidia_b200` | qwen4_35b_a3b | decode, 64 | 5,412, 91.72 mJ | 3,520, 136.6 mJ | x 0.650 | x 1.489 |
| `nvidia_b200` | qwen4_35b_a3b | prefill, 1 | 187,894, 4.266 mJ | 111,178, 7.054 mJ | x 0.592 | x 1.653 |
| `amd_mi300x` | qwen3_8b | decode, 1 | 480.2, 802.5 mJ | 253.4, 1,544 mJ | x 0.528 | x 1.925 |
| `amd_mi300x` | qwen3_8b | decode, 16 | 3,599, 112.8 mJ | 2,535, 162.5 mJ | x 0.704 | x 1.440 |
| `amd_mi300x` | qwen3_8b | decode, 64 | 5,328, 78.36 mJ | 4,612, 93.37 mJ | x 0.866 | x 1.192 |
| `amd_mi300x` | qwen3_8b | prefill, 1 | 107,089, 7.004 mJ | 65,996, 11.36 mJ | x 0.616 | x 1.623 |
| `amd_mi300x` | qwen4_35b_a3b | decode, 1 | 841.7, 388.8 mJ | 508.4, 709.6 mJ | x 0.604 | x 1.825 |
| `amd_mi300x` | qwen4_35b_a3b | decode, 16 | 2,884, 142.2 mJ | 1,814, 232.6 mJ | x 0.629 | x 1.635 |
| `amd_mi300x` | qwen4_35b_a3b | decode, 64 | 4,212, 97.93 mJ | 2,984, 143.4 mJ | x 0.709 | x 1.464 |
| `amd_mi300x` | qwen4_35b_a3b | prefill, 1 | 171,297, 4.104 mJ | 85,290, 7.434 mJ | x 0.498 | x 1.811 |

- **Speed falls by up to half where weights set the time** (one user, prompts): each weight is two bytes, and a BF16 product runs at half the rate. With 64 users the cache, BF16 before and after, takes more of the step.
- **Qwen4-35B-A3B no longer fits one H100.** In BF16 its weights and n-gram table need two, or a stated host link for the table.
- Forward and backward passes were BF16 already and did not move.
- The compute energy of the H100 and B200 has since been split from the power limit again, because reading HBM costs more with random data: 0.3% and 0.5% less for each multiply.

## Our chips: every known correction on

`nw45_vlsr_realistic` and `nw45_vlsr_realistic_128` now count the wait for a partial sum to be read back, choose the number of sums that pays, count HBM's refresh, and pay for SRAM bit lines as drawn
(`accuracy: corrected`, [IDEAL.md](../IDEAL.md)). `nw45_vlsr2` had the first two; it rode out the refresh in a 512 KiB buffer, which is gone. INT8 weights and products and a BF16 cache, as the files state, before and after. Engine behaviour 8.

| Chip | Model | Step | Before: tokens/s, energy a token | After | Speed | Energy |
|---|---|---|---:|---:|---:|---:|
| `nw45_vlsr_realistic` | qwen3_8b | decode, 1 | 66.85, 1,047 mJ | 64.26, 1,068 mJ | x 0.961 | x 1.020 |
| `nw45_vlsr_realistic` | qwen3_8b | decode, 16 | 263, 237.1 mJ | 261, 243.5 mJ | x 0.992 | x 1.027 |
| `nw45_vlsr_realistic` | qwen3_8b | decode, 64 | 270.4, 218.3 mJ | 269.4, 224.3 mJ | x 0.996 | x 1.027 |
| `nw45_vlsr_realistic` | qwen3_8b | train_fwd, 1 | 227.6, 290.5 mJ | 227.6, 292.1 mJ | x 1.000 | x 1.006 |
| `nw45_vlsr_realistic` | qwen3_8b | train_bwd, 1 | 143.9, 552.3 mJ | 143.9, 554.8 mJ | x 1.000 | x 1.005 |
| `nw45_vlsr_realistic` | qwen4_35b_a3b | decode, 1 | 118.9, 518.3 mJ | 113.7, 533.1 mJ | x 0.957 | x 1.029 |
| `nw45_vlsr_realistic` | qwen4_35b_a3b | decode, 16 | 313.5, 185.5 mJ | 305.6, 188.8 mJ | x 0.975 | x 1.018 |
| `nw45_vlsr_realistic` | qwen4_35b_a3b | decode, 64 | 382.6, 138.9 mJ | 374.9, 141.4 mJ | x 0.980 | x 1.018 |
| `nw45_vlsr_realistic` | qwen4_35b_a3b | prefill, 1 | 1,026, 53.95 mJ | 987.2, 56.04 mJ | x 0.962 | x 1.039 |
| `nw45_vlsr_realistic_128` | qwen3_8b | decode, 1 | 55.48, 1,204 mJ | 54.46, 1,215 mJ | x 0.982 | x 1.009 |
| `nw45_vlsr_realistic_128` | qwen3_8b | decode, 16 | 328.5, 222.7 mJ | 326.7, 224.3 mJ | x 0.995 | x 1.007 |
| `nw45_vlsr_realistic_128` | qwen3_8b | decode, 64 | 358.6, 197.5 mJ | 355.6, 199.3 mJ | x 0.992 | x 1.009 |
| `nw45_vlsr_realistic_128` | qwen3_8b | train_fwd, 1 | 280.8, 264.2 mJ | 280.8, 265.1 mJ | x 1.000 | x 1.004 |
| `nw45_vlsr_realistic_128` | qwen3_8b | train_bwd, 1 | 145, 548.1 mJ | 145, 549.4 mJ | x 1.000 | x 1.002 |
| `nw45_vlsr_realistic_128` | qwen4_35b_a3b | decode, 1 | 124.4, 508.4 mJ | 113.5, 541.9 mJ | x 0.913 | x 1.066 |
| `nw45_vlsr_realistic_128` | qwen4_35b_a3b | decode, 16 | 361, 172.4 mJ | 351.2, 175.2 mJ | x 0.973 | x 1.016 |
| `nw45_vlsr_realistic_128` | qwen4_35b_a3b | decode, 64 | 462.2, 124.7 mJ | 453.9, 126.3 mJ | x 0.982 | x 1.012 |
| `nw45_vlsr_realistic_128` | qwen4_35b_a3b | prefill, 1 | 1,112, 49.85 mJ | 1,111, 50.17 mJ | x 0.999 | x 1.006 |
| `nw45_vlsr2` | qwen3_8b | decode, 1 | 65.99, 1,120 mJ | 65.99, 1,121 mJ | x 1.000 | x 1.001 |
| `nw45_vlsr2` | qwen3_8b | decode, 16 | 378.1, 209.6 mJ | 378.1, 210.7 mJ | x 1.000 | x 1.005 |
| `nw45_vlsr2` | qwen3_8b | decode, 64 | 399.4, 188.3 mJ | 399.4, 189.4 mJ | x 1.000 | x 1.006 |
| `nw45_vlsr2` | qwen3_8b | train_fwd, 1 | 322.8, 250 mJ | 322.8, 251 mJ | x 1.000 | x 1.004 |
| `nw45_vlsr2` | qwen3_8b | train_bwd, 1 | 182.9, 513.2 mJ | 182.9, 514.4 mJ | x 1.000 | x 1.002 |
| `nw45_vlsr2` | qwen4_35b_a3b | decode, 1 | 125.9, 530.9 mJ | 125.9, 531.3 mJ | x 1.000 | x 1.001 |
| `nw45_vlsr2` | qwen4_35b_a3b | decode, 16 | 435.3, 157.8 mJ | 435.3, 158.2 mJ | x 1.000 | x 1.003 |
| `nw45_vlsr2` | qwen4_35b_a3b | decode, 64 | 556.9, 113.8 mJ | 556.9, 114.2 mJ | x 1.000 | x 1.004 |
| `nw45_vlsr2` | qwen4_35b_a3b | prefill, 1 | 1,321, 45.83 mJ | 1,321, 46.06 mJ | x 1.000 | x 1.005 |

Qwen4-35B-A3B does not fit one of these chips for training. Prefill of Qwen3-8B was not finished for two of the three. The die still holds everything: 821, 824 and 823 mm2 of 840 used (820 before the extra sums of the first).

Behaviour 10 then lowered the leakage of SRAM below 50 C. Speeds are the same, and energies fall by 0.2 to 1.1%. Tokens/s and mJ a token now, decode:

| Chip | Model | 1 user | 16 users | 64 users |
|---|---|---:|---:|---:|
| `nw45_vlsr_realistic` | qwen3_8b | 64.26; 1,058 | 261; 241.2 | 269.4; 222 |
| `nw45_vlsr_realistic` | qwen4_35b_a3b | 113.7; 527.8 | 305.6; 186.8 | 374.9; 139.7 |
| `nw45_vlsr_realistic_128` | qwen3_8b |  | 326.7; 222.5 |  |
| `nw45_vlsr_realistic_128` | qwen4_35b_a3b |  | 351.2; 173.5 |  |
| `nw45_vlsr2` | qwen3_8b | 65.99; 1,119 | 378.1; 210.3 | 399.4; 189.1 |
| `nw45_vlsr2` | qwen4_35b_a3b | 125.9; 530.3 | 435.3; 157.9 | 556.9; 114 |

The chip files, the README and the quickstart quote these; `python repro/headline_numbers.py quoted FILE.json` lists every quotation that no longer matches a run.
