# LLMCompass vs Noble Woods on the held-out half of LLMCompass's A100 measurements

Noble Woods' A100 inputs were fitted on the other half only (`fit/fit.py`, 28 points):
* sustained fp16 GEMM efficiency 0.879;
* launch cost per kernel: 7.7 µs on the tensor cores, 16.9 µs on the vector units;
* kernels per call: layernorm 3, GELU 3;
* allreduce per-step latency 0.68 µs.

LLMCompass's numbers are its own simulations with the per-call overheads its scripts add. Those overheads were set on all of these measurements, so LLMCompass is not held out.

## matmul (held out: 128, 512, 2048, 8192, 32768)

| size | measured (µs) | LLMCompass (µs) | Noble Woods (µs) | Noble Woods before (µs) | meas/LLMC | meas/NW |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 200.3 | 179.6 | 204.2 | 173.3 | 1.12 | 0.98 |
| 512 | 611.8 | 577.6 | 571.7 | 497.5 | 1.06 | 1.07 |
| 2048 | 2358.6 | 2216.0 | 2263.8 | 1984.7 | 1.06 | 1.04 |
| 8192 | 61134.6 | 60726.4 | 9032.1 | 7933.7 | 1.01 | 6.77 |
| 32768 | 35440.7 | 35009.2 | 36105.5 | 31731.9 | 1.01 | 0.98 |

## softmax (held out: 64, 256, 1024, 4096, 16384)

| size | measured (µs) | LLMCompass (µs) | Noble Woods (µs) | Noble Woods before (µs) | meas/LLMC | meas/NW |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 13.4 | 12.9 | 17.2 | 0.3 | 1.03 | 0.78 |
| 256 | 15.3 | 15.7 | 18.0 | 1.1 | 0.97 | 0.85 |
| 1024 | 27.4 | 26.5 | 21.1 | 4.2 | 1.04 | 1.30 |
| 4096 | 481.4 | 475.7 | 36.5 | 19.6 | 1.01 | 13.20 |
| 16384 | 277.3 | 253.4 | 170.7 | 153.8 | 1.09 | 1.62 |

## layernorm (held out: 64, 256, 1024, 4096, 16384)

| size | measured (µs) | LLMCompass (µs) | Noble Woods (µs) | Noble Woods before (µs) | meas/LLMC | meas/NW |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 54.1 | 46.1 | 50.7 | 0.1 | 1.18 | 1.07 |
| 256 | 53.5 | 47.6 | 50.8 | 0.4 | 1.12 | 1.05 |
| 1024 | 53.2 | 53.8 | 51.2 | 1.4 | 0.99 | 1.04 |
| 4096 | 347.9 | 322.4 | 57.2 | 19.6 | 1.08 | 6.08 |
| 16384 | 318.9 | 224.9 | 170.7 | 153.8 | 1.42 | 1.87 |

## gelu (held out: 2048, 8192, 32768, 131072, 524288, 2097152, 8388608, 33554432, 134217728, 536870912)

| size | measured (µs) | LLMCompass (µs) | Noble Woods (µs) | Noble Woods before (µs) | meas/LLMC | meas/NW |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 47.2 | 45.0 | 50.7 | 0.0 | 1.05 | 0.93 |
| 8192 | 48.2 | 45.0 | 50.7 | 0.0 | 1.07 | 0.95 |
| 32768 | 47.6 | 45.1 | 50.7 | 0.1 | 1.05 | 0.94 |
| 131072 | 47.9 | 45.3 | 50.8 | 0.2 | 1.06 | 0.94 |
| 524288 | 46.8 | 46.3 | 50.9 | 0.6 | 1.01 | 0.92 |
| 2097152 | 47.7 | 50.3 | 51.4 | 2.2 | 0.95 | 0.93 |
| 8388608 | 59.1 | 66.1 | 53.7 | 9.0 | 0.89 | 1.10 |
| 33554432 | 121.1 | 129.4 | 93.9 | 77.0 | 0.94 | 1.29 |
| 134217728 | 372.6 | 382.7 | 324.2 | 307.3 | 0.97 | 1.15 |
| 536870912 | 1375.4 | 1395.7 | 1245.6 | 1228.7 | 0.99 | 1.10 |

## GPT-3 175B layer, TP 4, prefill

| op | measured (µs) | LLMCompass (µs) | Noble Woods (µs) | Noble Woods before (µs) | meas/LLMC | meas/NW |
|---|---:|---:|---:|---:|---:|---:|
| qkv | 13721.8 | 13206.7 | 13559.8 | 11901.9 | 1.04 | 1.01 |
| q_mul_k | 1881.1 | 1525.9 | 1187.0 | 1036.8 | 1.23 | 1.58 |
| a_mul_v | 1183.2 | 914.0 | 1187.0 | 1036.8 | 1.29 | 1.00 |
| h_matmul0 | 4540.3 | 5002.7 | 4519.9 | 3967.3 | 0.91 | 1.00 |
| h1_matmul1 | 17464.3 | 17519.5 | 18056.6 | 15866.4 | 1.00 | 0.97 |
| h2_matmul2 | 17485.6 | 17519.5 | 18056.6 | 15866.4 | 1.00 | 0.97 |
| softmax | 2801.5 | 2768.5 | 1859.9 | 1843.0 | 1.01 | 1.51 |
| layernorm | 681.6 | 461.0 | 477.8 | 460.9 | 1.48 | 1.43 |
| gelu | 524.3 | 551.5 | 477.8 | 460.9 | 0.95 | 1.10 |
| allreduce | 2890.9 | 2700.6 | 2038.3 | 2137.8 | 1.07 | 1.42 |
| **layer total** | 66747 | 65332 | 63937 | | 1.02 | 1.04 |

## GPT-3 175B layer, TP 4, decode (allreduce used for fitting, not scored)

| op | measured (µs) | LLMCompass (µs) | Noble Woods (µs) | Noble Woods before (µs) | meas/LLMC | meas/NW |
|---|---:|---:|---:|---:|---:|---:|
| qkv | 212.4 | 175.4 | 170.5 | 131.3 | 1.21 | 1.25 |
| q_mul_k | 106.1 | 95.7 | 106.0 | 87.0 | 1.11 | 1.00 |
| a_mul_v | 138.6 | 95.7 | 106.0 | 87.0 | 1.45 | 1.31 |
| h_matmul0 | 68.9 | 58.5 | 56.8 | 43.8 | 1.18 | 1.21 |
| h1_matmul1 | 186.0 | 170.0 | 204.2 | 173.3 | 1.09 | 0.91 |
| h2_matmul2 | 186.1 | 170.0 | 204.2 | 173.3 | 1.09 | 0.91 |
| softmax | 16.7 | 14.6 | 17.5 | 0.6 | 1.14 | 0.95 |
| layernorm | 48.0 | 45.7 | 50.7 | 0.1 | 1.05 | 0.95 |
| gelu | 47.9 | 45.3 | 50.7 | 0.1 | 1.06 | 0.94 |
| allreduce (fit) | 26.0 | 28.1 | 26.0 | 125.5 | 0.93 | 1.00 |
| **layer total** | 1111 | 973 | 1070 | | 1.14 | 1.04 |

## Geometric-mean error factor on the held-out points

| suite | n | LLMCompass | Noble Woods | Noble Woods before |
|---|---:|---:|---:|---:|
| matmul | 5 | ×1.05 | ×1.51 | ×1.71 |
| matmul without M = 8192 | 4 | ×1.06 | ×1.04 | |
| softmax | 5 | ×1.04 | ×2.11 | ×11.32 |
| layernorm | 5 | ×1.15 | ×1.68 | ×38.77 |
| gelu | 10 | ×1.05 | ×1.10 | ×39.57 |
| gpt3_prefill | 10 | ×1.12 | ×1.19 | ×1.28 |
| gpt3_decode | 9 | ×1.15 | ×1.12 | ×7.04 |
