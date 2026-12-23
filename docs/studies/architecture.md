# Using VLSR as a computer architect: three questions

23 December 2026. Written by someone who works on many-core chips, on-chip networks, chiplets and the cost of silicon, and had not used VLSR before.
Each question, the hand estimate and VLSR's answer were committed before the measured numbers were opened. What had been seen by then is said for each.

```bash
python -m vlsr.ideas.library.study_architecture_chiplets
python -m vlsr.ideas.library.study_architecture_tiled
python -m vlsr.ideas.library.study_architecture_fleet
```

## 1. How many chiplets is one layer worth?

**Why it matters.** A package of small dies is cheaper than one large die. The saving is known before tape-out, the loss is not: a layer spread over more dies has less work on each and
sends its inputs and sums further. Whoever picks the chiplet's size needs the point where more of them stop helping.

**Measured by:** Shao et al., [Simba, MICRO 2019](https://people.eecs.berkeley.edu/~ysshao/assets/papers/shao2019-micro.pdf). 36 chiplets of 16 PEs in 16 nm on an organic substrate, ResNet-50, one image.
Cost: AMD, [EPYC and NUMA](https://www.amd.com/content/dam/amd/en/documents/epyc-business-docs/white-papers/AMD-Optimizes-EPYC-Memory-With-NUMA.pdf), four 213 mm2 dies against one of 777.
Seen before the prediction: the abstract, Tables 1 to 3, the method, the names of the layers, and AMD's ratio.

**By hand,** res3a_branch1 (103 M products, 0.2 MB in, 0.4 MB out):
one chiplet does 1,024 products a clock, so 100,000 clocks on one and 3,136 on 32. A package link carries 97 bytes a clock. The sums crossing it with the inputs split 8 ways are
784 x 128 x 3 bytes, 3,100 clocks: just under the work. Ten hops are 200 clocks. So: near linear, 27 to 30 times faster on 32.

**VLSR.** The package interface is the measured one of Table 2: 100 GB/s a chiplet, 20 ns a hop. Time over the fewest chiplets that hold the weights, best of all uniform tilings:

| Layer | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| res2a_branch1 | 1 | 0.501 | 0.252 | 0.127 | 0.067 | 0.034 |
| res2a_branch2b | 1 | 0.500 | 0.250 | 0.125 | 0.062 | 0.036 |
| res3a_branch1 | 1 | 0.500 | 0.250 | 0.125 | 0.063 | 0.033 |
| res3a_branch2a | 1 | 0.500 | 0.251 | 0.127 | 0.066 | 0.037 |
| res4a_branch1 | 1 | 0.500 | 0.250 | 0.125 | 0.063 | 0.032 |
| res5a_branch1 | does not fit | does not fit | 1 | 0.501 | 0.252 | 0.128 |

- 32 chiplets are always the best, and 27 to 31 times as fast as one.
- 16 PEs on one chiplet or on 16 chiplets take the same time.
- res3a_branch1 on 32 chiplets: 1.25 times as long with a quarter of the package bandwidth, 1.18 with eight times the hop latency. On 4 chiplets neither changes anything.
- Four small dies cost 0.59 of the large one at 0.1 defects/cm2, 0.66 at 0.07 and 0.43 at 0.2. No price is involved.

**Expected to fail.** Nothing here makes a chiplet wait for a message to be packed, routed, or for the last chiplet to say it is done. I expect the silicon to stop gaining well before 32.

## 2. How large must a product be to fill a mesh of cores?

**Why it matters.** Chips built as a grid of cores with their own SRAM quote the sum of the cores. A compiler writer or a buyer needs the size from which the grid is full, and whether operands that start in
DRAM move it.

**Measured by:** Tenstorrent, [Matrix Multiply FLOPS](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/GEMM_FLOPS/GEMM_FLOPS.md): Wormhole n150 (8 x 8 cores) and Blackhole p150 (13 x 10), both inputs and the output
in DRAM. Seen before the prediction: the method, and the sizes and formats of the rows. The result columns were not printed.

**By hand,** N cubed on the n150 in BF16: the work takes N^3 / 65,536 clocks. Both inputs stream in beside it, the output leaves after it:
max(work, 4 N^2 / 265) + 2 N^2 / 265. That is 35% of the peak at 512, 67% at 1,024, 81% at 2,048 and 89% at 4,096.

**VLSR,** from the shipped presets, described three ways:

| Share of the peak | | in SRAM (what a first try gives) | operands placed in DRAM | with a nest over the mesh |
|---|---|---:|---:|---:|
| n150, BF16 | 512 x 512 x 512 | 99% | 34% | 33% |
| | 1,024 x 1,024 x 1,024 | 100% | 69% | 67% |
| | 2,048 x 2,048 x 2,048 | 100% | 100% | 99% |
| | 4,096 x 4,096 x 4,096 | does not fit | 100% | 99% |
| n150, BFP8 | 1,024 x 1,024 x 1,024 | 100% | 65% | 63% |
| | 2,048 x 2,048 x 2,048 | 100% | 100% | 98% |
| n150, BFP4 | 1,024 x 1,024 x 1,024 | 100% | 99% | 97% |
| p150, BF16 | 640 x 832 x 832 | 100% | 36% | 35% |
| | 1,280 x 1,664 x 1,664 | 100% | 72% | 71% |
| | 2,560 x 3,328 x 3,328 | 100% | 100% | 99% |
| | 5,120 x 6,656 x 6,656 | does not fit | 100% | 99% |

The hand count and the nest disagree above 1,024. The nest spreads the writing of the output over the whole run, though no output is finished before the last block of K. That is VLSR's error, not the hand's.

## 3. Should generation run on last year's accelerator?

**Why it matters.** A fleet has two generations in it. If a token of output is bound by memory, the new machine's extra arithmetic is paid for and idle.

**Measured by:** Patel et al., [Splitwise, ISCA 2024](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf), Table IV: Llama 2 70B under vLLM on eight A100s ($17.6 an hour) and eight H100s ($38).
Seen before the prediction: Tables I and III, the request sizes, and the abstract, which says that generation does not need the latest GPU.

**By hand.** A token reads 17.3 GB on each accelerator: 8.5 ms on the A100, 5.2 on the H100, 0.61. A prompt of 1,500 is 26 TFLOP on each: 84 and 27 ms, 0.32. The H100 costs 2.16 times as much an hour, so an output token costs
1.3 times as much on it and a prompt 0.7.

**VLSR:**

| Alone on the server | First token | Each token | Whole request | Dollars per 1,000 | Accelerators' energy |
|---|---:|---:|---:|---:|---:|
| A100, coding (1,500 in, 13 out) | 135 ms | 18.7 ms | 359 ms | 1.76 | 0.16 Wh |
| H100 | 66 ms | 15.0 ms | 246 ms | 2.60 | 0.10 Wh |
| A100, conversation (1,020 in, 129 out) | 94 ms | 18.7 ms | 2,487 ms | 12.2 | 0.98 Wh |
| H100 | 48 ms | 15.0 ms | 1,965 ms | 20.7 | 0.57 Wh |
| **H100 over A100, coding** | **0.49** | **0.80** | **0.69** | **1.48** | **0.63** |
| **conversation** | **0.51** | **0.80** | **0.79** | **1.71** | **0.59** |

So output tokens belong on the A100 by price, and prompts are even. The network is 8.7 of the 15 ms and is the same on both, which is why the ratio is not 0.61.
