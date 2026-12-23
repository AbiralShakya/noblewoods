# Using VLSR as a computer architect: three questions

23 December 2026. Written by someone who works on many-core chips, on-chip networks, chiplets and the cost of silicon, and had not used VLSR before.
Each question, the hand estimate and VLSR's answer were committed before the measured numbers were opened (commit "Three questions of a computer architect"). What had been seen by then is said for each.

```bash
python -m vlsr.ideas.library.study_architecture_chiplets measured      # half a minute each; without `measured`, VLSR's answer alone
python -m vlsr.ideas.library.study_architecture_tiled measured
python -m vlsr.ideas.library.study_architecture_fleet measured
pytest tests/test_study_architecture.py                               # 10 seconds
```

| Question | Does the published conclusion come out? | Error |
|---|---|---|
| 1. How many chiplets is one layer worth? | **No.** VLSR: always 32. Silicon: 8 for two of three kinds of layer | 2 to 25 times too fast; with one published number added, 0.4 to 1.5 times the measured time |
| 2. How large must a product be to fill a mesh of cores? | **No.** VLSR: full from 1,024 x 2,048 x 2,048. Silicon: never above 54% (n150) and 78% (p150) in BF16 with the default program | 1.2 to 2 times too fast; with five runs used to characterize two chips, 101 of 131 others within 10% |
| 3. Should generation run on last year's accelerator? | By price, yes. By energy it cannot be compared | Ratios 4 to 34% off, absolute times 1.4 to 2.8 times too fast, power 1.9 to 2.4 times too low |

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

### Measured

Time over one chiplet's (Fig. 7, read to 0.01). One chiplet is taken at the 63% of its peak the group measured later.

| Layer | Chiplets | Measured | VLSR, free overlap | One position in flight | 31 clocks a position |
|---|---:|---:|---:|---:|---:|
| res2[a-c]_branch2b | 4 | 0.783 | 0.158 | 2.57 | 0.694 |
| | 8 | **0.415** | 0.079 | 3.26 | 0.624 |
| | 32 | 0.545 | **0.022** | 5.42 | 0.573 |
| res3a_branch1 | 4 | 0.419 | 0.158 | 0.84 | 0.309 |
| | 8 | **0.257** | 0.080 | 0.96 | 0.231 |
| | 32 | 0.269 | **0.022** | 1.52 | 0.172 |
| res5[a-c]_branch2b | 8 | 0.147 | 0.080 | 0.13 | 0.088 |
| | 32 | **0.077** | **0.021** | 0.10 | 0.030 |

- **The conclusion is wrong, and nothing in the output warned of it.** The paper puts 12 of ResNet-50's 53 layers with res3a_branch1 and 17 with res2b: those stop at 8. VLSR sends all of them to 32.
- **On one chiplet it is wrong as well.** res4[b-f]_branch2a gains 4.0 times from 16 PEs (Fig. 6), VLSR says 16. The paper blames the global buffer's SRAM, whose rate it does not give.
  One PE on each of 16 chiplets gains 2.0 times; VLSR 15.9.
- **Fig. 9 shows the cause.** Four chiplets moved apart on the package, same tiling: 1, 1.36, 1.73, 2.11, 2.51. A straight line in distance means the chiplets wait for each other. With free overlap VLSR has 1.01 at the end. With one position in flight
  it has 1, 1.23, 1.46, 1.70, 1.93: the right shape, and 60% of the slope.
- **One number repairs most of it.** The group's later paper ([Zimmer et al., JSSC 2020](https://people.eecs.berkeley.edu/~ysshao/assets/papers/rc18-jsscc2020.pdf), Section IV-E) says that res4a_branch1 on 32 chips spends 4,096 clocks on work and 6,000 on synchronization.
  That layer has 196 positions, so 31 clocks each. Given to VLSR as `"start": 31`, the three layers above, which it was not taken from, come out at 0.89 to 1.50, 0.64 to 0.90 and 0.39 to 0.60 of the measured time. That it goes by position is my reading, not the paper's.
- Fig. 8: twice the package network's speed saves 27% of res3a_branch1 on 32 chiplets. VLSR: nothing.
- The cost side holds: AMD says under 60% (0.59 on [its 2017 slide](https://www.techpowerup.com/236430/amd-defends-mcm-approach-for-building-32-core-epyc-huge-cost-savings-of-41), as reported), VLSR 0.586 at its default 0.1 defects/cm2. No defect density for that process is published, and 0.07 to 0.2 gives 0.66 to 0.43, so this is agreement with a likely value and not a test.

**The pack's 16 nm parts beside this chip.** The node was added for this study. Areas after synthesis (MICRO, Table 3), energy at 0.72 V (JSSC, Fig. 9).

| | Pack | Chip | Off |
|---|---:|---:|---:|
| SRAM of 32, 8 and 64 KiB, um2 | 54,400; 13,600; 108,800 | 41,000; 11,000; 125,000 | +33%, +24%, -13% |
| Reading inputs, a clock; sums in and out, a clock, pJ | 1.66; 9.74 | 1.92; 9.86 | -14%, -1% |
| 64 multiply-adds, um2; one of them, pJ | 28,600; 0.222 | 12,000; 0.108 | **+138%, +106%** |
| Router, um2 | 6,800 | 19,000 | **-64%** |

The array's cell is a pipelined systolic cell and theirs an eight-wide dot product, which is a different circuit and not a scaling error. The router lacks their multicast.

**What VLSR gave that a page did not.** For the prediction, nothing: the page gave the same wrong answer in ten minutes. Afterwards, the two extremes, and a place to put the synchronization and see it move every layer.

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

### Measured

172 of the vendor's runs, elapsed time with commands replayed from a trace. VLSR's time over the measured one, median (least to most), without the five runs used for characterization:

| Chip | First input and result in | Rows | Runs | Preset, operands placed | With the mesh | With measured parts |
|---|---|---|---:|---:|---:|---:|
| n150 | SRAM, tuned | 1,024 up | 22 | 0.55 (0.36 to 0.75) | 0.56 (0.37 to 0.76) | **1.01 (0.98 to 1.06)** |
| | | 512 | 9 | 0.24 (0.10 to 0.32) | 0.28 (0.19 to 0.34) | 0.78 (0.72 to 1.05) |
| | DRAM, tuned | 1,024 up | 13 | 0.59 (0.43 to 0.76) | 0.64 (0.59 to 0.89) | 1.07 (0.90 to 1.18) |
| | DRAM, default program | 1,024 up | 30 | 0.51 (0.30 to 0.70) | 0.59 (0.32 to 0.76) | 0.94 (0.58 to 1.13) |
| | | 512 | 9 | 0.14 (0.08 to 0.30) | 0.18 (0.10 to 0.32) | **0.27 (0.21 to 0.91)** |
| p150 | SRAM, tuned | 1,024 up | 23 | 0.83 (0.48 to 0.89) | 0.84 (0.49 to 0.89) | **1.00 (0.96 to 1.07)** |
| | | 640 | 9 | 0.29 (0.11 to 0.57) | 0.37 (0.21 to 0.58) | 0.82 (0.68 to 1.08) |
| | DRAM, tuned | 1,024 up | 13 | 0.77 (0.65 to 0.89) | 0.86 (0.65 to 1.14) | 0.95 (0.72 to 1.28) |
| | DRAM, default program | 1,024 up | 30 | 0.73 (0.39 to 0.85) | 0.85 (0.47 to 0.91) | 0.96 (0.76 to 1.01) |
| | | 640 | 9 | 0.38 (0.14 to 0.63) | 0.41 (0.24 to 0.64) | 0.80 (0.71 to 0.92) |

- **"Full" does not exist.** Share of the peak in BF16, default program: n150 10, 24, 44 and 52% at 512, 1,024, 2,048 and 4,096 cubed; p150 14, 41, 66 and 78% on the like. VLSR said 34, 69, 100, 100 and 36, 72, 100, 100. No preset answer is within 10% of any of the 131 larger runs.
- **It says the two chips fill alike.** The vendor's first conclusion is that they do not: 32% of n150's settings pass 80% of the peak on the device's own clock, 61% of p150's.
- **Three things were missing, and each can be put in as a part.** Time over work is a straight line on both chips.
  - *Launch*: 7.7 us (n150) and 8.7 us (p150) when the work goes to zero. The presets say `null`: not published as a specification.
  - *Slope*: 1.32 (n150) and 1.11 (p150) in BFP4. On the n150, 5 clocks for every tile's 16. On the p150 it is the same share in every format, as a clock of 1.22 GHz in place of 1.35 would be; I did not find a cause.
  - *Unpacking, n150*: a tile's product takes 55 clocks in BF16 and not 32. Taken as a rate into the matrix unit that is 46 bytes a clock, where the SRAM's banks give 256 and the preset's own note says the unpackers reach 80.
- **BFP8 tests that reading.** Its 29 clocks a tile were not used, and the same 46 bytes a clock gives them to 1.5%. So on the n150 a narrower format pays beyond its multiplications: BF16 to BFP4 at 3,072 cubed is 2.61 times as fast, 2.58 with the part in, 2.00 from the preset.
- **What is held out is the constants, not the form.** I saw the whole SRAM table before choosing these three terms.
- **Still wrong:** products of 512 or 640 rows. The library's default program then uses part of the grid (9% of the peak on the device's clock), which is its choice and not the chip's. Where everything starts in DRAM the middle sizes stay up to 40% fast.
- The vendor's own network tests expect 28 to 31 bytes a clock of a lane's 32 between two cores and 14 to 25 when one core sends to all ([test_bounds.yaml](https://github.com/tenstorrent/tt-metal/blob/main/tests/tt_metal/tt_metal/data_movement/python/test_mappings/test_bounds.yaml)). The nest multicasts at 32. It did not bind here.

**What VLSR gave that a page did not.** At first less than the page: the hand count had the result leave at the end, and VLSR's nest did not until this study corrected it. With the three parts in, a good deal: one description that carries over sizes, formats, and where the operands are,
which a page would need a new derivation for each time.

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

### Measured

| Alone on the server, medians | First token | Each token | Whole request | Dollars per 1,000, from the time | Energy, as printed |
|---|---:|---:|---:|---:|---:|
| A100, coding | 185 ms | 52 ms | 856 ms | 4.18 | 1.37 Wh |
| H100 | 95 ms | 31 ms | 493 ms | 5.20 | 1.37 Wh |
| A100, conversation | 155 ms | 40 ms | 4,957 ms | 24.2 | 7.9 Wh |
| H100 | 84 ms | 28 ms | 3,387 ms | 35.8 | 9.4 Wh |
| **H100 over A100, coding** | **0.51** (VLSR 0.49, hand 0.32) | **0.60** (0.80, 0.61) | **0.58** (0.69) | **1.24** (1.48) | 1.00 (0.63) |
| **conversation** | **0.54** (0.51) | **0.70** (0.80) | **0.68** (0.79) | **1.48** (1.71) | 1.19 (0.59) |

- **By price the conclusion comes out.** A request costs 1.2 to 1.5 times as much on the H100; VLSR says 1.5 to 1.7.
- **The first token's ratio is right to 5%** and the hand estimate is not: a third to a half of the prompt's time is the network, which hardly gets faster.
- **Each token's ratio is 14 to 34% too high, for the same reason.** 8.7 of 15 ms is 160 all-reduces at 54 us, extrapolated from four A100s. [arch_scale.md](../results/arch_scale.md) already found that figure 2.4 times too slow beside a published one for newer links.
- **Absolute times are 1.4 to 2.8 times too short.** The software of late 2023 is in the measurement and not in VLSR. I cannot say how much of the gap is its.
- **The energy column is not a measurement.** It works out to 5.7 to 5.8 kW and 10.0 kW in both rows whatever the server was doing, and its ratio is the time's times 700 W over 400. It is the servers' rating times the time. VLSR's is what the accelerators draw, so the two answer different questions.
- **What the paper does measure is power, and VLSR is far below it.** Llama on the H100, Fig. 8: 0.86 of the rating on a prompt of 1,024 tokens and 0.44 while generating. VLSR: 0.46 and 0.18. Any cost of ownership with power in it is too low for lightly loaded servers.

**What VLSR gave that a page did not.** The network's share in both phases, which is what corrected the first token. For the price of a token, the page was closer.

## Ideal assumptions met

| Assumption | Question | Size there | Can a user change it? |
|---|---|---|---|
| Chiplets never wait to agree | 1 | 6,000 of 10,100 clocks on 32 | Yes, `start` on a level of the nest. Somebody must know the number |
| All positions in flight at once | 1 | 1.0 against 2.5 when four chiplets move apart | One or all (`overlap`); no window between them |
| A buffer serves its network ports at full rate | 1 | 4.0 against 16 times from 16 PEs | Yes, its bandwidth. Not published for this chip |
| No contention, no arbitration; multicast at the full lane | 1, 2 | a multicast lane reaches 44 to 77% on the n150 in the vendor's tests | Only by lowering the lane's width |
| Operands start in the nearest memory with room | 2 | 99% of peak and not 34% at 512 cubed | Yes, `place`. `price` now prints where they are |
| The multiplier takes operands as fast as the SRAM's banks give them | 2 | 1.7 times in BF16, 1.8 in BFP8 on the n150 | Yes, a part between them |
| No clock lost between tiles | 2 | 1.32 and 1.11 times | Yes, `start` or the clock |
| An operation starts at no cost | 2 | 8 us: four times the work at 512 cubed | Yes, `launch_overhead_us`. `price` now says when it is unknown |
| A finished result leaves during the work | 2 | up to 24% at 2,048 cubed; 36% at worst against events | Corrected for nests. Without a nest it still does |
| The compute divides by the number of chips | 3 | not separable here | `--formats` simulates each chip's own share |
| Collectives scale from four A100s | 3 | 8.7 of 15 ms | `nvlink5_latency` for the newest links only |
| Idle and partly busy accelerators draw little | 3 | 127 W against about 308 | The preset's `static_power_w` |
| Power limit: half the clock or none | our own chips | 27% of speed (below) | Yes, now: `accuracy: {clock_search: fine}` |

## Where I had to open the source

Each was a hole in the docs or the interface. Done means changed on this branch.

| | |
|---|---|
| The README does not say that machines, nests and ideas exist | Done: a line in its table |
| No public way to price one product. The published-machine examples use private helpers | Done: `operation` and `price` |
| No page lists the fields of a nest, or what a hand-written memory needs | Done: [YOUR_MACHINE.md](../YOUR_MACHINE.md) |
| Fifteen files refer to `docs/backends/PRESETS.md`, which did not exist | Done |
| No 16, 14 or 12 nm, where most published research silicon is | Done for 16 nm, for machines of parts. 14 and 12 are not |
| An INT8 partial sum counts as one byte when the unit states no accumulator, silently | Done: said in the notes; 24-bit sums exist |
| On a mesh with no ramp the hops of a sum vanish, and bytes sent stop by stop travel one hop | Done, by hand counts |
| A size such as `"4096 / lanes"` was refused although it is fine on the machine | Done |
| A mesh could not be added to a preset whose board states one static power | Done: its leakage joins that figure |
| Added parts pushed a preset over its power limit and the clock fell by a third, unsaid | Done: `price` prints it. The cause, multipliers that carry the whole board's power, is the preset's |
| `vlsr rack` simulated a chip for 42 seconds and then said "topology does not hold N" | Done: at once, with the counts that work |
| A die at 14 nm: `KeyError: no row for node 14` | Done: names those that have a price |
| No topology is a server of eight A100s | Open. The H100's with two thirds of the port stands in |
| A core of a tiled preset is three units, and resizing one is refused | Open; the page shows the loop |
| A mesh cannot state its own energy a bit, so a package network cannot | Open |

## The clock under a power limit

`select_operating_point` tried half the clock, then a quarter. `accuracy: {clock_search: fine}` looks between the last clock that failed and the first that passed, to 1/128, and only ever returns a clock it tested.
0.6B, one sequence of 4,096, backward, on `nw45_vlsr_realistic` with low-swing buses and faster cells, limit 160 W:

| Cells' period, times today's | 0.40 | 0.34 | 0.30 | 0.25 |
|---|---:|---:|---:|---:|
| Tokens/s, as before | 2,287 | 2,535 | 2,674 | **1,965** |
| with the fine search | 2,287 | 2,535 | 2,674 | **2,692** (clock 0.859, 159 W, energy a token -8.5%) |

Before, a faster cell made the chip 27% slower. Nine shipped chip specs at 45 and 7 nm, decoding and training a 135M model at 25 C, run below their limit at full clock, so the option moves none of them. Off, results are the same to the last digit on the chip above.
Presets with a board limit solve their clock another way and were never halved.

## What blocks the most questions, in order

1. **Messages in flight.** A network has distance and width and nothing between one tile outstanding and all of them: no window, credit, arbitration or congestion. Every question about how far to spread work over cores or chiplets depends on it. Question 1 shows the cost: 5 to 240 times between the two ends on 32 chiplets.
2. **What a chip does below its rates.** The two Tenstorrent presets ship at 1.2 to 2 times the speed of the vendor's own table, and three public numbers fix that. They should be an option of the preset, as the A100's launch times are. The same is likely of every preset built from a data sheet alone.
3. **Power away from full load.** 1.9 to 2.4 times too low on the H100. It decides cost of ownership.
4. **Collectives on eight chips** rest on four A100s. One published curve for an eight-GPU server would settle question 3's token.
5. **Routers.** The pack's has no multicast and little buffering, and is 2.8 times smaller than a real one at 16 nm.
6. **Bursts.** With several output tiles on one port the count is still up to 35% fast against events, because a port that finishes one burst delays the next input.
7. **A logical 8 by 4 spread on a 6 by 6 package** cannot be folded; it is priced as if the package were 8 by 4.

## Verdict

**Would I use it next week? For two things.** To describe a tiled chip I have three measurements of, and ask what another SRAM size, format, lane or DRAM does to it: 45 of 45 larger runs from SRAM came within 7%, which no spreadsheet of mine does across formats and sizes. And as the
place where a chip's area, its yield and its step sit in one script, with sources on the numbers.

**Not for** how many chiplets or cores to spread a layer over, unless I bring the synchronization cost myself. Not for energy or cost of ownership of a server that is not full.

**What would make me close it.** The first command I tried printed "100% of peak" for a product that the chip runs at 44%, and said nothing. The first chiplet study I ran gave the opposite of the silicon with three digits. Both answers are what a page of arithmetic gives, and a page does not look like
a simulator. The tool earns its place once somebody has put measured numbers into it; before that it should say, on every answer, which of its rates nobody has checked.
