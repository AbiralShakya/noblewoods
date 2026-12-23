# A digital circuits group tries VLSR

Written by somebody playing a PhD student who has taped out chips and distrusts an energy number with no measurement behind it. 23 December 2026.

```bash
python -m vlsr.ideas.library.study_circuits_sram               # 18 published SRAMs beside ours, 5 seconds
python -m vlsr.ideas.library.study_circuits_hbm                # HBM energy against three H200 boards
python -m vlsr.ideas.library.study_circuits_questions          # the three questions, 10 seconds
python -m vlsr.ideas.library.study_circuits_bitline CARDS      # one bit line in ngspice, 10 seconds
python -m vlsr.ideas.library.study_circuits_cell MODELS        # threshold mismatch and the 6T cell, a minute
pytest tests/test_study_circuits.py                            # hand counts, 15 seconds
```

| Asked | Found |
|---|---|
| Is our SRAM energy 15 to 50% too low? | Not as a bias. Against 18 chips it is 0.84 of silicon with a spread of 2.2 times, and 1.04 for words of 64 bits and more. Two errors of a factor of two cancel in it. It is low for large macros, 0.40 at 64 KiB, and at 28 nm and below, 0.58 |
| Is our SRAM leakage right? | It is 13 times the highest low-leakage macro we found, 11,034 pW a bit, and 2% of the chip's power. Below 50 C it was charged 1.4 times too high on top, now fixed. Our own cell with the kit's high-threshold transistors takes the macro to 3,018, and reads in every corner without being widened |
| Is our HBM energy right? | **It was not.** Its currents were measured with all-zero data. Random data are now the default, by parts: 3.6 pJ a bit in the device for a stream, against 3.44 from a vendor. H200 boards draw 5.8, and 2.2 of that no part explains |
| How does a threshold mismatch enter a transistor? | 36% of its variance as dopants, the rest at the gate, and a published A_VT is that of a pair. The 300 nm cell stands |
| What does a whole interface cost? | 0.29 to 0.6 pJ a bit at 5 nm and below, 4 to 7 times what we can solve. Fifteen of them now have names |
| Three published questions | One within 24% with the right unit, one right in direction and wrong in size, one whose conclusion we missed until leakage was multiplied by the longer access |

## SRAM energy against silicon

`ours` is what a chip file or `machine` charges for the word: 4 KiB OpenRAM banks of 64 bits and their H-tree, 45 nm, 1.0 V. Published energies are moved there by E ~ F V^2, the rule [Cosemans](https://lirias.kuleuven.be/retrieve/76632) (section 8.4) uses for the same chips. Exact table, figure and what each number includes are in `study_circuits_sram.py`.
Eight rows are other groups' chips from his Table 8.6 and three are from [Mori's Table III](https://hdl.handle.net/20.500.14094/90008144): second hand. Seven are from their own authors.

| Chip | Node, size, word, supply | Published, pJ | At 45 nm, 1 V | Ours | Ours over silicon |
|---|---|---:|---:|---:|---:|
| Mai 1998 | 250 nm, 4 KiB x 16, 2.4 V | 55 | 1.72 | 2.15 | 1.25 |
| Yang 2005 | 250 nm, 32 KiB x 32, 2.5 V | 135 | 3.89 | 5 | 1.29 |
| Cosemans 2007 | 180 nm, 8 KiB x 16, 1.6 V | 9.5 | 0.928 | 2.23 | 2.40 |
| Bhavnagarwala 2003 | 130 nm, 32 KiB x 64, 1.5 V | 87.1 | 13.4 | 10 | 0.75 |
| Sharma 2009 | 130 nm, 5 KiB x 20, 0.9 V | 6.5 | 2.78 | 2.78 | 1.00 |
| Cosemans 2009 | 90 nm, 16 KiB x 32, 1.2 V | 8.4 | 2.92 | 4.68 | 1.60 |
| Takeda 2006 | 90 nm, 8 KiB x 16, 1 V | 12.9 | 6.45 | 2.23 | 0.35 |
| Sinangil 2008 | 65 nm, 8 KiB x 128, 1.2 V | 23 | 11.1 | 17.8 | 1.61 |
| Kushida 2009 | 65 nm, 32 KiB x 256, 0.9 V | 35 | 29.9 | 40 | 1.34 |
| Rooseleer 2011 | 65 nm, 32 KiB x 32, 1 V | 3.9 | 2.7 | 5 | 1.85 |
| Ramadurai 2009 | 45 nm, 64 KiB x 16, 1 V | 31.8 | 31.8 | 2.73 | 0.09 |
| Rooseleer 2013 | 40 nm, 32 KiB x 256, 1.1 V | 29 | 27 | 40 | 1.48 |
| Lien 2014 | 40 nm, 64 KiB x 64, 0.65 V | 4.51 | 12 | 10.9 | 0.91 |
| Yoshimoto 2012 | 40 nm, 64 KiB x 16, 0.5 V | 1.25 | 5.62 | 2.73 | 0.49 |
| Yabuuchi 2013 | 28 nm, 64 KiB x 32, 1 V | 4.84 | 7.79 | 5.47 | 0.70 |
| Fujiwara 2013 | 20 nm, 16 KiB x 32, 0.6 V | 2.1 | 13.1 | 4.68 | 0.36 |
| Yabuuchi 2016 | 16 nm, 32 KiB x 64, 0.88 V | 6.04 | 17.6 | 10 | 0.57 |
| Haine 2018 | 28 nm, 8 KiB x 32, 0.55 V | 1.05 | 5.59 | 4.46 | 0.80 |

Geometric mean of ours over silicon, and spread (one standard deviation, as a factor). `drawn` and `sensed` are explained below.

| | Chips | As is | `drawn` | `sensed` |
|---|---:|---:|---:|---:|
| All | 18 | 0.84 (x 2.2) | 1.63 (x 2.2) | 0.75 (x 2.2) |
| Energy is the paper's goal | 9 | 1.10 (x 1.9) | 2.16 (x 1.9) | 0.98 (x 1.9) |
| Density, yield or speed is | 9 | 0.64 (x 2.4) | 1.23 (x 2.4) | 0.57 (x 2.4) |
| 250 to 90 nm | 7 | 1.07 (x 1.9) | 2.13 (x 1.9) | 0.95 (x 1.9) |
| 65 to 40 nm | 7 | 0.81 (x 3.0) | 1.53 (x 3.0) | 0.73 (x 2.9) |
| 28 to 16 nm | 4 | 0.58 (x 1.4) | 1.13 (x 1.4) | 0.52 (x 1.4) |
| Up to 8 KiB | 6 | 1.05 (x 1.9) | 2.14 (x 1.9) | 0.93 (x 1.9) |
| 16 and 32 KiB | 8 | 1.02 (x 1.8) | 1.97 (x 1.8) | 0.91 (x 1.8) |
| 64 KiB | 4 | 0.40 (x 2.9) | 0.74 (x 2.9) | 0.37 (x 2.9) |
| Words of 16 and 20 bits | 6 | 0.59 (x 3.2) | 1.17 (x 3.4) | 0.53 (x 3.2) |
| 32 bits | 6 | 0.96 (x 1.9) | 1.86 (x 1.8) | 0.85 (x 1.9) |
| 64 bits and more | 6 | 1.04 (x 1.5) | 1.99 (x 1.5) | 0.93 (x 1.5) |

- **The spread is the finding.** Four macros of 16 and 32 KiB with 32-bit words take 2.7 to 13.1 pJ after moving them to one node, a factor of five. "The energy of an SRAM" is a design choice worth a factor of two either way.
- With cell area in place of pitch as the length, the means are 0.76, 0.99, 0.58 and 0.95 (all; energy; the rest; 64 bits and more).
- **Narrow words are undercharged.** We charge by the bit. A 16-bit word still opens a 64-bit bank, so it should cost four times as much.
- Eyeriss's buffer ([ideas_machine.md](../results/ideas_machine.md)), 0.36 to 0.52 pJ a bit at 65 nm with its leakage and clocks, is 0.25 to 0.36 at 45 nm. Ours is 0.19: 0.5 to 0.8 of it, like the other chips that were not built for energy.

**At 7 nm we are 2 to 8 times low.** The two 16 and 14 nm chips give 0.06 pJ a bit at 0.7 V, which pitch takes to 0.037 at 7 nm. Ours is 0.016 for 8 KiB. Google's table, a vendor's estimate, has [0.12](https://doi.org/10.1109/ISCA52012.2021.00010). `accuracy.node_sram_energy: published` uses that table.

### Why it is right for the wrong reason

OpenRAM's netlist leaves out two things that hang on every bit line, and its timing does one thing no product does.

| One bit line of 131 cells, fJ a read | By hand | ngspice |
|---|---:|---:|
| As the netlist has it | | 13.8 |
| With its metal: 1.345 um of M2 a cell, 0.112 fF | 28.5 | 28.5 |
| With the cells' drains: 0.105 x 0.135 um each, read from the cell's own layout, 0.158 fC from 1 V to 0 | 34.5 | 34.4 |
| With both | 49.2 | 48.3 |

The metal was known ([MEMORY.md](../sections/MEMORY.md), section 2). The drains were not, and weigh more. In the whole 1 KiB macro, every transistor in ngspice, the drains add 1.36 pJ to a read; by hand 1.37. The run with metal and drains together did not end in 70 minutes and was stopped; the sum of the two is checked on the single line only.

257 lines move in an access, so a 64-bit read of the macro as laid out takes 16.9 pJ and not 7.7. But OpenRAM keeps the word line open for half a clock, and every line falls to ground. Others close it after 0.1 to 0.2 V. With the same loads and 0.2 V, which is what the slowest of our sense amplifiers and the slowest cell need, a read takes 6.7 pJ.

`accuracy.sram_bitline: drawn` is the first, with 2.5 ns a cycle and not 2.0; `sensed` the second. Off by default. **`accuracy: corrected` takes `drawn`**: area, leakage and period belong to the macro as drawn, so its energy should too, though `sensed` is nearer to silicon. `sensed` is 0.98 of the chips built for low energy, and nothing in it was fitted to them.

### By size and node

| Ours over silicon | Up to 8 KiB | 16 and 32 KiB | 64 KiB | | 250 to 90 nm | 65 to 40 nm | 28 to 16 nm |
|---|---:|---:|---:|---|---:|---:|---:|
| As is | 1.05 | 1.02 | **0.40** | | 1.07 | 0.81 | **0.58** |
| `drawn` | 2.14 | 1.97 | 0.74 | | 2.13 | 1.53 | 1.13 |

The large kind is where we are low, and a shared SRAM is that kind. Four macros say so, on thin evidence: one of them, 16 bits at 2.2 GHz, is at 0.09, and without it the other three give 0.68. Three have words of 16 or 32 bits, which we undercharge; the one with 64 is at 0.91. The largest published macro here has 64 KiB; our shared SRAMs have 2 to 16 MiB in 4 KiB banks.
The table everybody quotes for 45 nm (an estimate, not a measurement; [Jouppi et al., ISCA 2021](https://doi.org/10.1109/ISCA52012.2021.00010), Table 2) has the same slope: 10, 20 and 100 pJ for 64 bits from 8 KB, 32 KB and 1 MB. Ours are 8.9, 10.0 and 20.5: 0.89, 0.50, 0.21.
**What it is worth on the chip.** All SRAM accesses are 1.6% of a token's energy on `nw45_vlsr_realistic` (Qwen3-8B, 16 users: 0.7% local, 0.9% shared). At 0.40 the token is 2.4% too cheap; at 0.21 for the shared one, 3.2%. A chip that lives on SRAM and not on HBM would carry the whole factor.

### Leakage

Ours is 11 nW a bit at 50 C and 1.0 V, 8.5 at 25. Published: 0.1 to 0.84 nW at 65 and 40 nm, room temperature, low-power transistors; at least 45 for Intel's 65 nm server cache in sleep, hot ([Rusu 2008](http://r6.ieee.org/scv-sscs/wp-content/uploads/sites/80/2021/04/Aug08.pdf), slide 36: 3 W saved by shutting 8 MB off).
**So we are 13 to 2,100 times above every low-leakage macro and below the one fast server cache.** Ours is general-purpose silicon.

**It was also charged at the wrong temperature, now fixed.** A curve moves it from 50 C to the die's temperature: the highest of five simulated macros, each over its own 50 C. Two of the five (0.9 V, and the slow corner at 1.0 V) draw 10 and 13 mW, 120 to 150 times the typical one, and less as they warm.
That is no leakage. One cell with both nodes tied in the middle does the same: 13.7 uW at 25 C and 12.2 at 50. They made a chip held at 25 C pay 1.17 times its leakage at 50 C, where the other three macros give 0.76 to 0.81. Now 0.81. Above 50 C nothing moves.
On `nw45_vlsr_realistic`, held at 25 C, all 18 MiB leaked 1.95 W and now 1.35: 0.60 W less of 62 W with Qwen3-8B and 16 users, 1% of a token. 1.35 W is 2.2% of what is left, and 1.9% of the 72 W with Qwen3-0.6B.

| `accuracy.sram_leakage` | pW a bit at 50 C | 18 MiB at 25 C | What it costs |
|---|---:|---:|---|
| left out | 11,034 | 1.35 W | |
| `high_threshold` | 3,018 | 0.37 W | The cell pulls 0.53 of the current: 3.5% on the macro's cycle, 10% with `drawn`. Written with the bit line at -0.1 V |
| `low_power_40nm` | 328 | 0.04 W | A measured 32 KiB macro ([Rooseleer 2013](https://doi.org/10.1109/esscirc.2013.6649107)): 86 uW in retention, 454 MHz. Another process, so only its leakage and its clock are used |

The first is our own cell with the kit's other transistor: 5.27 nW a cell becomes 0.30 at 25 C. The periphery, 2.7 nW a bit, keeps the fast ones and is then nine tenths of the rest; that is why it stops at 3,018. Neither costs speed on this chip, whose arrays are slower than either macro.
At 50 C we scale a 4 KiB macro by the ratio measured on 1 KiB, which has more periphery. Cells alone go up 1.54 times and the macro 1.30, so the true figure is about 5% higher.

## HBM: energy, standby, interface

**What was wrong.** Our HBM3, HBM3E and HBM4 energies come from the currents of [HBM-Power](https://github.com/CMU-SAFARI/HBM-Power). Its file says what they are: "currents with static data (all knobs 0)", every bit 0. We charged them for weights and keys.
Four published chips (H100, B200, MI300X, B300) carried the same 2.62 pJ a bit, for writes as well as reads, and no energy at all for opening a row.

**What is charged now, pJ a bit, each part with its source:**

| Part | Read | Write | From |
|---|---:|---:|---|
| Transfer, static data | 2.62 | 1.70 | HBM-Power's currents, extrapolated to HBM3E from 36 HBM2 chips |
| Random data, inside the stack | 0.58 | 0.58 | H200, below; the same buses carry a write |
| Random data, the DRAM's pins | 0.21 | | the same, by the 26% that HBM-Power's coefficients give the pins. **On our own chips the link pays for that wire, so it is left out**; the published chips' links are the host's end only, so it is in |
| A row opened and closed | 1,716 pJ | 1,716 pJ | the same currents. Counted by the engine: 0.21 a bit if a stream uses its whole 1 KiB page |
| Controller, host PHY | | | the chip's own link and controller. Nothing of them is in the above |

**What random data add is measured and not taken from the source's model.** On one H200 streaming at 4.5 TB/s, memory power rises by 210.3 W for random data and 181.8 W for zeros (`vlsr/backends/ramulator_data/h200_hbm3e_measured.json`): 5.81 and 5.03 pJ a bit, 0.78 apart, a factor of 1.16.
The source's coefficients, fitted to HBM2, would add 1.62 (a factor of 1.62). `accuracy.hbm_data: hbm2_pattern` still offers that; `zeros` is the old behaviour; for a chip file on a published chip too.

**Beside the four points of that board.** Nothing is fitted. The rows are the unknown: how often the GPU's controller closes one early is not published. A page is 32 bursts; the authors of the currents replay 4 bursts a row; tFAW allows no fewer than 3 at full rate.

| pJ a bit above idle | Transfer + data | + whole pages | Left | + 4 bursts a row | Left | + 3 | Left | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Read, zeros | 2.62 | 2.83 | 2.20 | 4.29 | 0.73 | 4.85 | 0.17 | 5.03 |
| Read, random | 3.40 | 3.61 | 2.20 | 5.08 | 0.73 | 5.64 | 0.17 | 5.81 |
| Write, zeros | 1.70 | 1.91 | 2.26 | 3.37 | 0.80 | 3.93 | 0.24 | 4.17 |
| Copy, random | 2.84 | 3.05 | 2.23 | 4.51 | 0.76 | 5.07 | 0.20 | 5.28 |

- **What is left is the same for any data and either direction**, 2.20 to 2.26. The two reads agree by construction; the write and the copy are tests, and pass within 0.06. The source's 1.62 would leave 2.20 for zeros and 1.36 for random data.
- So the missing part is a constant for every bit moved. Rows closed early are the largest candidate (up to 2.0). A host PHY on the same supply would be 0.3 to 0.5. Loss in the regulator, 5 to 10%, would be 0.3 to 0.6. The board does not say which. Temperature is not one: the source finds idle current does not follow it.
- **The error of our HBM energy is therefore -38% to -3% against a board,** and +5% against [SK hynix](https://iedm23.mapyourshow.com/mys_shared/iedm23/handouts/15-6_Tue_14482.pdf) (IEDM 2023, section III.B): 4.3 pJ a bit for HBM2E, 20% less for HBM3E, so 3.44. The vendor's number says the rest of the board's reading is not the device.
- `accuracy.hbm_data: h200` charges all the board draws, for an upper end.
- **The reading.** `nvidia-smi` memory power. NVIDIA documents neither what it includes nor its accuracy. The same tool's board power is within 5% ([Yang et al., SC 2024](https://arxiv.org/abs/2312.02741)); 5% here is 0.35 pJ a bit. One board's idle wanders by 2 W, 0.05. Three boards read 5.73 to 5.86.
- **HBM4 is priced as HBM3E.** SK hynix expected 60% less than HBM2E, 1.72. A plan and not a measurement; if it comes true our two chips are charged twice too much.

**Standby.** Idle boards take 5.8 to 7.5 W a stack, 15% of full load. An FPGA with HBM2 idles at "nearly one-third" of full load ([Nabavi Larimi et al., 2021](https://arxiv.org/abs/2101.00969), section III); its supply feeds the FPGA's side of the interface too. `accuracy.hbm_standby` covers the range. For HBM4 nothing is published, still.

**The interface.** Our lane is a driver and a wire: 0.25 pJ. Whole ones measure 0.29 (4 nm, 9 Gb/s) and 0.5 (Intel 4, 7.2 Gb/s).

### Against measured GPUs

The scoreboard's tool and its measured kernels (`tools/gpu_scoreboard.py`, `validation/gpu_model`) are not in this repository, so its table could not be run again.

- **A100: nothing moves.** Its HBM energy is a published total for random data ([O'Connor et al., 2017](https://research.nvidia.com/sites/default/files/pubs/2017-10_Fine-Grained-DRAM%3A-Energy-Efficient/oconnor_and_chatterjee.micro2017.pdf), 3.59) in the calibrated files and Yao's fit (7.03) in the preset. Decode stays at 5.8% median, 6.4% worst.
- **B300, eight decode points, Qwen3.5-2B in BF16 as measured.** The measured power is on record as a line, 261 W and 15.5 pJ a bit of HBM traffic, good to 8% ([b300_launch_run.md](../results/b300_launch_run.md)). Our dynamic energy is spread over the measured step.

| Median, worst | Before | HBM changed | and compute split again |
|---|---:|---:|---:|
| Energies from the A100, idle 255 W as read in that run | 8.1%, 9.0% | **2.9%, 4.2%** | the same |
| The same, idle 190 W as read on another day | 18.1%, 20.3% | 12.4%, 17.3% | the same |
| Energies from the B200, idle 255 W | 35.9%, 45.0% | 31.3%, 39.9% | 31.3%, 39.9% |

Nearly all are low. The A100's file takes its compute energy from a published table, so the split does not touch it.

**The split.** H100, B200 and the B300 file that borrows from it have no published compute energy. Theirs is what the power limit leaves after idle and the memory traffic of a dense BF16 product. That traffic now costs 17.8 W and not 16.0 on the H100, and 40.6 and not 36.6 on the B200, so each operation takes 0.3% and 0.5% less.

### What it does to the chips

mJ a token (or a trained token) before and after random HBM data, 4,096 tokens, 1 sequence outside decode. Speeds do not move except where a power limit holds the clock. Data: [circuits_hbm_headline.csv](circuits_hbm_headline.csv).

**Qwen3-8B**

| | Decode, 1 user | 16 users | 64 users | Prefill | Forward | Backward |
|---|---:|---:|---:|---:|---:|---:|
| nw45_vlsr_realistic | 1009 to 1047, +3.8% | 232.1 to 237.1, +2.1% | 215.0 to 218.3, +1.6% | not run | 289.4 to 290.5, +0.4% | 547.8 to 552.3, +0.8% |
| nw45_vlsr2 | 1082 to 1120, +3.5% | 204.6 to 209.6, +2.4% | 184.9 to 188.2, +1.8% | not run | 248.8 to 250.0, +0.5% | 506.8 to 513.2, +1.3% |
| A100 | 1441, no change | 169.6, no change | 116.7, no change | 10.61, no change | 19.80, no change | no room |
| H100 | 611.7 to 676.7, +10.6% | 88.46 to 97.02, +9.7% | 62.28 to 68.02, +9.2% | 7.515 to 7.541, +0.3% | 14.25 to 14.34, +0.6% | no room |
| B200 | 602.4 to 667.1, +10.7% | 85.08 to 93.64, +10.1% | 59.28 to 65.02, +9.7% | 6.316 to 6.365, +0.8% (speed -0.8%) | 10.81 to 10.89, +0.8% | 20.62 to 20.78, +0.7% |
| MI300X | 739.9 to 802.5, +8.5% | 104.4 to 112.8, +8.1% | 72.65 to 78.36, +7.9% | 6.956 to 7.004, +0.7% (speed -0.7%) | 12.35 to 12.45, +0.8% (speed -0.8%) | 34.09 to 34.86, +2.3% |

**Qwen4-35B-A3B**

| | Decode, 1 user | 16 users | 64 users | Prefill | Forward | Backward |
|---|---:|---:|---:|---:|---:|---:|
| nw45_vlsr_realistic | 502.3 to 518.3, +3.2% | 180.2 to 185.5, +2.9% | 135.8 to 138.9, +2.3% | 53.53 to 53.95, +0.8% | no room | no room |
| nw45_vlsr2 | 514.7 to 530.7, +3.1% | 152.5 to 157.8, +3.5% | 110.8 to 113.9, +2.8% | 45.49 to 45.83, +0.8% | no room | no room |
| A100 | 1955, no change | 224.2, no change | 105.5, no change | 9.127, no change | no room | no room |
| H100 | 340.8 to 368.0, +8.0% | 122.9 to 131.2, +6.8% | 104.0 to 110.4, +6.2% | 4.667 to 4.782, +2.4% | no room | no room |
| B200 | 309.8 to 338.8, +9.3% | 126.1 to 136.4, +8.1% | 85.23 to 91.72, +7.6% | 4.131 to 4.266, +3.3% | 7.364 to 7.633, +3.7% | no room |
| MI300X | 363.6 to 388.8, +6.9% | 132.2 to 142.2, +7.6% | 91.53 to 97.93, +7.0% | 4.013 to 4.104, +2.3% | 7.978 to 8.200, +2.8% | no room |

- One change at a time: this is the HBM energy alone, each chip in the number format it was priced in that day, and without the new split of H100 and B200, which takes 0.3 and 0.5% off their compute energy.
- On our chips the change is 0.577 pJ for every bit moved, to six digits on the points run both ways. Where one side was not run it is computed from that, and the CSV says so.
- The A100 does not move. MI300X, H100 and B200 also pay for the DRAM's pins and the rows, so they move most, and most in decode, where a token is mostly weights read.

**The SRAM's bit line**, Qwen3-8B and Qwen4-35B-A3B, decode, 16 users, mJ a token, on the same version. No speed moves.

| | As the netlist has it | `sram_bitline: sensed` | `sram_bitline: drawn` |
|---|---:|---:|---:|
| nw45_vlsr_realistic | 237.1, 185.5 | 237.1, 185.5 | 238.9 (+0.8%), 186.1 (+0.4%) |
| nw45_vlsr2 | 209.6, 157.8 | | 210.7 (+0.5%), 158.2 (+0.3%) |

**The SRAM's leakage**, on `nw45_vlsr_realistic` as it is now (`accuracy: corrected`, 260.96 tokens/s with Qwen3-8B, 16 users): 243.5 mJ a token before the temperature curve was fixed, 241.2 after (-0.9%); 188.8 and 186.8 with Qwen4-35B-A3B (-1.0%). With `sram_leakage: high_threshold` 237.4 (-1.5%), with `low_power_40nm` 236.1 (-2.1%).

## The cell that reads

[one_corner.md](../results/one_corner.md) and [ideas_circuits.md](../results/ideas_circuits.md) check 18 MiB with sigma = 3.5 mV um / sqrt(W L) for each transistor. **We found no source for the 3.5 anywhere in the repository.** What primary sources say at 45 nm:

| | A_VT of a pair | One transistor | How |
|---|---:|---:|---|
| [Saxena et al., 2008](https://doi.org/10.1109/TED.2007.911351), Fig. 16 | 4.9 mV um | 3.46 | slope of sigma(delta Vt), NMOS |
| [Magnone et al., 2011](https://doi.org/10.1109/TED.2011.2156414), sections II and IV | 3.85 | **2.72** | 200 nA W/L at 50 mV of drain, "very close to" the maximum-transconductance threshold; 1 x 0.037 um |
| Gustin et al., 2007, abstract | 3.1 | 2.19 | metal gate |

- A published A_VT is the difference of two transistors. One has it over the square root of two. The 3.5 is right only for the worst of the three, if it meant one transistor.
- **The measurement cannot tell the two readings apart.** In our cards 50 mV in the model moves the constant-current threshold by 53.8 mV and the tangent by 51.7; 50 mV at the gate moves both by 50. They differ at full drive: 9.8% against 7.7% of the current.
- Physics decides. A shift in the model is what dopants do: they add depletion charge, and the field that comes with it costs mobility. A shift at the gate is what a work function, a charge in the oxide or the grain of the gate does. [Kuhn (IEDM 2007)](https://doi.org/10.1109/IEDM.2007.4418976) finds dopants to be about 60% of the measured sigma at 45 nm, which is 36% of the variance. So each transistor gets both, independent: `Mismatch(shift=0.36)`.

Bits of 18 MiB lost in one 6 ns read, fast n, slow p, 85 C, 1.0 V, importance sampling, +- 20 to 40%:

| Pull-downs | 3.5, all dopants | 3.5, all gate | 3.46, mixed | **2.72, mixed** | 2.19, mixed |
|---|---:|---:|---:|---:|---:|
| 205 nm, as built | 30,000 | 69 | 850 | **1.5** | 0.0002 |
| 240 nm | | | | 0.003 | |
| 300 nm (`accuracy.sram_cell: wide`) | 13 | 0.00006 | 0.015 | **3e-8** | 3e-16 |
| 380 nm | 0.008 | | | | |

| 205 nm, high threshold | 0.002 | | | **4e-14** | |

**The 300 nm cell stands**, for each of the three processes. At the middle one 240 nm would do, and the cell as built needs only spare rows. The cost is what one_corner.md found: 7% more cell, 1.24 times its leakage, 0.9% of a token. Taking the harsher reading alone would ask for 380 nm.
**The high-threshold cell reads without being widened.** Its worst read margin is 8.2 sigma, where the cell as built has 4.8 (static, 3.5 mV um, fast n, 85 C). It pays when it is written: 3.7 sigma in the cold slow-n corner, 30,000 bits. The bit line at -0.1 V brings that to 6.5 and 0.013 bits (`repro/circuit_corner/sram_assist.py CARDS out.json VTH`).
So one change of transistor and one negative supply replace the wider pull-down, its 7% of cell area and most of the leakage. Checked in the cell only: no macro has been drawn with it, and nothing says how long the slower read takes in the slow corner.

The 60% comes from Intel's simulation of its own transistors, and nobody has measured our kit, which was never built.

## Three questions, and our answers before the comparison

The published values were seen when the papers were chosen. The answers below were run and committed before they were set beside them, and nothing was adjusted afterwards.

```bash
python -m vlsr.ideas.library.study_circuits_questions          # 10 seconds
```

**1. How many INT8 operations a joule can a multiply-add array reach at 5 nm, and what do 4 bits buy?** It decides whether to spend area on 4-bit paths, and how much of a power budget is left for memory. A multiply-add counts as two operations.

- By hand: an 8-bit multiplier and a 32-bit adder take 0.3 pJ at 45 nm and 0.9 V. Pitch and supply bring that to 0.05 pJ at 5 nm and 0.75 V. Registers and buffers double or triple it: 0.13 pJ, 15 TOPS/W. A 4-bit multiplier is a quarter, adders and wires a half: about 2.3 times.
- VLSR, 512 multipliers and two 64 KiB buffers, all busy, 0.75 V: **0.260 pJ and 7.7 TOPS/W** in systolic cells (0.136 multiply-add, 0.100 clock, 0.023 buffers); **0.168 pJ and 11.9 TOPS/W** in dot-product tiles.
- 4 bits: **1.85 times** for INT4 weights on INT8 inputs, **2.51** for 4-bit floats on both sides. It has no cell for INT4 on both.

**2. What does a bit cost from one die to the next?** It decides whether a chip may be cut in two, and whether a hybrid bond is worth its price. We expect to fail this one.

- By hand: a quarter of C V Vdd. Half a millimetre of interposer with two bumps is 0.2 pF: 0.011 pJ at 0.3 V of swing. A bond with its landing wires is 14 fF: 0.002 pJ. What the rest of the interface takes cannot be done by hand.
- VLSR, everything it can put together, 45 nm transistors: 0.5 mm at 8 Gb/s, **0.13 pJ** (0.013 wire, 0.027 latch, 0.091 serializer); 1.2 mm at 25 Gb/s, **0.18** (0.043 wire); a bond at 2.4 Gb/s, **0.003**.
- So a bond would save 40 to 60 times.

**3. How far down should an SRAM's supply go?** Everybody with a battery or a power cap asks it. From 0.8 to 0.5 V, 512 Kb, 40 nm class:

- By hand: energy by V^2, 0.39. Leakage about a third. Speed cannot be done by hand so near the threshold; 10 to 50 times slower is what one hears.
- VLSR (`circuits.supply`): energy **0.39**, leakage **0.27**, access time **2.1 times** longer for a typical cell and **20 times** for the slowest one of the macro.
- So going down pays by 2.5 times if the memory runs as fast as its cells, and leakage does not change that.

## The same questions, with the published result

**1. INT8 at 5 nm.** [Keller et al., VLSI 2022](https://research.nvidia.com/publication/2022-06_17-956-topsw-deep-learning-inference-accelerator-vector-scaled-4-bit) (NVIDIA, TSMC 5 nm): 512 INT8 or 1,024 INT4 multipliers as 16 lanes of dot products, two 66 KB buffers read at 264 bits, an output buffer.
Fig. 7: 12 TOPS/W at 0.67 V with no zeros in the operands, 19 with half of them zero. At 0.75 V, our 5 nm supply, by V^2: **9.6** and 15; the figure's own voltage curve reads 14.5 at half zeros. Our operands are Gaussian and have few zeros.

| | Ours | Published | Error |
|---|---:|---:|---:|
| Systolic cells, as committed | 7.7 | 9.6 | -20% |
| Dot-product tiles, as committed | 11.9 | 9.6 | +24% |
| Systolic; tiles, after 5 nm was made to start from the routed 7 nm blocks | 5.4; 9.7 | 9.6 | -44%; +1% |
| 4 bits over 8, both operands | 2.51 (floats) | 2.8 at full density, 2.3 at 0.46 V | -11% to +8% |
| By hand | 15 | 9.6 | +56% |

The last pair of ours came after the comparison, from a fix made for another reason (below), so it is not a prediction. The +1% is luck: the rule from 45 nm is 10 to 40% off on single blocks.
The paper's conclusion comes out: 4 bits more than double the operations a joule. *What VLSR gave that a page did not:* the clock. It is half of a busy systolic cell's energy and a fifth of a dot-product tile's, which is why the unit in the paper is a dot product. By hand we forgot it and were 56% too good.
*What it cannot say:* what zeros save. Half zeros are worth 1.6 times here, more than any choice of cell.

**2. From die to die.**

| | Ours, all it has | Published | Error |
|---|---:|---:|---:|
| 0.5 mm of interposer, 8 Gb/s | 0.13 pJ/b | 0.56 ([Lin et al., JSSC 2020](https://doi.org/10.1109/jssc.2019.2960207)) | **-77%** |
| 1.2 mm, 25 Gb/s | 0.18 | 0.297 ([Nishi et al., JSSC 2023](https://research.nvidia.com/publication/2023-04_0297-pjbit-504-gbswire-inverter-based-short-reach-simultaneous-bi-directional)) | **-38%**, with 45 nm transistors against 5 nm ones |
| Hybrid bond | 0.003 | 0.02 ([Sinha et al., IEDM 2020](https://doi.org/10.1109/iedm13553.2020.9372120)) | **-85%** |
| A bond saves | 40 to 60 times | 15 to 28 times | direction right, size not |

It fails, as expected. [Poulton et al., JSSC 2019](https://doi.org/10.1109/jssc.2018.2875092), Fig. 17, says where the rest is, for 1.17 pJ a bit at 16 nm: clock and PLL 47%, transmitter 38%, receiver 9%, regulator and the rest 6%. We draw most of the second and a little of the third.
*What VLSR gave that a page did not:* nothing. The wire is a line of arithmetic, and the rest is missing. A person who has a measured number should use it, and now can by name.

**3. The SRAM's supply.** [Yoshimoto et al., 2012](https://doi.org/10.1587/transele.E95.C.572), 512 Kb in 40 nm, 0.8 to 0.5 V, Figs. 11 to 13 and Table 2 (values at 0.8 V read off the figures).

| 0.5 V over 0.8 V | Typical cell | Slowest cell | Published | Error |
|---|---:|---:|---:|---|
| Access time | x 2.1 | x 19.7 | x 35.6 (4.5 to 160 ns) | -94%; -45% |
| Energy of an access | x 0.39 | x 0.39 | x 0.48 (write) | -18% |
| Leakage | x 0.27 | x 0.27 | x 0.20 | +39% |
| Energy with leakage, busy at its own speed | 4.4 to 2.0 pJ | 4.4 to 10.0 pJ | about 4.4, worked out from the figures, to 12.9 pJ | -84%; -22% |

**Our answer was wrong, and the numbers for the right one were in our hands.** We wrote that going down pays and that leakage does not change it. At 0.5 V the access is so long that leakage is 90% of its energy, and the memory takes three times as much for each access as at 0.8 V. A lower supply pays only for a memory that is idle or clocked slowly for another reason.
`supply` gave the longer time and the leakage and did not multiply them. `Part.busy_pj()` now does. It needs the slowest cell: with the typical one, which is what `supply` uses unless told otherwise, the conclusion comes out backwards.
*What VLSR gave that a page did not:* the 20 times. It is 45% low, and it decides the answer.

## Whole interfaces by name

`vlsr.ideas.links.interface("ucie_a_3nm")` returns one of fifteen: pJ a bit, rate, reach, process, what is in the number and what is not, and the source. `.part()` goes to `swap`, `.link(name, bandwidth)` into a `machine`.

| pJ a bit | |
|---|---|
| HBM, host side | 0.29 (4 nm, 9 Gb/s), 0.5 (Intel 4, 7.2) |
| Die to die on silicon | 0.29 (3 nm, 16 Gb/s, UCIe), 0.30 (5 nm, 25), 0.56 (7 nm, 8), 0.6 (3 nm, 32, UCIe) |
| On an organic package or board | 0.52 (3 nm, 16, UCIe), 0.54 (28 nm, 20), 0.94 (28 nm, 21), 1.17 (16 nm, 25, 80 mm of board) |
| Old nodes, both ends | 1.4 (32 nm), 5.3 (45 nm) |
| Bonds | 0.02 (hybrid, 12 nm). From a vendor's slide without conditions: 0.15 microbumps, 0.5 embedded bridge |

Seven sources do not itemize their number in what we could read (abstracts), and the entry says so. From 28 nm to 3 nm the best of them went from 0.54 to 0.29. A solved link now says in its output, and in the part made from it, that it is the wire, its driver and its receiver.

## Ideal assumptions we met

| Assumption | Size on these questions | Can a user change it |
|---|---|---|
| The units of a `machine` had free clocks | Half the energy of a busy INT8 cell, 51% of a small prefill at 45 nm, 46 W on the example machine | Fixed: the routed block's clock, every clock. No gating yet |
| Every HBM bit is 0 | 0.6 to 0.8 pJ a bit: 2 to 4% of a token on our chips, 6 to 11% of a decoded one on H100, B200 and MI300X | Fixed; `accuracy.hbm_data` |
| Opening a row costs nothing on published GPUs | 0.2 to 2.2 pJ a bit | Fixed at one row a page; nothing says how many more |
| Every operand is non-zero | 1.6 times the energy at half zeros | No |
| Multipliers do not glitch | 1.4 pJ on the 0.94 of an INT8 cell at 45 nm | On our chip files (`array_glitches`), not in a `machine` |
| An interface is a wire | 40 to 85% of its energy missing | `INTERFACES`, by hand |
| An SRAM is charged by the bit | A 16-bit word costs a quarter of its access | No. Ask for 64-bit words |
| Bit lines weigh nothing and swing all the way | The loads add 119% to a read; closing the word line in time takes 60% off again | `accuracy.sram_bitline` |
| An SRAM port takes 2 ns at every node | A 5 nm machine at 1 GHz needs twice the banks | `sram(..., macro=)` with a measured one. Ours is still not scaled |
| Wires from a buffer to its array are free, unless a `bus` is drawn | 0.3 mm at 5 nm: 0.01 pJ a multiply-add, 4% | Yes |
| All cells busy | The paper reports 94 to 99% | Yes, by a nest |
| A supply moves a typical transistor | 20 times in an SRAM's access | `VTL.worst_of(cells, sigma)` |

## Where we had to open the source

1. **Neither the README nor the docs index said that ideas, machines or parts exist.** Now one row does.
2. No page listed the corrections of `accuracy:`. [IDEAL.md](../IDEAL.md) now does, and every run says what its chip leaves out.
3. "What does this process pack say a 32 KiB SRAM costs?" has no command. `openram.sram_level` asks for three distribution numbers that only its caller in `tile_derivations.py` shows how to make. `machine` and `parts_table` answer it and are described on a results page.
4. No SRAM function takes a voltage. `supply` takes a law and offers one, for low-threshold logic; the SRAM's cells are another transistor.
5. What SRAM leaks at 25 C. The record says 50 C, and a curve in another file moves it, the wrong way until now.
6. Whether 3.5 mV um belongs to one transistor or a pair was nowhere. It is in the docstring now.
7. What the HBM currents were measured with was in the source's file and not in ours.
8. A dot-product tile exists only as `accuracy.weight_load: dot_tiles` on our own chips. `array` has no such choice, and the published 5 nm chip is made of them.

## Fixed on the way

Each small and general, each its own commit.

| | |
|---|---|
| HBM energy by parts, random data by default; the four published chips too | `dram_published_energy.py`, presets |
| `accuracy.sram_bitline`, off by default; `drawn` is part of `accuracy: corrected` | `sram_bitline.py` |
| `accuracy.sram_leakage`, off by default | `sram_cell.py` |
| SRAM leaked more at 25 C than at 50: two of five sampled macros carried a current that is not leakage | `thermal_leakage.py` |
| A machine's SRAM at 7, 5 and 3 nm had its wires scaled to the node twice, half their energy | `ideas/machine.py` |
| A machine's units pay for their clocks | the same |
| 5 and 3 nm start from the routed 7 nm blocks: always in a machine, `accuracy.node_chain` in a chip file. The rule from 45 nm made a 5 nm SRAM 1.6 times as large as a 7 nm one, with a tenth of its leakage | `node_scaling.py` |
| `sram(macro=...)`: a measured macro in a machine, with its period | `ideas/machine.py` |
| `Mismatch(shift=0.36)`: dopants and gate, each its share | `ideas/characterize.py` |
| Measured interfaces by name; a solved link says what it is | `ideas/links.py` |
| `Part.busy_pj()`: energy with the leakage of the time it takes | `ideas/circuits.py` |

## Still wrong, by how many real questions it blocks

1. **No interface circuits.** Every question about chiplets, HBM hosts or bonds ends in somebody else's number. A serializer, sampler and clock distribution drawn at one node would do.
2. **HBM4 is HBM3E.** It is 12 to 18% of a token on `nw45_vlsr_realistic`, and a vendor's plan says half.
3. **SRAM timing does not scale,** and there is no SRAM at 28 or 16 nm at all, where most published chips are. At 7 nm its energy is 2 to 8 times low.
4. **No dot-product unit in a machine, and no zeros.**
5. How often a GPU's controller opens a row. It is worth up to 2 pJ a bit.
6. SRAM words narrower than 64 bits, and a law for the SRAM's own transistor.
7. HBM standby, for which nothing better than 6 to 14 W a stack exists.

## Verdict

**Would this person use VLSR next week? Yes, for two things.** To ask whether a circuit is worth building at all: `ceiling()` and `follow()` say in a minute that a better SRAM macro is worth 3 to 4% of a token on this chip and a better bond nothing, with the reasons. That is not a page of arithmetic, and it holds even where the numbers in it are 30% off.
And to carry a measured macro, cell or interface of their own to a step, now that a machine takes one.

**Not for the energy of a block they have not measured.** One SRAM number has a spread of two, whoever gives it. Ours is right for wide words at 45 nm because two mistakes cancel, low below 28 nm, and absent in between. The 5 nm multiply-add landed within 24% before we touched it, on one chip.

**What would make them close it.** Being told 0.13 pJ for an interface that takes 0.56. Finding a unit whose clock was free in the example they are told to copy. And finding, in a comment of somebody else's file, that every bit of the memory was zero. All three were there this morning.
