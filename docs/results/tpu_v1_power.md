# TPU v1: a whole chip's power, idle and at work

25 December 2026. Script: `python repro/tpu_v1_power.py`. **Not a blind test:** Google's numbers were read before ours were worked out. Nothing was adjusted afterwards.

**Question.** `vlsr circuit` says how much of a step a better multiplier or a better SRAM could save. That depends on how a chip's energy divides between them. Parts of ours have been compared with silicon one at a time. Does the whole add up to a real chip?

**The chip.** Google's first TPU: 65,536 INT8 multiply-add cells in one array at 700 MHz, 28 MiB of SRAM, 28 nm ([Jouppi et al., ISCA 2017](https://arxiv.org/abs/1704.04760), Table 2). Measured power of one die is 28 W idle and 40 W busy. It has few energy-saving features, so its clocks can be taken as always running. Then idle is clock and leakage, and the rest is work. Our cell is stated in the same two halves.

**Ours.** The INT8 cell and the SRAM bit of `nw45_vlsr_realistic`, moved from 45 to 28 nm by the rule every other node uses: pitches of 117 and 90 nm, and 0.86 to 0.90 V, because the chip's voltage is not published. The work is CNN0 at its published 86 TOPS.

| Watts | Ours | Measured | Ours over measured |
|---|---:|---:|---:|
| Idle: clock of the cells 14.9 to 16.3, leakage 4.2 | 19.1 to 20.5 | 28 | 0.68 to 0.73 |
| Work: multiply-adds 28.8 to 31.6, SRAM 1.5 to 1.7 | 30.3 to 33.2 | 12 | **2.5 to 2.8** |
| Total | 49.4 to 53.7 | 40 | 1.24 to 1.34 |

**The total is 24 to 34% high and the split is wrong.** We give the arithmetic 2.5 to 2.8 times what this chip spends on work. It may be worse. The paper also says that at a tenth of the load the chip draws 88% of full power. A straight line through those two points leaves 5.3 W for the work, and ours is then about 6 times too high.

**Two other chips lean the same way.** Our INT8 multiply-add is 106% above Simba's at 16 nm ([architecture](../studies/architecture.md)), and our systolic cells do 20 to 44% fewer operations a joule than NVIDIA's chip at 5 nm ([circuits](../studies/circuits.md)). So our INT8 cell takes too much energy, by something between a quarter and two and a half times.

**Why, as far as is known**

- *Zeros.* Our cell was measured with operands that have few zeros. A convolutional network has many. NVIDIA's 5 nm chip does 12 operations a joule with none and 19 with half ([Keller et al.](../studies/circuits.md)), so half zeros would take ours to about 18 W. That is not enough by itself, and CNN0's zeros are not published.
- *The cell.* Ours is synthesized from an open library. Google's was not described.
- *Idle.* Ours leaves out the DRAM and PCIe interfaces, the control and the clock outside the array, so it should be low. Leakage is left as at 45 nm.

**What it means for `vlsr circuit`.** The saving from a better INT8 multiplier is probably overstated, and most for data with many zeros. Read its row as an upper limit. This says nothing about the BF16 cell, which no published whole chip has checked.

**What would settle it.** A chip with its power measured block by block, or the cell's energy measured again with a network's own zeros.
