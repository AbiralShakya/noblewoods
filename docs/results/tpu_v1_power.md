# TPU v1: a whole chip's power, idle and at work

25 December 2026. Script: `python repro/tpu_v1_power.py`. **Not a blind test:** Google's numbers were read before ours were worked out. The first comparison had no zeros in the data and was 2.5 to 2.8 times too high for the work. Nothing was fitted to the chip.

**Question.** `vlsr circuit` says how much of a step a better multiplier or a better SRAM could save. That depends on how a chip's energy divides between them. Parts of ours have been compared with silicon one at a time. Does the whole add up to a real chip?

**The chip.** Google's first TPU: 65,536 INT8 multiply-add cells in one array at 700 MHz, 28 MiB of SRAM, 28 nm ([Jouppi et al., ISCA 2017](https://arxiv.org/abs/1704.04760), Table 2). Measured power of one die is 28 W idle and 40 W busy. It has few energy-saving features, so its clocks can be taken as always running. Then idle is clock and leakage, and the rest is work. Our cell is stated in the same two halves.

**Ours.** The INT8 cell and the SRAM bit of `nw45_vlsr_realistic`, moved from 45 to 28 nm by the rule every other node uses: pitches of 117 and 90 nm, and 0.86 to 0.90 V, because the chip's voltage is not published. The work is CNN0 at its published 86 TOPS.

**What zeros do.** Our cell had only been measured with operands that have few zeros, as language models have. A convolutional network with ReLU is full of them, and a multiplier given a zero hardly switches. So the routed cell was laid out and simulated again with other activations (`physical/openroad/number_formats/zeros.sh`). The old case came back within 0.2%.

| Activations | Energy of a multiply-add, over none zero | Expected (noted before the run, but committed with it) |
|---|---:|---:|
| a quarter, a half, three quarters zero at random | 0.93, 0.77, 0.53 | 0.85, 0.62, 0.38 |
| half cut to zero by a ReLU, the rest positive | **0.54** | 0.55 |
| three quarters cut by a ReLU | 0.40 | |

NVIDIA's 5 nm chip shows the same: half zeros take its energy to 0.63 ([Keller et al.](../studies/circuits.md)). A leaner cell with a 21-bit sum gives 0.53 for the ReLU case.

**The chip.** CNN0's zeros are not published, so all three cases are here.

| Watts | Measured | No zeros | Half, ReLU | Three quarters, ReLU |
|---|---:|---:|---:|---:|
| Idle: clock of the cells 14.9 to 16.3, leakage 4.2 | 28 | 19.1 to 20.5 | the same | the same |
| Work: multiply-adds, and 1.5 to 1.7 for SRAM | 12 | 30.3 to 33.2 | 17.4 to 19.1 | 13.3 to 14.6 |
| Total | 40 | 49.4 to 53.7 | 36.5 to 39.6 | 32.4 to 35.1 |
| Work, ours over measured | | **2.5 to 2.8** | **1.5 to 1.6** | 1.1 to 1.2 |

**What it says**

- With half zeros the total is within 1 to 9% of the chip, but not for a good reason: idle is a third too low and work half too high.
- Idle leaves out the DRAM and PCIe interfaces, the control and the clock outside the array, so it should be low. Leakage is left as at 45 nm.
- Work may be further off. The paper also says that at a tenth of the load the chip draws 88% of full power. A straight line through those two points leaves 5.3 W for the work, and ours with half zeros is then 3.3 to 3.6 times too high.
- **Two other chips lean the same way.** Our INT8 multiply-add is 106% above Simba's at 16 nm ([architecture](../studies/architecture.md)), and our systolic cells do 20 to 44% fewer operations a joule than NVIDIA's chip at 5 nm with no zeros ([circuits](../studies/circuits.md)). Both of those use dot products, which need fewer registers than our systolic cell.

**In the engine.** `accuracy: {use: corrected, int8_zeros: half_relu}` prices INT8 for a network with zeros; `quarter_zeros`, `half_zeros`, `three_quarters_zeros` and `three_quarters_relu` are the others. The default stays at no zeros, which is right for most language models. With it, Qwen3-8B at 16 users would take 2.5% less energy.

**What it means for `vlsr circuit`.** For language models, the saving from a better INT8 multiplier is still an upper limit, by the two NVIDIA chips. No whole chip has checked the BF16 cell.

**What would settle it.** A chip with its power measured block by block.
