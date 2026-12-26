# The BF16 multiply-add and HBM standby against real hardware

26 December 2026. These two carry most of what `vlsr circuit` says: BF16 is where a better circuit could save the most, and HBM standby is 34% of a token's energy on our 45 nm chip. Nothing was changed afterwards.

## BF16

Our cell takes 10.99 pJ for a multiply-add with an FP32 sum and 3.63 pJ of clock, so **14.6 pJ** as others count it. Published figures were moved to 45 nm and 1.1 V by the rule every node here uses (`python repro/bf16_published.py`).

| Published | Kind | pJ a multiply-add | At 45 nm | Ours |
|---|---|---:|---:|---:|
| FPnew BF16 unit, 22 nm, 0.8 V ([Mach et al.](https://arxiv.org/abs/2007.01530), Table IV) | silicon, the unit's share by simulation | 4.36 | 14.7 | -1% |
| Intel 4 x 4 array, FP16 with FP32 sums, 14 nm, 0.9 V ([Anders et al.](https://doi.org/10.1109/vlsic.2018.8502333)) | silicon | 4.86 | 16.9 | -14% |
| IBM core, 14 nm, 0.54 V ([Oh et al.](https://ieeexplore.ieee.org/document/9162917/), abstract) | silicon, whole core | 1.43 | 13.5 | +8% |
| IBM 4-core chip, 7 nm, 0.55 V (Agrawal et al., ISSCC 2021) | silicon, whole chip | 1.11 | 16.4 | -11% |
| RedMulE, 22 nm, 0.65 V ([Tortorella et al.](https://arxiv.org/abs/2301.03904), section 5.5, Table 2) | post-layout | 1.77 | 9.1 | +61% |
| LNPU, 65 nm, 1.1 V (Lee et al., ISSCC 2019) | silicon, whole chip | 2.45 | 2.1 | **7.0 times** |
| TSUNAMI, 65 nm | silicon, whole chip | 2.74 | 2.4 | **6.2 times** |

- **Our figure is probably low.** On 26 December 2026 SPICE kept 67% of our BF16 cell's glitches, where the engine charges the 42% of our INT8 cell. If 67% holds, the cell takes 13.3 pJ and not 11.0 (17.0 and not 14.6 with its clock), and a token takes 1.2% more energy generating, 6.7% forward and 7.2% backward. Against the four silicon chips ours is then 0 to 25% high, in place of 14% low to 8% high. It rests on one routed cell and 16 clocks (64% and 67%), so the engine still charges 42% ([how it was measured](../predictions/rtl_to_token.md)).
- **Four silicon chips at 22 to 7 nm are within 14%. Two at 65 nm take a sixth to a seventh of ours, and we do not know why.** Their data and the width of their sums were not checked.
- A whole chip's figure includes its SRAM and control, so against its multiply-adds alone ours is higher than shown.
- Intel, IBM at 7 nm, LNPU and TSUNAMI were read in the comparison table of the RedMulE paper, not in the originals.
- The gate and wire pitches at 22, 14 and 65 nm are our reading of the processes and are not in the papers. At 65 nm a range of gate pitches gives 6 to 8 times.
- Area: Intel's cell is 8,143 um2 at 45 nm, and ours is 25% larger.

## HBM standby

We charge 10.8 W for a stack that is only standing by, refresh included: a current measured on HBM2, extended to HBM3E by the power model we use, over 64 pseudochannels. **No figure for an HBM4 stack is published.** What is:

| | Watts a stack | Ours |
|---|---:|---:|
| HBM3E, three idle H200s, memory power as the board reports it ([Olgun et al.](https://arxiv.org/abs/2610.14244), Fig. 22) | 6.4, from 5.8 to 7.5 | **+69%** |

HBM4 has twice the channels of HBM3E, so it may stand by for more. And an idle GPU may rest its memory below what a working one needs. So the truth is probably between. On Qwen3-8B with 16 users the 241 mJ of a token become:

| `accuracy: hbm_standby` | mJ a token |
|---|---:|
| `per_stack`: an HBM4 stack idles like an HBM3E stack | 212 |
| left out, as we do | 241 |
| `per_channel`: twice the channels, twice the power | 259 |
| `per_channel_high`: the same from the hungriest board | 276 |

Speed does not change. A comparison of two chips with the same stacks keeps its difference, and its percentage moves.
