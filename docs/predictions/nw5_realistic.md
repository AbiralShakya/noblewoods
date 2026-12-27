# The baseline chip at 5 nm: predictions (Dec 27, 2026, before the chip file was written or run)

`nw5_vlsr_realistic`: the eight 64x64 arrays, SRAM and two HBM4 stacks of `nw7_vlsr_realistic`, on ASAP5 as [split_by_node.md](../results/split_by_node.md) took it: 0.366 of ASAP7's logic area, 0.67 of its clock period (an assumption), 7 nm's wires at the die's edge. Known before: the 5 nm rows there, from 16 arrays up, and the 7 nm chip.

**Why.** With eight arrays the 7 nm chip waits for its arrays, lanes and SRAM, all on one clock, and for nothing else. So the 5 nm chip should be faster by the clock alone, 1 / 0.67 = 1.49. Energy: a pJ of logic is no cheaper at 5 nm (0.75 V against 0.70), but the standby of the HBM is shared by 1.49 times the tokens.

| Decode, 16 users, 4,096 tokens | 7 nm: tokens/s, mJ | Predicted at 5 nm |
|---|---:|---:|
| Qwen4-35B-A3B | 346.8, 108 | 505 to 518, 92 to 104 |
| Qwen3-8B | 296.9, 123 | 438 to 443, 105 to 118 |
| Muse Glimmer 30B | 117.2, 280 | 172 to 175, 235 to 262 |

The die stays at the 201.6 mm2 its two stacks ask for, of which about 25 are used. With 32 arrays the file gives the stored 5 nm rows of `repro/ports_by_node` within 0.1%.

## Found (added after the run)

| | Predicted | Found: tokens/s, mJ |
|---|---:|---:|
| Qwen4-35B-A3B | 505 to 518, 92 to 104 | **497.7, 90: both missed, just under** |
| Qwen3-8B | 438 to 443, 105 to 118 | **402.0**, 106: speed missed |
| Muse Glimmer 30B | 172 to 175, 235 to 262 | **161.3, 234: speed missed, energy just under** |

**The speeds missed because the SRAM did not get faster.** I scaled everything by the array's clock, 3.54 ns. The engine keeps the SRAM's 45 nm period, 3.84 ns at the slow corner, and from 5 nm on that is the longer one: 1.38 times the 7 nm chip's rate and not 1.49. With 32 arrays the file gives the six stored rows of `repro/ports_by_node` within 0.11% in speed and 0.03% in energy, as predicted but for a hundredth.
