# One corner, and four costs that were missing (Dec 22, 2026)

<!-- bundles: dated, a record of December 2026 -->
*A record, kept as it was: these results were made before the wait for a partial sum. The realistic chip gave 313.5 tok/s and 180.2 mJ then and gives 305.6 and 186.8 now, so every row here starts from too good a baseline and none has been run again. Today's: [bundles](../../bundles/README.md).*

Everything here is modelled or simulated; no chip exists. It closes what the circuit review left open. New engine behaviour is an option under `accuracy:`, off by default. Predictions, written first:
[predictions.md](../../repro/circuit_corner/predictions.md). Scripts: `repro/circuit_corner/`. "Realistic chip" is `examples/chips/nw45_vlsr_realistic.yaml`, Qwen4-35B-A3B, 4,096 context, 25 C, 313.5 tok/s and 180.2 mJ a token at 16 users.

## The answer

1. **A chip timed in one library at one corner, with every cost below paid, gives 308.3 tok/s and 199.2 mJ a token at 16 users.** The realistic chip has 313.5 and 180.2. The speed survives because the corner was wrong in one direction and the
   pipelines in the other. The energy does not.
2. **1.92 belongs to low-threshold transistors, about 3 to 3.5 to the library.** The blocks are in the library, so 1.92 may not be used for them. Today's pipelines then run at 10.8 ns, 175 tok/s. One more register in the BF16 cell and in the vector lane, and faster adders, bring the clock to **6.8 ns**.
3. **That chip fits only with dot-product tiles and 1 MiB less shared SRAM.** With the skewed loader the larger BF16 cells need 877 mm2 of an 840 mm2 die. Tiles free most of the room, and the HBM interface takes 10 mm2 back.
4. **The interface to HBM was free and is not:** 13 mJ a token from the nearest measured link, up to 48.
5. **HBM standby is 6.1 to 14.4 W a stack from measurements, not a known 9.9.** It is the largest uncertainty here: -14% to +16% of a token's energy.

## 1. Which slow corner

### Both 1.92 and 3.5 are right, for different transistors

We took four NanGate45 cells with their layout parasitics, ran them in ngspice with FreePDK45's three threshold options, and gave each the input slope and load of the library's own table (`library_models.py`).

| Slow (0.95 V, 125 C) over typical | Inverter | NAND2 | Full adder, carry | Buffer |
|---|---|---|---|---|
| NanGate45 library | 3.01 | 2.97 | 3.32 | 3.10 |
| FreePDK45 high threshold | 2.77 | 2.99 | 3.09 | 2.84 |
| FreePDK45 general purpose | 2.38 | 2.43 | 2.45 | 2.38 |
| FreePDK45 low threshold, what the bus was simulated with | 2.16 | 2.23 | 2.21 | 2.11 |

- The library's typical delays are 0.79 to 0.86 of the high-threshold cards' and 1.6 to 1.9 times the low-threshold cards'.
- Its leakage is not a high-threshold cell's. It is 1.2 to 2 times the general-purpose cards' and a sixth to a third of the low-threshold cards' (`library_leakage.py`). So the library is no single card of the kit.
- **1.92 may be used with low-threshold transistors only. Blocks timed with the library need the library's own slow period.** Today the arrays and lanes take a library period and a low-threshold factor. Bus and logic cannot be quoted together like that.
- Both can come from one model. Scaled by the inverters (78 against 34 ps, slow), the bus's 1.18 ns becomes about 2.7 and its 0.28 of latch time about 0.65. Half of a 6.8 ns clock is 3.4, so it just fits. We did not lay out a bus in library cells.

### Most of the slow corner is temperature, and silicon does not show that much

Mean of three extracted cells, over typical (`corner_split.py`):

| | Process alone | 0.95 V alone | 125 C alone | All three |
|---|---|---|---|---|
| Low threshold | 1.07 | 1.10 | 1.43 | 1.74 |
| General purpose | 1.08 | 1.15 | 1.50 | 1.91 |
| High threshold | 1.07 | 1.28 | 1.71 | 2.48 |

(Faster input slopes than the first table, so the totals are lower.)

What measured silicon says:

- **Process.** Ring oscillators in a 45 nm process: three sigma of 15% from die to die over half a wafer, and two wafers 12% apart ([Pang et al., JSSC 2009](https://people.eecs.berkeley.edu/~bora/Journals/2009/JSSC2009-Aug.pdf)). The cards' 7 to 8% is less than that.
- **Temperature.** 45 nm SOI ring oscillators ran only about 20% faster at 2.8 K than at 300 K ([Vernik et al., 2010](https://doi.org/10.1109/soi.2010.5641394)). In high-k metal-gate processes a hotter chip can be faster ([Han et al., 2009](https://research.ibm.com/publications/reverse-temperature-dependence-of-circuit-performance-in-high-kmetal-gate-technology)). Neither is our process, and we found no public 25 to 125 C curve for a poly-gate 45 nm one.
- **Absolute speed.** A 45 nm SOI processor with fused multiply-adds runs at 1 GHz at 1.0 V ([Lee et al., 2014](https://people.eecs.berkeley.edu/~krste/papers/eos18-esscirc2014.pdf)). Ours are 3 to 10 times slower. Its pipeline is deeper and its process faster, so this bounds nothing, but it shows which way our kit errs.

With 15 to 29% for process, 7 to 19% for a 10% low supply and 0 to 10% for heat, a factor of **1.2 to 1.7** would be ordinary silicon. That is our estimate, not a foundry's number. The kit's corners are harsher.

### The blocks, routed against the slow and fast libraries together

Same method as the special-function unit: slow library for setup, fast for hold, wires extracted (`mc_route.sh`). The BF16 cell is Gemmini's arithmetic (Berkeley HardFloat) in the same cell, 2 x 2, bit-exact against exact fractions on about 290 sums for each depth.

| Block | Registers inside | Slow | Typical | Slow / typical | Cells, against today's pipeline |
|---|---|---|---|---|---|
| INT8 cell, 4 x 4, as first routed (typical only) | 0 | 7.41 ns | 2.12 ns | 3.49 | |
| INT8 cell, routed for slow | 0 | **6.08** | 2.18 | 2.79 | +9% |
| BF16 cell | 2, today's | **8.35** | 2.95 | 2.84 | |
| BF16 cell | 3 | **6.79** | 2.27 | 2.99 | +13% |
| BF16 cell | 4 | 6.84 | 2.29 | 2.99 | +25% |
| Vector lane's FP32 multiply-add, CVFPU | 3, today's | **10.77** | 3.14 | 3.43 | |
| The same, CVFPU | 5, and 8 | 11.37, 11.69 | 3.34, 3.41 | 3.4 | |
| The same, HardFloat, one register per stage | 4 | **6.65** | 1.99 | 3.34 | +10% |
| The same, one spare register before the adder | 5 | 6.68 | 1.99 | 3.36 | |
| Lane's casts, CVFPU | 3, today's | **7.96** | 2.30 | 3.46 | |
| Lane's casts, HardFloat, one register per stage | 1 | **6.21** | 1.84 | 3.38 | -9% |
| Lane's divider and square root, CVFPU, iterative | 3 | 6.40 | 1.91 | 3.35 | |
| INT8 dot-product tile, 8 x 8 | 2 | 6.46 | 1.88 | 3.44 | +10% |
| SRAM macro, 128 rows, access time | | 1.15 | 0.48 | 2.40 | |
| Special-function unit, 11 stages, from before | | 3.14 | | | |

- **The vector lane sets the clock today, not the BF16 cell.** Our lane is only the multiply-add, and slower at typical than the engine's routed bank (3.14 against 2.56 ns), which had a tighter target. At the bank's 2.56 the same ratio gives 8.8, still the slowest block.
- **The lane's casts would have been next.** CVFPU's need 7.96 ns, so with only the multiply-add fixed the clock would be 8.0. Ours, checked on 2,998 random casts, needs 6.21 with fewer registers. The divider passes as it is. We predicted that neither would set the clock: wrong for the casts.
- CVFPU's extra registers sit beside each other and shorten nothing. It expects the synthesis tool to move them, and moving them with the open tools made the period worse.
- A faster adder (Kogge-Stone) takes 5% off the BF16 cell's period with 2 registers and 2% with 3, for 3% more cells. With the tool's default adder it was 8.80 and 6.90 ns.
- **What a third register costs the BF16 cell:** 13% more cells, 42% more clock energy, 5% more energy a multiply-add, and a fourth clock a row in the drain.
- **BF16 glitches are now measured:** 2.35 times the energy at gate level with 2 registers and 2.12 with 3. The engine borrowed 1.90 from another format. At the 42% share SPICE kept for INT8 that is 1.56 times against the 1.37 we charge, about 0.5 mJ a token more at 16 users. We left the engine as it is.
- The INT8 cell routed for slow still misses hold by 0.026 ns at the slow library. Every other block routed for slow meets hold at all three.
- The SRAM was simulated with FreePDK45 general-purpose cards at 0.9 V and 125 C, on a quarter-width macro with the same bit lines. Its ratio times the full macro's 1.953 ns gives **4.7 ns**. It is not the limit.

### The chip clock

| Corner for the whole die | Clock | Set by | tok/s, mJ a token, 16 users |
|---|---|---|---|
| `slow`: library periods times 1.92, the page today | 6.02 ns | BF16 cell | 313.5, 180.2 |
| `library`: each block's slow library period, today's pipelines | 10.77 | vector lane | 175.5, 259.6 |
| `library_deeper`, 8 arrays with the skewed loader | 6.79 | BF16 cell | does not fit: 877 mm2 of 840 |
| `library_deeper`, 7 arrays | 6.79 | BF16 cell | 259.0, 210.8 |
| `library_deeper`, 8 arrays with dot-product tiles, 15 MiB shared SRAM, every cost of this page | 6.79 | BF16 cell | **308.3, 199.2** |

- `library_deeper` means the third BF16 register, the HardFloat multiply-add and the HardFloat casts. Its lane cost counts the multiply-add; the casts are no larger than today's.
- **Which to use:** `library_deeper`. It is the only row where every block was routed at the corner it is quoted at. 1.92 remains right for circuits simulated with low-threshold cards.
- **A fourth register does not help the BF16 cell.** The normalize stage is then the longest, and nothing splits it.
- **Low-threshold logic is the other way out.** At its own slow corner it takes 1.2 to 1.4 times the library's typical delay, so about 3.7 to 4.5 ns with today's pipelines. It leaks 3.4 to 5.8 times more: the arrays' 4 W would become about 18 at 25 C before gating. There is no routed block or timing library for it here, so this is arithmetic, not a result.

## 2. An SRAM that reads

OpenRAM's 6T cell, 1.0 V, mismatch 3.5 mV um, sigmas of margin at the worst of three corners (`sram_assist.py`). 18 MiB needs about 6.4 for one bad bit.

| | Read, fast n slow p, 85 C | Write, slow n fast p, 0 C | Read current, worst read corner |
|---|---|---|---|
| As built | 4.8 (190 bits) | 5.9 (0.5) | 68.7 uA |
| Word line 0.1 V lower | 5.9 (0.5) | **3.8 (22,000)** | 59.3 |
| Cell supply 0.1 V higher | 6.0 (0.3) | 4.9 (160) | 70.2 |
| **Pull-downs 300 nm, not 205** | **7.0** (0.0004) | 5.9 (0.7) | 78.1 |
| The same, write bit line at -0.1 V | 7.0 | 8.7 | 78.1 |
| The same, 1.1 V everywhere | 7.1 | 6.9 (0.0006) | 91.8 |

- **Widen the pull-downs.** The two sit side by side in the layout, so the cell grows once, by 95 nm of 1,345: 7.1%, and the macro by 4.6%.
- Lowering the word line is the usual read assist. Here it breaks writing in the cold corner.
- At 1.0 V a few writes still fail in the cold corner, 0.7 bits a die. Spare rows or a negative bit line cover them. Neither is priced.
- Static margins overstate real failures by 10 to 100 times ([Toh et al., JSSC 2011](https://people.eecs.berkeley.edu/%7ebora/Journals/2011/JSSC11-11Seng.pdf), measured at 45 nm). That is on the safe side.

| `sram_cell` | Leakage of the cells | mJ a token, 16 users |
|---|---|---|
| off | 1 | 180.2 |
| `wide`: 1.0 V, level shifters | 1.24 | 181.8 (+0.9%) |
| `wide_1v1`: one 1.1 V supply | 1.96 | 186.4 (+3.4%) |

One 1.1 V supply is simpler and removes the shifters, but its leakage costs more than they do. `wide` is the better choice here. The wider cell also reads 3% sooner at the slow corner: 1.11 ns against 1.15.

## 3. Who serializes the HBM lanes

The engine charges a driver, a wire and a receiver: 0.25 pJ a bit. A bit lasts 0.125 ns, and our flip-flops close near 2 ns. Someone must turn wide words into fast bits, make the clocks and sample. That is the PHY, and nobody paid for it.

| Measured interface | pJ a bit | `hbm_phy` | Added, mJ a token, 16 users | Watts at full rate |
|---|---|---|---|---|
| HBM3 PHY, 7.2 Gb/s, Intel 4 ([2025](https://ieeexplore.ieee.org/document/10900678)) | 0.5 | `intel4` | 4.6 | 16 |
| 16 x 12 Gb/s parallel link, 32 nm SOI, short board trace ([2015](https://doi.org/10.1109/JSSC.2015.2412688)) | 1.4 | `soi32` | 12.8 | 46 |
| 8 x 10 Gb/s on a silicon interposer, 45 nm SOI, up to 4 cm ([2012](https://doi.org/10.1109/jssc.2012.2185184)) | 5.3 | `soi45` | 48.5 | 174 |

- We found **no HBM PHY in 45 nm**. One in 28 nm ran at 2 Gb/s a pin ([eSilicon, 2016](https://www.eejournal.com/industry_news/20161215-03/)). A 45 nm chip with 8 Gb/s HBM4 pins is an assumption nobody has built.
- `soi45` has our node and ten times our reach. `soi32` is a node newer, with a reach nearer ours. We propose `soi32` for the realistic chip and `soi45` as its upper bound.
- **Area.** We found no published PHY area at these nodes. The 45 nm link shrinks its I/O cell to a 50 um bump. At that size 4,096 lanes take 10 mm2, which `hbm_phy` now takes from the die.
- **Latency.** No measurement found. Collecting 8 bits takes 1 ns and crossing into a 6 ns clock about two clocks: 13 ns. Over about 1,400 operations in series that is 0.02 ms of a 51.0 ms step. It is not charged.
- `soi32` and `soi45` are whole links, both ends. Charging both ends to our die is high by whatever the DRAM's end takes. Keeping the engine's 0.25 pJ counts part of the driver twice.

## 4. Supplies, droop and heat

**1.0 V SRAM into 1.1 V logic.** An inverter at 1.1 V whose input stops at 1.0 V leaks 12 times more in the low-threshold cards, 14 times in the general-purpose ones. Over 295,000 SRAM outputs that is 0.03 to 0.3 W. A cross-coupled level shifter fixes it for 6.6 fJ a transition and 16 to 34 ps typical, 27 to 66 slow. It is 1.5% of the energy of a bit read. `sram_cell: wide` includes it.

**First droop.** Lossless inductance and die capacitance, 414 nF for the powered arrays at 2 fF per um2 of cells (`supplies.py`). We have no package inductance, so the table gives three; 3 pH and 414 nF resonate at 143 MHz.

| Event, all 8 arrays | Current step | Ramp | 1 pH | 3 pH | 10 pH |
|---|---|---|---|---|---|
| Waking them, as staged today | 1.5 A | 310 ns | 0.0 mV | 0.0 | 0.1 |
| INT8 clocks ungated in one clock | 4.2 | none | 6.5 | 11 | 20 |
| **BF16 clocks ungated in one clock** | 8.9 | none | 14 | 24 | **44** |
| INT8 work arriving with the wave | 8.6 | 126 clocks | 0.0 | 0.1 | 0.2 |
| INT8 dot-product tiles filling in 16 clocks | 9.9 | 16 clocks | 0.2 | 0.6 | 2.1 |
| Every BF16 multiplier at once | 24.5 | none | 38 | 66 | 120 |

- **Waking the arrays is not the problem. Ungating their clocks is.** Its droop is of the size of the whole static budget, 27.5 mV, and adds to it.
- A systolic array ramps itself, because work enters a row at a time. Clocks should be ungated the same way, by rows. That costs an enable per row group and no time, since the wave needs those clocks later anyway.

**85 C.**

The same chip held at 85 C uses **191.7 mJ a token against 180.2, 6% more**, nearly all of it leakage and refresh. We predicted 3 to 6%. Speed does not change, because the corner is already taken at 125 C. In our SPICE a hot typical die is 1.2 to 1.4 times slower than a cold one.
Pricing a die held within 5 C of its limit failed before: the engine asked for a finer thermal mesh, which one uniform temperature does not need. Fixed in `vlsr/thermal.py`; no other result moves.

## 5. HBM standby

The best public evidence is a measurement: three idle H200s report 34.8, 35.6 and 45.0 W for six HBM3E stacks, refresh included ([Olgun et al., 2026](https://arxiv.org/abs/2610.14244), Figure 22, and its [data](https://github.com/CMU-SAFARI/HBM-Power)). The authors' own model, whose currents we use, reads 12 to 20% low there.

HBM4 has twice the channels. Whether its standby doubles with them, nobody has published.

| `hbm_standby` | Rule | W a stack, before refresh | mJ a token, 16 users |
|---|---|---|---|
| `per_stack` | An HBM4 stack idles like an HBM3E stack | 6.1 | 155.9 (-14%) |
| off | Model currents times channels | 9.9 | 180.2 |
| `per_channel` | Measured watts times channels | 12.2 | 194.9 |
| `per_channel_high` | The hungriest board times channels | 14.4 | 208.8 (+16%) |

- **Self-refresh.** We found no measured self-refresh power for HBM3 or HBM4. It would not help here: the pins are busy in every operation, and leaving self-refresh takes longer than most of them.
- **What it changes.** Speed: nothing. A comparison of two chips with the same stacks: nothing in the difference, but the percentage moves. The case against four stacks rests on standby, so it weakens at 6.1 W and strengthens at 14.4.

## All of it together

Qwen4-35B-A3B, 16 users, 25 C:

| Chip | tok/s | mJ a token |
|---|---|---|
| Realistic chip today | 313.5 | 180.2 |
| + SRAM that reads, HBM interface at 1.4 pJ, measured standby by channel, 15 MiB shared SRAM to make room | 313.5 | 208.8 |
| + dot-product tiles, 16 rows a clock | 347.5 | 180.0 |
| **+ library corner, deeper pipelines** | **308.3** | **199.2** |
| The same, low end: interface 0.5 pJ, standby by stack | 308.3 | 151.3 |
| The same, high end: interface 5.3 pJ, hungriest board | 308.3 | 249.0 |

With every cost, one user gets 139.7 tok/s at 472 mJ (today 118.9, 502), and 64 users 361.1 at 158 (today 382.6, 136).

**`nw45_vlsr2`, five 128 x 64 arrays**, takes the same corrections: 439.6 tok/s and 151.1 mJ today; 439.6 and 174.7 with the costs alone; **396.6 tok/s and 183.5 mJ** with the library corner, deeper pipelines and tiles. With its skewed loader the deeper cells need 887 mm2.
It stays ahead of the realistic chip, by 1.29 times in speed where it led by 1.40 before.

## Proposed edits to the realistic chip

```yaml
compute: {arrays: {weight_load: {rows_per_cycle: 16, mode: broadcast}}}
overrides: {hardware.tiers.sram.size: 15MiB}
accuracy: {corner: library_deeper, weight_load: dot_tiles, sram_cell: wide, hbm_phy: soi32, hbm_standby: per_channel}
```

Everything else stays. The tile's own weight wiring is still not laid out, as before. If you would rather keep the skewed loader, the deeper pipelines need 7 arrays: 259.0 tok/s and 243.2 mJ with every cost.
`nw45_vlsr2` takes the same `accuracy` line and needs no other edit.

## What is still open

Largest first, with how far each could move the last chip above at 16 users.

| Open | Could move |
|---|---|
| HBM4 standby, unmeasured | -40 to +14 mJ a token |
| HBM interface at 45 nm and 4 mm, no published part | -8 to +36 mJ. At 5.3 pJ it takes 174 W at full rate, a heat problem we did not solve |
| A foundry corner in place of the kit's. At 1.2 to 1.7 times typical and today's pipelines the clock would be 3.8 to 5.3 ns | a clock 1.3 to 1.8 times faster; less in tok/s, since bus and SRAM would then bind |
| The lane's integer, compare and select units, and the whole bank put together, at the slow library | tok/s down if any of it is slower than 6.8 ns. The integer multiplier is the likeliest |
| Dot-product tile's weight wiring and pins | the 34 tok/s the tiles bring, if they do not close |
| A bus laid out in library repeaters | we estimate it closes; if not, tok/s falls with the bus |
| BF16 glitches at their measured ratio | +0.5 mJ |
| Package inductance, clock gating by rows, spare SRAM rows, interface latency (0.02 ms a step) | under 1% each, by estimate |
| 7, 5 and 3 nm | nothing here was repeated there |

## Predictions against results

| | Predicted | Found | |
|---|---|---|---|
| P1 BF16 cell, 2 registers | 9 to 10.5 ns slow, 2.7 to 3.1 typical | 8.80, 3.12; 8.35, 2.95 with a faster adder | near miss, kind side |
| P2 vector lane | 7.5 to 9 ns | 10.77 | miss |
| P3 third register | 25 to 35% shorter, 10 to 15% area, 15 to 20% clock energy | 19 to 22%, 13%, 42% | miss on two |
| P4 SRAM at slow | 2.2 to 2.5 times | 2.40 | right |
| P5 slow library not reproducible from the cards | 2.1 to 2.5 at most | high-threshold cards give 2.8 to 3.1 | miss |
| P6 a foundry is nearer 2 than 3.5 | about 2 | our estimate is 1.2 to 1.7 | not settled |
| P7 lower word line | over 6 sigma, 15 to 25% less current | 5.9, 14% | near miss |
| P8 wider pull-down | the same, 15 to 20% more cell | 7.0, 7% | better |
| P9 writing becomes the limit | with a lowered word line, slow n | yes, 3.8 sigma | right |
| P10 HBM interface | 5 to 20% of a token | 7 to 27% | half |
| P11 no shifters: under 0.1 W; 1.1 V SRAM under 1% | | 0.03 to 0.3 W; 3.4% | miss, leakage forgotten |
| P12 waking under 1 A; clocks and multipliers over 27.5 mV | | 1.5 A; 24 to 44 mV for the clocks | about right |
| P13 85 C | +3 to 6% | +6.4% | near miss |
| P14 standby range | under 12% either way | -14 to +16% | miss |
| P15 casts; divider | 6 to 7.5 ns; 5 to 6.5; neither sets the clock | 7.96 as they are, 6.21 rebuilt; 6.40 | miss |
