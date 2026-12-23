# Circuits as parts: what a cell, a wire or an interface does to a step

23 December 2026. Predictions, written first: [ideas_circuits.md](../predictions/ideas_circuits.md). Code: `vlsr/ideas/circuits.py` (swap and the rules), `links.py` (solved wires), `characterize.py` (SPICE, Liberty, measured
points), `library/circuits_*.py` (the ideas below), `vlsr/circuit_parts.py` (the `circuits:` section of a chip file). Scripts and raw results: `repro/ideas_circuits/`. No chip exists; silicon is cited where it was measured by others.

Unless said otherwise the chip is `examples/chips/nw45_vlsr_realistic.yaml` (45 nm, 8 arrays, 2 HBM4 stacks, 25 C). Decode is 16 users at 4,096 tokens, INT8 weights and BF16 attention. Training is one sequence of 4,096 tokens in BF16.

## The answer to a circuit designer

What an impossible circuit would bring: the block costs no energy, clock power or leakage; or it takes no time. Nothing about that block can do better on this chip and step. `ceiling()`, energy a token over the unedited chip:

| Block, free of energy | 0.6B decode | 8B decode | 0.6B forward | 8B forward | 0.6B backward | 8B backward |
|---|---|---|---|---|---|---|
| BF16 cell | -28% | -23% | -39% | -45% | -43% | -49% |
| INT8 cell | -8% | -13% | -5% | -6% | -5% | -6% |
| SRAM macros | -3% | -4% | -4% | -4% | -3% | -3% |
| Vector lane | -2% | -3% | -4% | -2% | -3% | -2% |
| Bus, controllers to banks | -3% | -2% | -0.4% | -0.5% | -1% | -1% |
| HBM interface, as the engine prices it | -1% | -1% | -0.1% | -0.2% | -0.5% | -0.4% |

| Block, infinitely fast | Speed, every column |
|---|---|
| BF16 cell | x 1.224, then the vector lane sets the clock |
| INT8 cell, lane or SRAM alone | x 1.000 |
| Both arrays and the lane together | x 1.60 to 2.01, then the bus sets it |

- **Of the blocks on this die, only the BF16 cell is worth a circuit designer's year.** It sets the clock and spends a quarter to a half of the energy.
- **A faster cell stops paying at 4.92 ns,** 18% below today's 6.02, because the lane is next. A faster lane alone is worth nothing. Both are worth 2 times, and then the 7.25 mm bus is in the way at 2.92 ns.
- **A better on-die wire, SRAM macro or HBM driver moves energy by at most 1 to 4%.** Low-swing buses are where much of the on-chip-link literature is; on this chip the whole bus is 2 to 3% of a decode step and under 1.1% of a training step.
- **A hybrid bond does not matter at all.** On the stacked design (`design:hybrid_bond_3d`) a bond of no energy saves 2 parts per million of a decode step, and one at the published 20 fJ a bit costs 5.
- The rest is standby and leakage of the HBM and the logic, the HBM device itself, and idle clocks. No cell removes them except by finishing sooner.

A table like this holds for one chip and step. Two calls make another:

```python
from vlsr.ideas.circuits import ceiling, clock
print(clock("nw45_vlsr_realistic"))        # 6.025 ns, set by mac:bf16; then lane 4.923, mac:int8 4.328, bus 2.920 (corner: slow)
ceiling("qwen3_8b", "nw45_vlsr_realistic", phase="train_bwd", batch=1)
```

## Circuits followed through

Speed and energy a token over the unedited chip. Each is a function of a few lines in `vlsr/ideas/library/`.

| Idea | Decode 0.6B | Decode 8B | Forward 0.6B, 8B | Backward 0.6B, 8B |
|---|---|---|---|---|
| Flip-flops in fours, sharing a clock pair | x 0.995, -4.9% | x 0.995, -4.5% | x 0.995, -3.5%, -4.1% | x 0.995, -4.0%, -4.5% |
| INT8 cell and lane on supplies of their own | x 1.000, -5.8% | x 1.000, -8.2% | x 1.000, -4.6%, -4.3% | x 1.000, -4.5%, -4.4% |
| Low-swing pairs, 2 bits a clock | **x 0.773, +10.4%** | x 0.990, -0.6% | x 1.000, -0.1%, -0.2% | x 1.000, -0.6%, -0.5% |
| Low-swing pairs, 4 bits a clock | x 1.000, -1.6% | x 1.000, -1.0% | x 1.000, -0.1%, -0.2% | x 1.000, -0.5%, -0.4% |
| Charge-recycling repeated bus, 2 bits a clock | x 1.000, -1.9% | x 1.000, -1.2% | x 1.000, -0.1%, -0.2% | x 1.000, -0.6%, -0.5% |
| A measured 28 nm multiply-add in the lanes | x 1.000, 0.0% | 0.0% | 0.0% | 0.0% |
| HBM interface as measured: 0.5 pJ/b | +1.4% | +1.0% | +0.1%, +0.2% | +0.4%, +0.4% |
| the same, 1.4 pJ/b | +6.4% | +4.4% | +0.5%, +0.8% | +2.0%, +1.6% |
| the same, 5.3 pJ/b | +27.9% | +18.9% | +2.3%, +3.4% | +8.7%, +7.2% |
| Charge-recycling bus, 4 bits a clock | **x 0.971, -0.3%** | x 0.971, +0.5% | x 0.971, +1.6%, +1.3% | x 0.971, +0.9%, +0.8% |
| What-if: BF16 cell, energy x 0.7 | -2.1% | -1.7% | -8.0%, -9.4% | -8.9%, -10.1% |
| What-if: BF16 cell, delay x 0.8 | x 1.224, -8.4% | x 1.224, -9.6% | x 1.224, -10.0%, -8.9% | x 1.224, -8.4%, -7.6% |

**One of them end to end: a flip-flop.** DFF_X1 makes both clock phases for itself with two inverters. Four of them can share one pair, twice as wide.

1. In ngspice, 45 nm low-threshold cards, 4 fF of load (`flip_flop.py`): a clock with still data costs 4.76 fJ a bit and not 6.95, clock to output takes 47.4 ps and not 42.5.
2. The arrays are in NanGate45's library and not on those cards. DFF_X1 is known in both, so it carries the new cell across: 5.74 fJ against 8.38, 152 ps against 136 with setup.
3. A BF16 cell holds at most 387 flip-flops: the clock energy inside the routed cell over that inside one DFF_X1. Clock buffers are in that count, so the saving is an upper bound; the count carries 15% error. One flip-flop is on the longest path.
4. The cell's clock energy falls from 3.63 to 2.61 pJ, the clock slows from 6.025 to 6.055 ns, and the die gets 6.6 mm2 back.
5. In the step: 0.5% slower everywhere, 3.5 to 4.9% less energy. More in decode, where the arrays wait more and their clocks are a larger share; in training the multiply-adds dilute it.

**And one that does not matter, until it does: the bus.** Twisted pairs driven through a capacitor, the circuit that agrees best with silicon below, take under half of our bus's energy at 7.25 mm. That is 1.6% of a 0.6B decode step.
At two bits a clock they lose 23% of its speed, because pairs take two tracks and the die edge is full. Four bits a clock give the tracks back; that costs a 4:1 serializer, which is priced. In training the bus carries each weight once for 4,096 tokens, and no bus circuit moves the energy by 1%.
The charge-recycling bus runs its repeaters at half the supply, where the slow corner is 5.8 times slower than typical at full supply. At two bits a clock it needs 3.1 ns and has 6.0; at four it needs 6.2, and the arrays wait for it.

**A smaller cell** (BF16 cell, area and leakage x 0.8, `robust.py die`) saves 72 mm2. If the die shrinks with it, 840 to 768 mm2, the bus gets 0.3 mm shorter and loses 4% of its lanes to the shorter edge. The step does not notice: -0.8% of energy, all leakage. Area is worth money here, not speed.

## Against silicon

Constants were not adjusted to any number in this table. "Known beforehand" does not mean fitted: the published values chose the papers, not the rules. `python repro/ideas_circuits/against_silicon.py`.

| | What | Node | Ours | Published | Off |
|---|---|---|---|---|---|
| S1 | FP32 multiply-add, pJ | 32 nm | 26.8 | 38.3 ([Kaul, ISSCC 2012](https://doi.org/10.1109/isscc.2012.6176987), text: 56 mW at 1.45 GHz, 1.05 V) | **-30%** |
| S2 | the same | 28 nm FDSOI | 17.6 | 16.9 ([FPMax](https://arxiv.org/abs/1606.07852), Table I) | +4% |
| S1, S2 | their area, um2 | | 5,300; 4,300 | 40,200; 8,100 | **-87%, -47%** |
| S3 | the 32 nm unit at 1.2 V, from 1.05 V: GHz; pJ | 32 nm | 1.58; 50 | 1.80; 53 | -12%; -6% |
| S3 | the same at 0.3 V, with *our* transistors' law: MHz | | 82 | 1.75 | **47 times** |
| S3 | with *its own* law, fitted to its other three points | | 1.81 | 1.75 | +4% |
| S4 | SRAM access, 0.57 V over 1.2 V | 45 nm SOI | 21 (11 to 42) slowest cell; 2.1 typical | 8.5 ([Qazi, JSSC 2011](https://doi.org/10.1109/jssc.2010.2085970), abstract) | **+150%; -75%** |
| S5 | SRAM energy, 0.81 V over 1.21 V | 40 nm | 0.448 | 0.473 ([TCAS-I 2026](https://doi.org/10.1109/tcsi.2025.3649044), abstract) | -5% |
| S13 | our macros as 256 kb: access, ns | 40 nm | 0.69 | 0.52 (the same) | +32% |
| S6 | 10 mm capacitively driven pair: Gb/s at a 1% eye | 90 nm | 1.29; driven hard 0.50 | 1.25; 0.5 ([Mensink, JSSC 2010](https://doi.org/10.1109/jssc.2009.2036761), Figs. 4, 8, calculated there) | +3%; -1% |
| S6 | fastest without DFE, one sigma of offset; three | | 1.37; 1.23 | 1.35 best sample; 1.0 every sample | +2%; +23% |
| S6 | pJ a bit, random over still data, 0.25 to 2 Gb/s | | 0.201 to 0.172 | 0.255 to 0.170 (Fig. 16) | -21% to +1% |
| S7 | low-swing pulses, fJ a bit a mm | 45 nm SOI | 33 (12 to 38) | 40.4 ([Park, DATE 2013](https://ieeexplore.ieee.org/document/6513778), Table I) | -18% |
| S8 | charge-recycling bus, fJ a bit a mm | 16 nm | 16 (11 to 23) | 6.5 to 23.3 over supply and activity ([Wilson, ISSCC 2016](https://doi.org/10.1109/isscc.2016.7417954), abstract) | inside the range |
| S9 | 0.3 V in-package link: eye, mV; I/O energy, fJ/b | 16 nm | 300; 6 for the line | 225; 62 ([Lin, Hot Chips 2016](https://old.hotchips.org/wp-content/uploads/hc_archives/hc28/HC28.23-Tuesday-Epub/HC28.23.50-Interconnects-Epub/HC28.23.511-16nm-256bit-Lin-TSMC.MS-V03.pdf), slides 26 to 28) | +33%; **-90%** |
| S10 | hybrid bond at 5.76 um: TB/s a mm2; fJ/b | 12 nm | 3.64; 1.5 | 3.4; 20 ([Sinha, IEDM 2020](https://doi.org/10.1109/iedm13553.2020.9372120), abstract) | +7%; **-92%** |
| S11 | 10 Gb/s over 4 cm of interposer, pJ/b | 45 nm SOI | 0.86 | 5.3 ([Dickson, JSSC 2012](https://doi.org/10.1109/jssc.2012.2185184)) | **-84%** |
| S12 | slow over typical delay, four library cells | 45 nm | 3.01, 2.97, 3.35, 3.10 | 3.01, 2.97, 3.32, 3.10 ([one_corner.md](one_corner.md)) | 1% |

What this says:

- **Energy set by a wire's capacitance is right to about 20%.** Rates and eyes of resistive wires are right to 3% where the paper gives R, C and the offset.
- **Energy of an interface is not.** Drivers, serializers, samplers and clocks we did not draw are 6 to 13 times what the wire takes. `solve` prices what you put in it and nothing else. For an interface, bring a measured part (`HBM_INTERFACES`), as the engine's `hbm_phy` does.
- **A supply law belongs to one transistor.** The form of the law is good (ours: 0.8% rms from 0.3 to 1.1 V; theirs: 4% at a held-out point 25 mV below the fitted ones), its parameters do not travel: our low-threshold cards are 47 times too fast for a low-power 32 nm process at 0.3 V.
  This is the mistake of one_corner.md again, in volts. `supply` therefore uses the part's own law, or one you name.
- **SRAM at low voltage is not explained.** The typical cell is 4 times too good and the slowest cell 2.5 times too bad. The periphery's share of an access and the redundancy are not in the abstract.
- **Pitch and V^2 carry a multiply-add's energy to within 30%, and not its area.** Both published units are 3 to 5 times as fast as ours, one and two nodes on, and speed costs gate width. That is why `by_pitch` moves no delay and carries 30% of error.
- **The energy table many architecture papers use is far below measured units.** [Horowitz's 45 nm values](https://doi.org/10.1109/ISSCC.2014.6757323) add up to 4.6 pJ for an FP32 multiply and add at 0.9 V. The 28 nm unit above, two nodes on and at the same 0.9 V, takes 16.9. Do not mix them.

## Checks that are not silicon

| Check | Result |
|---|---|
| A chip with an empty `circuits:` section | bit-identical |
| Our own BF16 cell, INT8 cell, lane and SRAM put back as parts | the step is bit-identical; the compiled hardware agrees to 9 digits on eight chips at 45, 7, 5 and 3 nm |
| Our own bus, HBM lane put back | energy +0.03%, +0.01%: a part is not re-sized for the correlation of its data |
| `accuracy.corner: library_deeper` rebuilt from three parts | time +0.03%, energy +0.04% (one clock a fill, and deeper skew registers, which the option leaves out) |
| `accuracy.sram_cell: wide`; `hbm_phy: soi32`, rebuilt as parts | energy +0.01%; +0.01% |
| Energy saved by a cheaper INT8 cell, by operation | multiply-adds x difference, to 9 digits |
| Repeated M8 wire against ngspice with real inverters, 20 cases (`links_spice.py`) | delay -9 to +3% at 1.1 V, -24 to -5% at 0.65 and 0.55 V. Energy -6 to +24% |
| Three coupled lines with inductance, 1 to 15 mm of interposer at 8 and 16 Gb/s, against the closed form of `vlsr.stack.steps.interposer` (itself checked against ngspice) | arrival within 2%, worst-case eye within 4% of the swing |
| StrongARM latch, input of one sigma of offset | wrong in 15.0% of 240 draws; 15.9% expected |
| Importance sampling against 1,500 plain draws, near 2 sigma | 1.88 +- 0.19% against 1.33 +- 0.30%: 1.5 sigma apart |

## A finding about our own SRAM

One bad cell among 151 million matters, so the reader of rare failures was tried on the cell of [one_corner.md](one_corner.md), section 2: fast n, slow p, 85 C, 1.0 V, sigma = 3.5 mV um / sqrt(W L), word line on for 6 ns (`sram_read.py`).
A threshold shift can be written two ways. As volts in front of the gate, which is what that page did; or into the transistor model (`delvto`), which also moves the field in the channel and with it the mobility, as dopants do.

| Cell | Static margin, linear (one_corner.md) | Whole cell, shift at the gate | Whole cell, shift in the model |
|---|---|---|---|
| As built | 4.8 sigma, 190 bits in 18 MiB | 5.2 sigma, 69 bits (+- 26%) | **3.8 sigma, 30,000 bits** (+- 23%) |
| Pull-downs 300 nm | 7.0 sigma, 0.0004 bits | 7.5 sigma, 0.00005 bits (+- 36%) | **5.5 sigma, 13 bits** (+- 31%) |

- Asked the same way, the two methods agree: the whole cell survives a little more than its static margin says, down to 4 in 10^13.
- Asked the other way, the wider pull-down is no longer enough at 1.0 V. In these cards 50 mV in the model takes 18.5 uA of 162 at full drive, and 50 mV at the gate 11.4. By hand: the channel's field in BSIM4 is (overdrive + 2 threshold) / oxide, so the shift in the model raises it by 0.1 V in 1.2 and costs about 4% of mobility, 7 uA.
- Which one is right depends on how the 3.5 mV um was extracted, and for our kit nobody has. Until then `accuracy.sram_cell: wide` stands on the kinder reading. A lower word line or a higher cell supply at 85 C would have to be looked at again.
- The offsets of the latch below use the harsher one. `Mismatch(shift=...)` offers both.

## What an expert will object to

**1. The arrays run at 166 MHz. Any published cell beats them, so every ratio here is flattering to somebody.** True of the clock: the BF16 cell takes 3.14 ns typical, about 140 fanout-of-4 delays of its library, where the 32 nm unit takes 0.69. A faster chip changes the shares.
So we sped up both arrays and the lanes together, at the same energy an operation, with our bus and with the low-swing pairs of four bits a clock (`clock_sweep.py`). Speed; energy a token:

| Clock wanted, ns | 6.02 | 4.82 | 3.61 | 2.89 | 1.51 |
|---|---|---|---|---|---|
| **Our bus:** clock it gets | 6.02 | 4.82 | 3.61 | 2.92, bus | 2.92, bus |
| Decode 0.6B | 1.00; 1.00 | 1.25; 0.91 | 1.65; 0.82 | 1.97; 0.78 | 1.97; 0.78 |
| Decode 8B | 1.00; 1.00 | 1.25; 0.90 | 1.57; 0.81 | 1.60; 0.79 | 1.60; 0.79 |
| Forward 8B | 1.00; 1.00 | 1.25; 0.90 | 1.61; 0.82 | 1.74; 0.79 | 1.74; 0.79 |
| Backward 0.6B | 1.00; 1.00 | 1.25; 0.91 | 1.64; 0.82 | 1.92; 0.78 | 1.92; 0.78 |
| **Low-swing pairs:** clock it gets | 6.02 | 4.82 | 3.61 | 2.89 | 1.51 |
| Decode 0.6B | 1.00; 0.98 | 1.25; 0.89 | 1.65; 0.80 | 1.99; 0.76 | **2.14**; 0.75 |
| Decode 8B | 1.00; 0.99 | 1.25; 0.88 | 1.57; 0.80 | 1.60; 0.78 | 1.63; 0.78 |
| Forward 8B | 1.00; 1.00 | 1.25; 0.90 | 1.61; 0.82 | 1.74; 0.79 | **2.00**; 0.75 |
| Backward 0.6B | 1.00; 0.99 | 1.25; 0.90 | 1.64; 0.81 | 1.93; 0.77 | 1.87; 0.78 (power limit) |

Down to 3.6 ns the step follows the clock. Below it 8B decode waits for the HBM. The bus that does not matter today is what stops a chip twice as fast: with the pairs, 8B forward goes on from 1.74 to 2.00 times. So a wire's value is not its energy here; it is the clock it allows
once the logic is good enough to ask for it. The backward pass at 1.51 ns meets the chip's 160 W limit, and the engine then halves the clock (see below).
On a chip already at 2.92 ns the energy ceilings in 0.6B decode are BF16 cell -34%, INT8 cell -10%, bus -4%, lane -3%, SRAM -2%, HBM interface -2%, and a faster SRAM is worth 4.5% in speed.

**2. Leakage is taken at 25 C.** At 85 C (`robust.py hot`) the ceilings in 0.6B decode move by at most 2 points: BF16 cell -30%, INT8 cell -8%, SRAM -4%, lane -3%, bus -3%. The die's leakage grows for every block, ours and
yours, by the engine's one law of temperature. A part with another flavour's temperature slope is not told apart.

**3. The errors of your own blocks are larger than the ideas.** They are: 30% on a multiply-add's energy, 2 times on an interface. What matters is whether the *ratio* survives. `robust()` moves every untouched block by its error in the chip before and after:

| Idea, 0.6B decode | Energy ratio | With our errors | Most from |
|---|---|---|---|
| Flip-flops sharing a clock pair | 0.951 | 0.950 to 0.952 | leakage of the SRAM, taken 50% uncertain |
| Charge-recycling bus | 0.981 | 0.980 to 0.982 | clock energy of the BF16 cell |

The errors taken: multiply-adds 30% (S1, S2), their clocks 20% (DFF_X1 differs by 17% between cards and library), leakage 50% (library against cards, one_corner.md), SRAM energy 30% (our 7.7 pJ for a 64-bit read of 4 KiB; Horowitz's table has 10 for 8 KB),
bus 20% (S6, S7, ngspice), HBM interface 100% (S9 to S11). The speed ratios do not move at all. A ratio is far better known than either number in it, as long as the uncertain block is in both. The part's own error is not: `follow` prints it, and says so when the unedited chip is inside it.
Not in this table: the HBM's standby, which alone moves a token's energy by -14 to +16% (one_corner.md) and with it every percentage here by a sixth of itself.

**4. A smaller cell also shortens the wires inside the mesh.** Not modelled. A part's energy is what you give it. The mesh's clock tree, edge registers and block-to-block wires are in the per-cell numbers `installed` shows and stay as they were. With `die: fit` the outline, the bus, its lanes across the
shorter edge and the SRAM's H-trees do follow. Wire inside the cell array is part of the 57% of the cell's energy that switches load, so a cell of half the area could save up to 10 to 15% more than shown.

**5. The slowest of many.** Every latch of a 27,168-lane bus must decide: 4.95 sigma at 99% of chips. A StrongARM latch with a 2 um pair has 27.6 mV of offset in our cards (threshold mismatch of 3.5 mV um), so the bus needs 137 mV of eye and not one latch's 28 (`comparator.py`). The low-swing ideas pay for that.
Cells and lanes are not derated for random variation in delay: at 100 gates a path it averages to under 1%, but we did not simulate it. IR drop, aging and clock skew inside a mesh are left out for parts and for our own blocks alike.

## What is still wrong or missing

| | Size |
|---|---|
| Interfaces built from `solve` alone | 6 to 13 times too cheap. A sampler, serializer and clock-recovery library is missing |
| SRAM delay at low supply | 2.5 times off either way |
| Linear drivers at half the supply | wires 5 to 24% too fast |
| Skin effect and dielectric loss in `links.solve` | absent; centimetre traces above 10 Gb/s belong to `vlsr.stack.steps.interposer` and `copper` |
| The middle rail of the charge-recycling bus | its decoupling is not priced and its imbalance is assumed small |
| How a threshold mismatch enters a transistor | 1.4 sigma on an SRAM read, above |
| The engine's power limit | a design over its limit is tried at half its clock, then a quarter, and nothing between (`select_operating_point`, vlsr/thermal.py). At 1.51 ns the backward pass falls from 160 W to 101 that way, where a few percent of clock would do. `accuracy: {clock_search: fine}` finds the clock to 1/128: 0.859, 159 W, 2.56 times the speed at 0.71 of the energy in place of 1.87 and 0.78. Off by default |
| Supplies of their own | the regulator's loss is not priced. At 90% efficiency the idea above loses about a tenth of what the two blocks still draw |
| Latency of an SRAM part | only its period is used, not a separate access time |
| A bus at 7, 5 or 3 nm | never solved. `nw7_vlsr` clocks its arrays at 2.75 ns beside a bus sized, in 45 nm wire, for 3.14. The engine does not check it, and `clock` leaves the bus out there |
| Published chips | no critical path is published, so a part may change a multiply-add's or the HBM interface's energy, and one slower than the product's clock is refused |

## Bring a circuit of your own

1. **Look at what is there.** `installed(chip)["mac:bf16"]` prints period, energy, clock energy, leakage and area of one copy. `vlsr.circuit_parts.BLOCKS` says what one copy is and which quantities it may state.
2. **Characterize yours and the one it replaces in the same bench.** `from_spice` takes any ngspice deck with braces for the corner and `.meas` lines; `from_liberty` a cell of a .lib; `from_points` rows of a table. Without a deck, write `Part(name, node, library, source, values, error)`.
3. **Bring it home.** If your library is not the block's, `carried(part, here=..., there=...)` with a circuit known in both. With no such circuit, `by_pitch` (energy and area, 30% error) or `as_is(part, block, why)`, whose reason is printed with every result. Without one of these `swap` refuses.
4. **Say where it goes.** A whole block: `swap(chip, "mac:int8", part)`. A cell in it: `inside(block, old, new, count=, on_path=)`. A wire: `link(...)`, then `swap(chip, "bus", part)`.
5. **Follow it.** `print(follow(Idea("mine", chip=lambda c: swap(c, ...)), model, chip, phase=...))` gives the step, what sets the clock before and after, and the range your part's errors make. When the unedited chip is inside that range it says so.

`examples/ideas/my_full_adder.py` does all five for a full adder in SPICE. `examples/ideas/my_measured_macro.py` is a different case, one row of measured SRAM, written afterwards from the docstrings alone. The author of the verbs wrote it, so that is a weak test; nobody else has tried.
What it ran into: a cycle time is not an access time, so the row's second point could not be used for a supply law and `law=` had to be given; quantities a row does not state (here area and leakage) stay ours; the abstract gives no word width, so 64 bits are assumed.
The answers: an adder twice as fast changes nothing, because the INT8 cell does not set the clock and its clock energy is not in the adder. The measured macro takes 2.2 times our macro's energy a bit, if its word is 64 bits, and that is 0.5% of a step, forward or backward.

## Predictions against results

| | Predicted | Found | |
|---|---|---|---|
| S1 to S12 | see the table; within 25% where wire sets it, 3 to 6 times low where circuits do | 20%; 6 to 13 times | wires right, circuits worse than feared |
| S3 at 0.3 V | within 3 times | 47 times | miss: the wrong transistor |
| S4 | 5 to 10 times | 11 to 42 | miss |
| E1 cell energy x 0.7, decode | -4% | -2.1% | miss: decode's weight products are INT8, only attention uses the cell |
| E1, training | -8 to -12% | -8.0 to -10.1% | right |
| E2 cell delay x 0.8 | clock stops at the lane; x 1.15 to 1.2; -7% | stops at the lane; x 1.224; -7.6 to -10.0% | right on the clock, low on speed: every operation waits for it |
| E3 flip-flop clock energy | -3 to -5% for -30% | -3.5 to -4.9% for -28% | right |
| E4 free SRAM | under 1% decode, under 3% training | 3 to 4% | miss: we forgot leakage |
| E5 low-swing pairs | 10 to 25% slower | 23% slower on 0.6B, 1% on 8B; none at 4 bits a clock | right as drawn. The serializer that rescues it was not foreseen |
| E6 charge recycling | misses the slow corner at half the supply | closes: 1.3 ns of the 2.7 allowed (ngspice is up to 15% slower than ours there) | miss: a 166 MHz clock forgives a slow wire |
| E7 interface 1.4 to 0.5 pJ | -4% of decode | -4.7% on 0.6B, -3.3% on 8B | right |
| E8 backward against forward | same order, bus and HBM 1 to 3 points more | same order, under 1 point more | right on the order |
| E9 8B against 0.6B | BF16 cell matters less | less in decode, more in training | half |
| Ceilings, 0.6B decode | only the BF16 cell above 5% in energy | INT8 cell 8% too | miss |
