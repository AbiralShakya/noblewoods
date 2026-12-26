# Predictions: a multiply-add given as Verilog, followed to a token

Each section is committed before the run it is about.

## 1. Our own INT8 multiply-add, given as Verilog (26 December 2026, 1 AM Pacific, before any run)

The stored block g32 (data/number_formats/nangate45_format_blocks.json) takes 0.938 pJ an operation without glitches and 2.362 with them, 1.160 pJ of
clock, 27.5 uW and 1,513 um2. Its multiply-add, `y = c + a * w` with the product in a module of its own, goes in through the new command instead, which reads it with
Yosys, checks it, puts it back in the same cell and routes it again.

- Energy without glitches: 0.938 pJ within 0.5%. The logic is the same; only cell and net names, and so the placement, can differ. `int8_zeros.json` repeated the layout once and moved
  by 0.0% without and 0.2% with glitches.
- With glitches: 2.36 pJ within 1.5%. Glitches depend on which gates `abc` picks and on their delays, so they move more than the rest.
- Clock energy and leakage within 1%, area within 1%, period within 5% of 2.12 ns.
- In the chip: energy of all three steps within 0.1% of no change, speed exactly the same, since the BF16 cell sets the clock.

The same function written on one line, `y = c + a * w`, in one module: the README of the flow warns that Yosys then builds a 32-bit multiplier. The command moves
every multiplier into a module of its own first. Prediction: within 2% of the above. Without that step I expect 1.5 to 2 times the energy.

### What came back (first run, 1:03 AM)

0.926 pJ without glitches (-1.3%) and 2.410 with (+2.0%); clock 1.154 (-0.5%), leakage -0.3%, area -0.1%, period 2.13 (+0.5%). **Both energy predictions were missed**: I said 0.5% and 1.5%.
The mapped netlists have the same 1,232 full adders and 2,304 flip-flops, but `abc` chose other gates around them (661 XNOR2 against 605): Yosys had simplified the design once before the shared
flow saw it. That is taken out, since the design should meet the flow as it was written. This is not a fit: `abc` still sees other net names than it did for g32, so expect a scatter of about 2%
between two layouts of one circuit, and read no difference below that.

### Second run, with that simplification taken out (1:10 AM)

0.925 pJ without glitches (-1.4%), 2.368 with (+0.2%), clock 1.152 (-0.7%), leakage -0.4%, area -0.1%, period 2.10 (-0.9%). Within the 2% asked for, and still outside my 0.5% without glitches.
The one-line version with its own output register, from before the change: 0.929 and 2.424, clock 1.156, within 1% of the first run as predicted, and 2.6% above the stored cell with glitches.

Control: g32 itself, run again by its own scripts on this machine, gives the stored netlist to the byte and every number to the last digit. So the flow repeats exactly, and the 1 to 3% above
are what the same circuit written another way comes to.

## 2. The same function in three clocks (1:14 AM, before the run)

tests/fixtures/rtl/three_registers.v: operands, product and sum each registered. It tests that the mesh is fed and read correctly when a sum takes three clocks a row; every routed sum must match.

- 96 more flip-flops on 144: clock energy 1.55 to 1.70 times ours, leakage and area 1.25 to 1.4 times.
- The adder no longer sees the multiplier settle, so its share of the glitches goes: 25 to 50% less glitch energy. Without glitches, 1.0 to 1.25 times ours, for the registers' data.
- Shortest period 1.4 to 1.7 ns: the 32-bit ripple adder or the multiplier alone.
- In the chip, generating: energy between -1% and +4%. The arrays' idle clock is gated in part, so I cannot say the sign with confidence; I expect a loss.

### What came back (1:22 AM)

| | predicted | measured, over ours |
|---|---|---|
| all routed sums right | yes | yes, 384 of 384 |
| clock energy | 1.55 to 1.70 | **1.82, missed**, for 1.67 times the flip-flops; I have not looked into why |
| leakage, area | 1.25 to 1.4 | 1.29, 1.29 |
| glitch energy | 25 to 50% less | 32% less |
| energy without glitches | 1.0 to 1.25 | 1.19 |
| shortest period | 1.4 to 1.7 ns | **1.28 ns, missed** |
| the chip, generating | -1% to +4% energy | **refused**: the arrays would need 850 mm2 of 840. I had not thought of area |

## 3. Our own BF16 multiply-add (26 December, 1:45 AM, before any run of it here)

`bf16_mac` with two registers inside (repro/circuit_corner/bf16_mesh.v, on Berkeley HardFloat 1) goes in as a user's Verilog would. The stored block of the same circuit, kbf2
(repro/circuit_corner/results), was routed against the slow and fast libraries at 7.5 ns. This flow routes at the typical library and 3.138 ns, so it is the same netlist source and another layout.

| per cell | stored, kbf2 | predicted here |
|---|---:|---:|
| energy, no glitches | 7.02 pJ | 6.95, within 5% of the stored |
| energy, all glitches | 16.47 | 16.3, within 10% |
| clock | 2.92 | 2.9, within 5% |
| leakage | 126 uW | 118: less upsizing without the slow corner; within 15% |
| area, placed cells | 5,826 um2 | 5,650, within 8% |
| shortest period, typical | 2.95 ns | 3.0 to 3.14: the tool stops once 3.138 is met |

The chip's own cell is Gemmini's in an 8 x 8 block, from another synthesis: 7.95 pJ, 3.63 pJ of clock, 10,185 um2. So a design is compared with our cell measured **here**, and the chip's
numbers move by the ratio, as for INT8. That needs our cell measured once in this flow and stored; if it misses the table above, I say so and do not adjust it.
In the chip, our own cell then changes nothing by construction. The test is the table.

Both came back as predicted, so it is the flow, not the way in (2:05 AM):

| per cell | no glitches | all glitches | clock | leakage | period |
|---|---:|---:|---:|---:|---:|
| the original source, this flow | 6.43 pJ | 14.70 | 2.93 | 116 uW | 3.13 ns |
| through the command, this flow | 6.51 (+1.2%) | 14.94 (+1.6%) | 2.93 | 116 | 3.16 |
| kbf2, stored | 7.02 | 16.47 | 2.92 | 126 | 2.95 |
| through the command, kbf2's flow | 6.92 (-1.4%) | 16.04 (-2.6%) | 2.92 | 125 | 2.93 |

**In the stored block's own flow it comes back at the stored value within 3%.** Laid out for the typical library alone, the same circuit takes 7 to 9% less, because its gates are not sized for the slow
corner. Designs are therefore compared with the second row (data/number_formats/nangate45_floating_cells.json), never with kbf2.

It also repeats what one_corner.md found: our BF16 cell has 1.3 times its settled energy in glitches (kbf2 1.35, here 1.29), and the engine borrows 0.90 from the E4M3 cell. At the same 42% share its 10.99 pJ
would be about 12.3. Nothing is changed here.

## 4. Designs nobody here wrote (26 December, 1:50 AM, before any layout of them)

Fetched at these commits, not copied into this repository. Seen before writing this: the source, and that Yosys reads it and the 65,536 operations are right or not. No layout.

| Design | Licence | Commit | Given as | The check said |
|---|---|---|---|---|
| zeroasiccorp/logikbench `muladds` | MIT | 58539b8 | `mac:int8`, DW=8, OW=32 | right, no registers |
| omar1405/bfloat16-arithmetic `fp_fma` | MIT | 0340ba5 | `mac:bf16`, its FP32 form (FRAC_W=23, LATENCY=3) with BF16 in the upper halves | right, three registers |
| zeroasiccorp/logikbench `fmadd32` | MIT | 58539b8 | `mac:bf16`, the same way | right, no registers |
| zeroasiccorp/logikbench `muladd` | MIT | 58539b8 | `mac:int8` | **refused**: unsigned |
| zeroasiccorp/logikbench `macs` | MIT | 58539b8 | `mac:int8` | **refused**: it adds to itself, no sum comes in |
| Eijz-Lucas/flex-fma `fma_top` | Apache-2.0 | 443ae4e | `mac:bf16` | **refused**: it names a package its repository does not have |

Predictions, over our own cell measured in the same flow:

| | `muladds` | `fp_fma`, 3 registers | `fmadd32`, none |
|---|---|---|---|
| energy, no glitches | 0.97 to 1.03: the same circuit as ours | 1.0 to 1.4: a 77-bit sum and a second path | 0.9 to 1.3 |
| glitch energy | 0.95 to 1.05 | 1.0 to 1.6 | 1.5 to 2.5: nothing stops them from the multiplier to the rounding |
| clock energy | 0.98 to 1.02 | 0.9 to 1.2 | 0.5 to 0.75: no registers inside |
| area | 0.98 to 1.02 | 1.1 to 1.5 | 0.8 to 1.2 |
| shortest period | 2.0 to 2.2 ns | 3.1 to 3.8 ns | 6 to 9 ns |
| the chip, forward pass | same | slower or the same | 0.4 to 0.6 of the speed |

### 3, what came back (1:48 AM)

| per cell | stored, kbf2 | here | |
|---|---:|---:|---|
| energy, no glitches | 7.02 pJ | 6.51, -7.3% | **missed**: I said within 5% |
| energy, all glitches | 16.47 | 14.94, -9.3% | within the 10% |
| clock | 2.92 | 2.93, +0.2% | within the 5% |
| leakage | 126 uW | 116, -8% | within the 15% |
| area | 5,826 um2 | 5,491, -5.8% | |
| shortest period, typical | 2.95 ns | 3.16 | **missed**: 0.02 ns over the 3.138 asked for |

292 routed sums right. It did not come back at the stored value. Either the way in changes the circuit, or the two flows differ, one sizing gates for the slow library and one for the typical.
Two runs tell them apart, predicted before either:

- The original `bf16_mesh.v`, untouched, through this flow: within 3% of the 6.51 and 14.94 above.
- What this command makes of the design, through the stored block's own flow (`mc_route.sh`, slow and fast libraries, 7.5 ns): within 3% of 7.02 and 16.47, clock within 2% of 2.92.

`muladds` came back first (1:57 AM): 0.994, glitches 1.040, clock 0.993, area 1.000, 2.11 ns, and no change in the chip. As predicted.

Two more, 1:58 AM, again before any layout. Each needed a few lines of our own around it (repro/rtl_to_token), since its ports are arrays and enumerations or it comes in three pieces.

| Design | Licence | Commit | The check said |
|---|---|---|---|
| openhwgroup/cvfpu `fpnew_fma_multi`, BF16 x BF16 + FP32, two registers (with pulp-platform/common_cells 1.40.0) | Solderpad 0.51 (its leading-zero anticipator is CORE-V Wally's, Apache-2.0 with Solderpad 2.1) | e02e0ad | right, two registers |
| chiplab-research/bf16-fp32-ops, multiplier, then adder | Apache-2.0 | 446a3e4 | right, no registers |

| over our own cell | CVFPU | chiplab |
|---|---|---|
| energy, no glitches | 1.0 to 1.3 | 0.8 to 1.2 |
| glitch energy | 1.0 to 1.5 | 1.5 to 2.5 |
| clock energy | 1.2 to 1.35: about 366 flip-flops a cell against 290 | 0.5 to 0.7 |
| area | 1.2 to 1.5 | 0.7 to 1.0 |
| shortest period | 3.1 to 3.6 ns | 5 to 8 ns |

## 5. The multiply-add of the vector lane (2:15 AM, before any layout of it)

`vlsr circuit lane --rtl`: all four ports FP32. The lane has more in it than a multiply-add, so a design is exchanged for ours by difference. Ours is CVFPU's `fpnew_fma` with three registers, commit e02e0ad, the one the lane
was built with, between an operand register and, where it has none of its own at the output, a result register. It has not been laid out on its own at this library and clock. What is known: the whole lane,
24.8 pJ for this operation, 15.8 pJ of clock, 33,444 um2, 2.56 ns; and the same unit laid out for the slow library, 10,177 um2 (with cells sized for it) and 3.14 ns.

- Energy without glitches 16 to 24 pJ: less than the lane's 24.8, which includes its operand and result paths.
- With all glitches 1.8 to 2.8 times that.
- Clock 3.5 to 5 pJ; area 8,800 to 10,000 um2; leakage 170 to 230 uW; period 2.9 to 3.2 ns.
- Our own unit then changes nothing in the chip, by construction.

Two of others go in against it: `fp_fma` with four registers (LATENCY=4) and `fmadd32` with none.

| over ours | `fp_fma`, 4 registers | `fmadd32`, none |
|---|---|---|
| energy, no glitches | 0.8 to 1.1 | 0.9 to 1.3 |
| glitch energy | 0.7 to 1.1 | 1.3 to 2.2 |
| clock energy | 0.9 to 1.3 | 0.4 to 0.6 |
| area | 0.9 to 1.2 | 0.8 to 1.1 |
| period | 0.9 to 1.2 | 2 to 3 |

### 5, our own unit, what came back (2:20 AM)

| | predicted | measured |
|---|---|---|
| energy, no glitches | 16 to 24 pJ | **11.1, missed**: more than half of the lane's 24.8 is outside its multiply-add, or in other operands |
| with all glitches, over that | 1.8 to 2.8 | **4.5, missed**: 38.5 pJ of glitches. I have not looked into where they arise |
| clock | 3.5 to 5 pJ | 3.85 |
| area, leakage | 8,800 to 10,000 um2, 170 to 230 uW | 8,832, 180 |
| period | 2.9 to 3.2 ns | 3.16 |

The engine charges lanes no glitches. At the 42% SPICE kept in the INT8 cell this unit alone would add 16 pJ to the 24.8 of a multiply-add in a lane. Whether 42% holds for a multiplier this deep is not known.
A lane is 2 to 3% of a step's energy at most, so the totals move little. Nothing is changed here.

### 4, what came back: `fp_fma` with three registers as a BF16 cell (2:25 AM)

| over ours | predicted | measured |
|---|---|---|
| energy, no glitches | 1.0 to 1.4 | **0.84, missed**: it takes less |
| glitch energy | 1.0 to 1.6 | 1.07 |
| clock energy | 0.9 to 1.2 | **1.32, missed** |
| area | 1.1 to 1.5 | 1.30 |
| shortest period | 3.1 to 3.8 ns | 3.17 |
| the chip, forward pass | slower or the same | 0.91 of the speed, 6.2% more energy (-2.9% to +19% with none or all of its glitches) |

All 292 routed sums right. An operation takes 8% less, and the chip is still worse off: with cells 30% larger the die holds six arrays, not eight.
The command used to stop there with an error. It now takes the arrays that fit and says so.

## 6. A faster BF16 cell: `--clock` (2:20 AM, before the run)

The BF16 cell sets this chip's clock, so what a designer wants to know is what a shorter one buys. Our own `bf16_mac` with three registers inside, laid out for 2.5 ns. For the slow library a third register
took the typical period from 2.95 to 2.27 ns, 13% more cells, 42% more clock energy and 5% more energy.

- It makes 2.5 ns, within 0.1.
- Over our two-register cell: energy 1.0 to 1.15 without glitches, 0.85 to 1.05 with all; clock 1.35 to 1.5; area 1.1 to 1.25.
- In the chip: with cells that much larger the die holds seven arrays, or six. The clock is then set by the lane, 4.92 ns. Forward pass 1.0 to 1.1 times the speed, energy 0 to +8%.

### 6, what came back (2:29 AM)

| over our two-register cell | predicted | measured |
|---|---|---|
| makes 2.5 ns | within 0.1 | 2.506 |
| energy, no glitches, and with all | 1.0 to 1.15, 0.85 to 1.05 | 1.01, 0.96 |
| clock energy | 1.35 to 1.5 | 1.41 |
| area | 1.1 to 1.25 | 1.098 |
| arrays, clock | seven or six, set by the lane | seven, 4.92 ns, set by the lane |
| forward pass, speed | 1.0 to 1.1 | **1.175, missed** |
| forward pass, energy | 0 to +8% | **-2.9%, missed** (-10.8% to +8.1% with none or all of its glitches) |

Generating: 1.058 times the speed at 3.5% more energy. So with the lane as it is, a third register pays in training and not when generating.

### 4, CVFPU (2:21 AM)

| over ours | predicted | measured |
|---|---|---|
| energy, no glitches | 1.0 to 1.3 | **0.85, missed** |
| glitch energy | 1.0 to 1.5 | 1.19 |
| clock energy | 1.2 to 1.35 | **1.13, missed** |
| area | 1.2 to 1.5 | **1.11, missed** |
| shortest period | 3.1 to 3.6 ns | 3.16 |

292 of 292 routed sums right. The die then holds seven arrays. Forward pass 0.960 of the speed at 1.9% more energy (-8.2% to +16.1%), generating 0.866 at 9.4% more.
I had expected both public units to take more than HardFloat's before glitches, and both take 15% less. HardFloat decodes and encodes its own number format in every cell here; I have not checked that this is why.

### 5, `fp_fma` with four registers in a lane (2:33 AM)

Energy without glitches 1.09 of ours, glitch energy 0.81, period 0.99, as predicted. Clock energy 1.39 and area 1.25: **both missed**, I said at most 1.3 and 1.2. In the chip +0.13% to +0.17% of a step's energy: a
lane's multiply-add matters little there.

### 4, `chiplab`, and 5, `fmadd32` in a lane (2:50 AM)

| over ours | chiplab predicted | measured | `fmadd32` in a lane, predicted | measured |
|---|---|---|---|---|
| energy, no glitches | 0.8 to 1.2 | 1.09 | 0.9 to 1.3 | 1.23 |
| glitch energy | 1.5 to 2.5 | **5.4, missed** | 1.3 to 2.2 | 1.64 |
| clock energy | 0.5 to 0.7 | **0.45, missed** | 0.4 to 0.6 | 0.41 |
| area | 0.7 to 1.0 | **1.19, missed** | 0.8 to 1.1 | **1.37, missed** |
| shortest period | 5 to 8 ns | **9.5, missed** | 2 to 3 times ours | 2.06 times |

chiplab in the chip: forward pass at 0.32 of the speed and 2.4 times the energy (1.9 to 3.0 with none or all of its glitches). Without a register between the multiplier and the rounding, seven eighths of what
it switches is glitches, so for a design like this one the 42% decides the answer, and nobody has measured it there.
The areas are above what I said because the tool enlarges gates for a clock neither design can make.

### 4, `fmadd32` as a BF16 cell (3:08 AM)

Energy without glitches 1.19 of ours, glitch energy 2.02, period 1.91 times ours (6.05 ns), forward pass at 0.43 of the speed: as predicted. Clock energy 0.48 and area 1.54: **both missed**, I said at least 0.5
and at most 1.2.

## 7. How much of the glitches is real, on other circuits than the INT8 multiplier (3:35 AM, before any of it is run)

The 42% decides the sign of several answers above and comes from one multiplier, one weight and 8 clocks. physical/openroad/number_formats/glitch_share.py asks the same of a routed cell: the logic of one cell between its
registers, as transistors (NanGate45 cells, FreePDK45 low-threshold cards), with the wires' capacitance, driven for 8 clocks by the register outputs of the gate-level run. Each net counts
with its capacitance. Settled: transitions a clock needs. Gate level: all it made with cell delays. SPICE: how far the voltage moved, over the supply. The share is (SPICE - settled) / (gate level - settled).

- Our INT8 cell, given as Verilog: 0.42, between 0.32 and 0.52. The same circuit as before, now the whole cell and with wires.
- Our BF16 cell: 0.30 to 0.50. No reason to expect another number: the same cells, and a multiplier of the same size.
- CVFPU as a BF16 cell: 0.30 to 0.50.
- bf16-fp32-ops, no registers: 0.25 to 0.45, lower, because trains of narrow pulses through deep logic are what gate level gets most wrong.
- In every net and clock the settled voltage agrees with the gate level value.

### 7, what came back so far (3:55 AM)

| | predicted | measured |
|---|---|---|
| our INT8 cell | 0.32 to 0.52 | **0.45**: the 42% holds for the whole cell with its wires |
| our BF16 cell | 0.30 to 0.50 | **0.67, missed**: far more of its glitches are real |
| CVFPU as a BF16 cell | 0.30 to 0.50 | **0.66, missed**, and the same as ours |
| bf16-fp32-ops, no registers, 4 clocks | 0.25 to 0.45 | **0.67, missed**: I expected long trains of pulses to die out, and they do not |
| the lane's FP32 multiply-add | none made | 0.26: of its 38.5 pJ of glitches about 10 are real |

Every net settles to the gate-level value in every clock. The smallest move that counts was 2% of the supply; from 0.5% to 50% the INT8 share goes from 0.47 to 0.41 and the BF16 one from 0.71 to 0.61, so
the difference between them does not come from that.

Eight other clocks of the same runs gave 0.36 for the INT8 cell and 0.64 for the BF16 one, against 0.45 and 0.67. So one run of 8 clocks is good to about 0.05 to 0.1, the INT8 mean of 0.41 is the 42% the engine uses,
and the BF16 cell is well above it. The command compares a design with ours on the same clocks and operands.

`--spice` on CVFPU from an installed wheel, 11 minutes: charged 41% where ours is charged 42%, forward pass +1.7% energy in place of +1.9%.
