# A digital circuits group tries VLSR

Written by somebody playing a PhD student who has taped out chips and distrusts an energy number with no measurement behind it. 23 December 2026.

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
