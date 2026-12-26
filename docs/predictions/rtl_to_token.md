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
