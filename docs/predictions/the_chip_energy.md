# The best split's energy with its laid-out array: prediction

Written on 27 December 2026, before the sums below were run. Given, from 8-column INT8 slices, typical library, gates simulated, no glitches (layout): the clock takes 242 pJ a clock in D and 187 in A; a multiply-add 2.28 and 2.50 pJ at 16 vectors a tile, 4.65 and 4.19 at 2. A's slice is from before its repair.
Seen: the engine charges both chips the same 10,895 pJ a clock an array while it works (3,443 of it the INT8 mesh, 430 for 8 columns), and D a dearer weight load, 5.23 pJ against 4.80.

Qwen4-35B-A3B, 16 users, D over A at the same traffic, today 0.97:

1. With 55 pJ a slice a clock added to D while its arrays work: +0.4 to 0.6%. At all times: +1%. Still tied.
2. With the layout's energies in place of the engine's for every INT8 product, on both chips: **1.00 to 1.03**. The engine gives D 138 mJ a step for shorter clocking, on experts above all, and the layout takes most of that back. No saving is left, and a small loss is possible.
3. At one user the same, stronger: 1.00 to 1.05. Dense models at 16 users move by under 2 points.
