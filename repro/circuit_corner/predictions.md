# Predictions, written before each run (Dec 22 2026, from 8:45 PM Pacific)

## 1. One corner
- P1. BF16 cell, 2 pipeline registers, routed against slow and fast together: 9 to 10.5 ns at the slow library, 2.7 to 3.1 typical.
- P2. One FP32 vector lane, 3 registers: 7.5 to 9 ns slow.
- P3. A third register in the BF16 cell: 25 to 35% shorter, 10 to 15% more area, 15 to 20% more idle clock energy.
- P4. 4 KiB SRAM macro at slow devices, 0.9 V, 125 C: 2.2 to 2.5 times typical, so 4.3 to 4.9 ns.
- P5. The slow library cannot be reproduced from FreePDK45's slow cards on an extracted cell. They will give 2.1 to 2.5, not 3.1 to 3.8.
- P6. So the library's own corner is harsher than its transistors' corner, and a foundry's 45 nm corner is nearer 2 than 3.5.

(P1 and P2: the first vector-lane result, 10.8 ns slow and 3.14 typical, came in before this line. P2 is a miss.)

## 2. SRAM that reads
- P7. Lowering the word line by 0.1 V takes the worst mix (fast n, slow p, 85 C) from 4.8 to 6 sigma or more, and costs 15 to 25% of read current.
- P8. A pull-down 1.5 times wider does the same without the current loss, for 15 to 20% more cell area.
- P9. Writing is not the limit at the read-worst corner, but becomes it at slow n, fast p with the word line lowered.

## 3. HBM interface
- P10. Published energy for the right process and reach is 1.4 to 5.3 pJ a bit, against the 0.25 we charge: 5 to 20% more energy per token at 16 users.

## 4. Supplies and temperature
- P11. Driving 1.1 V gates from 1.0 V SRAM without shifters multiplies those gates' leakage by about 10, which is still under 0.1 W. Running the SRAM at 1.1 V is simpler: 21% more SRAM energy, under 1% of a token.
- P12. Waking the gated arrays is not the droop problem (under 1 A). Starting their clocks and multipliers in one cycle is: more than 27.5 mV.
- P13. At 85 C energy per token rises 3 to 6%.

## 5. HBM standby
- P14. Energy per token moves by less than 12% either way across the measured range. No choice between chips changes, unless one has more stacks.

## 6. The rest of the lane (written 10:20 PM, before the run)
- P15. With 3 registers and the fast adder, the FP32/BF16/INT casts close at 6 to 7.5 ns in the slow library and the iterative FP32 divider and square root at 5 to 6.5. Neither sets the clock.
