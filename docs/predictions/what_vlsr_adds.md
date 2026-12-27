# Prediction: where a whole-step spreadsheet and the engine part

Written 27 December 2026 (UTC), after the spreadsheet `repro/what_vlsr_adds/step_sheet.py` and its 1,104 answers (`sheet.json`) were made, and before I ran the engine on any point. The spreadsheet is frozen in this commit.
Both sides are models. No number here is a measurement. Result: [what_vlsr_adds.md](../results/what_vlsr_adds.md).

## What is not blind

I had read [fixed_area.md](../results/fixed_area.md) before writing the spreadsheet. It gives the engine's tokens/s for the splits of three models, and the engine's time by group of operations. So:

- **Known before:** the engine's answers for most splits on Qwen4-35B-A3B, Qwen3-8B and Muse Glimmer.
- **One choice checked against those totals:** keys of a dense cache go straight from HBM into the arrays; selected keys pass local SRAM. The operation list says so too (it has a gather for the second). The other reading would have made attention four times too slow.
- **Two differences I saw and left in.** The recurrent state takes 6.05 ms in the spreadsheet and 6.95 in the engine. The stream from HBM reaches 1.127 TB/s, the chip file's bus, in the spreadsheet; [full_rate.md](../results/full_rate.md) reports 0.90 for the engine. Correcting either would be fitting to the engine.
- **Blind:** every point of Qwen3.5-2B, and the 24 changes named "A, ..." and "D, ..." on all models, except that some repeat a known split.

## Predictions

A change is faster, slower or the same; under 3% is the same. Changes are compared with A, and those named "D, ..." with D.

1. **Level.** The spreadsheet is faster than the engine at most points: median 10 to 20% on decode. At one user more, 25 to 35%, because the engine charges something to each of 1,500 small operations that a spreadsheet does not. At 16 users: A 325 against the known 306, D 589 against the known 491.
2. **Direction.** Decode, analytic mapper: the same direction in 90 to 95% of changes. AccelForge: 80 to 90%. Prompts of Qwen4-35B-A3B with AccelForge: 70 to 80%. Of the disagreements more than half are ties on one side.
3. **Opposite directions** (one says 3% faster, the other 3% slower): under 3% of all, nearly all with AccelForge, in the splits with eleven arrays on eight regions and in the tall arrays at one user.
4. **Which operations.** By milliseconds of difference at 16 users on Qwen4-35B-A3B:
   - on D, the experts first (the bus: 4.8 clocks a tile against 6), about half of the gap;
   - on A, the recurrent state and the mixing of the residual streams;
   - on Qwen3-8B with AccelForge, dense products, which the engine lets keep sums in the shared SRAM.
5. **The size of D's gain.** The spreadsheet says 1.81 and the engine 1.61 (known). On Qwen3.5-2B at 16 users the spreadsheet says 2.00; I expect the engine at 1.7 to 1.85.
6. **HBM, bus and buffers, blind.**
   - One HBM stack: 2 to 5% slower in both, since only the stream buffer shrinks. Three stacks: the same in both.
   - Half the bus on D: 0.68 in the spreadsheet at 16 users on Qwen4-35B-A3B; the engine 0.65 to 0.72.
   - 1.5 times the bus on D: 1.09 in the spreadsheet; the engine more, 1.10 to 1.15.
   - 512 KiB of stream buffer on D: 1.03 in the spreadsheet; the engine 1.03 to 1.05.
   - Stack gap of 2 clocks: nothing in both.
7. **The same choice.** Among the splits of `repro/fixed_area` that fit, the spreadsheet's best is within 3% of the engine's best in the engine's own numbers, on at least 10 of 12 decode points with the analytic mapper.
8. **Energy.** The spreadsheet is 20 to 30% low a token and gets 85 to 95% of directions right.
9. **Who is right.** On expert products the RTL took 14,492 and 41,855 clocks on A. The spreadsheet should be within 4% of it, and the engine 7% low without its refresh rule and within 3% with it.

If 2, 5 and 7 hold, the simulator adds nothing that matters for choosing the split, and the answer is so.
