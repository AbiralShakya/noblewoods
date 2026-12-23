# More hardware must not make the chip slower

Written on 22 December 2026 at 9:30 PM Pacific, before the code. Found by the last sweep: at 16 users Qwen3-8B runs at 328.5 tokens/s on four 128x64 arrays and at 274.5 on five; on 64x64 arrays six lose to four.

## Read off first (not a prediction)

- **Local SRAM is shared by all arrays: 2 MiB and 340 GB/s for the chip, whatever the number of arrays.** A fifth array adds multipliers and no ports.
- An array reaches the ports of one region of that SRAM. The base design has 8 regions. With 4 arrays the regions merge to 4, one an array, and every port is in use. With 5, 6 or 7 the 64 ports do not divide evenly, nothing merges, and the arrays reach 5, 6 or 7 regions of 8. So five arrays get 62% of the bandwidth that four get, and 62% of the capacity.

## The option

`compute: {arrays: {in_use: best}}`, off by default. The chip keeps all its arrays: their area, leakage and gated clock. The step is also priced with fewer of them in use, from half to all, with the SRAM regions wired for that number, and the fastest is kept. The wiring is fixed when the chip is built, so the number is one for the whole step and not one for each operation.

| Prediction | |
|---|---|
| Five arrays, 16 users, either shape | the same tokens/s as four, to the last digit, at 1 to 3% more energy |
| Six 64x64 arrays, Qwen3-8B, 16 users | four in use, 195 tokens/s where the chip gives 177 today |
| Eight arrays | all eight, nothing changes |
| More local SRAM, more shared SRAM, more HBM stacks, a wider bus | never slower, except shared SRAM: a larger array of macros is slower to reach, and a kernel or two may lose under 1% |
| Rule, 2 models x 2 batches x 5 changes | at most two cases break it |
