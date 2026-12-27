# Every setting of the workbench moved alone (Dec 26, 2026)

**All settings but two move a number at the step tried here, and the two move one when they get slower. In speed the estimate points the engine's way each time while generating; for prompts and training it does not give the size.** Simulation by this repository's engine beside the workbench's estimate (analytical). Qwen4-35B-A3B, 16 users, 4,096 tokens, `nw45_vlsr_realistic` with 4 MiB of shared SRAM in place of 16, so that there is room for more of something. No such chip exists.
Above 1 is better. `=`: moved by less than 0.05%. The workbench runs the command line's own code, so these are not a check of the engine.

    python repro/workbench/settings_alone.py      about four minutes on 16 cores

| Setting | to | Engine: speed | energy, same traffic | mm2 | 64 chips | Estimate: speed | same traffic |
|---|---|---:|---:|---:|---:|---:|---:|
| INT8 multiply-add, energy | 0.7 x | = | 1.01 | = | = | = | 1.01 |
| INT8 multiply-add, shortest clock | 0.7 x | = | = | = | = | = | = |
| INT8 multiply-add, area | 0.7 x | = | = | 1.04 | = | = | = |
| INT8 multiply-add, clock energy without work | 0.7 x | = | 1.01 | = | = | = | = |
| INT8 multiply-add, leakage | 0.7 x | = | 1.003 | = | = | = | 1.005 |
| BF16 multiply-add, energy | 0.7 x | = | 1.003 | = | = | = | 1.004 |
| BF16 multiply-add, shortest clock | 0.7 x | 1.22 | = | = | 1.13 | 1.21 | = |
| BF16 multiply-add, area | 0.7 x | = | = | 1.19 | = | = | = |
| BF16 multiply-add, clock energy without work | 0.7 x | = | 1.03 | = | = | = | = |
| BF16 multiply-add, leakage | 0.7 x | = | 1.01 | = | = | = | 1.02 |
| Vector lane, energy | 0.7 x | = | 1.004 | = | = | = | 1.004 |
| Vector lane, shortest clock | 0.7 x | = | = | = | = | = | = |
| Vector lane, area | 0.7 x | = | = | 1.03 | = | = | = |
| SRAM bit, energy | 0.7 x | = | 1.002 | = | = | = | 1.003 |
| SRAM bit, area | 0.7 x | = | = | 1.03 | = | = | = |
| Bus lane across the die, energy | 0.7 x | = | 1.01 | = | = | = | 1.01 |
| INT8 multiply-add, registers inside | 1 | 0.997 | 0.99 | 0.998 | 0.998 | 0.99 | = |
| BF16 multiply-add, registers inside | 3 | = | = | 0.998 | = | = | = |
| BF16 multiply-add, registers inside | 1 | = | = | 1.002 | = | = | = |
| Arrays | 16 | refused: This design needs 1145 mm2 and the die has 840 | | | | | |
| Arrays | 7 | 0.93 | = | 1.10 | 0.95 | 0.95 | 1.01 |
| Rows of an array | 128 | refused: This design needs 1123 mm2 and the die has 840 | | | | | |
| Rows of an array | 32 | 0.77 | 1.06 | 1.50 | 0.84 | 0.76 | 1.05 |
| Columns of an array | 128 | refused: This design needs 1167 mm2 and the die has 840 | | | | | |
| Columns of an array | 32 | 0.73 | 1.03 | 1.54 | 0.81 | 0.74 | 1.07 |
| Weight rows loaded a clock | 16 | 1.10 | 1.06 | 0.96 | 1.06 | 1.10 | 0.99 |
| Weight rows loaded a clock | 4 | 0.75 | 0.91 | 1.02 | 0.82 | 0.74 | 1.004 |
| Separate sums a block | 4 | 0.99 | 0.997 | 1.001 | 0.99 | 0.999 | = |
| Sum ports | 512 | 1.20 | 0.999 | = | 1.12 | 1.20 | = |
| Sum ports | 224 | 0.95 | 1.001 | = | 0.97 | 0.95 | = |
| SRAM at the arrays | 4 | = | 0.996 | 0.96 | = | = | 0.99 |
| SRAM at the arrays | 1 | = | 1.002 | 1.02 | = | = | 1.003 |
| Shared SRAM | 32 | refused: This design needs 1017 mm2 and the die has 840 | | | | | |
| Shared SRAM | 8 | = | 1.01 | 1.14 | = | = | 1.02 |
| Vector banks an array | 16 | 1.11 | 0.98 | 0.91 | 1.07 | 1.10 | 0.98 |
| Vector banks an array | 7 | 0.97 | 1.004 | 1.01 | 0.98 | 0.97 | 1.002 |
| HBM4 stacks | 3 | 1.02 | 0.81 | 0.96 | 1.01 | 1.02 | 0.80 |
| HBM4 stacks | 1 | 0.98 | 1.31 | 1.05 | 0.99 | over HBM |  |
| Bus clock over the array clock | 3 | = | = | = | = | 1.005 | 0.999 |
| Bus clock over the array clock | 1 | 0.86 | 1.01 | = | 0.90 | 0.84 | 1.002 |
| Buffer for HBM's refresh | 512 | 1.02 | 0.997 | 0.97 | 1.01 | 1.02 | 0.996 |

- **The INT8 cell and the vector lane can be 30% faster and nothing changes:** the BF16 cell sets the clock.
- The clock energy of a cell without work moves the engine only; the spreadsheet has no such term.
- **In energy the estimate can point the other way:** 16 weight rows loaded a clock save 6% at the same traffic by the engine and cost 1% by the estimate.

**Energies "at the same traffic" on this page are from before 27 December 2026 and charge the chip that waits up to 4% too much**, since they leave its arrays on ([what was wrong](../ERRORS.md#a-chip-that-waits-mended)). Speeds and "never idle" energies stand.

## All sum ports, by the step

`nw45_vlsr_realistic` with 512 sum ports in place of 256. One sequence.

| Step | Model | Engine: speed | Estimate: speed |
|---|---|---:|---:|
| Reading a prompt of 4,096 | qwen4_35b_a3b | 1.13 | 1.52 |
| Forward pass, 2,048 tokens | qwen3_0p6b | 1.18 | 1.01 |
| Backward pass, 2,048 | qwen3_0p6b | 1.01 | = |
| Training step, 2,048 | qwen3_0p6b | 1.06 | none |
| Forward pass, 2,048 tokens | qwen4_35b_a3b | 1.18 | none |

**Do not take the size of a gain in these steps from the estimate.** It gives 1.52 where the engine gives 1.13 for a prompt, and 1.01 where the engine gives 1.18 for a forward pass. We did not look for the reasons. The workbench shows both numbers.
The hybrid model's forward pass does not fit in the chip's HBM: 124 GB of 103 with 2,048 tokens. Its time is as if it did, and the page says so.
