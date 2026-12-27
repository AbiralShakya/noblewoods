# `vlsr compare`: when is a gap between two designs worth acting on?

```bash
vlsr compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr_realistic_128 --batch 1,16,64 --jobs 3        # about 2 minutes
```

Of 100 assumed scenarios, how many keep the order, when each side also has an error of its own of x1.04, x1.10 or x1.22:

| Users | 64x64 | 128x64 | Gap | x1.04 | x1.10 | x1.22 | Gap that 95 of 100 need |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, tok/s | 113.7 | 113.5 | -0.2% | 49 | 50 | 50 | 15, 28, 61% |
| 16 | 305.6 | 351.2 | +14.9% | 94 | 81 | 67 | 14, 27, 61% |
| 64 | 374.9 | 453.9 | +21.1% | 98 | 88 | 73 | 15, 28, 61% |
| 1, mJ a token, never idle | 527.8 | 536.6 | +1.7% | 56 | 53 | 52 | 17, 35, 80% |
| 16 | 186.8 | 173.5 | -7.1% | 75 | 64 | 57 | 17, 34, 79% |
| 64 | 139.7 | 124.9 | -10.6% | 84 | 71 | 60 | 17, 35, 80% |
| 1, mJ a token, same traffic | 528.3 | 536.6 | +1.6% | 58 | 54 | 52 | 14, 28, 62% |
| 16 | 186.8 | 185.6 | -0.7% | 52 | 50 | 50 | 13, 27, 62% |
| 64 | 139.7 | 138.1 | -1.1% | 54 | 51 | 50 | 14, 27, 61% |

**No size is known to be right for these two chips: neither was built.** At 16 users the tall array's 14.9% is kept in 94 of 100 scenarios at the smallest size and 67 at the largest, so this command does not settle it. Until 26 December 2026 it gave one number, 98, and called the gap clear.

## Two energies

**Never idle:** joules of a step over its tokens. A chip that finishes sooner pays leakage and memory standby for less long, and that looks like a saving. It is one if the chip then has other work, or if whole machines are switched off.

**Same traffic:** both chips get the same batch every $T$ seconds, $T$ the slower step. The faster one waits, and pays its idle power while it does: $E(T) = E_{step} + P_{idle}\,(T - t_{step})$. $P_{idle}$ is leakage of the logic and standby and refresh of the memory, with the clocks stopped and, on a chip that can switch its arrays off, with the arrays off.

For our second design (`nw45_vlsr2`, 16 users) most of the saving goes. It is 42% faster and takes 157.9 mJ against 186.8 when never idle, and 185.0 against 186.8 at the same traffic. It breaks even where the waiting chip draws 29.7 W, and it draws 27.8, of which the two HBM stacks are 21.6. Memory in self-refresh would bring more of the saving back. An outside review found this on 26 December 2026; before that these pages gave only the first figure. Until 27 December they charged the wait as if the arrays stayed on, 31.6 W, and had the second design 1% above the first.

Engine behaviour 10; both chips in INT8 with a BF16 cache, as their files state.

The two chips differ in the shape of the array, the loader and the partial sums' ports. They share the vector lanes, HBM, corner and model.

## Method

An operation $i$ takes the time of its slowest boundary $b$. Each boundary gets an error $\epsilon_b$, drawn 4,000 times, and both designs are priced again on every draw:

$$t = \epsilon_s \sum_i \max_b \left(t_{i,b}\, \epsilon_b\right), \qquad \ln \epsilon_b = z_b \ln f_b + z_b' \ln g_b, \qquad \ln \epsilon_s = z_s \ln h, \qquad z \sim \mathcal N(0, 1).$$

- $f_b$ is the boundary's error, one draw for both designs. If both wait on the same boundary it cancels.
- $g_b$ is drawn for each design alone, and only where the two build that boundary differently: another size, count, rate or shape.
- Arrays, vector lanes and SRAM on our own chips also share one draw for the process corner.
- $h$ is the error of a side. It is drawn for each design alone, whatever the two share, and never cancels. It is added to the others, so it hardly changes a wide range and sets the width of a narrow one. A second draw of the same size goes on the joules.
- Two machines for sale: $h$ = x1.29, the smallest error that puts 90% of 35 published changes inside their 90% range. [How it was sized and tested](results/comparison_error.md).
- A chip of our own: no measurement, so the answer is given at x1.04, x1.10 and x1.22. The first is what our own A100 runs need, the last what eight machines for sale show, the middle one lies between.
- Energy is treated the same way, row by row of the ledger; leakage, clocks and standby follow the step's time. A part both designs build the same way is wrong by the same factor in both, so a design against itself gives exactly 1 and no verdict (`tests/test_compare.py`). Where the engine gives both designs the same number, there is no verdict either. Until 26 December 2026 each design drew its own error for every energy, and a chip against itself gave 0.92 to 1.09.

The words are names for a share of the assumed scenarios: **clear**, 95 of 100 or more keep the order; **likely**, 80 or more; **tied**, fewer; **depends**, the word changes with $h$. None of them is a confidence in the design. The report prints the count beside each word, rounded down.

Each $f$ and $g$ stands in `vlsr/presets/accuracy/boundary_errors.yaml` with its source and how it was found: *measured* against hardware or an outside simulator, a *bracket* between two defensible inputs, or *judgement*. The report prints them.
Some rows depend on the chip's `accuracy:` options: HBM is x1.5 with the closed form and x1.19 with Ramulator.

## What it does not cover

- **An operation or a rule the engine lacks.** A verdict is about known errors.
- **The schedule.** Both designs use the engine's. On the published chip, streaming the experts turned the order of these same two shapes round.
- **Layout.** No 128-row array has been laid out. Its own 5% covers a small loss of clock, not a failure to close.
- **Many factors are judgement.** Of 15 rows for time, 6 are measured. Change the file and run again; a verdict that depends on one row says so by moving.
- The errors are taken as independent and log-normal. For a change of setup on an A100 the 90% ranges held 10 of 35 published ratios before each side had its own error ([range_coverage.md](results/range_coverage.md)) and hold 32 of 35 now, by construction; leaving out one source at a time, 31 of 35. No range of a chip of our own has a measurement behind it. The fraction of scenarios that keep the order is not the chance that the design wins once it is built.
- **Energy.** No published change of energy was held out, so the size of $h$ on joules is an assumption, also for machines for sale.
- Operations the engine runs in series inside one kernel keep their series part unscaled.

`--json` gives every number, each boundary's share of the step in both designs, and the sources. Tests: `tests/test_compare.py`.
