# `vlsr compare`: when is a gap between two designs worth acting on?

```bash
vlsr compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr_realistic_128 --batch 1,16,64 --jobs 3        # about 2 minutes
```

| Users | 64x64 | 128x64 | Gap | 90% of assumed scenarios | Scenarios that keep the order | 95% needs | Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| 1, tok/s | 113.7 | 113.5 | -0.2% | -9 to +12% | 49% | 11% | tied |
| 16 | 305.6 | 351.2 | +14.9% | +3 to +25% | 98% | 10% | **clear** |
| 64 | 374.9 | 453.9 | +21.1% | +7 to +32% | 100% | 11% | **clear** |
| 1, mJ a token, never idle | 527.8 | 536.6 | +1.7% | -10 to +13% | 59% | 12% | tied |
| 16 | 186.8 | 173.5 | -7.1% | -16 to +4% | 86% | 11% | likely |
| 64 | 139.7 | 124.9 | -10.6% | -19 to +1% | 93% | 12% | likely |
| 1, mJ a token, same traffic | 528.3 | 536.6 | +1.6% | -7 to +10% | 62% | 9% | tied |
| 16 | 186.8 | 186.8 | 0.0% | -8 to +9% | 48% | 9% | tied |
| 64 | 139.7 | 139.3 | -0.3% | -8 to +9% | 50% | 9% | tied |

## Two energies

**Never idle:** joules of a step over its tokens. A chip that finishes sooner pays leakage and memory standby for less long, and that looks like a saving. It is one if the chip then has other work, or if whole machines are switched off.

**Same traffic:** both chips get the same batch every $T$ seconds, $T$ the slower step. The faster one waits, and pays its idle power while it does: $E(T) = E_{step} + P_{idle}\,(T - t_{step})$. $P_{idle}$ is leakage of the logic and standby and refresh of the memory, with the clocks stopped.

For our second design (`nw45_vlsr2`, 16 users) the two disagree. It is 42% faster and takes 157.9 mJ against 186.8 when never idle, and 188.7 against 186.8 at the same traffic. It breaks even where the waiting chip draws 29.7 W, and it draws 31.6, of which the two HBM stacks are 21.6. Logic that is switched off while it waits, or memory in self-refresh, would bring the saving back in part. An outside review found this on 26 December 2026; before that these pages gave only the first figure.

Engine behaviour 10; both chips in INT8 with a BF16 cache, as their files state.

The two chips differ in the shape of the array, the loader and the partial sums' ports. They share the vector lanes, HBM, corner and model.

## Method

An operation $i$ takes the time of its slowest boundary $b$. Each boundary gets an error $\epsilon_b$, drawn 4,000 times, and both designs are priced again on every draw:

$$t = \sum_i \max_b \left(t_{i,b}\, \epsilon_b\right), \qquad \ln \epsilon_b = z_b \ln f_b + z_b' \ln g_b, \qquad z \sim \mathcal N(0, 1).$$

- $f_b$ is the boundary's error, one draw for both designs. If both wait on the same boundary it cancels.
- $g_b$ is drawn for each design alone, and only where the two build that boundary differently: another size, count, rate or shape.
- Arrays, vector lanes and SRAM on our own chips also share one draw for the process corner.
- A machine people can buy carries one more draw, x1.22, measured on [eight accelerators](results/blind_ranking.md).
- Energy is treated the same way, row by row of the ledger; leakage, clocks and standby follow the step's time. A part both designs build the same way is wrong by the same factor in both, so a design against itself gives exactly 1 (`tests/test_compare.py`). Until 26 December 2026 each design drew its own error for every energy, and a chip against itself gave 0.92 to 1.09.

**Clear** means that 95 of 100 assumed scenarios keep the order, **likely** 80, **tied** fewer. It is a fraction of the scenarios we assumed, not a confidence in the design. "95% needs" is the gap at which 95 of 100 would keep it.

Each $f$ and $g$ stands in `vlsr/presets/accuracy/boundary_errors.yaml` with its source and how it was found: *measured* against hardware or an outside simulator, a *bracket* between two defensible inputs, or *judgement*. The report prints them.
Some rows depend on the chip's `accuracy:` options: HBM is x1.5 with the closed form and x1.19 with Ramulator.

## What it does not cover

- **An operation or a rule the engine lacks.** A verdict is about known errors.
- **The schedule.** Both designs use the engine's. On the published chip, streaming the experts turned the order of these same two shapes round.
- **Layout.** No 128-row array has been laid out. Its own 5% covers a small loss of clock, not a failure to close.
- **Many factors are judgement.** Of 14 rows for time, 5 are measured. Change the file and run again; a verdict that depends on one row says so by moving.
- The errors are taken as independent and log-normal. The 90% ranges have been [set beside measurements](results/range_coverage.md): for a change of setup on one A100 they held far fewer than 90% of them. No range of a chip of our own has a measurement behind it. The fraction of scenarios that keep the order is not the chance that the design wins once it is built.
- Operations the engine runs in series inside one kernel keep their series part unscaled.

`--json` gives every number, each boundary's share of the step in both designs, and the sources. Tests: `tests/test_compare.py`.
