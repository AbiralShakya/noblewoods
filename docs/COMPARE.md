# `vlsr compare`: when is a gap between two designs worth acting on?

```bash
vlsr compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr_realistic_128 --batch 1,16,64 --jobs 3        # about 2 minutes
```

| Users | 64x64 | 128x64 | Gap | 90% of draws | Order holds | 95% needs | Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| 1, tok/s | 113.7 | 113.5 | -0.2% | -10 to +11% | 49% | 11% | tied |
| 16 | 305.6 | 351.2 | +14.9% | +3 to +25% | 98% | 10% | **clear** |
| 64 | 374.9 | 453.9 | +21.1% | +7 to +31% | 100% | 11% | **clear** |
| 1, mJ a token | 527.8 | 536.6 | +1.7% | -10 to +13% | 57% | 12% | tied |
| 16 | 186.8 | 173.5 | -7.1% | -16 to +4% | 85% | 11% | likely |
| 64 | 139.7 | 124.9 | -10.6% | -19 to +2% | 93% | 12% | likely |

Engine behaviour 10; both chips in INT8 with a BF16 cache, as their files state.

The two chips differ in the shape of the array, the loader and the partial sums' ports. They share the vector lanes, HBM, corner and model.

## Method

An operation $i$ takes the time of its slowest boundary $b$. Each boundary gets an error $\epsilon_b$, drawn 4,000 times, and both designs are priced again on every draw:

$$t = \sum_i \max_b \left(t_{i,b}\, \epsilon_b\right), \qquad \ln \epsilon_b = z_b \ln f_b + z_b' \ln g_b, \qquad z \sim \mathcal N(0, 1).$$

- $f_b$ is the boundary's error, one draw for both designs. If both wait on the same boundary it cancels.
- $g_b$ is drawn for each design alone, and only where the two build that boundary differently: another size, count, rate or shape.
- Arrays, vector lanes and SRAM on our own chips also share one draw for the process corner.
- A machine people can buy carries one more draw, x1.22, measured on [eight accelerators](results/blind_ranking.md).
- Energy is treated the same way, row by row of the ledger; leakage, clocks and standby follow the step's time.

**Clear** means the order holds in 95 of 100 draws, **likely** 80, **tied** fewer. "95% needs" is the gap that would be clear.

Each $f$ and $g$ stands in `vlsr/presets/accuracy/boundary_errors.yaml` with its source and how it was found: *measured* against hardware or an outside simulator, a *bracket* between two defensible inputs, or *judgement*. The report prints them.
Some rows depend on the chip's `accuracy:` options: HBM is x1.5 with the closed form and x1.19 with Ramulator.

## What it does not cover

- **An operation or a rule the engine lacks.** A verdict is about known errors.
- **The schedule.** Both designs use the engine's. On the published chip, streaming the experts turned the order of these same two shapes round.
- **Layout.** No 128-row array has been laid out. Its own 5% covers a small loss of clock, not a failure to close.
- **Many factors are judgement.** Of 14 rows for time, 5 are measured. Change the file and run again; a verdict that depends on one row says so by moving.
- The errors are taken as independent and log-normal. Nothing here tests that.
- Operations the engine runs in series inside one kernel keep their series part unscaled.

`--json` gives every number, each boundary's share of the step in both designs, and the sources. Tests: `tests/test_compare.py`.
