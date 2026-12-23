# More hardware must not make the chip slower

Run on 22 December 2026. Prediction, written first: [more_is_never_slower.md](../predictions/more_is_never_slower.md). Modelled, at 45 nm and 25 C.

**Five 128x64 arrays were slower than four: 274.5 tokens/s against 328.5, Qwen3-8B, 16 users.** With the option below five give 375.8.

## Why

Local SRAM is one pool for the whole chip, 2 MiB and 340 GB/s, whatever the number of arrays. An array reaches the ports of one of its regions, and the base design cuts it into 8.

- Four arrays merge the 8 regions into 4 and reach every port.
- Five cannot share 64 ports evenly. The regions stay at 8 and the arrays reach 5 of them: 62% of the bytes and of the bandwidth that four get.

The multipliers were never the problem. The wiring of the SRAM was.

## The option

```yaml
compute: {arrays: {count: 5, in_use: best}}          # off by default
```

The step is priced with every number of arrays from half to all in use, with one SRAM region an array (the ports that do not divide evenly stay idle), and once with all of them and the base regions. The fastest is kept, one number for the whole step. An idle array keeps its area, its leakage and the part of its clock that a gate cannot stop.

It charges nothing for: the longer wires past an idle array, and a layout with five regions, which nobody has drawn.

## The rule, tried

Four 128x64 arrays, one HBM stack (two for Qwen4-35B-A3B, whose lookup table needs them), 4 MiB of shared and 2 MiB of local SRAM; one change at a time; decode, 4,096 tokens. Tokens/s, with `in_use: best`; without it in brackets where it differs.

| Change | Qwen3-8B, 1 user | 16 users | Qwen4-35B-A3B, 1 user | 16 users |
|---|---:|---:|---:|---:|
| none | 55.57 | 328.52 | 124.42 | 361.01 |
| 5 arrays | 64.75 (63.61) | 375.84 (**274.50**) | 131.49 | 396.51 |
| 6 arrays | refused | refused | refused | refused |
| local SRAM 4 MiB | same | same | -0.0003% | -0.0002% |
| shared SRAM 8 MiB | -0.003% | -0.001% | -0.014% | -0.002% |
| twice the HBM stacks | same | same | same | -0.0001% |
| bus twice as wide | same | same | same | same |

**Seven of 20 runs are slower, by 0.014% at most.** Both causes are in the model on purpose:

- A larger SRAM is slower to reach. Every kernel's last access ends 1.1 ns later with 8 MiB of shared SRAM and 0.3 ns later with 4 MiB of local SRAM.
- With twice the stacks one kernel, the lookup of the per-layer embeddings, ends 35 ns later: 16 users' few rows fall differently on the channels.

Six arrays need 881 mm² (Qwen4-35B-A3B: 912) and the die has 840. An idle array still has to fit, so that is a refusal and not a slower chip.

Twice the memory or the bus gains nothing here: with 4 arrays the array time and local SRAM set the step.

```bash
python repro/more_is_never_slower.py --workers 8       # 20 minutes on 16 cores
python repro/more_is_never_slower.py --table
```

## Against the prediction

- Wrong: five arrays equal four "to the last digit". They are 6 to 17% faster, because one region an array gives back the ports.
- Not tested: six 64x64 arrays. The table above is for 128x64.
- Right: larger shared SRAM is slower to reach, under 1%.
- Wrong: "at most two cases break it". Seven do, all by less than 0.02%.

## Limits

- Two models, 1 and 16 users, one prompt length, decode. Prefill and training were not tried.
- The read-back wait of [sum_readback.md](sum_readback.md) is off here. It costs a 128-row chip more than any change in this table.
- One number of arrays serves the whole step. A chip built for several models has to settle on one.
