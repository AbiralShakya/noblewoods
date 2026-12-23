---
layout: distill
title: "Answering a Design Question with VLSR"
description: "VLSR carries out the calculations of the first three parts for any model and any chip that can be described. In this part we use it to decide how a chip should be improved, from installation to a recommendation."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false

section_number: 4

previous_section_url: ../system
previous_section_name: "Part 3: The System"

next_section_url: ".."
next_section_name: "Part 0: Introduction"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba

toc:
  - name: The simulator
  - name: Installation
  - name: Describing a chip
  - name: Reading a report
  - name: Changing the chip
  - name: Changing the model
  - name: Scaling to a rack
  - name: Predicting a training step
  - name: Your own model and chip
  - name: A few problems to work
---

This part is a walkthrough of **VLSR**<d-footnote>Very-Large-Scale Roofline. The project was called Noble Woods until December 2026.</d-footnote>, an open simulator that computes the time and energy of a model on a chip. We will use it to answer the following **design problem**: the chip `nw45_vlsr` serves Qwen4-35B-A3B to $16$ users at $624$ tokens per second. Which single change improves it the most?

Every command below was run as written. The output has been shortened to fit, and the numbers are as printed. They contain the error in weight loading that is described at the end of [Part 1](../chip), and will be replaced when it is corrected. The steps will stay the same.

## The simulator

VLSR takes two inputs, a model configuration in the format of Hugging Face and a short file that describes a chip.

{% include viz/flow.html %}

The configuration is expanded into a list of operations with their shapes. The chip is built from circuits that we have laid out and simulated, from published figures, or from values given by the user. A mapper called AccelForge<d-cite key="accelforge"></d-cite> then decides how each matrix product is divided over the arrays. Finally, every operation is assigned the time of its slowest boundary and the energy of all of them, exactly as in [Part 3](../system).

One step remains. A warmer chip leaks more current, and more leakage makes the chip warmer. VLSR can repeat the calculation until the temperature stops changing. In this walkthrough we fix the temperature at 25 °C, which reduces the time of a run from more than ten minutes to less than one.

## Installation

```bash
git clone https://github.com/AbiralShakya/noblewoods && cd noblewoods
pip install -e ".[ui]"
vlsr doctor
```

The last command checks the installation.

```text
Python            ok        3.14.5 (CPython)
Core evaluator    ok        vlsr source checkout, numpy 2.5.5
Packaged data     ok        20 of 20 chip specs compile
HotSpot           optional  not installed
AccelForge        ok        1.0.567
Web interface     ok        vlsr ui available
Core evaluator ready.
```

HotSpot is the temperature solver, which we do not need here.

## Describing a chip

The lines of the chip file that matter for our problem are shown below.

```yaml
chip: nw45_vlsr_fast
process: {node: nangate45}
compute:
  arrays:
    count: 8
    weight_load: {rows_per_cycle: 32, mode: broadcast}
  vector: {lanes: 128, banks_per_array: 8}
memory:
  hbm: {generation: hbm4, stacks: 2}
floorplan: {controller_length_mm: 7.25, bus_clock_ratio: 2}
power: {clock_gating: arrays+vector, power_gating: race_to_idle}
thermal: {mode: fixed, junction_c: 25}
```

Many of these values have appeared already. The length of $7.25$ mm is the wire from Part 1, and $32$ rows per cycle is the loading rate from the same part. In the full file, a value marked `derived` is computed by the tool.

## Reading a report

The command `vlsr roofline` evaluates one step.

```bash
vlsr roofline examples/chips/qwen4_35b_a3b_config.json \
     repro/inputs/nw45_vlsr_fast.yaml --batch 16 --context 4096
```

```text
1 chip: 624.0 tok/s, 0.1231 J/token, 76.8 W
floor-limited by: local (8.412 ms)
time-bound by: hbm (8.709 ms of the step's operations are bound there, 7 % ahead of the next)
step 25.639 ms, 1969.45 mJ

boundary                    GB/step   TB/s  pJ/bit  floor ms  busy ms  actual mJ  evidence
local                         8.614   1.02   0.220     8.412    8.412      15.91  characterized
sram                          0.500   2.05   0.406     0.244    0.244       1.63  characterized
logic_controller_to_bank     18.251   4.08   0.460     4.471    5.657      76.30  measured-validated
memory_controller:hbm        18.251      -       -         -        -     176.59  derived
hbm_attachment               18.251   4.10   0.250     4.188    4.456      33.30  measured-validated
hbm                          18.251   4.10   2.618     4.456   10.723     472.71  published

compute unit                  GFLOP TFLOP/s pJ/FLOP  floor ms  busy ms  actual mJ
mxu                         112.044  20.88   0.575     5.640    8.279      97.98  characterized
vpu                           2.017   0.65  17.589     5.769    5.769      35.48  derived

background: 41.3 W x 25.639 ms = 1059.55 mJ
```

Let us relate this to the earlier parts.

* The column `floor ms` is $T_b = V_b / BW_b$. Its largest entry gives the simple roofline, which the report calls `floor-limited by`. Here it is the SRAM beside the arrays, called `local`.
* The line `time-bound by` takes the maximum for each operation separately and groups the results. By this measure the step waits longest on HBM. The two answers differ, as they often do on a balanced chip. The second one tells us what to change.
* The column `busy ms` includes the losses of each boundary. HBM has a floor of $4.46$ ms but is busy for $10.72$ ms, since the expert reads are short.
* The last line is the energy that does not belong to any single operation. Of the $1{,}060$ mJ, $782$ mJ is standby and leakage and $277$ mJ is the clocks of the arrays and vector units.
* The column `evidence` states where each value came from. It describes the source and not the size of the error, for which we refer to the table in [Part 3](../system).

{% details Which boundary will limit the step if HBM is made faster? %}

HBM is only $7\%$ ahead of the next boundary. The operations that wait on the local SRAM take $8.11$ ms, and making HBM faster does not change them, so the SRAM should come next.

{% enddetails %}

## Changing the chip

The report suggests adding HBM. Before running anything, we predict the result. As in Part 3, doubling the number of stacks should halve the time that waits on HBM:

$$25.64 - \frac{8.71}{2} = 21.28\ \text{ms}.$$

Now we copy the chip file, set `stacks: 4`, and run the same command.

```text
1 chip: 751.6 tok/s, 0.15 J/token, 112.7 W
time-bound by: local (8.112 ms of the step's operations are bound there, 33 % ahead of the next)
step 21.289 ms, 2399.58 mJ
```

The step takes $21.29$ ms, as predicted, and the limit has moved to the SRAM. However, notice the energy. It has increased from $0.123$ to $0.150$ J per token, although exactly the same bits were moved. The two new stacks and their controllers draw about $26$ W whether or not they are being read, and the step has not become short enough to make up for it.

The figure compares this with two other changes of a single line.

{% include viz/whatif.html %}

The vector units perform only $2\%$ of the arithmetic, yet reducing them to one bank lowers the speed by $62\%$ with $16$ users.

## Changing the model

A bottleneck can also be removed by asking the chip to do less. The command below keeps the chip fixed and changes the number format of the model.

```bash
python -m vlsr.number_formats examples/chips/qwen4_35b_a3b_config.json \
       repro/inputs/nw45_vlsr_fast.yaml --batch 16
```

```text
INT8 weights and activations, as designed      624.0 tok/s, 123.1 mJ/token
INT8 sums at exact width: 21 bits, 27 in SRAM  636.8 tok/s, 119.3 mJ/token (+2.0 %, -3.1 %)
INT4 weights, widened by wiring                750.8 tok/s,  94.5 mJ/token (+20.3 %, -23.2 %)
```

The second row is the narrower partial sum from the exercise in Part 1. The third row stores each weight in $4$ bits. It is as fast as four stacks of HBM, but it reduces the energy per token by $23\%$ where the extra memory increased it by $22\%$.<d-footnote>This requires the 4-bit weights to be converted to 8 bits by fixed wiring. If the vector units perform the conversion instead, the chip becomes about six times slower.</d-footnote>

There is one condition. Changing the number format may change the quality of the model, and we have not measured this for $4$-bit weights. This gives the answer to our design problem: first test the quality of the model with $4$-bit weights. If it is acceptable, use them. Otherwise, add memory only if speed is worth more than energy.

## Scaling to a rack

The module `arch_scale` divides a model over several chips. With `--strategy ep` it uses expert parallelism.

```bash
python -m vlsr.arch_scale examples/chips/qwen4_35b_a3b_config.json \
       repro/inputs/nw45_vlsr_fast.yaml --strategy ep --gpus 1,8,64 --latency gb200
```

```text
N=  1  step   25.64 ms
N=  8  step   19.20 ms  chip 18.99, network 0.21  efficiency 134%  0.376 J/token  lanes busy 0.11%
N= 64  step   17.10 ms  chip 16.64, network 0.46  efficiency 150%  0.305 J/token  lanes busy 0.13%
```

The last value of each row is the use $u$ of the links from Part 3. Adding `--port-fraction 0.125` raises it to $1.06\%$ and lowers the energy to $0.103$ J per token. The option `--latency a100` repeats the calculation with the slower network that we fitted ourselves.

## Predicting a training step

The script below lists every kernel that PyTorch launches in a training step, and predicts its time on an A100.

```bash
python repro/eager_step.py data/models/llama3_2_1b --context 4096 --optimizer muon
```

```text
train_fwd  eager        77.31 ms      46.08 ms products and attention      797 kernels
train_bwd  eager       157.98 ms     100.25 ms products and attention     1497 kernels
optimizer  eager       238.88 ms     197.63 ms products and attention     2610 kernels
whole step compiled 382.2 ms, eager 474.2 ms
```

These are the predictions of the blind test in Part 3, for which we measured $81.2$, $159.7$ and $275.6$ ms.

## Your own model and chip

To evaluate another model, download its `config.json` and pass its path to `vlsr roofline`. The weights are not needed. If the model contains a layer that VLSR does not support, the tool stops and names it.

To describe another chip, copy the most similar file in `examples/chips` and change one line at a time. The files `a100_class.yaml` and `b300_class.yaml` describe GPUs. The files that begin with `nw45`, `nw7`, `nw5` and `nw3` describe our own designs.<d-footnote>The designs at 5 and 3 nm use scaling rules that have not been compared with data from a foundry.</d-footnote>

The same reports are available in a browser with `vlsr ui`, to a coding agent with `vlsr mcp`, and to other programs with the option `--json`.

## A few problems to work

{% details **Question 1 [one user]:** For one user, 0.686 ms of the 3.016 ms step wait on HBM. Predict the speed with four stacks. %}

The step becomes $3.016 - 0.686/2 = 2.673$ ms, or $374$ tokens per second. The simulation gives $373.8$.

{% enddetails %}

{% details **Question 2 [both changes]:** Would adding two stacks to the chip with 4-bit weights give another 20%? %}

No. With $4$-bit weights the time that waits on HBM has already been roughly halved, so there is less of it left to remove. The step now waits longest on the local SRAM, which neither change makes faster.

{% enddetails %}

{% details **Question 3 [comparing designs]:** We compare two array shapes on chips with the same HBM. How much does an error in the energy of HBM affect the comparison? %}

Very little. Both chips read the same bytes from the same stacks, so the error is added to both and cancels in the difference. It would not cancel if one of the chips had more stacks, or if we quoted the energy of a single chip.

{% enddetails %}

### That's all! To return to the introduction, click [here](..).
