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

This part is a walkthrough of **VLSR**<d-footnote>Very-Large-Scale Roofline. The project was called Noble Woods until December 2026.</d-footnote>, an open simulator that computes the time and energy of a model on a chip. We will use it to answer the following **design problem**: the chip `nw45_vlsr_realistic` serves Qwen4-35B-A3B to $16$ users at $303$ tokens per second. Which single change improves it the most?

Every command below was run as written. The output has been shortened to fit, and the numbers are as printed. Some of them will change as the simulator is corrected. The steps will stay the same.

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
chip: nw45_vlsr_realistic
process: {node: nangate45}
compute:
  arrays:
    count: 8
    shape: derived
    weight_load: {rows_per_cycle: 8, mode: broadcast}
  vector: {lanes: 128, banks_per_array: 8}
memory:
  hbm: {generation: hbm4, stacks: 2, timing: ramulator}
floorplan: {controller_length_mm: 7.25, bus_clock_ratio: 2}
power: {clock_gating: arrays+vector, power_gating: race_to_idle}
accuracy: {corner: slow, sram_clock: array, weight_load: skewed, expert_weights: streamed, ...}
thermal: {mode: fixed, junction_c: 25}
```

Many of these values have appeared already. The length of $7.25$ mm is the wire from Part 1, and $8$ rows per cycle is the loading rate from the same part. In the full file, a value marked `derived` is computed by the tool. The arrays are derived to be $64 \times 64$.

The line `accuracy` holds the corrections from Part 3. Each of them can be removed, which returns the chip to the assumption that we made at first.

## Reading a report

The command `vlsr roofline` evaluates one step.

```bash
vlsr roofline examples/chips/qwen4_35b_a3b_config.json \
     examples/chips/nw45_vlsr_realistic.yaml --batch 16 --context 4096
```

```text
1 chip: 313.5 tok/s, 0.1802 J/token, 56.5 W
floor-limited by: local (25.341 ms)
time-bound by: compute:mxu (21.765 ms of the step's operations are bound there, 14 % ahead of the next)
step 51.031 ms, 2882.99 mJ

boundary                    GB/step   TB/s  pJ/bit  floor ms  busy ms  actual mJ  evidence
local                         8.614   0.34   0.220    25.341   25.341      15.91  characterized
sram                          0.500   0.68   0.406     0.736    0.736       1.63  characterized
logic_controller_to_bank     18.251   1.13   0.481    16.190   20.482      79.87  derived
memory_controller:hbm        18.251      -       -         -        -       5.48  derived
hbm_attachment               18.251   4.10   0.250     4.188    4.456      33.30  derived
hbm                          18.251   4.10   2.618     4.456    6.741     408.22  assumption

compute unit                  GFLOP TFLOP/s pJ/FLOP  floor ms  busy ms  actual mJ
mxu                         112.044  10.88   0.871    10.828   30.117     202.62  characterized
vpu                           2.017   0.34  17.589    11.076   11.076      35.48  derived

background: 41.2 W x 51.031 ms = 2100.49 mJ
```

Let us relate this to the earlier parts.

* The column `floor ms` is $T_b = V_b / BW_b$. Its largest entry gives the simple roofline, which the report calls `floor-limited by`. Here it is the SRAM beside the arrays, called `local`.
* The line `time-bound by` takes the maximum for each operation separately and groups the results. By this measure the step waits longest on the matrix arrays, called `mxu`, and almost as long on the SRAM. The two answers differ, as they often do on a balanced chip. The second one tells us what to change.
* The column `busy ms` includes the losses of each boundary. The arrays have a floor of $10.8$ ms but are busy for $30.1$ ms. Part 1 explains why: a block of weights that serves only one token still occupies the array for $8$ cycles.
* The last line is the energy that does not belong to any single operation. Of the $2{,}100$ mJ, $1{,}620$ mJ is standby and leakage and $480$ mJ is the clocks of the arrays and vector units.
* The column `evidence` states where each value came from. It describes the source and not the size of the error, for which we refer to the table in [Part 3](../system).

{% details Would more HBM bandwidth help this chip? %}

No. No operation of this step waits on HBM. Even if the memory were infinitely fast, every operation would still last as long as its slowest boundary, which is always another one. Two more stacks would also not fit, since their controllers need $42$ mm² of a die that is already full.

{% enddetails %}

## Changing the chip

The report names the arrays and the SRAM beside them. Part 1 derived what connects the two: arrays of $128$ rows read their partial sums half as often. Before running anything, we predict the result. The time that waits on the SRAM should halve:

$$51.03 - \frac{18.79}{2} = 41.6\ \text{ms}.$$

As Part 3 explains, this is an upper bound on the gain, because some of those operations will then wait on the arrays. Now we copy the chip file, set `count: 4` and `shape: [128, 64]`, let the loader write `rows_per_cycle: 16`, and run the same command.

```text
1 chip: 361.0 tok/s, 0.1671 J/token, 60.3 W
time-bound by: compute:mxu (27.795 ms of the step's operations are bound there, 62 % ahead of the next)
step 44.322 ms, 2673.58 mJ
```

The step takes $44.3$ ms, between the prediction and the original. (Both numbers come from the same rules, so their agreement tests our understanding and not the simulator. Part 3 has the tests against hardware.) The chip is $15\%$ faster and uses $7\%$ less energy per token, with the same number of multipliers. Most of the energy is saved simply because the step is shorter.

The figure compares this with two other changes.

{% include viz/whatif.html %}

The vector units perform only $2\%$ of the arithmetic, yet reducing them to one bank makes the chip much slower. Loading half as many rows per cycle costs $27\%$ of the speed, almost twice what the taller arrays gain.

## Changing the model

A bottleneck can also be removed by asking the chip to do less. The command below keeps the chip fixed and changes the number format of the model.

```bash
python -m vlsr.number_formats examples/chips/qwen4_35b_a3b_config.json \
       examples/chips/nw45_vlsr_realistic.yaml --batch 16
```

```text
INT8 weights and activations, as designed      313.5 tok/s, 180.2 mJ/token
INT8 sums at exact width: 21 bits, 27 in SRAM  322.1 tok/s, 173.8 mJ/token (+2.7 %, -3.6 %)
INT4 weights, widened by wiring                313.5 tok/s, 166.8 mJ/token (-0.0 %, -7.4 %)
```

The second row is the narrower partial sum from the exercise in Part 1. The third row stores each weight in $4$ bits. It halves the traffic from HBM and does not change the speed at all, because nothing was waiting for that traffic. It does save $7\%$ of the energy.

This result is worth remembering. On the first version of this chip, with its optimistic assumptions, the same change made the model $20\%$ faster, and we recommended it. The advice was wrong because the bottleneck was in the wrong place.

There is also a condition. Changing the number format may change the quality of the model, and we have not measured this for $4$-bit weights.

This gives the answer to our design problem. Make the arrays $128$ rows tall, and keep four copies of each partial sum in attention, as Part 1 explains. If the quality allows it, $4$-bit weights then save another $7\%$ of the energy. Before anyone builds it, an array of this height and its loader must be laid out, which we have not done.

Can we do better still on the same die? The file `nw45_vlsr2.yaml` is our best attempt. It has five of the tall arrays, almost as many vector units as before, and $2$ MiB of shared SRAM in place of $16$, because the other $14$ hardly helped. It also counts two costs that this chapter leaves out, the wait for partial sums and the refresh of the HBM. For $16$ users it gives $435$ tokens per second in place of $312$, and for $64$ users $557$ in place of $381$. For a single user it gains only a little, $126$ in place of $117$.

## Scaling to a rack

The module `arch_scale` divides a model over several chips. With `--strategy ep` it uses expert parallelism.

```bash
python -m vlsr.arch_scale examples/chips/qwen4_35b_a3b_config.json \
       examples/chips/nw45_vlsr_realistic.yaml --strategy ep --gpus 1,8,64 --latency gb200
```

```text
N=  1  step   51.03 ms
N=  8  step   38.52 ms  chip 38.31, network 0.21  efficiency 132%  0.711 J/token  lanes busy 0.05%
N= 64  step   38.73 ms  chip 38.27, network 0.46  efficiency 132%  0.647 J/token  lanes busy 0.06%
```

The last value of each row is the use $u$ of the links from Part 3. Adding `--port-fraction 0.125` raises it to $0.47\%$ and lowers the energy to $0.188$ J per token. The option `--latency a100` repeats the calculation with the slower network that we fitted ourselves.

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

{% details **Question 1 [one user]:** For one user, 6.29 ms of the 8.41 ms step wait on the matrix arrays, which spend it loading weights. Should we expect arrays of 128 rows to help? %}

Only a little. The taller arrays also need $8$ cycles to be refilled, so a block that serves one token still wastes seven of them. The simulation gives $124$ tokens per second in place of $119$.

{% enddetails %}

{% details **Question 2 [a second reason]:** After the arrays are changed to 128 rows, would halving the partial sums once more, with 256 rows, give another 15%? %}

No. Operations that wait on the SRAM now take only $6.9$ of the $45.8$ ms, so at most $3.4$ ms could be saved. In the simulation the chip becomes slower, at $235$ tokens per second, since a single array of $256 \times 128$ needs $16$ cycles to be refilled and leaves many cells empty at the edges of each matrix.

{% enddetails %}

{% details **Question 3 [comparing designs]:** We compare two array shapes on chips with the same HBM. How much does an error in the energy of HBM affect the comparison? %}

Very little. Both chips read the same bytes from the same stacks, so the error is added to both and cancels in the difference. It would not cancel if one of the chips had more stacks, or if we quoted the energy of a single chip.

{% enddetails %}

### That's all! To return to the introduction, click [here](..).
