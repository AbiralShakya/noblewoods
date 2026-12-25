---
layout: distill
title: "Using VLSR"
description: "An end-to-end walkthrough using vlsr roofline and vlsr compare to diagnose the 45 nm VLSR baseline, reclaim unused shared SRAM, and evaluate a redesigned 45 nm chip."
date: 2026-12-23
future: true
htmlwidgets: true
hidden: false
permalink: /vlsr/

section_number: 4

previous_section_url: ../system
previous_section_name: "The System"

next_section_url: ".."
next_section_name: "Introduction"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    url: "https://github.com/AbiralShakya"
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba
    affiliations:
      name: Princeton University

toc:
  - name: Baseline diagnosis
  - name: Testing edits before redesign
  - name: The redesigned chip
  - name: Racks, training, and custom specs
---

We close by putting the derivations from Parts 1 through 3 to work in the VLSR command-line engine on a single design question. Our reference 45 nm accelerator (VLSR-45) serves Qwen4-35B-A3B to $16$ users ($4{,}096$ context) at $305.6\text{ tok/s}$ and $186.8\text{ mJ/token}$ inside an $840\text{ mm}^2$ die budget.<d-footnote>These are runs of the engine as updated on December 23, 2026. Parts 1 and 3 quote runs from before that update, when the same chip gave $313.5\text{ tok/s}$ and $180.2\text{ mJ/token}$.</d-footnote> Keeping the 45 nm process node and two HBM4 stacks fixed, which architectural changes produce the largest defensible gain, and how certain can we be that the gain is real?

## Baseline diagnosis

Install VLSR from [the GitHub repository](https://github.com/AbiralShakya/noblewoods) and run `vlsr doctor` to verify the core evaluator and optional backends.

```bash
git clone https://github.com/AbiralShakya/noblewoods && cd noblewoods
pip install -e ".[ui,mapping]"
vlsr doctor
```

```text
Python            ok        3.14.5 (CPython)
Core evaluator    ok        vlsr source checkout, numpy 2.5.5
Packaged data     ok        20 of 20 chip specs compile
HotSpot           optional  not installed
AccelForge        ok        1.0.567
Web interface     ok        vlsr ui available
Core evaluator ready.
```

HotSpot, the external thermal solver checked in [Part 3](../system), is optional. Fixing the junction temperature at $25^\circ\text{C}$ with `thermal: {mode: fixed, junction_c: 25}` skips HotSpot's thermal-leakage loop and evaluates a full model in a few seconds. The baseline chip specification in `examples/chips/nw45_vlsr_realistic.yaml` declares the physical parameters derived in [Part 1](../chip).

```yaml
chip: nw45_vlsr_realistic
base: design:interposer_25d
process: {node: nangate45}
die: {area_mm2: derived, clock_ghz: derived}
compute:
  arrays:
    count: 8
    sums_per_block: best
    shape: derived
    format: derived
    weight_load: {rows_per_cycle: 8, mode: broadcast}
    bus_bytes_per_cycle: 16384
    fold: pipelined
    accumulator: hand
  vector: {lanes: 128, banks_per_array: 8}
  special_units: {sfu: measured}
memory:
  sram: derived
  hbm: {generation: hbm4, stacks: 2, column_spacing: jedec_hbm3, controller_slice: 2x_burst, timing: ramulator}
floorplan: {controller_length_mm: 7.25, bus_clock_ratio: 2}
package: {kind: interposer_25d, dies: 1, die_to_die: none}
system: {chips: 1}
choices: {weight_prefetch: auto, sampling: greedy, attention_folds: overlapped}
power: {clock_gating: arrays+vector, power_gating: race_to_idle}
accuracy: corrected
thermal: {mode: fixed, junction_c: 25}
```

The top sections describe the baseline hardware: the 45 nm NanGate45 cell library, $8$ systolic arrays sized from the die budget to $64 \times 64$ INT8 ($64 \times 32$ BF16), $128$ vector lanes across $8$ banks per array, and a gate-characterized special-function unit. Below `compute`, the spec adds two Ramulator-timed HBM4 stacks, a $7.25\text{ mm}$ on-die bus running at twice the array clock, clock gating on the arrays and vector lanes, and race-to-idle power gating (shutting down blocks as soon as they finish).

Setting `accuracy: corrected` replaces an idealized roofline with all $14$ physical penalties at 45 nm derived in [Part 1](../chip) and [Part 3](../system): slow-corner timing, array-clocked local SRAM with drawn bitlines, collision-free skewed weight loading (overriding the base `broadcast` setting), streamed MoE experts with HBM refresh gaps and per-activation controller energy, format-dependent drain latency, partial-sum readback waits, SPICE-extracted switching glitches inside the arrays, coupled M8/M10 bus repeaters and solved interposer wires, and serialized vector stages inside fused kernels.

Run `vlsr roofline` on the baseline chip and model.

```bash
vlsr roofline examples/chips/qwen4_35b_a3b_config.json \
     examples/chips/nw45_vlsr_realistic.yaml --batch 16 --context 4096
```

```text
1 chip: 305.6 tok/s, 0.1868 J/token, 57.1 W
floor-limited by: local (25.356 ms)
time-bound by: compute:mxu (23.083 ms, 19% ahead of next)
step 52.349 ms, 2989.11 mJ

boundary                GB/step TB/s pJ/b floor  busy   mJ   evidence
local                     8.619 0.34 0.36 25.36 25.36  25.8  characterized
sram                      0.495 0.68 0.55  0.73  0.73   2.2  characterized
logic_controller_to_bank 18.248 1.13 0.48 16.19 20.48  79.9  derived
memory_controller:hbm    18.248    -    -     -     -   5.5  derived
hbm_attachment           18.248 4.10 0.25  4.19  4.46  33.3  derived
hbm                      18.248 4.10 3.20  4.46  6.74 492.4  assumption

compute unit              GFLOP TOP/s pJ  floor  busy   mJ   evidence
mxu                     112.044 10.9 0.87 10.83 30.33 202.6  characterized
vpu                       2.017 0.34 17.6 11.08 11.08  35.5  derived

background: 40.3 W x 52.349 ms = 2112.00 mJ  (times in ms)
```

Each row maps to a physical boundary or compute block from [Part 1](../chip): `local` is the local SRAM beside the arrays, `sram` is the $16\text{ MiB}$ shared on-die SRAM, `logic_controller_to_bank` is the M8/M10 on-die bus, `memory_controller:hbm` is the die-edge HBM controller energy, `hbm_attachment` is the silicon interposer, `mxu` is the matrix array block, and `vpu` is the vector unit.

For each unit, `floor` is the best-case time $T_b$ if it ran at peak rate with zero stalls (total bytes or operations divided by peak rate), whereas `busy` adds real stalls such as weight refills and DRAM row timing. The `evidence` column tracks where each number comes from: `characterized` from SPICE, OpenRAM, or routed layout; `derived` from circuit and geometry equations; and `assumption` for externally scaled parameters such as HBM4.

Starting with the off-chip rows immediately rules out HBM as the throughput bottleneck. HBM is busy for only $6.74\text{ ms}$ inside a $52.35\text{ ms}$ step, so adding HBM stacks would not increase throughput (and extra stacks would not fit along the $29\text{ mm}$ die edge).

The bottleneck sits inside the die, and the header shows that whole-step totals and per-operation bottlenecks point to different units. Summing across the whole step gives `local` SRAM the largest aggregate floor ($25.36\text{ ms}$). Summing whichever unit is slowest on each individual operation instead gives `compute:mxu` the largest critical-path share ($23.08\text{ ms}$), with `local` $19\%$ behind at $18.79\text{ ms}$ (the rest of its $25.36\text{ ms}$ overlaps with operations bound by the arrays or bus). Meanwhile, `mxu` busy time ($30.33\text{ ms}$) is nearly $3\times$ its FLOP floor ($10.83\text{ ms}$) because of single-token expert tile refills.

Always-on background power—mostly static leakage and standby ($31.09\text{ W}$) plus clocks ($9.23\text{ W}$)—spends $2{,}112.0\text{ mJ}$ of the $2{,}989.1\text{ mJ}$ step ($71\%$). Because that $40.3\text{ W}$ ($P_{\text{bg}}$) runs continuously throughout the step, any architectural change that shortens `step` cuts energy directly by giving background power less time to burn.

## Testing edits before redesign

Before committing to a new floorplan, we can test the highest-leverage changes suggested by the baseline report and [Parts 1](../chip) through [3](../system).

To attack the local-SRAM bottleneck without adding multipliers, reshape the arrays from eight $64 \times 64$ ($r = 8$ rows/cycle) to four $128 \times 64$ ($r = 16$). Each $128$-row column accumulates twice as many products before writing partial sums back to local SRAM, cutting local-SRAM traffic in half while keeping weight-refill latency unchanged ($128 / 16 = 8$ cycles). Halving the $18.79\text{ ms}$ local-SRAM share sets an Amdahl upper bound of $52.35 - 9.40 = 42.95\text{ ms}$ ($373\text{ tok/s}$), though the next bottleneck (`mxu`) limits how close we get. Evaluating `nw45_vlsr_realistic_128.yaml` yields $45.56\text{ ms}$ ($351.2\text{ tok/s}$, $+14.9\%$) and $173.5\text{ mJ/token}$ ($-7.1\%$) with the exact same $32{,}768$ multipliers. To check whether that gain survives modeling uncertainty, run `vlsr compare` over $4{,}000$ correlated error draws, using VLSR's packaged short names in place of full file paths:

```bash
vlsr compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr_realistic_128 \
     --batch 1,16,64 --jobs 3
```

| Users | `64×64` | `128×64` | Gap | 90% interval | Order holds | Verdict |
| ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| 1 (tok/s) | 113.7 | 113.5 | $-0.2\%$ | $-10\%$ to $+11\%$ | 49% | tied |
| **16 (tok/s)** | **305.6** | **351.2** | **$+14.9\%$** | **$+3\%$ to $+25\%$** | **98%** | **clear** |
| **64 (tok/s)** | **374.9** | **453.9** | **$+21.1\%$** | **$+7\%$ to $+31\%$** | **100%** | **clear** |
| 16 (mJ/tok) | 186.8 | 173.5 | $-7.1\%$ | $-16\%$ to $+4\%$ | 85% | likely |

Following the correlated error model in [Part 3](../system), shared uncertainties (such as HBM4 timing and the common process corner) cancel across both chips, while independent errors are drawn only for the changed array block. `Order holds` reports the fraction of draws in which `128×64` beats `64×64`: $\ge 95\%$ is `clear`, $80\%$ to $95\%$ is `likely`, and below $80\%$ is `tied`. At $16$ and $64$ users, the throughput speedup clears modeling uncertainty cleanly. At $1$ user the two chips are the same speed.

Next, check narrower number formats using `vlsr.number_formats`. This tests the exact 21-bit mesh and 27-bit SRAM accumulators derived in [Part 1](../chip), as well as storing INT4 weights in HBM and widening them to INT8 in wiring before they enter the array.

```bash
python -m vlsr.number_formats examples/chips/qwen4_35b_a3b_config.json \
       examples/chips/nw45_vlsr_realistic.yaml --batch 16
```

```text
INT8 weights and activations (baseline)  305.6 tok/s, 186.8 mJ/tok
INT8 exact sums (21b mesh, 27b SRAM)     314.5 tok/s, 180.0 mJ/tok (+2.9%, -3.6%)
INT4 weights, widened by wiring          312.4 tok/s, 169.2 mJ/tok (+2.2%, -9.4%)
```

Exact 21-bit and 27-bit accumulators gain $+2.9\%$ speed and $-3.6\%$ energy with bit-identical outputs. Storing INT4 weights widened in wiring adds only $2.2\%$ speed, since HBM is busy for just $6.74\text{ ms}$ of the step, and saves $9.4\%$ energy ($169.2\text{ mJ/token}$), assuming model quality holds at 4 bits.

Finally, inspect the `sram` row of the baseline report. The $16\text{ MiB}$ shared SRAM moved only $0.495\text{ GB}$ in $0.728\text{ ms}$, yet $14\text{ MiB}$ of it sits unused and consumes $172\text{ mm}^2$, roughly a fifth of the die. Qwen4's recurrent state is $1\text{ GiB}$ at $16$ users and its weights stream once per step, so neither fits in $16\text{ MiB}$, whereas live inter-layer activations fit easily inside $2\text{ MiB}$. Shrinking shared SRAM from $16\text{ MiB}$ to $2\text{ MiB}$ costs $0.0\%$ throughput at $16$ users, cuts token energy by $1.9\%$ from lower leakage, and frees that $172\text{ mm}^2$ of silicon.

## The redesigned chip

Spending that reclaimed die area produces our redesigned chip, `examples/chips/nw45_vlsr2.yaml`. Inside $823\text{ mm}^2$ of the $840\text{ mm}^2$ budget, it fits five $128 \times 64$ arrays ($40{,}960$ INT8 multipliers—$25\%$ more than baseline—at $r = 16$ rows/cycle), $60$ vector banks (preserving vector throughput for Gated DeltaNet), $2\text{ MiB}$ of shared SRAM, a $512\text{ KiB}$ buffer to hide HBM refresh pauses, and up to $8$ interleaved partial-sum accumulators per output block to keep the taller arrays fed without stalling.

<figure class="fig" data-fig="design-levers">
  <div class="fig-stage"></div>
  <figcaption>Comparing architectural changes on Qwen4-35B-A3B ($S = 4{,}096$) inside the same $840\text{ mm}^2$ die, including two negative ablations (halving weight-load rate or cutting vector banks to $1$ per array) and the redesigned 45 nm chip (VLSR-45 v2).</figcaption>
</figure>

On Qwen4-35B-A3B ($4{,}096$ context, $25^\circ\text{C}$), the redesigned chip (VLSR-45 v2) delivers $435.3\text{ tok/s}$ and $157.9\text{ mJ/token}$ at $16$ users ($+42\%$ throughput and $-15\%$ energy over the VLSR-45 baseline), $556.9\text{ tok/s}$ at $64$ users ($+49\%$), and $125.9\text{ tok/s}$ at $1$ user ($+11\%$). Even when we turn on the full sign-off corner from [Part 1](../chip),<d-footnote>Combining deeper-pipelined arrays with dot-product tiles at the standard-cell library slow corner, widened 6T SRAM cells, a 32 nm SOI HBM PHY, and measured HBM standby power. Both sign-off runs in this paragraph predate the December 23 engine update, so compare them with each other and not with the numbers above.</d-footnote> it still reaches $396.6\text{ tok/s}$ and $183.5\text{ mJ/token}$ at $16$ users. That remains $29\%$ faster and $8\%$ lower energy than the VLSR-45 baseline evaluated under the same sign-off assumptions ($308.3\text{ tok/s}$, $199.2\text{ mJ/token}$).

{% exercise %}
Starting from the VLSR-45 baseline, moving to five $128 \times 64$ arrays and cutting shared SRAM to $2\text{ MiB}$ boosts Qwen4-35B-A3B throughput by $+42\%$ at $16$ users, yet only $+11\%$ at $1$ user. Using the per-operation breakdown from [Part 3](../system), explain why a $25\%$ increase in multipliers helps a single user so much less.
{% solution %}
At $1$ user, the step is held back primarily by single-token weight-load refill stalls ($R / r = 8$ cycles per weight block) and small sequential hyper-connection and vector operations. Adding a fifth array increases parallel columns, which divides work cleanly only when an operation has enough independent output blocks or tokens to keep all five arrays occupied. At $B = 16$ users, both dense projections and batched experts saturate all five arrays while the taller $128$-row columns cut SRAM traffic in half. At $B = 1$, per-tile refill latency and sequential vector work leave the extra multipliers mostly idle.
{% endexercise %}

## Racks, training, and custom specs

The same model and chip files extend directly to multi-chip racks, eager GPU training steps, and interactive exploration. Passing `--chips 64 --strategy ep` evaluates a $64$-chip expert-parallel rack, with `--batch` counting users per chip ($16$ here, or $1{,}024$ in total). `repro/eager_step.py` runs the eager A100 training model with $5$-iteration Muon, and `vlsr ui` launches a local browser workbench for inspecting per-operation rooflines and chip edits visually.

```bash
# 64-chip expert-parallel rack (16 users per chip)
vlsr roofline examples/chips/qwen4_35b_a3b_config.json \
     examples/chips/nw45_vlsr2.yaml \
     --batch 16 --context 4096 --chips 64 --strategy ep

# Eager training step with 5-iteration Muon on an A100
python repro/eager_step.py data/models/qwen3_0p6b \
     --batch 1 --context 1024 --optimizer muon

# Launch the interactive browser workbench
vlsr ui
```

To evaluate a custom model or chip, start from `examples/chips/nw45_vlsr2.yaml` as a template and pass any Hugging Face `config.json` alongside a YAML chip file declaring `process`, `compute`, `memory`, `floorplan`, `power`, `accuracy`, and `thermal`. Whenever you compare two candidate designs, use `vlsr compare` rather than comparing two point estimates. Shared modeling errors cancel across both chips, and independent circuit uncertainties show whether the speedup is real.

[Return to Part 0 (Introduction) &rarr;](..)
