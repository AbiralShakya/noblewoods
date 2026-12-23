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

We close by putting the derivations from Parts 1 through 3 to work in the VLSR command-line engine on a single design question. Our reference 45 nm accelerator (VLSR-45) serves Qwen4-35B-A3B to $16$ users ($4{,}096$ context) at $313.5\text{ tok/s}$ and $180.2\text{ mJ/token}$ inside an $840\text{ mm}^2$ die budget. Keeping the 45 nm process node and two HBM4 stacks fixed, which architectural changes produce the largest defensible gain, and how certain can we be that the gain is real?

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

HotSpot (the external thermal solver checked in [Part 3](../system)) is optional. Fixing the junction temperature at $25^\circ\text{C}$ with `thermal: {mode: fixed, junction_c: 25}` skips HotSpot's thermal-leakage loop and evaluates a full model in a few seconds. The baseline chip specification in `examples/chips/nw45_vlsr_realistic.yaml` declares the physical parameters derived in [Part 1](../chip).

```yaml
chip: nw45_vlsr_realistic
process: {node: nangate45}
compute:
  arrays:
    count: 8
    shape: derived
    weight_load: {rows_per_cycle: 8, mode: broadcast}
  vector: {lanes: 128, banks_per_array: 8}
  special_units: {sfu: measured}
memory:
  hbm: {generation: hbm4, stacks: 2, timing: ramulator}
floorplan: {controller_length_mm: 7.25, bus_clock_ratio: 2}
power: {clock_gating: arrays+vector, power_gating: race_to_idle}
accuracy:
  corner: slow
  sram_clock: array
  weight_load: skewed
  expert_weights: streamed
  array_drain: by_format
  array_glitches: spice
  bus_repeaters: coupled
  bus_cross_section: m8_m10
  package_wires: solved
  fused_stages: in_series
thermal: {mode: fixed, junction_c: 25}
```

The top sections describe the baseline hardware: `process` selects the 45 nm NanGate45 cell library; `compute` places $8$ systolic arrays (with `shape: derived` sizing them to $64 \times 64$ INT8 / $64 \times 32$ BF16 from the area budget), $128$ vector lanes across $8$ banks per array, and the gate-characterized special-function unit (`sfu: measured`); `memory` attaches two HBM4 stacks timed with Ramulator; `floorplan` fixes the $7.25\text{ mm}$ bus running at twice the array clock; and `power` enables clock gating on arrays and vectors plus race-to-idle power gating. The `accuracy` block then turns on the physical realism constraints from [Part 1](../chip) and [Part 3](../system): slow-corner timing (`corner: slow`), local SRAM clocked synchronously with the array (`sram_clock: array`), overriding the base `broadcast` loader with the collision-free skewed delay triangle (`weight_load: skewed`), streaming routed experts from HBM (`expert_weights: streamed`), format-dependent drain latency (`array_drain: by_format`), SPICE-extracted array switching (`array_glitches: spice`), coupled M8/M10 die-edge bus repeaters (`bus_repeaters: coupled`, `bus_cross_section: m8_m10`), extracted interposer wiring (`package_wires: solved`), and serial downstream vector stages in fused kernels (`fused_stages: in_series`).

Run `vlsr roofline` on the baseline chip and model.

```bash
vlsr roofline examples/chips/qwen4_35b_a3b_config.json \
     examples/chips/nw45_vlsr_realistic.yaml --batch 16 --context 4096
```

```text
1 chip: 313.5 tok/s, 0.1802 J/token, 56.5 W
floor-limited by: local (25.341 ms)
time-bound by: compute:mxu (21.765 ms, 14% ahead of next)
step 51.031 ms, 2882.99 mJ

boundary                GB/step TB/s pJ/b floor  busy   mJ   evidence
local                     8.614 0.34 0.22 25.34 25.34  15.9  characterized
sram                      0.500 0.68 0.41  0.74  0.74   1.6  characterized
logic_controller_to_bank 18.251 1.13 0.48 16.19 20.48  79.9  derived
memory_controller:hbm    18.251    -    -     -     -   5.5  derived
hbm_attachment           18.251 4.10 0.25  4.19  4.46  33.3  derived
hbm                      18.251 4.10 2.62  4.46  6.74 408.2  assumption

compute unit              GFLOP TOP/s pJ  floor  busy   mJ   evidence
mxu                     112.044 10.9 0.87 10.83 30.12 202.6  characterized
vpu                       2.017 0.34 17.6 11.08 11.08  35.5  derived

background: 41.2 W x 51.031 ms = 2100.49 mJ  (times in ms)
```

Each row maps to a physical boundary or compute block from [Part 1](../chip): `local` is the local SRAM beside the arrays, `sram` is the $16\text{ MiB}$ shared on-die SRAM, `logic_controller_to_bank` is the M8/M10 on-die bus, `hbm_attachment` is the silicon interposer, `mxu` is the matrix array block, and `vpu` is the vector unit. For each unit, `floor` is the idealized aggregate floor time $T_b$ (total bytes or operations divided by peak rate), whereas `busy` is the actual occupied time once stalls such as weight refills or DRAM row timing are included. The `evidence` column tracks provenance: `characterized` comes from SPICE, OpenRAM, or routed layout, `derived` comes from circuit and geometry equations, and `assumption` flags externally scaled parameters such as HBM4.

Reading the report from the bottom up immediately rules out off-chip memory as the throughput bottleneck. HBM is busy for only $6.74\text{ ms}$ inside a $51.03\text{ ms}$ step, so adding HBM stacks would not increase throughput (and extra stacks would not fit along the $29\text{ mm}$ die edge).

The bottleneck sits inside the die, and the header shows that the aggregate floor and the per-operation critical path point to different units. The largest whole-step floor is `local` SRAM ($25.34\text{ ms}$), whereas the largest per-operation time share belongs to `compute:mxu` ($21.77\text{ ms}$, with `local` $14\%$ behind at $18.79\text{ ms}$). Meanwhile, `mxu` busy time ($30.12\text{ ms}$) is nearly $3\times$ its FLOP floor ($10.83\text{ ms}$) because of single-token expert tile refills.

Energy tells a complementary story. Always-on background power, combining static power ($31.68\text{ W}$) and clocks ($9.40\text{ W}$), spends $2{,}100.5\text{ mJ}$ of the $2{,}883.0\text{ mJ}$ step ($73\%$). Because $P_{\text{bg}}$ is drawn continuously across the step, any architectural change that shortens `step` reduces energy directly by shrinking the window over which that $41.2\text{ W}$ is integrated.

## Testing edits before redesign

Before committing to a new floorplan, we can test the highest-leverage changes suggested by the baseline report and [Parts 1](../chip) through [3](../system).

To attack the local-SRAM floor without adding multipliers, reshape the arrays from eight $64 \times 64$ ($r = 8$) to four $128 \times 64$ ($r = 16$). Halving the $18.79\text{ ms}$ local-SRAM share sets an Amdahl upper bound of $51.03 - 9.40 = 41.6\text{ ms}$ ($385\text{ tok/s}$), though the next bottleneck (`mxu`) limits how close we get. Evaluating `nw45_vlsr_realistic_128.yaml` yields $44.32\text{ ms}$ ($361.0\text{ tok/s}$, $+15.1\%$) and $167.1\text{ mJ/token}$ ($-7.3\%$) with the exact same $32{,}768$ multipliers. To check whether that gain survives modeling uncertainty, run `vlsr compare` over $4{,}000$ correlated error draws (VLSR accepts packaged short names like `qwen4_35b_a3b` and `nw45_vlsr_realistic` in place of full file paths):

```bash
vlsr compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr_realistic_128 \
     --batch 1,16,64 --jobs 3
```

| Users | `64×64` | `128×64` | Gap | 90% interval | Order holds | Verdict |
| ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| 1 (tok/s) | 118.9 | 124.4 | $+4.6\%$ | $-6\%$ to $+16\%$ | 78% | tied |
| **16 (tok/s)** | **313.5** | **361.0** | **$+15.1\%$** | **$+3\%$ to $+25\%$** | **98%** | **clear** |
| **64 (tok/s)** | **382.6** | **462.2** | **$+20.8\%$** | **$+7\%$ to $+31\%$** | **100%** | **clear** |
| 16 (mJ/tok) | 180.2 | 167.1 | $-7.3\%$ | $-16\%$ to $+5\%$ | 84% | likely |

Following the correlated error model in [Part 3](../system), shared uncertainties (such as HBM4 timing and the common process corner) cancel across both chips, while independent errors are drawn only for the changed array block. `Order holds` reports the fraction of draws in which `128×64` beats `64×64`: $\ge 95\%$ is `clear`, $80\%$ to $95\%$ is `likely`, and below $80\%$ is `tied`. At $16$ and $64$ users, the throughput speedup clears modeling uncertainty cleanly.

Next, check narrower number formats using `vlsr.number_formats`. This tests both the exact accumulator widths derived in [Part 1](../chip) (21-bit mesh registers and 27-bit SRAM accumulators instead of 32-bit) and storing INT4 weights in HBM that are unpacked to INT8 in wiring before entering the array.

```bash
python -m vlsr.number_formats examples/chips/qwen4_35b_a3b_config.json \
       examples/chips/nw45_vlsr_realistic.yaml --batch 16
```

```text
INT8 weights and activations (baseline)  313.5 tok/s, 180.2 mJ/tok
INT8 exact sums (21b mesh, 27b SRAM)     322.1 tok/s, 173.8 mJ/tok (+2.7%, -3.6%)
INT4 weights, widened by wiring          313.5 tok/s, 166.8 mJ/tok (+0.0%, -7.4%)
```

Exact 21-bit and 27-bit accumulators gain $+2.7\%$ speed and $-3.6\%$ energy with bit-identical outputs. Storing INT4 weights widened in wiring adds $0.0\%$ speed (confirming that HBM is not the bottleneck) and saves $7.4\%$ energy ($166.8\text{ mJ/token}$), assuming model quality holds at 4 bits.

Finally, inspect the `sram` row of the baseline report. The $16\text{ MiB}$ shared SRAM moved only $0.500\text{ GB}$ in $0.736\text{ ms}$, yet it occupies $172\text{ mm}^2$, roughly a fifth of the die. Qwen4's recurrent state is $1\text{ GiB}$ at $16$ users and its weights stream once per step, so neither fits in $16\text{ MiB}$, whereas live inter-layer activations fit easily inside $2\text{ MiB}$. Shrinking shared SRAM from $16\text{ MiB}$ to $2\text{ MiB}$ costs $0.0\%$ throughput at $16$ users, lowers leakage by $2.8\%$, and frees $172\text{ mm}^2$ of silicon.

## The redesigned chip

Spending that reclaimed die area produces our redesigned chip, `examples/chips/nw45_vlsr2.yaml`. It fits five $128 \times 64$ arrays ($40{,}960$ INT8 multipliers at $r = 16$ rows/cycle), $60$ vector banks (preserving vector throughput for Gated DeltaNet), $2\text{ MiB}$ of shared SRAM, a $512\text{ KiB}$ HBM refresh buffer, and up to $8$ interleaved partial-sum accumulators per output block inside $823\text{ mm}^2$ of the $840\text{ mm}^2$ die budget.

<figure class="fig" data-fig="design-levers">
  <div class="fig-stage"></div>
  <figcaption>Comparing architectural changes on Qwen4-35B-A3B ($S = 4{,}096$) inside the same $840\text{ mm}^2$ die, including two negative ablations (halving weight-load rate or cutting vector banks to $1$ per array) and the redesigned 45 nm chip (VLSR-45 v2).</figcaption>
</figure>

On Qwen4-35B-A3B ($4{,}096$ context, $25^\circ\text{C}$), the redesigned chip (VLSR-45 v2) delivers $435.3\text{ tok/s}$ and $153.0\text{ mJ/token}$ at $16$ users ($+39\%$ throughput and $-15\%$ energy over the VLSR-45 baseline), $556.9\text{ tok/s}$ at $64$ users ($+46\%$), and $125.9\text{ tok/s}$ at $1$ user ($+6\%$). Even when we turn on every conservative sign-off circuit penalty from [Part 1](../chip) (deeper-pipelined arrays with dot-product tiles at the standard-cell library slow corner, widened 6T SRAM cells, a 32 nm SOI HBM PHY, and measured HBM standby power), it still reaches $396.6\text{ tok/s}$ and $183.5\text{ mJ/token}$ at $16$ users. That remains $29\%$ faster and $8\%$ lower energy than the VLSR-45 baseline evaluated under the same sign-off assumptions ($308.3\text{ tok/s}$, $199.2\text{ mJ/token}$).

{% exercise %}
Starting from the VLSR-45 baseline, adding a fifth $128 \times 64$ array and cutting shared SRAM to $2\text{ MiB}$ boosts Qwen4-35B-A3B throughput by $+39\%$ at $16$ users, yet only $+6\%$ at $1$ user. Using the per-operation breakdown from [Part 3](../system), explain why a $25\%$ increase in multipliers barely helps a single user.
{% solution %}
At $1$ user, the step is held back primarily by single-token weight-load refill stalls ($R / r = 8$ cycles per weight block) and small sequential hyper-connection and vector operations. Adding a fifth array increases parallel columns, which divides work cleanly only when an operation has enough independent output blocks or tokens to keep all five arrays occupied. At $B = 16$ users, both dense projections and batched experts saturate all five arrays while the taller $128$-row columns cut SRAM traffic in half. At $B = 1$, per-tile refill latency and sequential vector work leave the extra multipliers mostly idle.
{% endexercise %}

## Racks, training, and custom specs

The same model and chip files extend directly to multi-chip racks, eager GPU training steps, and interactive exploration. Passing `--chips 64 --ep 64` evaluates the $64$-chip expert-parallel rack from [Part 3](../system) ($1{,}024$ total users, or $16$ per chip), `--mode train --optimizer muon` runs the eager A100 training model with $5$-iteration Muon, and `vlsr ui` launches a local browser workbench for inspecting per-operation rooflines and chip edits visually.

```bash
# 64-chip expert-parallel rack with 1/8 port sizing
vlsr roofline examples/chips/qwen4_35b_a3b_config.json \
     examples/chips/nw45_vlsr2.yaml \
     --batch 1024 --context 4096 --chips 64 --ep 64

# Eager training step with 5-iteration Muon on an A100
vlsr roofline qwen3_0.6b a100 --mode train --optimizer muon \
     --batch 1 --context 4096

# Launch the interactive browser workbench
vlsr ui
```

To evaluate a custom model or chip, pass any Hugging Face `config.json` alongside a YAML chip file declaring `process`, `compute`, `memory`, `floorplan`, `power`, `accuracy`, and `thermal` (copying `examples/chips/nw45_vlsr2.yaml` as a starting template). Whenever you compare two candidate designs, use `vlsr compare` rather than comparing two point estimates. Shared modeling errors cancel across both chips, and independent circuit uncertainties show whether the speedup is real.

[Return to Part 0 (Introduction) &rarr;](..)
