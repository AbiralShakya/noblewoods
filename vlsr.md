---
layout: distill
title: "Putting It Together"
description: "An end-to-end case study profiling the 45 nm VLSR-45 baseline, testing architectural levers under paired uncertainty, and redesigning the chip within a fixed 840 mm² die budget."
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
  - name: Profiling the baseline
  - name: Testing design levers
  - name: The redesigned chip
  - name: Exploring further
---

We close by applying the circuit models, workload derivations, and per-operation scheduling equations to a single capstone design question. Our reference 45 nm accelerator (VLSR-45) serves Qwen4-35B-A3B to $16$ users ($4{,}096$ context) at $305.6\text{ tok/s}$ and $186.8\text{ mJ/token}$ inside an $840\text{ mm}^2$ die budget. Keeping the 45 nm process node and two HBM4 stacks fixed, which architectural changes produce the largest defensible gain, and how certain can we be that it is real?

VLSR packages these physical equations into a profiling and design-space workbench. To isolate architectural tradeoffs from package cooling loops, we evaluate the baseline at a fixed $25^\circ\text{C}$ junction temperature. AccelForge maps the plain matrix products, and VLSR's own analytical mapper plans the rest.<d-footnote>The split depends on the model. At $16$ users on the baseline chip, AccelForge plans $99\%$ of Qwen3-8B's operation time but only $27\%$ of Qwen4-35B-A3B's, because it declines expert products, attention joined with its softmax, and work on the vector lanes. The mapper is part of the result. Used for everything, the analytical mapper gives the baseline $300.5\text{ tok/s}$ in place of $305.6$ at $16$ users, and the redesigned chip $430.8$ in place of $435.3$. At $1$ user the redesign gains $21\%$ with it, in place of $11\%$.</d-footnote> Built in the 45 nm NanGate45 standard-cell library, VLSR-45 packs $8$ systolic arrays sized to $64 \times 64$ INT8 ($64 \times 32$ BF16, loading $r = 8$ rows per cycle), $128$ vector lanes across $8$ banks per array, a gate-characterized special-function unit, $16\text{ MiB}$ of shared on-die SRAM, a $7.25\text{ mm}$ on-die bus clocked at twice the array frequency, and two Ramulator-timed HBM4 stacks on a silicon interposer. Clock gating covers the arrays and vector lanes, and race-to-idle power gating shuts down blocks as soon as they finish. All $14$ physical 45 nm penalties are enabled: slow-corner timing, array-clocked local SRAM with drawn bitlines, collision-free skewed weight loading, streamed MoE experts with HBM refresh gaps and per-activation controller energy, format-dependent drain latency, partial-sum readback waits, SPICE-extracted switching glitches inside the arrays, coupled M8/M10 bus repeaters and solved interposer wires, and serialized vector stages inside fused kernels.

## Profiling the baseline

Evaluating Qwen4-35B-A3B at $16$ users and $4{,}096$ context gives a $52.35\text{ ms}$ decode step delivering $305.6\text{ tok/s}$ at $57.1\text{ W}$, spending $2{,}989.1\text{ mJ}$ per step ($186.8\text{ mJ/token}$). Of that total, $40.3\text{ W} \times 52.35\text{ ms} = 2{,}112.0\text{ mJ}$ goes to always-on background power. The table below breaks down the remaining dynamic work across every memory boundary and compute unit on the chip.

| Unit | Work | Peak rate | Floor (ms) | Busy (ms) | Energy (mJ) | Provenance |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Local SRAM | 8.619 GB | 0.34 TB/s | 25.36 | 25.36 | 25.8 | characterized |
| Shared SRAM | 0.495 GB | 0.68 TB/s | 0.73 | 0.73 | 2.2 | characterized |
| On-die bus | 18.248 GB | 1.13 TB/s | 16.19 | 20.48 | 79.9 | derived |
| HBM controller | 18.248 GB | — | — | — | 5.5 | derived |
| HBM interposer | 18.248 GB | 4.10 TB/s | 4.19 | 4.46 | 33.3 | derived |
| HBM4 pins | 18.248 GB | 4.10 TB/s | 4.46 | 6.74 | 492.4 | assumption |
| Matrix arrays | 112.044 GFLOP | 10.9 TOP/s | 10.83 | 30.33 | 202.6 | characterized |
| Vector units | 2.017 GFLOP | 0.34 TOP/s | 11.08 | 11.08 | 35.5 | derived |

For each unit, `Floor` is the best-case time $T_b$ if it ran at peak rate with zero stalls (total bytes or operations divided by peak rate), whereas `Busy` adds real stalls such as weight refills and DRAM row timing. The `Provenance` column tracks where each number comes from: `characterized` from SPICE, OpenRAM, or routed layout; `derived` from circuit and geometry equations; and `assumption` for externally scaled parameters such as HBM4.

Reading the off-chip rows first immediately rules out HBM as the throughput bottleneck. HBM4 pins are busy for only $6.74\text{ ms}$ inside a $52.35\text{ ms}$ step, so adding HBM stacks would not increase throughput, and extra stacks would not fit along the $29\text{ mm}$ die edge in any case.

The bottleneck sits inside the die, where whole-step floors and per-operation critical paths point to different units. Summing across the whole step gives local SRAM the largest aggregate floor ($25.36\text{ ms}$). Summing whichever unit is slowest on each individual operation instead gives the matrix arrays the largest critical-path share ($23.08\text{ ms}$), with local SRAM $19\%$ behind at $18.79\text{ ms}$ (the rest of its $25.36\text{ ms}$ overlaps with operations bound by the arrays or bus). Meanwhile, matrix-array busy time ($30.33\text{ ms}$) is nearly $3\times$ its FLOP floor ($10.83\text{ ms}$) because of single-token expert tile refills.

Always-on background power, consisting of static leakage and standby ($31.09\text{ W}$) plus clocks ($9.23\text{ W}$), spends $2{,}112.0\text{ mJ}$ of the $2{,}989.1\text{ mJ}$ step ($71\%$). Because that $40.3\text{ W}$ ($P_{\text{bg}}$) runs continuously throughout the step, any architectural change that shortens step duration cuts token energy directly by giving background power less time to burn.

## Testing design levers

Before committing to a new floorplan, we test the highest-leverage changes exposed by the baseline profile.

To relieve the local-SRAM bottleneck without adding multipliers, we reshape the arrays from eight $64 \times 64$ ($r = 8$ rows/cycle) to four $128 \times 64$ ($r = 16$). Each $128$-row column accumulates twice as many products before writing partial sums back to local SRAM, cutting local-SRAM traffic in half while keeping weight-refill latency unchanged ($128 / 16 = 8$ cycles). Halving the $18.79\text{ ms}$ local-SRAM share sets an Amdahl upper bound of $52.35 - 9.40 = 42.95\text{ ms}$ ($373\text{ tok/s}$), though the matrix arrays limit how close the chip gets. With the exact same $32{,}768$ multipliers, the taller geometry reaches $45.56\text{ ms}$ ($351.2\text{ tok/s}$, $+14.9\%$) and $173.5\text{ mJ/token}$ ($-7.1\%$) at $16$ users, and $+21.1\%$ throughput at $64$ users.

To verify whether that gain survives modeling uncertainty, VLSR runs $4{,}000$ paired Monte Carlo draws across both designs. Shared uncertainties such as HBM4 timing and the common process corner cancel between the two chips, while independent errors are drawn only for the changed array block. `Order holds` reports the fraction of draws in which $128 \times 64$ beats $64 \times 64$: $\ge 95\%$ is `clear`, $80\%$ to $95\%$ is `likely`, and below $80\%$ is `tied`.

| Users | $64 \times 64$ | $128 \times 64$ | Gap | 90% interval | Order holds | Verdict |
| ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| 1 (tok/s) | 113.7 | 113.5 | $-0.2\%$ | $-10\%$ to $+11\%$ | 49% | tied |
| **16 (tok/s)** | **305.6** | **351.2** | **$+14.9\%$** | **$+3\%$ to $+25\%$** | **98%** | **clear** |
| **64 (tok/s)** | **374.9** | **453.9** | **$+21.1\%$** | **$+7\%$ to $+31\%$** | **100%** | **clear** |
| 16 (mJ/tok, never idle) | 186.8 | 173.5 | $-7.1\%$ | $-16\%$ to $+4\%$ | 86% | likely |
| 16 (mJ/tok, same traffic) | 186.8 | 186.8 | $0.0\%$ | $-8\%$ to $+9\%$ | 48% | tied |

At $16$ and $64$ users, the throughput speedup clears modeling uncertainty cleanly. At $1$ user, the two designs are indistinguishable because single-token refills and sequential vector work dominate.

Next, we test narrower internal accumulators and lower-precision weight storage on the same $16$-user workload: exact 21-bit mesh and 27-bit SRAM accumulators, and INT4 weights stored in HBM and widened to INT8 in wiring before entering the array.

| Format configuration | Throughput (tok/s) | Energy (mJ/tok) | Speed delta | Energy delta |
| :--- | ---: | ---: | ---: | ---: |
| INT8 weights and activations (baseline) | 305.6 | 186.8 | — | — |
| INT8 exact sums (21-bit mesh, 27-bit SRAM) | 314.5 | 180.0 | $+2.9\%$ | $-3.6\%$ |
| INT4 weights, widened in wiring | 312.4 | 169.2 | $+2.2\%$ | $-9.4\%$ |

Exact 21-bit and 27-bit accumulators gain $+2.9\%$ speed and $-3.6\%$ energy with bit-identical outputs. Storing INT4 weights widened in wiring adds only $2.2\%$ speed because HBM is busy for just $6.74\text{ ms}$ of the step, yet still cuts token energy by $9.4\%$ ($169.2\text{ mJ/token}$) by halving off-chip weight transfers, assuming model quality holds at 4 bits.

Finally, the shared SRAM row of the baseline profile reveals a major floorplan mismatch. The $16\text{ MiB}$ shared SRAM moves only $0.495\text{ GB}$ in $0.73\text{ ms}$, while $14\text{ MiB}$ sits unused across $172\text{ mm}^2$, roughly a fifth of the die. Qwen4's recurrent state is $1\text{ GiB}$ at $16$ users and its weights stream once per step, so neither fits in $16\text{ MiB}$, whereas live inter-layer activations fit easily inside $2\text{ MiB}$. Shrinking shared SRAM from $16\text{ MiB}$ to $2\text{ MiB}$ costs $0.0\%$ throughput at $16$ users, trims token energy by $1.9\%$ from lower leakage, and frees $172\text{ mm}^2$ of silicon.

## The redesigned chip

Reinvesting that reclaimed die area produces VLSR-45 v2. Inside $823\text{ mm}^2$ of the $840\text{ mm}^2$ budget, it fits five $128 \times 64$ arrays ($40{,}960$ INT8 multipliers, $25\%$ more than baseline, at $r = 16$ rows/cycle), $60$ vector banks (preserving vector throughput for Gated DeltaNet), $2\text{ MiB}$ of shared SRAM, a $512\text{ KiB}$ buffer to hide HBM refresh pauses, and up to $8$ interleaved partial-sum accumulators per output block to keep the taller arrays fed without stalling.

<figure class="fig" data-fig="design-levers">
  <div class="fig-stage"></div>
  <figcaption>Comparing architectural changes on Qwen4-35B-A3B ($S = 4{,}096$) inside the same $840\text{ mm}^2$ die, including two negative ablations (halving weight-load rate or cutting vector banks to $1$ per array) and the redesigned 45 nm chip (VLSR-45 v2). Energy is that of a chip that is never idle.</figcaption>
</figure>

On Qwen4-35B-A3B ($4{,}096$ context, $25^\circ\text{C}$), VLSR-45 v2 delivers $435.3\text{ tok/s}$ at $16$ users ($+42\%$ over the VLSR-45 baseline), $556.9\text{ tok/s}$ at $64$ users ($+49\%$), and $125.9\text{ tok/s}$ at $1$ user ($+11\%$). Under more conservative circuit assumptions<d-footnote>Deeper-pipelined arrays with dot-product tiles at the standard-cell library's slow corner, widened 6T SRAM cells, a 32 nm SOI HBM PHY, and per-channel HBM standby power. This is a costed alternative, not the same chip at a stricter corner: with the original skewed weight loader kept, the baseline would need $898.5\text{ mm}^2$ and v2 $907.6\text{ mm}^2$, and neither fits $840$. Neither chip has been laid out as a whole.</d-footnote> it reaches $392.6\text{ tok/s}$ against $300.1$, still $31\%$ faster.

Whether it also saves energy depends on what it does once a step is done. A v2 that is never idle spends $157.9\text{ mJ/token}$ against $186.8$, $15\%$ less, and all of that saving is leakage, clocks and memory standby it no longer pays for because it finishes sooner. Now give both chips the same batch every $52.35\text{ ms}$, the time the baseline needs. v2 finishes $15.59\text{ ms}$ early and waits, with $31.6\text{ W}$ of leakage and HBM4 standby still on:

$$E_{\text{same traffic}} = \frac{2{,}526\text{ mJ} + 31.6\text{ W} \times 15.59\text{ ms}}{16} = 188.7\text{ mJ/token}.$$

That is no saving at all. The redesign breaks even only if the waiting chip draws less than $29.7\text{ W}$, and the two HBM4 stacks alone take $21.6$. So v2 is the better chip where there is always more work, or where faster chips let an operator switch whole machines off. Where traffic is fixed and memory cannot sleep, it is a faster chip at the same energy.

{% exercise %}
Starting from the VLSR-45 baseline, moving to five $128 \times 64$ arrays and cutting shared SRAM to $2\text{ MiB}$ boosts Qwen4-35B-A3B throughput by $+42\%$ at $16$ users, yet only $+11\%$ at $1$ user. Using the per-operation breakdown, explain why a $25\%$ increase in multipliers helps a single user so much less.
{% solution %}
At $1$ user, the step is held back primarily by single-token weight-load refill stalls ($R / r = 8$ cycles per weight block) and small sequential hyper-connection and vector operations. Adding a fifth array increases parallel columns, which divides work cleanly only when an operation has enough independent output blocks or tokens to keep all five arrays occupied. At $B = 16$ users, both dense projections and batched experts saturate all five arrays while the taller $128$-row columns cut SRAM traffic in half. At $B = 1$, per-tile refill latency and sequential vector work leave the extra multipliers mostly idle.
{% endexercise %}

## Exploring further

Tying every throughput and energy figure to physical constraints makes architectural reasoning portable. Wire resistance, die perimeter, SRAM bitcells, array refill cycles, DRAM row timing, and always-on background power all shift as models, process nodes, batch sizes, and rack topologies change. An edit that delivers a clear gain at $16$ users on a 45 nm die can vanish at $1$ user or move the bottleneck to off-chip links at $64$-chip expert-parallel scale. Keeping provenance attached to every term and comparing candidate designs with paired uncertainty intervals ensures that architectural bets survive modeling error before committing silicon.

Readers who want to run these analyses on their own architectures can explore [the VLSR GitHub repository](https://github.com/AbiralShakya/noblewoods). Its interactive browser workbench, alongside optional AccelForge mapping and HotSpot thermal backends, supports profiling custom Hugging Face models, sweeping single-chip and multi-chip rack designs, and inspecting paired uncertainty intervals directly.

[Return to Part 0 (Introduction) &rarr;](..)
