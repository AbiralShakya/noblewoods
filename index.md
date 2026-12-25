---
layout: distill
title: "Very Large Scale Rooflines"
subtitle: "The Physics of AI Hardware"
description: "A first-principles guide to the latency, energy, and scaling of language model hardware — from on-die wires to multi-chip racks."
date: 2026-12-23
future: true
htmlwidgets: true
hidden: false
permalink: /

section_number: 0

previous_section_url: ""
previous_section_name: "Introduction"

next_section_url: chip
next_section_name: "The Chip"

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
  - name: A toy chip
  - name: The roofline
  - name: Multiple boundaries and energy
  - name: Outline and notation
---

Generating a single token from a language model moves billions of bytes across DRAM pins, package traces, on-die metal buses, SRAM banks, matrix multipliers, vector lanes, and rack switches. Which of these boundaries limits throughput depends on batch size, context length, and model architecture. Changing any one of them can shift a workload from memory-bound to compute-bound, or stall it on an internal bus that never appears on a datasheet. Peak FLOPs and headline memory bandwidth alone cannot tell you how fast a model will run, how much energy a token will cost, or whether a change to the chip or the model architecture will actually help.

This book develops a first-principles framework for calculating the time and energy of a token, from a single metal wire on a silicon die to a multi-chip rack. By the end, you should be able to derive an accelerator's bandwidths, compute ceilings, and per-bit energies from circuit and layout physics; compute the byte traffic and arithmetic intensity of modern model architectures, including grouped-query and latent attention, recurrent layers, Mixture of Experts, and quantized formats; and predict how latency, energy, and bottlenecks behave when chip and model meet at scale.

Basic familiarity with matrix multiplication, transformers, and elementary RC circuits is assumed. For operational parallelism patterns on shipping GPUs and TPUs, see [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)<d-cite key="scalingbook"></d-cite>, which complements the physical and architectural modeling here. Across these chapters we build up **VLSR** (*Very-Large-Scale Roofline*), an open, physics-based analytical engine whose implementation lives at [github.com/AbiralShakya/noblewoods](https://github.com/AbiralShakya/noblewoods). Each part adds one layer of the model, starting from the simplest possible machine.

## A toy chip

Before analyzing a 45 nm die or a 35-billion-parameter model, consider a small processor that we can trace completely by hand. It has a <span class="c-hbm">memory link</span> that delivers $4$ bytes per cycle and $8$ <span class="c-mxu">multipliers</span> that each complete one multiply-and-add (MAC) per cycle. Our model is a single $4 \times 4$ matrix of $16$ one-byte weights stored in memory.

Suppose one user (batch size $B = 1$) sends a vector of $4$ activations already on-chip to be multiplied by this matrix. Every weight must cross from memory, and every weight participates in one multiply-and-add. Memory requires $16 / 4 = 4$ cycles to deliver the $16$ bytes, while the multipliers require $16 / 8 = 2$ cycles to complete the $16$ operations. Both units can overlap in time,<d-footnote>The first weight must arrive before any multiplier can use it, adding one startup cycle. That constant overhead becomes negligible for large matrices, so we omit it here and add fill-and-drain latency in Part 1.</d-footnote> yet the step cannot finish until the slower unit finishes, so it takes $\max(4, 2) = 4$ cycles. During each cycle, only $4$ weights arrive and half of the multipliers sit idle. Doubling the number of multipliers would not shorten the step.

Now suppose a second user arrives at the same time ($B = 2$). Both users multiply against the same weight matrix, so each byte read from memory is used twice. Memory still takes $4$ cycles, while the multipliers now perform $32$ MACs and also take $4$ cycles. Two users finish in the same time as one. With four users ($B = 4$), memory still takes $4$ cycles, while the multipliers need $64 / 8 = 8$ cycles and leave the memory bus idle half the time.

<figure class="fig" data-fig="toy">
  <div class="fig-stage"></div>
  <figcaption>A $4 \times 4$ matrix crossing a $4\text{ B/cycle}$ memory link into $8$ multipliers. Step through the cycles or vary $B$ to watch occupancy move from memory to compute.</figcaption>
</figure>

The fraction of cycles the memory link is busy is called **memory bandwidth utilization (MBU)**, and the fraction of peak arithmetic rate achieved by the multipliers is called **model FLOPs utilization (MFU)**. At $B = 1$ user, $\text{MBU} = 100\%$ and $\text{MFU} = 50\%$. At $B = 4$, they flip to $50\%$ and $100\%$. Both units reach full occupancy only at $B = 2$. An MFU of $50\%$ at $B = 1$ is not a software inefficiency, but the physical limit of this chip for a single user.

## The roofline

Adding users raised utilization because it increased the number of arithmetic operations performed per byte read from memory. We call this ratio the **arithmetic intensity** $I$, measured in operations per byte.

Suppose a machine has memory bandwidth $\beta$ bytes per second and peak compute rate $\pi$ operations per second. Over one second, memory can supply enough bytes for at most $\beta I$ operations, while the multipliers can execute at most $\pi$. The attainable compute rate is therefore

$$\text{rate}(I) = \min(\beta\,I,\;\pi).$$

Plotting $\text{rate}(I)$ against $I$ produces a ramp of slope $\beta$ that levels off at $\pi$, known as the **roofline**<d-cite key="williams2009roofline"></d-cite>. The two segments intersect at the **ridge point**, or hardware balance,

$$I^\star = \frac{\pi}{\beta}.$$

When $I < I^\star$, the workload is memory-bound and faster memory increases throughput. When $I > I^\star$, the workload is compute-bound and extra multipliers increase throughput. For the toy chip, $I^\star = 8 / 4 = 2\text{ MAC/B}$, which is why both units reached full occupancy at $B = 2$.

<figure class="fig" data-fig="roofline">
  <div class="fig-stage"></div>
  <figcaption>The roofline of the toy chip. Varying $\beta$ tilts the memory-bound slope, varying $\pi$ moves the compute ceiling, and their ratio fixes the ridge point $I^\star$. Click any operating point or adjust the sliders to inspect utilization.</figcaption>
</figure>

The roofline separates hardware parameters ($\beta$ and $\pi$, which fix $I^\star$) from workload intensity ($I$, set by the model and batch size). That description applies directly to a single operation. Real inference steps chain together many dependent operations with different intensities. Pooling their total bytes and operations into one aggregate roofline does not necessarily give the same duration as evaluating each operation in turn.

{% exercise %}
Give the toy chip ($\beta = 4\text{ B/cycle}$, $\pi = 8\text{ MAC/cycle}$) two dependent operations executed one after the other. The first is our $4 \times 4$ matrix with $1$ user ($16$ bytes, $16$ MACs, taking $4$ memory cycles and $2$ compute cycles). The second is a $2 \times 2$ matrix with $8$ users ($4$ bytes, $32$ MACs, taking $1$ memory cycle and $4$ compute cycles).

Across the step, total memory work is $4 + 1 = 5$ cycles and total compute work is $2 + 4 = 6$ cycles. Does the step take $6$ cycles or $8$ cycles?
{% solution %}
It takes $8$ cycles. Operation 2 depends on the output of Operation 1 and cannot start until Operation 1 finishes. Operation 1 takes $\max(4, 2) = 4$ cycles, leaving $2$ cycles of multiplier capacity unused. Those unused cycles cannot be saved for later, so Operation 2 still requires $\max(1, 4) = 4$ cycles. Pooling all work first gives $\max(5, 6) = 6$ cycles because it swaps the order of the sum and the maximum, an error we analyze in [Part 3](system).
{% endexercise %}

## Multiple boundaries and energy

A real accelerator replaces the toy chip's single memory link with a chain of hardware stages. A weight crosses off-chip memory pins, package wiring, an on-chip bus, and local on-chip memory before reaching arithmetic units. Each choke point along that path is a **boundary** $b$ with bandwidth $BW_b$ (bytes per second) and dynamic energy $e_b$ (joules per bit). Moreover, a decode step strings together over a thousand dependent operations, and different operations can stall on different boundaries.

Energy behaves differently from latency. Concurrent data transfers and arithmetic can overlap in time so that only the slowest stage sets latency, whereas energy is strictly additive: every bit moved across every boundary, every arithmetic operation, and the chip's always-on background power over the step duration all add to total energy.

Suppose operation $i$ moves $Q_{i,b}$ bytes across boundary $b$ and executes $O_{i,u}$ operations on compute unit $u$, which runs at peak rate $R_u$ (operations per second) and switching energy $e_u$ (joules per operation). The step duration is the sum of the per-operation bottlenecks,

$$t_{\text{step}} = \sum_i \max\!\left(\max_b \frac{Q_{i,b}}{BW_b},\; \max_u \frac{O_{i,u}}{R_u}\right).$$

The step energy is the sum of data movement, arithmetic switching, and always-on background power $P_{\text{bg}}$ (memory standby, clocks, and transistor leakage) integrated over the step duration<d-cite key="choi2013roofline"></d-cite>,

$$E_{\text{step}} = \underbrace{\sum_i \sum_b 8\,Q_{i,b}\,e_b}_{\text{moving bits}} + \underbrace{\sum_i \sum_u O_{i,u}\,e_u}_{\text{computing}} + \underbrace{P_{\text{bg}}\,t_{\text{step}}}_{\text{background power}}.$$

VLSR turns these two equations into a working analytical model by building every term from the bottom up. Circuit physics, die geometry, and packaging set the hardware ceilings, energies, and background power ($BW_b$, $e_b$, $R_u$, $e_u$, and $P_{\text{bg}}$) so that low-level design choices propagate automatically to chip throughput and power. Model architecture, batch size, context length, and number formats set the per-operation traffic $Q_{i,b}$ and operation counts $O_{i,u}$, and system-level composition combines them across both single-chip schedules and multi-chip interconnects.

An analytical equation is only as trustworthy as the numbers plugged into it. Across these chapters we separate measured silicon data and circuit-level characterizations from explicit engineering assumptions, so it is always clear which terms are grounded and which are modeled. Once the full stack is assembled in [Part 3](system), we test the same model against real GPU measurements and track how parameter uncertainty propagates into predicted time and energy.

## Outline and notation

- **[Part 1 (The Chip)](chip)** derives the hardware terms ($BW_b$, $e_b$, $R_u$, $e_u$, and $P_{\text{bg}}$) from wire RC physics, die perimeter geometry, systolic-array microarchitecture, memory timing, and package thermal limits.
- **[Part 2 (The Model)](model)** derives per-operation traffic $Q_{i,b}$ and arithmetic intensity for grouped-query attention, multi-head latent attention, sparse attention, recurrent layers, Mixture of Experts, quantization recipes, and the Muon optimizer.
- **[Part 3 (The System)](system)** maps and schedules operations onto compute units and memories, combines chip and model into per-operation rooflines and additive energy, extends the equations to eager GPU kernels and multi-chip racks, and validates predictions against real hardware.
- **[Part 4 (Putting It Together)](vlsr)** applies the full engine end to end, diagnosing a 45 nm reference accelerator, testing architectural changes quantitatively, and redesigning the chip under a fixed reticle budget.

| Symbol | Meaning |
| :--- | :--- |
| $Q_{i,b}$, $BW_b$ | Bytes moved by operation $i$ across boundary $b$, and boundary peak bandwidth (B/s) |
| $O_{i,u}$, $R_u$, $e_u$ | Operations on compute unit $u$, peak compute rate (ops/s), and switching energy per operation |
| $T_b$ | Aggregate boundary floor time, $\sum_i Q_{i,b} / BW_b$ |
| $e_b$, $P_{\text{bg}}$ | Dynamic energy per bit across boundary $b$, and background power (standby, clocks, leakage) |
| $\pi$, $\beta$, $I^\star$ | Peak compute rate, peak memory bandwidth, and hardware balance $\pi / \beta$ |
| $B$, $S$, $T$ | Batch size (concurrent users), decode context length, and training tokens per step |
| $R$, $C$, $r$ | Systolic array rows, columns, and weight-loader rows per cycle |
| $N$ | Number of chips in a multi-chip domain or rack |

[Next, Part 1 (The Chip) &rarr;](chip)
