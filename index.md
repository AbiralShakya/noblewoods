---
layout: distill
title: "Very Large Scale Rooflines"
subtitle: "Time and Energy of a Token"
description: "How to calculate the time and energy required to generate a token, from a single metal wire to a multi-chip rack, and how to judge which predictions hold up against real hardware."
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
  - name: Relation to other simulators
  - name: Evidence and limits
  - name: Outline and notation
---

Generating a single token from a language model moves billions of bytes across DRAM pins, package traces, on-die metal buses, SRAM banks, matrix multipliers, vector lanes, and rack switches. Which of these boundaries limits throughput depends on the batch size, the context length, and the model architecture. This book explains how to derive the time and energy of a token from first principles, and how to measure how accurate those derivations are.

Basic familiarity with matrix multiplication, transformers, and elementary RC circuits is assumed. For operational parallelism patterns on shipping GPUs and TPUs, see [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)<d-cite key="scalingbook"></d-cite>. Every system-level calculation below is carried out by **VLSR** (*Very-Large-Scale Roofline*), an open analytical evaluator whose circuits, RTL harnesses, and pre-registered measurements live at [github.com/AbiralShakya/noblewoods](https://github.com/AbiralShakya/noblewoods).

## A toy chip

Before analyzing a 45 nm die or a 35-billion-parameter model, consider a small processor that we can trace completely by hand. It has a <span class="c-hbm">memory link</span> that delivers $4$ bytes per cycle and $8$ <span class="c-mxu">multipliers</span> that each complete one multiply-and-add (MAC) per cycle. Our model is a single $4 \times 4$ matrix of $16$ one-byte weights stored in memory.

Suppose one user sends a vector of $4$ activations to be multiplied by this matrix. Every weight must cross from memory, and every weight participates in one multiply-and-add. Memory requires $16 / 4 = 4$ cycles to deliver the $16$ bytes, while the multipliers require $16 / 8 = 2$ cycles to complete the $16$ operations. Both units can overlap in time,<d-footnote>The first weight must arrive before any multiplier can use it, adding one startup cycle. That constant overhead becomes negligible for large matrices, so we omit it here and add fill-and-drain latency in Part 1.</d-footnote> yet the step cannot finish until the slower unit finishes, so it takes $\max(4, 2) = 4$ cycles. During each cycle, only $4$ weights arrive and half of the multipliers sit idle. Doubling the number of multipliers would not shorten the step.

Now suppose a second user arrives at the same time. Both users multiply against the same weight matrix, so each byte read from memory is used twice. Memory still takes $4$ cycles, while the multipliers now perform $32$ MACs and also take $4$ cycles. Two users finish in the same time as one. With four users, memory still takes $4$ cycles, while the multipliers need $64 / 8 = 8$ cycles and leave the memory bus idle half the time.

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

When $I < I^\star$, the workload is memory-bound and faster memory increases throughput. When $I > I^\star$, the workload is compute-bound and extra multipliers increase throughput.

<figure class="fig" data-fig="roofline">
  <div class="fig-stage"></div>
  <figcaption>The roofline of the toy chip. Changing $\beta$ tilts the slope, changing $\pi$ moves the ceiling, and their ratio fixes the ridge point $I^\star$.</figcaption>
</figure>

A roofline separates the problem into three numbers. The hardware fixes $\beta$ and $\pi$, while the model fixes $I$. Before moving to real silicon, check how this picture behaves when a step contains more than one operation.

{% exercise %}
Give the toy chip ($\beta = 4\text{ B/cycle}$, $\pi = 8\text{ MAC/cycle}$) two dependent operations executed one after the other. The first is our $4 \times 4$ matrix with $1$ user ($16$ bytes, $16$ MACs, taking $4$ memory cycles and $2$ compute cycles). The second is a $2 \times 2$ matrix with $8$ users ($4$ bytes, $32$ MACs, taking $1$ memory cycle and $4$ compute cycles).

Across the step, total memory work is $4 + 1 = 5$ cycles and total compute work is $2 + 4 = 6$ cycles. Does the step take $6$ cycles or $8$ cycles?
{% solution %}
It takes $8$ cycles. Operation 2 depends on the output of Operation 1 and cannot start until Operation 1 finishes. Operation 1 takes $\max(4, 2) = 4$ cycles, leaving $2$ cycles of multiplier capacity unused. Those unused cycles cannot be saved for later, so Operation 2 still requires $\max(1, 4) = 4$ cycles. Pooling all work first gives $\max(5, 6) = 6$ cycles because it swaps the order of the sum and the maximum, an error we analyze in [Part 3](system).
{% endexercise %}

## Multiple boundaries and energy

A real accelerator differs from the toy chip in three ways. First, a weight does not move directly from DRAM to a multiplier. It crosses HBM pins, an interposer trace, a memory controller, an on-die metal bus, and an SRAM port. Each choke point is a **boundary** $b$ with bandwidth $BW_b$ (bytes per second) and dynamic energy $e_b$ (joules per bit). Second, a decoding step consists of over a thousand dependent operations, and different operations can stall on different boundaries. Third, energy never overlaps in time. Every bit moved and every watt of static power adds to the bill.

Suppose operation $i$ moves $V_{i,b}$ bytes across boundary $b$ and executes $O_{i,u}$ operations on compute unit $u$, which runs at peak rate $R_u$ and switching energy $e_u$. The step duration is the sum of the per-operation bottlenecks,

$$t_{\text{step}} = \sum_i \max\!\left(\max_b \frac{V_{i,b}}{BW_b},\; \max_u \frac{O_{i,u}}{R_u}\right).$$

The step energy is the sum of data movement, arithmetic switching, and always-on background power $P_{\text{bg}}$ (DRAM standby, clock trees, and transistor leakage) integrated over the step duration<d-cite key="choi2013roofline"></d-cite>,

$$E_{\text{step}} = \underbrace{\sum_i \sum_b 8\,V_{i,b}\,e_b}_{\text{moving bits}} + \underbrace{\sum_i \sum_u O_{i,u}\,e_u}_{\text{computing}} + \underbrace{P_{\text{bg}}\,t_{\text{step}}}_{\text{background power}}.$$

The math fits in two equations. The engineering work lies in obtaining accurate values for $BW_b$, $e_b$, $R_u$, $e_u$, $P_{\text{bg}}$, and $V_{i,b}$, and knowing how uncertain each value is.

## Relation to other simulators

Specialized simulators already exist for every layer of an accelerator, but each holds the surrounding layers fixed. Ramulator 2.0<d-cite key="ramulator2"></d-cite> models every DRAM bank command cycle by cycle, yet it does not know how many wires fit across the die edge behind the controller or whether the systolic array is busy draining a previous tile.

| Tool | Question it answers | Role inside VLSR |
| :--- | :--- | :--- |
| Ramulator 2.0<d-cite key="ramulator2"></d-cite> | When is each DRAM command served? | Pre-simulated lookup tables and live runs for HBM2, HBM3, DDR5, and HBM4 |
| SCALE-Sim | How many cycles does a systolic array spend on one GEMM? | Cross-check for non-overlapped tile counts (exact match in 36 of 36 cases) |
| ASTRA-sim | How long does a multi-chip collective take? | Reference curves for ring and torus collectives and rack cross-checks |
| HotSpot 7.0 | What steady-state temperature does each die block reach? | Coupled thermal-leakage fixed-point solver on 2.5D and 3D stacks |
| AccelForge<d-cite key="accelforge"></d-cite> | Which loop nest and tile sizes map a GEMM onto SRAM and arrays? | Embedded contraction mapper selecting per-operation tile schedules |
| ngspice, OpenROAD, OpenRAM, FasterCap | What are the delay, area, and energy of a wire, cell, or macro? | Ground-truth characterization in FreePDK45/NanGate45 and ASAP7 |

VLSR connects these tools so that wire length follows from the floorplan of the arrays, bus track count follows from the die edge length, SRAM access rate follows from the array clock, and all of them are evaluated on the exact tensor shapes from a Hugging Face `config.json`. Because VLSR prices operations rather than replaying individual memory packets, queuing contention between simultaneous requests is omitted unless modeled explicitly. For related analytical frameworks, see LLMCompass<d-cite key="llmcompass"></d-cite>, TokenJoule<d-cite key="tokenjoule"></d-cite>, Omelet<d-cite key="omelet"></d-cite>, and ATLAS<d-cite key="atlas"></d-cite>.

## Evidence and limits

Every number VLSR prints carries one of four provenance tags. Numbers tagged `characterized` come from our own ngspice, OpenROAD, OpenRAM, FasterCap, or HotSpot runs in open 45 nm (FreePDK45/NanGate45) and 7 nm (ASAP7) design kits. They are strong evidence for an isolated block, though they cannot guarantee that blocks were composed correctly. Numbers tagged `published` or `measured-validated` come from datasheets, silicon papers, or pre-registered measurements on real A100 and B300 GPUs ($19$ of $24$ blind training predictions passed within $1.15\times$, and held-out A100 vLLM decode steps matched within $2.5\%$ median and $7.2\%$ worst). Numbers tagged `derived` are closed-form combinations of the first two categories. Numbers tagged `assumption` are explicit engineering estimates where public silicon data does not exist, most notably HBM4 device currents and rack switch power scaled from earlier generations.

Checking the model against outside simulators, RTL, and real GPUs caught large errors that internal unit tests did not. Our initial 45 nm reference chip had a weight loader that corrupted in-flight columns, a bus wider than the die edge, and typical-corner clock timing. Fixing those mistakes cut its predicted throughput in half.

Throughout this book we use the corrected reference chip `nw45_vlsr_realistic`, an $840\text{ mm}^2$ 45 nm accelerator with eight $64 \times 64$ INT8 ($64 \times 32$ BF16) systolic arrays, $64$ vector banks, $2\text{ MiB}$ of local SRAM, $16\text{ MiB}$ of shared SRAM, and two HBM4 stacks on a 2.5D interposer. Neither `nw45_vlsr_realistic` nor its redesign `nw45_vlsr2` has been fabricated, so every figure about them is modeled. [Part 3](system) collects every test of the same evaluator against real silicon, including the tests that failed.

## Outline and notation

In [Part 1](chip) we derive $\beta$ and $\pi$ from wire RC physics, metal pitch, and systolic-array microarchitecture, along with the hazards uncovered by SPICE and RTL simulation. In [Part 2](model) we compute operational intensity for GQA, MLA, sparse attention, Gated DeltaNet, Mixture of Experts, quantization recipes, and the Muon optimizer. In [Part 3](system) we combine chip and model to examine per-operation rooflines, additive energy, eager GPU kernels, multi-chip racks, and blind validation. In [Part 4](vlsr) we run `vlsr roofline` and `vlsr compare` end to end to turn `nw45_vlsr_realistic` into `nw45_vlsr2`.

| Symbol | Meaning |
| :--- | :--- |
| $V_{i,b}$, $BW_b$ | Bytes moved by operation $i$ across boundary $b$, and boundary peak bandwidth (B/s) |
| $T_b$ | Aggregate boundary floor time, $\sum_i V_{i,b} / BW_b$ |
| $e_b$, $P_{\text{bg}}$ | Dynamic energy per bit across boundary $b$, and background power (standby, clocks, leakage) |
| $\pi$, $\beta$, $I^\star$ | Peak compute rate, peak memory bandwidth, and hardware balance $\pi / \beta$ |
| $B$, $S$, $T$ | Batch size (concurrent users), decode context length, and training tokens per step |
| $R$, $C$, $r$ | Systolic array rows, columns, and weight-loader rows per cycle |
| $N$ | Number of chips in a multi-chip domain or rack |

[Next, Part 1 (The Chip) &rarr;](chip)
