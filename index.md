---
layout: distill
title: "Very Large Scale Rooflines"
subtitle: "The Time and Energy of a Token, from a Wire to a Rack"
description: "How long does a chip take to produce one token, how much energy does it use, and which part of the system is responsible? This book aims to explain how to answer these questions for real models, starting from the shapes of their matrices. We derive the cost of a single metal wire, build up to a rack of 64 chips, and test the predictions on a GPU."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false
permalink: /

section_number: 0

previous_section_url: ""
previous_section_name: "Part 0: Introduction"

next_section_url: rooflines
next_section_name: "Part 1: Rooflines"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba

toc:
  - name: Two equations
  - name: Outline
  - name: Notation
  - name: Related work
---

A language model is limited by the hardware that runs it. When a chip produces tokens too slowly, it is tempting to look for a single cause: the memory, the multipliers or the network. In this book we will see that there are usually several causes, that they change when the chip or the model does, and that they can be predicted with a small amount of arithmetic.

Basic familiarity with matrix multiplication and the transformer is assumed. Concepts from hardware are introduced when they are needed. For an introduction to running models at scale on existing hardware, we recommend [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)<d-cite key="scalingbook"></d-cite>, whose format this book follows.

## Two equations

A **boundary** is any place where data can be held up, such as the pins of a memory or a wire across a chip. Suppose operation $i$ moves $V_{i,b}$ bytes across boundary $b$, which passes at most $BW_b$ bytes per second. Everything in this book follows from two equations. The first is the time of a step:

$$t = \sum_i \max_b \frac{V_{i,b}}{BW_b}.$$

Each operation lasts as long as its slowest boundary, and the operations follow one another. The second is its energy:

$$E = \sum_i \sum_b 8\,V_{i,b}\,e_b + P_{\text{on}}\,t.$$

Every bit that crosses a boundary costs $e_b$ joules, and the system draws $P_{\text{on}}$ watts for as long as it is switched on. The rest of the book is about where $V$, $BW$, $e$ and $P_{\text{on}}$ come from.

{% details An operation reads 1 GB from a memory with 4 TB/s and performs 1 TFLOP on a chip with 10 TFLOP/s. How long does it take? %}

The memory needs $1/4{,}000 = 0.25$ ms and the arithmetic needs $1/10 = 100$ ms. The operation takes the maximum of the two, which is $100$ ms.

{% enddetails %}

## Outline

* [**Part 1: Rooflines in Time and Energy**](rooflines). We compute the cost of one token on one chip, find out by how much a simple roofline can be wrong, and derive the speed and energy of a wire.

* [**Part 2: How Bottlenecks Move**](bottlenecks). We change the units of a chip, the shape of its arrays, the architecture of the model and the number of chips, and predict the new bottleneck each time.

* [**Part 3: Training Steps and Blind Tests**](training). We explain why a training step takes four times longer than its arithmetic, derive when the Muon optimizer costs more than the model, and compare predictions with measurements.

* [**Part 4: Answering a Design Question with VLSR**](vlsr). We use an open simulator to decide how a chip should be improved.

Each part contains exercises. We recommend trying them before opening the solutions.

## Notation

| Symbol | Meaning |
|:---|:---|
| $V_b$ | Bytes that cross boundary $b$ in one step |
| $BW_b$ | Bandwidth of boundary $b$, in bytes per second |
| $T_b$ | Time that boundary $b$ needs for the whole step, $V_b / BW_b$ |
| $e_b$ | Energy to move one bit across boundary $b$ |
| $P_{\text{on}}$ | Power drawn even when nothing happens |
| $B$ | Number of users served together |
| $S$, $T$ | Tokens of context when decoding, and tokens per step when training |
| $R$, $C$ | Rows and columns of a systolic array (in Part 2, $C$ is also the time of a step on one chip) |
| $N$ | Number of chips |

The chips called `nw45` and `nw7` are our own designs. They have not been manufactured, so all of their results are computed, as are all results for racks. Results for the A100 and B300 are measured where the text says so.

## Related work

The roofline model was introduced by Williams, Waterman and Patterson<d-cite key="williams2009roofline"></d-cite>, and extended to energy by Choi et al.<d-cite key="choi2013roofline"></d-cite> LLMCompass<d-cite key="llmcompass"></d-cite> models hardware for LLM inference, and TokenJoule<d-cite key="tokenjoule"></d-cite> predicts the energy of GPUs to within $3$ to $7\%$ without being fitted to the workload. The mapper that we use is AccelForge<d-cite key="accelforge"></d-cite>. This book adds a single calculation that connects circuits that have been laid out to a rack of chips, and states the source of each value and the predictions that failed.

### To begin with Part 1, click [here](rooflines).
