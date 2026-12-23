---
layout: distill
title: "Very Large Scale Rooflines"
subtitle: "The Time and Energy of a Token, from a Wire to a Rack"
description: "How long does a chip take to produce one token, how much energy does it use, and which part of the system is responsible? This book aims to explain how to answer these questions by hand, starting from a metal wire and from the shapes of the matrices in a model, and to say how wrong the answers are."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false
permalink: /

section_number: 0

previous_section_url: ""
previous_section_name: "Part 0: Introduction"

next_section_url: chip
next_section_name: "Part 1: The Chip"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba

toc:
  - name: A small chip
  - subsections:
    - name: "One user"
    - name: "More users"
    - name: "Drawing the roofline"
  - name: From the small chip to a real one
  - name: Is this a simulator?
  - name: How much of this can be trusted?
  - name: Outline
  - name: Notation
  - name: Related work
---

A language model is limited by the hardware that runs it. When a chip produces tokens too slowly, it is tempting to look for a single cause: the memory, the multipliers or the network. In this book we will see that there are usually several, that they change when the chip or the model does, and that most of them can be predicted with a small amount of arithmetic.

Familiarity with matrix multiplication and the transformer is assumed. Concepts from hardware are introduced when they are needed. For running models at scale on hardware that already exists, we recommend [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)<d-cite key="scalingbook"></d-cite>, whose format this book follows.

## A small chip

We begin with a chip that is small enough to work out by hand. It will return in every part of the book. It has two parts. A **memory** delivers $4$ bytes per cycle, and $8$ **multipliers** each perform one multiply-and-add per cycle. The model is a single $4 \times 4$ matrix. Its $16$ weights are stored in the memory, one byte each.

### One user

One user sends a vector of $4$ numbers, and we want its product with the matrix. How many cycles does this take?

Every weight must cross from the memory, and every weight is used in one multiply-and-add. The memory needs $16 / 4 = 4$ cycles. The multipliers need only $16 / 8 = 2$. Both can work at the same time, but the product is not finished until the slower one is, so it takes $4$ cycles.

Notice what the multipliers do during these $4$ cycles. Only $4$ weights arrive in each, so only $4$ of the $8$ multipliers have anything to do. Buying more multipliers would not help at all.

### More users

Now, suppose that a second user sends a vector at the same time. The matrix is the same, so each weight can be read once and used twice. The memory still needs $4$ cycles. The multipliers have twice the work and also need $4$. Two users are served in the time of one.

What about four users? The memory still needs $4$ cycles, but the multipliers need $8$. The product now takes $8$ cycles and the memory waits for half of them.

{% include viz/toy.html %}

The two percentages have names. The share of the time that the multipliers are in use is called **MFU**, and the share of the memory's bandwidth that is in use is called **MBU**. With one user they are $50\%$ and $100\%$. With four users they are $100\%$ and $50\%$. Only at two users are both units full.

Neither number says that something is wrong. An MFU of $50\%$ here is the most that this chip can reach for one user, whatever program it runs.<d-footnote>Strictly speaking, a weight must arrive before it can be used, which adds a cycle at the start. The cycle does not grow with the size of the matrix, so we leave it out here.</d-footnote>

### Drawing the roofline

The number of users did not matter by itself. It mattered because it is the number of times that each byte is used once it has arrived. We call this the **intensity** $I$, in multiply-adds per byte.

In one cycle the memory brings $4$ bytes, which are enough for $4I$ multiply-adds. The multipliers can perform $8$. The rate is whichever is smaller,

$$\text{rate} = \min(4I,\ 8).$$

If we draw this rate for every $I$, we obtain a sloped line that turns flat. This is the **roofline**.

{% include viz/roofbuild.html %}

The corner is where the two limits are equal, $4I = 8$, so $I = 2$. It is fixed by the chip. To the left of it a faster memory helps and more multipliers do not. To the right it is the other way around.

Therefore a roofline contains three numbers. Two belong to the chip: how fast bytes arrive and how fast they can be used. One belongs to the model: how often each byte is used. The rest of this book is about where the three come from on a real chip and a real model.

## From the small chip to a real one

A real chip differs from the small one in three ways.

First, there is more than one place where bytes can be held up. A weight passes through a memory, a controller, a long wire and a second memory before it reaches a multiplier. We call each of these a **boundary**. Second, a model is not one matrix but more than a thousand operations, and each of them can wait on a different boundary. Third, a chip is limited by energy as well as by time.

Suppose operation $i$ moves $V_{i,b}$ bytes across boundary $b$, which passes at most $BW_b$ bytes per second. Everything in this book follows from two equations. The first is the time of a step:

$$t = \sum_i \max_b \frac{V_{i,b}}{BW_b}.$$

Each operation lasts as long as its slowest boundary, and the operations follow one another. The second is its energy:

$$E = \sum_i \sum_b 8\,V_{i,b}\,e_b + P_{\text{on}}\,t.$$

Moving a bit across boundary $b$ costs $e_b$ joules, whether or not anything was waiting for it, and the chip draws the power $P_{\text{on}}$ for as long as it is switched on.

The equations are simple. The work is in the numbers that go into them. The values of $BW_b$ and $e_b$ come from the chip, and the values of $V_{i,b}$ come from the model.

## Is this a simulator?

There are excellent simulators for each part of a chip. What does this book, and the program VLSR that carries out its calculations, do differently?

Consider **Ramulator**<d-cite key="ramulator2"></d-cite>, which simulates memory. It takes a list of requests and plays out every command that the memory receives, cycle by cycle, with all of the rules about which command may follow which. The result is the time at which each request is served. It is more accurate for memory than anything in this book. But it does not know where the requests came from, how far the bytes must travel afterwards, or whether the multipliers were ready for them.

The same is true of the others. Each answers one question well, and takes the answers to the rest as given.

| Tool | The question it answers | How we use it |
|:---|:---|:---|
| Ramulator | When is each memory request served? | Stored results for HBM2, HBM3 and DDR5. We did not use it for HBM4, and our own rule turned out to be too optimistic. This is being changed |
| SCALE-Sim | How many cycles does an array need for a matrix product? | To check our formula. The two agree in 36 of 36 cases |
| ASTRA-sim | How long does an exchange between chips take? | Stored results for some exchanges, and as a check for racks |
| HotSpot | How hot does each part of the chip become? | We run it |
| AccelForge | In what order should a matrix product be computed? | We run it |
| ngspice, OpenROAD | How does a circuit behave, and how large is it when laid out? | We run them for our own circuits |

VLSR asks a question that lies between them. Given a model and a chip, which part holds back each operation, and what does one token cost? To answer it, all of the parts must be described together. The length of a wire follows from the size of the arrays, the time of a memory read must be compared with the time of that wire, and both are compared with the arithmetic of a layer whose shape comes from a configuration file.

There is a price for this. We do not follow single requests, so we do not see them wait for one another. Our times are the sum of the slowest boundaries and not a replay of what the chip would do. When a question is about one part alone, the tool for that part should be used.

## How much of this can be trusted?

Less than the number of digits suggests. It helps to separate three kinds of evidence.

* **Measured.** We ran training steps on an A100 after writing down the predictions. Of $24$ predictions, $19$ were within a factor of $1.15$. We have also compared parts of the method with published measurements of other GPUs and of racks.
* **Solved.** The wires, the arithmetic units and the clock tree come from circuit simulation and from layouts in open design kits. This is good evidence for each circuit, and none for the way in which we have combined them.
* **Assumed.** No chip of ours has been built. The energy of HBM4 and the power of the switches in a rack are scaled from older parts, because nobody has published them.

We have found several large errors by comparing with other tools and with measurements. The largest was in our own reference chip. Its weight loader could not work as drawn, its bus did not fit along the edge of the die, and it assumed typical transistors everywhere. Corrected, it is about half as fast, and this book uses the corrected chip. [Part 3](system) lists the comparisons, including those that failed. Our own tests did not find these errors. A program can agree with itself in thousands of tests and still be wrong.

## Outline

* [**Part 1: Where the Two Ceilings Come From**](chip). What limits the speed of a wire, why delivering a number costs more than using it, and what low-voltage signals are good for.

* [**Part 2: What a Model Asks of a Chip**](model). How often attention, recurrent layers and experts use each byte, and a rule for the chips on which latent attention is worth having.

* [**Part 3: When the Chip Meets the Model**](system). Why a step takes three times longer than its roofline, where the bottleneck goes when it is removed, what changes in a rack, and how wrong the predictions have been.

* [**Walkthrough: Answering a Design Question with VLSR**](vlsr). One question about one chip, from installation to a recommendation.

Each part begins with a question. We suggest that you commit to an answer before reading on. The main text should be readable for an advanced undergraduate. The notes marked *Going deeper* hold the derivations and assumptions that a specialist would ask about, and each part ends with questions that we cannot answer.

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
| $R$, $C$ | Rows and columns of a systolic array (in Part 2, $C$ is also the private bytes of a user, and in Part 3 the time of a step on one chip) |
| $N$ | Number of chips |

The chips called `nw45` and `nw7` are our own designs. They have not been manufactured, so all of their results are computed, as are all results for racks. Results for the A100 and B300 are measured where the text says so.

## Related work

The roofline model was introduced by Williams, Waterman and Patterson<d-cite key="williams2009roofline"></d-cite>, and extended to energy by Choi et al.<d-cite key="choi2013roofline"></d-cite> LLMCompass<d-cite key="llmcompass"></d-cite> models hardware for LLM inference, and TokenJoule<d-cite key="tokenjoule"></d-cite> predicts the energy of GPUs to within $3$ to $7\%$ without being fitted to the workload. The mapper that we use is AccelForge<d-cite key="accelforge"></d-cite>. Omelet<d-cite key="omelet"></d-cite> simulates the traffic between chiplets with links extracted from field solvers, and ATLAS<d-cite key="atlas"></d-cite> simulates accelerators with stacked DRAM and has been checked against a real chip, which we have not been able to do. This book adds a calculation that connects laid-out circuits to a rack of chips, and states the source of each value and the predictions that failed.

### To begin with Part 1, click [here](chip).
