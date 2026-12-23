---
layout: distill
title: "Where the Two Ceilings Come From"
description: "Two numbers on a roofline belong to the chip: how fast bytes arrive and how fast they can be used. In this part we derive both from the wires, the multipliers and the memory they are built from, and find that carrying a number costs far more than multiplying it."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false

section_number: 1

previous_section_url: ..
previous_section_name: "Part 0: Introduction"

next_section_url: ../model
next_section_name: "Part 2: The Model"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba

toc:
  - name: The path of a weight
  - name: A single wire
  - subsections:
    - name: "Energy per bit"
    - name: "Delay"
    - name: "Low swing"
    - name: "Bandwidth"
  - name: Delivering and using
  - name: Systolic arrays
  - subsections:
    - name: "Partial sums"
    - name: "Loading weights"
    - name: "The best height"
    - name: "Overlapping blocks"
  - name: What we cannot answer yet
  - name: A few problems to work
---

{% include viz/guess_chip.html %}

In [Part 0](..) the small chip had a memory of $4$ bytes per cycle and $8$ multipliers. We chose these numbers. A real chip has numbers of the same kind, and somebody had to choose them too, but not freely. This part explains what limits the choice.

As a running example we use a chip called `nw45_vlsr`.<d-footnote>A reference design of ours in an open 45 nm process with two HBM4 stacks. It has not been manufactured, so every number about it is computed. Part 3 compares the method with real hardware.</d-footnote> Familiarity with resistance and capacitance is enough. For readers who design circuits, the assumptions behind each number are in the notes marked *Going deeper*.

## The path of a weight

A chip cannot store billions of weights on its die. They live in **high-bandwidth memory** (HBM), a stack of DRAM placed beside it. On its way from there to a multiplier, a weight crosses several places where data can be held up. We call each of them a **boundary**.

{% include viz/path.html %}

Each boundary has two numbers of its own, a rate and an energy for every bit. On the small chip there was only one memory rate. On a real chip the slope of the roofline is set by the slowest of these boundaries. We now take one of them apart.

## A single wire

The **bus** carries weights from the HBM controllers at the edge of the die to the multipliers. We will derive its rate and its energy.

It is a set of parallel wires on the eighth metal layer, each $7.25$ mm long. A wire is described by two numbers: its resistance $r = 187.5\ \Omega$ per millimeter and its capacitance $c = 157$ fF per millimeter. Both are determined by the width, thickness and spacing of the metal.

### Energy per bit

Sending a new value along a wire of length $L$ charges or discharges its capacitance $cL$ through a voltage $V$. Each such change costs $\frac{1}{2}cLV^2$. If the data is random, the next bit differs from the current one half of the time, so the expected energy per bit is

$$
\begin{aligned}
e_{\text{wire}} &= \frac{1}{2} \cdot \frac{1}{2}\, c L V^2 \\
&= \frac{1}{4} \times 157\ \tfrac{\text{fF}}{\text{mm}} \times 7.25\ \text{mm} \times (1.1\ \text{V})^2 \\
&= 0.34\ \text{pJ}.
\end{aligned}
$$

The transistors that drive the wire add their own capacitance, which raises the estimate to $0.40$ pJ. A circuit simulation gives $0.44$ pJ.<d-footnote>The remaining 10% is current that flows directly from supply to ground for an instant while a gate switches. At the doubled clock that the bus uses, the figure is 0.46 pJ.</d-footnote> Notice that the energy is proportional to the length. Data that travels twice as far costs twice as much.

### Delay

A wire does not switch all at once. When its driver turns on, charge flows in at the near end and has to fill the nearby pieces of wire before it can reach the ones further along. Doubling the length doubles the charge that is needed, and it also doubles the resistance that the charge must flow through. The delay therefore grows with $L^2$. Solving for the time at which the far end reaches half of the supply gives

$$t_{\text{wire}} \approx 0.38\, r c L^2 = 11.2\ \text{ps} \times \left(\frac{L}{1\ \text{mm}}\right)^2.$$

For $L = 7.25$ mm this is $588$ ps. Is that fast enough? One cycle of the bus lasts $1{,}569$ ps. The latches at the two ends take $282$ ps of it, and wires and gates on a slow chip can take $1.92$ times as long as typical ones, so the wire may use at most

$$\frac{1{,}569 - 282}{1.92} \approx 670\ \text{ps}.$$

This leaves almost nothing for the transistor that drives the wire. Luckily, there is a simple remedy. If the wire is cut into $m$ equal pieces with an amplifier, or **repeater**, between them, each piece has $1/m^2$ of the delay and there are $m$ of them. The total wire delay falls by a factor of $m$ and becomes proportional to $L$ rather than $L^2$, at the price of a small delay in each repeater.

{% include viz/charge.html %}

Our bus places a small repeater every $2$ mm. In simulation this takes $75$ ps per millimeter, or $544$ ps in total. This is under $670$ ps, but only because we assumed that the neighbouring wires are quiet. If they switch in the opposite direction at the same moment, the charge between the wires must be moved twice. On a slow chip the bus then needs between $1{,}465$ and $1{,}581$ ps in simulation, and only $1{,}287$ ps are available. The design does not work as it stands. Larger repeaters fix it, for about $4\%$ more energy in the bus, and the numbers in this book will be updated when that change is made.

### Low swing

The energy of the wire is $\frac{1}{4} c L V^2$. The length and the capacitance are given. What about the voltage?

A wire that switches between $0$ and the full supply is easy to receive. Any inverter can tell a $1$ from a $0$. But the receiver does not need that much. If the two levels are only $0.3$ V apart, a circuit that compares the wire with a reference voltage can still tell them apart. A wire that is used in this way is called **low-swing**, and it needs two new parts:

1. A **driver** that moves the wire by only $V_{\text{sw}}$ in place of the full $V$.
2. A **comparator** at the far end, which decides in every cycle whether the wire is above or below the reference, and restores the full level.

Less charge moves, so each change costs less. If the charge is still taken from the full supply, the energy falls in proportion to the swing:

$$e_{\text{low}} = \tfrac{1}{4}\, c L V V_{\text{sw}} + e_{\text{compare}}.$$

The second term is the price. The comparator is clocked in every cycle, whether or not the bit has changed.

{% include viz/lowswing.html %}

Therefore low swing pays off for a wire that is long and busy. If the wire is short, there is little charge to save. If it is quiet, the comparator works for nothing.

#### Where chips cannot do without it

There is a second reason for low swing, and it is often the stronger one. Some wires are driven by something so weak that waiting for a full swing would take too long.

* **The bit lines of an SRAM.** A single cell, made from the smallest transistors on the chip, must pull down a wire that it shares with hundreds of other cells.<d-footnote>TSMC's 2 nm SRAM connects 512 cells to each bit line (ISSCC 2025, paper 29.1).</d-footnote> The memory does not wait for this. After the wire has moved by about $0.1$ V, a **sense amplifier** decides. Every SRAM in this book works in this way.
* **The bit lines of a DRAM.** A cell is a tiny capacitor, and opening it shares its charge with a much larger wire. The wire moves only slightly, whatever we do. Here low swing is not a choice.
* **The pins of HBM.** Thousands of signals leave the package of the memory at the same time, and each of them is millimeters long. Samsung's HBM4 drives them from a supply of $0.4$ V, while its core runs at $1.05$ V.<d-cite key="joo2026hbm4"></d-cite>
* **Long links across a die.** In a $90$ nm process, a pair of wires $10$ mm long was measured at $28$ fJ per bit and millimeter.<d-cite key="mensink2010"></d-cite> Our full-swing bus in $45$ nm uses $59$.

#### Does our bus need it?

Our bus is long and busy, so it looks like a good case. In circuit simulation, low swing uses half of the energy at $7.25$ mm. There are two problems.

The first is time. The bus runs at twice the clock of the arrays. In the slow corner, the far end has moved so little by the time it is read that only $23$ mV of margin remains.<d-footnote>The comparator itself has a random offset, which has to fit within the margin for every one of 51,232 wires.</d-footnote> Splitting the wire into two stages restores the margin. It also adds a second comparator, and the saving falls from one half to about one quarter.

The second is space. A small signal is easily disturbed by its neighbours, so every wire needs a grounded shield beside it. The bus would need $102{,}464$ tracks, and the metal layer has $36{,}108$.

The bus takes $4.7\%$ of the energy of a token in this run.<d-footnote>Qwen3-8B with 16 users and 4,096 tokens of context.</d-footnote> A quarter of that is about $1\%$. We keep the full swing. The circuit works as intended, but the energy is elsewhere, and we must find out where.


### Bandwidth

The bus consists of $51{,}232$ such wires.<d-footnote>This is too many. At their present spacing they would take 41 mm side by side, and the die is 29 mm wide. We found this after the design was finished and are correcting it.</d-footnote> Each carries one bit per cycle at $637$ MHz, so

$$BW_{\text{bus}} = \frac{51{,}232 \times 637\ \text{MHz}}{8\ \text{bits per byte}} = 4.08\ \text{TB/s},$$

which is the value in the figure at the start of this part.

The number of wires is limited by the length of the edge that they cross, while the number of multipliers is limited by the area of the die. If both sides of a square die are doubled, there is room for four times the multipliers but only twice the wires. This is the reason that bandwidth, rather than arithmetic, is usually what runs out.

{% details Going deeper: an SRAM read beside the arrays costs 0.220 pJ per bit, of which the memory itself accounts for 0.121 pJ. What is the rest? %}

The rest is wire. The SRAM is built from many small memories, and the remaining $0.099$ pJ per bit is spent in the tree of wires that connects them to the array. Almost half of the energy of an SRAM access goes into travelling.

{% enddetails %}

## Delivering and using

Consider a single weight. How much energy does it take to bring its byte from HBM to an array, and how much to use it?

Adding the DRAM device, its attachment, the memory controller and the bus gives $34$ pJ. Using it in one multiply-and-add costs $2.3$ pJ. For a single user each weight is used exactly once before it is discarded, so delivering a weight costs about $15$ times more than using it.

The gap is a consequence of distance. A multiplier is a few micrometers wide, and its wires are as short. The weight has come from another chip.

{% details How many times must each weight be used before arithmetic costs as much energy as delivery? %}

We need $n \cdot 2.3\ \text{pJ} = 34\ \text{pJ}$, which gives $n \approx 15$. A weight can be reused by multiplying it with the activations of several users while it is on the chip, so a dense model reaches this point with a batch of about $15$.

{% enddetails %}

{% details Going deeper: how good are these energies? %}

| Number | Where it comes from | Known error |
|:---|:---|:---|
| Bus, 0.44 pJ per bit | Circuit simulation of the wire and its repeaters | The hand formula is 9% low |
| INT8 multiply-and-add, 2.3 pJ | A layout in the open 45 nm library, with its clock | About 2.1 times a scaled published value, partly unexplained. Glitches, about 1.4 pJ more, are left out |
| HBM4 device, 2.62 pJ per bit | Scaled from estimates for HBM3 | Unknown. No measurement has been published |
| HBM controller | A layout, measured with few requests waiting | Probably too high for long reads |

Each block was laid out at a single clock and supply. We therefore know one point of the trade between its speed and its energy, and not the curve. A designer would choose the point.

{% enddetails %}

## Systolic arrays

The other ceiling of the roofline is the number of multipliers. Ours are arranged in arrays. A **systolic array** is a grid of cells, each of which performs one multiply-and-add per cycle and passes its result to a neighbor. In a **weight-stationary** array, a block of weights is loaded into the grid and stays there. Activations enter from the left, and partial sums travel down the columns.

{% include viz/array.html %}

Our chip has $32{,}768$ cells in total. The **array shape problem** is to divide them into arrays of $R$ rows and $C$ columns so that as many cells as possible are busy.

### Partial sums

Let $W$ be a weight matrix with an inner dimension $K$ that is much larger than $R$. Each output is a sum of $K$ products, but a column can only add $R$ of them at a time. The sum must therefore be built in $K/R$ blocks. For each block, the partial sum of every column is read from SRAM and written back afterwards. A partial sum is $4$ bytes, so this is $8$ bytes for every $R$ multiplications.

If all $32{,}768$ cells are busy, the SRAM must provide $32{,}768 \times 8/R$ bytes per cycle. Ours provides $3{,}213$. The array can only be kept busy if

$$
\begin{aligned}
\frac{8 \times 32{,}768}{R} &\leq 3{,}213 \\
R &\geq 82.
\end{aligned}
$$

### Loading weights

This suggests making $R$ as large as possible. However, the weights of a block must be loaded before it can be used, at $32$ rows per cycle in our design, which takes $R/32$ cycles. A second set of registers allows the next block to be loaded while the current one is computing, so loading only costs time when it takes longer than the computation.

How long does a block compute? A block that is used by $n$ tokens is busy for $n$ cycles, one for each. For a dense matrix with $64$ users we have $n = 64$, and loading is hidden easily. For an expert it is not. As Part 2 explains, an expert that is read for $64$ users serves only $n \approx 2$ of them.

### The best height

Combining the two, a block that serves $n$ tokens occupies the array for

$$\max\left(n,\; \frac{R}{32},\; \frac{82\,n}{R}\right)\ \text{cycles},$$

of which $n$ are useful. The second term grows with $R$ and the third falls with $R$, so the best height is where they are equal:

$$\frac{R}{32} = \frac{82\,n}{R} \implies R^\star = \sqrt{32 \times 82 \times n} \approx 51\sqrt{n}.$$

This holds when $n$ is small. For $n \geq 3$ there is a range of heights at which every cell is busy.

{% include viz/rows.html %}

An expert layer therefore prefers about $51$ rows with one user and $72$ rows with $64$ users, while a dense layer prefers at least $82$. No single height is best for every layer. The table gives the speed of the full model for several shapes with the same total number of cells.

| Array | 1 user | 16 users | 64 users |
|:---|---:|---:|---:|
| 32 × 32 | 336 | 498 | 577 |
| 64 × 32 | **345** | **625** | 774 |
| 64 × 64 | 332 | 624 | 779 |
| 128 × 64 | 281 | 601 | **807** |
| 256 × 128 | 175 | 454 | 654 |

*Tokens per second, Qwen4-35B-A3B.* As predicted, $64$ rows are best when experts dominate, and taller arrays catch up as the batch grows.<d-footnote>The advantage of 128 rows at 64 users is only 4%, which is within the error of the model.</d-footnote>

What about reading the prompt? In **prefill** all tokens of the prompt are processed together. With a prompt of $4{,}096$ tokens, an expert serves $n = 4{,}096 \times 8/256 = 128$ of them on average. Loading is now hidden completely, and only the condition $R \geq 82$ remains. Indeed, going from $64 \times 64$ to $128 \times 64$ makes prefill $12\%$ faster, while it makes decoding $15\%$ slower for one user.

### Overlapping blocks

After its last activation enters, an array needs time for the results to leave. For an $R \times C$ array this **drain** takes $R + C - 2$ cycles, which is $126$ for our $64 \times 64$ array. Most blocks in this model compute for between $1$ and $64$ cycles, so waiting for every drain would leave the array mostly empty. Instead, the next block can start while the last one is still draining. In simulation this overlap makes the model $17$ times faster for one user and $6$ times faster for $64$.<d-footnote>The second set of weight registers is what makes the overlap possible. On its own, with the array still draining after every block, it improves the speed by only 1%.</d-footnote>

<div class="vz-fix" markdown="1">
**This section is being corrected.** Our simulation starts a new block of weights every few cycles. Afterwards we checked this at the level of single registers. If each row of weights is written to the whole width of the array at once, as the design file says, the next block cannot start for $95$ cycles, or some cells would multiply with the wrong weights. A second register in each cell does not solve this. The speeds in the table above, and every speed for `nw45_vlsr` in this book, are therefore too high. For $16$ users the correct value may be closer to $93$ than to $624$ tokens per second. We are comparing three ways to load the weights and will replace the numbers.
</div>

{% details Partial sums are usually stored in 32 bits. How many bits does a column of 64 INT8 cells need? %}

If the inputs are clipped to $\pm 127$, the magnitude of a sum of $64$ products is at most

$$64 \times 127 \times 127 = 1{,}032{,}256 < 2^{20}.$$

With one more bit for the sign, $21$ bits are enough, and the other $11$ are never used. Removing them does not change any result. In simulation it reduces the area of the arrays by $23\%$ and the energy per token by $3\%$.

{% enddetails %}

## What we cannot answer yet

- **What does the curve look like?** Each of our blocks has been laid out at one speed. A slower multiplier could use less energy, and a lower supply could reduce leakage. We do not know where on the curve our design sits.
- **How much does HBM4 really use?** It is the largest single item in the energy of a token, and we scaled it from the previous generation.
- **Which of these conclusions survive at 3 nm?** Transistors have improved faster than wires. The argument that delivery costs more than arithmetic should become stronger, but we have only checked it down to $7$ nm.

## A few problems to work

{% details **Question 1 [long wires]:** At what length would the bus fail to meet its cycle without repeaters, ignoring the driver? %}

We need $11.2\ \text{ps} \times L^2 = 670$ ps, which gives $L = \sqrt{670/11.2} = 7.7$ mm. Our wire of $7.25$ mm is only just below this, before the driver is counted.

{% enddetails %}

{% details **Question 2 [a faster loader]:** A design loads 64 rows of weights per cycle in place of 32. What is the best height for a block that serves one token, and what fraction of the cells is busy? %}

Setting $R/64 = 82n/R$ with $n = 1$ gives $R^\star = \sqrt{64 \times 82} = 72$ rows. The block occupies the array for $72/64 = 1.13$ cycles, of which $1$ is useful, so $88\%$ of the cells are busy.

{% enddetails %}

{% details **Question 3 [a shorter bus]:** Suppose the arrays could be placed so that the bus is only 3 mm long. Would low swing be worth considering? %}

Hardly. The two kinds of bus use the same energy at $2.8$ mm, so at $3$ mm almost nothing is saved. A shorter bus is the better change in any case, since it reduces the full-swing energy by a factor of $7.25/3 = 2.4$ without a comparator.

{% enddetails %}

### That's it for Part 1! For Part 2, where we turn to the model, click [here](../model).
