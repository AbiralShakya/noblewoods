---
layout: distill
title: "Rooflines in Time and Energy"
description: "Generating one token requires moving a few gigabytes and performing a few billion multiplications. In this part we compute how long that takes and how much energy it uses, one operation at a time, and follow one of the costs down to a single metal wire."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false

section_number: 1

previous_section_url: ".."
previous_section_name: "Part 0: Introduction"

next_section_url: ../bottlenecks
next_section_name: "Part 2: Bottlenecks"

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
  - name: Counting bytes
  - name: The time roofline
  - subsections:
    - name: "Boundaries"
    - name: "One operation at a time"
    - name: "How loose is the bound?"
  - name: The classic plot
  - name: The energy roofline
  - name: Batching
  - subsections:
    - name: "Dense weights"
    - name: "Experts"
  - name: A single wire
  - subsections:
    - name: "Energy per bit"
    - name: "Delay"
    - name: "Bandwidth"
  - name: A few problems to work
---

This part explains how to compute the time and energy of one decoding step from the shapes of a model and the rates of a chip. Familiarity with matrix multiplication and the transformer is assumed. For a refresher on the latter, see [Part 4 of How to Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/). No knowledge of circuits is needed.

## A small chip

We begin with a chip that is small enough to work out by hand. It has two parts. A **memory** delivers $4$ bytes per cycle, and $8$ **multipliers** each perform one multiply-and-add per cycle. The model is a single $4 \times 4$ matrix. Its $16$ weights are stored in the memory, one byte each.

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

Therefore a roofline contains three numbers. Two belong to the chip: how fast bytes arrive and how fast they can be used. One belongs to the model: how often each byte is used. The rest of this part is about where the three come from on a real chip and a real model.

## Counting bytes

We now replace the small chip and the small matrix with real ones. As a running example, we use the model Qwen4-35B-A3B with $4{,}096$ tokens of context, on a chip called `nw45_vlsr`.<d-footnote>A reference design of ours in an open 45 nm process with two HBM4 stacks. It has not been manufactured, so every number about it is computed. Part 3 compares the method with real hardware.</d-footnote> The model has $40$ layers and activations of width $2{,}048$. In $10$ of the layers the token mixer is attention, and in the other $30$ it is Gated DeltaNet, a recurrent layer whose state has a fixed size. Every layer also has $256$ experts, of which each token uses $8$.

A chip cannot store $35$ billion parameters in the memory on its die. They live in **high-bandwidth memory** (HBM), a stack of DRAM placed beside it. To produce one token, every weight that the token uses must be read from HBM.

A simple example is the experts. Each expert consists of three matrices of size $2048 \times 512$. The weights are stored as INT8, which is one byte each, so one expert occupies

$$3 \times 2048 \times 512\ \text{B} = 3.146\ \text{MB}.$$

A token uses $8$ experts in each of $40$ layers, and therefore reads

$$40 \times 8 \times 3.146\ \text{MB} = 1.007\ \text{GB}$$

of expert weights. The remaining matrices are counted in the same way, using the shapes in the model's configuration file.

| What crosses the HBM pins | GB per token |
|:---|---:|
| Gated DeltaNet projections, 30 layers | 1.011 |
| Experts, 8 per layer | 1.007 |
| Output matrix, 2,048 × 248,320 | 0.510 |
| Mixing of the four residual streams | 0.340 |
| Attention projections, 10 layers | 0.273 |
| Recurrent state, read and written, and key-value cache | 0.138 |
| Shared expert | 0.126 |
| Router and other small items | 0.064 |
| **Total** | **3.469** |

{% details What fraction of the model's parameters does one token use? %}

Everything in the table except the state and the cache is weights, which leaves $3.469 - 0.138 = 3.33$ GB. At one byte per weight this is $3.33$ billion parameters out of $35$ billion, or about $10\%$.

{% enddetails %}

## The time roofline

### Boundaries

On its way from HBM to a multiplier, a weight crosses several places where data can be held up. We call each of them a **boundary**.

{% include viz/path.html %}

A boundary $b$ passes at most $BW_b$ bytes per second. If a step moves $V_b$ bytes across it, then the step needs at least

$$T_b = \frac{V_b}{BW_b}$$

seconds. For example, the two HBM stacks deliver $4.096$ TB/s, so reading the bytes of one token takes at least

$$T_{\text{HBM}} = \frac{3.469\ \text{GB}}{4.096\ \text{TB/s}} = 0.847\ \text{ms}.$$

This means the chip can never generate more than $1/T_{\text{HBM}} = 1{,}181$ tokens per second for a single user, no matter how fast its multipliers are.

The same argument applies to the arithmetic units if we count operations in place of bytes. The chip has two kinds. **Matrix arrays** perform matrix products, and **vector units** perform everything else, such as normalizations, activations and the softmax.

| Boundary | Work per token | Peak rate | $T_b$ (ms) |
|:---|---:|---:|---:|
| Vector units | 0.126 GFLOP | 0.65 TFLOP/s | 0.883 |
| Bus across the die | 3.469 GB | 4.08 TB/s | 0.850 |
| HBM | 3.469 GB | 4.10 TB/s | 0.847 |
| SRAM beside the arrays | 0.571 GB | 1.02 TB/s | 0.558 |
| Matrix arrays | 7.0 GFLOP | 20.9 TFLOP/s | 0.352 |

Notice that the vector units perform only $2\%$ of the arithmetic, yet have the largest $T_b$. The matrix arrays perform the other $98\%$ and have the smallest.

Because all of the boundaries can work at the same time, a natural lower bound on the time of the step is

$$t_{\text{step}} \geq \max_b T_b = 0.883\ \text{ms}.$$

This is the classic **roofline**<d-cite key="williams2009roofline"></d-cite>, applied to every boundary rather than to memory alone.

### One operation at a time

The full simulation gives $t_{\text{step}} = 3.016$ ms, or $332$ tokens per second. Why is this $3.4$ times larger than the bound?

To see this, we return to the small chip and give it two operations. The first is our matrix with one user, which needs $4$ cycles of memory and $2$ of the multipliers. The second has only $4$ weights, but each is used $8$ times, so it needs $1$ cycle of memory and $4$ of the multipliers.

{% include viz/twoops.html %}

In total the memory is needed for $5$ cycles and the multipliers for $6$, so the roofline says $6$. However, the second operation uses the result of the first and cannot begin until it has finished. The first lasts as long as its slowest unit, $4$ cycles, and so does the second. The step takes $8$.

While the first operation waits for memory, half of the multipliers are idle. That time is lost, and the second operation cannot use it later. The roofline misses this because it adds up all of the work first and only then asks which unit is the slowest.

In general, let $t_{i,b}$ be the time that operation $i$ needs on boundary $b$. An operation takes $\max_b t_{i,b}$, and the step takes

$$t_{\text{step}} = \sum_i \max_b\, t_{i,b}.$$

The roofline above computes $\max_b \sum_i t_{i,b}$ instead. The two expressions differ only in the order of the sum and the maximum.

### How loose is the bound?

Writing $T_b = \sum_i t_{i,b}$, we can bound the step from both sides. The maximum of a set of nonnegative numbers is at most their sum, so

$$
\begin{aligned}
\max_b T_b \;&\leq\; \sum_i \max_b\, t_{i,b} \\
&\leq\; \sum_i \sum_b t_{i,b} \\
&=\; \sum_b T_b \\
&\leq\; k \cdot \max_b T_b,
\end{aligned}
$$

where $k$ is the number of boundaries. With $k = 2$, which is the usual case of computation and communication, we recover the well-known fact that the roofline is wrong by at most a factor of $2$. With $k$ boundaries it can be wrong by a factor of $k$.

When is the bound tight? If one boundary is the slowest for every operation, the first inequality becomes an equality. The opposite case requires two things to be true at once: the totals $T_b$ must be similar, and different operations must wait on different boundaries. Both are typical of decoding on a balanced chip, which is where we should be most careful with a statement such as "this model is memory-bound."

Our step has $1{,}433$ operations. Taking the maximum for each one and grouping by the boundary that attains it gives the following.

{% include viz/bound_bars.html %}

{% details Suppose the vector units were infinitely fast. What is the best possible speedup of this step? %}

Operations that wait on the vector units take $0.881$ of the $3.016$ ms. Removing this time entirely leaves $2.135$ ms, a speedup of $1.41\times$. The true speedup is smaller, because each of those operations would then wait on its second-slowest boundary.

{% enddetails %}

## The classic plot

The roofline is usually drawn with FLOP/s against FLOP per byte. Where is that plot here?

Suppose a computation performs $F$ operations and moves $V$ bytes through the memory. Its **operational intensity** is

$$I = \frac{F}{V}\ \ \text{FLOP per byte.}$$

If the chip performs at most $\pi$ operations per second and its memory delivers at most $\beta$ bytes per second, the computation takes at least $\max(F/\pi,\ V/\beta)$ seconds. Dividing $F$ by this time gives the highest rate that it can reach,

$$P = \min(\pi,\ \beta I).$$

This is the same bound as before with $k = 2$ boundaries. The two are equal when $I = \pi/\beta$, which is called the **balance** of the chip. In bf16 our chip has $10.4$ TFLOP/s and $4.096$ TB/s, so its balance is $2.5$ FLOP per byte. An A100 has $312$ TFLOP/s and $2.04$ TB/s, which gives $153$.

The chip decides $\pi$ and $\beta$, and we derive $\beta$ for one boundary later in this part. The model decides $I$. Now, how does it depend on the architecture?

A matrix of $W$ bytes in bf16 holds $W/2$ numbers, and each takes part in one multiplication and one addition. Therefore a weight contributes $1$ FLOP per byte for a single user. A batch of $B$ users shares the weights, but every user has their own keys and values, or their own state. If each user performs $F$ operations and moves $C$ bytes that belong to them alone, then

$$I(B) = \frac{B F}{W + B C} \;\longrightarrow\; \frac{F}{C} \quad \text{as } B \to \infty.$$

Notice that batching removes $W$ but not $C$. For attention over $S$ tokens, both $F$ and $C$ grow with $S$. With four query heads for each key and value head, every byte that is read is used by $4$ operations, so the intensity approaches $4$ for a long context and no batch size can raise it further. Latent attention stores fewer bytes and performs more operations on them, and approaches $30$. A recurrent mixer has a state of fixed size, so its $C$ does not depend on $S$ at all.

{% include viz/classic.html %}

For $16$ users and $4{,}096$ tokens, the four mixers lie between $6$ and $26$ FLOP per byte. On our chip all of them are to the right of the balance point, and the plot says that they are limited by the arrays. On the A100 all of them are to the left, and it says that they are limited by memory. The same model can be on either side, so "attention is memory-bound" is a statement about a model and a chip together.

What does the plot leave out? Gated DeltaNet performs $1.34$ million elementwise operations per token, against $0.08$ million for grouped attention with $1{,}024$ tokens. These run on the vector units and appear on neither axis. In the table above they take $2.06\ \mu$s of vector time beside $2.78\ \mu$s on the arrays, which is too much to ignore. This is the reason that we keep one bound for every boundary.

{% details A looped model runs the same block twice. How does its intensity change? %}

If the weights do not fit on the chip, the second pass must read them again. The operations and the bytes both double, so $I$ is unchanged and the step takes twice as long. What the loop saves is storage, not traffic. If the block did fit in SRAM, the second pass would read nothing from HBM and $I$ would double.

{% enddetails %}

## The energy roofline

Boundaries overlap in time, but not in energy. Every bit that moves must be paid for, whether or not another part of the chip was waiting for it. If moving one bit across boundary $b$ costs $e_b$ joules, then the energy of a step is<d-footnote>The first extension of the roofline to energy is due to Choi et al. in 2013.</d-footnote>

$$E_{\text{step}} = \underbrace{\sum_b 8\,V_b\,e_b}_{\text{moving and computing}} + \underbrace{P_{\text{on}}\,t_{\text{step}}}_{\text{being switched on}}.$$

The second term is the power $P_{\text{on}}$ that is drawn even when nothing happens, multiplied by the length of the step. For our chip $P_{\text{on}} = 31$ W. Most of it is the HBM standing by, and the rest is mostly current that leaks through transistors that are switched off.<d-footnote>The standby power of the two stacks is 21.6 W. We scaled it from HBM3, since no manufacturer has published a figure for HBM4.</d-footnote>

As a concrete example, reading one bit from the HBM device costs $e_{\text{HBM}} = 2.62$ pJ. For one token,

$$8 \times 3.469\ \text{GB} \times 2.62\ \text{pJ} = 72.7\ \text{mJ}.$$

The simulation gives $83.4$ mJ, since it also counts the cost of opening rows inside the DRAM. The second term of the equation is $30.9\ \text{W} \times 3.016\ \text{ms} = 93\ \text{mJ}$. Adding the other boundaries gives $260$ mJ for the token.

{% include viz/energy_bars.html %}

Switching the multipliers and adders accounts for only $4\%$ of the energy, or $18\%$ if we include the clocks that drive them. So where does the energy go? Consider a single weight. Bringing its byte from HBM to an array costs $34$ pJ in total.<d-footnote>This is the sum of the DRAM device, its attachment, the memory controller and the bus, divided by 3.469 GB.</d-footnote> Using it in one multiply-and-add costs $2.3$ pJ. For a single user each weight is used exactly once before it is discarded, so delivering a weight costs about $15$ times more than using it.

The second term also connects the two rooflines. Since $P_{\text{on}}\,t_{\text{step}}$ grows with time, any change that shortens the step saves energy, even if it moves exactly the same bytes.

{% details How many times must each weight be used before arithmetic costs as much energy as delivery? %}

We need $n \cdot 2.3\ \text{pJ} = 34\ \text{pJ}$, which gives $n \approx 15$. A weight can be reused by multiplying it with the activations of several users while it is on the chip, so a dense model reaches this point with a batch of about $15$.

{% enddetails %}

## Batching

### Dense weights

Suppose the chip serves $B$ users at once. A dense weight matrix is read once and multiplied by the activations of all $B$ users. Its cost per token is therefore divided by $B$.

### Experts

Experts do not divide so easily, because each user chooses their own. How many different experts does a batch read?

Assume that each user picks $8$ of the $256$ experts uniformly at random.<d-footnote>Trained routers favor some experts over others, which increases sharing. The uniform case is therefore pessimistic.</d-footnote> The probability that one user does not pick a given expert is $1 - 8/256 = 31/32$. The users choose independently, so the probability that nobody picks it is $(31/32)^B$. By linearity of expectation, the number of distinct experts that must be read is

$$D(B) = 256\left(1 - \left(\frac{31}{32}\right)^{B}\right).$$

For $B = 1$ this gives $D = 8$, as it should. For $B = 16$ the users make $128$ choices in total and $D(16) = 102$, so each expert that is read serves only $128/102 = 1.26$ choices.

There is also data that belongs to one user only. In every step a user reads and writes $126$ MB of recurrent state and reads $42$ MB of keys and values. No amount of batching reduces this. Putting the three together, the traffic of a step is

$$V_{\text{HBM}}(B) = \underbrace{2.32\ \text{GB}}_{\text{dense}} + \underbrace{40 \times 3.146\ \text{MB} \times D(B)}_{\text{experts}} + \underbrace{0.168\ \text{GB} \times B}_{\text{private}}.$$

{% include viz/batch.html %}

We can check this formula, which uses only shapes from the configuration file, against the bytes counted operation by operation in the simulation.

| Users | Formula (GB) | Simulation (GB) | Difference |
|---:|---:|---:|---:|
| 1 | 3.50 | 3.47 | +1% |
| 4 | 6.84 | 6.84 | 0% |
| 16 | 17.84 | 18.25 | −2% |
| 64 | 41.1 | 46.5 | −12% |

The expert term agrees exactly. At $64$ users the intermediate results no longer fit in on-chip memory and begin to travel to HBM, which the formula does not include.

With $16$ users the chip generates $624$ tokens per second at $123$ mJ each. Compared with one user, this is $1.9$ times the speed at half the energy.

{% details At what batch size does a layer read 90% of its experts? %}

We need $(31/32)^B = 0.1$, so

$$B = \frac{\ln 0.1}{\ln(31/32)} = 72.5.$$

With $73$ users, $90\%$ of the experts are read. Beyond this point a mixture of experts begins to batch like a dense model.

{% enddetails %}

{% details With 16 users, expert reads take 8.70 ms for 12.83 GB. What fraction of the peak HBM bandwidth is this? %}

The rate is $12.83\ \text{GB} / 8.70\ \text{ms} = 1.47$ TB/s, which is $36\%$ of $4.10$ TB/s. In our memory model each expert is spread over the channels in stripes of $256$ bytes, and every stripe is charged for opening a DRAM row. A stack can open only so many rows per second, so short stripes leave the pins waiting.

{% enddetails %}

## A single wire

So far $BW_b$ and $e_b$ have been given. Now, where do they come from? We will derive both for one boundary, the **bus** that carries weights from the HBM controllers at the edge of the die to the arrays.

The bus is a set of parallel wires on the eighth metal layer, each $7.25$ mm long. A wire is described by two numbers: its resistance $r = 187.5\ \Omega$ per millimeter and its capacitance $c = 157$ fF per millimeter. Both are determined by the width, thickness and spacing of the metal.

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

### Bandwidth

The bus consists of $51{,}232$ such wires.<d-footnote>This is too many. At their present spacing they would take 41 mm side by side, and the die is 29 mm wide. We found this after the design was finished and are correcting it.</d-footnote> Each carries one bit per cycle at $637$ MHz, so

$$BW_{\text{bus}} = \frac{51{,}232 \times 637\ \text{MHz}}{8\ \text{bits per byte}} = 4.08\ \text{TB/s},$$

which is the value we used in the first table.

The number of wires is limited by the length of the edge that they cross, while the number of multipliers is limited by the area of the die. If both sides of a square die are doubled, there is room for four times the multipliers but only twice the wires. This is the reason that bandwidth, rather than arithmetic, is usually what runs out.

{% details An SRAM read beside the arrays costs 0.220 pJ per bit, of which the memory itself accounts for 0.121 pJ. What is the rest? %}

The rest is wire. The SRAM is built from many small memories, and the remaining $0.099$ pJ per bit is spent in the tree of wires that connects them to the array. Almost half of the energy of an SRAM access goes into travelling.

{% enddetails %}

## A few problems to work

{% details **Question 1 [an A100]:** An A100 reads HBM at 2.04 TB/s. Give an upper bound on its speed for one user of this model. %}

Assuming the same INT8 weights, $T_{\text{HBM}} = 3.469\ \text{GB} / 2.04\ \text{TB/s} = 1.70$ ms, so the A100 generates at most $588$ tokens per second. By the argument above, the true value may be several times smaller.

{% enddetails %}

{% details **Question 2 [tightness]:** Construct a step with $k$ boundaries for which $t_{\text{step}} = k \cdot \max_b T_b$. %}

Take $k$ operations, where operation $i$ needs only boundary $i$ for one second. Then $T_b = 1$ for every boundary, so $\max_b T_b = 1$. Each operation takes one second, so the step takes $k$ seconds.

{% enddetails %}

{% details **Question 3 [long wires]:** At what length would the bus fail to meet its cycle without repeaters, ignoring the driver? %}

We need $11.2\ \text{ps} \times L^2 = 670$ ps, which gives $L = \sqrt{670/11.2} = 7.7$ mm. Our wire of $7.25$ mm is only just below this, before the driver is counted.

{% enddetails %}

{% details **Question 4 [energy and speed]:** A change to the chip makes the step 20% shorter for one user, but increases the energy of moving and computing by 5%. Does the energy per token rise or fall? %}

The step uses $93$ mJ for being switched on and $260 - 93 = 167$ mJ for moving and computing. After the change these are $0.8 \times 93 = 74$ mJ and $1.05 \times 167 = 175$ mJ, for a total of $249$ mJ. The energy falls by $4\%$.

{% enddetails %}

### That's it for Part 1! For Part 2, where we change the chip and watch the bottleneck move, click [here](../bottlenecks).
