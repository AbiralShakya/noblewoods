---
layout: distill
title: "When the Chip Meets the Model"
description: "A roofline assumes that every unit works all of the time. On a real chip units wait for one another. In this part we find out how long they wait, where the limit goes when one of them is improved, what changes with many chips, and how wrong our own predictions have been."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false

section_number: 3

previous_section_url: ../model
previous_section_name: "Part 2: The Model"

next_section_url: ../vlsr
next_section_name: "Walkthrough"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba

toc:
  - name: Time
  - subsections:
    - name: "Adding up the work"
    - name: "One operation at a time"
    - name: "How loose is the bound?"
  - name: Energy
  - name: Removing a bottleneck
  - name: Everything that is not a matrix product
  - subsections:
    - name: "The cost of one kernel"
    - name: "Why the residual stream is wide"
  - name: Many chips
  - subsections:
    - name: "The crossover"
    - name: "Splitting by expert"
  - name: Powered links
  - name: Switches or neighbours
  - name: How wrong is it?
  - subsections:
    - name: "Blind tests"
    - name: "What the misses showed"
    - name: "What has been checked"
  - name: What we cannot answer yet
  - name: A few problems to work
---

{% include viz/guess_system.html %}

Part 1 gave us the chip and Part 2 gave us the model. If a roofline were the whole story, one division would now tell us the speed. In this part we do that division, compare it with a simulation, and find that it is wrong by more than a factor of three. Most of what follows is about that factor.

We continue with Qwen4-35B-A3B and `nw45_vlsr`. All results for our own chips are modelled at a fixed temperature of 25 °C, with $4{,}096$ tokens of context unless stated otherwise, and they share the error in weight loading that is described at the end of Part 1.

## Time

### Adding up the work

A boundary $b$ passes at most $BW_b$ bytes per second. If a step moves $V_b$ bytes across it, then the step needs at least

$$T_b = \frac{V_b}{BW_b}$$

seconds. For example, one token of Qwen4-35B-A3B moves $3.469$ GB, as we counted in Part 2, and the two HBM stacks deliver $4.096$ TB/s, so reading it takes at least

$$T_{\text{HBM}} = \frac{3.469\ \text{GB}}{4.096\ \text{TB/s}} = 0.847\ \text{ms}.$$

This means the chip can never generate more than $1/T_{\text{HBM}} = 1{,}181$ tokens per second for a single user, no matter how fast its multipliers are.

The same argument applies to the arithmetic units if we count operations in place of bytes. The chip has two kinds. **Matrix arrays** perform matrix products, and **vector units** perform everything else, such as normalizations, activations and the softmax.

| Boundary | Work per token | Peak rate | $T_b$ (ms) |
|:---|---:|---:|---:|
| Bus across the die | 3.469 GB | 1.13 TB/s | 3.08 |
| SRAM beside the arrays | 0.581 GB | 0.34 TB/s | 1.71 |
| Vector units | 0.126 GFLOP | 0.07 TFLOP/s | 1.70 |
| HBM | 3.469 GB | 4.10 TB/s | 0.85 |
| Matrix arrays | 7.0 GFLOP | 10.3 TFLOP/s | 0.68 |

The rates of the two arithmetic units are averages over the operations of this model.<d-footnote>The vector units reach 0.34 TFLOP/s on multiply-adds. Exponentials, divisions and conversions are several times slower. The arrays reach 10.9 TFLOP/s in INT8 and less in bf16, which attention uses.</d-footnote> Notice that the vector units perform only $2\%$ of the arithmetic, yet need more than twice as long as the matrix arrays, which perform the other $98\%$. Notice also that the bus is the slowest of all. The HBM can deliver data almost four times faster than the wires on the die can carry it away.

Because all of the boundaries can work at the same time, a natural lower bound on the time of the step is

$$t_{\text{step}} \geq \max_b T_b = 3.08\ \text{ms}.$$

This is the classic **roofline**<d-cite key="williams2009roofline"></d-cite>, applied to every boundary rather than to memory alone.

### One operation at a time

The full simulation gives $t_{\text{step}} = 8.41$ ms, or $119$ tokens per second. Why is this $2.7$ times larger than the bound?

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

Our step has $1{,}393$ operations. Taking the maximum for each one and grouping by the boundary that attains it gives the following.

{% include viz/bound_bars.html %}

The matrix arrays had the smallest $T_b$ of all, and yet the step waits on them for $75\%$ of its time! The reason is the one we found in [Part 1](../chip). With one user, every block of weights serves a single token, and the block occupies the array for the $8$ cycles that it takes to load the next one. The arrays are slow here because they are being refilled, and not because there is much to multiply. A roofline that counts only multiplications cannot see this.

{% details Suppose the vector units were infinitely fast. What is the best possible speedup of this step? %}

Operations that wait on the vector units take $1.70$ of the $8.41$ ms. Removing this time entirely leaves $6.71$ ms, a speedup of $1.25\times$. The true speedup is smaller, because each of those operations would then wait on its second-slowest boundary.

{% enddetails %}

## Energy

Boundaries overlap in time, but not in energy. Every bit that moves must be paid for, whether or not another part of the chip was waiting for it. If moving one bit across boundary $b$ costs $e_b$ joules, then the energy of a step is<d-footnote>The first extension of the roofline to energy is due to Choi et al. in 2013.</d-footnote>

$$E_{\text{step}} = \underbrace{\sum_b 8\,V_b\,e_b}_{\text{moving and computing}} + \underbrace{P_{\text{on}}\,t_{\text{step}}}_{\text{being switched on}}.$$

The second term is the power $P_{\text{on}}$ that is drawn even when nothing happens, multiplied by the length of the step. For our chip $P_{\text{on}} = 32.5$ W. Most of it is the HBM standing by, and the rest is mostly current that leaks through transistors that are switched off.<d-footnote>The standby power of the two stacks is 21.6 W. We scaled it from HBM3, since no manufacturer has published a figure for HBM4.</d-footnote>

As a concrete example, reading one bit from the HBM device costs $e_{\text{HBM}} = 2.62$ pJ. For one token,

$$8 \times 3.469\ \text{GB} \times 2.62\ \text{pJ} = 72.7\ \text{mJ}.$$

The simulation gives $78.3$ mJ, since it also counts the cost of opening rows inside the DRAM. The second term of the equation is $32.5\ \text{W} \times 8.41\ \text{ms} = 274\ \text{mJ}$, more than everything else together. Adding the clocks and the other boundaries gives $502$ mJ for the token.

{% include viz/energy_bars.html %}

Switching the multipliers and adders accounts for only $5\%$ of the energy, or $25\%$ if we include the clocks that drive them.

The second term also connects the two rooflines. Since $P_{\text{on}}\,t_{\text{step}}$ grows with time, any change that shortens the step saves energy, even if it moves exactly the same bytes.

## Removing a bottleneck

The first version of our chip generated $624$ tokens per second for $16$ users of Qwen4-35B-A3B. That chip could not have been built. The figure below corrects one assumption at a time, and names the boundary that the most time is spent waiting on after each one. The last step is a change to the design.

{% include viz/ladder.html %}

Most corrections made the chip slower, but two made it faster. We had assumed that the experts of a layer are first copied into SRAM. For $16$ users that is $321$ MB, on a die with $19$ MB. When the experts are instead read while the arrays multiply, the space is not needed and the waiting overlaps. The other one concerns attention. Our schedule needed more SRAM than there was, and loaded some keys and values twice. Working through the keys in blocks that fit avoids this. It matters little here, but makes the denser Qwen3-8B $14\%$ faster.

The largest correction is the one for slow transistors. Transistors differ from chip to chip, and a design must work on the slowest ones that are sold, at a low supply voltage and a high temperature. There the clock is $1.9$ times slower than for a typical chip, and nearly all of the step slows down with it.

This factor deserves a closer look, because we had mixed two kinds of transistor. The $1.9$ comes from our simulation of the bus, which uses fast transistors with a low threshold. The library in which the arrays were laid out behaves like transistors with a high threshold, and there the slowest corner is $3$ to $3.5$ times slower. We then routed the slowest blocks again for that corner, with one more register in the bf16 multiplier and in the vector units. We also paid for three things that had been free: an SRAM cell that can be read in every corner, the circuit that sends $8$ Gb/s down each wire to the HBM, and the shifters between two supply voltages. For $16$ users this chip gives $308$ tokens per second in place of $314$, at $199$ mJ in place of $180$. The speed survives, since two errors nearly cancel. The energy does not.<d-footnote>It fits on the die only with a different kind of array, made of 8 × 8 tiles that each compute a dot product. The numbers in the rest of the book leave these costs out.</d-footnote>

Now consider the change of design. A step takes $51.0$ ms with arrays of $64$ rows, and operations that wait on the SRAM beside the arrays account for $18.8$ ms of it. Arrays of $128$ rows read and write their partial sums half as often, so we might expect to remove half of this time:

$$51.0 - \frac{18.8}{2} = 41.6\ \text{ms},$$

which is $385$ tokens per second. The simulation gives only $361$. Why is the estimate too high?

Suppose an operation needs $10$ µs of the SRAM and $6$ µs of the arrays. Before the change it takes $\max(10, 6) = 10$ µs. Afterwards it takes $\max(10/2, 6) = 6$ µs, not $5$ µs. In general, making boundary $b$ faster by a factor of $s$ changes the time of an operation to

$$\max\left(\frac{t_{i,b}}{s},\; \max_{c \neq b} t_{i,c}\right).$$

The estimate above is Amdahl's law, which ignores the second term. It is therefore an upper bound on the speedup.

Notice one more thing. For one user the chip waits on its arrays, for $64$ users on the SRAM beside them, and for $16$ on both about equally. A chip does not have a bottleneck on its own. It has one for a given model, batch and context.

{% details With 64 users, a step takes 167.3 ms and waits on the SRAM for 75.8 ms. Predict the speed with arrays of 128 rows. %}

Halving the wait gives

$$167.3 - \frac{75.8}{2} = 129.4\ \text{ms},$$

or $495$ tokens per second. The simulation gives $462$. As before, some operations are then held back by the arrays.

{% enddetails %}

## Everything that is not a matrix product

On a real GPU there is another source of lost time, and it is the largest one in training. The measurements in this section are from one NVIDIA A100 running PyTorch 2.14 in eager mode with bf16 autocast and FlashAttention-2.

As a running example, consider one training step of Qwen3-0.6B on a sequence of $T = 4{,}096$ tokens. In the forward pass, each token is multiplied by each weight, which takes one multiplication and one addition. The backward pass does the same amount of work twice, once for the gradient of the weights and once for the gradient of the activations. For $P = 0.596 \times 10^9$ parameters, this gives

$$6PT = 6 \times 0.596 \times 10^9 \times 4{,}096 = 14.6\ \text{TFLOP}.$$

Attention adds the products between queries and keys, and between scores and values. Each token attends only to the tokens before it. With $28$ layers and heads of total width $D = 2{,}048$, this is

$$6 \times 28 \times D\,T^2 = 5.8\ \text{TFLOP}.$$

The A100 performs at most $312$ TFLOP/s in bf16, so the $20.4$ TFLOP should take $65$ ms. We measured $257$ ms! Where does the rest of the time go?

### The cost of one kernel

In eager mode, PyTorch launches a separate GPU program, called a **kernel**, for almost every operation in the code. A simple example is the normalization layer RMSNorm:

$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{w} \odot \mathbf{x}}{\sqrt{\text{mean}(\mathbf{x}^2) + \epsilon}}.$$

This is one line of mathematics, but it runs as $6$ kernels in the forward pass and $14$ in the backward pass. A full training step of Qwen3-0.6B launches about $5{,}300$ kernels. Only a few hundred of them are the matrix products and attention that we counted above.

A small kernel does little arithmetic. It reads a tensor, applies a function to each element, and writes the result. Its time is therefore the cost of starting it plus the time to move its bytes:

$$t_{\text{kernel}} = 2.84\ \mu\text{s} + \frac{\text{bytes read and written}}{1.60\ \text{TB/s}}.$$

Neither constant comes from a training run of ours. The first was measured on an inference server, and the second was taken from a published benchmark of a single activation function.

{% include viz/kernel.html %}

{% details For which tensors does starting the kernel take longer than moving the data? %}

The two terms are equal when the kernel moves $2.84\ \mu\text{s} \times 1.60\ \text{TB/s} = 4.5$ MB. An fp32 kernel that reads and writes a tensor of $T$ tokens and width $d$ moves $8Td$ bytes. For $d = 1{,}024$ this gives $T \approx 550$, so launches dominate for sequences shorter than about $550$ tokens.

{% enddetails %}

### Why the residual stream is wide

For $5{,}300$ kernels, starting them takes only about $15$ ms. The rest is the time to move bytes. Why are there so many bytes if the model is trained in bf16?

Under autocast the weights are stored in fp32, including those of the embedding table. The embedding is the first term of the residual stream, so the stream begins in fp32. When a bf16 output is added to it, PyTorch returns the wider of the two types, which is fp32 again. By induction, the residual stream remains in fp32 through every layer. Each normalization then reads and writes twice as many bytes as it would in bf16.

Once we list the small kernels as PyTorch launches them, the median error of our predictions over $16$ measured steps falls from $49\%$ to $3.2\%$.<d-footnote>These 16 totals had been seen before the rule was written, so this is a check and not a test. The blind test is described below.</d-footnote> On models of this size, small kernels take between $44\%$ and $68\%$ of an eager training step.

## Many chips

### The crossover

Suppose a model that takes $C$ seconds per step on one chip is split over $N$ chips. Two things prevent the step from taking $C/N$ seconds.

First, some of the work cannot be divided. If a fraction $r$ of the work is repeated on every chip, each chip works for

$$C\left(r + \frac{1-r}{N}\right).$$

Second, the chips must exchange results. In tensor parallelism there are two exchanges per layer, or $L$ in total. If the chips are arranged in a ring, the time of a small exchange grows with the number of chips.<d-footnote>The delay a per chip covers one step in which the data is combined and one in which the result is passed on. The bytes themselves take almost no time here.</d-footnote> We write it as $aN$.

As $N$ grows, the work shrinks and the exchanges become slower. The **crossover** is the number of chips at which they are equal. Ignoring the repeated work,

$$L a N = \frac{C}{N} \implies N^\star = \sqrt{\frac{C}{La}}.$$

Beyond $N^\star$, a step spends more time communicating than computing. Because of the square root, a network with one quarter of the delay only doubles the number of useful chips.

{% include viz/scaling.html %}

As a concrete example, Qwen3-8B has $L = 72$ exchanges and takes $C = 60.8$ ms on one of our chips with $16$ users. We consider two values of the delay: $a = 6.8$ µs, which we fitted on A100s with older software, and $a = 2.7$ µs, which has been published for a GB200 rack.

| $a$ | $\sqrt{C/(La)}$ | With $r = 8\%$ repeated |
|:---|---:|---:|
| 6.8 µs | 11.1 | 16.5 |
| 2.7 µs | 17.7 | 32.9 |

The slower the chip, the more chips are worth using, because there is more work to divide.

Qwen4 behaves differently. Split over $16$ chips, each should work for $51.0/16 = 3.2$ ms. In the simulation each works for $13.0$ ms, and the network adds only $0.3$ ms. Here the problem is $r$. The four residual streams must be mixed on every chip, no matter how many there are. A faster network would hardly help.

### Splitting by expert

There is a better way to split Qwen4. Give each of $64$ chips $4$ of the $256$ experts in every layer, and send each token to the chips that hold its experts. This is called **expert parallelism**.

Recall from Part 2 that for $16$ users a single chip reads $D(16) = 102$ experts per layer. Now the group serves $64 \times 16 = 1{,}024$ users together. Each chip reads only its own $4$ experts, and each expert serves $1{,}024 \times 8/256 = 32$ tokens. The HBM traffic of a chip falls from $18.3$ to $5.9$ GB per step, and each chip generates $1.3$ times as many tokens as it did alone!

How can the efficiency be larger than $100\%$? The extra speed comes from batching. The $64$ chips behave like one chip with a much larger batch, without making any user wait for a longer step. This does depend on the network. With the delay published for the GB200 the efficiency is $132\%$, and with the delay we fitted on A100s it is $77\%$.<d-footnote>We found no published timing for this particular exchange on a GB200. The first figure uses the closest pattern that has been measured.</d-footnote>

## Powered links

Expert parallelism on $64$ chips has a price. The energy per token rises from $0.180$ J on one chip to $0.647$ J. Almost all of the increase comes from the network. How much data does it move?

A token visits $8$ experts in each of $40$ layers. Each visit sends $2{,}048$ activations of one byte and receives as many, so the traffic per token is

$$40 \times 8 \times 2 \times 2{,}048\ \text{B} = 1.3\ \text{MB}.$$

With $16$ users per chip this is $21$ MB per step. A port that carries $900$ GB/s in each direction sends it in $23$ µs, while the step lasts $38{,}700$ µs. The port is therefore in use for only

$$u = \frac{23}{38{,}700} = 0.06\%$$

of the time. Unlike a wire on a chip, which uses energy only when a bit changes, a high-speed link and its switches draw full power whether or not they are carrying data. If a link draws $P$ watts and offers $BW$ bits per second, the energy per bit that is actually sent is

$$e_{\text{bit}} = \frac{P}{u \cdot BW}.$$

We assume $36$ switches that draw $13.5$ kW and offer $461$ Tb/s to the $64$ chips.<d-footnote>These are switches of the NVLink 4 generation. Their power has not been published, so we scaled it from an InfiniBand switch with the same lane rate. A GB200 rack uses fewer and newer switches.</d-footnote> At full use this would be $29$ pJ per bit. At $u = 0.06\%$ it is about $50{,}000$ pJ per bit, which is thousands of times the cost of reading the same bit from HBM.

The solution is a smaller port.

{% include viz/port.html %}

With one eighth of the port, the step becomes only $0.7\%$ longer, but the energy per token falls to $0.188$ J. This is less than one third of the energy with the full port, and close to that of a single chip. If the switches really drew half as much power as we assume, the full port would cost $0.39$ J and the small one $0.15$ J, so the conclusion would not change.

The energy of a wire is decided by its length, and the energy of a powered link by its use. When decoding, the links should therefore be sized for the traffic they will carry rather than for the highest speed available. Prefill and training move far more data and may justify a larger port.

{% details How does the energy per bit of copper compare with that of light? %}

A copper link must overcome the loss of its cable. From published transceivers we fitted $e = 0.644 + 0.055\,\ell$ pJ per bit, where $\ell$ is the loss in decibels, with a median error of $29\%$ on transceivers that were not used in the fit. This is between $1.3$ and $2.2$ pJ per bit for the distances that copper can reach. At $200$ Gb/s per lane that is only $0.5$ to $1.5$ m.

Optical links that are built into the package use between $5.4$ and $5.9$ pJ per bit at any distance inside a rack. At one eighth of the port, the choice between the two changes the energy of a token by less than $0.02$ J.

{% enddetails %}

## Switches or neighbours

The switches used most of the energy in the last section. Could we do without them? In a **torus**, each chip is wired directly to its neighbours. Google's TPUs are connected in this way, and the ports that carry the wires are called ICI ports.<d-cite key="scalingbook"></d-cite> In a 3D torus of $4 \times 4 \times 4$ chips, each chip has $6$ links, two for each axis, and the last chip of a row is connected back to the first.

A message to a chip that is not a neighbour must pass through the chips in between. How far is that? Along one ring of $k$ chips, the distance to the others is at most $k/2$, and on average $k/4$ if we include the chip itself. In a torus with $3$ axes, a message therefore crosses

$$\bar{h} = 3 \times \frac{k}{4} = 3 \quad \text{links for } k = 4.$$

Each crossing uses a link that another message could have used. If every chip sends $S$ bytes in total to all of the others, the links of one chip must carry $\bar{h}\,S$ bytes. Let the port have the same bandwidth $B$ in each direction as before, now divided over its $6$ links. Then

$$t_{\text{all-to-all}} \geq \frac{\bar{h}\,S}{B},$$

which is $3$ times longer than through a switch. This is the pattern of expert parallelism, so it is the worst case for a torus.

The sum of an array over all chips, as in training, is a different story. A chip can add what it receives from one neighbour and pass the result to the next. No byte travels further than one link, and if the array is cut into one part for each axis, every link is in use all the time. The torus then needs exactly as long as a ring with the same port, however the chips are arranged.

So for experts a switch is faster. But by how much does it matter? With $16$ users per chip, the $64$ chips spend $38$ ms computing and less than $1$ ms communicating. The torus makes the step only $0.2\%$ longer.

What about energy? Our first answer was that the torus wins by a wide margin, $0.14$ J per token against $0.39$ J with the $18$ switch chips of a published rack. This comparison was not fair, and it is worth seeing why. For the switches we had taken the power of a product, measured at the wall. For the torus we had counted only the links, from published circuits. But a chip in a torus must also pass on the messages of others, and we had forgotten the router that does this.

We can repair the comparison in two ways. Either both sides are priced from circuits, so that a switch is only its links, or both are priced from products, so that each chip gets a router with its share of a switch.

| Energy per token (J), full port | Switches | 3D torus |
|:---|---:|---:|
| As we first compared them | 0.39 | 0.14 |
| Both from circuits | 0.16 | 0.14 |
| Both from products | 0.39 | 0.62 |

The two repairs disagree about which is better. We therefore do not know, and nobody has published the numbers that would decide it.

Something else does survive. With one eighth of the port, both networks become cheap: between $0.12$ and $0.17$ J with switches, and between $0.12$ and $0.18$ J with a torus. The size of the port matters more than the choice between the two.

If a rack serves one enormous model that sends most of its data to distant chips, the factor $\bar{h}$ applies to a large time and no longer to a small one. It also grows with the machine, as $k/4$ for each axis, while a switch always has the same distance.<d-footnote>We have no measurement of the delay of one hop. We use 1 µs. A published gather on a TPU suggests that it may be closer to 3 µs with software, which would make the step of the torus about 2% longer.</d-footnote>

{% details Each chip of an 8 × 8 torus has 4 links with the same total bandwidth. Compare its all-to-all with that of the 4 × 4 × 4 torus. %}

The average distance is $2 \times 8/4 = 4$ links in place of $3$, so the exchange takes $4/3$ as long. More axes make the machine smaller across, for the same number of chips and the same port.

{% enddetails %}

## How wrong is it?

None of the chips in Parts 1 and 2 have been built, so the method must be tested on hardware that exists.

### Blind tests

A model that is adjusted until it agrees with a measurement has not been tested by it. We therefore follow a fixed procedure:

1. Write down every prediction, and the error at which it counts as a failure.
2. Publish a hash of the predictions to a repository.
3. Run the measurement.
4. Report every result, and change nothing afterwards.

The largest such test contains $24$ predictions: the forward pass, backward pass, AdamW and Muon, for two models at three sizes each. We had never measured one of the models, Llama-3.2-1B. A prediction passes if it is within a factor of $1.15$ of the measurement.

{% include viz/blind.html %}

Of the $24$ predictions, $19$ passed. The forward pass, backward pass and AdamW passed in all $18$ cases, with errors of at most $8\%$. Muon passed in only $1$ of $6$, and was always predicted between $13\%$ and $15\%$ too fast. We do not yet know why. Its products have shapes on which our rule for matrix products had not been checked.

### What the misses showed

This was not the first test, and the earlier ones went worse.

| Test | Passed | What it showed |
|:---|---:|:---|
| SmolLM2-135M, training | 1 of 12 | Its attention heads have width 64, for which PyTorch runs a kernel that we had not modelled |
| SmolLM2-360M, training | 13 of 20 | Matrix products were 12–22% too fast, because we assumed the wrong tile size |
| Qwen3.5-2B, decoding on a B300 | 3 of 8 | Median error of 19%, and the time per kernel was only partly understood |
| Whole training steps and Muon | 19 of 24 | Small kernels are predicted well, and Muon is not |

On the A100, a separate set of decoding predictions had a median error of $2.5\%$ and a largest error of $7.2\%$.

One result on the B300 deserves attention. For a single user with $8$k tokens of context, the total time of the kernels was predicted $10\%$ too high, which would pass. However, the matrix products were predicted too fast and the bookkeeping of the server too slow, and the two errors mostly cancelled. A correct total is weak evidence for a model. The parts must be compared as well.

### What has been checked

The tests above support the way in which work is counted and timed. They cannot validate a chip that does not exist. For our chips we can only check the parts from which they are built.

| Part | Compared with | Result |
|:---|:---|:---|
| Bus across the die | Circuit simulation | Hand formula 9% low |
| Unit for exponentials, logarithms and division | Gate-level simulation | Identical on 454,364 inputs |
| Temperature solver | An exact solution | Within 1.4% |
| 7 nm wires | A routed 7 nm design kit | Within 7% |
| 7 nm leakage | The same kit | 6 to 10 times too low |
| On-chip router | Published silicon | 18–58% low |
| SRAM energy | Circuit simulation, held out | Up to 44% off for reads, 83% for writes |
| Copper transceivers | Published parts, held out | 29% median error |
| Optical links | Three published engines | Explains only 20–28% of their energy |
| Network delay | 96 published GB200 timings | 139% median error, because we used the delay of an A100. With the delay taken from two of them, 4% on the other 94 |
| Array cycles | SCALE-Sim, 36 cases | Equal. SCALE-Sim drains the array after every block, so it could not show the error in overlapped loading ([Part 1](../chip)) |
| Array with its loader, SRAM and HBM feed | Our own circuit in Verilog, 786,432 sums | Simulator 2–8% fast, same ranking of 64 and 128 rows |
| Attention on the array | The same circuit, 6.7 million sums | Simulator misses that a sum must return first: 1.3 to 2.3 times too fast without copies of the sums |
| HBM2 long reads | Ramulator and DRAMsim3 | Within 1% of the pin rate |
| HBM2 random reads of up to 128 B | The same | Half of what both give |
| HBM4 | A published simulation | We now use Ramulator, which gives 68% of the pins; the publication gives about 60% |
| HBM4 standby power | Three idle H200 GPUs | Ours is 9.9 W per stack, the measurement allows 6.1 to 14.4 W |
| HBM4 energy per bit | Nothing yet | Scaled from estimates for HBM3 |
| Switch power, whole racks | Nothing yet | Scaled from another switch |

How much does each error matter? The effect on a result is the error of a part multiplied by its share. For one user the SRAM used about $1$ of $502$ mJ, so even an error of $83\%$ changes little. Reading the HBM used $16\%$ and its standby power another $36\%$, and only the second has been compared with anything. This makes HBM4 the most valuable measurement that is still missing.

### Which differences can be trusted?

A simulator is mostly used to compare designs, and there errors partly cancel. If the HBM is $30\%$ slower than we think, it is so for both chips. To see how much remains, we changed the speed of every boundary at random within its known error and evaluated two designs with the same changes, $4{,}000$ times.

For $16$ users, a design's own speed is known only within a factor of about $1.2$. Two designs that differ in one block can be told apart when their speeds differ by about $15\%$. If several blocks differ, it takes up to $23\%$, and for one user up to $30\%$. A smaller gap is a tie.

The command `vlsr compare` applies this to any two designs. For $16$ users, arrays of $128$ rows are $15\%$ faster than arrays of $64$ rows, and the order holds in $98\%$ of the draws, now that the error of the arrays themselves is known from a circuit in Verilog. For one user they are $5\%$ faster, and that is a tie.

How well does the simulator rank real chips? We predicted the speed of eight accelerators on Llama-3.1-8B before reading the results that their makers submitted to MLPerf. The order was right in $25$ of $28$ pairs, and the ratio between two chips was wrong by a factor of about $1.3$. All speeds were too high, by about $1.5$ on average, because we do not model the server around the chip.

That sounds good until it is compared with something simple. Multiply the peak arithmetic by the memory bandwidth of each datasheet and take the square root. This ranks $27$ of the $28$ pairs correctly. To choose between two GPUs, one does not need a simulator. We need one to ask what a chip would do that does not exist yet, or why one that does exist is slow.

## What we cannot answer yet

- **How much power does an idle stack of HBM4 draw?** Measurements of idle GPUs allow anything between $6$ and $14$ W, and nobody has published a number for HBM4. Within this range the energy per token changes by $15\%$ in either direction, more than most of the designs in this book differ.
- **What is lost by not simulating every cycle?** We assume that each operation lasts as long as its slowest boundary. In a real chip requests also wait for one another. A comparison with an event-driven simulation of the same operations would show how much this costs.
- **How fast is an all-to-all exchange on a rack?** Expert parallelism depends on it, and we have found no published measurement.

## A few problems to work

{% details **Question 1 [an A100]:** An A100 reads HBM at 2.04 TB/s. Give an upper bound on its speed for one user of Qwen4-35B-A3B. %}

Assuming the same INT8 weights, $T_{\text{HBM}} = 3.469\ \text{GB} / 2.04\ \text{TB/s} = 1.70$ ms, so the A100 generates at most $588$ tokens per second. By the argument above, the true value may be several times smaller.

{% enddetails %}

{% details **Question 2 [tightness]:** Construct a step with $k$ boundaries for which $t_{\text{step}} = k \cdot \max_b T_b$. %}

Take $k$ operations, where operation $i$ needs only boundary $i$ for one second. Then $T_b = 1$ for every boundary, so $\max_b T_b = 1$. Each operation takes one second, so the step takes $k$ seconds.

{% enddetails %}

{% details **Question 3 [energy and speed]:** A change to the chip makes the step 20% shorter for one user, but increases the energy of moving and computing by 5%. Does the energy per token rise or fall? %}

The step uses $274$ mJ for being switched on and $502 - 274 = 228$ mJ for moving and computing. After the change these are $0.8 \times 274 = 219$ mJ and $1.05 \times 228 = 239$ mJ, for a total of $458$ mJ. The energy falls by $9\%$.

{% enddetails %}

{% details **Question 4 [two sizes of network]:** Network A has a delay of 2 µs per chip and network B has 8 µs. How many more chips can network A use, ignoring repeated work? %}

Since $N^\star \propto 1/\sqrt{a}$, the ratio is $\sqrt{8/2} = 2$. Network A can use twice as many chips.

{% enddetails %}

{% details **Question 5 [the smallest port]:** Let the chips draw a fixed power $P_c$ and the full set of switches $P_s$. With a fraction $f$ of the port, the step takes $t_0 + k/f$. Find the $f$ that minimizes the energy per step. %}

The energy is

$$
\begin{aligned}
E(f) &= (P_c + P_s f)\left(t_0 + \frac{k}{f}\right) \\
&= P_c t_0 + P_s k + P_s t_0 f + \frac{P_c k}{f}.
\end{aligned}
$$

Setting the derivative to zero,

$$\frac{dE}{df} = P_s t_0 - \frac{P_c k}{f^2} = 0,$$

gives

$$\boxed{f^\star = \sqrt{\frac{P_c\,k}{P_s\,t_0}}}.$$

With $P_c = 3.0$ kW, $P_s = 13.5$ kW, $k = 0.041$ ms and $t_0 = 38.7$ ms, we get $f^\star \approx 1/65$. This is less than one of the $36$ switches, so the best choice is a single switch. The step would be $4\%$ longer.

{% enddetails %}

{% details **Question 6 [HBM energy]:** Suppose HBM4 costs 30% less per bit than we assume. By how much does the energy per token for one user change? %}

The HBM devices use $78.3$ of $502$ mJ. A reduction of $30\%$ saves $23$ mJ, or about $5\%$ of the total. The length of the step does not change.

{% enddetails %}

{% details **Question 7 [compiled models]:** Our model predicts that the step of Llama-3.2-1B with Muon and 4,096 tokens takes 474 ms in eager mode and 382 ms when compiled. Why does compiling help the passes more than the optimizer? %}

A compiler can fuse several elementwise kernels into one, so that intermediate results are never written to memory. The passes contain thousands of such kernels. The time of Muon is mostly large matrix products, which cannot be fused away. In our prediction the passes fall from $235$ to $162$ ms, and the optimizer from $239$ to $220$ ms.

{% enddetails %}

### That's it for Part 3! For the walkthrough, where we use the simulator to answer a design question, click [here](../vlsr).
