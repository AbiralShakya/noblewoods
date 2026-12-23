---
layout: distill
title: "How Bottlenecks Move"
description: "When one boundary is made faster, another becomes the slowest. In this part we predict which one, for four kinds of change: to the units of a chip, to the shape of its arrays, to the architecture of the model, and to the number of chips."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false

section_number: 2

previous_section_url: ../rooflines
previous_section_name: "Part 1: Rooflines"

next_section_url: ../training
next_section_name: "Part 3: Training"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba

toc:
  - name: Removing a bottleneck
  - name: Systolic arrays
  - subsections:
    - name: "Partial sums"
    - name: "Loading weights"
    - name: "The best height"
    - name: "Overlapping blocks"
  - name: Token mixers
  - subsections:
    - name: "Memory of the past"
    - name: "Intensity"
  - name: Many chips
  - subsections:
    - name: "The crossover"
    - name: "Splitting by expert"
  - name: Powered links
  - name: A few problems to work
---

In [Part 1](../rooflines) we saw that an operation takes as long as its slowest boundary. A direct consequence is that speeding up one boundary only helps until another becomes the slowest. This part works out where the limit goes next. All results for our chips are modelled at a fixed temperature of 25 °C, with $4{,}096$ tokens of context unless stated otherwise.

## Removing a bottleneck

Our first 45 nm design generates $143$ tokens per second for one user of Qwen4-35B-A3B. The design from Part 1 generates $332$. The figure below steps through the changes between them, and names the boundary that the most time is spent waiting on after each one.

{% include viz/ladder.html %}

Consider the first change. A step takes $7.00$ ms at the start, and operations that wait on the vector units account for $57\%$ of it, or $4.01$ ms. If the vector units become $8$ times faster, we might expect to remove $7/8$ of this time:

$$7.00 - \frac{7}{8} \times 4.01 = 3.49\ \text{ms},$$

which is $287$ tokens per second. The simulation gives only $248$. Why is the estimate too high?

Suppose an operation needs $10$ µs of the vector units and $6$ µs of the bus. Before the change it takes $\max(10, 6) = 10$ µs. Afterwards it takes $\max(10/8, 6) = 6$ µs, not $1.25$ µs. In general, making boundary $b$ faster by a factor of $s$ changes the time of an operation to

$$\max\left(\frac{t_{i,b}}{s},\; \max_{c \neq b} t_{i,c}\right).$$

The estimate above is Amdahl's law, which ignores the second term. It is therefore an upper bound on the speedup.

Notice two more things in the figure. Stopping the clocks of idle units does not change the speed at all, but reduces the energy per token by $21\%$. And serving $16$ users moves the bottleneck from the vector units to HBM without any change to the chip. A chip does not have a bottleneck on its own. It has one for a given model, batch and context.

{% details With 16 users, 8.71 of the 25.64 ms wait on HBM. Predict the length of the step if the chip had four HBM stacks in place of two. %}

If none of those operations is close to its second-slowest boundary, the time that waits on HBM is halved:

$$25.64 - \frac{8.71}{2} = 21.28\ \text{ms}.$$

The simulation gives $21.29$ ms. Here Amdahl's law is almost exact, because the expert reads are far slower on HBM than on any other boundary.

{% enddetails %}

## Systolic arrays

A **systolic array** is a grid of cells, each of which performs one multiply-and-add per cycle and passes its result to a neighbor. In a **weight-stationary** array, a block of weights is loaded into the grid and stays there. Activations enter from the left, and partial sums travel down the columns.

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

How long does a block compute? A block that is used by $n$ tokens is busy for $n$ cycles, one for each. For a dense matrix with $64$ users we have $n = 64$, and loading is hidden easily. For an expert it is not. By the formula for $D(B)$ in Part 1, an expert that is read for $64$ users serves only $n \approx 2$ tokens.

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

{% details Partial sums are usually stored in 32 bits. How many bits does a column of 64 INT8 cells need? %}

If the inputs are clipped to $\pm 127$, the magnitude of a sum of $64$ products is at most

$$64 \times 127 \times 127 = 1{,}032{,}256 < 2^{20}.$$

With one more bit for the sign, $21$ bits are enough, and the other $11$ are never used. Removing them does not change any result. In simulation it reduces the area of the arrays by $23\%$ and the energy per token by $3\%$.

{% enddetails %}

## Token mixers

### Memory of the past

The layers of a language model differ mainly in how they remember earlier tokens. An **attention** layer stores a key and a value for every earlier token, and reads all of them to produce the next one. A **recurrent** layer summarizes the past in a state of fixed size, which it reads and writes back.

Consider an attention layer with $2$ key-value heads of dimension $256$ in bf16. For every token of context it reads

$$2\ \text{heads} \times 256 \times 2\ (\text{key and value}) \times 2\ \text{bytes} = 2{,}048\ \text{bytes}.$$

A Gated DeltaNet layer in Qwen4 has a state of $2.1$ MB, so it reads and writes $4.19$ MB in every step. With $S$ tokens of context, the two layers move the same number of bytes when

$$2{,}048 \cdot S = 4.19 \times 10^6 \implies S = 2{,}048.$$

For longer contexts plain attention moves more, and the difference grows without limit. The attention layers of Qwen4 avoid this by scoring the context with a small index and reading only the best $2{,}048$ entries. Their key-value traffic therefore stops growing at exactly the point where it equals that of the recurrent layers.

### Intensity

To compare token mixers on their own, we rebuild a smaller model, Qwen3.5-2B, with the same mixer in every layer. The width, depth and number of parameters are held fixed.<d-footnote>This compares cost only. It says nothing about which model would learn best.</d-footnote>

| Mixer, 32k context, 16 users | `nw45_vlsr` (tok/s) | A100, modelled (tok/s) |
|:---|---:|---:|
| Grouped-query attention (GQA) | 352 | 869 |
| Multi-head latent attention (MLA) | 179 | 1,300 |
| Sparse attention (DSA) | 946 | 2,006 |
| Gated DeltaNet | 3,312 | 4,033 |
| Kimi Delta Attention (KDA) | 3,249 | 3,863 |
| Mamba-2 | 3,418 | 3,903 |

The recurrent mixers are the fastest, and their speed is the same at $128$k tokens of context. But look at the first two rows. MLA is faster than GQA on the A100 and slower on our chip.<d-footnote>On our chip, GQA uses the overlapping of blocks described above and MLA does not yet have it. Without it GQA reaches 139 tokens per second. A better schedule for MLA would at most draw level with GQA.</d-footnote> How can the same layer be both better and worse?

For every token of context, GQA reads $2{,}048$ bytes and performs $8{,}192$ operations. MLA stores a compressed key and value, so it reads only $1{,}152$ bytes. However, each of its $16$ heads works on the whole compressed row, so it performs $34{,}816$ operations. Recall that the **intensity** of a computation is the number of operations it performs per byte:

$$I_{\text{GQA}} = \frac{8{,}192}{2{,}048} = 4, \qquad I_{\text{MLA}} = \frac{34{,}816}{1{,}152} \approx 30.$$

A chip has an intensity as well, which is its peak arithmetic divided by its memory bandwidth. A computation with a lower intensity than the chip waits on memory, and one with a higher intensity waits on arithmetic.

| Chip | Intensity | GQA (4) waits on | MLA (30) waits on | Faster on the roofline |
|:---|---:|:---|:---|:---|
| A100 | 153 | memory | memory | MLA, by 1.8× |
| `nw45_vlsr` | 5 | memory | arithmetic | GQA, by up to 3.3× |

On the A100 both mixers wait on memory, so the one that reads fewer bytes wins by $2{,}048/1{,}152 = 1.8\times$. Our chip lies between the two intensities. There MLA waits on arithmetic, and its extra operations cost more than its saved bytes. Neither mixer is more efficient than the other until a chip is specified.

{% details In the 2B model, a Gated DeltaNet layer reads 0.72 MB of state and writes it back. At what context does GQA move more bytes? %}

We need $2{,}048 \cdot S = 2 \times 0.72 \times 10^6$, which gives $S \approx 700$ tokens.

{% enddetails %}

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

As a concrete example, Qwen3-8B has $L = 72$ exchanges and takes $C = 22.14$ ms on one of our chips with $16$ users. We consider two values of the delay: $a = 6.8$ µs, which we fitted on A100s with older software, and $a = 2.7$ µs, which has been published for a GB200 rack.

| $a$ | $\sqrt{C/(La)}$ | With repeated work | Simulation |
|:---|---:|---:|---:|
| 6.8 µs | 6.7 | 8.2 | 7.9 |
| 2.7 µs | 10.6 | 14.6 | 14.3 |

Qwen4 behaves differently. Split over $16$ chips, each should work for $25.64/16 = 1.6$ ms. In the simulation each works for $6.2$ ms. Here the problem is $r$: mixing the four residual streams takes $2.7$ ms on every chip, no matter how many there are. A faster network would hardly help.

### Splitting by expert

There is a better way to split Qwen4. Give each of $64$ chips $4$ of the $256$ experts in every layer, and send each token to the chips that hold its experts. This is called **expert parallelism**.

Recall that for $16$ users a single chip reads $D(16) = 102$ experts per layer. Now the group serves $64 \times 16 = 1{,}024$ users together. Each chip reads only its own $4$ experts, and each expert serves $1{,}024 \times 8/256 = 32$ tokens. The HBM traffic of a chip falls from $18.3$ to $5.9$ GB per step, and each chip generates $1.5$ times as many tokens as it did alone!

How can the efficiency be larger than $100\%$? The extra speed comes from batching. The $64$ chips behave like one chip with a much larger batch, without making any user wait for a longer step. This does depend on the network. With the delay published for the GB200 the efficiency is $150\%$, and with the delay we fitted on A100s it is $57\%$.<d-footnote>We found no published timing for this particular exchange on a GB200. The first figure uses the closest pattern that has been measured.</d-footnote>

## Powered links

Expert parallelism on $64$ chips has a price. The energy per token rises from $0.123$ J on one chip to $0.305$ J. Almost all of the increase comes from the network. How much data does it move?

A token visits $8$ experts in each of $40$ layers. Each visit sends $2{,}048$ activations of one byte and receives as many, so the traffic per token is

$$40 \times 8 \times 2 \times 2{,}048\ \text{B} = 1.3\ \text{MB}.$$

With $16$ users per chip this is $21$ MB per step. A port that carries $900$ GB/s in each direction sends it in $23$ µs, while the step lasts $17{,}100$ µs. The port is therefore in use for only

$$u = \frac{23}{17{,}100} = 0.13\%$$

of the time. Unlike a wire on a chip, which uses energy only when a bit changes, a high-speed link and its switches draw full power whether or not they are carrying data. If a link draws $P$ watts and offers $BW$ bits per second, the energy per bit that is actually sent is

$$e_{\text{bit}} = \frac{P}{u \cdot BW}.$$

We assume $36$ switches that draw $13.5$ kW and offer $461$ Tb/s to the $64$ chips.<d-footnote>These are switches of the NVLink 4 generation. Their power has not been published, so we scaled it from an InfiniBand switch with the same lane rate. A GB200 rack uses fewer and newer switches.</d-footnote> At full use this would be $29$ pJ per bit. At $u = 0.13\%$ it is about $22{,}000$ pJ per bit, which is thousands of times the cost of reading the same bit from HBM.

The solution is a smaller port.

{% include viz/port.html %}

With one eighth of the port, the step becomes only $1.7\%$ longer, but the energy per token falls to $0.103$ J. This is about one third of the energy with the full port, and even less than that of a single chip. If the switches really drew half as much power as we assume, the full port would cost $0.19$ J and the small one $0.09$ J, so the conclusion would not change.

The energy of a wire is decided by its length, and the energy of a powered link by its use. When decoding, the links should therefore be sized for the traffic they will carry rather than for the highest speed available. Prefill and training move far more data and may justify a larger port.

{% details How does the energy per bit of copper compare with that of light? %}

A copper link must overcome the loss of its cable. From published transceivers we fitted $e = 0.644 + 0.055\,\ell$ pJ per bit, where $\ell$ is the loss in decibels, with a median error of $29\%$ on transceivers that were not used in the fit. This is between $1.3$ and $2.2$ pJ per bit for the distances that copper can reach. At $200$ Gb/s per lane that is only $0.5$ to $1.5$ m.

Optical links that are built into the package use between $5.4$ and $5.9$ pJ per bit at any distance inside a rack. At one eighth of the port, the choice between the two changes the energy of a token by only $0.007$ J.

{% enddetails %}

## A few problems to work

{% details **Question 1 [a faster loader]:** A design loads 64 rows of weights per cycle in place of 32. What is the best height for a block that serves one token, and what fraction of the cells is busy? %}

Setting $R/64 = 82n/R$ with $n = 1$ gives $R^\star = \sqrt{64 \times 82} = 72$ rows. The block occupies the array for $72/64 = 1.13$ cycles, of which $1$ is useful, so $88\%$ of the cells are busy.

{% enddetails %}

{% details **Question 2 [two sizes of network]:** Network A has a delay of 2 µs per chip and network B has 8 µs. How many more chips can network A use, ignoring repeated work? %}

Since $N^\star \propto 1/\sqrt{a}$, the ratio is $\sqrt{8/2} = 2$. Network A can use twice as many chips.

{% enddetails %}

{% details **Question 3 [the smallest port]:** Let the chips draw a fixed power $P_c$ and the full set of switches $P_s$. With a fraction $f$ of the port, the step takes $t_0 + k/f$. Find the $f$ that minimizes the energy per step. %}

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

With $P_c = 4.2$ kW, $P_s = 13.5$ kW, $k = 0.041$ ms and $t_0 = 17.1$ ms, we get $f^\star \approx 1/36$, which is a single switch. The step would be $8\%$ longer.

{% enddetails %}

### That's it for Part 2! For Part 3, where we compare predictions with a real GPU, click [here](../training).
