---
layout: distill
title: "What a Model Asks of a Chip"
description: "A chip decides how fast bytes arrive and how fast they can be used. The model decides how often each byte is used. In this part we count that number for attention, for recurrent layers, for experts and for training, and find out which chips each of them suits."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false

section_number: 2

previous_section_url: ../chip
previous_section_name: "Part 1: The Chip"

next_section_url: ../system
next_section_name: "Part 3: The System"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba

toc:
  - name: Two kinds of bytes
  - name: Attention
  - subsections:
    - name: "Sharing keys"
    - name: "Compressing keys"
    - name: "Which chips prefer MLA"
    - name: "Reading fewer keys"
  - name: A state of fixed size
  - name: Weights
  - subsections:
    - name: "Experts"
    - name: "Loops"
    - name: "One token of a real model"
  - name: Four mixers on two chips
  - name: Training
  - subsections:
    - name: "Newton-Schulz iterations"
    - name: "When the optimizer costs as much as the model"
  - name: What we cannot answer yet
  - name: A few problems to work
---

{% include viz/guess_model.html %}

In [Part 0](..) we saw that a roofline has three numbers. Two of them belong to the chip. This part is about the third, the number of times that each byte is used once it has arrived. No knowledge of circuits is needed. For a refresher on attention and its shapes, see [Part 4 of How to Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/).

## Two kinds of bytes

We return to the small chip, with a memory that delivers $4$ bytes per cycle and $8$ multipliers. In Part 0 it multiplied a $4 \times 4$ matrix of weights by one vector for each user. With $B$ users every weight was read once and used $B$ times, so two users were enough to fill the chip.

Now give it an attention layer. For each earlier token, a user has stored a **key** and a **value**, each of $4$ numbers. To produce the next token, the user's **query** is multiplied by every key to obtain a score, and the values are added up with the scores as weights. How often is each byte used?

Consider one earlier token. Its key and value take $8$ bytes. The score needs $4$ multiply-adds, and adding the value to the result needs another $4$. That is $8$ multiply-adds for $8$ bytes, or one use for each byte.

What if there are two users? The second user has a different history, with different keys and values. They must be read as well. There are now $16$ bytes and $16$ multiply-adds, which is still one use for each byte.

{% include viz/share.html %}

Therefore a step reads two kinds of bytes. **Shared** bytes are the same for everyone. They are the weights, and each new user makes better use of them. **Private** bytes belong to one user. They are the user's history, and adding users adds bytes and work in the same proportion.

We can write this down for a real layer. Suppose that one step reads $W$ shared bytes, and that each user moves $C$ private bytes and performs $F$ operations. For $B$ users the intensity is

$$I(B) = \frac{B F}{W + B C} \;\longrightarrow\; \frac{F}{C} \quad \text{as } B \to \infty.$$

A large batch makes the weights free. What remains is the ratio $F/C$, and only the design of the layer can change it. The rest of this part goes through the ways in which people have done so.

## Attention

### Sharing keys

If the private bytes cannot be shared between users, they can still be shared within one. An attention layer has several **heads**, each with its own query. In **grouped-query attention** (GQA), $G$ query heads use the same key and value. Each key is then read once and used $G$ times.

On the small chip, $G = 2$ brings the history exactly to the corner of the roofline. In the figure above this is the button that no number of users could replace.

For a real layer the count is the same. Take $h$ query heads and $k$ key-value heads, each of dimension $d$, with $G = h/k$. A number in bf16 has $2$ bytes, and a multiply-add is $2$ FLOP, so for every token of context

$$
\begin{aligned}
\text{bytes} &= 2 \cdot 2\,k\,d = 4kd, \\
\text{FLOP} &= 2 \cdot 2\,h\,d = 4hd, \\
I_{\text{GQA}} &= \frac{4hd}{4kd} = \frac{h}{k} = G.
\end{aligned}
$$

Notice that the dimension has cancelled. The intensity of attention over a long context is simply the number of queries that share a key. With one query for each key it is $1$ FLOP per byte, and an A100, which can perform $153$ FLOP in the time that one byte arrives, spends almost all of its time waiting. This is the reason that decoding with attention is called memory-bound on a GPU.

{% details With 8 query heads, 2 key-value heads and d = 256, how much does one token of context cost? %}

It costs $4 \times 2 \times 256 = 2{,}048$ bytes and $4 \times 8 \times 256 = 8{,}192$ FLOP. The intensity is $4$. A context of $32{,}768$ tokens is $67$ MB for each layer, and all of it is read again for every token that is generated.

{% enddetails %}

### Compressing keys

There is a second way. Instead of sharing a key between more queries, store less for each token.

**Multi-head latent attention** (MLA)<d-footnote>Introduced with DeepSeek-V2 in 2024.</d-footnote> replaces the keys and values of all heads by one short vector of $r$ numbers, called the **latent**. The key and the value of every head are fixed linear functions of this vector. We could compute them when they are needed, but that would mean one large matrix product for each earlier token.

Luckily, there is a better order. A score is a product of three terms, the query, the matrix that expands the latent, and the latent itself. If we multiply the query by the matrix first, we do it once and not once for every earlier token. After that, each head multiplies its query directly by the latent.

Every head therefore reads the whole latent. A few extra numbers, $r_p$ for each token, carry the position. With $h$ heads,

$$
\begin{aligned}
\text{bytes} &= 2\,(r + r_p), \\
\text{FLOP} &= 2h\,(r + r_p) + 2h\,r, \\
I_{\text{MLA}} &= h\,\frac{2r + r_p}{r + r_p}.
\end{aligned}
$$

For $h = 16$, $r = 512$ and $r_p = 64$, this is $1{,}152$ bytes and $34{,}816$ FLOP for every token of context, which is $30$ FLOP per byte. Compared with the grouped attention above, MLA moves $0.56$ times the bytes and performs $4.25$ times the arithmetic.

Is that a good trade?

### Which chips prefer MLA

On a chip that performs $\pi$ operations and moves $\beta$ bytes per second, a token of context takes

$$\max\left(\frac{F}{\pi},\ \frac{V}{\beta}\right) = \frac{1}{\beta}\,\max\left(\frac{F}{\pi/\beta},\ V\right)$$

seconds. Only one property of the chip matters for the comparison, and that is its balance $\pi/\beta$. If the balance is large, arithmetic is cheap, both layers wait on memory, and the one with fewer bytes wins. If it is small, both wait on arithmetic, and the one with fewer operations wins. In between there must be a chip on which they are equal.

On that chip, GQA still waits on memory and MLA already waits on arithmetic. Setting the two times equal gives

$$\frac{F_{\text{MLA}}}{\pi} = \frac{V_{\text{GQA}}}{\beta} \implies \boxed{\left(\frac{\pi}{\beta}\right)^\star = \frac{F_{\text{MLA}}}{V_{\text{GQA}}} = \frac{34{,}816}{2{,}048} = 17}$$

FLOP per byte.

{% include viz/crossover.html %}

Every GPU and TPU in the figure is far to the right of $17$. For them MLA is up to $2{,}048 / 1{,}152 = 1.8$ times faster. Our own chip is at $1.3$, where MLA is $4.25$ times slower. The same layer is a good idea on one and a bad idea on the other, and neither fact can be read from the layer alone.

This also says what would happen to a layer that was designed for GPUs if the memory became much faster. A chip that keeps its data in SRAM, or stacks its memory on top of the logic, moves to the left in this figure. If it moves past $17$, the reason for MLA disappears.<d-footnote>MLA also saves memory capacity, by the same factor of 1.8. That advantage does not depend on the balance of the chip.</d-footnote>

{% details Going deeper: how close does a full simulation come to this? %}

We rebuilt a small model, Qwen3.5-2B, with one of the two mixers in every layer. The width, the depth and the number of parameters are the same. The table gives tokens per second with $32{,}768$ tokens of context and $16$ users. Both columns are modelled, and MLA has not been measured by us on any GPU.

| | A100 | `nw45_vlsr_realistic` |
|:---|---:|---:|
| GQA | 869 | 169 |
| MLA | 1,300 | 75 |
| Ratio, simulated | 1.5 | 0.45 |
| Ratio, from the roofline | 1.8 | 0.24 |

The direction is right on both chips. The size of the gap is not. On the A100, starting each kernel takes time that does not depend on the bytes. On our chip the keys enter the arrays in blocks, and only $4$ or $16$ queries use each block before the next must be loaded.<d-footnote>The blocks overlap here. If the array drains after each of them, GQA falls to 64 tokens per second.</d-footnote> Part 3 is about effects of this kind.

{% enddetails %}

### Reading fewer keys

A third way is not to read all of the keys. **Sparse attention**, as in DeepSeek's DSA, first scores every earlier token with a small key, and then reads the full latent only for the best $2{,}048$.

The small key has $128$ numbers. The total for a context of $S > 2{,}048$ tokens is

$$\underbrace{256\,S}_{\text{small keys}} + \underbrace{1{,}152 \times 2{,}048}_{\text{chosen tokens}}\ \text{bytes}.$$

This still grows with $S$, but $8$ times more slowly than grouped attention. The search has become the part that grows. For a context of $131{,}072$ tokens, it accounts for $93\%$ of the bytes.

## A state of fixed size

All of these layers read their history again for every token. A **recurrent** layer does not keep a history. It keeps a state of fixed size and updates it with each token.

As an example, consider **Gated DeltaNet**. Each head stores a matrix $M$ of size $128 \times 128$. For a new token with key $\mathbf{k}$, value $\mathbf{v}$ and query $\mathbf{q}$, the layer reads what is stored under $\mathbf{k}$, replaces part of it with $\mathbf{v}$, and then reads what is stored under $\mathbf{q}$:

$$
\begin{aligned}
M &\leftarrow \alpha M + \eta\,\mathbf{k}\,(\mathbf{v} - \alpha M^\top\mathbf{k})^\top, \\
\mathbf{o} &= M^\top \mathbf{q}.
\end{aligned}
$$

The number of earlier tokens appears nowhere. Therefore the cost of a token is the same after $100$ tokens and after $100{,}000$.

Now, how well does it use its bytes? With $11$ heads and $4$ bytes per number, the state takes $11 \times 128 \times 128 \times 4 = 0.72$ MB. It must be read and also written back, which makes $1.44$ MB, and a small buffer for a convolution brings the total to $1.51$ MB. The update performs about $7$ operations for each number of the state, or $1.34$ million in total. The intensity is

$$I_{\text{GDN}} = \frac{1.34\ \text{MFLOP}}{1.51\ \text{MB}} \approx 0.9.$$

This is lower than that of any attention layer above! A recurrent layer does not use its bytes well. It is fast because there are few of them.

{% include viz/history.html %}

At what context does grouped attention begin to move more bytes than the recurrent layer? We need $2{,}048\,S = 1.51 \times 10^6$, so $S \approx 740$ tokens. Below that, attention moves fewer bytes.

{% details Going deeper: where do the 7 operations per number come from? %}

Let the state of one head have $d^2$ numbers. Reading $M^\top \mathbf{k}$ takes $2d^2$ operations. Scaling $M$ by $\alpha$ takes $d^2$. Adding the outer product takes $2d^2$, and reading $M^\top \mathbf{q}$ takes $2d^2$. The sum is $7d^2$. The engine counts $7.4\,d^2$, since it also includes the gate, the normalization of $\mathbf{q}$ and $\mathbf{k}$, and the convolution.

Mamba-2 has a different update and a larger state. In our example it has $36$ heads of $64 \times 128$ numbers, moves $2.40$ MB per token and performs $1.54$ million operations, which is $0.6$ operations per byte.

{% enddetails %}

## Weights

We now turn to the shared bytes. A dense matrix is the simple case. It is read once for the batch, and its intensity is proportional to the number of users. Two designs break this rule.

### Experts

In a **mixture of experts**, each user reads only a few of the matrices, and different users choose different ones. How many different experts does a batch read?

As a running example we use Qwen4-35B-A3B, in which every layer has $256$ experts and each token uses $8$. Assume that each user picks theirs uniformly at random. The probability that one user does not pick a given expert is $1 - 8/256 = 31/32$. The users choose independently, so the probability that nobody picks it is $(31/32)^B$. By linearity of expectation, the number of distinct experts that must be read is

$$D(B) = 256\left(1 - \left(\tfrac{31}{32}\right)^B\right).$$

For $B = 1$ this gives $8$, as it should. For $B = 16$ the users make $128$ choices in total and $D(16) = 102$, so each expert that is read serves only $1.26$ choices. A dense matrix would have served $16$.

{% include viz/batch.html %}

An expert is a shared byte that behaves almost like a private one. The model has $35$ billion parameters and uses about $3$ billion for each token, which makes the arithmetic small. It does not make the traffic small in the same proportion.

{% details At what batch size does a layer read 90% of its experts? %}

We need $1 - (31/32)^B = 0.9$, so $B = \ln(0.1)/\ln(31/32) \approx 73$ users. At that point each expert serves $73 \times 8 / 230 = 2.5$ of them.

{% enddetails %}

### Loops

A **looped** model runs the same block several times before it moves on. The parameters are stored once. How does the intensity change?

If the block does not fit in the memory on the die, the second pass must read it again. The operations double and the bytes double, and the intensity stays the same. The loop has saved storage and not traffic. If the block did fit, the second pass would read nothing from HBM, and the intensity would double.

### One token of a real model

How do the two kinds of bytes add up? For Qwen4-35B-A3B with $4{,}096$ tokens of context and one user, the traffic of one token is as follows. The weights are stored as INT8, which is one byte each.

| What crosses the HBM pins | GB per token | Kind |
|:---|---:|:---|
| Gated DeltaNet projections, 30 layers | 1.011 | shared |
| Experts, 8 per layer | 1.007 | shared, chosen by each user |
| Output matrix, 2,048 × 248,320 | 0.510 | shared |
| Mixing of the four residual streams | 0.340 | shared |
| Attention projections, 10 layers | 0.273 | shared |
| Recurrent state, read and written, and key-value cache | 0.138 | private |
| Shared expert | 0.126 | shared |
| Router and other small items | 0.064 | shared |
| **Total** | **3.469** | |

For $B$ users we can write the total from the shapes alone. In every step a user reads and writes $126$ MB of recurrent state and reads $42$ MB of keys and values, which is $0.168$ GB. The simulation moves slightly less than this for a single user, as the table shows. Then

$$V(B) = \underbrace{2.32\ \text{GB}}_{\text{dense}} + \underbrace{40 \times 3.146\ \text{MB} \times D(B)}_{\text{experts}} + \underbrace{0.168\ \text{GB} \times B}_{\text{private}}.$$

We can check this against the bytes counted operation by operation in the simulation.

| Users | Formula (GB) | Simulation (GB) | Difference |
|---:|---:|---:|---:|
| 1 | 3.50 | 3.47 | +1% |
| 4 | 6.84 | 6.84 | 0% |
| 16 | 17.84 | 18.25 | −2% |
| 64 | 41.1 | 46.5 | −12% |

The expert term agrees exactly. At $64$ users the intermediate results no longer fit in the memory on the die and begin to travel to HBM, which the formula does not include.

## Four mixers on two chips

We can now place whole layers on the roofline, with their weights and their history. The four layers below have the same number of parameters. Their weights are in bf16.

{% include viz/classic.html %}

For $16$ users and $4{,}096$ tokens, the four lie between $6$ and $26$ FLOP per byte. All of them are to the right of the corner on our chip and to the left of it on the A100.

Move the context to its largest value. Grouped attention stays near $4$, however many users there are, because the private bytes have taken over. Move the users to $1$. The recurrent layers fall to $1$, because the weights have. The two sliders control the two kinds of bytes.

However, there is something that the plot does not show. Gated DeltaNet performs $1.34$ million elementwise operations for a token, and these do not run on the matrix arrays. They run on the **vector units**, which are much slower. In the table they need $3.9\ \mu$s next to $5.3\ \mu$s for the arrays. For grouped attention with $1{,}024$ tokens the same column would be $0.23\ \mu$s. Two layers with the same intensity can ask very different things of a chip, and one axis is not enough to tell them apart. This is the subject of Part 3.

## Training

In training there is no history to read, since all tokens of a sequence are processed together. A batch of $T$ tokens uses each weight $T$ times in the forward pass and $2T$ times in the backward pass. For a few thousand tokens the intensity of the weights is in the thousands, far to the right of the corner on every chip. Matrix products in training wait on arithmetic.

There is one part of a training step whose intensity does not depend on the number of tokens at all.

### Newton-Schulz iterations

After the backward pass, an optimizer updates the weights. **AdamW** applies the same few operations to each parameter independently. It moves $28$ bytes per parameter and performs little arithmetic on them.

**Muon**<d-footnote>Introduced by Keller Jordan and collaborators in 2024.</d-footnote> treats each weight matrix as a whole. It replaces the momentum matrix $X$ by a nearby matrix whose singular values are all close to $1$, so that the update has a similar size in every direction. Computing a singular value decomposition would be slow on a GPU. Luckily, the same result can be approximated with matrix products alone. For an $m \times n$ matrix $X$ with $m \leq n$, one **Newton-Schulz iteration** is

$$
\begin{aligned}
A &= XX^\top \\
X &\leftarrow \left(c_1 I + c_2 A + c_3 A^2\right)X,
\end{aligned}
$$

where $c_1, c_2, c_3$ are constants. Let us count its operations. The product $XX^\top$ takes $2m^2n$, the square $A^2$ takes $2m^3$, and the final product with $X$ takes $2m^2n$. With the usual $5$ iterations,

$$F_{\text{Muon}} = 5\left(4m^2n + 2m^3\right).$$

Notice that the number of tokens does not appear in this formula.

### When the optimizer costs as much as the model

How does this compare with the rest of the step? On the same matrix, the forward and backward passes perform $6mnT$ operations. The ratio is

$$
\begin{aligned}
\frac{F_{\text{Muon}}}{F_{\text{passes}}} &= \frac{5\left(4m^2n + 2m^3\right)}{6mnT} \\
&= \frac{10}{3} \cdot \frac{m}{T}\left(1 + \frac{m}{2n}\right).
\end{aligned}
$$

Setting the ratio to $1$ gives the number of tokens at which the optimizer performs as much arithmetic as the model:

$$\boxed{T^\star = \frac{10}{3}\,m\left(1 + \frac{m}{2n}\right)}$$

For the common choice $n = 4m$ this is $T^\star = 3.75\,m$. A GPU that trains a model of width $m = 2{,}048$ on fewer than about $7{,}700$ tokens per step performs more arithmetic in the optimizer than in the model.

{% include viz/muon.html %}

Does this happen in practice? On Llama-3.2-1B, which has width $2{,}048$, we measured the following times on an A100.

| Tokens per step | Forward and backward (ms) | Muon (ms) |
|---:|---:|---:|
| 2,048 | 128 | 275 |
| 4,096 | 241 | 276 |
| 8,192 | 445 | 275 |

As expected, the time of Muon does not depend on the number of tokens. The two are equal at about $4{,}800$ tokens, which is earlier than $T^\star$. Our formula counts only matrix products, while in practice the passes also contain thousands of small operations. We count those in Part 3.

None of this means that Muon is a poor choice, since it may need fewer steps to reach the same loss. In large runs its cost is also divided among many GPUs. It means that optimizers should be compared by the time to reach a given loss, and not by the number of steps.

## What we cannot answer yet

- **Which layer learns best?** Everything in this part is about cost. A layer that moves half of the bytes is not better if it needs twice as many tokens to learn the same thing. The number that matters is quality for a given cost, and a simulator of hardware can only supply one half of it.
- **How non-uniform are real experts?** We assumed that users choose at random. If some experts are more popular than others, a batch reads fewer of them and $D(B)$ is too high. We have not measured the choices of a real model at scale.
- **Can a better schedule save MLA on our chip?** The roofline says that it can be at most $4.25$ times slower than GQA. It does not say how to reach the roofline.

## A few problems to work

{% details **Question 1 [one key for all]:** Multi-query attention uses a single key-value head for all h query heads. What is its intensity for h = 32, and on which side of the corner is it on an A100? %}

With $k = 1$ the intensity is $h/k = 32$ FLOP per byte. The balance of an A100 is $153$, so the layer still waits on memory, by a factor of almost $5$. Sharing more keys would help further only if there were more heads.

{% enddetails %}

{% details **Question 2 [a stronger latent]:** Suppose MLA used r = 256 in place of 512, with everything else unchanged. At what balance would it match the grouped attention of this part? %}

The operations are $2 \times 16 \times (256 + 64) + 2 \times 16 \times 256 = 18{,}432$ FLOP. Setting $18{,}432/\pi = 2{,}048/\beta$ gives a balance of $9$. A smaller latent makes MLA attractive to more chips. Whether the model still learns is a different question.

{% enddetails %}

{% details **Question 3 [state in bf16]:** The state of Gated DeltaNet is kept in fp32. If it were stored in bf16, at what context would grouped attention begin to move more bytes? %}

The state would take $0.72$ MB to read and write in place of $1.44$, and the total about $0.79$ MB with the buffer unchanged. The crossover moves to $0.79 \times 10^6 / 2{,}048 \approx 385$ tokens. The update adds many small terms to the state, and rounding each of them to bf16 is known to harm it, so this saving is not free.

{% enddetails %}

{% details **Question 4 [fewer iterations]:** How does $T^\star$ change if Muon uses 3 iterations in place of 5? %}

The operations of Muon are proportional to the number of iterations, so $T^\star$ falls to $3/5$ of its value. For $n = 4m$ it becomes $T^\star = 2.25\,m$.

{% enddetails %}

{% details **Question 5 [sharing the work]:** In data parallel training on G GPUs, each matrix is updated by only one GPU and then sent to the others. What is $T^\star$ per GPU, ignoring communication? %}

Each GPU performs $1/G$ of the operations of Muon, but all of the operations of its own forward and backward passes. The condition becomes $F_{\text{Muon}}/G = F_{\text{passes}}$, so $T^\star$ is divided by $G$. With $8$ GPUs and a width of $2{,}048$, it falls from $7{,}700$ to about $960$ tokens per GPU.

{% enddetails %}

### That's it for Part 2! For Part 3, where the chip and the model meet, click [here](../system).
