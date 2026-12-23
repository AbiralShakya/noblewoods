---
layout: distill
title: "Training Steps and Blind Tests"
description: "A training step contains thousands of operations that never appear in a FLOP count, and its optimizer can cost more than the model. In this part we derive both effects, then test the predictions on a GPU by writing them down before the measurement."
date: 2026-12-22
future: true
htmlwidgets: true
hidden: false

section_number: 3

previous_section_url: ../bottlenecks
previous_section_name: "Part 2: Bottlenecks"

next_section_url: ../vlsr
next_section_name: "Part 4: VLSR"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba

toc:
  - name: Counting operations
  - name: Small kernels
  - subsections:
    - name: "The cost of one kernel"
    - name: "Why the residual stream is wide"
  - name: The Muon optimizer
  - subsections:
    - name: "Newton-Schulz iterations"
    - name: "When the optimizer costs as much as the model"
  - name: Blind tests
  - subsections:
    - name: "What the misses showed"
  - name: What has been checked
  - name: A few problems to work
---

The chips in Parts 1 and 2 have never been built, so the method must be tested on hardware that exists. We use a GPU, and we use training, which is harder to predict than decoding. All measurements in this part are from one NVIDIA A100 running PyTorch 2.14 in eager mode with bf16 autocast and FlashAttention-2, unless stated otherwise.

## Counting operations

As a running example, consider one training step of Qwen3-0.6B on a sequence of $T = 4{,}096$ tokens. In the forward pass, each token is multiplied by each weight, which takes one multiplication and one addition. The backward pass does the same amount of work twice, once for the gradient of the weights and once for the gradient of the activations. For $P = 0.596 \times 10^9$ parameters, this gives

$$6PT = 6 \times 0.596 \times 10^9 \times 4{,}096 = 14.6\ \text{TFLOP}.$$

Attention adds the products between queries and keys, and between scores and values. Each token attends only to the tokens before it. With $28$ layers and heads of total width $D = 2{,}048$, this is

$$6 \times 28 \times D\,T^2 = 5.8\ \text{TFLOP}.$$

The A100 performs at most $312$ TFLOP/s in bf16, so the $20.4$ TFLOP should take $65$ ms. We measured $257$ ms! Where does the rest of the time go?

## Small kernels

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

## The Muon optimizer

### Newton-Schulz iterations

After the backward pass, an optimizer updates the weights. **AdamW** applies the same few operations to each parameter independently. It moves $28$ bytes per parameter, so its time depends only on the number of parameters. For Qwen3-0.6B it takes $9.9$ ms for any batch.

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

Does this happen in practice? On Llama-3.2-1B, which has width $2{,}048$, we measured the following times.

| Tokens per step | Forward and backward (ms) | Muon (ms) |
|---:|---:|---:|
| 2,048 | 128 | 275 |
| 4,096 | 241 | 276 |
| 8,192 | 445 | 275 |

As expected, the time of Muon does not depend on the number of tokens. The two are equal at about $4{,}800$ tokens, which is earlier than $T^\star$. Our formula counts only operations, while in practice the passes also contain the small kernels.

None of this means that Muon is a poor choice, since it may need fewer steps to reach the same loss. In large runs its cost is also divided among many GPUs. It means that optimizers should be compared by the time to reach a given loss, and not by the number of steps.

{% details Llama-3.2-1B has about twice as many parameters as Qwen3-0.6B. How many times more operations should Muon perform on it? %}

The parameters of a matrix grow as $mn$ and the operations of Muon as $m^2n$, so the cost per parameter grows with $m$. Llama is twice as wide, and its layers have $2.2$ times as many parameters, so we expect about $2 \times 2.2 = 4.4$ times the operations. Summing over the actual matrices gives $45.7$ and $11.1$ TFLOP, a factor of $4.1$.

The measured times differ by only $2.5\times$, because larger products run closer to the peak speed of the GPU.

{% enddetails %}

## Blind tests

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

## What has been checked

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
| Network delay | Published GB200 timings | Our A100 fit is 2.4 times too slow |
| HBM4 energy and standby power | Nothing yet | Scaled from estimates for HBM3 |
| Switch power, whole racks | Nothing yet | Scaled from another switch |

How much does each error matter? The effect on a result is the error of a part multiplied by its share. In Part 1 the SRAM used about $1$ of $260$ mJ, so even an error of $83\%$ changes little. The HBM devices used a third and their standby power another quarter, and neither has been checked. This makes HBM4 the most valuable measurement that is still missing.

## A few problems to work

{% details **Question 1 [HBM energy]:** Suppose HBM4 costs 30% less per bit than we assume. By how much does the energy per token in Part 1 change? %}

The HBM devices use $83.4$ of $259.8$ mJ. A reduction of $30\%$ saves $25$ mJ, or about $10\%$ of the total. The length of the step does not change.

{% enddetails %}

{% details **Question 2 [fewer iterations]:** How does $T^\star$ change if Muon uses 3 iterations in place of 5? %}

The operations of Muon are proportional to the number of iterations, so $T^\star$ falls to $3/5$ of its value. For $n = 4m$ it becomes $T^\star = 2.25\,m$.

{% enddetails %}

{% details **Question 3 [sharing the work]:** In data parallel training on $G$ GPUs, each matrix is updated by only one GPU and then sent to the others. What is $T^\star$ per GPU, ignoring communication? %}

Each GPU performs $1/G$ of the operations of Muon, but all of the operations of its own forward and backward passes. The condition becomes $F_{\text{Muon}}/G = F_{\text{passes}}$, so $T^\star$ is divided by $G$. With $8$ GPUs and a width of $2{,}048$, it falls from $7{,}700$ to about $960$ tokens per GPU.

{% enddetails %}

{% details **Question 4 [compiled models]:** Our model predicts that the step of Llama-3.2-1B with Muon and 4,096 tokens takes 474 ms in eager mode and 382 ms when compiled. Why does compiling help the passes more than the optimizer? %}

A compiler can fuse several elementwise kernels into one, so that intermediate results are never written to memory. The passes contain thousands of such kernels. The time of Muon is mostly large matrix products, which cannot be fused away. In our prediction the passes fall from $235$ to $162$ ms, and the optimizer from $239$ to $220$ ms.

{% enddetails %}

### That's it for Part 3! For Part 4, where we use the simulator to answer a design question, click [here](../vlsr).
