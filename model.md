---
layout: distill
title: "The Model"
description: "Counting bytes and operations for attention, recurrent layers, Mixture of Experts, quantization recipes, and Muon, and deriving the hardware balance at which each architecture wins."
date: 2026-12-23
future: true
htmlwidgets: true
hidden: false
permalink: /model/

section_number: 2

previous_section_url: ../chip
previous_section_name: "The Chip"

next_section_url: ../system
next_section_name: "The System"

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
  - name: Shared and private bytes
  - name: Attention
    subsections:
      - name: Grouped-query attention
      - name: Multi-head latent attention
      - name: The MLA hardware crossover
      - name: Sparse attention
  - name: Recurrent layers
  - name: Sparse weights, loops, and number formats
    subsections:
      - name: Mixture of Experts
      - name: Looped layers
      - name: Number-format recipes
  - name: Training and Muon
  - name: Open questions
---

In [Part 1](../chip) we derived the chip ceilings $\pi$ and $\beta$. We now derive the third number of the roofline, the model's arithmetic intensity $I$. No circuit background is needed here. For a review of transformer tensor shapes, see [Part 4 of How to Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/)<d-cite key="scalingbook"></d-cite>.

## Shared and private bytes

Inference splits into two phases with opposite arithmetic intensities. During **prefill**, the model processes all tokens of a user's prompt in parallel, so every weight matrix multiplies a large batch of tokens at once. During **decode**, the model generates one new token per user per step, reusing the keys and values computed for earlier tokens rather than recomputing them from scratch.

Return to the toy chip ($\beta = 4\text{ B/cycle}$, $\pi = 8\text{ MAC/cycle}$). For a $4 \times 4$ weight matrix, adding users amortized memory traffic because all $B$ users multiplied against the same $16$ weights.

Now give the toy chip an attention layer during decode. For each past token in a user's conversation, the model stores a $4$-byte key $\mathbf{k}$ and a $4$-byte value $\mathbf{v}$ (four $1$-byte elements each) in that user's **KV cache**. To generate the next token, the user's query $\mathbf{q}$ dots against each past key ($4$ MACs) and accumulates the weighted value ($4$ MACs), giving $8$ MACs for $8$ bytes, or $I = 1\text{ MAC/byte}$. When a second user joins the batch, that user has a different conversation history with different cached keys and values. Two users read $16$ bytes per history token and perform $16$ MACs, leaving intensity unchanged at $I = 1$.

<figure class="fig" data-fig="shared-private">
  <div class="fig-stage"></div>
  <figcaption>Weights are shared across users, whereas KV histories are private to each user. Raising $B$ moves weights rightward on the roofline while KV history stays pinned until multiple query heads share one key-value pair.</figcaption>
</figure>

Every byte read during decoding belongs to either **shared bytes** $W$, which are weights read once for the whole batch, or **private bytes** $C$ per user, which hold that user's conversation history so total private traffic scales as $BC$.<d-footnote>In attention layers, $C$ is the growing KV cache; in recurrent or state-space layers, $C$ is a fixed-size state matrix per user.</d-footnote> If one user requires $F$ operations, the intensity of $B$ users is

$$I(B) = \frac{B F}{W + B C} \;\longrightarrow\; \frac{F}{C} \quad \text{as } B \to \infty.$$

Large batches amortize dense weights away. What remains in the large-batch limit is the private ratio $F / C$, which depends only on the **sequence mixer**, the layer that combines information across token positions.

## Attention

Because private KV history cannot be amortized across users, attention architectures try either to reuse each cached byte across more queries, to compress each token's cache entry, or to skip reading most past tokens altogether.

### Grouped-query attention

Private keys cannot be shared between users, but they can be shared among query heads of the same user. Standard **multi-head attention (MHA)** gives each of its $h$ query heads a separate key-value head ($k = h$). At the opposite extreme, **multi-query attention (MQA)** shares a single key-value head across all $h$ queries ($k = 1$). **Grouped-query attention (GQA)** sits between the two: $h$ query heads share $k$ key-value heads of dimension $d$, so each cached key-value pair is read once from memory and multiplied by a group of $G = h/k$ different queries (for example, $h = 8$ queries sharing $k = 2$ key-value heads gives $G = 4$). In BF16 ($2$ bytes per element, $2$ FLOPs per MAC), every token of context requires reading $2$ tensors (key and value, $k d$ elements each) and executing $2$ passes per query head (a $d$-element dot product with the key and a $d$-element weighted accumulation into the value),

$$
\begin{aligned}
Q_{\text{GQA}} &= 2 \cdot 2 k d = 4 k d\ \text{bytes}, \\
F_{\text{GQA}} &= 2 \cdot 2 h d = 4 h d\ \text{FLOP}, \\
I_{\text{GQA}} &= \frac{4 h d}{4 k d} = \frac{h}{k} = G\ \text{FLOP/byte}.
\end{aligned}
$$

Head dimension $d$ cancels out. Standard MHA ($G = 1$) sits at $1\text{ FLOP/byte}$, over $150\times$ below an A100's ridge point of $153\text{ FLOP/byte}$ ($312\text{ TFLOP/s}$ BF16 divided by $2.04\text{ TB/s}$ HBM). Even $8$-to-$1$ grouping ($G = 8$) leaves a GPU memory-bound during long-context decoding, while pushing all the way to MQA sacrifices key-value head diversity.

### Multi-head latent attention

**Multi-head latent attention (MLA)**, introduced in DeepSeek-V2, raises intensity without reducing the number of distinct attention heads. Instead of caching separate per-head keys and values for each past token, MLA applies **low-rank KV compression**: it projects each token's hidden state into a single shared compressed **latent vector** $$\mathbf{c}_t \in \mathbb{R}^r$$, cached alongside a small decoupled positional key of length $r_p$.<d-footnote>The positional key is kept separate because rotary position embeddings (RoPE) do not commute with the linear compression matrix.</d-footnote> Each head $j$ can reconstruct its own key via an up-projection matrix $$W_{UK}^{(j)}$$, and its own value via $$W_{UV}^{(j)}$$. Reconstructing $$\mathbf{k}_t^{(j)} = W_{UK}^{(j)} \mathbf{c}_t$$ explicitly for every past token would run a matrix-vector multiply at every context position.

By matrix associativity, we can change the multiplication order inside the attention logit between query $\mathbf{q}^{(j)}$ and past token $t$, a trick known as **matrix absorption**:

$$\bigl(\mathbf{q}^{(j)}\bigr)^\top \bigl(W_{UK}^{(j)} \mathbf{c}_t\bigr) = \underbrace{\bigl(\mathbf{q}^{(j)\top} W_{UK}^{(j)}\bigr)}_{\text{absorbed once per query}}\,\mathbf{c}_t.$$

Absorbing $W_{UK}^{(j)}$ into the query once per decoding step (independent of context length $S$), and symmetrically absorbing $W_{UV}^{(j)}$ into the output projection after attention, lets every head operate directly on the cached latent $\mathbf{c}_t$. The catch is that each absorbed query now has width $r$ instead of $d$, so every head must score against the full shared latent plus positional vector (width $r + r_p$) and accumulate a weighted latent of width $r$, trading fewer cached bytes for wider per-head dot products,

$$
\begin{aligned}
Q_{\text{MLA}} &= 2(r + r_p)\ \text{bytes}, \\
F_{\text{MLA}} &= 2 h (r + r_p) + 2 h r = 2 h (2 r + r_p)\ \text{FLOP}, \\
I_{\text{MLA}} &= h\,\frac{2 r + r_p}{r + r_p}.
\end{aligned}
$$

Compare a 2B-scale GQA layer with $h = 8, k = 2, d = 256$ ($Q_{\text{GQA}} = 2{,}048\text{ B}$, $F_{\text{GQA}} = 8{,}192\text{ FLOP}$, $I_{\text{GQA}} = 4\text{ FLOP/byte}$) against an equal-parameter MLA layer with $h = 16, r = 512, r_p = 64$. MLA reads $Q_{\text{MLA}} = 1{,}152\text{ B}$ and performs $F_{\text{MLA}} = 34{,}816\text{ FLOP}$, giving $I_{\text{MLA}} = 30.2\text{ FLOP/byte}$. MLA reads $0.56\times$ as many bytes at the price of $4.25\times$ as many FLOPs.

### The MLA hardware crossover

Whether trading extra arithmetic for fewer bytes speeds up a chip depends on the chip's compute ceiling $\pi$ and memory bandwidth $\beta$. The time per context token is

$$t = \max\!\left(\frac{F}{\pi},\;\frac{Q}{\beta}\right) = \frac{1}{\beta}\,\max\!\left(\frac{F}{\pi/\beta},\; Q\right).$$

The comparison between GQA and MLA depends only on the chip balance $\pi/\beta$. When $\pi/\beta$ is large, both layers are memory-bound and MLA wins by $Q_{\text{GQA}} / Q_{\text{MLA}} = 1.78\times$. When $\pi/\beta$ is small, both layers are compute-bound and GQA wins by $F_{\text{MLA}} / F_{\text{GQA}} = 4.25\times$. At the crossover chip (between $I_{\text{GQA}} = 4$ and $I_{\text{MLA}} = 30.2$), GQA is memory-bound while MLA is compute-bound,

$$\frac{F_{\text{MLA}}}{\pi} = \frac{Q_{\text{GQA}}}{\beta} \implies \boxed{\left(\frac{\pi}{\beta}\right)^\star = \frac{F_{\text{MLA}}}{Q_{\text{GQA}}} = \frac{34{,}816}{2{,}048} = 17\ \text{FLOP/byte}}.$$

<figure class="fig" data-fig="mla-crossover">
  <div class="fig-stage"></div>
  <figcaption>Time per context token (relative to GQA's memory floor) against chip balance $\pi/\beta$. Shipping GPUs and TPUs sit far above $17$, where MLA wins, while the 45 nm accelerator VLSR-45 sits at $4.8$, where GQA wins.</figcaption>
</figure>

The GPUs and TPUs we carry sit well above $17\text{ FLOP/byte}$, between $153$ and $560$, so by this count MLA waits less on all of them, while also reducing KV-cache memory capacity by $1.78\times$. The count assumes that both kernels reach the same share of their peaks, which measured kernels need not. On VLSR-45, whose BF16 balance is $4.8\text{ FLOP/byte}$ through its on-die bus ($1.3$ at the HBM pins), the same MLA model runs $1.9\times$ slower in end-to-end simulation: $124$ vs $241\text{ tok/s}$ on an equal-parameter 2B model at $32\text{k}$ context and $16$ users, compared with $1{,}300$ vs $869\text{ tok/s}$ on an A100. If packaging advances such as 3D-stacked DRAM or wafer-scale SRAM bring hardware balance below $17\text{ FLOP/byte}$, MLA loses its latency advantage over GQA.

{% exercise %}
Suppose an MLA layer shrinks its latent dimension from $r = 512$ to $r = 256$, keeping $h = 16$ and $r_p = 64$. What is the new crossover balance $(\pi/\beta)^\star$ against the same GQA layer ($Q_{\text{GQA}} = 2{,}048\text{ B}$)?
{% solution %}
MLA arithmetic drops to $F_{\text{MLA}} = 2 \times 16 \times (2 \cdot 256 + 64) = 18{,}432\text{ FLOP}$. Equating $F_{\text{MLA}}/\pi = Q_{\text{GQA}}/\beta$ gives

$$\left(\frac{\pi}{\beta}\right)^\star = \frac{18{,}432}{2{,}048} = 9\ \text{FLOP/byte}.$$

A smaller latent shifts the crossover leftward, making MLA win on more memory-rich chips provided model quality holds up.
{% endexercise %}

### Sparse attention

Rather than attending to every past token, **sparse attention** skips reading most of them altogether. Like skimming a book's index before pulling a few pages off the shelf, **DeepSeek Sparse Attention (DSA)** runs in two stages: a lightweight **indexer** first scores every past token against a compact $128$-element summary key ($256\text{ B}$ in BF16), and the attention layer then fetches the full $1{,}152\text{ B}$ MLA latent only for the **top-$k$** highest-scoring tokens ($k = 2{,}048$). For $S > 2{,}048$, history traffic per decoded token is

$$\underbrace{256\,S}_{\text{index scan}} + \underbrace{1{,}152 \times 2{,}048}_{\text{selected latents}}\ \text{bytes}.$$

Traffic remains linear in $S$, with an $8\times$ smaller slope than GQA ($256\text{ B}$ vs $2{,}048\text{ B}$ per token). By $S = 131{,}072$, the index scan accounts for $93\%$ of the layer's memory traffic.

## Recurrent layers

Even sparse attention must scan a history that grows linearly with context length $S$. **Recurrent** and **state-space model (SSM)** mixers, such as **Mamba-2**, **RWKV**, and **Gated DeltaNet**, eliminate $S$-dependence by replacing the growing KV cache with a fixed-size matrix state $M$ updated in place at every token.

In **Gated DeltaNet** (used in $30$ of Qwen4-35B-A3B's $40$ layers), each head maintains a $d \times d$ FP32 state matrix ($128 \times 128$, at $4$ bytes per element) that acts as a fixed-size associative table mapping keys to values. Given decay $\alpha$, step size $\eta$, key $\mathbf{k}$, value $\mathbf{v}$, and query $\mathbf{q}$, the head fades old entries by $\alpha$, checks what $M$ currently recalls under $\mathbf{k}$, writes back a rank-1 error correction toward $\mathbf{v}$ (like one step of online gradient descent), and reads the new output,

$$
\begin{aligned}
M &\leftarrow \alpha M + \eta\,\mathbf{k}\bigl(\mathbf{v} - \alpha M^\top \mathbf{k}\bigr)^\top, \\
\mathbf{o} &= M^\top \mathbf{q}.
\end{aligned}
$$

Context length $S$ does not appear in either equation, so token $100{,}000$ costs the same as token $100$. Per head, computing $M^\top \mathbf{k}$ takes $2d^2$ FLOPs, scaling $\alpha M$ takes $d^2$, adding the rank-1 update takes $2d^2$, and computing $M^\top \mathbf{q}$ takes $2d^2$, totaling $7d^2$ FLOPs ($7.4 d^2$ including gates, norms, and a short sliding-window convolution). Unlike a read-only KV cache, the FP32 state accumulates small updates in place and must be both read and written back every step, moving $2 \times 4 d^2 = 8 d^2$ bytes. At 2B scale ($11$ heads), that comes to $1.44\text{ MB}$ of state traffic (rising to $1.51\text{ MB}$ with a small convolution buffer) and $1.34\text{ MFLOP}$, giving an arithmetic intensity of

$$I_{\text{GDN}} = \frac{1.34\ \text{MFLOP}}{1.51\ \text{MB}} \approx 0.9\ \text{FLOP/byte}.$$

That intensity is lower than ungrouped multi-head attention. Gated DeltaNet wins at long context because its total traffic stays fixed, dropping below GQA's $2{,}048\,S$ bytes once $S > 1.51 \times 10^6 / 2{,}048 \approx 740$ tokens.<d-footnote>At the same 2B scale, Mamba-2 uses $36$ heads of $64 \times 128$ FP32 state, moving $2.40\text{ MB}$ for $1.54\text{ MFLOP}$ ($I \approx 0.64\text{ FLOP/byte}$). Storing Gated DeltaNet's state in BF16 would halve the crossover to roughly $385$ tokens, but round-to-nearest BF16 degrades reasoning benchmarks without stochastic rounding.</d-footnote>

<figure class="fig" data-fig="mixers-roofline">
  <div class="fig-stage"></div>
  <figcaption>Four equal-parameter token mixers (Qwen3.5-2B scale, BF16) placed on the HBM roofline. Vary $S$ and $B$, and compare the <strong>Vector units</strong> column against Arrays and HBM.</figcaption>
</figure>

The table below the roofline on VLSR-45 reveals something a single-axis roofline hides. At $B = 16$ and $S = 4{,}096$, all four mixers lie to the right of the HBM ridge point, so a two-number roofline labels them all matrix-array bound. Yet Gated DeltaNet's $1.34\text{ MFLOP}$ of decode state updates typically run in FP32 to avoid numerical drift (unless hardware supports stochastic rounding in BF16), and VLSR-45's systolic arrays support only INT8 and BF16. Even on hardware with FP32 matrix units, each user updates a private $d \times d$ state with a single vector, so decode updates cannot be batched across users into a shared matrix multiply. The state update therefore runs on the lower-throughput FP32 vector units, taking $3.94\ \mu\text{s}$ compared with $5.32\ \mu\text{s}$ on the arrays, whereas GQA needs only $0.73\ \mu\text{s}$ of vector work. Two layers at the same coordinate on a standard roofline can stress completely different circuits.

## Sparse weights, loops, and number formats

Having examined the private history term $C$, we now turn to the shared weight term $W$.

### Mixture of Experts

In a dense transformer, every token multiplies against the same feed-forward (MLP) weights, so shared weight traffic amortizes cleanly as $W / B$. A **Mixture of Experts (MoE)** layer replaces that single MLP with $E$ smaller **routed experts**, often alongside a small **shared expert** that runs on every token. A lightweight router—a tiny linear gate that scores all $E$ experts—sends each token to only $k$ of them, separating **total parameters**, which set memory capacity, from **active parameters**, which set compute per token.

In **Qwen4-35B-A3B**, each of $40$ layers holds $E = 256$ experts and routes every token to $k = 8$ of them ($35\text{ B}$ total parameters, $3.8\text{ B}$ active per token). When $B$ users decode together, different users select different experts. Under uniform independent routing, one user skips a given expert with probability $1 - k/E = 31/32$, so all $B$ users skip it with probability $(31/32)^B$. By linearity of expectation, the expected number of distinct experts fetched from HBM per layer is

$$D(B) = E\!\left(1 - \left(1 - \frac{k}{E}\right)^B\right) = 256\!\left(1 - \left(\tfrac{31}{32}\right)^B\right).$$

At $B = 1$, $D(1) = 8$. At $B = 16$, the batch makes $128$ selections across $D(16) = 102.0$ distinct experts, so each fetched expert serves only $1.26$ tokens instead of $16$. Until $B$ exceeds $E/k = 32$, each added user mostly activates experts nobody else in the batch picked, so expert weights behave like partially private bytes; only once most of the $256$ experts are already loaded ($B \gg 32$) do new users start reusing them and amortizing their weights. Summing Qwen4-35B-A3B's INT8 dense weights ($2.32\text{ GB}$), its $40$ expert layers ($3.146\text{ MB}$ per expert), and each user's private state and KV cache ($126 + 42 = 168\text{ MB}$ at $S = 4{,}096$) predicts total HBM traffic per step,

$$Q(B) = \underbrace{2.32\ \text{GB}}_{\text{dense}} + \underbrace{40 \times 3.146\ \text{MB} \cdot D(B)}_{\text{routed experts}} + \underbrace{0.168\ \text{GB} \cdot B}_{\text{private state + KV}}.$$

Against full-model simulation, this three-term formula stays within $2\%$ from $B = 1$ to $16$ before underpredicting by $12\%$ at $B = 64$, where intermediate activations outgrow on-die SRAM and spill to HBM.<d-footnote>Formula vs. simulation at $B = 1, 4, 16, 64$: $3.50$ vs $3.47\text{ GB}$ ($+1\%$), $6.84$ vs $6.84\text{ GB}$ ($0\%$), $17.84$ vs $18.25\text{ GB}$ ($-2\%$), and $41.1$ vs $46.5\text{ GB}$ ($-12\%$).</d-footnote>

<figure class="fig" data-fig="moe-batch">
  <div class="fig-stage"></div>
  <figcaption>Per-token HBM traffic of Qwen4-35B-A3B ($S = 4{,}096$, INT8 weights) split into dense projections, routed experts, and private state. Dense traffic drops as $1/B$, while expert traffic stays high past $B = 32$.</figcaption>
</figure>

### Looped layers

MoE increases total parameter count while keeping compute per token small; **looped layers** take the opposite trade. Instead of stacking distinct layer weights all the way through the network, a looped transformer such as Inkling-2-Mini runs the same layer block multiple times in sequence per token. Looping increases arithmetic intensity only when the repeated block fits inside on-die SRAM so subsequent passes reuse it without touching HBM. If the weights exceed on-die capacity, the second pass re-reads them from HBM, doubling both FLOPs and bytes and leaving intensity unchanged. Looping saves memory capacity, while on-die residency saves bandwidth.

### Number-format recipes

A more direct way to shrink $W$ is **quantization**: storing weights, and sometimes activations, in fewer bits than BF16, such as $1$-byte **FP8** or **INT8**, or half-byte 4-bit formats. Because a 4-bit number represents only $16$ distinct values, practical 4-bit formats rely on **block scaling**: each small group of $16$ or $32$ weights stores one shared higher-precision scale factor alongside its 4-bit values, adapting to local dynamic range at an overhead of only $0.25\text{–}0.5$ bits per weight. Common recipes include **INT4-AWQ**, **MXFP4**, and **NVFP4**.<d-footnote>**INT4-AWQ** pairs integer groups with per-group scales; **MXFP4** (OCP microscaling FP4) shares an 8-bit exponent scale across every $32$ elements; and **NVFP4** (NVIDIA's FP4 format) shares an FP8 scale across every $16$ elements.</d-footnote>

Calling a model "4-bit" omits where format conversion actually happens. A quantized layer specifies the format at each stage: stored weights, inter-layer activations, the conversion step before a matrix multiply, the multiplier datapath, and the accumulator.

Quantizing only the stored weights to NVFP4 on a B200 while leaving activations and matrix products in BF16 inserts $217$ standalone **widening** kernels that unpack 4-bit weights into BF16 in memory before each matrix multiply. Those kernels consume $40\%$ of the step, making NVFP4 slower than BF16 ($3{,}716$ vs $4{,}290\text{ tok/s}$). Production serving stacks avoid this with **fused recipes** that either widen in registers on the fly or compute natively in the narrow format. On VLSR-45, widening INT4 weights on the vector units lowers throughput by $84\%$, whereas widening the same bits with hardwired bit shifts into INT8 multipliers takes zero cycles. Even native FP4 multipliers carry hidden circuit cost: in 45 nm standard-cell layouts, NVFP4's per-block-of-16 scaling logic accounts for nearly half of each MAC's energy and tightens clock timing.<d-footnote>In NanGate45 layouts, NVFP4's per-block-of-16 scaling logic consumes $0.27\text{ pJ/MAC}$ out of $0.58\text{ pJ/MAC}$ total and leaves no timing margin at a $3.14\text{ ns}$ clock period without extra pipelining.</d-footnote>

Finally, halving weight precision speeds up inference only when HBM or the on-die bus is the bottleneck. On an HBM-bound 45 nm configuration running Qwen4-35B-A3B, INT4 weights add $+20\%$ throughput. On the balanced VLSR-45 chip, which is bound by the systolic arrays and local SRAM, INT4 weights add only $+2.2\%$ speed while cutting token energy by $9.4\%$.

## Training and Muon

Decode is memory-dominated because each step advances one token per user. Training flips that balance: all $T$ tokens in a microbatch pass through each $m \times n$ weight matrix together. Each weight is used $T$ times in the forward pass, performing $2mnT$ FLOPs while saving intermediate **activations** for backpropagation, and $2T$ times in the backward pass, performing $4mnT$ FLOPs to compute activation and weight **gradients**, for $6mnT$ FLOPs in total. With $T$ in the thousands, matrix intensity sits well above every accelerator's ridge point.

The **optimizer step** that updates weights from those gradients does not scale with $T$ at all. Standard mixed-precision elementwise optimizers like **AdamW** maintain FP32 master weights plus first- and second-moment **optimizer states** alongside BF16 weights and gradients, reading and writing $28$ bytes per parameter with almost no arithmetic—leaving the step strictly memory-bound.<d-footnote>Per parameter, an AdamW step reads the BF16 gradient ($2\text{ B}$), reads and writes the FP32 master weight and first/second moments ($3 \times 8 = 24\text{ B}$), and writes the updated BF16 weight ($2\text{ B}$), totaling $28\text{ B}$.</d-footnote> **Muon** flips the optimizer into matrix multiplication: instead of scaling each entry independently, it orthogonalizes each $m \times n$ ($m \le n$) momentum matrix $X$, equalizing its singular values so updates explore all directions evenly. It approximates that orthogonalization without an expensive SVD using $5$ **Newton-Schulz iterations**, a polynomial matrix-multiply recurrence,

$$
\begin{aligned}
A &= X X^\top, \\
X &\leftarrow \bigl(c_1 I + c_2 A + c_3 A^2\bigr) X,
\end{aligned}
$$

where $I$ is the $m \times m$ identity matrix and $c_1, c_2, c_3$ are fixed scalar coefficients. Each iteration executes $2m^2 n$ FLOPs for $X X^\top$, $2m^3$ for $A^2$, and $2m^2 n$ for the final product. Over $5$ iterations,

$$F_{\text{Muon}} = 5\bigl(4 m^2 n + 2 m^3\bigr).$$

Dividing by the forward-plus-backward compute $F_{\text{passes}} = 6 m n T$ gives the ratio of optimizer compute to pass compute,

$$\frac{F_{\text{Muon}}}{F_{\text{passes}}} = \frac{10}{3}\cdot\frac{m}{T}\!\left(1 + \frac{m}{2n}\right) \implies \boxed{T^\star = \frac{10}{3}\,m\!\left(1 + \frac{m}{2n}\right)}.$$

For an $m \times 4m$ MLP projection, $T^\star = 3.75\,m$. At hidden width $m = 2{,}048$, any single-GPU step with fewer than $7{,}680$ tokens spends more matrix FLOPs in Muon than in the entire forward and backward passes combined.

<figure class="fig" data-fig="muon">
  <div class="fig-stage"></div>
  <figcaption>Forward-plus-backward FLOPs compared with $5$-iteration Muon Newton-Schulz FLOPs on an $m \times 4m$ matrix. Muon's compute does not change with $T$.</figcaption>
</figure>

Measurements on an A100 running Llama-3.2-1B ($m = 2{,}048$, PyTorch 2.14 eager, BF16 autocast) show the same behavior.

| Tokens per step $T$ | Forward + backward (ms) | Muon, 5 iterations (ms) |
| ---: | ---: | ---: |
| 2,048 | 128 | 275 |
| 4,096 | 241 | 276 |
| 8,192 | 445 | 275 |

Muon stays at $275\text{–}276\text{ ms}$ across a $4\times$ sweep of $T$, while forward-plus-backward overtakes it near $4{,}800$ tokens. The measured crossover arrives earlier than $T^\star = 7{,}680$ because the forward and backward passes also pay for thousands of non-matrix-multiply kernels that we count in [Part 3](../system). Because Muon can also converge in fewer steps, optimizers should be compared in wall-clock time to a target loss rather than in step count.

{% exercise %}
In ZeRO-2 or FSDP data-parallel training across $G$ GPUs, each GPU runs forward and backward on $T$ local tokens, then updates only $1/G$ of the parameter matrices before all-gathering the updated weights. Ignoring communication, what is the per-GPU crossover token count $T^\star(G)$?
{% solution %}
Each GPU performs $F_{\text{Muon}}/G$ optimizer FLOPs against $F_{\text{passes}}$ local pass FLOPs. Setting $F_{\text{Muon}}/G = F_{\text{passes}}$ divides $T^\star$ by $G$,

$$T^\star(G) = \frac{10\,m}{3\,G}\!\left(1 + \frac{m}{2n}\right).$$

Across $G = 8$ GPUs with $m = 2{,}048$ and $n = 4m$, the crossover falls from $7{,}680$ to $960$ tokens per GPU, which is why Muon overhead becomes small in large data-parallel runs.
{% endexercise %}

## Open questions

Everything in this part prices hardware cost rather than model quality. A mixer that halves memory traffic still loses if it requires twice as many parameters or tokens to match validation loss. Our MoE formula also assumes uniform routing, which gives an upper bound on $D(B)$. Real routing skew reduces the number of distinct experts loaded on one chip while creating load imbalance across chips under **expert parallelism**, where each chip holds a subset of experts.

[Next, Part 3 (The System) &rarr;](../system)
