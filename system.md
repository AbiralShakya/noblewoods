---
layout: distill
title: "The System"
description: "Why an aggregate roofline misses step time by nearly three times, where token energy goes, how eager kernels and rack interconnects behave, and how the model validates against real GPUs."
date: 2026-12-23
future: true
htmlwidgets: true
hidden: false
permalink: /system/

section_number: 3

previous_section_url: ../model
previous_section_name: "The Model"

next_section_url: ../vlsr
next_section_name: "Putting It Together"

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
  - name: Mapping and scheduling
  - name: Per-operation rooflines
  - name: Additive energy
  - name: Shifting bottlenecks
  - name: Small kernels in eager training
  - name: Multi-chip scaling
    subsections:
      - name: Tensor parallelism
      - name: Expert parallelism
      - name: Powered links and port sizing
      - name: Switches and tori
  - name: Validation and uncertainty
    subsections:
      - name: GPU validation
      - name: Ranking shipping accelerators
      - name: Correlated error analysis
  - name: Open questions
---

In [Part 1](../chip) we derived the chip's physical ceilings, and in [Part 2](../model) we counted the model's bytes and operations. Putting the two together requires deciding how each operation in a step is mapped and scheduled onto the chip's compute units and memories. Once every operation has a schedule, we can compare an aggregate roofline against per-operation accounting, trace where token energy goes on one die and across a $64$-chip rack, and validate the model against real silicon.

## Mapping and scheduling

A decoding step is a directed graph of over a thousand operations: linear projections, attention products, normalizations, activations, and state updates. Before we can price latency and energy, the system must assign each operation to a compute unit, decide which adjacent operations share on-chip storage, and tile every matrix multiply to fit the chip's arrays and memories.

Unit assignment and **fusion** set the operation graph's traffic. Low-precision matrix multiplications route to the systolic arrays or Tensor Cores, while nonlinear elementwise ops, casts, and FP32 state updates route to the vector units. Fusing adjacent operations—such as widening quantized weights on the fly or pairing a matrix multiply with its following activation—keeps intermediate tensors in registers or local SRAM instead of round-tripping them through HBM. Tiny per-token matrix products, such as router gates or residual-mixing weights that would leave most of a systolic array empty, can also lower to the vector units' **fused multiply-add (FMA)** lanes when doing so avoids heavy tile padding.

For every matrix multiplication that runs on the arrays, a **mapper** slices the reduction and output dimensions into tiles that fit each level of on-chip memory and picks the order in which tiles stream through the hardware. On VLSR-45, the weight-stationary systolic arrays pin each weight block inside the grid, so the tile schedule directly determines fold counts, pipeline fill and drain, tile padding, and **reuse traffic**—how many times a matrix too large for local SRAM must be re-read from shared SRAM or HBM. More general accelerators can also choose whether weights, inputs, or partial sums stay stationary inside the array.

For fast design-space sweeps—and on accelerators with a fixed hardware dataflow—VLSR's built-in **analytical mapper** computes tile counts, array cycles, and reuse traffic directly from the array geometry and memory capacities. When searching over arbitrary loop orderings, tile sizes, and buffer assignments, VLSR delegates matrix operations to **AccelForge**, an automated mapping optimizer that searches valid tiled schedules under the chip's SRAM capacity and port constraints and returns the best-performing schedule. With every operation assigned a unit, a tiled schedule, and its exact byte traffic at each boundary, we can price the full step. To see how much sequential scheduling costs in practice, we first pool all of that scheduled work into a naive aggregate roofline floor and then compare it against the full per-operation step time.

## Per-operation rooflines

Start with one user decoding Qwen4-35B-A3B ($S = 4{,}096$, INT8 weights, $25^\circ\text{C}$) on the 45 nm baseline chip. Pooling total step work at each boundary $b$ and dividing by its peak rate produces the aggregate floor times $T_b$.

| Boundary | Work per token | Peak rate | Floor $T_b$ (ms) |
| :--- | ---: | ---: | ---: |
| <span class="c-bus">On-die bus</span> | 3.469 GB | 1.13 TB/s | **3.08** |
| <span class="c-sram">Local SRAM</span> | 0.574 GB | 0.34 TB/s | 1.69 |
| <span class="c-vpu">Vector units</span> | 0.126 GFLOP | 0.34 TFLOP/s (FMA) | 1.70 |
| <span class="c-hbm">HBM4 pins</span> | 3.469 GB | 4.10 TB/s | 0.85 |
| <span class="c-mxu">Matrix arrays</span> | 7.003 GFLOP | 10.88 TOP/s | 0.68 |

The vector units perform less than $2\%$ of the arithmetic yet take more than twice the floor time of the matrix arrays, because nonlinear operations such as divisions, exponentials, and type casts require multi-cycle or narrower pipelines and execute far below the $0.34\text{ TFLOP/s}$ FMA ceiling.<d-footnote>The routed special-function unit (SFU) accelerates reciprocal, inverse square root, $\log_2$, and $\exp_2$ to one issue per cycle in $8{,}517\ \mu\text{m}^2$ per bank using an Oberman-Siu lookup table with linear interpolation<d-cite key="oberman2005"></d-cite>. Without it, the 45 nm chip loses $10\text{–}15\%$ throughput, and a naive linear $\log_2$ flips $72\%$ of Gumbel-max token-sampling draws (which evaluate $\log_2$ near $1$) until a series expansion near $1$ is added.</d-footnote> Taking the largest floor across all five boundaries gives the aggregate roofline bound,

$$t_{\text{roofline}} = \max_b T_b = 3.08\ \text{ms} \quad (325\ \text{tok/s}).$$

The full per-operation VLSR run takes $t_{\text{step}} = 8.79\text{ ms}$ ($113.7\text{ tok/s}$), which is $2.86\times$ slower than the aggregate roofline.

The remaining $5.71\text{ ms}$ comes from sequential composition across boundaries and from weight-refill stalls inside the matrix arrays. Start with the structural gap from the exercise in [Part 0](..). Let $t_{i,b}$ be the time operation $i$ requires on boundary $b$, so $T_b = \sum_i t_{i,b}$. Because dependent operations run sequentially, idle cycles left on one boundary during operation $i$ cannot be saved and transferred to operation $i + 1$: if a normalization stalls on the vector unit while the matrix array sits idle, and the next projection stalls on the matrix array while the vector unit sits idle, the two stalls add instead of overlapping. The step therefore takes $\sum_i \max_b t_{i,b}$, whereas the aggregate roofline computes $\max_b \sum_i t_{i,b}$.

<figure class="fig" data-fig="jensen-gap">
  <div class="fig-stage"></div>
  <figcaption>The toy chip running two dependent operations sequentially ($\sum_i \max_b t_{i,b}$) compared with the aggregate roofline ($\max_b \sum_i t_{i,b}$).</figcaption>
</figure>

Because every $t_{i,b} \ge 0$ satisfies $\max_b t_{i,b} \le \sum_b t_{i,b}$, summing over all operations $i$ gives a two-sided bound across $k$ boundaries,

$$
\begin{aligned}
\max_b T_b \;&\le\; \sum_i \max_b t_{i,b} \\
&\le\; \sum_i \sum_b t_{i,b} \;=\; \sum_b T_b \;\le\; k \cdot \max_b T_b.
\end{aligned}
$$

With $k = 2$ boundaries (compute and memory), swapping sum and maximum loses at most a factor of $2$. With $k = 5$ boundaries whose totals $T_b$ are comparable and whose operations stall on different units, the aggregate roofline can underestimate step time by up to a factor of $k$.

{% exercise %}
Construct a step with $k$ operations across $k$ boundaries that attains $\sum_i \max_b t_{i,b} = k \cdot \max_b T_b$ with equality.
{% solution %}
Give operation $i$ ($i = 1, \dots, k$) a workload of $1$ second on boundary $i$ and $0$ on all other boundaries ($t_{i,b} = \delta_{ib}$). Each boundary total is $T_b = 1$, so the aggregate roofline predicts $\max_b T_b = 1$ second. Executed sequentially, each operation takes $\max_b t_{i,b} = 1$ second and the step lasts $k$ seconds, reaching the factor-of-$k$ bound exactly.
{% endexercise %}

Sequential composition explains only part of the $5.71\text{ ms}$ gap. The larger microarchitectural effect appears when we group all $1{,}393$ operations of Qwen4-35B-A3B at batch $1$ by whichever boundary attains $\max_b t_{i,b}$.

<figure class="fig" data-fig="bound-bars">
  <div class="fig-stage"></div>
  <figcaption>Per-operation binding share of the $8.79\text{ ms}$ single-user Qwen4-35B-A3B step on VLSR-45. The matrix arrays have the smallest aggregate floor ($0.68\text{ ms}$) yet limit $76\%$ of the step.</figcaption>
</figure>

The matrix arrays had the smallest aggregate FLOP floor ($0.68\text{ ms}$), yet they bind $76\%$ ($6.67\text{ ms}$) of the step. This comes from the weight-load floor derived in [Part 1](../chip). At $B = 1$, each weight block serves a single token while still occupying the array for the $R / r = 8$ cycles required to refill the shadow registers through the skew triangle, inflating array busy time from $0.68\text{ ms}$ to $6.57\text{ ms}$. A pure FLOP-divided-by-peak roofline misses refill stalls because no extra multiplications occur.

## Additive energy

Boundaries can overlap in time so that only the slowest stage sets latency, whereas energy adds directly across every component<d-cite key="choi2013roofline"></d-cite>. Evaluating the energy equation from [Part 0](..) on the same single-user Qwen4-35B-A3B step ($8.793\text{ ms}$) yields $527.8\text{ mJ}$ per token.

Dynamic HBM4 reads spend $8 \times 3.469\text{ GB} \times 3.195\text{ pJ/bit} = 88.7\text{ mJ}$ by hand, and $94.4\text{ mJ}$ in VLSR once the overhead of opening and closing DRAM bank rows is included.<d-footnote>DRAM row activations (opening a bank row) and precharges (closing it before opening another).</d-footnote> The on-die bus ($15.0\text{ mJ}$), HBM attachment across the interposer and physical-layer interface ($6.3\text{ mJ}$), controllers and power grid ($1.6\text{ mJ}$), and SRAM ($2.0\text{ mJ}$) add $24.9\text{ mJ}$ more. All INT8 matrix multiplications and vector operations together spend only $26.3\text{ mJ}$, or $5.0\%$ of the token's energy.

The remaining $382.3\text{ mJ}$ ($72\%$ of the total) comes from always-on background power. The chip draws $31.87\text{ W}$ continuously even when idle ($21.6\text{ W}$ of HBM4 standby scaled from HBM3E plus transistor leakage), contributing $280.3\text{ mJ}$ over $8.793\text{ ms}$. Even with **clock gating** enabled to switch off the clock inside idle arrays and vector banks, the shared **clock trees**—the distribution wiring that carries the clock signal across the die to active units—still toggle every cycle and add another $102.0\text{ mJ}$.

<figure class="fig" data-fig="energy-bars">
  <div class="fig-stage"></div>
  <figcaption>Per-token energy breakdown of Qwen4-35B-A3B on VLSR-45 ($4{,}096$ context, $25^\circ\text{C}$). Switch between $1$ and $16$ users to see batching cut total energy from $528$ to $187\text{ mJ/token}$ by amortizing standby power and dense weights.</figcaption>
</figure>

The $P_{\text{bg}}\,t_{\text{step}}$ term couples speed directly to energy. Shortening $t_{\text{step}}$ reduces background energy proportionally even when dynamic byte traffic stays identical. At $B = 1$, a $20\%$ reduction in step time saves $56\text{ mJ}$ in standby energy alone, which easily outweighs a $5\%$ increase in dynamic switching energy, provided the chip then has other work or can sleep. If it waits for the next request instead, it pays that standby energy while waiting and saves nothing ([Part 4](../vlsr)). Dividing total step energy by step duration also yields the chip's average power ($P = E_{\text{step}} / t_{\text{step}} = 60.0\text{ W}$ here), which feeds the per-block thermal balance when checking steady-state junction temperatures.

## Shifting bottlenecks

An idealized paper model of the 45 nm chip predicts $624\text{ tok/s}$ at $16$ users on Qwen4-35B-A3B, assuming a bus wider than the die edge, a simultaneous broadcast weight loader, zero-cost synchronization across the $500\text{ MHz}$ SRAM clock-domain crossing, and nominal (typical-corner) rather than worst-case slow transistors. Under those assumptions, HBM bandwidth appears to be the bottleneck and 4-bit weights look like the highest-leverage optimization. Enforcing each physical constraint from [Part 1](../chip) in turn changes both the throughput and the architectural conclusion: once the chip is physically buildable, the bottleneck moves to the matrix arrays and local SRAM.

<figure class="fig" data-fig="realism-ladder">
  <div class="fig-stage"></div>
  <figcaption>Removing one unphysical assumption at a time on Qwen4-35B-A3B ($B = 16$, $S = 4{,}096$). Step through the sequence to trace throughput from $624$ down to $306\text{ tok/s}$ and then up to $351\text{ tok/s}$ under the $128 \times 64$ redesign.</figcaption>
</figure>

Over-simplifying the hardware schedule in the opposite direction—assuming unnecessary serialization—also distorts throughput. Staging all $321\text{ MB}$ of a layer's routed experts into SRAM before running general matrix multiplications (GEMMs) is impossible on a die with $19\text{ MiB}$ of SRAM; streaming experts directly from HBM behind a $256\text{ KiB}$ reorder buffer (which catches out-of-order DRAM replies) avoids that stall. Likewise, in long-context attention—where cached keys are processed in blocks that fit inside local SRAM—buffering multiple partial-sum stripes lets the next block of keys launch immediately instead of draining the systolic array between every block, raising throughput by $14\%$ on dense Qwen3-8B.<d-footnote>Similarly, in a fused GEMM-plus-activation, summing array compute and SRAM reads is overly pessimistic. Cycle-level simulation shows that the array overlaps its own partial-sum SRAM traffic and only the downstream vector stage waits in series, giving $\max(t_{\text{arr}}, t_{\text{SRAM,arr}}) + \max(t_{\text{vec}}, t_{\text{SRAM,vec}})$, which is $1.38\times$ faster on Qwen3-8B prefill than a serialized estimate.</d-footnote>

Now consider the last step on the ladder, replacing eight $64 \times 64$ arrays with four $128 \times 64$ arrays at $B = 16$. On the VLSR-45 baseline, the step takes $52.35\text{ ms}$, of which $18.79\text{ ms}$ sits in operations limited by local SRAM. Because $128$-row arrays accumulate twice as many inner-product terms before writing out—halving partial-sum SRAM traffic—**Amdahl's law** (which shrinks an accelerated component's share of runtime directly by its speedup factor) predicts that halving the $18.79\text{ ms}$ SRAM share cuts step time directly to

$$t_{\text{Amdahl}} = 52.35 - \frac{18.79}{2} = 42.95\ \text{ms} \quad (373\ \text{tok/s}).$$

The full simulation takes $45.56\text{ ms}$ ($351.2\text{ tok/s}$), recovering $6.8\text{ ms}$ instead of $9.4\text{ ms}$. Speeding up boundary $b$ by a factor $s$ lowers $t_{i,b}$ only until operation $i$ meets its second-slowest boundary,

$$t_i' = \max\!\left(\frac{t_{i,b}}{s},\;\; \max_{c \neq b} t_{i,c}\right).$$

If a kernel needs $10\ \mu\text{s}$ of SRAM and $6\ \mu\text{s}$ of arrays, doubling SRAM speed reduces its duration to $\max(5, 6) = 6\ \mu\text{s}$ rather than $5\ \mu\text{s}$. Amdahl's law omits the second ceiling and therefore gives only an upper bound on speedup.

## Small kernels in eager training

Shipping GPUs running standard deep-learning frameworks face an overhead that does not appear in a static ASIC schedule. In PyTorch's default **eager mode**, Python executes one line at a time without seeing what comes next, so the host CPU dispatches each operation to the GPU immediately as a separate kernel rather than fusing operations ahead of time. Under **BF16 autocast** (automatic mixed precision), the framework runs matrix multiplications in BF16 while keeping master weights and numerically sensitive reductions in FP32.

Consider one training step of Qwen3-0.6B ($P = 0.596 \times 10^9$ parameters, $28$ layers, total head width $D = 2{,}048$) at sequence length $T = 4{,}096$ on an NVIDIA A100-SXM4-80GB running PyTorch 2.14 in eager mode with BF16 autocast and FlashAttention-2. Linear projections take $6 P T = 14.6\text{ TFLOP}$ and causal attention adds $6 \times 28 \times D T^2 = 5.8\text{ TFLOP}$, totaling $20.4\text{ TFLOP}$. Divided by the A100's $312\text{ TFLOP/s}$ BF16 peak, the compute floor is $65\text{ ms}$. On hardware, the step takes $257\text{ ms}$.

The extra $192\text{ ms}$ comes from small non-GEMM kernels. Take a single root-mean-square layer normalization,

$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{w} \odot \mathbf{x}}{\sqrt{\text{mean}(\mathbf{x}^2) + \epsilon}}.$$

In eager PyTorch, that equation launches $6$ separate GPU kernels in the forward pass (squaring, mean reduction, adding $\epsilon$, reciprocal square root, scaling, and casting) and $14$ in the backward pass. Across $28$ layers, one Qwen3-0.6B training step dispatches roughly $5{,}300$ kernels, only a few hundred of which are GEMMs or FlashAttention. Every small elementwise kernel pays a fixed CPU-to-GPU **launch latency**<d-footnote>The time for the CPU to queue a command through the driver and the GPU command processor to dispatch thread blocks onto the array.</d-footnote> plus the HBM transfer time needed to read an activation tensor, apply one operation, and write it back,

$$t_{\text{kernel}} = 2.84\ \mu\text{s} + \frac{\text{bytes read and written}}{1.60\ \text{TB/s}}.$$

Neither constant was fitted to a training run. The latency comes from an inference profile and the bandwidth from a published benchmark of one activation function.

<figure class="fig" data-fig="kernel-launch">
  <div class="fig-stage"></div>
  <figcaption>Fixed launch overhead compared with HBM streaming time for one FP32 elementwise kernel ($8 T d$ bytes read and written) on an A100. Launch time dominates below $4.5\text{ MB}$ ($T \approx 550$ tokens at $d = 1{,}024$).</figcaption>
</figure>

Launch latency accounts for only $5{,}300 \times 2.84\ \mu\text{s} = 15\text{ ms}$. The rest of the $192\text{ ms}$ is HBM bandwidth spent moving FP32 tensors, even under BF16 autocast. Because autocast leaves master weights (including the embedding table) in FP32, the embedding lookup outputs an FP32 residual stream. When layer $0$'s BF16 attention output is added onto that stream, PyTorch promotes the sum to FP32. By induction, the entire residual stream stays FP32 through every layer, doubling the traffic of every RMSNorm, residual add, and cast.

Accounting for eager-mode kernel launch overhead and small elementwise kernels brings predicted A100 training-step times within $3.2\%$ median error across $16$ measured steps. On sub-billion-parameter models, small non-GEMM kernels account for $44\%$ to $68\%$ of an eager training step. Recording kernel launches into a **CUDA graph** (a replayable GPU command list recorded once and replayed without per-kernel CPU handoffs) trims only the launch latency, while **`torch.compile`** (PyTorch's graph compiler) fuses chains of elementwise operations into single kernels so intermediate tensors stay in on-chip registers rather than round-tripping through HBM. That fusion substantially shortens forward and backward passes ($235 \to 162\text{ ms}$ on Llama-3.2-1B) while barely changing the Muon optimizer ($239 \to 220\text{ ms}$), whose step is already spent in unfusable GEMMs.

## Multi-chip scaling

When a model does not fit on one chip, or needs lower latency than a single chip can provide, we shard it across $N$ chips. **Pipeline parallelism (PP)** places consecutive layers on different chips; it uses simple point-to-point handoffs and raises aggregate throughput, but a single token still traverses every layer in sequence, so PP cannot cut single-user latency. To lower latency or pool larger batches across a rack, we instead shard within each layer using **tensor parallelism (TP)** or across MoE experts using **expert parallelism (EP)**. Both rely on **collectives**, synchronized multi-chip communication patterns such as AllReduce and All-to-All, which introduce a network boundary alongside HBM and compute.

### Tensor parallelism

Tensor parallelism splits each layer's weight matrices across $N$ chips so that every chip computes a partial output for the same token. To recombine those partial sums before the next nonlinear layer, the chips run an **AllReduce** collective, which sums every chip's partial tensor and delivers the complete sum back to every chip ($L$ exchanges per step, $2$ per transformer block: one after attention and one after the MLP).

Suppose one chip runs a step in time $C$, and a fraction $r$ of the work cannot be sharded (layer norms, routers, residual-stream mixing) and is therefore replicated on every chip. In a **ring AllReduce**, chips pass tensor slices around a logical ring in two phases—a reduce-scatter that sums each slice onto its owning chip, followed by an all-gather that broadcasts the finished slices back around—with each phase taking $N - 1$ sequential neighbor-to-neighbor hops. When decode payloads are only tens of kilobytes per token, putting the bits on the wire ($Q / BW$) is negligible compared with the fixed hop-plus-software latency per step, so ring AllReduce time grows linearly with $N$ as $a N$ per exchange.<d-footnote>The per-chip slope $a$ combines the reduce-scatter and all-gather hops around the ring. Tree and switch-assisted AllReduce algorithms reduce hop count at large $N$, but for small decode payloads, software and per-hop latency still dominate.</d-footnote> Per-chip step time is

$$t_{\text{TP}}(N) = C\!\left(r + \frac{1 - r}{N}\right) + L a N.$$

Setting $r = 0$, communication overtakes compute at the crossover chip count

$$L a N = \frac{C}{N} \implies \boxed{N^\star = \sqrt{\frac{C}{L a}}}.$$

Because $N^\star$ scales with the square root of $C / (L a)$, cutting network latency by $4\times$ only doubles the useful chip count, and a faster individual chip (smaller $C$) hits its scaling wall at fewer chips.

<figure class="fig" data-fig="rack-scaling">
  <div class="fig-stage"></div>
  <figcaption>Tensor-parallel scaling of Qwen3-8B ($C = 61.3\text{ ms}$, $L = 72$ exchanges, $r = 7.7\%$) across $N$ VLSR-45 chips at $B = 16$, comparing fitted A100 NVLink latency ($6.8\ \mu\text{s}$) with published GB200 latency ($2.7\ \mu\text{s}$).</figcaption>
</figure>

On Qwen4-35B-A3B, the replicated fraction $r$ dominates even sooner. Sharding across $16$ chips would ideally reduce its $52.3\text{ ms}$ step to $3.3\text{ ms}$, yet simulation gives $13.0\text{ ms}$ of per-chip compute plus $0.3\text{ ms}$ of network latency. Qwen4 maintains four parallel residual streams (hyper-connections) that are replicated on every chip, capping tensor-parallel efficiency at $25.1\%$ even on a zero-latency interconnect.

### Expert parallelism

Mixture-of-experts models scale much better under expert parallelism. Place $4$ of Qwen4's $256$ experts on each of $N = 64$ chips, run $16$ independent users per chip ($1{,}024$ users across the rack), and use an **All-to-All** collective to exchange tokens. Unlike AllReduce, where every chip receives the same summed tensor, All-to-All is a personalized scatter-gather: each chip sends each token to whichever chips hold its $8$ selected experts, and a second All-to-All returns the processed outputs to their originating chips.

Recall the occupancy curve from [Part 2](../model). A single chip serving $16$ users loaded $D(16) = 102$ distinct experts per layer at $1.25$ tokens per expert. Across $64$ chips serving $1{,}024$ users together, each chip reads only its own $4$ experts, and each expert processes $1{,}024 \times 8 / 256 = 32$ tokens. Per-chip HBM traffic drops from $18.25\text{ GB}$ to $5.9\text{ GB}$ per step, shortening compute time from $52.3\text{ ms}$ to $38.5\text{ ms}$.

The rack produces $1.35\times$ more tokens per chip ($135\%$ scaling efficiency under GB200 collective latency, or $79\%$ under A100 latency) than a standalone chip. Efficiency exceeds $100\%$ because $64$ chips pool a $1{,}024$-user batch for expert weight reuse without forcing any user to pay single-chip latency for $1{,}024$ users.

### Powered links and port sizing

Running Qwen4 across $64$ expert-parallel chips increases per-token energy more than $3.5\times$, from $0.180\text{ J}$ on one chip to $0.647\text{ J}$ in the rack. Nearly all of that increase comes from the interconnect, even though very few bytes cross it.

Each token visits $8$ experts in each of $40$ layers, sending a $2{,}048$-byte INT8 activation vector out and receiving $2{,}048$ bytes back,

$$Q_{\text{net}} = 40 \times 8 \times 2 \times 2{,}048\ \text{B} = 1.31\ \text{MB/token}.$$

With $16$ users per chip, each chip transmits $21\text{ MB}$ per step. Across an NVLink-class $900\text{ GB/s}$ unidirectional port, transmitting $21\text{ MB}$ takes $23\ \mu\text{s}$ out of a $38{,}730\ \mu\text{s}$ step, giving a link utilization of

$$u = \frac{23\ \mu\text{s}}{38{,}730\ \mu\text{s}} = 0.06\%.$$

Unlike an on-die CMOS wire, which spends $CV^2$ energy only when a bit toggles, off-package links must keep their analog transceivers and external **packet switches** powered and clock-synchronized continuously—sending idle keep-alive patterns whenever no payload is waiting.<d-footnote>Off-package links use high-speed **SerDes** (serializer-deserializer) transceivers to pack parallel on-die bits onto differential copper pairs or optical fibers, backed by **phase-locked loops (PLLs)** to keep transmitter and receiver clocks locked and **retimers** to regenerate attenuated waveforms over longer boards and cables. Dropping link lock would take microseconds to re-acquire, so the analog front-ends stay biased and transmit idle alignment symbols whenever the queue is empty.</d-footnote> As a result, a link fabric draws constant static power $P$ regardless of utilization. If it runs at aggregate bandwidth $BW$, the effective energy per payload bit scales as $1 / u$,

$$e_{\text{eff}} = \frac{P}{u \cdot BW}.$$

Our baseline $64$-chip switched rack assumes $36$ switch chips drawing $13.5\text{ kW}$ ($374\text{ W}$ each, scaled from a published InfiniBand switch) for $461\text{ Tb/s}$ of total capacity. At $u = 100\%$, that corresponds to $29\text{ pJ/bit}$. At $u = 0.06\%$, each payload bit costs $50{,}000\text{ pJ/bit}$, over $15{,}000\times$ the energy of reading the same bit from HBM.

{% exercise %}
Suppose a rack's compute chips draw power $P_c$, its full-width switch fabric draws power $P_s$, and installing a fraction $f \in (0, 1]$ of the full port width gives step time $t(f) = t_0 + k/f$, where $t_0$ is compute plus fixed latency and $k$ is full-port serialization time. Find the port fraction $f^\star$ that minimizes step energy $E(f) = (P_c + P_s f)\,t(f)$, and evaluate it for our $64$-chip rack ($P_c = 3.0\text{ kW}$, $P_s = 13.5\text{ kW}$, $k = 0.041\text{ ms}$, $t_0 = 38.7\text{ ms}$).
{% solution %}
Expanding $E(f)$ gives

$$E(f) = P_c t_0 + P_s k + P_s t_0 f + \frac{P_c k}{f}.$$

Setting $dE/df = P_s t_0 - P_c k / f^2 = 0$ yields the energy-optimal port fraction

$$\boxed{f^\star = \sqrt{\frac{P_c\,k}{P_s\,t_0}}}.$$

Substituting the rack numbers gives $f^\star = \sqrt{(3.0 \times 0.041)/(13.5 \times 38.7)} \approx 1/65$, meaning even a single switch chip out of $36$ minimizes decode energy while adding only $4\%$ to step time.
{% endexercise %}

<figure class="fig" data-fig="port-sizing">
  <div class="fig-stage"></div>
  <figcaption>Energy per token on the $64$-chip expert-parallel rack as a function of installed port fraction $f$. Sizing the port to $1/8$ reduces rack energy from $0.647$ to $0.188\text{ J/token}$ for a $0.7\%$ latency increase.</figcaption>
</figure>

On-die wire energy is set by length, whereas powered-link energy is set by utilization. Decode pools benefit from narrow ports sized to actual traffic, leaving full-width fabrics for prefill and training pools where payloads are orders of magnitude larger. The physical link medium follows a sharp reach boundary rather than an energy crossover. Passive copper is cheaper per bit ($1.3\text{–}2.2\text{ pJ/bit}$) until high-frequency signal loss degrades the waveform past recovery at $0.47\text{–}1.48\text{ m}$ ($200\text{ Gb/s}$ per lane); beyond that reach, optical transceivers (pluggable modules or co-packaged silicon photonics at $5.4\text{–}6.3\text{ pJ/bit}$) take over across rack distances.<d-footnote>Across $25$ published SerDes transceivers, passive copper fits $e = 0.644 + 0.055\,\ell\text{ pJ/bit}$ against channel loss $\ell$ in dB ($29\%$ held-out median error). At $200\text{ Gb/s}$ per lane, IEEE Channel Operating Margin crosses its $3\text{ dB}$ failure threshold at $26.5\text{ dB}$, capping passive copper at $0.47\text{–}1.48\text{ m}$ depending on host loss. Optics therefore enters where copper stops reaching rather than where their energies cross.</d-footnote>

### Switches and tori

An alternative to external packet switches is connecting every chip directly to its neighbors in a $d$-dimensional torus, as Google TPUs do over Inter-Chip Interconnect (ICI) ports<d-cite key="scalingbook"></d-cite><d-cite key="jouppi2023tpuv4"></d-cite>. In a $4 \times 4 \times 4$ 3D torus of $64$ chips, each chip has $6$ bidirectional links—two along each axis, wrapping around at opposite faces of the cube to form three closed rings.

Whereas a **non-blocking switch** lets any permutation of chips communicate simultaneously at full port speed in a single hop, a direct-connect torus has lower **bisection bandwidth**, the total link capacity crossing a cut that halves the rack. Messages to non-neighbors must hop across intermediate chips and consume link bandwidth on every hop. Along a $k$-chip ring, the farthest chip is $k / 2$ hops away, so the average shortest-path distance (including self) is half that, $k / 4$. Across $3$ independent axes, the mean **hop count** of a uniform All-to-All is

$$\bar{h} = 3 \times \frac{k}{4} = 3\ \text{hops for } k = 4.$$

If each chip emits $Q$ bytes across the rack and its total port bandwidth $BW$ is divided among its $6$ links, every byte consumes $\bar{h}$ link traversals, giving

$$t_{\text{all-to-all}} \ge \frac{\bar{h}\,Q}{BW},$$

which is $3\times$ the serialization time of a non-blocking switch. For an AllReduce, splitting the tensor into $3$ pieces and pipelining around all $3$ axes in both directions keeps every link busy with no multi-hop penalty, matching a ring of equal aggregate bandwidth<d-cite key="scalingbook"></d-cite>. Because communication on our $64$-chip EP decode step is under $1\text{ ms}$ out of $38.9\text{ ms}$, the $3\times$ All-to-All serialization factor lengthens step time by only $0.2\%$ (or roughly $2\%$ if per-hop software latency is $3\ \mu\text{s}$ instead of $1\ \mu\text{s}$).

Energy is harder to settle because the ranking depends on drawing the power boundary consistently. A mixed-basis comparison estimates switches from full product wall power (an InfiniBand chassis including fans and power supplies) while estimating the torus from bare transceiver circuits, omitting the on-die router every torus chip needs to forward neighbor traffic. That asymmetry makes the torus look $2.8\times$ more efficient ($0.14$ vs. $0.39\text{ J/token}$ for an $18$-switch rack). Placing both topologies on the same accounting basis narrows or reverses that gap.

| 64-chip EP rack energy (J/token), full port | Switched (18 switches) | 3D torus ($4 \times 4 \times 4$) | Lower energy |
| :--- | ---: | ---: | :--- |
| Mixed basis (switch chassis vs. bare lanes) | 0.39 | 0.14 | Torus ($2.8\times$) |
| Both estimated from bare link circuits | 0.16 | 0.14 | Torus ($1.14\times$) |
| Both estimated from product switch or router power | 0.39 | 0.62 | **Switches ($1.59\times$)** |

Neither matched row is exact, because a switch crossbar is not free and chassis fans do not sit inside an on-die router. Without published power measurements for an NVLink switch tray or a TPU ICI router, the full-port winner remains open. At $f = 1/8$ port width, switches land in $0.12\text{–}0.17\text{ J/token}$ and the torus lands in $0.12\text{–}0.18\text{ J/token}$, so port sizing matters much more than topology.

## Validation and uncertainty

### GPU validation

Because neither the baseline nor the redesigned 45 nm chip has been fabricated, we validate VLSR's latency accounting against measured runs on real NVIDIA GPUs across both serving and training workloads, locking model parameters before evaluating held-out models and batch sizes.

On single-GPU inference under the **vLLM** serving engine (`Qwen3.5-2B` on an A100-SXM4-80GB), held-out decode steps match hardware within $2.5\%$ median error and $7.2\%$ worst-case error. On eager-mode A100-SXM4-80GB training, we benchmarked $24$ whole-step configurations spanning forward pass, backward pass, AdamW, and $5$-iteration Muon (a matrix-orthogonalization optimizer) across Qwen3-0.6B and an unseen Llama-3.2-1B at three batch and sequence points.

<figure class="fig" data-fig="blind-test">
  <div class="fig-stage"></div>
  <figcaption>Predicted versus measured A100 training step times across $24$ configurations for Qwen3-0.6B and Llama-3.2-1B. Forward, backward, and AdamW predictions fall within $8\%$ of hardware, whereas $5$-iteration Muon steps are consistently $13\text{–}15\%$ faster than silicon.</figcaption>
</figure>

All $18$ forward, backward, and AdamW predictions—including all $9$ points on the unseen Llama-3.2-1B—fall within $8\%$ of measured silicon time. The $6$ Muon configurations expose a systematic physical gap: predicted step times run $13\%$ to $15\%$ faster than hardware across every shape, likely because Muon's near-square $m \times m$ and $m \times n$ GEMMs hit tile shapes outside the regime where the A100 GEMM efficiency curve was calibrated.

That is one of five blind tests, each with its predictions and tolerances written down before the run. Most of the others did worse.

| Blind test | Passed | What it exposed |
| :--- | ---: | :--- |
| SmolLM2-135M, A100 training | 1 / 12 | Head dimension $64$ runs a different FlashAttention kernel than the one modeled |
| SmolLM2-360M, A100 training | 13 / 20 | GEMMs predicted $12\text{–}22\%$ too fast, from a wrong assumption about edge tiles |
| Qwen3.5-2B, B300 vLLM decode | 3 / 8 | $19\%$ median error, with GEMM and host errors canceling in the total |
| Qwen3.5-2B, A100 vLLM decode | 6 / 6 | Within $2.5\%$ median and $7.2\%$ worst |
| Qwen3-0.6B and Llama-3.2-1B, A100 training | 19 / 24 | Muon $13\text{–}15\%$ too fast |

Even when whole-step totals match closely, real GPUs introduce software and tiling effects that an analytical model only approximates. Fixed hardware tile sizes leave partially filled edge tiles on small GEMMs ($12\text{–}22\%$ latency shifts), and fused kernels such as FlashAttention switch implementations discontinuously at specific head dimensions (such as $d = 64$). Whole-step totals can also mask canceling errors: on B300 vLLM decode ($19\%$ median error), individual runs can land within $10\%$ overall while under-predicted GEMM time and over-predicted host overhead offset each other, so per-kernel profiler comparisons are more informative than total step time alone.

### Ranking shipping accelerators

To test cross-architecture ranking across HBM3E, HBM3, GDDR7, and GDDR6, we evaluated eight accelerators on the **MLPerf Inference** v5.1/v6.0 Offline benchmark (which measures maximum throughput when all prompts are supplied up front, here `llama3.1-8b` with $778$ prompt tokens and $128$ generated) and compared them against published submissions.

| Accelerator | Memory | MLPerf (tok/s) | VLSR (tok/s) | Ratio | Serving stack |
| :--- | :--- | ---: | ---: | ---: | :--- |
| B300 SXM | HBM3E, 8.0 TB/s | 20,843 | 33,104 | 1.59 | TensorRT-LLM |
| B200 SXM | HBM3E, 7.7 TB/s | 20,050 | 29,367 | 1.46 | TensorRT-LLM |
| H200 SXM | HBM3E, 4.8 TB/s | 8,255 | 10,525 | 1.28 | TensorRT-LLM |
| H200 NVL | HBM3E, 4.8 TB/s | 6,649 | 9,452 | 1.42 | TensorRT-LLM |
| RTX PRO 6000 Server | GDDR7, 1.6 TB/s | 6,248 | 6,744 | 1.08 | TensorRT-LLM |
| H100 SXM | HBM3, 3.35 TB/s | 5,777 | 10,029 | 1.74 | vLLM |
| RTX PRO 4500 | GDDR7, 0.8 TB/s | 2,341 | 3,177 | 1.36 | TensorRT-LLM |
| L40S | GDDR6, 0.86 TB/s | 1,642 | 3,369 | 2.05 | vLLM |

VLSR ordered $25$ of $28$ pairs correctly, and $15$ of $15$ within the six TensorRT-LLM submissions. All three inversions compared a vLLM submission against a TensorRT-LLM submission, reflecting roughly a $1.4\times$ software gap. Every prediction sat above hardware by $1.47\times$ on average because VLSR models kernel execution rather than host scheduling, empty batch slots, or tokenization.

Ranking the same eight chips by $\sqrt{\pi \cdot \beta}$, the geometric mean of datasheet peak compute and memory bandwidth, orders $27$ of $28$ pairs correctly with a slightly smaller pairwise ratio error ($1.28\times$ vs. $1.32\times$). Two datasheet numbers are already enough to sort NVIDIA's catalog; a physics model becomes necessary when predicting which boundary limits a specific workload or how a circuit change shifts speed and energy on hardware that has not yet been built.

### Correlated error analysis

When comparing design $B$ ($128 \times 64$ arrays) against design $A$ ($64 \times 64$ arrays), shared errors cancel. If HBM4 is $20\%$ slower than our cycle-accurate Ramulator DRAM simulator predicts, both designs use the same HBM4 stacks and move together. Only blocks built differently between $A$ and $B$ contribute independent uncertainty.

To propagate those uncertainties through the nonlinear $\max_b$ inside every operation—where perturbing one boundary can flip which unit binds a kernel—VLSR runs $4{,}000$ **Monte Carlo** trials, repeatedly sampling random multiplicative log-normal boundary errors applied to every operation of both chips,<d-footnote>Log-normal factors stay strictly positive and treat $1.2\times$ faster and $1.2\times$ slower symmetrically on a log scale.</d-footnote>

$$t = \sum_i \max_b \bigl(t_{i,b}\,\epsilon_b\bigr), \qquad \ln \epsilon_b = z_b \ln f_b + z_b'\ln g_b, \qquad z_b, z_b' \sim \mathcal{N}(0, 1).$$

Here $z_b$ is drawn once per trial and shared by both chips—scaling boundary $b$ by its common uncertainty $f_b$ (such as $1.19\times$ for Ramulator HBM4 and $1.35\times$ for the shared process corner)—while $z_b'$ is drawn independently for $A$ and $B$ only on boundaries they implement differently, scaling by $g_b$ ($1.05\times$ for our register-transfer-level (RTL)-checked arrays). Design $B$ is called **clear** if it beats $A$ in at least $95\%$ of trials, **likely** between $80\%$ and $95\%$, and **tied** below $80\%$. Absolute throughput on one chip is uncertain to roughly $\pm 20\%$, whereas between two chips differing in one block, a $15\%$ gap is already statistically clear ($10\text{–}11\%$ once array RTL constrains $g_{\text{arr}}$).

The subsystems have also been checked one at a time against silicon or a lower-level simulator. These are the largest gaps found.

| Subsystem | Checked against | Known gap |
| :--- | :--- | :--- |
| HBM read energy | H200 boards<d-cite key="olgun2026hbm"></d-cite> | $38\%$ too low on whole-page reads of random data, cause unknown |
| HBM4 standby power | Three idle H200 GPUs<d-cite key="olgun2026hbm"></d-cite> | $9.9\text{ W}$ per stack assumed, $6.1\text{–}14.4\text{ W}$ measured |
| SRAM read energy | $18$ published chips | $0.84\times$ on average, with a $2.2\times$ spread |
| SRAM macro fit | Held-out SPICE runs | Up to $44\%$ off on reads and $83\%$ on writes |
| On-die mesh router | Piton, 32 nm silicon | Switching energy $18\text{–}58\%$ too low |
| Chiplet package | Simba, $8$ measured points | $2\text{–}25\times$ too fast, and right about the best chiplet count for $1$ of $3$ layer types |
| Wafer-scale chip | Cerebras WSE-3, one user | $19\times$ too fast, and $208\times$ before travel across the wafer was priced |

The last two mean VLSR should not be used for chiplets, meshes of cores, or wafers without measured inputs. Each subsystem's contribution to total energy error equals its relative error multiplied by its share of total token energy. Because SRAM dynamic energy is under $1\%$ of a token, even a large uncertainty in SRAM read/write energy barely moves the total. Because HBM4 dynamic and standby energy account for more than half of a token, uncertainty in HBM4 device currents and standby power dominates overall energy uncertainty.

## Open questions

Measured HBM standby power spans $6.1$ to $14.4\text{ W}$ per stack, moving token energy by $\pm 15\%$, which is larger than most single-die architectural changes. Comparing VLSR's per-operation step duration against a packet-level event simulation of the same $1{,}393$ operations would bound what queue-free per-operation accounting (which omits queueing contention between concurrent memory requests) leaves out. At rack scale, expert-parallel efficiency depends on $64$-chip All-to-All latency that has not yet been publicly benchmarked on GB200 hardware.

[Next, Part 4 (Putting It Together) &rarr;](../vlsr)
