# Which package for which model

Four exploratory 45 nm configurations run the same three model families. The cases
vary package placement, SRAM capacity, and in the chiplet case tensor parallelism and
collective service. The reported rates describe these combinations under their stated
assumptions.

Regenerate the study with:

```bash
python scripts/synthesis.py
```

The script uses the same evaluator as `noblewoods design CONFIG`, writes compact records to
`docs/figures/synthesis/synthesis.json`, and uses those records to draw figures and populate the marked
tables. `python scripts/synthesis.py --render-only` rebuilds the tables and summary plots from the available
records. The full run evaluates each point and then reruns the selected cases with
detailed scheduling to draw the worked timelines. Its machine cost is separate from the
simulated step times. A run with selected models, cases or configurations, or with
`--clock independent`, takes an explicit `--output-dir` and writes its own report.
Summary replay leaves the stored worked timelines in place.

The checked-in shared-clock results describe the revision in the scope below. A
one-call prefill or decode run starts with its declared context and has no arrival
stream, queueing model, or end-to-end serving SLO. Its prefill TTFT and cached decode
TPOT are isolated-call estimates when the modeled output path supports them. SLO
goodput requires a declared objective and a serving workload. The JSON includes any
evaluator cost proxy and its scope. Physical assembly and junction temperature
remain unqualified.

<!-- generated:scope -->
Models: Qwen3-8B, Qwen4-35B-A3B, Inkling-2-Mini. Configurations: 2.5D interposer, 3D hybrid-bonded SRAM, 3D microbump DRAM, 4 chiplets, UCIe-class. Cases: Decode, batch 1, Decode, batch 16, Prefill, batch 1; decode at a 4,096-token context and prefill of a 1,024-token prompt, clock mode `shared`; decode context sweep: 1,024, 4,096, 16,384, 32,768 tokens. Evaluation source `cc01cea8f1bf1c353f4c90feb9cb95ac31a83f45`.
<!-- end generated:scope -->

## The short version

<!-- generated:results -->
**Decode, batch 1.** Decode, batch 1, highest modeled rates: Qwen3-8B: 4 chiplets, UCIe-class, 1.08x the next; Qwen4-35B-A3B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Inkling-2-Mini: 3D hybrid-bonded SRAM, 2.5D interposer, 3D microbump DRAM (equal at displayed precision).

| Model | 2.5D interposer | 3D hybrid-bonded SRAM | 3D microbump DRAM | 4 chiplets, UCIe-class |
|---|---:|---:|---:|---:|
| Qwen3-8B | 62.9 tok/s, 2.29 tok/J<br>link logic_controller_to_bank 58% | 62.9 tok/s, 1.88 tok/J<br>link logic_controller_to_bank 58% | 62.9 tok/s, 2.37 tok/J<br>link logic_controller_to_bank 58% | 68 tok/s, 2.61 tok/J<br>vector compute (exp) 44% |
| Qwen4-35B-A3B | 133 tok/s, 4.54 tok/J<br>link logic_controller_to_bank 34% | 133 tok/s, 3.76 tok/J<br>link logic_controller_to_bank 34% | 133 tok/s, 4.68 tok/J<br>link logic_controller_to_bank 34% | 78.9 tok/s, 3.13 tok/J<br>matrix compute 32% |
| Inkling-2-Mini | 91.6 tok/s, 2.99 tok/J<br>vector compute (exp) 45% | 91.6 tok/s, 2.5 tok/J<br>vector compute (exp) 45% | 91.6 tok/s, 3.07 tok/J<br>vector compute (exp) 45% | 58.7 tok/s, 2.3 tok/J<br>vector compute (exp) 53% |

**Decode, batch 16.** Decode, batch 16, highest modeled rates: Qwen3-8B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Qwen4-35B-A3B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Inkling-2-Mini: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision).

| Model | 2.5D interposer | 3D hybrid-bonded SRAM | 3D microbump DRAM | 4 chiplets, UCIe-class |
|---|---:|---:|---:|---:|
| Qwen3-8B | 125 tok/s, 5.27 tok/J<br>vector compute (exp) 94% | 125 tok/s, 4.2 tok/J<br>vector compute (exp) 95% | 125 tok/s, 5.33 tok/J<br>vector compute (exp) 94% | 116 tok/s, 5.07 tok/J<br>vector compute (exp) 92% |
| Qwen4-35B-A3B | 203 tok/s, 7.36 tok/J<br>vector compute (exp) 28% | 203 tok/s, 6.04 tok/J<br>vector compute (exp) 28% | 203 tok/s, 7.51 tok/J<br>vector compute (exp) 28% | 113 tok/s, 4.73 tok/J<br>vector compute (div) 37% |
| Inkling-2-Mini | 126 tok/s, 4.45 tok/J<br>vector compute (exp) 64% | 126 tok/s, 3.67 tok/J<br>vector compute (exp) 64% | 126 tok/s, 4.54 tok/J<br>vector compute (exp) 64% | 74.2 tok/s, 3.1 tok/J<br>vector compute (exp) 67% |

**Prefill, batch 1.** Prefill, batch 1, highest modeled rates: Qwen3-8B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Qwen4-35B-A3B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Inkling-2-Mini: 3D microbump DRAM, 2.5D interposer, 3D hybrid-bonded SRAM (equal at displayed precision).

| Model | 2.5D interposer | 3D hybrid-bonded SRAM | 3D microbump DRAM | 4 chiplets, UCIe-class |
|---|---:|---:|---:|---:|
| Qwen3-8B | 425 tok/s, 16.4 tok/J<br>vector compute (exp) 80% | 425 tok/s, 13.3 tok/J<br>vector compute (exp) 80% | 425 tok/s, 16.5 tok/J<br>vector compute (exp) 80% | does not run: workload.collectives.embed.tp_allreduce: no feasible package-network collective policy (Appendix B) |
| Qwen4-35B-A3B | 475 tok/s, 20.5 tok/J<br>vector compute (exp) 40% | 475 tok/s, 16.3 tok/J<br>vector compute (exp) 40% | 475 tok/s, 20.6 tok/J<br>vector compute (exp) 40% | 196 tok/s, 9.38 tok/J<br>vector compute (div) 64% |
| Inkling-2-Mini | 279 tok/s, 12.5 tok/J<br>vector compute (exp) 78% | 279 tok/s, 9.86 tok/J<br>vector compute (exp) 78% | 279 tok/s, 12.6 tok/J<br>vector compute (exp) 78% | does not run: workload.collectives.embed.tp_allreduce: no feasible package-network collective policy (Appendix B) |
<!-- end generated:results -->

Each cell reports system rates and the largest reported resource service term as a share of step time.
Decode counts committed output tokens. Prefill counts processed prompt tokens.
The point estimates group rates that coincide at displayed precision. They carry no
physical uncertainty interval.

## 1. What changes across configurations

The four configurations use the [catalog HBM4 proxy comparison](design/PACKAGING_SYNTHESIS.md).
The trial package envelope follows JESD270-4A Table 111 Footprint A (12.8 mm × 11 mm, maximum).
The 70 µm × 110 µm stagger in Table 110 describes the device bump map. The 50 µm circuit
model describes trial die-side bumps. The electrical and pitch transition needs routing and
PHY qualification. [JESD270-4A Tables 110–111](https://www.huwin.co.kr/doc/2_synopsys_trend_huwin_public.pdf#page=36)

| Configuration | What changes |
|---|---|
| 2.5D interposer | one 840 mm² logic die, four HBM4 stacks beside it on silicon interposer RDL |
| 3D hybrid-bonded SRAM | the same, plus a 64 MiB SRAM die bonded face to face on the logic |
| 3D microbump DRAM | the four HBM4 stacks mounted on the logic, with their own base dies and one modeled microbump per DQ lane |
| 4 chiplets, UCIe-class | four 210 mm² dies with one HBM4 stack each, a ring of 2 mm die-to-die links, tensor parallelism of four |

The designs share the `banked_45nm` compute profile, OpenRAM SRAM macro technology,
four HBM4 stacks in total, and the checkpoint and requested token shape within a case.
The reported precision and collective reduction format specify the arithmetic model.
Chiplet int8 reductions price transfer and add service. Overflow, compatible scales,
shared-SRAM contention, and equivalence to checkpoint outputs remain unqualified. Twelve 24 Gbit dies give 36 GiB per stack. The 2,048-bit
interface at 8 Gb/s per pin gives 2.048 TB/s peak per stack. [JEDEC JESD270-4 announcement](https://markets.chroniclejournal.com/thepilotnews/article/bizwire-2025-4-16-jedec-and-industry-leaders-collaborate-to-release-jesd270-4-hbm4-standard-advancing-bandwidth-efficiency-and-capacity-for-ai-and-hpc).

The chiplet case also changes tensor parallelism, the per-rank shapes and collective service. Its throughput
difference combines partitioning and network effects. The bonded SRAM case changes capacity and leakage.
Directly mounting HBM on logic is an exploratory placement assumption. The model's reference YAML
supplies build settings for each case. Each package YAML supplies its parallelism, precision defaults,
placement and power envelope.

The single-die interposer and microbump cases hold compute, SRAM, HBM inventory, power
policy, precision and token shape fixed. Both offer 8.192 TB/s of installed HBM bandwidth.
The placement change also changes the DQ circuit and routing. The Qwen3-8B batch-1
shared-clock result is 62.9 output tok/s in both arms at the displayed precision. This
control applies to the stated HBM timing and energy budgets. The model charges
the HBM array and the package channel separately. Physical energy efficiency
requires matched rail and channel measurements for each assembly.

## 2. What a token costs, from first principles

A step is a set of resources working in parallel: the matrix arrays, the vector banks, every memory tier, every
link. Each has work to do and a rate at which it does it. If they overlap perfectly, the step takes as long as
the slowest of them:

$$t_\text{step} \;\ge\; \max_{r}\; \frac{\text{work}_r}{\text{rate}_r}.$$

Noble Woods computes each of those terms (the *service time* of each resource) and then adds what cannot overlap:
the first beat of a memory access, pipeline fill, and hand-offs between kernels. The largest aggregated
service term is a diagnostic. Individual kernels can bind on different resources, and their times can overlap.

**Dense decode approximation.** Generating one token per sequence for a batch of \(B\) sequences
can reuse one read of each active weight across the batch and reads each sequence's cache.
For mixtures of experts the batch can visit a union of different experts, as modeled below. With \(N_\text{act}\) active parameters stored in \(b_w\) bytes each and a cache of
\(K(c)\) bytes per sequence at context \(c\),

$$\text{bytes per step} \approx N_\text{act}\, b_w + B\,K(c), \qquad \text{FLOPs per step} \approx 2\,N_\text{act}\,B .$$

Their ratio, the arithmetic intensity, is about \(2B/b_w\) FLOPs per byte at short context: 2 for int8 weights at
batch 1. A machine whose peak arithmetic rate \(P\) and memory bandwidth \(W\) satisfy \(P/W \gg 2\) is
memory-bound at batch 1 and gains throughput almost linearly with batch until \(2B/b_w\) reaches \(P/W\).

**Dense prefill approximation.** A prompt of \(L\) tokens reads each weight once for all \(L\) tokens, so the intensity is about
\(2L/b_w\): about 2,048 FLOPs per weight byte at (b_w=1) for a 1,024-token prompt in this approximation.
The scheduled step can still be limited by local SRAM service or vector operations such as softmax.

**What a package can change.** The package sets how the HBM's lanes reach the logic (how many fit along an edge or
under a footprint, and how many picojoules each bit costs), whether a large SRAM sits within microns of the logic,
and whether one model is split across dies that must exchange activations. The chiplet split also changes the kernel shapes and adds collective work. Changes to power, temperature
and clock limits can affect the delivered rates. The energy denominator is the token count within the evaluated step.

$$\frac{E}{\text{token}} = \sum_\text{components} \frac{E_\text{dynamic}}{\text{token}} \;+\; P_\text{idle}\, t_\text{token}.$$

A link's dynamic term is \(a\,C V^2/2\) per bit (\(a\) the toggle probability, \(C\) the wire, bump and ESD
capacitance it charges); the [packaging study](design/PACKAGING_SYNTHESIS.md#2-the-cost-of-one-bit-across-a-package-boundary)
shows the loaded-channel derivation and its ngspice circuit cross-check at the stated conditions. The idle term multiplies everything that leaks (logic,
SRAM, DRAM standby) by the time a token takes, so any slowdown costs energy everywhere at once.

## 3. Three architectures, three byte budgets

<!-- generated:architectures -->
| Model | Layers | Hidden | Token mixers | KV heads x head dim | Experts (active / total) | Experts read per layer, batch 1 | Experts read per layer, batch 16 | Looped layers | Weights resident across ranks (configuration) |
|---|---:|---:|---|---|---|---:|---:|---|---:|
| Qwen3-8B | 36 | 4,096 | 36 full attention | 8 x 128 | dense | all (dense) | all (dense) | none | 7.63 GiB (2.5D interposer) |
| Qwen4-35B-A3B | 40 | 2,048 | 10 full attention, 30 linear attention (Gated DeltaNet) | 2 x 256 | 8 / 256 | 8.0 | 102.0 | none | 51.7 GiB (2.5D interposer) |
| Inkling-2-Mini | 24 | 2,304 | 4 global attention, 20 sliding-window attention (1024 tokens) | 8 x 128 | 8 / 128 | 8.0 | 82.4 | layers 6-17 x 3 passes | 24.3 GiB (2.5D interposer) |
<!-- end generated:architectures -->

The columns are read from each checkpoint's `config.json`; resident weights come from the evaluated designs.

- **Qwen3-8B is the dense baseline.** The dense layers stream active weights and every attention layer keeps a key-value
  cache that grows with the context, so decode is the textbook weight-streaming problem and long contexts add a
  second, growing stream.
- **Qwen4-35B-A3B holds 35 B parameters but uses about 3 B per token.** A token visits 8 of 256 experts in each
  layer. That buys capacity cheaply at batch 1, but the experts a batch touches grow quickly with the batch: with
  uniform independent routing a layer reads \(E\,(1 - (1-k/E)^B)\) distinct experts for a batch of \(B\) tokens
  each choosing \(k\) of \(E\) (the table's last expert columns), so weight traffic per token falls much more slowly
  with batch than for a dense model. Only one layer in four is full attention, with two key-value heads; the other
  three are Gated DeltaNet layers whose recurrent state has a fixed size whatever the context. Only the full-attention layers contribute a context-proportional KV term.
- **Inkling 2 Mini reuses weights by looping.** Layers 6 to 17 run three times per token with the same weights, so
  it does 48 layers of work with 24 layers of weights. Whether that reuse saves memory traffic depends on whether
  the looped core stays on die between passes; on these designs it does not fit, so each pass reads it from HBM
  again, and the loop trades compute for nothing in traffic. Twenty of its 24 layers attend over a 1024-token
  sliding window, so only its global-attention layers keep growing their attended context beyond that length. The evaluated loop, per rank:

<!-- generated:loop -->
- Inkling-2-Mini on 2.5D interposer: layers 6-17, 3 passes; dense 340 MiB stored, 993 MiB read per step (2.92x), from hbm; experts 11.4 GiB stored, 2.14 GiB read per step (0.19x), from hbm.
- Inkling-2-Mini on 3D hybrid-bonded SRAM: layers 6-17, 3 passes; dense 340 MiB stored, 993 MiB read per step (2.92x), from hbm; experts 11.4 GiB stored, 2.14 GiB read per step (0.19x), from hbm.
- Inkling-2-Mini on 3D microbump DRAM: layers 6-17, 3 passes; dense 340 MiB stored, 993 MiB read per step (2.92x), from hbm; experts 11.4 GiB stored, 2.14 GiB read per step (0.19x), from hbm.
- Inkling-2-Mini on 4 chiplets, UCIe-class: layers 6-17, 3 passes; dense 109 MiB stored, 300 MiB read per step (2.75x), from hbm; experts 2.85 GiB stored, 547 MiB read per step (0.19x), from hbm.
<!-- end generated:loop -->

## 4. Who wins, and why

![Tokens per second against tokens per joule for every model and configuration](figures/synthesis/frontier.png)

**Takeaway.** <!-- generated:frontier-takeaway -->
Decode, batch 1, highest modeled rates: Qwen3-8B: 4 chiplets, UCIe-class, 1.08x the next; Qwen4-35B-A3B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Inkling-2-Mini: 3D hybrid-bonded SRAM, 2.5D interposer, 3D microbump DRAM (equal at displayed precision); Decode, batch 16, highest modeled rates: Qwen3-8B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Qwen4-35B-A3B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Inkling-2-Mini: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Prefill, batch 1, highest modeled rates: Qwen3-8B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Qwen4-35B-A3B: 3D hybrid-bonded SRAM, 3D microbump DRAM, 2.5D interposer (equal at displayed precision); Inkling-2-Mini: 3D microbump DRAM, 2.5D interposer, 3D hybrid-bonded SRAM (equal at displayed precision).
<!-- end generated:frontier-takeaway -->

<!-- generated:why -->
- **Qwen3-8B, decode at batch 1**
  - Highest modeled tokens/s at displayed precision is 68 on 4 chiplets, UCIe-class (vector compute (exp)).
  - Highest modeled tokens/J at displayed precision is 2.61 on 4 chiplets, UCIe-class (vector compute (exp)).
- **Qwen3-8B, decode at batch 16**
  - Highest modeled tokens/s at displayed precision is 125 on 2.5D interposer (vector compute (exp)), 3D hybrid-bonded SRAM (vector compute (exp)), 3D microbump DRAM (vector compute (exp)).
  - Highest modeled tokens/J at displayed precision is 5.33 on 3D microbump DRAM (vector compute (exp)).
- **Qwen3-8B, prefill at batch 1**
  - Highest modeled tokens/s at displayed precision is 425 on 2.5D interposer (vector compute (exp)), 3D hybrid-bonded SRAM (vector compute (exp)), 3D microbump DRAM (vector compute (exp)).
  - Highest modeled tokens/J at displayed precision is 16.5 on 3D microbump DRAM (vector compute (exp)).
- **Qwen4-35B-A3B, decode at batch 1**
  - Highest modeled tokens/s at displayed precision is 133 on 2.5D interposer (link logic_controller_to_bank), 3D hybrid-bonded SRAM (link logic_controller_to_bank), 3D microbump DRAM (link logic_controller_to_bank).
  - Highest modeled tokens/J at displayed precision is 4.68 on 3D microbump DRAM (link logic_controller_to_bank).
- **Qwen4-35B-A3B, decode at batch 16**
  - Highest modeled tokens/s at displayed precision is 203 on 2.5D interposer (vector compute (exp)), 3D hybrid-bonded SRAM (vector compute (exp)), 3D microbump DRAM (vector compute (exp)).
  - Highest modeled tokens/J at displayed precision is 7.51 on 3D microbump DRAM (vector compute (exp)).
- **Qwen4-35B-A3B, prefill at batch 1**
  - Highest modeled tokens/s at displayed precision is 475 on 2.5D interposer (vector compute (exp)), 3D hybrid-bonded SRAM (vector compute (exp)), 3D microbump DRAM (vector compute (exp)).
  - Highest modeled tokens/J at displayed precision is 20.6 on 3D microbump DRAM (vector compute (exp)).
- **Inkling-2-Mini, decode at batch 1**
  - Highest modeled tokens/s at displayed precision is 91.6 on 2.5D interposer (vector compute (exp)), 3D hybrid-bonded SRAM (vector compute (exp)), 3D microbump DRAM (vector compute (exp)).
  - Highest modeled tokens/J at displayed precision is 3.07 on 3D microbump DRAM (vector compute (exp)).
- **Inkling-2-Mini, decode at batch 16**
  - Highest modeled tokens/s at displayed precision is 126 on 2.5D interposer (vector compute (exp)), 3D hybrid-bonded SRAM (vector compute (exp)), 3D microbump DRAM (vector compute (exp)).
  - Highest modeled tokens/J at displayed precision is 4.54 on 3D microbump DRAM (vector compute (exp)).
- **Inkling-2-Mini, prefill at batch 1**
  - Highest modeled tokens/s at displayed precision is 279 on 2.5D interposer (vector compute (exp)), 3D hybrid-bonded SRAM (vector compute (exp)), 3D microbump DRAM (vector compute (exp)).
  - Highest modeled tokens/J at displayed precision is 12.6 on 3D microbump DRAM (vector compute (exp)).
<!-- end generated:why -->

![Each resource's service time as a share of the step](figures/synthesis/bottleneck.png)

**Takeaway.** <!-- generated:bottleneck-takeaway -->
Decode, batch 1: on-die wires is the longest service term in 6 of 12 points; Decode, batch 16: compute is the longest service term in 12 of 12 points; Prefill, batch 1: compute is the longest service term in 10 of 10 points.
<!-- end generated:bottleneck-takeaway -->

Each bar is one resource group's longest service time divided by the step. Overlapped resources run at the same
time, so the bars of one row need not add to 100%; the largest bar identifies the dominant term in this ledger. A sensitivity run is needed to determine how changing a resource affects step time.

**Where the DRAM bandwidth stops.** A read from HBM crosses several stages in series: the device's own
controller port, the package link (interposer RDL, a microbump, or a die-to-die lane) and the on-die wires that
distribute requests and data between the controllers and the SRAM banks. The stream can go no faster than the
slowest stage, so the package only matters for bandwidth when its link is that stage. The memory tables give each
stage's service rate for a 16 MiB stream:

<!-- generated:dram-path -->
| Configuration | Tier | Installed per rank | Installed per package | Chip-local service rates along the read path | Delivered per-chip read stream (binding stage) | Read pJ/bit: total = components |
|---|---|---:|---:|---|---|---|
| 4 chiplets, UCIe-class | hbm (hbm4_36gb) | 2.05 TB/s | 8.19 TB/s | link:hbm_attachment 2.05 TB/s, link:logic_controller_to_bank 500 GB/s, memory:hbm 1.02 TB/s | 500 GB/s (link:logic_controller_to_bank) | 1.39 = memory hbm 0.561 + controller hbm 0.03 + request logic_controller_to_bank 0.11 + link hbm_attachment 0.25 + link logic_controller_to_bank 0.44 |
| 3D hybrid-bonded SRAM | hbm (hbm4_36gb) | 8.19 TB/s | 8.19 TB/s | link:hbm_attachment 8.19 TB/s, link:logic_controller_to_bank 1.41 TB/s, memory:hbm 4.1 TB/s | 1.41 TB/s (link:logic_controller_to_bank) | 1.91 = memory hbm 0.561 + controller hbm 0.03 + request logic_controller_to_bank 0.214 + link hbm_attachment 0.25 + link logic_controller_to_bank 0.855 |
| 2.5D interposer | hbm (hbm4_36gb) | 8.19 TB/s | 8.19 TB/s | link:hbm_attachment 8.19 TB/s, link:logic_controller_to_bank 1.41 TB/s, memory:hbm 4.1 TB/s | 1.41 TB/s (link:logic_controller_to_bank) | 1.91 = memory hbm 0.561 + controller hbm 0.03 + request logic_controller_to_bank 0.214 + link hbm_attachment 0.25 + link logic_controller_to_bank 0.855 |
| 3D microbump DRAM | hbm (hbm4_36gb) | 8.19 TB/s | 8.19 TB/s | link:hbm_attachment 8.19 TB/s, link:logic_controller_to_bank 1.41 TB/s, memory:hbm 4.1 TB/s | 1.41 TB/s (link:logic_controller_to_bank) | 1.68 = memory hbm 0.561 + controller hbm 0.03 + request logic_controller_to_bank 0.214 + link hbm_attachment 0.0236 + link logic_controller_to_bank 0.855 |
<!-- end generated:dram-path -->

**The bytes behind decode.** The table gives useful bytes per output token, the implied
combined DRAM read and write rate per active rank, and resident bytes per active rank.
The pure-read probe above has a different direction and access pattern. Where the report
includes physical DRAM-pin traffic, its read and write totals include the modeled burst
geometry. The package-channel charge uses the physical DQ bits transferred in
each direction. Bounds for an HBM4 device require measurements at the same
array and I/O boundaries.

<!-- generated:traffic -->
**Decode, batch 1**

| Model | Configuration | Useful bytes moved per token by tier | Useful DRAM read + write per rank | Physical DRAM read and write per rank | Weights resident per rank | KV cache resident per rank | Recurrent state per rank |
|---|---|---|---|---|---:|---:|---:|
| Qwen3-8B | 2.5D interposer | hbm 7.67 GiB, local 1.4 GiB, sram 16 MiB | hbm 518 GB/s | hbm read 518 GB/s, write 0.602 GB/s | 7.63 GiB | 576 MiB | 0 B |
| Qwen3-8B | 3D hybrid-bonded SRAM | hbm 7.61 GiB, local 1.4 GiB, sram 16 MiB, stacked 64 MiB | hbm 514 GB/s | hbm read 514 GB/s, write 0.601 GB/s | 7.63 GiB | 576 MiB | 0 B |
| Qwen3-8B | 3D microbump DRAM | hbm 7.67 GiB, local 1.4 GiB, sram 16 MiB | hbm 518 GB/s | hbm read 518 GB/s, write 0.602 GB/s | 7.63 GiB | 576 MiB | 0 B |
| Qwen3-8B | 4 chiplets, UCIe-class | hbm 7.61 GiB, local 1.39 GiB, sram 125 MiB | hbm 139 GB/s | hbm read 139 GB/s, write 0.00251 GB/s | 1.91 GiB | 144 MiB | 0 B |
| Qwen4-35B-A3B | 2.5D interposer | hbm 3.58 GiB, local 543 MiB, sram 71 MiB | hbm 510 GB/s | hbm read 487 GB/s, write 23.2 GB/s | 51.7 GiB | 82.5 MiB | 61 MiB |
| Qwen4-35B-A3B | 3D hybrid-bonded SRAM | hbm 3.48 GiB, local 543 MiB, sram 71 MiB, stacked 102 MiB | hbm 497 GB/s | hbm read 480 GB/s, write 16.8 GB/s | 51.7 GiB | 82.5 MiB | 61 MiB |
| Qwen4-35B-A3B | 3D microbump DRAM | hbm 3.58 GiB, local 543 MiB, sram 71 MiB | hbm 510 GB/s | hbm read 487 GB/s, write 23.2 GB/s | 51.7 GiB | 82.5 MiB | 61 MiB |
| Qwen4-35B-A3B | 4 chiplets, UCIe-class | hbm 4.74 GiB, local 756 MiB, sram 161 MiB | hbm 100 GB/s | hbm read 96.8 GB/s, write 3.54 GB/s | 13.2 GiB | 42.5 MiB | 15.3 MiB |
| Inkling-2-Mini | 2.5D interposer | hbm 4.83 GiB, local 726 MiB, sram 63.1 MiB | hbm 475 GB/s | hbm read 475 GB/s, write 0.0173 GB/s | 24.3 GiB | 288 MiB | 4.88 MiB |
| Inkling-2-Mini | 3D hybrid-bonded SRAM | hbm 4.76 GiB, local 726 MiB, sram 63.1 MiB, stacked 64.1 MiB | hbm 468 GB/s | hbm read 468 GB/s, write 0.0113 GB/s | 24.3 GiB | 288 MiB | 4.88 MiB |
| Inkling-2-Mini | 3D microbump DRAM | hbm 4.83 GiB, local 726 MiB, sram 63.1 MiB | hbm 475 GB/s | hbm read 475 GB/s, write 0.0173 GB/s | 24.3 GiB | 288 MiB | 4.88 MiB |
| Inkling-2-Mini | 4 chiplets, UCIe-class | hbm 5.19 GiB, local 772 MiB, sram 24 MiB | hbm 81.8 GB/s | hbm read 80.8 GB/s, write 1.01 GB/s | 6.1 GiB | 72 MiB | 3.75 MiB |

**Decode, batch 16**

| Model | Configuration | Useful bytes moved per token by tier | Useful DRAM read + write per rank | Physical DRAM read and write per rank | Weights resident per rank | KV cache resident per rank | Recurrent state per rank |
|---|---|---|---|---|---:|---:|---:|
| Qwen3-8B | 2.5D interposer | hbm 1 GiB, local 897 MiB, sram 601 MiB | hbm 134 GB/s | hbm read 134 GB/s, write 0.0184 GB/s | 7.63 GiB | 9 GiB | 0 B |
| Qwen3-8B | 3D hybrid-bonded SRAM | hbm 1.02e+03 MiB, local 897 MiB, sram 601 MiB, stacked 3.79 MiB | hbm 134 GB/s | hbm read 134 GB/s, write 0.0184 GB/s | 7.63 GiB | 9 GiB | 0 B |
| Qwen3-8B | 3D microbump DRAM | hbm 1 GiB, local 897 MiB, sram 601 MiB | hbm 134 GB/s | hbm read 134 GB/s, write 0.0184 GB/s | 7.63 GiB | 9 GiB | 0 B |
| Qwen3-8B | 4 chiplets, UCIe-class | hbm 1 GiB, local 897 MiB, sram 649 MiB | hbm 31.3 GB/s | hbm read 31.3 GB/s, write 0.00428 GB/s | 1.91 GiB | 2.25 GiB | 0 B |
| Qwen4-35B-A3B | 2.5D interposer | hbm 1.42 GiB, local 515 MiB, sram 44.4 MiB | hbm 309 GB/s | hbm read 270 GB/s, write 39.5 GB/s | 51.7 GiB | 1.29 GiB | 976 MiB |
| Qwen4-35B-A3B | 3D hybrid-bonded SRAM | hbm 1.41 GiB, local 515 MiB, sram 44.4 MiB, stacked 8 MiB | hbm 308 GB/s | hbm read 269 GB/s, write 38.6 GB/s | 51.7 GiB | 1.29 GiB | 976 MiB |
| Qwen4-35B-A3B | 3D microbump DRAM | hbm 1.42 GiB, local 515 MiB, sram 44.4 MiB | hbm 309 GB/s | hbm read 270 GB/s, write 39.5 GB/s | 51.7 GiB | 1.29 GiB | 976 MiB |
| Qwen4-35B-A3B | 4 chiplets, UCIe-class | hbm 1.67 GiB, local 728 MiB, sram 2.44 MiB | hbm 50.7 GB/s | hbm read 43.5 GB/s, write 7.12 GB/s | 13.2 GiB | 680 MiB | 245 MiB |
| Inkling-2-Mini | 2.5D interposer | hbm 2.26 GiB, local 707 MiB, sram 32.3 MiB | hbm 306 GB/s | hbm read 304 GB/s, write 1.45 GB/s | 24.3 GiB | 4.5 GiB | 78 MiB |
| Inkling-2-Mini | 3D hybrid-bonded SRAM | hbm 2.23 GiB, local 707 MiB, sram 32.3 MiB, stacked 33.9 MiB | hbm 301 GB/s | hbm read 301 GB/s, write 0.128 GB/s | 24.3 GiB | 4.5 GiB | 78 MiB |
| Inkling-2-Mini | 3D microbump DRAM | hbm 2.26 GiB, local 707 MiB, sram 32.3 MiB | hbm 306 GB/s | hbm read 304 GB/s, write 1.45 GB/s | 24.3 GiB | 4.5 GiB | 78 MiB |
| Inkling-2-Mini | 4 chiplets, UCIe-class | hbm 2.42 GiB, local 749 MiB, sram 1.5 MiB | hbm 48.2 GB/s | hbm read 46.7 GB/s, write 1.49 GB/s | 6.1 GiB | 1.12 GiB | 60 MiB |
<!-- end generated:traffic -->

## 5. Where the energy goes

![Energy per output token by component group](figures/synthesis/energy.png)

**Takeaway.** <!-- generated:energy-takeaway -->
Decode, batch 1: static is the largest energy share in 12 of 12 points; Decode, batch 16: static is the largest energy share in 12 of 12 points; Prefill, batch 1: static is the largest energy share in 10 of 10 points.
<!-- end generated:energy-takeaway -->

<!-- generated:energy -->
**Decode, batch 1**

| Model | Configuration | mJ/output token | compute | SRAM | DRAM device | memory controller | on-die wires | package links | collective endpoints | clock crossings | static |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 2.5D interposer | 437 | 24 | 2.82 | 37 | 2 | 64.7 | 15.3 | 0 | 0 | 291 |
| Qwen3-8B | 3D hybrid-bonded SRAM | 533 | 24 | 3.21 | 36.7 | 1.99 | 65.1 | 15.2 | 0 | 0 | 386 |
| Qwen3-8B | 3D microbump DRAM | 422 | 24 | 2.82 | 37 | 2 | 64.7 | 1.54 | 0 | 0 | 290 |
| Qwen3-8B | 4 chiplets, UCIe-class | 384 | 24.5 | 3.18 | 36.7 | 1.97 | 33.1 | 15.2 | 0.0587 | 0 | 269 |
| Qwen4-35B-A3B | 2.5D interposer | 220 | 10.3 | 1.3 | 18.8 | 14.3 | 30.4 | 7.19 | 0 | 0 | 138 |
| Qwen4-35B-A3B | 3D hybrid-bonded SRAM | 266 | 10.3 | 1.93 | 18.3 | 14.2 | 30.9 | 6.98 | 0 | 0 | 183 |
| Qwen4-35B-A3B | 3D microbump DRAM | 213 | 10.3 | 1.3 | 18.8 | 14.3 | 30.4 | 0.721 | 0 | 0 | 138 |
| Qwen4-35B-A3B | 4 chiplets, UCIe-class | 319 | 15.7 | 2.02 | 24.4 | 15.1 | 20.7 | 9.5 | 0.0733 | 0 | 232 |
| Inkling-2-Mini | 2.5D interposer | 335 | 15 | 1.62 | 27.8 | 40.2 | 40.6 | 9.63 | 0 | 0 | 200 |
| Inkling-2-Mini | 3D hybrid-bonded SRAM | 401 | 15 | 2.01 | 27.5 | 40.2 | 40.9 | 9.5 | 0 | 0 | 265 |
| Inkling-2-Mini | 3D microbump DRAM | 326 | 15 | 1.62 | 27.8 | 40.2 | 40.6 | 0.971 | 0 | 0 | 199 |
| Inkling-2-Mini | 4 chiplets, UCIe-class | 435 | 19.1 | 1.57 | 29.8 | 40.3 | 22.6 | 10.4 | 0.0652 | 0 | 311 |

**Decode, batch 16**

| Model | Configuration | mJ/output token | compute | SRAM | DRAM device | memory controller | on-die wires | package links | collective endpoints | clock crossings | static |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 2.5D interposer | 190 | 23.6 | 3.82 | 4.83 | 0.259 | 8.85 | 2.08 | 0 | 0 | 146 |
| Qwen3-8B | 3D hybrid-bonded SRAM | 238 | 23.6 | 3.85 | 4.82 | 0.258 | 8.87 | 2.07 | 0 | 0 | 195 |
| Qwen3-8B | 3D microbump DRAM | 188 | 23.6 | 3.82 | 4.83 | 0.259 | 8.85 | 0.202 | 0 | 0 | 146 |
| Qwen3-8B | 4 chiplets, UCIe-class | 197 | 24.1 | 3.99 | 4.84 | 0.259 | 4.56 | 2.09 | 0.0587 | 0 | 157 |
| Qwen4-35B-A3B | 2.5D interposer | 136 | 10.2 | 1.15 | 8.09 | 11.2 | 12.3 | 2.9 | 0 | 0 | 90.1 |
| Qwen4-35B-A3B | 3D hybrid-bonded SRAM | 166 | 10.2 | 1.2 | 8.05 | 11.2 | 12.4 | 2.89 | 0 | 0 | 120 |
| Qwen4-35B-A3B | 3D microbump DRAM | 133 | 10.2 | 1.15 | 8.09 | 11.2 | 12.3 | 0.286 | 0 | 0 | 90 |
| Qwen4-35B-A3B | 4 chiplets, UCIe-class | 211 | 15.5 | 1.42 | 9.38 | 11.8 | 7.52 | 3.45 | 0.0733 | 0 | 162 |
| Inkling-2-Mini | 2.5D interposer | 225 | 14.9 | 1.48 | 13.8 | 25.7 | 19.2 | 4.53 | 0 | 0 | 145 |
| Inkling-2-Mini | 3D hybrid-bonded SRAM | 273 | 14.9 | 1.69 | 13.6 | 25.7 | 19.3 | 4.47 | 0 | 0 | 193 |
| Inkling-2-Mini | 3D microbump DRAM | 220 | 14.9 | 1.48 | 13.8 | 25.7 | 19.2 | 0.455 | 0 | 0 | 145 |
| Inkling-2-Mini | 4 chiplets, UCIe-class | 323 | 19 | 1.45 | 14.6 | 25.8 | 10.6 | 4.89 | 0.0652 | 0 | 246 |

**Prefill, batch 1**

| Model | Configuration | mJ/prompt token | compute | SRAM | DRAM device | memory controller | on-die wires | package links | collective endpoints | clock crossings | static |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 2.5D interposer | 60.9 | 14.1 | 1.76 | 0.603 | 0.0324 | 1.14 | 0.266 | 0 | 0 | 43 |
| Qwen3-8B | 3D hybrid-bonded SRAM | 75.1 | 14.1 | 1.77 | 0.593 | 0.0319 | 1.15 | 0.261 | 0 | 0 | 57.2 |
| Qwen3-8B | 3D microbump DRAM | 60.6 | 14.1 | 1.76 | 0.603 | 0.0324 | 1.14 | 0.0253 | 0 | 0 | 42.9 |
| Qwen4-35B-A3B | 2.5D interposer | 48.8 | 6.79 | 0.953 | 0.689 | 0.437 | 1.14 | 0.27 | 0 | 0 | 38.5 |
| Qwen4-35B-A3B | 3D hybrid-bonded SRAM | 61.5 | 6.79 | 0.954 | 0.688 | 0.437 | 1.15 | 0.27 | 0 | 0 | 51.2 |
| Qwen4-35B-A3B | 3D microbump DRAM | 48.5 | 6.79 | 0.953 | 0.689 | 0.437 | 1.14 | 0.0269 | 0 | 0 | 38.4 |
| Qwen4-35B-A3B | 4 chiplets, UCIe-class | 107 | 10.6 | 0.924 | 0.613 | 0.436 | 0.541 | 0.247 | 0.0121 | 0 | 93.2 |
| Inkling-2-Mini | 2.5D interposer | 79.8 | 10.8 | 1.38 | 0.458 | 0.63 | 0.692 | 0.163 | 0 | 0 | 65.6 |
| Inkling-2-Mini | 3D hybrid-bonded SRAM | 101 | 10.8 | 1.38 | 0.457 | 0.63 | 0.693 | 0.163 | 0 | 0 | 87.3 |
| Inkling-2-Mini | 3D microbump DRAM | 79.5 | 10.8 | 1.38 | 0.458 | 0.63 | 0.692 | 0.0162 | 0 | 0 | 65.5 |
<!-- end generated:energy -->

The package column reports the evaluator's charged energy. The separate link derivation prices a full
lane at its stated switching activity. The HBM device charge uses conditional
budgets for physical DQ bits at the core boundary and for opening and closing
pages. The package charge includes the modeled circuit for both read and write
transfers. HBM background and periodic refresh enter the static term along with
the installed SRAM and logic power. These conditional budgets require device and
channel measurements for physical qualification.

## 6. Longer contexts

![Decode tokens per second against context](figures/synthesis/context.png)

**Takeaway.** <!-- generated:sweep-takeaway -->
Decode slowdown from 1,024 to 32,768 context tokens on arms with feasible endpoints: Qwen3-8B 4.8-5.1x; Qwen4-35B-A3B 1.1x; Inkling-2-Mini 1.4-1.7x.
<!-- end generated:sweep-takeaway -->

<!-- generated:shifts -->
- Qwen3-8B on 2.5D interposer: link logic_controller_to_bank at 4,096 tokens gives way to vector compute (exp) by 16,384 tokens.
- Qwen3-8B on 3D hybrid-bonded SRAM: link logic_controller_to_bank at 4,096 tokens gives way to vector compute (exp) by 16,384 tokens.
- Qwen3-8B on 3D microbump DRAM: link logic_controller_to_bank at 4,096 tokens gives way to vector compute (exp) by 16,384 tokens.
- Qwen3-8B on 4 chiplets, UCIe-class: link logic_controller_to_bank at 1,024 tokens gives way to vector compute (exp) by 4,096 tokens.
<!-- end generated:shifts -->

<!-- generated:sweep -->
| Model | Configuration | 1,024 tokens | 4,096 tokens | 16,384 tokens | 32,768 tokens |
|---|---|---|---|---|---|
| Qwen3-8B | 2.5D interposer | 86.1 tok/s, link logic_controller_to_bank | 62.9 tok/s, link logic_controller_to_bank | 30.3 tok/s, vector compute (exp) | 17.8 tok/s, vector compute (exp) |
| Qwen3-8B | 3D hybrid-bonded SRAM | 86.2 tok/s, link logic_controller_to_bank | 62.9 tok/s, link logic_controller_to_bank | 30.3 tok/s, vector compute (exp) | 17.8 tok/s, vector compute (exp) |
| Qwen3-8B | 3D microbump DRAM | 86.1 tok/s, link logic_controller_to_bank | 62.9 tok/s, link logic_controller_to_bank | 30.3 tok/s, vector compute (exp) | 17.8 tok/s, vector compute (exp) |
| Qwen3-8B | 4 chiplets, UCIe-class | 94 tok/s, link logic_controller_to_bank | 68 tok/s, vector compute (exp) | 31.4 tok/s, vector compute (exp) | 18.3 tok/s, vector compute (exp) |
| Qwen4-35B-A3B | 2.5D interposer | 137 tok/s, link logic_controller_to_bank | 133 tok/s, link logic_controller_to_bank | 131 tok/s, link logic_controller_to_bank | 129 tok/s, link logic_controller_to_bank |
| Qwen4-35B-A3B | 3D hybrid-bonded SRAM | 137 tok/s, link logic_controller_to_bank | 133 tok/s, link logic_controller_to_bank | 132 tok/s, link logic_controller_to_bank | 129 tok/s, link logic_controller_to_bank |
| Qwen4-35B-A3B | 3D microbump DRAM | 137 tok/s, link logic_controller_to_bank | 133 tok/s, link logic_controller_to_bank | 131 tok/s, link logic_controller_to_bank | 129 tok/s, link logic_controller_to_bank |
| Qwen4-35B-A3B | 4 chiplets, UCIe-class | 79.4 tok/s, matrix compute | 78.9 tok/s, matrix compute | 76.7 tok/s, matrix compute | 73.9 tok/s, matrix compute |
| Inkling-2-Mini | 2.5D interposer | 97.7 tok/s, vector compute (exp) | 91.6 tok/s, vector compute (exp) | 73.3 tok/s, vector compute (exp) | 57.9 tok/s, vector compute (exp) |
| Inkling-2-Mini | 3D hybrid-bonded SRAM | 97.7 tok/s, vector compute (exp) | 91.6 tok/s, vector compute (exp) | 73.3 tok/s, vector compute (exp) | 57.9 tok/s, vector compute (exp) |
| Inkling-2-Mini | 3D microbump DRAM | 97.7 tok/s, vector compute (exp) | 91.6 tok/s, vector compute (exp) | 73.3 tok/s, vector compute (exp) | 57.9 tok/s, vector compute (exp) |
| Inkling-2-Mini | 4 chiplets, UCIe-class | 61.2 tok/s, vector compute (exp) | 58.7 tok/s, vector compute (exp) | 50.6 tok/s, vector compute (exp) | 42.8 tok/s, vector compute (exp) |
<!-- end generated:sweep -->

The architectures separate here. A dense model with full attention in every layer pays for its context twice: the
cache it streams grows linearly and so do the score and value products, which at batch 1 run on arrays sized for
the projections. The hybrid model has fewer full-attention layers. The sliding-window model still has global layers whose traffic grows with context.

## 7. Worked timelines

One illustrative configuration per model and case, selected from the modeled rates, evaluated again with
`--detail` and laid out on resource lanes
by `noblewoods.timeline` ([how the scheduler works](SCHEDULING.md)).

<!-- generated:timelines -->
![timeline_qwen3_8b_decode_b1.png](figures/synthesis/timeline_qwen3_8b_decode_b1.png)

![timeline_qwen3_8b_decode_b16.png](figures/synthesis/timeline_qwen3_8b_decode_b16.png)

![timeline_qwen3_8b_prefill_b1.png](figures/synthesis/timeline_qwen3_8b_prefill_b1.png)

![timeline_qwen4_35b_a3b_decode_b1.png](figures/synthesis/timeline_qwen4_35b_a3b_decode_b1.png)

![timeline_qwen4_35b_a3b_decode_b16.png](figures/synthesis/timeline_qwen4_35b_a3b_decode_b16.png)

![timeline_qwen4_35b_a3b_prefill_b1.png](figures/synthesis/timeline_qwen4_35b_a3b_prefill_b1.png)

![timeline_inkling_2_mini_decode_b1.png](figures/synthesis/timeline_inkling_2_mini_decode_b1.png)

![timeline_inkling_2_mini_decode_b16.png](figures/synthesis/timeline_inkling_2_mini_decode_b16.png)

![timeline_inkling_2_mini_prefill_b1.png](figures/synthesis/timeline_inkling_2_mini_prefill_b1.png)
<!-- end generated:timelines -->

## 8. Where the simplifications break

- **Batch and routing.** Every case is one model instance at batch 1 or 16 with uniform expert routing. Real
  routing is skewed; a skewed router reads fewer distinct experts per batch than the uniform expectation above,
  which favours the MoE models at batch 16.
- **Clock and power assumptions.** The shared-clock estimates assume a single modeled clock domain. The 160 W
  package budget is 160 W per rank for each single-die design and 40 W per rank for the four chiplets.
  The power-density model uses a 0.5 W/mm² envelope. The compact records from a full run include the
  evaluator's clock limit and thermal fields.
- **Prefill workspace.** A 1,024-token prompt still exceeds the 1 MiB per-chiplet collective workspace
  for Qwen3-8B and Inkling-2-Mini in this sweep. Those configurations have a schedule refusal.
- **Links.** The die-to-die lanes are raw transfers: the UCIe forwarded clock, valid, redundancy and sideband
  lanes and link-layer framing are not modeled. Thermal limits use the first-order power-density envelope.
- **What a 45 nm die can say.** The blocks are 45 nm and characterized as such. A newer node moves the arrays'
  rate and the leakage, and with them the batch at which decode turns compute-bound; the method carries over, the
  crossover batches and the energy split do not.

## Appendix A. Memory hierarchy of each configuration

Generated by `noblewoods design CONFIG --memory-table --json-out` for each configuration
([method](backends/MEMORY_TABLES.md)).

<!-- generated:memory-tables -->
#### 4 chiplets, UCIe-class

# Memory hierarchy per configuration

Generated by `python -m noblewoods.derivations.memory_table` from the evaluator's resolved hardware. Each tier's provenance and derivation modules are in `data/derivations/memory_tables.json`. Bandwidth is the unloaded stream rate at the binding resource; energy per payload bit includes the device, controller, request packets and path links at their characterized activity; load-to-use is the first beat of one access granule at the compute endpoint (* marks a path that lacks a stage; † marks an energy with an engineering-estimate memory, link, request or controller input, including one estimated at zero; clock-handoff and placed-wire energies come from the repository's circuit references and carry no such mark). ‡ marks a read or write rate whose route lacks a stated input, listed under the rate's `missing` in the JSON; the rate is then an upper bound. The method is in [docs/backends/MEMORY_TABLES.md](backends/MEMORY_TABLES.md).

## chiplets_4x

Hardware `packaging_chiplets_4x`, 4 chip(s), per rank (one installed compute die and the memory it owns) unless a row states otherwise.

| Tier | Class | Cells on | Capacity | Installed GB/s | Read GB/s | Write GB/s | Read binding | Read pJ/bit | Write pJ/bit | Device ns | Load-to-use ns |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| mxu stationary registers (bf16) | registers | logic | 8 KiB | 798.72 | - | 798.72 | read by the MAC every cycle | - | 0.005215 | - | - |
| mxu stationary registers (int8) | registers | logic | 8 KiB | 798.72 | - | 798.72 | read by the MAC every cycle | - | 0.007134 | - | - |
| local | scratchpad | logic via on_die | 512 KiB | 256 | 256 | 256 | memory:local | 0.2202 | 0.2425 | 1.549 | 12.96 |
| sram | SRAM banks | logic via on_die | 4 MiB | 512 | 512 | 512 | memory:sram | 0.4056 | 0.4279 | 3.196 | 14.61 |
| hbm | HBM | 1 x hbm4_36gb device via hbm_rdl | 36 GiB | 2048 | 499.51 | 499.51 | link:logic_controller_to_bank | 1.39 | 1.393 | 41 | 68.97* |
- hbm: an unloaded read stream reaches 24.4% of the installed 2048 GB/s; link:logic_controller_to_bank binds (device: controller burst port).
- Not in this configuration: L2 / staging SRAM, cache, bonded SRAM, stacked DRAM, in-package DRAM, board DRAM.

#### 3D hybrid-bonded SRAM

# Memory hierarchy per configuration

Generated by `python -m noblewoods.derivations.memory_table` from the evaluator's resolved hardware. Each tier's provenance and derivation modules are in `data/derivations/memory_tables.json`. Bandwidth is the unloaded stream rate at the binding resource; energy per payload bit includes the device, controller, request packets and path links at their characterized activity; load-to-use is the first beat of one access granule at the compute endpoint (* marks a path that lacks a stage; † marks an energy with an engineering-estimate memory, link, request or controller input, including one estimated at zero; clock-handoff and placed-wire energies come from the repository's circuit references and carry no such mark). ‡ marks a read or write rate whose route lacks a stated input, listed under the rate's `missing` in the JSON; the rate is then an upper bound. The method is in [docs/backends/MEMORY_TABLES.md](backends/MEMORY_TABLES.md).

## hybrid_bond_3d

Hardware `packaging_hybrid_bond_3d`, 1 chip(s), per rank (one installed compute die and the memory it owns) unless a row states otherwise.

| Tier | Class | Cells on | Capacity | Installed GB/s | Read GB/s | Write GB/s | Read binding | Read pJ/bit | Write pJ/bit | Device ns | Load-to-use ns |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| mxu stationary registers (bf16) | registers | logic | 32 KiB | 3194.9 | - | 3194.9 | read by the MAC every cycle | - | 0.005215 | - | - |
| mxu stationary registers (int8) | registers | logic | 32 KiB | 3194.9 | - | 3194.9 | read by the MAC every cycle | - | 0.007134 | - | - |
| local | scratchpad | logic via on_die | 2 MiB | 1024 | 1024 | 1024 | memory:local | 0.2202 | 0.2425 | 1.549 | 12.96 |
| sram | SRAM banks | logic via on_die | 16 MiB | 2048 | 2048 | 2048 | memory:sram | 0.4056 | 0.4279 | 3.196 | 14.61 |
| stacked | bonded SRAM | sram_die via on_die | 64 MiB | 2048 | 1765.9 | 1765.9 | link:sram_die_controller_to_bank | 2.441 | 2.463 | 3.923 | 29.59* |
| hbm | HBM | 4 x hbm4_36gb device via hbm_rdl | 144 GiB | 8192 | 1412.7 | 1412.7 | link:logic_controller_to_bank | 1.909 | 1.912 | 41 | 68.97* |
- hbm: an unloaded read stream reaches 17.2% of the installed 8192 GB/s; link:logic_controller_to_bank binds (device: controller burst port).
- Not in this configuration: L2 / staging SRAM, cache, stacked DRAM, in-package DRAM, board DRAM.

#### 2.5D interposer

# Memory hierarchy per configuration

Generated by `python -m noblewoods.derivations.memory_table` from the evaluator's resolved hardware. Each tier's provenance and derivation modules are in `data/derivations/memory_tables.json`. Bandwidth is the unloaded stream rate at the binding resource; energy per payload bit includes the device, controller, request packets and path links at their characterized activity; load-to-use is the first beat of one access granule at the compute endpoint (* marks a path that lacks a stage; † marks an energy with an engineering-estimate memory, link, request or controller input, including one estimated at zero; clock-handoff and placed-wire energies come from the repository's circuit references and carry no such mark). ‡ marks a read or write rate whose route lacks a stated input, listed under the rate's `missing` in the JSON; the rate is then an upper bound. The method is in [docs/backends/MEMORY_TABLES.md](backends/MEMORY_TABLES.md).

## interposer_25d

Hardware `packaging_interposer_25d`, 1 chip(s), per rank (one installed compute die and the memory it owns) unless a row states otherwise.

| Tier | Class | Cells on | Capacity | Installed GB/s | Read GB/s | Write GB/s | Read binding | Read pJ/bit | Write pJ/bit | Device ns | Load-to-use ns |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| mxu stationary registers (bf16) | registers | logic | 32 KiB | 3194.9 | - | 3194.9 | read by the MAC every cycle | - | 0.005215 | - | - |
| mxu stationary registers (int8) | registers | logic | 32 KiB | 3194.9 | - | 3194.9 | read by the MAC every cycle | - | 0.007134 | - | - |
| local | scratchpad | logic via on_die | 2 MiB | 1024 | 1024 | 1024 | memory:local | 0.2202 | 0.2425 | 1.549 | 12.96 |
| sram | SRAM banks | logic via on_die | 16 MiB | 2048 | 2048 | 2048 | memory:sram | 0.4056 | 0.4279 | 3.196 | 14.61 |
| hbm | HBM | 4 x hbm4_36gb device via hbm_rdl | 144 GiB | 8192 | 1412.7 | 1412.7 | link:logic_controller_to_bank | 1.909 | 1.912 | 41 | 68.97* |
- hbm: an unloaded read stream reaches 17.2% of the installed 8192 GB/s; link:logic_controller_to_bank binds (device: controller burst port).
- Not in this configuration: L2 / staging SRAM, cache, bonded SRAM, stacked DRAM, in-package DRAM, board DRAM.

#### 3D microbump DRAM

# Memory hierarchy per configuration

Generated by `python -m noblewoods.derivations.memory_table` from the evaluator's resolved hardware. Each tier's provenance and derivation modules are in `data/derivations/memory_tables.json`. Bandwidth is the unloaded stream rate at the binding resource; energy per payload bit includes the device, controller, request packets and path links at their characterized activity; load-to-use is the first beat of one access granule at the compute endpoint (* marks a path that lacks a stage; † marks an energy with an engineering-estimate memory, link, request or controller input, including one estimated at zero; clock-handoff and placed-wire energies come from the repository's circuit references and carry no such mark). ‡ marks a read or write rate whose route lacks a stated input, listed under the rate's `missing` in the JSON; the rate is then an upper bound. The method is in [docs/backends/MEMORY_TABLES.md](backends/MEMORY_TABLES.md).

## microbump_3d

Hardware `packaging_microbump_3d`, 1 chip(s), per rank (one installed compute die and the memory it owns) unless a row states otherwise.

| Tier | Class | Cells on | Capacity | Installed GB/s | Read GB/s | Write GB/s | Read binding | Read pJ/bit | Write pJ/bit | Device ns | Load-to-use ns |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| mxu stationary registers (bf16) | registers | logic | 32 KiB | 3194.9 | - | 3194.9 | read by the MAC every cycle | - | 0.005215 | - | - |
| mxu stationary registers (int8) | registers | logic | 32 KiB | 3194.9 | - | 3194.9 | read by the MAC every cycle | - | 0.007134 | - | - |
| local | scratchpad | logic via on_die | 2 MiB | 1024 | 1024 | 1024 | memory:local | 0.2202 | 0.2425 | 1.549 | 12.96 |
| sram | SRAM banks | logic via on_die | 16 MiB | 2048 | 2048 | 2048 | memory:sram | 0.4056 | 0.4279 | 3.196 | 14.61 |
| hbm | HBM | 4 x hbm4_36gb device via hbm_bump | 144 GiB | 8192 | 1412.7 | 1412.7 | link:logic_controller_to_bank | 1.683 | 1.686 | 41 | 68.97* |
- hbm: an unloaded read stream reaches 17.2% of the installed 8192 GB/s; link:logic_controller_to_bank binds (device: controller burst port).
- Not in this configuration: L2 / staging SRAM, cache, bonded SRAM, stacked DRAM, in-package DRAM, board DRAM.
<!-- end generated:memory-tables -->

## Appendix B. Points that did not evaluate

<!-- generated:errors -->
| Model | Configuration | Case | Context | Why |
|---|---|---|---:|---|
| Qwen3-8B | 4 chiplets, UCIe-class | Prefill, batch 1 | 1,024 | workload.collectives.embed.tp_allreduce: no feasible package-network collective policy (hierarchical: hardware.system.network_endpoint.buffer_bytes: resource 0 needs 2.09715e+06 B in a wave, only 1.04858e+06 B installed, flat: hardware.system.network_endpoint.buffer_bytes: resource 0 needs 2.09715e+06 B in a wave, only 1.04858e+06 B installed, flat_exchange: hardware.system.network_endpoint.buffer_bytes: resource 0 needs 6.29146e+06 B in a wave, only 1.04858e+06 B installed) |
| Inkling-2-Mini | 4 chiplets, UCIe-class | Prefill, batch 1 | 1,024 | workload.collectives.embed.tp_allreduce: no feasible package-network collective policy (hierarchical: hardware.system.network_endpoint.buffer_bytes: resource 0 needs 1.17965e+06 B in a wave, only 1.04858e+06 B installed, flat: hardware.system.network_endpoint.buffer_bytes: resource 0 needs 1.17965e+06 B in a wave, only 1.04858e+06 B installed, flat_exchange: hardware.system.network_endpoint.buffer_bytes: resource 0 needs 3.53894e+06 B in a wave, only 1.04858e+06 B installed) |
<!-- end generated:errors -->
