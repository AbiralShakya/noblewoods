# How Noble Woods schedules work

This page explains what the scheduler in Noble Woods does. Everything here
comes from reading the code: each rule names the function that applies it.
Every number and figure is produced by one command:

```bash
python scripts/scheduling_report.py
```

The command evaluates each configuration below with
`noblewoods design CONFIG --detail --json-out`, using the unchanged evaluator
and default options. It then lays the evaluated times out on resource lanes
with `noblewoods.timeline`. It rewrites the figures in
`docs/figures/scheduling/` and the tables between the `generated` markers on
this page. Nothing on this page was typed by hand.

<!-- generated:configurations -->
| Configuration | File | What it shows |
| --- | --- | --- |
| `hbm_decode` | [hbm_decode.yaml](../examples/design/hbm_decode.yaml) | Lateral HBM on an interposer, one shared clock |
| `staged_hbm_decode` | [staged_hbm_decode.yaml](../examples/design/staged_hbm_decode.yaml) | HBM with a reserved bank-local staging SRAM |
| `direct_dram_decode` | [direct_dram_decode.yaml](../examples/design/direct_dram_decode.yaml) | DRAM bonded directly to the logic die |
| `carrier_hbm_decode` | [carrier_hbm_decode.yaml](../examples/design/carrier_hbm_decode.yaml) | HBM and SRAM on an active bonded carrier |
| `package_scaleup_decode` | [package_scaleup_decode.yaml](../examples/design/package_scaleup_decode.yaml) | Four tensor ranks over intra- and inter-package links |
| `lpddr_prefill` | [lpddr_prefill.yaml](../examples/design/lpddr_prefill.yaml) | Board LPDDR, prefill |
| `transformer_training` | [transformer_training.yaml](../examples/design/transformer_training.yaml) | Serial dense training step, two microbatches and one AdamW update |
| `layer_pipeline_decode` | [layer_pipeline_decode.yaml](../examples/design/layer_pipeline_decode.yaml) | Four ranks: two pipeline stages of two tensor ranks, two microbatches |
| `sram_mesh_decode` | [sram_mesh_decode.yaml](../examples/design/sram_mesh_decode.yaml) | Stage and tensor partitions on SRAM ranks of a routed mesh |
<!-- end generated:configurations -->

## The short version

Noble Woods does not simulate cycles. It builds a time for each of five nested
scopes. Each scope takes the times of the scope inside it as fixed durations:

| Scope | What gets a time | Rule | Code |
| --- | --- | --- | --- |
| Inside a kernel | compute, every memory level, every link | overlapped: the slowest resource sets the time; serial: the times add | `evaluate._kernel_terms` |
| Causal edges of a kernel | first and last data beats, the first and last bank waves | a lower bound that can only raise the kernel time | `memory_completion.completion`, `mapped_timing.boundary_timing`, `analytical_attention.tile_timing` |
| Between kernels | kernels of one rank's program | list schedule in dependency order on compute units | `evaluate._schedule` |
| Between pipeline stages | merged stage visits and fabric transfers per microbatch | list schedule on stage and fabric resources | `pipeline_design._visit_templates`, `pipeline_schedule.schedule_pipeline` |
| Between requests | prefill and decode calls | discrete-event simulation with batching and queues | `serving_simulation.simulate_graph`, `latency.optimize_serving` |

The configurations above reveal three facts. Each one follows from the code
and appears in the generated numbers:

1. **Clock-crossing handoffs dominate the step whenever clock domains are
   independent.** `_kernel_terms` adds each crossing's word-handoff service
   *after* the overlapped maximum, rather than overlapping it with the
   transfer the crossing carries. Each crossing is priced as an unpipelined
   toggle handshake (`clock_domains.Bridge.seconds`). `hbm_decode` declares
   one shared clock, so it has no crossings, and it is the only reference
   design where this term is absent. The composition table below shows the
   effect.
2. **Kernels of one rank never overlap in time in these designs.** The kernel
   list schedule lets two kernels run at once only when their units declare
   `concurrent_with`. No reference design declares it, so every kernel waits
   for the one before it. All overlap in these designs happens inside a
   kernel, or across pipeline stages.
3. **A layer pipeline's bubble comes from how stages are cut, not from the
   schedule.** In `layer_pipeline_decode`, eight layers go to each stage, and
   the token head on the last stage makes that stage busier. The generated
   pipeline table gives the bubble factor and each stage's busy share.

![Step composition](figures/scheduling/step_composition.png)

*Takeaway: in every design with independent clocks, most of the step is
handshake time added after the overlapped core.*

<!-- generated:composition -->
| Configuration | Kernel timeline | Step | Kernels rebuilt on lanes | overlapped core: max(compute, memory, links) | serial core: compute + transfers | causal memory completion beyond service | clock-crossing handoffs added after the core | serial remainder (link-limited streams) | floors | kernels not rebuilt on lanes | between kernels (launch, waits) | Kernel pairs overlapping in time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hbm_decode` | whole step | 1.16 ms | 1714/1714 | 38.3% | 50.0% | 6.9% | 0.0% | 4.7% | 0.0% | 0.0% | 0.0% | 0 |
| `staged_hbm_decode` | whole step | 31.3 ms | 1714/1714 | 1.2% | 2.4% | 0.1% | 96.1% | 0.2% | 0.0% | 0.0% | 0.0% | 0 |
| `direct_dram_decode` | whole step | 24 ms | 1714/1714 | 2.3% | 1.9% | 0.0% | 95.4% | 0.2% | 0.0% | 0.0% | 0.0% | 0 |
| `carrier_hbm_decode` | whole step | 34.8 ms | 1714/1714 | 1.1% | 1.7% | 0.1% | 97.0% | 0.2% | 0.0% | 0.0% | 0.0% | 0 |
| `package_scaleup_decode` | whole step | 27.4 ms | 1714/1714 | 1.6% | 2.1% | 0.1% | 96.0% | 0.2% | 0.0% | 0.0% | 0.0% | 0 |
| `lpddr_prefill` | whole step | 755 ms | 1714/1714 | 2.0% | 4.4% | 0.0% | 93.5% | 0.1% | 0.0% | 0.0% | 0.0% | 0 |
| `transformer_training` | whole step | 29.4 ms | 212/212 | 6.8% | 0.0% | 0.0% | 93.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0 |
| `layer_pipeline_decode` | stage 0 | 13.1 ms | 175/175 | 1.3% | 2.8% | 0.0% | 95.5% | 0.3% | 0.0% | 0.0% | 0.0% | 0 |
| `layer_pipeline_decode` | stage 1 | 28.2 ms | 3448/3448 | 2.0% | 1.3% | 0.1% | 96.5% | 0.2% | 0.0% | 0.0% | 0.0% | 0 |
| `sram_mesh_decode` | stage 0 | 24 µs | 28/28 | 14.0% | 11.4% | 0.4% | 72.8% | 1.4% | 0.0% | 0.0% | 0.0% | 0 |
| `sram_mesh_decode` | stage 1 | 609 µs | 441/441 | 14.5% | 0.4% | 0.4% | 84.6% | 0.1% | 0.0% | 0.0% | 0.0% | 0 |
<!-- end generated:composition -->

The columns are shares of the evaluated step. Each kernel's reported time is
split into disjoint parts, which the exporter rebuilds from the kernel's own
terms (see [Reading a timeline](#reading-a-timeline)):

- *Overlapped core* is $\max(\cdot)$ of overlapped kernels.
- *Serial core* is compute plus the memory streams and network of serial
  kernels.
- *Causal memory completion* is the latency the completion bounds add on top
  of service.
- *Clock-crossing handoffs* are the crossing terms that `_kernel_terms` adds
  afterwards.
- *Serial remainder* is serial time not attributed to a named term, such as a
  link-limited stream.
- *Between kernels* is the step time that no kernel covers, such as launch or
  waits.

The last column counts kernels that start before an earlier kernel finishes.

## 1. Inside one kernel: who is busy, and for how long

Start with a single matrix multiply on one rank. It needs the array for some
cycles, and it moves bytes through each memory level and each link on the
path. The mapper counts all of these. The evaluator converts each count to
seconds by dividing by a rate: cycles by the clock, bytes by a level's or
link's service rate. The result is a set of *terms*, one per resource.
`Report.ops[i].terms_s` holds them.

If the hardware can stream operands while it computes, the kernel lasts as
long as its busiest resource. If it cannot, the kernel lasts as long as the
sum of its terms. `_kernel_terms` (`noblewoods/evaluate.py`) applies the two
cases:

$$
t_\text{overlap} = \max\Big(C,\ \max_{\ell} M_\ell,\ \max_{j} L_j,\ N\Big),
\qquad
t_\text{serial} = C + \sum_{\ell} \max\big(M_\ell, \text{its links}\big) + N,
$$

Here $C$ is compute, $M_\ell$ is the service of memory level $\ell$, $L_j$ is
link $j$, and $N$ is the network term of a collective.

Compute itself is $C=\max_u c_u$ when every unit used is `concurrent_with`
every other, and $\sum_u c_u$ otherwise. Each unit's term is
$c_u=\max(\text{cycles}_u/f,\ \text{ingress}_u/f)$. The overlap choice comes
from the hardware: `fusion.overlap[pattern]` for fused kernels
(`overlap_rule`), otherwise the evaluator's `overlap` option, which defaults to
`True`. The report says which rule each kernel used, in
`ops[i].models.overlap`.

Three adjustments follow, in this order:

1. **Causal completion** (Section 2) can only raise $t$. The excess is
   reported as the `memory_completion` term.
2. **Clock-crossing handoffs** are added:
   $t \mathrel{+}= \sum_{\text{pairs}} \lceil \text{words}/\text{parallel} \rceil\cdot 3\,(T_a+T_b)$.
   Here $T_a$ and $T_b$ are the two clock periods (`clock_domains.charges`,
   `Bridge.seconds`). Wafer-stitch transfers are added the same way.
3. **Floors and fixed costs**: stack floors and `min_kernel` replace $t$ when
   they are larger. `kernel_fixed` and `hardware_issue` are added.

The handoff rule is the important one. A crossing is modelled as a
two-flop synchronizer handshake with no pipelining: a word group crosses only
after three edges of each clock (`_HANDOFF_CYCLES = 2 + 1`). Its service is
then added in series to the kernel. It does not overlap the memory stream
whose words it carries. [Clock domains](backends/CLOCK_DOMAINS.md) states
this as the conservative choice. The step-composition figure shows what it
costs. A pipelined dual-clock FIFO, such as Cummings' gray-pointer design,
would instead stream one word per cycle after its synchronizer latency. That
style is being added as an opt-in crossing. Once it lands, both styles will be
added to these timelines.

## 2. Overlapping compute with the KV and weight fetch

Service rates say how much data can move per second. They do not say *when*
the first byte arrives. A decode step reads its weights and its KV cache from
HBM. Even with infinite bandwidth, the array cannot start until the first beat
has crossed the controller, the PHY and the wires. The causal model adds that
latency without double-counting service.

**Paths.** `memory_completion.memory_paths` builds one `MemoryPath` per tier
and direction. Each path is an ordered list of `BeatStage`s: request route,
controller, bank start, device core, port, response, links. Each stage has a
fixed delay, a per-beat time and a stream time. The stream time is never below
the resource's charged service (`_drain_at_charged_rate`), so a path cannot
outrun the bandwidth model.

**Walking a path.** `_walk_path` is a max-plus recurrence over the stages. It
starts from the release time $r$ at which the payload exists:

$$
\text{first} \leftarrow \text{first} + (d_k + b_k),\qquad
\text{last} \leftarrow \max\big(\text{last} + d_k + b_k,\ \text{first}_\text{before} + d_k + s_k\big)
$$

The first beat accumulates per-beat latency. The last beat is the later of two
events: the previous last beat carried one stage forward, or this stage's
stream finishing after the first beat reaches it.

**Combining with compute.** For a kernel whose operands and results are
materialized, `completion` bounds the kernel from below.

- In the **overlapped** case, compute starts when the *first* beat of the
  latest operand arrives:

  $$
  t \ \ge\ \max\Big(\max_{\text{reads}} \text{last},\ \max_{\text{reads}} \text{first} + C\Big) + \min_{\text{writes}} \text{tail}.
  $$

  This is how the code models overlapping compute with the KV and weight
  fetch. The array consumes beats as they arrive. The fetch's tail can hide
  under compute, and compute can hide under the tail. Only the first-beat
  latency is exposed.
- In the **serial** case the sum is $\sum \text{read last} + C + \sum \text{write last}$.

A fused kernel body bounds only its entry reads:
$\max_\text{entry}\text{first} + C$. A kernel whose mapper already includes
memory stalls gets no compute term. Every tier also keeps a rate floor: its
first service start plus its charged service.

Two simplifications are worth knowing:

- Writes are not delayed until compute ends. Only the fastest output's
  first-beat tail is added.
- Refresh enters as an expected entry wait, and only when a refresh horizon
  is set. The part of that wait already inside sustained service is credited
  back.

**HBM command scheduling.** `hbm_scheduling.service_bound` reads the Ramulator
profiles in `presets/fabric/hbm_scheduling.yaml` that match the device
organization: banks, bank groups, burst size and refresh mode. It
interpolates the sustained fraction of pin bandwidth, by row size for gathers
and by read fraction for streams. It keeps the *smallest* fraction over all
matching profiles. `dram_timing.dram_bandwidth` turns that fraction into a
per-burst floor:
$\text{excess} = \max(0,\ \text{DQ}/\text{fraction} - \text{active} - \text{refresh})$.
That floor caps the `memory:hbm` term and, through the path stream floor, the
causal paths too. The scheduler *behaviour* (FR-FCFS, refresh, pseudochannels)
is Ramulator's; Noble Woods only consumes its measured fraction.

## 3. Waves: first and last bank waves of a native plan

A native tile plan (`mappers/base.py` `TilePlan`) lists *panels*: runs of
identical, independent output tiles in issue order. `panel_phases` groups
them by dependency barrier. With `slots` bank arrays, a *wave* is one round of
up to `slots` panels running side by side. The array time of a phase sums
each wave's slowest panel (`mappers.base.wave_peak_sum`). An SRAM region
shared by several banks sums each wave's busiest region
(`shared_region_wave_sum`).

`mapped_timing.compile_boundaries` keeps only the first and last wave of each
phase. Each panel's operands are flagged by role:

- `entry`: its first beat gates the wave start.
- `arithmetic_entry`: its first beat gates arithmetic.
- `array_input`: its last beat gates the array finish.
- `terminal_input`: its last beat gates the output, as for a bias.

`boundary_timing` then composes events phase by phase:

$$
\text{array release} = \max\big(\text{start} + A_\text{phase},\ \text{arith ready} + \text{arith}_\text{phase}\big),
$$

The last wave starts at $\text{start} + A_\text{phase} - A_\text{last wave}$.
Each terminal bank finishes at the latest of three events: its array time,
its arithmetic time, or its last `array_input` beat. After that come any
post-array vector work and any materialized barrier, where a re-read must
wait for an earlier member's write to commit. Last come the output drain and
the phase's ordered-memory floor.

As with completion, the result raises the kernel time only when it is larger
(`_kernel_terms`). The excess joins `memory_completion`. Analytical attention
(`analytical_attention.tile_timing`) does the same for one query row carried
through QK, softmax and PV. Its stated scope excludes inter-tile overlap and
K/V rereads.

## 4. Between kernels: one rank's list schedule

`evaluate._operation_dependencies` derives the dependencies. A kernel depends
on its explicit `Op.deps`; otherwise it depends on the previous op, and with
`comm_overlap` the previous non-collective. It also depends on every
read-after-write, write-after-read and write-after-write hazard on a named
tensor.

`evaluate._schedule` then places kernels in program order. Kernel $i$ starts
at

$$
s_i = \max\Big(\max_{d\in\text{deps}(i)} f_d,\ \max_{r\ \text{conflicting}} \text{busy}_r,\ \text{port and region reservations},\ \text{host issue}\Big),
$$

and finishes at $f_i = s_i + t_i$. Two units conflict unless they list each
other in `concurrent_with`. A collective's network resource conflicts with
everything unless `comm_overlap` is set. Shared memory ports and links that a
kernel touches are reserved for its whole interval, because the aggregate
model does not know where inside the kernel a visit falls. Host launch
(`eager` or `graph`) and synchronizations are modelled as a host queue in front
of the device. The step time is the makespan.

The schedule's own label is: "no memory-bandwidth contention between
concurrent kernels". Concurrency never shares a bandwidth term. It only shifts
start times.

## 5. Layer pipelines (goal 10) and the four-rank pipeline

**Cutting stages.** `layer_pipeline.pipeline_spec` reads
`workload.pipeline.stages`: layers per stage and, optionally, rank lists.
Without a declaration, `_automatic` adds up the forward FLOPs of each model
application (embedding to the first, head to the last). `_balance` then picks
the contiguous cut that minimizes the largest stage's FLOPs, with a
dynamic-programming search where the earliest cut wins ties. The split is
never re-balanced against the *mapped* stage time.

**Visits.** Each stage is evaluated as its own rank program (Sections 1–4),
which gives one report per stage. `pipeline_design._visit_templates` turns
that report into *visits* for one microbatch:

- Consecutive kernels without network traffic merge into one stage visit.
- A collective or rank move becomes a fabric visit. It holds the fabric and
  every stage whose ranks the route touches.
- A point-to-point send includes the receiver's deposit and names the
  receiving stage.

A later backward wave uses the steady-state report.

**Scheduling.** `pipeline_schedule.schedule_pipeline` builds a dependency graph:

- each stage's local order (`stage_order`);
- the send-to-receive edges;
- GPipe's barrier between all forwards and the backward pass;
- a single update after the last backward of every stage;
- for inference, a stage that may not receive wave $m$ before it has drained
  wave $m-1$.

It then list-schedules ready visits by earliest start, with a heap. A visit
starts at

$$
s = \max\big(\text{all parents done},\ \text{free}(\text{its stages}),\ \text{free}(\text{fabric})\ \text{if it uses the network}\big).
$$

`stage_order` implements three policies:

- `forward`: the microbatches in order.
- `gpipe`: all forwards, then backwards in reverse microbatch order, then the
  update.
- `1f1b`: warm up for $\min(P-s-1, M)$ forwards, alternate forward and
  backward, drain the backwards, then update.

GPipe follows Section 2 of the GPipe paper; 1F1B follows Megatron-LM Section
2.2.1.

**Metrics** (`schedule_pipeline` result, `results.pipeline` in the JSON):

$$
\text{bubble factor} = \frac{\text{makespan}}{\max(\max_s \text{busy}_s,\ \text{busy}_\text{fabric})},\qquad
\text{stage idle} = 1 - \frac{\sum_s \text{busy}_s}{P\cdot \text{makespan}}.
$$

The causal dependency floor is the longest chain of the visits' own physical
floors. A stage's busy time counts every visit that holds the stage, including
another stage's transfer that is routed over its ranks.

Every network visit holds one shared `fabric` resource. That covers
point-to-point sends, the stage's own tensor-parallel collectives and rank
moves, so the collectives of two different stages never overlap in time, even
on disjoint links.

**Power.** Under a kernel-scope board limit, each transport visit is
stretched until its rank energy fits under the cap minus static power
(`_visit_templates`). Under a step-scope board limit, or a die-thermal
`throttle` policy, `_power_limits` instead extends the step with a cooldown:
$\text{interval} = \max(\text{makespan},\ E/(P_\text{cap}-P_\text{static}))$.
The bubble factor and idle fraction are then recomputed over the longer step.
A step-average excess under a kernel-scope limit makes the design infeasible;
it is not paced.

Training adds two global barriers. Under GPipe, no backward starts before
every stage's last forward. The single update waits for every stage's last
backward.

<!-- generated:pipelines -->
| Configuration | Schedule | Microbatches | Step | First microbatch | Bubble factor | Stage idle fraction | Stage busy (each stage) | Fabric busy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `layer_pipeline_decode` | forward | 2 | 69.5 ms | 41.3 ms | 1.233 | 0.406 | 37.7%, 81.1% | 0.03% |
| `sram_mesh_decode` | forward | 1 | 633 µs | 633 µs | 1.039 | 0.500 | 3.8%, 96.2% | 11.44% |
<!-- end generated:pipelines -->

`layer_pipeline_decode` is the four-rank pipeline: two stages, each a
tensor-parallel pair (ranks 0–1 and 2–3), with two microbatches on a package
network. Its worked timeline shows three panels: each stage's kernels, layer 0
in close-up, and the stage and fabric lanes coloured by microbatch.

![Four-rank pipeline timeline](figures/scheduling/layer_pipeline_decode.png)

*Takeaway: the two stages overlap on different microbatches, but stage 1
(with the token head) is busier, and the step waits for it.*

**Routed and mesh pipelines.** `routed_pipeline.applies` sends a design to the
routed path in two cases:

- $P>1$;
- a 2D mesh or torus with routed ranks and more than one chip.

When collective-hierarchy levels are declared, only $P>1$ counts.

`uses_layer_schedule` then sends every declared pipeline, and every $P>1$
design without hierarchy levels, to the visit schedule above. So
`evaluate_routed_call` runs alone in only two cases:

- one stage on a routed mesh;
- hierarchy levels with $P>1$ and no `pipeline:` section.

For those calls, `_aggregate` adds up the stage reports. The step time is
$\sum_s$ of the stage times, as a single serial microbatch, and each stage's
static energy is stretched to that latency. Routed collectives are priced by
`RoutedMeshCollective` and `_round_cost` over `MeshPlacement`'s X-then-Y
routes, as synchronous hop phases: each hop costs the time of its slowest
edge, and the hops add. No current example reaches this path. Both
`layer_pipeline_decode` and `sram_mesh_decode` run through the visit schedule.

## 6. Serving: requests, batches and queues

`serving_simulation.simulate_graph` builds a `latency.ServingPlan` and runs a
discrete-event simulation (`latency.optimize_serving`):

- **Arrivals:** Poisson or regular arrivals at each offered rate.
- **Pools:** one resource per pool, with replicas, a maximum batch and a
  batch wait.
- **Batching:** continuous or static.
- **Queues:** first in, first out within a stage. Across stages the order is
  `fifo`, `decode_first` or `prompt_first`.
- **KV handoff:** one leg between pools, with the destination slot reserved
  before the source read.

Each call's duration is the full evaluated `step_time_s` of that call, at the
padded batch width and the live context length. Durations are memoized per
shape. Requests flow prefill → handoff → decode, with decode looping once per
output token. The outputs are TTFT and TPOT percentiles, SLO attainment, and
throughput and energy per rate. The best rate is the one that meets the
attainment target.

## 7. Fixed plans: re-pricing without re-deciding

`fixed_plan.capture_plan` records every decision the evaluator makes:
fusion, residency, mapping, joined and vector panels, and the operating
point. `EvaluationPlan.replay` re-runs the evaluation on changed hardware with
those decisions frozen. `check_layout` refuses any topology or shape change.
Rates, transfer times, completion paths and DRAM service are re-priced.

The kernel schedule is *not* a frozen decision. `_schedule` runs again on the
re-priced durations, so start times move when rates move. With
`view="fixed_clock"` the captured clocks are reused. Otherwise the clock and
thermal policy are solved again.

## Reading a timeline

`python scripts/export_timeline.py CONFIG.yaml --out STEM` (or a saved `--detail`
JSON) writes `STEM.json` and `STEM.png`; the lanes come from `noblewoods.timeline`. It adds no time of its own: every
start and duration comes from the report. The exporter rebuilds each kernel's
`time_s` from its `terms_s` using the rules of Section 1, and places each term
on its resource lane:

- **Overlapped kernel:** every service term starts at the kernel start.
  Compute of non-concurrent units runs back to back. Then come
  `memory_completion`, then the clock crossings, then any floor and fixed
  costs.
- **Serial kernel:** compute, then each memory stream in turn, with its links
  and any staging copy pipelined with it (`ops[i].pipelined_staging`) inside
  the memory interval, then completion, any unattributed serial remainder,
  the network and the crossings.
- **Collective under clock domains:** its network time is reported as the
  physical network links' terms, which add up to the one network term.
- **Kernel whose terms do not rebuild its time:** only its kernel bar is drawn,
  and it is counted as `unresolved`. The tables show how many kernels each
  configuration rebuilt.

Within one kernel the evaluator prices how long each resource is busy, not
when. So the placement of a term inside its kernel is drawn, not modelled.
Kernel starts and ends, and pipeline visits, are the scheduler's own.

JSON (`noblewoods.timeline/1`):

- `kernel_timelines[]` has one entry per rank program, or per stage in a
  pipeline. Each `operations[]` entry carries `start_s`, `end_s`,
  `composition`, `segments[]` (`term`, `lane`, `start_s`, `end_s`, `role`)
  and `hidden_by_overlap_s`. The entry also holds `lanes` (busy seconds and
  fraction), `critical_seconds_by_role`, `overlap` and `checks`.
- `pipeline` holds `visits[]` (stage, phase, microbatch, start, end, lanes),
  stage and fabric `lanes`, and `checks`. The checks verify that the last
  visit ends at the step time, and that the stage lanes' busy time matches
  `stage_busy_s`.

The committed `docs/figures/scheduling/NAME.json` keeps the summaries, every
pipeline visit and the first layer's kernels. The full timeline is written to
`build/scheduling/NAME.timeline.json`. `tests/test_timeline.py` checks the
rebuild rules on hand-built kernels, checks the pipeline lanes against
`schedule_pipeline`'s own totals, and runs one example end to end.

## What the scheduler does not do

- Concurrent kernels do not share bandwidth. Overlap between kernels only
  moves start times (`_schedule`).
- Resource visits are not located inside a kernel. Ports are reserved for the
  whole kernel instead.
- Clock-crossing service is never overlapped with the transfer it carries
  (Section 1).
- Pipeline stage cuts are balanced on forward FLOPs, not on mapped time.
- All network visits in a layer pipeline share one `fabric` resource, so
  collectives on disjoint links still take turns.
- Analytical attention excludes inter-tile overlap and K/V rereads (its
  `SCOPE`).
- Serving simulation measures between warm-up and the end of the run, with no
  drain afterwards.

