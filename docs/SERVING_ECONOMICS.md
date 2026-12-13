# Serving latency and manufacturing cost

## Projecting time to first token and time per output token

In a design graph with prefill only, TTFT labels prompt-service completion
and throughput counts prompt tokens. Its `schedule.requests.prefill_fraction`
must be 1. In a prefill/decode graph that mixes fresh prompts and cached
prefixes, the headline TTFT is the mean across requests. The SLO screen
compares each class's own service time to the targets and adds the fractions
of the classes that pass. Fresh requests include the prefill and its causal
handoff, and both classes count the same number of decoded output tokens.

`noblewoods.latency` accepts one or more stage paths and a timing function per
stage. Build a `ServingPlan` from the schedule's physical resources. A stage
runs on a named resource and may hold other named resources for the same
interval. All stage calls with the same resource contend for its replicas.
The three paths have distinct token visibility boundaries.

| Plan field | Execution |
| --- | --- |
| `first_token` | Runs once after arrival. Its last completion emits token 1. |
| `before_decode` | Runs once between token 1 and token 2 for requests with at least two output tokens. |
| `token_step` | Runs once for each remaining visible token. |

A stage callback receives a tuple of `StageRequest` values. These provide the
prompt length, requested output length, number of visible output tokens, and
whether each batch position is active. Return `StepTiming(seconds, energy_j)`
for the entire invocation. Supply times and energy for the actual batch,
including any padding work. A latency prediction is as specific as these
profiles. A constant profile should declare its evaluated batch and context
and how it is applied to other batch shapes.

A disaggregated path represents endpoint copies as calls on their pools and
the wire as a shared resource. The analytical schedule and the simulator charge
payload serialization as channel occupancy. Fixed PHY latency and propagation
delay completion. The PHY timing references describe completion latency. A
separate channel hold would require a characterized initiation interval. The
link model permits multiple transfers in flight, subject
to the channel and the pools' available KV slots. When `overlap: false`, both
pools also occupy an execution slot for the channel's service interval. To
express the same holds in a custom plan, list the endpoints in the wire stage's
`additional_resources`. Put any interval that occupies hardware in
`seconds`. The optional `completion_delay_s` delays the consumer while all
held resources are available for other calls. Put KV handoff on `first_token`
when the client waits for the handoff to receive token 1, or in
`before_decode` when the prefill stage sends token 1 before handoff. For a
single pool, stages such as prefill and decode name the same resource.

Serving requests share the first replica they use in each stateful resource
for subsequent visits. Set `Resource(replica_affinity=False)` only for
stateless or genuinely shared-state execution. A resource replica represents
one complete execution slot, including any ranks needed for a model shard
group. Use one resource replica for a single contention-shared physical link.
To limit queued and running resident state, set
`Resource(max_resident_requests_per_replica=...)` on a stateful resource.
A request reserves one slot at first acquisition, including auxiliary holds,
and keeps it while queued. At request completion all remaining slots are
released. For a handoff, set `Stage.release_resources` on the successful
destination write to release the source slots at completion of that stage.
Reported peak occupancy is the highest slot count on any single replica of
each capped resource across the simulation. The calling schedule derives a
slot count safe for the worst supported request context and its workspace.
It also supplies physical network bandwidth and prices any migration or
backing-store I/O modeled by its stages. A resource without a slot count
enforces execution occupancy and affinity with unrestricted resident capacity.

Request classes specify a joint discrete distribution over prompt and output
lengths. Weights are relative. Arrival intervals are seeded Poisson by default.
Regular arrivals start at zero and have uniform spacing. The scheduler
selects the oldest eligible ready work over stage queues. A resource batch
wait lets partial batches accumulate until the deadline for their oldest
eligible member. Within a stage, a partial batch may wait for its oldest
eligible member even when later requests pinned elsewhere could form a full
batch.

- Continuous batching forms a new batch of compatible requests each time a
  stage runs. Slots can be reused at iteration boundaries, following the
  iteration-level scheduling idea in Orca. A batch contains calls of one stage.
- Static batching seals a cohort at the first stage. The cohort retains every
  position until its longest request finishes, with completed positions marked
  inactive. Its maximum width is bounded by every stage it may traverse.
  Existing cohorts can time-share a resource between calls while keeping their
  membership and replica-local state.

See [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu),
[DistServe, OSDI 2024, §1](https://arxiv.org/html/2401.09670v2), and
[Splitwise, ISCA 2024](https://arxiv.org/abs/2311.18677).

### Measurement and optimization

For a request that emits $n$ output tokens, TTFT is $t_1-t_{\mathrm{arrival}}$
and TPOT is $(t_n-t_1)/(n-1)$ when $n>1$. A request with one output token
has no inter-token interval and satisfies the latency SLO if it meets TTFT.
The SLO counts joint attainment of both targets across requests. A passing
request contributes once to request goodput and contributes all its output
tokens to output-token goodput. The default attainment target is 90 percent
and can be set independently of the latency thresholds.

`simulate_serving` starts at time zero and reports on the half-open wall-clock
window `[warmup_s, duration_s)`. Raw output throughput counts every token emitted
in that window. Attainment and goodput use arrivals in that window. Requests
that do not finish by the cutoff count as misses and earn no goodput. TTFT
summaries use measured-cohort requests that emit a first token before cutoff.
TPOT summaries use measured-cohort requests with two or more tokens that finish
before cutoff. The summaries give sample counts, averages and nearest-rank
percentiles. A short window can underestimate attainment even at light load.
Events use floating-point timestamps, so roundoff can resolve a tie at the
measurement boundary.

Energy sums the overlapping portions of the profiled stage calls, using each
call's average power during service. If supplied, `idle_watts_per_replica` is
charged only while a replica is unoccupied. A callback accounts for energy
on all resources it holds during service. `standby_watts_per_replica`
applies throughout the measurement window, including occupied intervals.
If no idle or standby power is supplied,
tokens per joule uses the stage-service energy boundary. With zero measured
energy, tokens per joule is undefined.

`optimize_serving` tries the supplied `arrival_rates_rps` with a common
seed. It returns every candidate and the best one that reaches the specified
joint attainment and has a defined objective. `tokens_per_s` maximizes
qualifying output tokens per wall-clock second. `tokens_per_j` maximizes
qualifying output tokens per measured joule. If no candidate qualifies, the
best candidate is absent. DistServe's metric is the highest offered request
rate at target attainment. This API also reports offered and qualifying
request rates, since output-token goodput weights requests by output length.
Declare the arrival process, seed, window, and candidate grid when comparing
designs. The optimization covers that finite set of loads for the supplied
schedule and batching policy.

## Pricing installed components

`noblewoods.cost.estimate_system_cost` takes counted `LogicDie`, `Memory`,
`Package`, and optionally `WaferScaleLogic` entries. A result contains a USD
range for the listed system, line-item detail and, if given an output rate, a
range for output tokens/s per USD. Pass a measured or projected rate for the
same installed system and identify whether it is raw output or SLO goodput.
Supply installed counts once, even when several stages share the hardware.
Use `dataclasses.asdict` to serialize the result.

For a conventional die of area $A$ in mm² and usable wafer diameter $D$ in mm,
gross sites are approximated by $\lfloor\pi(D/2)^2/A-\pi D/\sqrt{2A}\rfloor$.
The area-only approximation accounts for edge losses and applies to compact die shapes. Supply die
footprint including any scribe allowance to be priced. A reticle area ceiling
is applied. Exact aspect ratio, scribe layout and stepping require a wafer map.

The negative-binomial defect yield is
$Y_d=(1+D_0 A_c/\alpha)^{-\alpha}$, with critical area $A_c$ in cm²,
defect density $D_0$ in defects/cm² and clustering parameter $\alpha$.
Estimated good dies per started wafer are gross sites times $Y_d$ times
the fraction of wafers surviving fabrication. Wafer price divided by that
expected count gives USD per good die. The 45 nm central scenario allocates USD
3,000 per started 300 mm wafer, 0.3 defects/cm², clustering of five and 90% wafer
survival. The model charges the full die area and leaves a 3 mm radial edge
exclusion. Additional node prices are independent spending scenarios. Each
field and range is declared in [the cost catalog](../noblewoods/presets/fabric/cost.yaml).

Memory line items use installed decimal GB (one GB is one billion bytes) per
purchased component and its unit count. DDR, LPDDR, GDDR, HBM and specialized
stacked DRAM are separate price classes. The HBM price includes internal stack
formation and yield. Attaching the purchased stack to its host is priced in
the host package. Catalog ranges are illustrative scenarios. [TrendForce documents
generation price premiums and variations](https://www.trendforce.com/research/download/RP250509XF).

Enter one package line per physical package class with its installed count.
The organic, silicon-interposer and hybrid-bonding prices each include the
carrier and particular assembly process. Where a package uses multiple
attachment technologies, supply a combined package price or nonoverlapping
incremental quotes. A wafer-scale assembly price is incremental to the
processed wafer. Price its logic with `WaferScaleLogic` and a supplied fraction
of started wafers saleable as logic assemblies. This fraction captures
whole-wafer yield including redundancy if relevant, and should have a stated
basis. An ordinary die area with an area-only defect penalty is unsuitable for
fault-tolerant wafer-scale logic. See
[Cerebras, Path to Wafer-Scale Integration](https://8968533.fs1.hubspotusercontent-na2.net/hubfs/8968533/IEEE%20Micro%202021-11%20Path%20to%20Wafer-Scale%20Integration.pdf).

Range endpoints stack price and yield choices in the same cost direction.
They are sensitivity scenarios. The proxy covers the listed logic, memory
and package assemblies. It excludes unitemized host or board costs, facility
power and cooling, operating expense, design and masks, profit, and
package-level losses of known-good components. Where fixed costs or assembly
losses are in scope, add price inputs for those components or operations.

## Request populations and scheduled batches

`schedule.requests.mix` takes a list of request classes with positive integer
`prompt_tokens` and `output_tokens` and an optional positive `weight` per
arrival. A class may have a `name` and a `route` listing the named stages in
causal order. The route is the graph's prefill followed by decode, or decode
alone for a cached prefix. YAML and JSON files with a single top-level `mix`
key are resolved relative to the declaring configuration. Leave out the
stages' scalar `workload.context` and the schedule's scalar `decode_tokens`
and `prefill_fraction` when declaring a mix.

Request-only analysis forms homogeneous static batches at the common
`workload.batch` width. An explicit `schedule.requests.batches` list (or
relative file with a single `batches` key) gives each cohort's `width`,
`counts` by class name and optional `weight` per batch, with the default
weight of one. Omit `workload.batch` for explicit cohorts. Class weights
come from size-weighting the cohorts. If stated, all class weights must
agree with that population.

Each cohort uses its maximum prompt length at its stated width. Decode
keeps that width until the longest output completes. The growing context
uses the largest live position among active requests at each call. The
final policy repeats the maximum legal context reached by any member.
This prices padded prompt tokens, inactive decode slots and padded KV
copies as physical work. Inactive positions use dummy addresses and
conservative mapped service, with no output or live request KV. The completed
output count uses each class's requested length. A routed single-pool
decode uses the same physical pipeline evaluation for each cohort.
Each analytical pool compiles a common checkpoint and state residence across
the cohort shapes it serves. Each replica reserves the largest reachable
extent of each resident object at its fixed home. Simulation compiles its
own admitted width. Unoccupied installed ranks use the hardware static
power at its declared temperature or reference temperature. Installed
serving adapters draw standby throughout the measurement window, including
on a route that carries no requests. A pool with no reachable calls has
zero busy time and reserves no request slots.
The analytical rate divides mean output per batch by
the largest mean resource demand after replica normalization on a
pipeline, or by mean end-to-end serial service on a sequential schedule.
Energy efficiency divides the same output count by mean batch energy.
The class busy-time ledger allocates shared prompt time per cohort slot.
Decode time is shared equally across the mapped slots of each call.
An active slot contributes to its request class and an inactive slot
contributes to padding. The fractions use the full resource busy time,
including padding. The KV wire, source and destination copies, and any
endpoint holds are allocated by the bytes each class transfers. This also
allocates fixed service on a coalesced endpoint copy among its participants.
A class that ends at terminal prefill contributes no handoff or decode time.
Chunked cohorts using separate pools require each continuing class to be
evenly distributed across data-parallel groups so that the coalesced
endpoint demand has the modeled per-rank load.

The console labels stage and transfer demand per batch, per request for a
single-request scalar batch, or per speculative round. The JSON includes
`*_per_batch` demand and `*_per_arrival` demand
normalized by mean requests per batch. Legacy `*_per_request` demand
fields retain their values and use the basis declared by
`schedule.legacy_per_request_basis`. Arrival response latency gives each
request its full wait through the padded calls it uses.
Infeasible graphs report the physical refusal and omit service latency.
The draft's resident tensors keep their homes across speculative branches,
including when the draft and verifier use separate pools.
With `--detail`, each cohort includes a labeled per-kernel profile for its
peak decode context and its prefill call, using the terminal chunk when
chunking is enabled. Clock limits identify the evaluated context and
effective clocks for each affected stage profile.

Isolated SLO attainment is weighted per request. Isolated SLO goodput and
its installed-cost denominator use the output-token share of qualifying
requests. A one-token output needs only a TTFT test. The simulator draws
independent arrivals from the same class population and chooses its own
batches. Static simulation retains batch positions until the cohort
finishes. A completed request releases its live KV slot immediately.
Continuous simulation schedules eligible requests at each call.
Width and inactive-position counts use call starts in the measurement
window. Compare the analytical pipeline rate with a
simulation only at matched resource, admission, route, batch and context
policies. A sequential analytical rate describes serial service. The
simulator can overlap independent requests across pools.
With one KV slot on each pool and a saturated one-class width-one
handoff, the next prefill and the current decode can run together after
the destination write. The next handoff waits for both. The resulting
cycle is the full handoff time plus the larger of prefill and decode
service time. The resource-only pipeline interval can be shorter than
this cycle. The simulation reports the slot limits and the held resources.

Raw simulated throughput counts every emission during the measurement
window. Attainment and percentiles use requests that arrived during that
window. TTFT includes arrivals that emit at least once and TPOT includes
completed requests with multiple outputs. A request still incomplete when
measurement closes is censored and contributes zero qualifying output.
Busy seconds are measured on the occupied replicas and links within the
same window. Utilization divides by available resource-seconds.

## Cached calls, long contexts and interleaving

A single inference call may use `workload.call` with `cached_prefix`,
`query_tokens` and `emit_logits` in place of `workload.context`. New queries
occupy the zero-based interval from the prefix length through prefix plus
query length, with the endpoint excluded. Full causal attention processes
`P × Q + Q × (Q + 1) / 2` pairs per head and sequence. The call reads valid
old KV, appends the new positions and reserves the resulting cache. A
nonterminal prompt chunk skips the head and sampling. Cached prompt
chunks require attention without recurrent, convolution or indexed
state. A sliding-window chunk whose cache would wrap requires an
explicit ring address model. An explicit multi-query invocation reports
supplied query throughput and call duration, including head work when
requested. `workload.build.prefill_logits: all` scores every query when
logits are enabled. The report gives the number of scored positions per
sequence. The queries arrive together, so the invocation has no per-output
TTFT, TPOT or SLO. A call with logits disabled also reports query service.
A serving graph can run all-position scoring as a single complete
prefill stage. Chunked autoregressive graphs use the `last` sampling policy.

A placement rule such as
`{class: kv_cache, levels: [sram, hbm], kv_pages: {page_tokens: 16, near_bytes: 262144}}`
assigns the first aligned range of absolute positions to the first tier
and the rest to the second. The byte budget applies per sequence slot,
per rank and per layer cache. Both ranges allocate whole pages and bill
the accessed positions. Padding, tile rereads and any staging legs are
priced as physical work. The console and JSON give allocated, read and
written bytes on each tier per rank. Routed calls give a ledger for each
physical pipeline stage and identify its ranks. Compressed single-query
attention detail gives the first tile, repeat count and state-slot period
for each contiguous run of equal-width key tiles. Each repetition advances
the key interval by its width and alternates the two online state slots,
including across the tier boundary. Static pages use packed full-causal attention
with a native online reduction. Sliding windows, indexed KV, wafer KV
and split-page handoffs need their own address or transfer model.
Dynamic paging and page migration are outside the model.

`schedule.requests.context_policy: growing` evaluates successive live
decode contexts. The default `final` repeats the batch's peak-context
service. Growing trajectories of up to 24 calls evaluate each context
exactly. Every growing trajectory reserves the peak resident extent at
fixed tensor homes. Routed pipelines do this independently on the fixed
ranks of each physical stage. If a common layout cannot accommodate a
profile, the model refuses the growing-context policy. Long trajectories
split at every declared page, tier, allocation and live-cohort transition.
The estimator checks the interior of each interpolated piece and subdivides
for observed changes such as attention tile counts or clock limits. It
uses at most 48 contexts per cohort, including endpoints and checks.
When the declared boundaries require more profiles, the design must opt
in to exact service. A suspected transition whose step is unknown can
leave an unresolved interval and unverified intermediate feasibility.
The prefix check uses the compiled trajectory's reservations and homes.
`schedule.requests.validate_context_sum: true` maps every decode call
for validation and reports exact seconds and joules, signed estimate
errors for the entire request or padded cohort, and decode sums split at
declared and exhaustively observed physical transitions. The request
sum includes any prompt work and causal handoff. The analytical rate
uses the checked estimate when all known boundaries fit the estimate
budget, and exact service when they exceed it. Exact validation has one
profile per call and its runtime scales with the full output length.
The profile count distinguishes contexts used by the estimator from all
evaluated contexts. Without exhaustive validation, feasibility between
profiles is unverified. The isolated SLO screen remains unverified for
interpolated latencies.

`schedule.requests.prompt_chunk_tokens` splits prefill into sequential
chunks. The terminal chunk's sampling emits the first output. Subsequent
outputs come from decode calls, starting at the next absolute position.
TTFT ends at the terminal chunk. TPOT averages the remaining intervals
and includes the causal handoff when pools are separate. The stage and
transfer latency contributions use the same averaging population. The receiver
reserves a slot before the source read and the source releases its slot
after the destination write. Without chunking, serving retains the
prefill, handoff, first-decode milestone.
A request that finishes at the terminal chunk uses no decoder slot or
handoff. The padded decode width of a continuing cohort still determines
its mapped work.

`schedule.simulation.priority` accepts `decode_first`, `prompt_first` and
`fifo`. Chunked simulation defaults to decode-first among ready calls.
Prompt batches require equal prompt length and chunk progress. Calls
interleave on a shared replica. Combined prompt and decode query groups
inside one invocation require joint port, workspace and compute pricing.

## Serving power limits

`power_limit_w` is a per-rank electrical budget. The default
`power_limit_scope: step` checks the average over each modeled call.
`power_limit_scope: kernel` applies to each inference kernel. The clock
solver reserves installed adapter standby and the wire power of channels
that may overlap the call. Each endpoint memory copy, adapter visit and
occupied wire interval is checked at its own service duration. A board
can be charged up to the full wire power while the catalog supplies only
combined path energy. Endpoint copy checks conservatively allow the
charged copy energy on one rank. The schedule refuses a transfer that
exceeds the cap or needs a per-kernel copy breakdown the model lacks.
An inference call that fits at a reduced clock reports its effective
clock and limiting term. Analytical energy accounts for adapter standby
through each transfer's completion. Idle spare replicas and adapter
standby outside transfers are excluded from analytical energy.
The independent-call `mixed` analytical policy has its own weighted
stage contract.
