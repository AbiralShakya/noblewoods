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
the wire as a shared resource. A wire call can use
`StepTiming(payload_bytes / effective_bytes_per_s, wire_energy_j, propagation_s)`
when the link is reusable after serialization. If end-to-end DMA holds source
and destination during serialization, declare those in the wire stage's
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
on all resources it holds during service. If no idle profiles are supplied,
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
expected count gives USD per good die. The 45 nm central case uses the MSOE
teaching example for a 300 mm wafer, USD 2,000 per started wafer, 0.25
defects/cm², clustering 10 and 95% wafer survival. These are modeled inputs
for a reference process. The edge exclusion and critical-area fraction are
explicit proxy assumptions. Additional node prices use the nominal
wafer-area rates in CATCH Table I as scenario inputs. Each field and range is
declared in [the cost catalog](../noblewoods/presets/fabric/cost.yaml).

See [MSOE CMOS Cost, pp. 8–11 and 13–14](https://faculty-web.msoe.edu/johnsontimoj/EE4980/files4980/cmos_cost.pdf)
and [CATCH, §III-A.2, Eq. 31 and Table I](https://arxiv.org/abs/2503.15753).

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
