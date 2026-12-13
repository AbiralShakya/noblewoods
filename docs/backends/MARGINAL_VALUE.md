# Marginal resource value

Run `noblewoods design CONFIG --marginal` or set `options.marginal: true`. The
console ranks rate increases by percentage gain within each objective. Rows
combine the operating-point views where their responses agree. The JSON block
records both rate directions, switch evidence and pricing work. Use
`--json-out result.json` to save it. A sweep with the same option records the
same throughput, floor and isolated latency objectives at each point. The
option defaults to off.

A fixed-plan response holds the workload, tensor homes, reservations, mapping,
tile and bank waves, fusion, operation order and scheduling policy fixed. It
changes one rate and reprices the actual service, causal completions and
schedule. The `fixed_clock` view uses the base off-core and per-kernel clocks
and labels predictions for refused points as infeasible counterfactuals. The `policy_resolved` view runs
the installed power and thermal policy and can change clock or feasibility.

The throughput gain is in tokens/s per stated unit. A latency or analytical
floor gain is seconds saved per unit. A percentage of 1 means that near this
point a 1% increase buys approximately 1% more throughput or 1% less time, as
appropriate. Array throughput is a relaxation at fixed issue geometry and
cadence for other units. Where the logic profile states area per compute bank,
the same array response is available per mm². Vector issue, operand intake,
array service, each physical link and each memory tier have their own
interventions. The hardware and workload tell the evaluator which ones are
installed and used. For a time `T`, rate `B` and fixed token count `Q`, the
derivatives are `dT/dB = −(dT/d(1/B))/B²` and
`d(Q/T)/dB = −Q (dT/dB)/T²`.

For timed DRAM, the service row changes the charged device stream and its
causal drain together. It preserves pin rate, burst bytes, attachment,
controller read window and independent floor ceilings. The installed service
number is the nominal streaming read rate. A separate DQ supply row explains
which coupled parameters would be needed for a physical pin-rate change.

The console shows the interval in which the positive-rate gain stays within
10% of its installed value. The gain is the local percentage increase in
throughput or percentage reduction in time per 1% more rate. The lower edge
uses the certified interval in the rate-decrease direction. The rate-increase
search follows the curve toward four times the installed rate. `Near zero`
is the entry into absolute gain at or below 0.02% per 1% more rate. Throughput
rows show the modeled tokens/s at that point or at the ends of its bracket.
A small gain can recur later in a nonmonotonic response. The console folds
low-gain rows into one line per objective and displays jumps separately.
JSON retains each row. Unavailable rows give the reason in both formats.

`Next binding` identifies physical terms that enter the tight dependency path
of the scheduled objective. A row can report no takeover through its certified
range or no takeover found at the checked rates. For the installed throughput
leader, `Higher gain` ranks all applicable rates at the tested operating point.
Each competitor receives a separate small rate increase on the same repriced
plan. This includes resources with zero gain at installation. The sampled
ranking and the bracket from installation to the first tested loss of
leadership appear in `design_response.takeover`.

The trace follows affine intervals in reciprocal rate and records internal
comparison and clock-rounding events. The exact label applies to crossings on
a certified interval. A bracket supplies observations on either side and
states how far the connected interval from the installed rate is certified.
The warrant for a sampled bracket is a change between its sides. Earlier
changes or a return between samples are possible. Closely spaced continuous
comparisons can also share a narrow bracket. The detailed trace records
objective switches and jump records, including the cause, attained point,
both side limits and magnitude. Nonlinear clock solves and opaque service
terms can limit the range a trace certifies. An unresolved switch keeps the
certified frontier and a float endpoint observation when available. The
runtime line counts traced prices, endpoint replays and competing-rate replays.

`Schedule limits` assigns each kernel's full duration to its largest reported
timing term. For cycles with embedded memory stalls, that choice uses the
compute-only term. This sums kernel durations by diagnostic label. The
marginal replay instead differentiates the scheduled makespan, including
serial contributions, overlapping service, causal arrival and drain, and
shared dependencies. On HBM decode the schedule takes 1.057 ms. HBM receives
0.498 ms of attributed time and matrix compute receives 0.051 ms. Near the
installed rates a 1% increase in charged HBM service buys about 0.23% more
tokens/s. Only the part of scheduled time sensitive to charged service moves
with that intervention. A 1% increase in matrix service buys about 0.15%
more tokens/s. The array cadence contributes to completion even in kernels
whose largest timing term has another label.

Floor rows use the original stage members, declared boundary credits and
installed ceilings. Transfer floors and reachable speculative branch floors
retain their reported scope. Their objective keys address positions in the
stage, transfer, partition and branch structure. The display labels carry
the declared names. Each floor response is a service-time bound.
Serving graph throughput follows its pipeline, sequential or speculative
schedule, including copies and adapter occupancy. Isolated TTFT and TPOT have
separate rows when the workload defines them. Arrival simulation and
SLO-eligibility sensitivities are unavailable.

Set `options.marginal: {steps: true}` to test capacity increments and other
purchasable changes such as compute banks, active SRAM ports, declared lanes
or ports, and pool replicas. Capacity rows install one characterized SRAM
macro per region at fixed active ports, or one more device for a tier declared
in device units. Each experiment recompiles and re-maps through
the ordinary product path. It reports the jointly changed resources, compiler
refusal if any, the evaluated domain, and the first change in placement or
workspace and time. Re-mapping can improve or worsen modeled service because
the mapper uses local search.

Use `sensitivity` for re-evaluated log differences over declared assumptions.
Use `marginal` for the directional response of a specific compiled plan and its
nearby binding changes. The discrete step results are separate full evaluations.
