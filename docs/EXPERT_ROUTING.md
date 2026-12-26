# Expert routing

A model call can use either inclusion marginals or a joint top-k routing law. Both are specified under `workload.build`. In a serving graph the same input is part of the stage's workload.

## Inclusion marginals

`expert_probs` is a mapping from physical MoE layer IDs to one inclusion probability per expert. Both inline mappings and config-relative JSON or YAML files accept integer layer IDs and integer strings. Each supplied key must resolve to a distinct physical MoE layer. Each vector must sum to the layer's top-k within a relative tolerance of one part per million. Mapping and placement use the supplied probabilities directly, including any rounding within the tolerance. Omitted layers use uniform inclusion probabilities. A reused physical layer uses the same probabilities for every application.

With independent tokens, an expert with inclusion probability `q` is touched by a microbatch of `N` tokens with probability `1 - (1 - q)^N`. The marginal path maps a representative rank using rounded mean expert rows. Rank means and bounds are reported separately. For `R` expert ranks with `E/R` experts each, the lower bound on the mean peak is the larger of the largest rank mean and `ceil(Nk/R)`. Rounded vectors whose mass differs from top-k use `ceil(Nk/R)` alone. The upper bound is `min(Nk, N * min(k, E/R))`. The default uses uniform marginals and the same representative-rank map.

### How many tokens each expert gets

The rounded mean gives every touched expert the same number of tokens, give or take one. The number is binomial, and an array spends at least its loading time on a tile, so the time of an expert is a maximum and the mean is not enough: E[max(M, c)] is not max(E[M], c). `expert_tokens` chooses, off by default:

| Value | Tokens of each touched expert |
|---|---|
| `mean`, or left out | the mean, rounded up or down |
| `distribution` | the binomial number for `N` tokens and inclusion probability `q`, summed over the experts, as whole experts with the same tokens and the same number of touched experts |
| `busiest_rank` | the same on one chip. Where experts are dealt over chips, the tokens of the chip that gets the most in a layer, from seeded draws: the others wait for it |

It works with uniform routing and with `expert_probs`. Give it as `accuracy: {expert_tokens: distribution}` in a chip file, as `workload.build.expert_tokens` in a design, or as `vlsr rack --expert-tokens busiest_rank`. It does not go with `expert_routing`, which already draws the token counts of every rank.

- Every token count becomes an operation of its own, with its own fill and drain of the arrays. A real schedule would run them on without a gap. This makes a step up to 0.6% too long at 128 users.
- `busiest_rank` with uniform probabilities draws distinct top-k subsets. With other marginals it draws each expert's count on its own, since the marginals do not say which experts go together.
- The busiest chip's energy is higher than the average chip's. `vlsr rack` multiplies it by the number of chips and says so.

Results, with measured routing: [expert_tokens.md](results/expert_tokens.md).

## Joint law

Use `expert_routing` in place of `expert_probs`.

```yaml
expert_routing:
  law: weighted_without_replacement
  default: {zipf_exponent: 1.2}
  layers:
    3: [1, 1, 1, 2, 2, 3, 3, 3]
  seed: 17
```

- `uniform_subsets` makes every distinct top-k subset equally likely.
- `weighted_without_replacement` draws proportionally to the weights among experts remaining after each selection. Weights are nonnegative with at least top-k positive entries. `zipf_exponent` is a user-supplied exponent for weights `w_i = (i + 1)^(-s)`. Inclusion probabilities are derived from the weighted law.
- `measured_subsets` uses a list of `{experts: [0, 1], frequency: 0.5}` entries. Frequencies sum to one and subsets are unique, with exactly top-k distinct IDs each. By default, all source ranks draw independent tokens from the same distribution. For measured correlation, a distribution may instead contain `token_groups`. Each entry has `tokens` (one top-k subset per token in consecutive source-rank order within one EP group and microbatch) and `frequency`. All entries must match the routed token count of the call. Groups draw independently. Occupancy then comes from the measured group outcomes.

`layers` and `default` may also be supplied through a config-relative `file`. They are optional individually. A physical layer omitted from both uses uniform subsets. A uniform law takes no layer data.

Exact integration visits up to 2,048 combinations of token subsets or measured groups across a microbatch. Weighted routing also budgets 2,048 named final subsets and 2,048 intermediate prefix states to derive their probabilities. Equal-weight experts share a prefix state by their selected count. This allows exact integration for cases such as top-15 of 16 experts with one exceptional weight, which has 16 final subsets. Distinct weights can exhaust the prefix budget even when the final support is small. Uniform and single-expert draws have exact inclusion probabilities. For a weighted law without an exact inclusion table, a separate seeded sample of groups reports estimated inclusion and occupancy, their standard errors, and a standard error for the distinct count. The placement precision is unverified, and tier choices in that case can vary with the seed.

Larger outcome spaces use seeded Monte Carlo. `min_samples` (64) and `max_samples` (1,024) set its effort. For each sampled layer, the evaluator bounds the time and dynamic energy of the entire support. It maps the legal local input shapes, combines phase extrema across lanes, and bounds exchange time and energy with every reachable pair simultaneously at its maximum bytes. For finite measured and uniform laws, each distinct priced outcome contributes its known probability to the mean interval. The rest of the probability uses the support bounds. The report gives the remaining probability bound and the resulting intervals. The admitted maximums can combine mutually exclusive shapes or traffic.

A sample converges when the mean time and dynamic energy intervals fit within `relative_se` (0.01) of the corresponding estimates measured relative to the certified lower means, and the observed standard errors fit the same tolerance. A tight interval can certify a deterministic cost even when sample variation is zero. Timing-only hardware applies the certificate to service. Rank, peak and traffic statistics are exact for enumerated calls and describe the draws for sampled calls. The report conditions all estimates on the evaluated placement. An unverified placement or mean withholds headline throughput, energy efficiency, rate-dependent cost and SLO results. The diagnostic point estimates and any available bounds remain visible.

The isolated SLO screen uses the bounds on individual modeled calls. A threshold above the full service bound qualifies. A threshold below the lower bound rules out qualification. A threshold within the bounds leaves qualification unverified. The reported TTFT and TPOT point estimates describe mean isolated service. A simulation uses the upper bounds on service and dynamic energy for every profile and adds installed idle energy over that service interval. Simulated goodput describes that bounded-service scenario and its padded batch and arrival policy.

The serving simulator supports one DP group per replica. For a dedicated expert stage, the largest admitted batch and context define each lane's persistent tensor homes and capacity for live request slots. Before generating arrivals, the simulator checks every length in every positive-weight request class, including all decode positions, at each admitted padded width. A decode batch with fewer requests than its token-owner slices still pays for the padded positions. The configured maximum batch must fill a whole number of slices. Every admitted shape must preserve the pinned homes and fit its workspace alongside the reserved extents. The simulator refuses a shape that would need a live tensor to change tier or storage format and names the tensor. Pinning a feasible tier in the stage or pool placement provides a stable residence across growing contexts.

## Rank and buffer contract

Dense TP groups and EP groups occupy contiguous chip positions. A dense replica splits its tokens evenly among its TP ranks. Every rank owns its slice until unpack. Each expert rank holds a contiguous range of global expert IDs. When EP fits inside TP, every expert is split across `tp / ep` expert TP shards. Dispatch sends its input to each shard, and unpack sums the returned partials before applying its gate. When EP spans dense replicas, `ep / tp` replica groups share the expert bank and each expert occupies one rank. The remaining DP multiplicity replicates the complete EP group. A priced two-rank TP group restores full activations with an all-gather after unpack. Its dense all-reduces use a reduce-scatter, a local sum with explicit receive storage, and an all-gather. The planner charges the tensor reads, writes and directed link legs of these exchanges.

For each outcome each rank packs its actual assignments. The fabric delivers remote dispatch payloads, expert ranks group the arriving rows and execute integer GEMMs, the fabric returns the output rows, and token owners unpack and apply routing weights. The phases have barriers. The mapped call uses the expectation of the sum of phase elapsed times, where each local phase waits for its slowest rank. Work sums over actual ranks. System energy sums rank and switch charges. Shared experts use the dense path outside the routed work ledger.

The physical schedule uses directed links and simultaneous constant-rate streams in a cut-through exchange. Chip ports share the characterized controller-to-bank path with memory operations. Source reads, directed fabric service, on-die delivery in both directions and destination writes complete inside the exchange window. The source and destination tensor homes supply storage across phase boundaries. The chip-local bus uses its sized conductors and launch and capture registers. TX and RX share its bandwidth. The elapsed bound includes source and destination storage service and the larger of wire and on-die serialization. JSON reports logical endpoint bytes and each service term. The rank tier ledger bills physical accesses including staging and transfer granularity.

With `options.include_latency: false`, bandwidth and energy charges remain in effect, including on-die delivery. With latency enabled, a missing component on any reached memory or exchange path makes the physical service bound, certificate and dependent SLO quantities unavailable. Console and JSON name the missing component. Known service remains visible as a conditional estimate. A fabric exchange uses its modeled trace propagation. Its PHY and protocol endpoint latency requires separate evidence.

Ring and coordinate routes use the declared full-duplex ports, with dimension-order mesh routing. The physical compiler accepts one port per rank for a two-peer ring. Rings with more peers require at least two. A hierarchy uses the source lane to select an inter-package stripe. Only routes whose intermediate nodes are characterized switches can forward beyond a single port leg. Any path with an intermediate rank requires that rank’s on-die forwarding and buffering costs and is refused. The check covers the declared support for both directions, including routes outside the sample. On-rank assignments consume local memory service and produce zero wire bytes.

Each dispatch row is an activation vector plus one expert ID. The source and destination store their local inverse permutations as slot IDs. These IDs use a default eight-byte word. The report flags the width as a protocol assumption and shows the per-byte effect on dispatch volume. The return vector or expert TP partial travels in peer order without an ID. Each rank reserves buffers for a full admissible microbatch and processes all assigned tokens. Wire bytes sum over directed legs. Payload bytes count each remote assignment once at injection.

### Network declarations

Specify expert exchange parameters on the installed fabric networks under `hardware.system.within` or `hardware.system.between`. The hardware compiler validates each declaration, including on inactive links and in `--inspect`. The physical compiler's routed fabric uses a round-number dynamic energy budget for the two ends of each port traversal and an installed standby budget per chip port. Console and JSON show these as default assumptions with their bases. `options.assumption_sensitivity: true` evaluates the effect of varying the physical budget coefficients. An optional `endpoint_energy_split` mapping gives `tx_fraction` in [0, 1] and a nonempty `source`. For each directed leg, the transmitter takes that fraction and the receiver takes the remainder. This declaration allocates link energy between the ends and leaves the total unchanged.

A design can declare a symmetric split as a scenario input on the selected link.

```yaml
endpoint_energy_split:
  tx_fraction: 0.5
  source: "design: symmetric endpoint energy scenario"
```

Only `topology: switch` accepts a `switch_forwarding` mapping. A switch needs it when any admitted routed exchange can traverse that switch. Fully local calls can use a pool with an unused switch. The mapping also needs `source`, with a nonempty source string under each of the same four field names.

| Field | Boundary |
| --- | --- |
| `bandwidth_bytes_per_s` | Aggregate payload forwarded through one switch per second, counting each payload byte once across concurrent flows |
| `latency_ns` | One-way forwarding latency inside the switch, in addition to its port legs |
| `energy_pj_per_bit` | Dynamic forwarding and buffering energy per payload bit, in addition to its port legs |
| `buffer_bytes` | Payload buffer capacity available to the exchange in one switch |

A switched path charges its ingress and egress legs as well as forwarding. The exchange reserves one byte of switch buffer per forwarded payload byte in each phase, with reuse between phases. A hierarchy uses one switch per participating package within the package and one switch per stripe between packages. The report gives switch usage, installed capacity, forwarding energy and any switch-bound service. System joules include switch forwarding and any declared switch share of port energy. Per-rank components and the mean chip energy use the rank ledger. The system component totals and external switch energy are reported separately. The chip package cap covers its attached endpoint shares. Switch idle power, thermal limits, arbitration, queueing tails and switch capital cost are outside the model. The installed chip cost is reported as a subtotal for switched designs. Dense TP groups must stay off the switch.

### Feasibility and power

The package cap applies to local kernels and to endpoint power during each exchange's serialization window. Dense TP also checks the saturation bound on pair endpoint power. When the split of rated endpoint energy is unspecified, each attached rank can take between zero and the entire leg's energy. Missing active dynamic energy is reported by field and suppresses efficiency and any dependent power or simulation certificate. Energy for a rank-to-rank leg must fit in the combined available headroom of its endpoints. The cap check accounts for shared headroom across such legs. The exchange is infeasible if the lowest possible load violates a cap, feasible if every upper bound fits, and unverified if the result depends on the endpoint energy split. The report gives per-rank power bounds over evaluated exchanges. System joules count each leg once. For unsplit links the per-rank energy ledger attributes the total to the sending or attached rank for accounting.

Sampled feasibility checks resident capacity and the full routing buffers. It projects the law onto each rank's reachable mapper inputs, including the expert row vector and the rows that stay local. The mapper checks each projected shape against tier capacity and kernel power. The bound on IID projection work is 512 distinct states per expert lane. Charging reachable legs at their physical bandwidth bounds exchange endpoint power, and the group support bounds switch reservations. A demonstrated violation yields an infeasible result. An exceeded upper bound or a shape budget exhausted without a violation leaves feasibility unverified. For unverified calls, the console and JSON withhold throughput, energy efficiency, the cost proxy and SLO results. Route diagnostics retain estimated service times and standard errors. A serving graph uses the rank ledger of each dedicated expert pool. A tier summary identifies the rank whose simultaneous reservation is largest for that tier.

Expert placement accepts the existing first-match `experts` selectors. Global expert IDs select physical bank slices. `hot:N` selects the N highest inclusion probabilities across the physical layer, with expert ID breaking ties, and `cold:N` selects the remainder. Within each rank, ordered tier placement uses expected fetches per resident byte. The expert gather charges the resident slices touched in the outcome. The following GEMMs use those slices as operands. The JSON report gives rank-level expert residence, measured or modeled traffic by tier, integer-row expectations, and directed link loads.

The joint evaluator supports inference with `pp: 1`, rank layouts that divide the pool, and no co-resident or transferred stage state. Expert TP supports direct two-rank tensor groups with equally divisible owner slices. A routed decode call emits one token per sequence. Use `tp: 1` on the coordinate mesh and on models with shared experts. Hierarchical routing needs complete active packages for cross-package exchanges. Stitched wafers, calibrated stacks, projection bias inside a routed expert, launch timing, and coupled rank thermal throttling are outside the joint model. If hardware specifies a thermal limit, set `options.thermal_policy: ignore` to evaluate the device service and energy at the configured power envelope. A declaration with unpriced energy reports service time and its uncertainty. Energy and energy uncertainty remain unavailable and the result lists the missing inputs. The single-rank analytical floor is unavailable for this barrier schedule.
