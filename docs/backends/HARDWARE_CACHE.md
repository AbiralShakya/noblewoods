# Hardware-managed cache tiers

A tier with `kind: cache` intercepts the demand on its named `next_tier`.
Software placement, workspace and staging cannot allocate tagged capacity.
An explicit staging copy remains a separate read and write of the useful
demand between the cache boundary and the compute operand. Its extent does
not change when the intervening cache hits.

The [tagged SRAM design](../../examples/design/on_die_tagged_cache.yaml)
contains scratch, tagged SRAM and backing SRAM. Inspect it with:

```sh
noblewoods design examples/design/on_die_tagged_cache.yaml --inspect
noblewoods design examples/design/on_die_tagged_cache.yaml --detail
```

Install HayStack with the [absolute counts adapter](../../physical/cache/haystack-counts.patch)
and set `NOBLEWOODS_HAYSTACK` to its executable. The result identifies
executable availability, unsupported address order, query timeouts
and analysis-budget exhaustion separately. Uncovered requests use
the backing route. Eligible windows that run out of analysis time use
the bounds described below.
Unchanged designs without a cache tier need no additional tool.

## Hardware and service

Usable capacity is the data capacity. `line_bytes`, `ways`, `banks` and
`slices` must yield an integral number of sets per bank and slice. Cache
SRAM uses serial tag then data service, exact LRU, write-back and
write-allocate. The tag row uses the declared address width, a valid bit
and a dirty bit per way, and an exact LRU rank. OpenRAM supplies the data
and tag macros. Word stripes in the selected way operate in parallel.
Rounded-up physical rows add area and leakage without adding usable sets.

Each blocking bank holds a fill and a victim in line-sized registers with
their addresses. Their installed area, idle leakage and capture energy use
the node's boundary flip-flop characterization. The control declaration
supplies separate exploratory comparison, selection, update and routing
budgets. The evaluator charges every demand lookup, line fill and write
update, plus every billed dirty victim and terminal tag scan. A backing
line uses the ordinary device, controller and wire paths. The physical
floor retains cold compulsory backing traffic and materialized outputs.
For ordered spans it bounds distinct bytes using the stride and extent.
It also accounts for the installed tag/data time required by the mapped
requests that reached the cache.

Each blocking fill or write-back reserves its own DRAM transfers. Two
8 B line fills in different 32 B DRAM bursts use 64 B of DQ service
plus associated device and link energy. Blocking transfers issue
separately even when their lines share a burst. The bypass arm
rounds explicit ordered byte spans at their declared burst offsets.

A placed cache occupies the `sram/<tier>/0/0` block on the consuming die.
Its placement branches connect that island to the compute arrays. On a
miss, a backing fill passes through the array-side endpoint to the cache.
Delivery to the operand and eviction traffic bill the same physical
branches in their respective directions. The model serializes the
cache service and uses rank aggregate traffic on rewritten branches when
the mapper's original per-panel branch volumes are no longer applicable.

`port_schedule: single_bank_bound` charges the service of one bank even
when more are installed. It is a conservative endpoint when the arrival
times at individual banks are unavailable. `port_schedule: balanced`
declares perfectly balanced service as a sensitivity point. The report
shows both the installed and single-bank hit ceilings. The controller
services one outstanding fill and victim per bank. Prefetching, in-flight
miss merging, coherence and additional routed queue overlap are outside
this service model.

A rank cache shares its port and state across that rank's mapped producers.
With a package-scoped tier on explicitly declared shared package links, the
workload supplies symmetric rank programs. The estimator combines them in
operation order, then rank order, with distinct per-rank allocations.
The rank traffic columns give the package event totals divided by the
active rank count, and installed shared port service is apportioned across
the chip slots. A package with a different active rank group size needs a
separate evaluation. A rate description using `noblewoods.rates/1`
can declare `scope: per_package`, `meta.chips_per_package` and a named
shared interposer or stacked endpoint link with a positive installed
rate. The physical fabric's same-die declaration can use package scope
for one chip per package.

A wafer mesh places one tag/data island on an installed reticle. Set
`wafer_reticle` to its row and column, or use the mesh gateway by
omitting it. The island's full area belongs to that reticle. Ordered
rank-level spans can visit the island. The model serializes their
requests, responses and backing visits over the longest installed
path to the island because those spans lack consumer and owner
reticle IDs. Native reticle waves and split-KV mailboxes retain their
priced bypass paths.

## Ordered demand and state

The mapper describes dense, row-major panels, including tail panels and
packed integer elements, as affine loops over their bound allocations.
Joined full-row and online attention can emit its joint Q, K, V and O
requests in panel order. Query cohorts sharing one KV head use its same
allocation. Packed KV uses two contiguous planes within one allocation.
Joined projections with a pointwise or gated epilogue stream weight rows
for each column and reduction fold, input rows once per panel or per fold
as the schedule issues them, and output rows after the epilogue. A packed
gate/up weight is row-major with the gate columns before the up columns.
The boundary must reconcile independently with the mapper's directional
byte totals. Unknown routes, unsupported split-KV mailbox placement and
opaque accesses remain covered by the ordinary backing ledger.

Operation tables may declare ordered accesses with `ordered_spans`.
Each span names `tensor`, `offset_bytes`, `size_bytes` and a `direction`
of `read` or `write`. An optional `count` and signed `stride_bytes` repeat
the span as one affine loop. The span must stay inside the allocation,
and directional totals for its tensor must match the operation. A gather
with supplied addresses uses this route. A gather with only marginal
counts remains opaque. Fractional block-scale formats need their own
scale-plane bindings.

HayStack counts all covered tensors together. A scan coalesces references
within the scan to each intersected cache line. A call starts cold unless
a sequential serving stage shares the same physical allocation window.
Clean residency survives ordered operations. Every operation materializes
dirty data at its backing boundary. An operation without addresses keeps
its backing charge and displaces the retained lines by a pass over fresh
lines that meets every set at least as often as its requests could: one
pass over each touched allocation with the same set residues, or, for a
row gather, one row span per row rounded up to whole sets. Under exact LRU
no retained line then stays more recently used than it could really be.
The modeled displacement follows set residues. A total line count across
sets cannot establish that every set was displaced. Windows using opaque
history report a lower bound on hits, even when their own addresses are
ordered and their symbolic query finishes. In a sequential serving graph on one pool, the first of several
decode calls starts from the preceding stage's state and every later call
from the state after one identical call. Exact LRU reaches that state
again after each further identical call. Per-call fields give the repeated call
and the first call is reported separately. Concurrent stages use separate
cold call estimates. An inclusive or multilevel hardware-cache chain requires
the ordered lower-level fills and invalidations, and is rejected.

The analytical counter has a one-second budget per query and separate
whole-call budgets for candidate trials and final mapping analysis. All
three are projected HayStack seconds, never elapsed time: a query with n
emitted references is charged 0.015 s + 0.0015 n² s before it runs, the
fit through the published cache examples' queries. Each distinct query is
charged once per call, whether or not the process already holds its counts,
so the same input gives the same symbolic and bounded windows on any host.
A query projected over the per-query budget is refused and costs that budget.
A history sensitivity replay has its own final-analysis budget, shown in the
tier report. The subprocess limit is only a host hang guard: a query that
outlives it stops the evaluation with an error and no result is published.
Canonical set residues let equivalent address placements share
existing symbolic query results. After a refused query or budget exhaustion,
affine start residues give the exact number of line requests. The billed
endpoint assumes a fill per request and a write-back per store. Its
backing traffic sensitivity retains proved distinct-line first touches of
cold allocations and mandatory dirty drains at the lower endpoint.
After capacity truncation or opaque history, absence from the retained
prefix cannot prove that a line is cold. Those bounded windows use zero
for the fill lower endpoint.
Symbolic windows stay fixed in this comparison. The result reports
eligible, symbolic and bounded windows and the reason for each bypass.

### History retention

`history_retention: full` is the default within the tier's `cache` mapping.
It preserves first touches and LRU state for the modeled prefix. A repeated
identical suffix is represented once in later queries because a second copy
leaves both properties unchanged. The evaluator prices every operation.
Distinct ordered prefixes can still grow with workload length and reach
the analysis budget.
`history_retention: capacity` keeps the most recent suffix whose proved
distinct lines reach the installed line count, when such a suffix exists.
It can reduce query size. A set-indexed cache can still hold older lines
in sets that the suffix did not fill. Dropping those lines can remove
hits. Even under full associativity, where the suffix evicts every older
line, a lost first-touch record can reclassify a replacement as a cold
miss and affect the repeated-store write-back bound.

For example, with 64 B lines, two sets and two ways, read line `1`,
then a strided span over lines `0, 2, 4, 6`, then line `1`. After the four even
lines the capacity policy discards the first reference to line 1.
Full history gives five fills and one hit. Capacity history gives six
fills. With one set and four ways, both policies give six fills.

To run the two-set example, copy `examples/design/on_die_tagged_cache.yaml`
to `history.yaml`, set the tagged tier's `size` to `256` and its `cache.ways`
to `2`, and set `workload.model` to `history.json`. Save this operation table
beside `history.yaml`:

```json
{
  "name": "strided line reuse",
  "phase": "prefill",
  "batch": 1,
  "seq_len": 1,
  "tokens_per_step": 1,
  "meta": {"precision": {"weights": "bf16", "activations": "bf16", "kv_cache": "bf16", "compute": "bf16"}},
  "tensors": [{"name": "x", "cls": "weight", "fmt": "bf16", "bytes": 512}],
  "ops": [
    {"name": "warm", "kind": "vector", "phase": "prefill", "compute_fmt": "bf16", "flops": 1,
     "accesses": [{"tensor": "x", "read_bytes": 1}],
     "ordered_spans": [{"tensor": "x", "offset_bytes": 64, "size_bytes": 1, "direction": "read"}]},
    {"name": "even", "kind": "vector", "phase": "prefill", "compute_fmt": "bf16", "flops": 1,
     "accesses": [{"tensor": "x", "read_bytes": 4}],
     "ordered_spans": [{"tensor": "x", "offset_bytes": 0, "size_bytes": 1, "count": 4,
                        "stride_bytes": 128, "direction": "read"}]},
    {"name": "reuse", "kind": "vector", "phase": "prefill", "compute_fmt": "bf16", "flops": 1,
     "accesses": [{"tensor": "x", "read_bytes": 1}],
     "ordered_spans": [{"tensor": "x", "offset_bytes": 64, "size_bytes": 1, "direction": "read"}]}
  ]
}
```

With the pinned counter enabled, run
`noblewoods design history.yaml --detail --json-out history-result.json`.
The six read requests bill 320 B of backing traffic with full history
and 384 B in the capacity sensitivity. Set `cache.history_retention:
capacity` in the tagged tier to make the capped result the primary point.

Cache reports show the active retention policy. The fixed-mapping history
comparison switches policies for the call while holding the incoming
modeled state fixed, including any capacity truncation or opaque history
from earlier calls. It reports fills, billed write-backs, the write-back lower
bound, backing bytes, service time and energy at matching operation window
coverage. An optional counter failure is reported on the history sensitivity
row. A change in billed write-backs with a fixed lower endpoint can reflect
the repeated-store bound. With four ways and one set, reading line 0, reading
lines 1–4 and then storing line 0 twice gives one store fill and a lower
endpoint of one write-back under either policy. The upper endpoint bills two
write-backs with full history and one with capacity history.
For an end-to-end comparison of sequential stages and
repeated calls, evaluate the design once with each policy.

Serving includes fixed-mapping cache policy sensitivities per stage in
the console and JSON. The index comparison holds bounded windows at the
same endpoint and compares the remaining symbolic windows at matching
coverage. Bank and control alternatives reprice the same event counts.

A store allocates a full line even if its useful payload is smaller. A
store to a resident line counts as a hit. Each distinct written line
requires at least one backing write by the operation's materialization
boundary. Another dirty residency of that line requires a replacement
miss. The billed upper endpoint is the smaller of store requests and
distinct written lines plus replacement misses for that allocation.
It is exact for one store per line and for repeated stores without a
replacement. The report gives the lower and upper write-back counts
and bounds on dirty evictions and terminal dirty lines.

## Indexing and reports

`indexing: modulo` assigns disjoint line-aligned tensor allocations in
declared workload order. A line enters its line number modulo the set
count. The generated affine program counts each set's subsequence with
HayStack at the way capacity. No line can appear in multiple sets.
`allocation_gap_lines` varies relative alignment without changing
capacity. The equal-capacity fully associative count is a comparison
arm. Its replacement-miss difference can have either sign.

`indexing: unknown` uses a conservative upper bound on demand misses.
A reuse with fewer distinct competitors than the way count hits under
every fixed assignment of lines to sets. HayStack computes that guaranteed
fit at the way capacity. The neutral comparison is the fully associative
count at installed capacity. This models neither undisclosed hashing nor
product partition policy.

The console and JSON label the selected indexing and bank schedule,
including any default and its basis. An isolated design tries the
other applicable endpoints on the fixed mapping. Each comparison
gives step time, backing bytes, cache dynamic energy and step energy
where available. The control endpoint doubles the declared exploratory
control latency and energy budgets. The report identifies trials that
have different analysis coverage.

Hit rates use covered demand lines of the relevant direction. JSON
contains absolute hits, fills, replacement counts and dirty traffic
bounds. Saved backing bytes are signed against the same chosen mapping
with caching bypassed. Small and unaligned stores can increase backing
traffic. Serving reports sum events before deriving rates and retain the
per-stage ledger and its scope.

## External tools

- [HayStack](https://github.com/spcl/haystack/tree/0753e076f0ea28da68533577edb60fbc5092ccbe)
  supplies symbolic LRU counts as a separately installed executable.
  The pinned source is Apache-2.0 with the LLVM exception and builds
  with GPL Barvinok. The Python package exchanges source and count
  records across a process boundary.
- [Warping Cache Simulation](https://doi.org/10.5281/zenodo.6409577) checks
  aggregate modulo-index outcomes on representative streams. Its source
  is Apache-2.0 with the LLVM exception. The archive's SHA-256 is
  `b28dc0e688f5286c3f0f0f5e04970b62a64eaf5003fb3a0b22c4b14dc4ddfeed`.
  Its output lacks per-reference and dirty attribution for the priced
  ledger. Some constant-index affine streams also hit an internal assertion.
- [pycachesim 0.3.1](https://pypi.org/project/pycachesim/0.3.1/) is an
  AGPL-3.0 validation dependency. The replay test checks directional
  counts, conflicts and dirty eviction or drain from independently
  specified addresses. Source distribution SHA-256 is
  `1d84977a2b8873e537b9e589f484faec42a9323bb6526ce279d0798a54f35c5a`.
- [Kerncraft 0.8.18](https://pypi.org/project/kerncraft/0.8.18/) is an
  AGPL-3.0 validation dependency for streaming layer conditions. Source
  distribution SHA-256 is
  `350a6cc44a97f35f357b9a6ff6fc09b60252f79d1374cb22ad4cebfc191359f9`.

See the [offline build notes](../../physical/cache/README.md) for tool
installation and verification.
