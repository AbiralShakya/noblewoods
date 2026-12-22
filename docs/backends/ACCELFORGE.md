# AccelForge operation mapping and physical placement

AccelForge is optional. The `mapping` extra installs version 1.0.567 at commit
[`67189abac43f7545203b198950a4090445b2638b`](https://github.com/Accelergy-Project/accelforge/tree/67189abac43f7545203b198950a4090445b2638b).
The mapper checks the installed version and source commit. This is the
upstream default branch tip of December 7, 2026, newer than the
[1.0.566 package release](https://pypi.org/project/accelforge/1.0.566/).
The extra needs Python 3.12 or later and
[`hwcomponents` 1.0.114](https://pypi.org/project/hwcomponents/1.0.114/) or later.
The base package runs on Python 3.10 to 3.13 without either, on the analytic
mapper. `requirements-lock.txt` pins the complete environment the release was
validated with.
Component model discovery is disabled. Physical prices come from the
VLSR design.

Install from the source checkout with Git and pip 25.3 or later.

```bash
python -m pip install --build-constraint constraints-accelforge-build.txt ".[mapping]"
```

The pinned commit has no PyPI release, so the extra is a direct Git reference.
PyPI rejects uploads whose metadata holds one. A PyPI release of VLSR therefore
has to leave out the `mapping` extra (and drop it from `all`) until AccelForge
publishes a release the mapper accepts. The Git install above is unaffected.

Run `vlsr design DESIGN.yaml --detail --json-out result.json`. When
installed, AccelForge is the default for supported accelerator operations. The evaluator chooses
the fastest candidate at nominal clock from the plans it searches. The
console and JSON report the resulting schedule, the [analytical physical
floor](PHYSICAL_FLOORS.md), and the fallback for each unsupported operation.
Use `options.mapper: analytic` for a run with the analytical mapper alone.
Per-unit overrides keep AccelForge on unlisted units unless the wildcard
names another mapper. Collectives use the configured interconnect model.
Timeloop is reserved for independent comparisons through
`vlsr.run.verify_mapper`. In the source tools, `vlsr run` and
`vlsr sweep` also accept `--verify-mapper timeloop N`.

The detailed operation report records tile sizes, native actions in bits or
MAC operations, buffer lifetimes, physical traffic, service terms and the
binding resource. The evaluator ranks alternative joined plans with its
shared compute, memory, route and energy models at nominal clock. A serving
graph reports mapping and bound information for each stage.

## Mapping scope

AccelForge plans dense GEMMs with explicit dimensions and distinct tensor
operands on weight-stationary systolic arrays. An output panel covers a
group, a row range and a column range. Independent panels execute in waves
across the installed banks. The loop tree uses the active PE rows and columns,
the stationary weight register, and the tensor storage widths. Partial sums
use the declared accumulator format. The candidate set varies output panel
sizes, accumulator placement, and whether to retain an input panel for reuse
across column folds. Each column fold drains before the accumulator is reused.
The search tries widths of one column fold, a whole-fold share across banks,
and the full output. For an accumulator without cached input, it also tries
sub-fold widths sized to the free SRAM for one row, up to one array height,
or the full output height. For each width and placement, it tries the largest
fitting row count and caps that count at the array height for a second choice.

The evaluator uses the declared tensor homes and adds the traffic of required
staging paths. It reserves resident tensors, staging, controller buffers and
fused scratch before offering a bank-local workspace budget. A retained input
and an accumulator can be live together. Their rounded capacities must fit
in the same bank, and the selected reservation appears in the tier's scratch
ledger. Each array slot is provisioned for the largest panel assigned to it.

Candidate ranking uses the shared kernel service model at nominal clock.
It accounts for compute timing, occupied input ports, DRAM command and data
service, the physical links, and each bank corridor on a
controller route. A wave takes the longest bank service, including when
its panels have different widths. Per-unit SRAM is priced at its
service rate per bank. The same evaluator accounts for memory and link energy,
stationary register loads, and the final schedule and power limits.
The report reconciles charged register writes with the native operand
values. A broadcast writes each value into its destination register.
The shift-chain model charges the stated array-depth shifts per value.
An edge fold retains its issue time and writes its valid operands.

Standalone contractions with preloaded operands or initial result reads, as
well as GPU matrix units, use the analytical mapper. The detailed report
gives the reason for each fallback. An impossible bank capacity and a
bounded search that exhausts its candidates have distinct diagnostics. An
irregular placed bank map and port contention between concurrently
scheduled kernels are outside the capacity and service model.

## Joined projections

The model builder declares conversions of projection operands and the
epilogue's data dependency on the result. The mapper joins the conversion,
stationary contraction, and epilogue einsums in one AccelForge sequential
loop tree. Supported epilogues include bias, elementwise activations,
paired gate/up activations, and row sampling. The stored weight format can
differ from the compute format. INT4 and INT8 storage actions keep their
actual packed widths, and the conversion supplies the declared compute
format to the stationary registers. Any repeated conversion is charged as
issued vector work in the evaluator.

The gate/up consumer reads both projection halves in each output panel.
The mapper compares complete-row sampling in local SRAM with a banked
projection for single-row decode when the hardware declares a routed
shared tier. The banked projection puts each vocabulary slice and its
local maximum in separate aligned buffers at that tier. A coordinator
reads those buffers, normalizes the complete row, and performs final
sampling. The write and read phases are ordered. Each phase uses its own
bank service and memory transactions. With latency enabled, first-beat
and completion costs also apply separately to each phase, and detailed
path timings are relative to that phase. The coordinator can recompute
exponentials when its local workspace is limited.

With tensor parallelism across chips, each LM-head projection produces
a vocabulary shard. The default sampler scans these shards in tiles. Set
`workload.build.sampling_tile_columns` to the maximum columns **per rank**
in one tile. The software default of 1024 corresponds to a 4 KiB fp32 slice
per row on each sender. Every tile all-gather charges a startup, endpoint accesses and inter-rank payload.
A strided multirow slice is packed directly into the sender's block of the
receive tile. The in-place collective reads that block and fills the peer
blocks. A contiguous slice can be gathered directly from the head output.
The allocation holds one fp32 word per row and gathered lane, rounded to the
next power of two per row for pairwise reduction. Short final gathers carry
only the remaining columns. Padded token IDs are excluded. Receives, widening,
reductions, tree descent and predicate writes reuse the same tile.

`sampling_policy: categorical` uses a positive `sampling_temperature`
(default 1). One pass finds each row's global maximum. Two more passes
recompute transformed scores and shifted exponentials. Each pass that sums
weights combines neighbors in a balanced binary tree. Tile sums feed a
compensated nondecreasing fp32 row sum. A zero-mass tile preserves both
accumulator words. The second pass forms a threshold from the total and one
supplied uniform in [0, 1) per row. The third pass replays the same sums.
A threshold in a tile's half-open prefix interval descends the tile's binary
tree. Each pair stores its split and its total in the same two slots. A
positive-infinity split prevents selection of an empty right subtree. At each
descent level the two slots become child thresholds. The final reduction
returns the winning global int32 token ID. Tile order, followed by rank and
lane order, defines the inverse CDF. All ranks use the same row uniforms.
Uniform generation is external. FP32 rounding and exponential underflow apply.

`sampling_policy: greedy` uses one pass and breaks ties with the lowest
global token ID. Both policies apply a configured logit softcap before the
maximum or equality test. For a cap `c` the predicated small-argument path
returns the input for `abs(x/c) <= 2^-12`. The other path uses
`z = expm1(-2 * abs(x/c))` and `c * copysign(z/(2+z), x)`.
The model charges both paths and the selection. With temperature above one,
the categorical kernel halves both scores before subtraction and restores
the scale after division to handle opposite-sign fp32 extremes.

`sampling_implementation: materialized` selects a complete all-gather and
a full fp32 mass tree for unit-temperature categorical sampling. A single
rank reads its local head output directly. The model charges every level and the final int32 selection mask.
Serial, fully defined scratch values can occupy the same physical storage
slot. Overlapping inputs and outputs occupy distinct slots. Training retains
the vocabulary-parallel loss. The default streaming implementation also
applies to single-rank decode and prefill. A single rank loads each tile
from local logits without a collective. Select `sampling_implementation:
row_epilogue` to use the single-rank, unit-temperature projection epilogue
described above.

Stages on a shared pool compile their permanent tensor homes before mapping
each call. A prompt and its decode stage can share checkpoint weights and
the growing cache for that request. Independent request classes can share
identical immutable weights while keeping their own KV and recurrent state.
Co-resident proposal and verifier stages retain their model allocations
across reachable round outcomes. The draft also keeps a local score shard
and candidate ID for each proposal through verification. Acceptance and
correction kernels are outside the modeled step.

Each active stage accounts for peer allocations, its own activations, staging
and mapping workspace. Eligible buffers can use a later placement tier, whose
accesses and routes are priced. Placement follows the specified pins, tier
preferences and reuse order. A capacity failure describes the chosen placement.
The planner does not enumerate all possible tensor packings.

The bank ledger reserves the live rows, shared exchange buffers, matrix
partial sums, and conversion tiles. A complete-row tile can use a larger
workspace slot when fewer arrays can be active in a wave. An epilogue with an untyped
dependency or an external consumer of a required intermediate uses
the analytical fusion path.

## Joined attention

A supported typed attention group has QK, stable row softmax and PV,
with a leading operand conversion when the stored formats require it.
The declared key domain can be unmasked, causal or sliding. Several query
heads can share one KV head. The search tries every equal-size cohort
whose size divides the number of query heads per KV head. A wider cohort
shares K and V reads. Narrower cohorts can use more arrays and charge any
additional reads.

A pipelined array can keep issuing output-column folds when it reserves
an accumulator stripe for each in-flight column tile. AccelForge supplies
the action counts for those folds. The schedule uses the array's declared
fold pipeline and actual reserved stripes. When the bank provides fewer
stripes, a batch of folds drains before its workspace is reused.

A common query block and key-tile partition governs both contractions
and the vector reductions. Wholly masked key tiles are skipped.
The search compares full-row and online softmax for each supported head
cohort. An online plan holds the query and carries the running row
maximum, denominator, and weighted value sum in bank-local SRAM. It
can fit even when the complete score row, exponentials, and
probabilities exceed the bank's available workspace.

The mapper keeps a process-local LRU cache of up to 1,024 native action
ledgers for reuse across layers. The entry budget comes from a paired
4,096-token Qwen3-8B causal prefill profile with cache capacity as the only
changed setting. By the start of the second attention layer, both runs had
requested 232 distinct tile signatures. The 128-entry run incurred 24
repeat compilations, and the 1,024-entry run compiled each signature
once. A cache miss recomputes the ledger for the same tile signature.

Each key tile calculates a new row maximum and rescales the previous
denominator and weighted value sum with one additional exponential per
continuing query head. The new probabilities multiply the tile's values
before the next tile reads that state. The final normalization divides
each output element by the completed denominator. The shared evaluator
charges the rescale arithmetic, probability and output conversions, and
state traffic. It also reserves the concurrently live buffers. Row masks
limit each tile's active query interval. The bank keeps a query block
throughout its key sequence. The reported key steps include the
intervals, state slots, and output release. Each row alternates two
local slots for its maximum, denominator, and weighted value sum. The
incoming native roles read the slot written by that row's preceding
step, and the outgoing roles write the other slot. Changing the slot
binding carries the state across tiles without a memory copy.
[FlashAttention-2, Algorithm 1](https://arxiv.org/abs/2307.08691)

The two algorithms agree in exact arithmetic. Their intermediate casts
and rounding can differ with the declared operand and reduction
formats. AccelForge evaluates the work and storage of these schedules.
The full numeric lowering is a property of the target implementation.

For a single query position per head, the search also considers split-KV
attention when the hardware provides a shared tier reachable by the
participating banks. Each producer bank handles a disjoint key interval
and publishes its row maximum, denominator, and unnormalized weighted
value sum. A coordinator reduces the maxima in a separate phase. It then scans the
shard records in key order, rescales each partial denominator and output
to the common maximum, and normalizes the result. The coordinator stages
one head cohort's record at a time. The shared evaluator charges the partial-state
mailbox, route service, conversions, exponentials, and rescaled sums.
The search prices this schedule alongside full-row and bank-local online
attention. [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)

Set `options: {mapper_options: {attention_split: disabled}}` in a design, or
run `vlsr design CONFIG --mapper-option attention_split=disabled`, to
remove split-KV schedules from this search while keeping full-row and
bank-local online attention. The default `auto` prices all three. The console and the JSON `mapping` section
report the chosen setting, so a design with split-KV disabled is an ordinary
configuration for a controlled comparison. Write `disabled` rather than `off`,
since YAML reads an unquoted `off` as false.

The visited rectangles include issued work at array edges and masked positions,
while the declared key interval determines which positions enter the
reduction. The report keeps backing KV traffic, local intermediates and
issued contraction and vector work distinct.

The evaluator charges both joined mapping types through the shared bank,
DRAM, route, compute, schedule and energy ledgers. Array slots are assigned
round-robin to the declared SRAM regions. When several active arrays share
one region, their traffic shares its port. Each wave charges the busiest
region. The physical floor continues to use the required workload. Sparse
or indexed attention and arbitrary untyped fusion groups use the analytical
path with a reason.

The online physical floor caps the declared vector obligations at the
work issued by the lowering. This can reduce the division obligation
when the output is narrower than the key domain. The original
contraction work still applies. The scheduled cost includes state
updates, traffic, and any padding in the selected tiles.

The projection GEMV activity report gives installed-array and occupied-bank
utilization during native matrix service. Output-column tiling distributes
independent columns across banks. The report also counts projections that fit
in one bank wave. With a single input row, the stationary weight-load period
and array fill/drain still apply on each bank.

On the exploratory wafer, the reported regions are the whole cells of the
candidate reticle grid within the process's usable wafer circle. Array
counts, SRAM ports and capacity scale with the retained cells. Links join
neighboring installed cells, with separate conductors for each direction.
Installed cost prices whole processed wafers at the stated saleable yield.
Joined workspace stays within its assigned SRAM regions. When all readers
use the same typed KV view, allocated cache extents
determine fixed contiguous blocks per KV head across reticles. A bank reads
each block from its owner regardless of the selected attention schedule.
Incompatible or untyped views share the standard striped backing layout.
Rebased key positions wrap within the
declared storage extent. Same-head reads of the same interval
can multicast within a wave. Updates without a mapped bank schedule use
the rank-wide transfer path. Split-KV query slices multicast once per
head cohort in each wave. Each multicast bills one backing SRAM
read, while the local copies at consuming banks retain their own
workspace traffic. The striped activation model apportions useful bytes
evenly across reticles. Resident
activation requests follow the existing striped layout and route over the
stitch links to the reticles that request them. Output-column tiles that
share one backing input slice can receive the same stream. Other inputs
take separate routes to their consuming regions. Row-partitioned
projections that reuse weights on different reticles read from one
striped backing copy. Each multicast tree
forwards a stream and sends one copy over each shared directed edge.
Independent directions can forward concurrently, including at the same
router. Sources reserve contiguous flit intervals at the offsets of
each hop, so forwarding uses a path pipeline without intermediate
packet buffering. Competing streams wait only for reservations that
overlap one of their directed links. The ordered memory phases still
enforce completion of shard writes and the partial-maximum scan before
the final reduction. Mailbox streams arrive in scan order at the
coordinator's single record slot. Their earlier hops can overlap when
they use different links. The schedule prices the declared link clock,
registered forwarding and energy for traversed links. It assumes
concurrent directional ports, which require verification against a
physical router implementation.
[Cerebras SDK distributed GEMV](https://cerebras-sdk-docs-120.netlify.app/csl/code-examples/tutorial-gemv-08-routes-3)

Vocabulary shards on the wafer retain logits and shard maxima in
producer-local SRAM until the coordinator reads them. The region housing
each shard must have room for its local weights, other residents, and
mailbox slice. Ordered stitch transfers carry the maxima and logits to
the coordinator for whole-row normalization within the rank. Each logit
scan reads the producer slices in vocabulary order. Local SRAM service
charges the occupied reticles, and the full kernel charges stitch
service alongside projection and vector work. Detailed wave timestamps
cover local bank and memory paths, with stitch service reported per
dependency phase. The wafer configuration is exploratory.
Compiling exact reticle placement, including the KV cache layout across
head cohorts, and characterizing router arbitration remain prerequisites
for comparing its throughput with a physical system.

## Operation mapping constraints

The causal-attention regression uses 128 queries and keys with head width
16. Four query blocks issue 327,680 MACs for 264,192 useful MACs because
of masked positions within active tiles. Its joined path moves 28,672 B
through DRAM. Materializing scores and probabilities moves 147,456 B
through DRAM in the same workload. The data-volume comparison uses the
same useful attention domain and explicit external operand placement.

Imported operation tables can declare `ordered_spans` for explicit resident
addresses. The detailed report exposes a complete tier's ordered physical
request tape and its resolved device record. Run
`python -m tools.replay_mapping_hbm RESULT.json TIER OP --drain-reads 4096`
with the pinned Ramulator installation to validate issued column commands.
The replay reports command timing and refresh for those input requests.
The design evaluator retains its analytical service bound.

The design command defaults to `options.mapper_options.coverage: contractions`.
Set `coverage: all` to include standalone vector panels and expanded joins.
Pointwise panels require indexed operands and a
whole-number instruction count per index. RMS panels traverse whole rows,
retain inverse RMS in an SRAM workspace and reread the input for normalization.
The evaluator prices vector instructions at their assigned unit's rates. On a
routed instruction bank, an operation without explicit conversions or native
BF16 arithmetic computes on FP32 lanes. Each panel then issues the measured
cast for every BF16 or integer word it reads or writes, including rereads,
with the dequantizing multiply for integer words, on the shared issue port.
Bank service is bounded by the full issue batches, final retirement and the
dependent path through conversions and arithmetic. Independent element groups
can overlap their pipeline latency. Panel traffic includes the declared operands
and retained reduction state at the lane precision. The detailed ledger lists
the storage casts and charges their energy. A copy panel uses the memory path
even when it has zero arithmetic. Imported op
tables can declare `vector_schedule` and `vector_accesses`. Each access record
gives its zero-based `index` in `accesses`, `direction` and `projection` in
`m`, `n`, `mn` or `scalar`. `values_per_index` accounts for multiple values
accessed at one point, such as the gate and up operands of a gated activation.
The table's bytes must agree with the declared index and storage format.
`row_copy` concatenates two complete source rows into one destination row.
It issues conversions for source elements whose format differs from the
destination. An explicit `offset_bytes` gives the first byte of a view in
its backing tensor. `group_indices` and `group_stride_bytes` describe groups
with a common shape, such as the sequences in a batched cache. A stride of
zero permits repeated reads of shared coefficients. `wrap_bytes` wraps the
logical offset inside each group, as in a sliding KV cache. Write groups
cannot overlap. The mapper projects addressed views onto the declared
channel interleave before counting column bursts and bank row visits.

`row_reduce` takes an `mn` input and writes one same-format result per row.
`reduce` selects a sum and `compare` selects a maximum. The first column
initializes the accumulator. Later columns update it in order. The candidate
reserves one accumulator per live row and prices the updates in workspace.
`tree_reduce` prices the ordered levels of a pairwise maximum. An unpaired
element carries forward, and an optional row operand supplies a prior
maximum. The plan reserves a full row in SRAM and charges each node's input
and output transfers. The streaming sampler declares maxima this way where
its score tile presents contiguous rows.

`rotary` takes packed input heads and cosine/sine coefficients in that
operand order. Both reads and the head write use projection `m`.
`n` is the even width of the rotated prefix. Pairs join corresponding
positions in its two halves. The coefficient record has one pair per rotated
pair. The output preserves the original head width and the unrotated tail.
Each panel owns whole head rows. The ordinary dense attention builder can
also declare a model coefficient table. Only the slice at the call's
absolute positions is resident. A token's query and key heads reuse that
token's coefficient row. The slice is a precomputed model input. Where storage uses
a different format from the vector computation, the plan charges the
casts on the rotated prefix.

For standalone masked softmax, `softmax_reduction.queries_per_head`
identifies the query axis in consecutive head groups. The candidate uses
the declared causal or sliding interval to count max, sum and normalization
work, and the full key extent to price the dense score and probability buffers.

| Operation or placement | Selected path and eligibility |
| --- | --- |
| Dense contractions | Distinct rectangular operands with integral fanout. The unit declares its stationary modes. Weight stationary holds B, input stationary holds A, and output stationary retains Z through the complete reduction. |
| Typed vector operations | Pointwise arithmetic, copies and format conversion, RMS, ordered row sums or maxima, pairwise maxima, imported rotary, and typed softmax. Whole-row schedules require their retained state and supported vector rates. |
| Projected, grouped or split kernels | Typed attention and projection groups use the joined mapper where the unit and operand formats satisfy the group contract. Hardware may also declare `norm_projection` or `pointwise_chain` to consider private tensor dependency edges. A pointwise join pays the write and read of its intermediate in local SRAM. |
| Gather and collective | Typed transfers with data-dependent source addresses or an explicit inter-rank schedule. |
| Stack, unsupported operands or missing resources | The operation coverage ledger records the declared stack or the declined path. A hard mapping constraint returns a refusal when its selected execution cannot be realized. |
| Residency and operation constraints | An explicit home, the first matching placement rule and automatic tier eligibility bind tensor residency. Operation constraints narrow units, array slots, time/order tiles and scope. These controls apply after the caller establishes its serving pool or physical chip group. |
| Physical memory and bank order | The tier's address regions and channel list bind slice addresses. The mapper's panel order controls waves and fringe occupancy. Placed floorplan and wafer routes charge the occupied endpoints where the selected plan supplies bank-local transfers. |

The matrix decision records the spatial axes, streamed axis, stationary
operand, register bypass roles and the reduction workspace. Per-dimension
sources distinguish a hard pin from a selected value. Rejected candidates
are recorded independently of the selected path. A design with an invalid
or infeasible mapping constraint exits with status 2, prints the field on
stderr, and writes `kind: design_error` with `results.feasible: false` when
`--json` is supplied.

```yaml
options:
  mapper_options:
    coverage: all
    constraints:
      - op: 'block.*.projection'
        layers: [0, 1]
        phase: decode
        unit: matrix
        array: array/3
        dataflow: weight_stationary
        tile: {m: 1, n: 8, k: 4}
        loop_order: [m, n, k]
```

Operation, layer, expert and phase selectors are conjunctive. A rule applies
to every matching operation. Conflicting constraints and unmatched rules fail.
`optional: true` permits a rule whose selector has no matching operation.
An array slot indexes the declared systolic unit. A unit pin requires that
unit to implement every instruction class. A pool assignment uses the
selected serving pool's declared stage, and rank assignments require an
executable rank-local program. Tensor home preferences use `placement`.

A dense rank pin selects an execution rank among the ranks reserved by the
schedule. Each logical shard's complete operands reach the selected rank
before its compute, and its outputs return to their original owners. The
shards execute serially at the destination. Pipeline stages retain their
declared ranks, parameters and handoff routes. The operation receipt lists
each executed shard, mailbox bytes, endpoint traffic and directed wire
traffic. Dispatch submits the ordered move and compute as one operation
command. Relocation requires stable rank-local storage and whole-operand
accesses.

Routed workloads can pin logical expert IDs to an installed EP lane.
`rank` names the first physical shard of the lane in the first replica group.
The assignment applies to all of that expert's TP shards and other replicas
of the same group. Rank changes rebalance unpinned experts within the existing
installed slots. The existing expert scheduler uses the assigned IDs for
dispatch and return. Use an `op` selector ending in `.gate_up`, `.act` or
`.down` to constrain a compute operation inside a logical expert. Expert
weight tiers use the existing `placement` rules.

The bounded panel search enumerates legal tile shapes and outer orders.
`tile` gives extents in elements and `loop_order` lists loop ranks from outermost
to innermost. A partial order constrains the relative order of the listed ranks.
A fully specified panel fixes all three sizes for a contraction, or `m` and `n`
for a vector operation. Panel fringes use their exact extents. Independent
output panels own the whole contraction reduction, so `k` must follow `m` and
`n`. An output-stationary panel keeps its whole reduction in the PE accumulator.
Manual inner `k` tiles, including a tail, share that accumulator. The mapper
checks that AccelForge emits one output write at the array boundary and charges
one fill and drain for the whole panel.

A matrix rule can select a named compute-local `workspace` for a reduction
that materializes partial sums. It can also constrain
`register_bypass_operands` to the roles that bypass the PE register, using
`A`, `B` and `Z`. An implementation must provide the corresponding register
mode and enough space on the named tier.
Weight- and input-stationary panels that fold the reduction need a reachable
accumulator workspace. The evaluator rejects any required loop plan that has
no feasible candidate.

`ComputeUnit.dataflows` can list the implemented stationary modes. A fixed
unit uses `dataflow`. Output-stationary service uses the declared
`output_drain_rows_per_cycle`. A reconfigurable array declares
`dataflow_setup_cycles` and `dataflow_setup_energy_pj` for setting the mode at
each dispatch. The row and column axes follow the stationary operand.
The evaluator selects among the admitted modes using mapped compute and
memory service. AccelForge evaluates the candidate loop tree to count actions.
VLSR owns the capacity check, path and register charges and kernel
schedule. The mapping summary includes supplied constraints and the selected
panel dimensions.

When hardware declares a `norm_projection` fusion pattern and overlap rule,
the design evaluator can discover an adjacent RMS producer and projection.
The normalized value must have one consumer and no external lifetime. The
joined candidate keeps complete rows in checked local SRAM on a colocated
vector bank and systolic array. It reserves the normalized rows through the
last matrix fold. The search compares materialized and joined schedules at the
same step boundary.

### Final-schedule search

`options.mapper_options.schedule_search: final` reprices alternate panel
selections through the complete workload call. The primary objective is
feasibility followed by elapsed step seconds, including applicable physical
dispatch, power and thermal constraints. A known total energy wins over an
unavailable total at equal time, then lower joules wins. Exact ties retain
the first priced schedule.

The nominal schedule supplies a shortlist order for each operation. Among
locally priced candidates it considers the local winner, the lowest-energy
candidate when available, and the best candidate in each mode before the
remaining panels. The final search tries combinations by summed shortlist
position, breaking equal distances by compiled operation order and candidate order.
`schedule_trials` sets the number of alternate evaluations, with a default
of four, in addition to the nominal schedule. The result is the best
schedule evaluated within this budget and the mapper's candidate set.

The detailed output includes each trial's feasibility, step time, energy
and physical floor. The JSON also gives resident, staging and workspace
bytes by tier. The arithmetic part of the floor sums useful operations at
declared hard issue ceilings, including a separate obligation for operations
assigned to a specific array. The stage's disclosed boundary floor can also
bind. Trial windows start from the same incoming cache state. The selected
schedule advances that state for the following call.

## Addressed SRAM and HBM placement

An addressable SRAM level has equal independently serviced regions. The
fabric description derives their count from on-die SRAM `regions` and
`instances`. A placement rule with one binding `level` can assign a complete
resident tensor to those regions by byte interval.

```yaml
placement:
  - tensor: source
    level: sram
    slices:
      - {start_bytes: 0, stop_bytes: 128, stripe_bytes: 64, regions: [1, 2]}
      - {start_bytes: 128, stop_bytes: 160, stripe_bytes: 64, regions: [3]}
```

Intervals are half-open and start at offset zero. They cover the tensor once,
with no gaps or overlaps. Each interval starts its stripe order at the first
listed region. Byte offsets and stripe sizes align to the tier's access
granule. The evaluator checks each region's resident and reserved capacity and
constrains elapsed service by the busiest port. Shared paths still pay the
full payload. This placement supports full-range, typed standalone pointwise
and copy accesses on shared SRAM with uniform paths. Co-traffic with an
unresolved bank assignment can contend with the busiest region.

Stages taking turns in one serving pool share an address map per rank.
A slice rule on a shared tensor applies to all of its consumers. Compatible
declarations reserve that tensor once, and conflicting declarations fail.
Independent request state and distinct checkpoints reserve separate storage,
even when a stage call addresses only one of them. Live peer bytes leave
less room in the affected regions for staging and workspace.

On a timed HBM tier, use `channels` or `pseudochannels` in place of
`regions`. IDs are zero-based across the declared devices. A channel expands
to its sibling pseudochannels in ascending order before striping. The
addressed demand follows its assigned pseudochannel through capacity,
burst counts, device service and placed source routes. Siblings share
physical channel command service and each pseudochannel retains its own
data and bank service. The supported transfers cover the full resident tensor
through a typed standalone pointwise or copy operation.
