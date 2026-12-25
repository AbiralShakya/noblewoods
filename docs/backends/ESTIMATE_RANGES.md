# Conditional estimate ranges

`vlsr design CONFIG` reports the mapped hardware estimate as
**optimistic**. It includes modeled first access, realized pipeline edges
and any declared device visibility. The other points replay the same
mapping at the optimistic operating clocks with compatible row states and
nonnegative timing additions. A quoted lower phase that the main estimate
already covers adds zero time. Each case reports feasibility at those
clocks.

All four timing terms appear with ranges disabled. They identify
the physical or control event, its count and time, and the owning
clock where resolved. **Charged** includes events with zero exposed
delay. **Priced proxy** identifies a known subtotal that uses an
approximation. **Incomplete** retains the known subtotal and lists
unresolved fields. **Inapplicable** means the workload did not create
the event. **Disabled** names an option-selected omission.

| Term | Event and ownership | Timing already in the physical estimate | Unresolved boundary |
| --- | --- | --- | --- |
| Memory first access | First beat per realized tier and direction visit, including writes. Request and response run at their owning controller or receiver clock. Propagation uses fixed seconds. | DRAM column, activation where required, wire, controller, crossings, burst and modeled staging. The same burst and activation retain their shared DQ and command service. SRAM uses its port and distribution path. | A missing path or port field leaves a known subtotal. GPU device commands use their own declared timing record. Actual cache, PHY and initial GPU bank state can be unresolved. |
| Pipeline fill/drain | Array edges per mapped fold or concurrent wave at the effective array clock. GPU library mapping uses active thread-block waves when tiling and occupancy are supplied. | Gemmini counts registered tile hops and the selected MAC stages for each array edge. Generic systolic arrays without an edge declaration use `(rows−1)+(columns−1)` cycles. A tensor-core work-group tile wave pays `m+n+k−2` cycles of the unit shape, an assumed systolic fill/drain of the unit shape (no published tensor-core pipeline depth). Analytic, native GEMM, projection and attention mappers count the realized folds and drains. A library CTA estimate reuses its prologue and epilogue, including existing memory and L2 work. | Opaque mappings, vector pipeline depth and GPU CTA geometry or residency are named when missing. MMA instruction geometry alone determines neither CTA count nor buffer residency. |
| Kernel-boundary hand-off | A dependency carries materialized tensor visibility between producer and consumer. A native barrier or explicit transport carries its own events. | Producer output and consumer input remain in the memory path. Native write-to-read barriers and serving adapter and wire transactions use their existing timing. | An implementation can declare a signal clock and count. Opaque producer release, stitched arrival offsets and uncharacterized endpoint signals can leave this term partial. |
| Launch/dispatch | Control commands and host observation fences, using separately declared clocks and protocol. | Scheduled against the solved hardware execution and resource graph. | Missing protocol, CPU or sequencer declarations leave those stages unresolved. |

Local subtotals are sums of modeled events. They can run in parallel,
share sustained service or appear in more than one physical boundary.
Where the schedule supports an isolated replay, `exposed_s` is the change
in elapsed time. The term report leaves this field unavailable for
aggregate paths that cannot isolate it.

`options.include_latency: false` disables causal memory completion and
additional device visibility. Mapper fill and drain remain part of the
selected array schedule. `options.exclude_terms: [launch]` disables the
control scenario. `options.estimate_range: false` disables uncertainty
replay. The stated physical choices remain part of the mapped estimate.

## Receiving FIFO phase derivation

A two-edge receiving pipeline advances for two full periods after its
first capture edge. Relative arrival phase adds zero to one receiving
period. Uniform relative phase gives 2.5 periods. The compact pipeline
uses that representative mean. The 2-period quote adds zero and the
3-period quote adds half a period. An explicitly selected buffered pipeline
retains its 3-period allowance. Command
and payload phases run at the memory-side receiver and responses use
the logic-side receiver.

## First row at entry

The ordinary fabric model uses an idle precharged command path plus
representative precharge where the timing record has a matching
standard. A single prior row is open per pseudochannel. With a uniform
bank index among `B` banks, availability outside refresh `1 − D/I`, and
directional row-miss fraction `q`, expected precharge is
`tRP × q × (1 − D/I) / B`. The high case assumes a conflicting row
whenever the target bank is outside refresh, so the mean precharge is
`tRP × (1 − D/I)`. A refreshing target follows the precharged branch.
The mean combines mutually exclusive entry states. A declared row hit
charges the column command. A declared conflict charges precharge,
activation and the column command. Both open states retain sustained
service and omit the target-bank entry refresh wait. The declared
precharged state can wait for refresh before activation.

A mixed read/write visit owns one shared DQ entry. Reads own its first
command and a write-only visit puts the command before the payload join.
The entry state applies to the aggregate phase. Native wave projections
and subsequent credit reuse keep their previously modeled causal
boundaries. A mean event time is a representative schedule input.
The max of mean event times is generally different from the mean
completion time over all event orderings.

HBM3 automatic refresh matches stack height, die density, channel
organization and the refresh time and command cadence. The 15 ns
precharge is the Table 84 IDD loop example for matching 8 or 16 Gibit
dies. Note 1 permits other timings. A supplied `tRP` governs a declared
conflict and removes the automatic precharge example. A supplied refresh
multiplier is labeled alongside the standard interval it divides.
[JEDEC JESD238A, High Bandwidth Memory DRAM (HBM3), §§6.3.2.4–6.3.2.6 and Tables 4, 84 and 93](https://www.jedec.org/document_search?search_api_views_fulltext=JESD238A)

### DRAM refresh at entry

For a supported device record, let `D` be the compiled `tRFC_all` or `tRFC_bank`,
and `I = tREFI / refresh_rate_multiplier` the interval between refreshes
that block the **target**. In per-bank mode a controller issues several
refresh commands per rotation. A target bank is blocked only by its own
command, so its revisit interval is `I` even when commands to other
banks occur more often. The first direction's finite striping determines how many
pseudochannels the visit touches. In a mixed visit that is the read and the
shared service includes both directions.

One periodically refreshed domain with a uniform arrival phase has zero
wait with probability `1 - D/I` and otherwise a uniform residual from
zero to `D`. The nominal case uses synchronously phased targets. In this case all the targeted refreshes share a
phase, so the effective count `n` is one. In the independent case `n`
is the number of touched pseudochannels and the wait `M` for the striped
visit is the largest residual. For `0 ≤ x ≤ D` the closed forms are

```text
P(M ≤ x) = (1 - (D - x)/I)^n
P(M > 0) = 1 - (1 - D/I)^n
E[M] = D - I/(n + 1) × [1 - (1 - D/I)^(n + 1)]
E[M] at n = 1 is D²/(2I).
```

For a visit with charged tier service `S`, `A = S × D/I` is the
refresh allowance in sustained service. Set `u = max(0, D - A)`. The
uncovered expected delay is obtained by integrating the same survival
curve above `A`.

```text
U = E[max(0, M - A)] = u - I/(n + 1) × [1 - (1 - u/I)^(n + 1)]
C = E[min(M, A)] = E[M] - U
```

To limit repeated charges for the same refresh, divide the modeled call duration before entry refresh equally among its `N` represented tier visits.
For each visit's share `H`, allow the allocatable entry residual
`E[M]/N` plus the expected busy time `H × P(M > 0)` during that share.
The shared tier credits `min(C, E[M]/N + H × P(M > 0))` toward
sustained service. Its disjoint extra wait is
`min(U, U/N + max(0, H × P(M > 0) - A))`. The first beat sees
both amounts. For one visit this recovers the full entry residual and
the exact disjoint expectation, even when refresh extends past the unpriced call finish. For several visits this is a mean allocation because
the aggregate schedule has no concrete refresh or bank command trace.
When write commands run ahead of payload, the credit is capped by the wait
that is still visible when the payload arrives. A directional data tail
can use only the credit supported by that direction's charged duration.
The shared tier and directional completion bounds run concurrently.
The extra service therefore fits within the expected blackout budget
remaining after its sustained charge. The budget includes the residual
already in progress at call entry. Expected phase overlaps count nominal visits that
meet a blackout. Several visits can meet the same refresh. Credit reuse
and native operand boundary projections use the same charged visit. The
aggregate dependency phase owns its refresh entry.

The two phase cases assume fixed periodic refresh with no postponement.
JEDEC permits up to eight outstanding postponed all-bank refresh
commands on HBM3. The same section allows up to nine target-bank refreshes
in one interval and at most nine intervals between refreshes to that bank.
Servicing postponed refreshes in idle gaps or bunching them can change
the arrival distribution.
The reference controller's actual phasing and deferral policy are
unspecified, so the two cases use explicit assumptions. Other phase
relationships can produce different outcomes. The per-tier budget covers
captured workload calls. External serving copy arrivals have no captured
refresh budget and retain their sustained charge.
[JEDEC JESD238A, High Bandwidth Memory DRAM (HBM3), §3.1.2 and §§6.3.2.5–6.3.2.6](https://www.jedec.org/document_search?search_api_views_fulltext=JESD238A)

## Uncharacterized costs

Automatic scenarios use published standards or derivations. Board MAC,
PHY and protocol endpoint timing, alternate controller and wafer router
implementations, a generic issue-register cost, controller arbitration,
and extra collective coordination remain uncharacterized. A DRAM record
without a matching standard timing leaves its automatic first-row and
refresh scenarios unavailable. A serving copy lacks the call-level
refresh budget for its own entry event.

## Specifying a range

Set `options.estimate_range: false` to disable the range. Supply a list as
`options.estimate_range.terms`, or give a configuration-relative YAML or JSON file
whose top-level key is `terms`. An explicit list selects those terms. Set `options.estimate_range.defaults: true` to
combine a term list with the automatic cases. An explicit term takes precedence
at the same physical target. The automatic fabric scenarios apply when
`options.estimate_range` is omitted or set to `true`. Each term declares a
unique `id`, typed `target`,
`low`, `high`, canonical `unit`, `mode`, an `includes` description of the complete
quoted boundary, and `source: {url, section, classification}` or a list of those source records.
The source classification is `standard` or `derivation`. A point source repeats the same value for low and high. Energy terms also
declare `rails`. Use the IDs in `options.exclude_terms` to exclude particular
characterizations. `include_latency: false` excludes added timing
characterizations. Both outputs show the exclusion reason. `static_power` excludes added standby terms.

| Target kind | Physical name and qualifiers | Unit and event |
| --- | --- | --- |
| `memory_port` | Non-timed memory tier, `direction: read` or `write` | ns to first beat or write acceptance |
| `link_delay` | Compiled memory link, `direction: request`, `read` or `write` | ns per causal directional visit |
| `memory_idle_read` | Timed DRAM tier with a precharged row and resolved controller route | Quoted ns from controller submission to arrival of the first read burst, including array and digital PHY. The priced same-scope first beat is subtracted per visit |
| `device_first_beat` | Timed DRAM tier, `direction: read` or `write` | Additional ns at the device port, independent of its selected row policy |
| `controller_stage` | Tier with a stated controller clock, `stage: request`, `response` or `payload` | Additional cycles per controller visit |
| `link_router` | Memory link with a stated router clock, `direction: request`, `read` or `write` | Additional cycles per hop |
| `memory_standby` | Compiled memory tier | W per rank during an evaluated step |
| `network_startup` | Compiled network link | ns per traversal in the flat, hierarchical, or routed mesh startup model |
| `wafer_router` | Wafer stitch link with a stated router clock | Whole cycles per directed packet hop |
| `serving_completion` | External serving link | ns per message after release of the wire resource |
| `serving_hold` | External serving link | ns per message of additional occupied time |
| `serving_event` | External serving link | pJ per message |
| `serving_standby` | External serving link and `endpoint` pool | W per physical endpoint |

Set `target.pool` for a hardware resource inside a serving graph. A serving
link's name is graph-wide. The default mode, `supplement`, declares a disjoint
boundary. `replace` applies to the existing memory port, directional link
delay, network startup or memory standby value. The added value is the
positive difference from the existing price. For memory ports the local first
beat also has to clear the installed beat service time. The optimistic point retains the selected row and pipeline settings. The
realistic point shows any additional state, phase or conditional pipeline cost
under its physical boundary.

### Scoped assertions

Use the shared `asserted` mapping to supply a nominal value with a source
and physical scope. For example, this changes the host submission stage
of a declared host-controlled design.

```yaml
asserted:
  dispatch.host_submit_time:
    value: 70 ns
    source: Host submission budget from the design contract
    scope: design
```

The report labels the value `asserted (user)` and shows the replaced
value when the model can derive it. Dispatch sensitivity measures the
effect on the controlled schedule. The realized hardware plan also
reports the effect on its headline metrics.

| Boundary | Assertion paths |
| --- | --- |
| Host submission and completion | `dispatch.host_descriptor_build_time`, `dispatch.host_publication_time`, `dispatch.host_submit_time`, `dispatch.host_prerecord_time`, `dispatch.host_completion_visibility` |
| Host transport | `dispatch.doorbell_service`, `dispatch.command_read_service`, `dispatch.argument_read_service`, `dispatch.completion_return_service`, `dispatch.one_way_phy_latency`, `dispatch.route_delay` |
| Sequencer and static load | `dispatch.sequencer.clock_ghz`, `dispatch.sequencer.issue_latency`, `dispatch.sequencer.initiation_interval`, `dispatch.sequencer.queue_entries`, `dispatch.schedule_load_time` |
| Arrays and CTA waves | `compute.<unit>.pipeline_fill_drain_cycles`, `compute.<unit>.cta_issue_cycles`, `compute.<unit>.cta_drain_cycles` |
| First beat and controller | `memory.<tier>.latency_ns`, `memory.<tier>.write_latency_ns`, `memory.<tier>.dram_timing.timings_ns.<timing>`, `memory.<tier>.controller_pipeline` and its numeric fields |
| Installed read window | `memory.<tier>.read_window.slots`, `memory.<tier>.read_window.round_trip_s` |
| Device visibility | `handoff.visibility_s`, `execution.dependent_issue_s` |
| External serving wire | `links.<link>.propagation_s`, `links.<link>.phy_latency_s`, `links.<link>.message_service_s`, `links.<link>.completion_delay_s`, `links.<link>.energy_pj_per_bit` |
| Serving endpoints | `links.<link>.endpoints.<pool>.latency_s`, `links.<link>.endpoints.<pool>.idle_w`, `links.<link>.endpoints.<pool>.bandwidth_bytes_per_s`, `links.<link>.endpoints.<pool>.energy_pj_per_bit` |

In serving graphs, prefix a hardware assertion path with
`pools.<pool>.` or put it under the pool's `asserted` mapping. External
serving link assertions are graph-level. Flight time is bounded by
route length and the speed of light. A read-window round trip must
cover the modeled controller-to-return path. Per-message service
occupies the external wire. Propagation and completion delay affect
readiness.

## Timing, reservations and energy

Fixed-plan replay retains resident homes, tile geometry, fusion and physical
routes. Re-solving the policy can change effective clocks and event dispatch.
The plan ID and per-rank storage ledger describe what is retained. Read-window
reservations count whole transactions on their owning controller SRAM. Replay
uses captured spare capacity if the enlarged shared reservation fits. Otherwise
the original credits are reused after response capture at their owning
controller, at the resolved operating clocks. Host-side links after the
controller and staging affect delivery after the credit is released. That constraint preserves unloaded first completion and
composes with ordinary service on the shared read/write DQ resource. Credit
events show when reuse paces completion. Aggregate plans still describe a
stream at the modeled resource and path granularity. Unexposed intra-kernel
arbitration, bank/panel ordering and controller scheduling remain omissions.
If credit reuse binds a shared read/write DQ path whose command ordering is
unavailable, the affected scenario reports the reservation and unavailable
status.

Serving replay uses the same wire message model for analytical handoffs and
request simulation, with channel hold and completion delay reported separately.
Source reads, TX adapters, the wire, RX adapters and destination writes retain
their separate service and energy terms. Channel occupation uses hold in every case. Propagation and fixed PHY latency delay request readiness after the wire releases. Serialization and declared per-message hold occupy the channel.
The reported saturated rate comes from the actual bottleneck resource
interval for each case. The SLO screen uses that rate and the recomputed
request latency. Simulated SLO goodput uses its measured wall interval and
is zero when no evaluated offered load qualifies. A simulation that dispatches a batch shape absent from the
captured baseline reports the affected metrics unavailable with its stage, batch and context. The analytical result remains available. Endpoint memory
copies use their nominal path clocks. A range intervention that touches such
a copy in a clock-limited pool is unavailable until the copy operating clock
is established.

Device standby uses the occupied-step static and thermal accounting. A
replacement uses the same device rails and standby/refresh boundary.
Incremental DRAM activity already charges ACT/PRE and directional DQ energy,
including device I/O where stated, and refresh already reduces sustainable
availability. Added serving standby covers an external physical endpoint's
disjoint rails. Analytical serving counts it once over the active request
service interval. Simulation charges it once from measured wall time, with
busy and idle seconds reconciled. The baseline's existing adapter and pool
energy boundaries remain part of their separate estimates.

The console and JSON give each named case, its metrics and feasibility,
joint elapsed and energy changes, and each term's local event count and
physical charges. Local charges use the joint case's paths. Standalone
elapsed and energy changes isolate a term on the captured plan. Each
distinct joint point retimes its captured workload calls before combining
service and energy. This includes each reachable speculative branch and
its captured operating clocks. The console gives the joint and standalone
replay counts. The physical cost inventory lists event ownership and
omissions. [Physical cost inventory](ESTIMATE_RANGE_INVENTORY.md)

## Device visibility

Declare `options.handoff: {cycles, clock_ghz, source}` when the producer
has an additional hardware visibility event after its materialized
output is available. The delay joins only actual tensor dependencies.
It can be hidden by a later producer at a fan-in. The memory path
continues to own producer writes and consumer input arrival.
The separate sequencer declaration owns control command issue.
A consumer starts only after every write of its producer lands, so a
tensor that shares a tier path with other outputs is released at its
producer's completion. The kernel hand-off term reports these edges as a
conservative bound, with each path's own unloaded tail and first beat.
An edge whose producer write or consumer read has no priced path stays
unresolved under `kernel_dependencies.tensor_release_offsets`.

## Declared control protocol

Set `options.control.style` to `static_schedule`, `on_chip_sequencer`
or `host_launched`. A serving pool may override the common declaration
with `pools.<name>.control`. Fabric defaults to a resident static
schedule. A static schedule can declare `schedule_load` using the host
protocol below and `calls_per_schedule_load` to amortize it. A routed
pipeline models a queue per partition and identifies cross-partition
dispatch coordination as unresolved when dynamic control is selected. An on-chip
sequencer declares `clock_ghz`, `issue_cycles`, `initiation_cycles`,
`queue_entries` and a source. Queue entries free when the scheduled
kernel starts. A tensor dependency on the device preserves prequeueing.

The [host dispatch example](../../examples/design/host_dispatch.yaml)
gives the full schema. Each protocol, CPU, PCIe route and sequencer
has a `source` mapping with `classification` and `basis`. The CPU
accepts `standard` with a `reference`, `characterization` of the modeled
design, or `default_assumption` with a stated modeling basis and
`sensitivity_fraction` between 0 and 1. Protocol, link and sequencer
choices can also use `declaration`. Default sensitivity reruns the
command schedule with CPU and host-memory service times scaled by
`1 ± sensitivity_fraction`. The console and JSON show the change in
exposed dispatch time at the same hardware throughput.
Declare a descriptor and argument buffer, MMIO
doorbell count and size, publication fence instructions and completion
write size. Use doubleword-aligned buffers. The host builds both buffers
with a load and store per machine word. A line read and a line write
ownership access wait serially at the declared cache or DRAM latency.
Instruction groups use the declared core clock and issue width. A
publication fence finishes before the posted doorbells. In a
`pre_recorded` graph, one descriptor fetch publishes each uninterrupted
host segment and the on-chip sequencer streams its commands. Graph construction CPU time
appears as a separate pre-recording cost.

The independent full-duplex directions each use lane rate, width and
encoding to derive serialization. Packet overhead includes aligned
64-bit address request headers or the completion headers, link CRC and
PHY framing. A posted doorbell has one forward traversal. Descriptor
and argument reads each issue a DMA request and receive completion
TLPs within the outstanding-read window. The model includes declared
trace propagation at or below vacuum light speed and the declared endpoint pipeline delay. It assumes aligned
buffers, contiguous completions and error-free packet service. Retry,
background traffic, firmware service, idle gap polling and additional
flow-control packets are outside this scope. [PCI Express Base Specification 4.0, §§2.2.5–2.2.9, 2.6, 3.5 and 4.2.2.3](https://pcisig.com/specifications)

The model uses this non-Flit packet framing for generations 1 to 5, as on
a link where either device conforms to revision 5.0 or earlier. A revision
6.0 link in Flit Mode also carries flits at those lower rates; the model
does not represent that case. Both hypothetical host examples declare the
PCI Express Base Specification Revision 6.0, Version 1.0 x16 operating
point. Table 1-1 and §§4.2.3.1–4.2.3.1.1 specify 64 GT/s per lane, 1b/1b,
PAM4 at 32 GBd and mandatory Flit Mode. §4.2.3.3 Table 4-10 gives x16 byte
mapping. Tables 4-11 to 4-14 cover x8, x4, x2 and x1.
§§4.2.3.4.1–4.2.3.4.4 define the 256-byte FLIT with 236 TLP bytes, 6 data
link bytes, 8 CRC bytes and 6 FEC (ECC) bytes.
[PCI Express Base Specification Revision 6.0, Version 1.0](https://courses.cs.washington.edu/courses/cse548/26au/readings/PCI%20Express%20Base%20Specification%20Revision%206.0.pdf)

The installed supply at the serial lanes is 128 GB/s per direction
(64 Gbit/s × 16 / 8). The TLP region allows up to 118 GB/s per direction
of occupied FLIT wire time, including TLP headers. The fixed wire
service is 2 ns per full FLIT. The offered transactions determine the
occupied FLIT count. The scheduler charges each isolated read request,
doorbell and completion notification separately, and charges the FLITs
occupied by each read's contiguous completion group. It uses the 4 DW
64-bit-address memory-request and 3 DW completion Header Bases and
assumes full byte enables and successful aligned completions
(§2.2.1.2 Table 2-5 and §§2.2.5.2 and 2.2.9.2). These figures apply to an
error-free L0 burst between Ordered Sets. The scheduler assumes sufficient
flow-control credits for each scheduled burst and includes no credit stalls.
Sustained payload also depends on transaction mix, FLIT packing, Ordered
Set insertion (§4.2.3.4.5
Table 4-21), flow control and replay.

The examples choose a 100 mm channel and effective relative permittivity
of 4, giving 0.667 ns flight between the transmit and receive channel
planes via length divided by c/2. The one-way 4 ns endpoint allowance
is a hypothetical latency budget from transmit ingress to receive
availability beyond wire serialization and channel flight. Actual
endpoint processing (including FEC, CRC, deskew and elasticity),
physical channel flight, time waiting for a FLIT and completer service
require implementation evidence. Completion Timeout (§2.8) is an
error-detection threshold. The model excludes that timeout from the
completion service estimate.

A command starts when its inputs, resources and issued command are
ready. Three serial kernels taking 1 ns each and commands ready at
10, 12 and 14 ns finish at 15 ns. There is no extra unused final issue
interval. Index `host_wait_after` entries from one and count realized
commands. A host wait observes completion of the submitted prefix and
restarts the chain after the posted completion signal returns. The final
host-visible result includes one return. Commands can overlap running
kernels between these waits.

The hardware schedule, clocks, power, energy and serving SLOs are solved
before dispatch or legacy stack substitutions. The separate control
result gives first-command readiness, issue interval, chains, host busy
time and the exposed wall-time change. The same control declaration
applies to every design. Legacy unit launch fields and stack overrides
are reported separately as a software/control scenario. Explicit
controls conflict with legacy launch fields or a stack.
