# Rate-level hardware

Use `noblewoods.rates/1` to describe hardware by the rates it can deliver.
Use `noblewoods.fabric/1` to size physical devices and routes from the circuit
and attachment library. Either format can be used as `hardware` in a design,
as the top-level mapping next to `workload`, or as the hardware for a serving
pool. A file path is resolved from the configuration declaring it.

```yaml
format: noblewoods.rates/1
name: Local matrix store
limitations: [Peak service only. The thermal and software paths are unspecified.]
compute:
  - name: products
    kind: matrix
    macs_per_s: {bf16: 64GMAC/s}
    hard_rate_ceiling: true
    assertion: The implementation issues sixty-four BF16 MACs per nanosecond.
memory:
  - name: store
    technology: sram
    attachment: shared on-die SRAM port
    capacity: 64KiB
    bandwidth: 32GB/s
    stream_efficiency: 1
    shared_ceiling_bytes_per_s: 32GB/s
    assertion: One conflict-free 32-byte read or write per nanosecond.
```

This hardware can execute matrix operations and indexed reads from reachable
memory. Add a vector or scalar unit for workloads with element operations,
including any conversion after an embedding lookup. Run a complete example with
`noblewoods design examples/design/rate_attention.yaml`.

## Compute

| Fields | Interpretation |
| --- | --- |
| `kind: matrix`, `macs_per_s` | Aggregate useful MAC/s across the named unit group, per rank. A MAC corresponds to two FLOPs. Keys are input number formats such as `bf16`. The direct mapper prices compulsory operand traffic and does not infer tiles, registers, or clock cycles. |
| `kind: vector` or `scalar`, `vector_ops_per_s` | Aggregate element operations/s per rank. An FMA uses one element issue. Keys identify the operation class or the class and format, such as `add:bf16`. `flops_per_s` covers operations that state FLOPs without element classes. |
| `hard_rate_ceiling` | Set to `true` when the stated direct throughput is a hard upper bound. The physical floor can use these rates even if mapped service is slower. Omit for a nominal operating point. |
| `kind: systolic` or `tensor_core`, `shape`, `macs_per_pe_per_cycle`, `freq_ghz`, `count` | Clocked issue rates with array or MMA rounding. Systolic shapes give PE rows and columns. Tensor-core shapes give the M, N and K rounding tile used by the mapper. The issue rate is normalized by the first dimension. Match both the tile and normalization to the precision and execution group represented. Array dataflow and `fold_pipelining` define fills, stationary writes and tile service. |
| `vector_rates`, `flops_per_cycle` | Clocked vector equivalent of the direct rates, per unit instance per cycle. `rate_ceiling_ghz` gives the clock for a hard issue ceiling. |
| `executes`, `concurrent_with` | Override the arithmetic operations routed to a unit and name other unit groups that can issue independently. Multiple classes on one unit consume a shared issue budget. Class work missing from the selected vector unit routes to another unit that executes the operation kind and declares the class. A format-specific class rate has precedence over its format-independent rate within a unit. The declaration order breaks ties, and `options.unit_for` explicitly assigns an operation kind. For indexed reads, any unit with a delivery route from the placed table can be selected. An existing `gather` declaration expresses a preference among reachable units. |
| `operand_ingress_bytes_per_s` | Aggregate compulsory operand intake for the matrix unit, before internal reuse. Omission leaves a rate-only estimate conditional on unresolved delivery. |

`characterization` binds a clocked unit to an exact routed implementation
at hardware `tech: freepdk45` and capture `corner: TypTyp`. For
`implementation: gemmini`, declare the mesh `shape`, then give the capture's
`format`, `tile_rows`, `tile_columns`, `tile_latency`, `output_delay`, and
`mac_pipeline_stages` inside `characterization`. The captured meshes use
weight-stationary dataflow with INT8-to-INT32 or BF16-to-FP32 accumulation.
Operand intake remains an input to the delivery model. For
`implementation: fpnew`, give `vector_lanes`, `vector_dividers`,
`vector_pipeline_registers`, and `vector_arithmetic` inside `characterization`.
Vector operations need a measured instruction class at the operation's
precision, a supported typed conversion, or a recipe composed of measured
instructions. A routed bank must support the complete operation. Explicit
implementation overrides must agree with the routed bank's lowering.

Set `freq_ghz` within the selected capture's routed timing limit. The
characterization supplies dynamic energy above clocked idle, plus clocked
idle energy and leakage for the declared installed instance count. These
component baselines conflict with aggregate `package.static_power_w`. The
bound values and capture identities appear in hardware input evidence. The
captures describe these routed implementations at the characterized corner.
Other designs require their own implementation-specific evidence.

The A100 PCIe profile uses an 8 × 4 × 8 per-core, per-clock rounding tile for the
FP16 and BF16 model. The precision and per-core normalization are part of that
profile’s modeling contract. H200 SXM models each of its 528 Tensor Cores the
same way, with the same 8 × 4 × 8 per-core tile and a per-core issue rate. NVIDIA
does not publish Hopper's per-clock tile, so the H200 tile is an assumption that
reuses the A100 convention, as the H100 SXM5 preset does. Both profiles group 4
units per SM in `work_group`. RTX 3070 uses the 16 × 8 × 16 warp-MMA tile shape
with its own issue normalization.

A tensor-core work-group tile wave pays one array edge of m + n + k − 2 cycles of
the unit shape, 18 cycles on the 8 × 4 × 8 tile. This is an assumed systolic
fill/drain of the unit shape (no published tensor-core pipeline depth). NVIDIA
does not document Tensor Cores as systolic arrays. The record and the console
label the edge with this basis. Set `pipeline_fill_drain_cycles` to replace it
with an asserted, sourced depth.

Rates accept SI numbers or strings such as `64GMAC/s`, `16Gop/s` or
`1TFLOP/s`. Fields such as `freq_ghz`, `latency_ns`, `area_mm2` and
`energy_pj_per_mac` state their units in their names. A direct rate carries
no frequency model. Modeled clock reduction requires a clocked unit.

## Memory and links

Order memory tiers nearest first. Use `capacity` in bytes or units such as
`64MiB`, and `bandwidth` in bytes/s or units such as `32GB/s`. Capacity
and bandwidth are per rank by default. For `scope: per_unit`, give
`owner` as the compute unit name and declare per-instance rates and bytes.
For `scope: per_package`, give `meta.chips_per_package`. `technology`
names the storage technology, `attachment` describes the physical boundary,
and `location` assigns heat to an on-die, stacked, package or off-package
region.

- Use `stream_efficiency` to state effective streaming payload as a fraction
  of `bandwidth`. If measured read and write ceilings differ, use
  `stream_efficiency_read` and `stream_efficiency_write` together. Use
  `access_granularity_bytes` and `random_access_efficiency` for gathers without
  command timing. Gather table traffic is charged at the table's placed tier
  using its read granularity and random service. Index tensors use their own
  placement and streaming traffic. With granularity-only service, staging
  charges the serviced granules. With DRAM command timing, DQ burst traffic
  and the payload staged by the controller are accounted separately. Declared
  staging, delivery paths and consumer intake can independently limit service.
  For a non-DRAM installation with a known indexed scheduler, give a sourced
  `indexed_read_issue_ns` instead of a random-access fraction. This field
  describes a `per_chip` tier-wide scheduler that issues one
  `access_granularity_bytes` transaction per interval. Distributed schedulers
  require a mapping from requests to owners and their delivery routes.
  Use a packed table aligned to the granule whose
  rows occupy whole granules or tile one granule. Row addresses are required
  when the number of touched granules varies with the selected row.
  The legacy `random_row_max_bytes` cutoff is incompatible with this schedule.
  A generated OpenRAM fabric tier can declare `indexed_read_schedule: serial`
  to issue one word per rated SRAM cycle across the tier. The characterized
  macro minimum period bounds the selected design clock. The H-tree model
  accounts for propagation separately. Delay, access energy, idle power, attachment
  service and consumer intake each retain their own input requirements.
  Tiers with page-activation energy use their corresponding page access model.
  Detailed console and JSON output show the transaction count, issue interval,
  installed supply and charged service. The issue interval participates in
  sourced sensitivity analysis.
  When an indexed read and a contraction share a fused kernel and compute unit,
  both contribute to that unit's intake demand and service time. Analytical
  contraction folds keep their array service separate from this intake. Quantized
  embedding and PLE lookups materialize rows in the table format when a format
  change is needed. The following conversion has its own execution route and
  reports missing vector rates at the conversion operation.
  Missing random-read characterization leaves completion unknown. A measured
  sustained rate can be entered as `bandwidth` with a stated streaming fraction
  of 1 for the measured access mix.
- Give `data_io_bits`, `device_io_bits` and `lane_rate_gbps` together to enable
  DRAM command timing. The first is the aggregate DQ width at the listed
  rate-level boundary. The second is the width of one modeled instance in
  the selected DRAM organization. That instance can contain several channels
  or pseudochannels. The instance count is their width ratio.
  `bandwidth` must match DQ width times pin rate. The command model computes
  effective payload from rated DQ. Give `dram_timing_overrides` and
  `initial_row_state` when known. `dram_timing_overrides.device_record` selects
  the recorded timing table of the identified device for the tier's technology
  (`hbm2e`, `hbm3e` or `gddr6`) in place of the standard modes and stated
  budgets; the A100, H200 and RTX 3070 profiles select the tables of the
  devices they model. Use `device_capacity` for physical bytes per
  stack when the rated tier's usable capacity excludes installed storage.
  The device burst comes from the command
  profile. `access_granularity_bytes` describes the logical access at the
  stated memory boundary. The RTX 3070 declaration models eight x32
  components with two x16 channels per component and uses 32-byte GPU
  sectors at the workload boundary.
- `link` names an additional serial hop or an ordered list of hops from the
  tier toward compute. State the payload ceiling via `lanes`,
  `lane_rate_gbps` and `wires_per_bit`. State `shared_directions: true`
  where reads and writes consume the same physical channel. Independent
  directions overlap and charge the larger direction. If a measured
  rate already includes the PHY and controller, describe that boundary in
  `attachment` and state any remaining limits in `limitations`.
  For a timed DRAM route with the shared controller derivation, list the
  reverse route in `request_path`. The first data hop is the device attachment,
  including its separate command path and PHY endpoint budget. `latency_ns`
  states endpoint plus propagation delay. `request_latency_ns` and
  `write_latency_ns` can give distinct budgets. The controller derives device
  command framing and read-capture alignment. The upstream hops also carry
  the modeled host-side request descriptors.
  A packet-switched hop states its framing with `packet_header_bytes` and,
  where packets have a largest payload, `max_packet_payload_bytes`. Every
  packet on that hop then carries one header: read requests are header-only
  packets, and write and read response packets send the header ahead of the
  data. Each contiguous transfer is split into packets of at most the largest
  payload. Energy, link time, load-to-use and the physical floor count the
  same header bytes, so the hop needs no separate header delay.
  Set `path_complete: true` when the declared direct delivery boundary and
  serial hops cover the full path to the matrix intake.
- A farther tier needs `staged_through` naming nearer tiers, or `[]` for
  direct service. Reserve shared capacity in `staging_buffer_bytes` for
  each listed staging hop, keyed by the receiving tier. Stages are ordered from
  the backing tier toward compute. A staging tier’s serial path is the suffix
  from that tier to compute. Give the complete path or a separate upstream
  segment with no repeated hops. A staging copy consumes a read and a write on
  the array port, while each payload crosses a serial hop once. `meta.residency.allowed_classes` restricts
  placement. `meta.residency.scratch: tiled_sram` prices fused scratch
  against an on-die SRAM using the declared matrix shapes. `fusion.patterns`
  and `fusion.overlap` describe eligible fusions and their overlap policy.
  For a contiguous analytical QK–softmax–PV group,
  `fusion.analytical_attention: true` includes a query-row dependency bound
  alongside the whole-kernel service. The tile uses one KV cohort's declared
  K or V extent and one row of query, score, probability and output traffic.
  It starts arithmetic after operand first beats and releases output only
  after input service and arithmetic. Each member starts after the preceding
  writes commit. A terminal release bound uses the full kernel's busiest
  compute-unit issue time and the final output's path. The tile shares the
  original traffic and capacity ledgers.
- `system.chips` is the installed rank count. For collectives declare
  `system.interconnect` with topology, per-link per-direction
  `link_bandwidth`, `links_per_chip` and `latency_us`, or refer to a named
  link for its physical coefficients. The workload declares active ranks.
  Package totals use the declared rank count divided by `meta.chips_per_package`
  when multiple chips share a package. Mesh pipeline parallelism requires the physical chip endpoints and
  forwarding paths of a fabric installation.

DRAM energy models can distinguish payload, actual DQ bits, read and write
coefficients and per-page activations. On a tier with an explicit link,
`io_included` states the device-side energy boundary. `drives_link: true`
means memory read energy already includes part of the first hop. Give that
hop's `read_host_share` to charge only the remaining receiver share on reads.
Writes use the full host-driven link. Subsequent hops charge independently.

The rate profiles use explicitly placed and staged memory tiers. The GPU
profiles stage global transfers through an ordinary L2 SRAM
tier. A transfer pays for a fill and a drain on that tier, and its backing
traffic still reaches DRAM. The A100 profile has a published L2 read ceiling.
The A100 and RTX 3070 profiles declare a separate asserted CUDA host
submission interval for one asynchronous driver call. H200 SXM uses the
device-only boundary. PCIe command transfer and work distribution need
their own inputs.

The [H200 SXM example](../examples/design/rate_h200_attention.yaml) uses the
published 141 GB usable capacity and 4.8 TB/s HBM3e pin ceiling. The A100 PCIe
80 GB and H200 SXM declarations show the array, controller and endpoint
service budgets separately, with sources and sensitivity for the declared
timing defaults. Their shared L2 budgets provide two array visits per byte at
the advertised HBM rate. Their modeled distribution routes price payload and
request traffic. Controller and array timing use conditional circuit and
protocol models. L2 hits and native SM register delivery remain outside
these profiles. Memory completion describes coverage of the declared
timing path, and training reports the proxy-based evidence as exploratory.

## Evidence and absent inputs

Each stated number inherits the nearest block's `source` or `assertion`.
Use an HTTP(S) URL or a mapping with the document and its table, page
or section.
For a local document, use `source: {document: ./document.pdf, location: Table 2}`.
Use `assertion` for an authored value with a short reason. Use
`assumptions` to identify a block field or nested field whose value is an
assertion, and `evidence` for explicit field attribution. An evidence
entry takes `kind: published` with `source`, `kind: asserted` with
`reason`, or `kind: derived` with `source` and an `inputs` list.
Any evidence entry can also state its `scope`. A hypothetical default uses
`kind: default_assumption` with a `basis` and a `source_class` of
`standard_range`, `local_characterization` or `design_budget`. Results
report a ±50% perturbation of used default assumptions.

List limitations even for a fully specified source. `extends` and mapping
patches require evidence for each edited value. Dotted overrides are
reported as perturbations and the hardware is compiled again.

Unstated energy or idle power makes the affected total unavailable. An
explicit zero is a priced contribution and requires evidence. The evaluator
names missing inputs and reports available nominal service. A board rating
is descriptive. `package.power_limit_w` requests a modeled power constraint
and requires full board power coverage for a limit decision.
`package.static_power_w` represents the installed idle boundary and is
used in place of individual component leakage. Thermal decisions depend
on coverage at the selected thermal boundary. Where package idle includes
off-die components, give `package.static_on_die_fraction` for die power.
A temperature-dependent idle rail requires `package.die_temp_c` or a resolved
junction temperature before it can support energy and power-limit decisions.

A supplied `package.installed_cost: {usd: ..., source: ..., scope: ...}`
covers the complete declared installation, once per serving replica.
The fabric cost model uses installed die, memory and assembly inventory.
When a required package or price is unavailable, the result identifies the
missing input and omits the total. `--inspect` reports field attribution,
physical paths and cost scope. `--catalog` lists available technology and
rate presets. Legacy bare presets remain readable with their stated
coverage. Published-only presets can require more rates for an exercised
path.

## Compose rates with physical hardware

Use a fabric installation whenever memory or links need characterized
geometry. Its `dies` declare the host outline and process. Compute block
area occupies part of that outline. SRAM, controller wires and attached
devices consume their respective placement, shoreline, overlap and
keep-out budgets.

- Replace `logic.profile` and its profile options with `logic.compute`
  to install named rate units. Give the occupied `area_mm2` of each group.
  A single clocked matrix group supplies the aggregate
  `operand_ingress_bytes_per_s` and the controller clock. Other rate
  units share that clock. The characterized host and controller use
  FreePDK45. The catalog then installs the selected SRAM, HBM, stacked
  DRAM and attachments, subject to physical compatibility.
- To use rated memory with characterized compute, put a `rates` mapping
  under a fabric tier. The enclosing tier declares `technology`,
  `attachment`, `host` and `instances`. In `rates` give capacity,
  bandwidth and occupied area per physical instance. An attached DRAM
  needs its DQ organization, pin rate and I/O energy boundary. The
  attachment and controller are separate charged legs. The controller
  needs a stated delay and granule to size the read window in local SRAM.
  Rated wafer-local SRAM also needs the physical tier's `regions` count
  for the full reticle grid. Give the full-grid capacity, area and port
  rate in `rates` so installed totals follow the active reticles.
- The charged route includes eligible device ports, added attachment
  and controller links, any staging read/write service, and the
  matrix intake. The characterized route must fit the host die and
  process. A different clock domain needs a modeled crossing and an
  independent physical delivery contract. A package cannot combine
  lateral HBM and a separate direct-bonded DRAM device in the reference
  library.

The GPU hardware profiles are rate-format declarations. A
`noblewoods.timing/1` file needs migration. Move
`meta.timing.sources` and `meta.timing.limitations` to the top level,
each `meta.timing.memory_paths` entry into its named memory record,
and `meta.timing.board_power_rating_w` into `package`. Use
`meta.residency.scratch: tiled_sram` for tiled SRAM scratch.


### Result field migration

| Field | Where to read the result |
| --- | --- |
| `timing_validation` | Read the hardware description for each pool at `hardware.pools.<pool>.fabric`. |
| `hardware.pools.<pool>.fabric.classification` with value `timing_validation` | Read `results.metrics_scope` and `stages[].constraints.metric_coverage` to identify the reported scope and missing inputs. |
| `detail.<stage>.metrics_scope` | Read the request scope at `results.metrics_scope`. Use `detail.<stage>.metric_coverage` for individual metrics. |
| `detail.<stage>.provenance.hardware_sources.system` | Read the scenario evidence from `hardware.pools.<pool>.fabric.input_evidence.fields["system.chips"]`. |

Reports represent zero incremental energy at a tier with no exercised
traffic. Missing idle power for an installed component still affects the
covered request boundary. A transfer with zero calls contributes zero
seconds and zero joules per request.

### Constraint and route results

`board_power_constraint` and `thermal_constraint` identify declared
limits whose input coverage is insufficient to check them. Serving and
routed pipeline results list the affected stages in
`results.unchecked_constraints`. The displayed timing then applies at
the stated nominal service ceilings. Clock-independent compute can
satisfy a cap at nominal service when the prices are known. A required
clock reduction needs a clocked compute model.

A tier with `scope: per_unit` and an `owner` serves that named
unit's instances. To share memory among independent consumers, declare
a shared tier with its aggregate port budget. An incomplete delivery
path can establish physical floors at individual known resources.
Its end-to-end effective weight rate and binding resource are
unavailable.

A fabric network or serving link can set `price_energy: false` to use
its characterized geometry and service without adopting its energy
coefficient. The capacity and timing checks still apply. Used links
with missing prices make the dependent energy unavailable. In a
serving graph, each attached logic die has its own clocked endpoint
adapter and placement budget.

## Scoped assertions

Use `asserted` at the design or hardware level to supply a physical constant
at a named field. All hardware declarations accept the same paths. The field
path identifies the computed quantity and the scope identifies its declared
unit, tier, link, pool or design.

```yaml
asserted:
  compute.products.launch_overhead_us:
    value: 2us
    source: Host scheduling contract, dispatch interval for one command queue.
    scope: compute.products
```

The assertion takes effect before service, energy and constraint decisions.
The console and JSON show the supplied value, source and scope as
`asserted (user)`. When the compiler has a derived value, the report includes
it and compares the headline metrics to a replay with that value. Numeric
fields also support local sensitivity. Use the field's stated unit or a
supported unit spelling such as `2us`, `0.5GHz` or `32GB/s`.

For a serving graph, put the map in a pool or prefix its fields with
`pools.<pool>.` at the top level. Each pool resolves its own installed fields.
