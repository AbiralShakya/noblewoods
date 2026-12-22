# Example designs

Run a complete system and workload with `vlsr design examples/design/hbm_decode.yaml` from the source checkout. Copy the YAML beside the original or update its relative model path when moving it. The SRAM mesh uses a pinned Hub model or its cached configuration.

Three examples state `thermal.model: hotspot` and stop without a HotSpot installation: `fullstack_reference.yaml`,
`hbm_transient.yaml` and `power_delivery.yaml`. `hbm_mapping_decode.yaml` pins a loop plan that only the AccelForge
mapper can execute, so it needs the `mapping` extra. `vlsr doctor` shows whether each is installed.

| Example | Physical decision | Model input |
| --- | --- | --- |
| `power_delivery.yaml` | Place on-die grid losses in the thermal map and size decap from a package-loop inductance assertion. | Local operation table |
| `hbm_temperature_refresh.yaml` | Price HBM refresh service and energy from solved junction temperatures and declared TEMP bands. | Local operation table |
| `hbm_transient.yaml` | Time-resolved package temperatures and copper route pricing from the placed operation schedule. | Local operation table |
| `fullstack_reference.yaml` | Four bonded-carrier HBM modules with layer visits, placed KV shards, tagged and staged memory, independent clocks, and steady junction checks. | Local synthetic decoder |
| `hbm_decode.yaml` | Logic die connected to lateral HBM through a silicon interposer. | Local model configuration |
| `hbm_decode_llama3b.yaml` | Llama 3.2 3B decode with four-way tensor parallelism on the lateral HBM reference hardware. | Pinned Hub `unsloth/Llama-3.2-3B`, revision `d4446454d87d51aa42e1fb174f25acc5f8762331`, or its cache |
| `hbm_decode_marginal.yaml` | Lateral HBM decode at fixed clocks for marginal resource prices, with thermal feasibility unverified. | Local model configuration |
| `aws_trainium2_decode.yaml` | Llama 3.2 1B decode on the AWS Trainium2 Tensor Engine with explicit BF16 weights, activations, KV cache, and compute. | Local model configuration |
| `intel_gaudi3_decode.yaml` | Llama 3.2 1B decode on the Intel Gaudi 3 Matrix Multiplication Engine with explicit BF16 weights, activations, KV cache, and compute. | Local model configuration |
| `fabric_speculative_decode.yaml` | Llama 3.2 1B decode across the two HBM-backed ranks of the speculative fabric. | Local model configuration |
| `tenstorrent_wormhole_n150_decode.yaml` | Llama 3.2 1B decode on a single Wormhole ASIC with board-mounted GDDR6. | Local model configuration |
| `direct_dram_decode.yaml` | DRAM directly bonded to a logic die with independent local SRAM. | Local model configuration |
| `carrier_hbm_decode.yaml` | HBM and allocated SRAM on an active bonded I/O carrier. | Local model configuration |
| `causal_attention.yaml` | Causal attention with keys and values in HBM. | Local operation table |
| `clock_domains.yaml` | Separate matrix, vector and SRAM clocks and their physical handoffs. | Local operation table |
| `host_dispatch.yaml` | Declared CPU, PCIe protocol and sequencer for host submission. | Local operation table |
| `optical/scaleup_decode.yaml` | Two accelerator packages joined by a 100 m IEEE 400GBASE-DR4 link. | [Optical Ethernet derivation](../../docs/ETHERNET.md) |
| `package_scaleup_decode.yaml` | Logic ranks communicate through both intra-package and inter-package links. | Local model configuration |
| `lpddr_prefill.yaml` | Board LPDDR sizing and prefill scheduling. | Local model configuration |
| `bf16_mesh64.yaml` | Four banks of 64×64 BF16 meshes using post-layout simulated energies of a separately implemented mesh of the same geometry. | Local model configuration |
| `staged_hbm_decode.yaml` | An explicit, reserved bank-local SRAM staging buffer for the HBM path. | Local model configuration |
| `sram_mesh_decode.yaml` | Stage and tensor partitions mapped to separate SRAM ranks of a routed mesh. | Pinned Hub `JackFram/llama-68m`, revision `9de84537b6aa98de634ad0fbb1608e9d6a019355`, or its cache |
| `wafer_decode.yaml` | Exploratory SRAM wafer layout with physically charged wire paths between region banks and the collective gateway. | Local model configuration |
| `vector_bank.yaml` | One measured arithmetic lane and one divide/square-root port per bank on the 16-token attention workload. | Local operation table |
| `hbm_floorplan_decode.yaml` | HBM stacks on opposite edges of an explicit interposer placement. | Local model configuration |
| `hbm_poor_floorplan_decode.yaml` | HBM stacks share the same edge in an explicit placement. | Local model configuration |
| `hbm_floorplan_fast_bus_decode.yaml` | Opposite-edge HBM placement with a faster on-die bus. | Local model configuration |
| `hbm_poor_floorplan_fast_bus_decode.yaml` | Same-edge HBM placement with a faster on-die bus. | Local model configuration |
| `marginal_switch.yaml` | Sweep SRAM service across a hand-computable bottleneck switch. | Local operation table |
| `rate_a100_attention.yaml` | A100 PCIe 80 GB memory path and analytical query-row dependencies. | Local operation table |
| `rate_cerebras_wse3_attention.yaml` | Cerebras WSE-3 rate preset with query, key and value tensors in local SRAM. | Local FP16 operation table |
| `rate_groq_tsp_attention.yaml` | Groq TSP rate preset with query, key and value tensors in local SRAM. | Local FP16 operation table |
| `rate_h200_attention.yaml` | H200 SXM memory path and analytical query-row dependencies. | Local operation table |
| `rate_attention.yaml` | Asserted matrix and vector rates with a shared SRAM port. | Local operation table |
| `rate_mixed_attention.yaml` | Declared clocked compute installed with characterized banked SRAM. | Local operation table |
| `lpddr_controller.yaml` | LPDDR5 command phases and controller service with all-bank refresh. | Local model configuration |
| `transformer_training.yaml` | Serial dense training on a named HBM accelerator pool with two microbatches and one AdamW update. | Local model configuration |
| `layer_pipeline_decode.yaml` | Two layer stages and two microbatches across a package network. | Local model configuration |
| `package_network.yaml` | Compare flat and hierarchical collectives across three network levels. | Local operation table |
| `leaf_spine_network.yaml` | Route collectives through a scaled two-tier compute fabric. | Local operation table |
| `network_pair_legacy.yaml` | Replay a two-rank reduction on the legacy wire model. | Local operation table |
| `network_pair_named.yaml` | Replay the two-rank reduction with named endpoints and workspace. | Local operation table |
| `on_die_tagged_cache.yaml` | Evaluate read and write traffic through a rank-local tagged SRAM cache. | Local operation table |
| `hbm_mapping_decode.yaml` | Pin a projection panel to a physical array. | Local model configuration |
| `hbm_striping.yaml` | Stripe a copy source across addressed HBM pseudochannels. | Local operation table |
| `sram_striping.yaml` | Stripe a copy operand across local SRAM regions. | Local operation table |
| `qwen3_8b_decode.yaml` | Dense grouped-query decoder decode on the HBM reference hardware. | Local `config.json` from the pinned `Qwen/Qwen3-8B` checkpoint |
| `qwen3_8b_prefill.yaml` | Dense grouped-query decoder prefill on the HBM reference hardware. | Local `config.json` from the pinned `Qwen/Qwen3-8B` checkpoint |
| `qwen4_35b_a3b_decode.yaml` | Hybrid Gated DeltaNet and sparse attention MoE with hyper-connections decode on the HBM reference hardware. | Local `config.json` from the pinned `Qwen/Qwen4-35B-A3B` checkpoint |
| `qwen4_35b_a3b_prefill.yaml` | Hybrid Gated DeltaNet and sparse attention MoE with hyper-connections prefill on the HBM reference hardware. | Local `config.json` from the pinned `Qwen/Qwen4-35B-A3B` checkpoint |
| `inkling_2_mini_decode.yaml` | Looped MoE (layers 6-17 run three passes with shared weights) decode on the HBM reference hardware. | Local `config.json` from the pinned `thinkingmachines/Inkling-2-Mini` checkpoint |
| `inkling_2_mini_prefill.yaml` | Looped MoE (layers 6-17 run three passes with shared weights) prefill on the HBM reference hardware. | Local `config.json` from the pinned `thinkingmachines/Inkling-2-Mini` checkpoint |
| `packaging/interposer_25d.yaml` | Logic die with four HBM4 stacks beside it on a silicon interposer, links derived from circuits. | Qwen4-35B-A3B configuration |
| `packaging/hybrid_bond_3d.yaml` | The same design with a 64 MiB SRAM die hybrid-bonded on the logic die. | Qwen4-35B-A3B configuration |
| `packaging/microbump_3d.yaml` | The same HBM4 stacks microbump-bonded directly on the logic die. | Qwen4-35B-A3B configuration |
| `packaging/chiplets_4x.yaml` | The logic die split into four chiplets joined by UCIe-class die-to-die links. | Qwen4-35B-A3B configuration |

The six model examples use checked-in checkpoint configurations and run offline.
The accompanying `_source.json` records the Hub repository, commit, and file
hashes, which the loader checks. The Inkling example also reads
`hf_quant_config.json` from the same directory. The console's `Model source`
line and JSON `workload.model_source` report the repository, commit, and
configuration hash.

For Inkling, the `Loop` line and `workload.loop` report the core weights
stored once per rank and the bytes read per step by memory level. The core
exceeds on-die SRAM capacity, so each pass reads it from HBM. The Qwen4 prefill
example sets `build: {gdn_chunk_size: 64}`, the chunk length of the reference
chunked gated-delta kernel.

The HBM, direct DRAM, carrier, package scale-up and staged HBM decode examples use Llama 3.2 1B, batch 1, a 4096-token context and tensor parallelism of four. Compare `hbm_decode.yaml` and `staged_hbm_decode.yaml` to see the effect of reserving and using staging SRAM. The direct DRAM design changes capacity, attachment and energy parameters together. The exploratory wafer example uses Llama 3.1 8B at a 4096-token context. It illustrates SRAM residency and routed service in a 45 nm design. Hardware performance comparisons require a compiled placement and characterized router. Use `--inspect` to check the physical budgets and `--json-out` to save the evaluated paths and denominators. Use `--memory-table` for each memory tier's capacity, delivered bandwidth, energy per bit, load-to-use latency, die and sources ([method](../../docs/backends/MEMORY_TABLES.md), [reference tables](../../docs/derivations/memory_tables.md)).

These examples use causal memory timing. The console reports whether the
completion paths are complete and names any controller, request route or
memory-port timings still needed. Add `--detail` with `--json-out` for each
operation's first and last beat bounds. [Memory path completion](../../docs/backends/MEMORY_COMPLETION.md)

The design command searches native tile plans for supported contractions and
reports them beside the analytical floor. The `causal_attention.yaml` example
runs a single 16-token attention head on the HBM reference hardware with keys
and values placed in HBM. Its operation table declares the key reduction,
zero-offset causal mask and tensor formats. Run
`vlsr design examples/design/causal_attention.yaml --detail`. See
[AccelForge plans](../../docs/backends/ACCELFORGE.md).

The WSE-3 and Groq TSP examples use a single 16-token causal attention head
with FP16 matrix operations and an FP32 softmax. The operation table starts
with query, key and value tensors and fits in each preset's local SRAM.
The CLI reports incomplete memory timing where the rate preset lacks
characterized completion paths.

Run the installed CLI from the source checkout.

```bash
vlsr design examples/design/rate_cerebras_wse3_attention.yaml --detail --json-out wse3-attention.json
vlsr design examples/design/rate_groq_tsp_attention.yaml --detail --json-out groq-attention.json
```

The attention workload starts after input embedding. Substituting Groq TSP
into the single-rank HBM decoder example still fails capacity sizing because
its embedding table exceeds the SRAM left after other tensor allocations.

Run `vlsr design examples/design/vector_bank.yaml --inspect` for the qualified clock, placed area, and per-instruction initiation intervals, latencies and energies of the configured bank. The catalog lists each measured lane, divider and pipeline combination. [Vector bank characterization](../../docs/backends/VECTOR.md)

To compare a design with and without split-KV attention, copy it and add
`options: {mapper_options: {attention_split: disabled}}`. Both runs then use
the same hardware, workload and evaluator.

Run `vlsr design examples/design/transformer_training.yaml --offline` for a training step.
The model is a local dense grouped-query decoder. The batch counts sequences across all ranks,
and context is the number of tokens in each sequence. Every position has a supplied target.
The results report device step time, phase kernel service and the processed-token denominator.
See the [training schedule and accounting reference](../../docs/design/TRAINING.md).

The hardware references choose the compact physical pipeline. To replay the paired buffered implementation, set `hardware: {extends: fabric_hbm, timing_pipeline: buffered}` in the same design and retain its workload. The timing report identifies hardware stages that still lack characterization. [Memory path timing](../../docs/backends/MEMORY_COMPLETION.md)

The rate examples use the same fixed attention table. They exercise
different paths and are small service calculations for that table.
See the [rate hardware reference](../../docs/RATE_HARDWARE.md) for
units, evidence, availability and composition rules.

[hbm_floorplan_decode.yaml](hbm_floorplan_decode.yaml) places the HBM reference's
arrays, SRAM regions, PHYs and stack outlines explicitly. Use `--inspect` to
show the compiled distances and `--floorplan-svg FILE` to draw the accepted
placement. The [floorplan reference](../../docs/design/FLOORPLAN.md) documents
the schema, route assumptions and LEF/DEF import command.

[hbm_poor_floorplan_decode.yaml](hbm_poor_floorplan_decode.yaml) moves both stacks
to the same edge. The [opposite-edge fast-bus example](hbm_floorplan_fast_bus_decode.yaml)
and [same-edge fast-bus example](hbm_poor_floorplan_fast_bus_decode.yaml) reuse
these placements with M7 and M8 at 0.55 GHz.
## Energy boundary of the kernel and wafer examples

The energy of a call covers every installed package. The HBM reference
hardware installs four packages with one rank each (`system.packages: 4`,
`chips_per_package: 1`). A kernel example runs on one rank. The other three
packages stay powered and draw standby power, made up of leakage at their
solved temperature, controller standby and idle clocks. The system energy
of one call is

    E_call = (P_active + idle_packages × P_idle) × t_call

where t_call is the modeled call time. For `causal_attention.yaml` the
active rank draws P_active = 47.10 W. Each idle package draws
P_idle = 47.63 W, of which 27.92 W is the clock of its idle array banks, and
t_call = 15.34 µs. That gives
E_call = 190.0 W × 15.34 µs = 2.915 mJ, or 182.2 µJ for each of the 16 tokens.
Both terms scale with t_call, so tokens/J does not depend on the call
length. It is the rate divided by the installed power:
1.043e6 tokens/s / 190.0 W = 5,489 tokens/J. Of that, the idle packages
contribute 142.9 W, or 75% of the energy. These values are from a run with
HotSpot and AccelForge. The striping and host dispatch
examples use the same boundary, and so does `marginal_switch.yaml`, where
each idle package draws 47.16 W. Serving uses the same rule: unoccupied
installed ranks draw static power over the measurement window
([serving economics](../../docs/SERVING_ECONOMICS.md)). The JSON field
`thermal_detail.package_occupancy` lists the active and idle packages with
their watts. `thermal_detail.energy_balance` reconciles the installed
energy (`installed_idle_j`, `report_j_installed`). The console power is per
active rank. With `options: {exclude_terms: [thermal]}`, no package
temperature is solved and the energy covers the active ranks only.

The stitched SRAM wafer charges leakage at an upper bound. Each temperature
dependent leakage term is held at the largest value of its characterized
response over 25–85 °C: the OpenRAM FreePDK45 SRAM response, which is
2.017 times its value at the 50 °C compiled reference, and the Nangate45 logic
response, which is 2.176 times its value at 25 °C
([HotSpot leakage inputs](../../docs/backends/HOTSPOT.md)). The reticle
heat balance and the energy ledger use the same bound. Per rank, SRAM
leakage is 407.4 W, matrix and vector logic 137.7 W, and local SRAM 4.2 W.
With 441.4 W of clock, crossing and stitch standby, static power is 990.7 W
of the 996.2 W rank power. At the
58.98 tokens/s decode rate, the four ranks give 0.01480 tokens/J. The
solved junction bound sits 11.4 °C below its limit, so the
characterized range covers the operating point. A temperature at the solved
junction instead of the range maximum would lower the leakage by at most the
curve's change between that junction and 85 °C.

# Multi-level package network

`package_network.yaml` uses three package-network levels and evaluates a fixed collective operation table. `leaf_spine_network.yaml` describes a scaled two-tier compute fabric. Both exercise collective scheduling over hypothetical copper budgets. Channel closure requires a PHY and channel specification. `network_pair_legacy.yaml` and `network_pair_named.yaml` use a synthetic 8 Gb/s service to show the two-rank migration and its accounting boundary. [Package network declarations](../../docs/PACKAGE_NETWORKS.md)

[layer_pipeline_decode.yaml](layer_pipeline_decode.yaml) splits the model
between two named stages and runs two microbatches through the package network.
The [layer pipeline guide](../../docs/design/LAYER_PIPELINE.md) describes rank
ownership, forward and training schedules, and the per-stage ledgers.

[Conditional estimate ranges](../../docs/backends/ESTIMATE_RANGES.md) explains the hardware timing cases and their event counts.

`hbm_mapping_decode.yaml` pins one projection to a physical array and fixes
its panel tiling and loop order. `sram_striping.yaml` assigns a copy operand
by byte interval across three SRAM regions. Both show the selected mapping
in the console and JSON output.

`hbm_striping.yaml` places the copy source in HBM. Successive 64-byte
stripes, including the final 32-byte stripe, go to pseudochannels 1, 2 and 3.
The fourth target remains unused. To address whole channels, use
`channels: [1, 0]`. The stripe order then expands each channel into its
pseudochannels in ascending order. The evaluator checks capacity per
pseudochannel and charges all addressed transfers through the DRAM service
and shared channel command model.

The design command defaults to `options.mapper_options.coverage: contractions`.
Use `coverage: all` for an expanded mapping comparison. The detailed
report records the path used for each operation, including reasons when the
operation needs the analytical path.

Run `vlsr design examples/design/clock_domains.yaml` for a local SRAM attention workload with separate matrix, vector and storage clock domains. The [clock-domain reference](../../docs/backends/CLOCK_DOMAINS.md) describes the clock and handoff declarations.

## Marginal value on a reference design

Run `vlsr design examples/design/hbm_decode.yaml --marginal` to rank
resources for the Llama 3.2 1B decode workload and find the first change in
binding service. [HBM decode results](../../docs/REFERENCE.md#marginal-value-on-hbm-decode)

## A hand-checkable memory service switch

Run the fixed-plan report and the physical port sweep from the source checkout.

```sh
vlsr design examples/design/marginal_switch.yaml --marginal --json-out marginal.json
vlsr sweep examples/sweeps/marginal_switch.yaml
```

The operation table has 524,288 FP32 element adds and three 2 MiB SRAM
streams. This roofline example declares one shared clock (`clock_domains: {mode: shared}`) and disables causal
beat timing. The step
takes the larger of the characterized vector time and the SRAM service
time. One active port per region gives 32 GB/s and about 5,086 tokens/s.
Each additional GB/s of SRAM service buys about 159 tokens/s until the
selected vector configuration becomes the limiting resource. The port
sweep crosses that limit and shows the zero marginal gain from additional
SRAM service. [Marginal resource value](../../docs/backends/MARGINAL_VALUE.md)

See the [bonded-carrier HBM serving reference](FULLSTACK_REFERENCE.md) for a walkthrough of the combined physical and serving ledgers.

[HBM temperature-compensated refresh](hbm_temperature_refresh.yaml) exercises
refresh bandwidth and energy at the solved package temperature. The trip
points are hypothetical. [DRAM temperature model](../../docs/DRAM_TEMPERATURE.md).

## Packaging comparison

The [catalog HBM4 proxy study](../../docs/design/PACKAGING_SYNTHESIS.md) uses the four designs in
[`packaging_synthesis/`](packaging_synthesis), with 36 GiB per stack and its own DRAM timing and energy scope.
The [per-model study](../../docs/SYNTHESIS.md) uses those same configurations.

The four `packaging/` designs share a compute profile, SRAM macro family and hypothetical HBM4 inventory.
The hybrid arm adds a bonded SRAM die, and the four-chiplet arm uses tensor parallelism. Each file declares
trial attachment geometry and circuit inputs. From an installed VLSR package, run
`python -m vlsr.packaging_compare --decode-batch 1 --decode-batch 16 --prefill-context 1024`
to compute nominal throughput for all four at the study workload points. The trial stacks lack
DRAM core and standby energy characterization, so the comparison withholds system energy and
thermal qualification. The [packaging study](../../docs/design/PACKAGING.md) describes the designs.

### Bonded DRAM read-window sizing

The bonded DRAM example reserves a read window from modeled path timing and reports unresolved device service. To study the earlier 80 ns device-service budget, add this optional declaration to a copy of `direct_dram_decode.yaml`. The budget affects the read-window reservation and appears as an assertion in console and JSON output.

```yaml
asserted:
  memory.dram.latency_ns:
    value: 80 ns
    source: "Hypothetical bonded DRAM device service budget for read-window sizing."
    scope: memory.dram
```
