# How the tools fit together

`noblewoods design CONFIG` reads a model configuration and a system
configuration, maps every kernel, and prices the result in one physical
ledger. AccelForge runs during every design evaluation. HotSpot also runs
for every physical design that states no other thermal model (set
`NOBLEWOODS_DEFAULT_THERMAL_MODEL=none` to run it only when the design sets
`thermal.model: hotspot`), and HayStack runs for
hardware with a cache tier (`noblewoods/cache_stream.py`). The circuit, memory and wire tools run offline, and
their committed results are read as tables.

The edges carry three different kinds of quantity, and the evaluator is the
only place they are combined:

- **counts**: FLOPs, MACs, element operations, bits or bytes per tier and tensor;
- **energy**: pJ per MAC, per element operation, per bit or per burst; idle and leakage power;
- **time**: cycles, clock periods, bandwidths and command timings, latencies.

```mermaid
flowchart TD
  HF["HF config.json<br/>workloads/hf.py load_config"] --> WL["Operator graph<br/>workloads/builders.py build_workload<br/>noblewoods/ir.py Op, Access, Tensor"]
  SYS["System YAML<br/>noblewoods/design.py evaluate_config"] --> HW["Hardware spec<br/>noblewoods/fabric.py, spec.py"]

  subgraph offline["Offline characterization, committed tables"]
    ORD["OpenROAD on our systolic RTL<br/>physical/openroad, data/openroad"]
    GEM["Gemmini and FPnew routed in ASAP7<br/>data/process_nodes/asap7.json"]
    ORAM["OpenRAM, FreePDK45<br/>physical/openram, data/openram"]
    LDR["LiteDRAM controller through OpenROAD<br/>physical/openroad/memory_controller<br/>presets/fabric/controller_characterization.yaml"]
    RAM["Ramulator and DRAM current models<br/>backends/ramulator_data<br/>presets/fabric/hbm_scheduling.yaml"]
    LNK["Link and wire models, FasterCap<br/>silicon/links.py, data/fastercap<br/>presets/fabric/catalog.yaml, routes.yaml"]
  end

  ORD -->|"energy: pJ/MAC, leakage W<br/>time: clock<br/>area"| HW
  GEM -->|"energy: pJ/MAC, pJ/weight load<br/>time: route period<br/>area"| HW
  ORAM -->|"energy: pJ/bit, leakage W<br/>time: access ns, port bandwidth<br/>area"| HW
  LDR -->|"time: request and response cycles<br/>energy: pJ/burst, standby W<br/>area"| HW
  RAM -->|"energy: DRAM pJ/bit, idle W<br/>time: command timing, service bound"| HW
  LNK -->|"energy: pJ/bit<br/>time: GB/s, latency ns"| HW

  WL --> AF["AccelForge 1.0.567<br/>mappers/accelforge.py, attention.py,<br/>online_attention.py, split_attention.py, projections.py"]
  HW -->|"capacities, array shape,<br/>tensor homes"| AF
  AF -->|"counts: bits per tier, tensor, action;<br/>MACs and element operations<br/>(all AccelForge energies are zero)"| GLUE["Tile plans<br/>mappers/base.py TilePlan, NativeAction, LevelTraffic<br/>array cycles from the fold schedule"]
  GLUE -->|"counts and cycles"| EV["Evaluator<br/>noblewoods/evaluate.py evaluate"]
  GLUE -->|"line-coalesced address scans"| HAY["HayStack, hardware with a cache tier<br/>noblewoods/cache_stream.py"]
  HAY -->|"counts: requests, cold and<br/>capacity misses per access"| EV
  HW -->|"energy and time per unit,<br/>tier and link"| EV
  EV -->|"power: W per block"| HS["HotSpot, the default thermal model<br/>backends/hotspot.py, backends/builtin.py HotSpotThermal"]
  HS -->|"junction temperature,<br/>allowed power scale"| EV
  EV --> OUT["Console and --json-out<br/>noblewoods/cli.py _write_design_json<br/>tokens/s, tokens/J, energy_by_component J, time_by_component s"]
```

## Stages

| Stage | Modules | Takes | Passes on |
| --- | --- | --- | --- |
| Model | `workloads/hf.py` (`load_config`), `workloads/builders.py` (`build_workload`), `noblewoods/ir.py` | Hugging Face `config.json` (local file or pinned Hub revision), phase, batch, context, parallelism, precision | **counts**: one `Op` per kernel with FLOPs, `m`, `n`, `k`, element operations by class, and bytes read and written per tensor |
| Hardware | `noblewoods/design.py`, `noblewoods/fabric.py`, `noblewoods/spec.py` | system YAML, presets, the tables below | per tier: capacity, bandwidth, pJ/bit, latency; per unit: array shape, clock, pJ/MAC; per link: GB/s, pJ/bit, latency |
| Mapping | `noblewoods/mappers/accelforge.py`, `attention.py`, `online_attention.py`, `split_attention.py`, `projections.py`, `base.py` | ops, array shape, tier capacities and tensor homes | **counts**: AccelForge `Mappings.actions(per_einsum=True, per_tensor=True)` in bits per (einsum, component, tensor, action) and compute operations; Noble Woods adds **time** in array cycles from its fold schedule. Every AccelForge energy and latency is zero, so no price leaves this stage |
| Cache counts | `noblewoods/cache_stream.py` (`compile_program`, `count_affine`) | the tile plan's ordered address scans, cache capacity and line size | **counts**: requests, cold misses and capacity misses for each access, from the pinned HayStack executable |
| Evaluation | `noblewoods/evaluate.py` (`evaluate`, `_level_access_energy_pj`, `_link_access_energy_pj`) | counts, cycles, hardware | **energy**: bits moved x (tier pJ/bit + link pJ/bit on the path), DRAM page activation where stated, MACs x pJ/MAC, element operations x pJ/op, idle power x step time; **time**: cycles / clock, bytes / service rate, overlap per kernel |
| Thermal | `noblewoods/backends/builtin.py` (`HotSpotThermal`), `noblewoods/backends/hotspot.py` | **power** in W per block from the evaluator | junction temperature and an allowed power scale; the `throttle` policy turns it into a clock and bandwidth factor. The default `w_per_mm2` model checks power density instead |
| Output | `noblewoods/cli.py` (`_write_design_json`), `noblewoods/design.py` | the evaluated report | console and JSON with the same values; `report.ops` (per-kernel tile plans and native actions) only with `--detail` |

## Offline tools and what they hand over

| Tool | Where it runs | Read by | Hands over |
| --- | --- | --- | --- |
| OpenROAD on Gemmini and FPnew (Nangate45) | `physical/openroad`, results in `data/openroad` | `noblewoods/backends/openroad.py` (`matrix_mesh`) via `noblewoods/logic.py` | **energy** per MAC and leakage, **time** (achieved clock), area of the systolic array at each format; the 45 nm reference designs use this path |
| Gemmini 4x4 arrays and an FPnew vector lane, routed in ASAP7 | results in `data/process_nodes/asap7.json` | `noblewoods/process_nodes.py` (`process_evidence`), `noblewoods/process_routed_logic.py` (`routed_logic_profile`) | **energy** per MAC and per weight load, **time** (route period, useful MACs per cycle), area and leakage for process nodes that declare `routed_compute` (ASAP7) |
| OpenRAM, FreePDK45 | `physical/openram`, results in `data/openram` | `noblewoods/backends/openram.py` (`sram_level_breakdown`) via `noblewoods/fabric.py` and `noblewoods/presets/tile_derivations.py` | **energy** per bit read and written, **time** (clock-to-output latency, port bandwidth), area and leakage of each SRAM tier |
| LiteDRAM controller logic through OpenROAD | `physical/openroad/memory_controller`, results in `noblewoods/presets/fabric/controller_characterization.yaml` | `noblewoods/fabric_path_timing.py` (`characterized_controller`) | **time** in request and response controller cycles, **energy** per burst, standby power and area of the controller |
| Ramulator with DRAM current models | `physical/ramulator`, results in `noblewoods/backends/ramulator_data` and `noblewoods/presets/fabric/hbm_scheduling.yaml` | `noblewoods/fabric.py` (`_dram`), `noblewoods/dram_timing.py`, `noblewoods/hbm_scheduling.py` (`service_bound`) | **energy** per DRAM bit and idle power; **time** as command timing and the HBM command-scheduling service bound |
| Link circuits and FasterCap extraction | `silicon/links.py`, `physical/fastercap`, results in `data/fastercap` | `noblewoods/fabric.py` (`_link`), `noblewoods/fabric_routes.py`, `noblewoods/process_wires.py`, `noblewoods/network_levels.py` | **energy** per bit, **time** as bandwidth and latency of each attachment, route and package link |

LiteDRAM and Ramulator are two separate inputs to the same DRAM tier, not a
chain: LiteDRAM characterizes the controller logic boundary (its cycles,
energy and area), and Ramulator characterizes the DRAM device side (command
scheduling, refresh and device energy). Neither tool's output is the other's
input.

## Where to look in the output

| Quantity | JSON field |
| --- | --- |
| Counts per kernel | `report.ops[].tile_plans.<kernel>.native_actions` (bits, MAC or element operations), `report.ops[].bytes_by_level` |
| Energy | `results.energy_by_component` (J per rank per step), `report.ops[].energy_by_component` |
| Time | `results.time_by_component`, `results.step_time_s`, `report.ops[].terms_s`, `latency.ttft_s`, `latency.tpot_s` |
| Thermal | `results.thermal_detail`, `results.throttle_factor`, `constraints.thermal` |

A worked example from model configuration to JSON for one attention score
product is in [examples/accelforge_qkt.md](examples/accelforge_qkt.md).
