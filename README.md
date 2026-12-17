# Noble Woods

Noble Woods evaluates how memory, compute and interconnect constrain language-model inference and training. A YAML file describes both the system and the workload. The evaluator reports performance, energy, installed capacity, memory supply and logic intake, the binding limit on each path, and a capital-cost proxy where the model has enough information. The console and the JSON report carry the same results.

From the repository root, install with Python 3.12 or newer and pip 25.3 or newer. The first example trains a small transformer on a single die with on-die SRAM. It checks the 160 W board limit and uses a first-order power-density screen of 0.5 W/mm².

```bash
python -m pip install --build-constraint constraints-accelforge-build.txt .
noblewoods design examples/design/transformer_training.yaml
```

For a decode comparison with HBM3, run the following example. Throughput is nominal where endpoint timing is incomplete. The board link uses an engineering estimate for the complete lane power.

The HBM3 example estimates DRAM reads, writes, page activation and precharge, refresh and standby from the Ayna HBM3E-6400 current model. The estimate holds energy per transferred bit constant across pin rates and scales standby with the number of equivalent 32-bit pseudochannels. Refresh follows the operating temperature's refresh rate. The attachment model charges data-pin energy separately. You can supply a device circuit through `asserted` to replace individual estimates.

```bash
noblewoods design examples/design/hbm_decode.yaml
```

Start with the [user guide](USER_GUIDE.md), the [design examples](examples/design/README.md), the [serving examples](examples/serving/README.md) and the [physical derivations](docs/DERIVATIONS.md).

## Features

Each feature has one example run. Paths are relative to the repository root.

**Reference library.** Named reference systems and exploratory designs can be listed, shown and extended with `hardware: {extends: fabric_hbm}`.

```bash
noblewoods design --list
noblewoods design --show fabric_hbm
```

**Physical constraints.** `--inspect` shows installed capacity, staging and scratch reservations, die-edge and bond placement, and the route from each memory controller to the consuming banks.

```bash
noblewoods design examples/design/hbm_decode.yaml --inspect
```

**Pretrained model workloads.** `workload.model` accepts a pinned model identifier or a local model configuration. The evaluator reads model metadata without loading weights.

```bash
noblewoods design examples/design/qwen3_8b_decode.yaml --json-out qwen3.json
```

**Memory organizations and placement.** Lateral HBM, direct-bonded DRAM, carrier HBM, board LPDDR5, SRAM meshes and stitched SRAM wafers use the same evaluator. `placement` assigns tensor classes to tiers in order of preference.

```bash
noblewoods design examples/design/staged_hbm_decode.yaml
```

**Memory controllers and DRAM timing.** Controllers, pseudochannel striping and DRAM timing come from cited device parameters. `--memory-table` prints the memory derivation for one design.

```bash
noblewoods design examples/design/hbm_decode.yaml --memory-table
```

**On-die tagged caches.** A tier with `kind: cache` intercepts the demand on its named next tier. Software placement cannot allocate tagged capacity.

```bash
noblewoods design examples/design/on_die_tagged_cache.yaml --detail
```

**Rate-level hardware.** The `noblewoods.rates/1` format describes hardware by the rates it can deliver, from datasheets, and can be mixed with characterized fabric. See the [rate hardware format](docs/RATE_HARDWARE.md).

```bash
noblewoods design examples/design/rate_mixed_attention.yaml
```

**Clock domains and dispatch.** Independent clock groups run at their qualified ceilings. Host-launched work charges the declared launch path. Each clock-crossing FIFO is sized per direction: read lanes carry the smaller of the consumer's operand intake and the memory read rate, and write lanes the smaller of its result stream and the memory write rate. A vector unit's intake is a labelled datapath upper bound (its stated vector rate times source operands, element width and clock), not its mapped traffic.

```bash
noblewoods design examples/design/clock_domains.yaml
noblewoods design examples/design/host_dispatch.yaml
```

**Clock trees.** Chip and tile clock trees use one buffered H-tree builder with characterized Liberty buffers. On the two reference tiles the modeled delay, energy, leakage and skew are within 3.3% of SPICE.

```bash
noblewoods design examples/design/clock_domains.yaml --json-out clock.json
```

**Floorplans.** Die floorplans place memory edges and macros and charge the on-die distribution they imply. `--floorplan-svg` draws the placement.

```bash
noblewoods design examples/design/hbm_floorplan_decode.yaml --inspect --floorplan-svg floorplan.svg
```

**Process nodes.** The 45 nm library is characterized from OpenRAM, OpenROAD and circuit-derived link models. Other nodes are labeled projections with their scaling assumptions.

```bash
noblewoods design --catalog --json-out process-catalog.json
noblewoods design examples/process/tight_pitch_14nm.yaml --quick-look --json-out quick-look.json
```

**Package and board networks.** Collectives run over named package, board and leaf/spine network levels.

```bash
noblewoods design examples/design/package_network.yaml
```

**Layer pipelines.** Model layers can be split into stages on separate pools with charged hand-offs.

```bash
noblewoods design examples/design/layer_pipeline_decode.yaml
```

**Serving.** Serving graphs place prompt and generation stages, attention and feed-forward stages, or speculative stages on separately provisioned pools. Request mixes, latency targets and long contexts are supported. The request simulation and the analytic hand-off use one streaming model: a FIFO adapter that streams with the wire holds its endpoint for its message's wire time.

```bash
noblewoods design examples/serving/prefill_decode.yaml
```

**Mixture-of-experts routing.** Expert inclusion probabilities or a joint top-k routing law drive per-rank expert traffic. See [expert routing](docs/EXPERT_ROUTING.md).

```bash
noblewoods design examples/serving/mixtral_experts.yaml
```

**Training.** A `train` workload uses the same hardware tiers, compute units and physical ledger as inference. See [training](docs/design/TRAINING.md).

```bash
noblewoods design examples/design/transformer_training.yaml
```

**Thermal analysis.** A design that states `thermal.model: hotspot` gets HotSpot junction temperatures, temperature-adjusted static power and joint thermal qualification. Steady heat from compute and SRAM is placed on the array slots and SRAM banks each operation used. Repeated steady solves of one package reuse cached solves, within 0.01 C of an exact solve. The qualification budget is charged in projected solver seconds, so a mesh costs the same on any host and load. When a design's thermal check cannot run, its thermal record says unchecked and names the missing input, for example `package.die_temp_c` or `thermal.max_w_per_mm2`. See [HotSpot](docs/backends/HOTSPOT.md).

```bash
noblewoods design examples/design/power_delivery.yaml --json-out power.json
```

**Estimate ranges.** Each design reports an optimistic estimate and realistic low and high cases that add first access, fill and drain, hand-off and dispatch time. Language-model examples report tokens/s. Kernel examples report kernel calls/s, and the power delivery example reports its supply grid result. See [estimate ranges](docs/backends/ESTIMATE_RANGES.md).

```bash
noblewoods design examples/design/hbm_decode.yaml --json-out range.json
```

**Marginal value.** `--marginal` reports how much each installed resource is worth at the captured plan, with the interval over which each gain holds. See [marginal value](docs/backends/MARGINAL_VALUE.md).

```bash
noblewoods design examples/design/marginal_switch.yaml --marginal --json-out marginal.json
```

**Sweeps.** A sweep file evaluates a design over a grid of edits.

```bash
noblewoods sweep examples/sweeps/marginal_switch.yaml
```

**Mapping.** The design command searches AccelForge tile plans for supported operations and reports their service beside the analytical physical floor. See the [mapper documentation](docs/backends/ACCELFORGE.md).

```bash
noblewoods design examples/design/causal_attention.yaml
```

The same entry point is available from Python as `noblewoods.design.evaluate_config("decode.yaml")`.

## Reference estimate ranges and fixed operation time

The memory, fill/drain and hand-off columns show known local timing
subtotals at the mapped operating point. The dispatch column shows
exposed control time past the hardware result. These numbers span a
rank call or an expected serving request. Shared and concurrent time
can appear in multiple subtotals, so the largest subtotal identifies
the dominant modeled fixed work here. A partial value has unresolved
stages. Realistic low and high identify the smaller and larger timing
additions at the optimistic clocks. Infeasible cases violate a modeled
constraint. Unavailable cases have insufficient evidence for a rate.
For tensors sharing a memory path, the hand-off estimate uses the producer’s
completion as a conservative release bound. The dependency already delays
the consumer, so the subtotal is not added again to elapsed time.

Language-model examples report tokens/s. Prefill throughput counts prompt tokens.

| Example | Optimistic tokens/s | Realistic tokens/s | First access (µs) | Fill/drain (µs) | Hand-off (µs) | Dispatch (µs) | Largest known subtotal |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| [Lateral HBM3](examples/design/hbm_decode.yaml) | 57.9816 | 57.9816 low / 57.3209 high | 229.4 | 4756 | 191.8 partial | 0 | Pipeline |
| [Direct-bonded DRAM](examples/design/direct_dram_decode.yaml) | 56.8827 | 56.8827 | 129.5 | 4756 | 95.34 partial | 0 | Pipeline |
| [Carrier HBM](examples/design/carrier_hbm_decode.yaml) | 56.7513 | 56.7513 low / 56.688 high | 49.59 | 4756 | 39.74 partial | 0 | Pipeline |
| [Board LPDDR5 prefill](examples/design/lpddr_prefill.yaml) | 1114.58 | 1114.58 low / 1114.57 high | 22.32 | 5521 | 12.77 partial | 0 | Pipeline |
| [BF16 64×64 mesh with post-layout simulated energy](examples/design/bf16_mesh64.yaml) | 504.944 | 504.944 low / 504.935 high | 24.27 | 2.648e+04 | 13.73 partial | 0 | Pipeline |
| [SRAM mesh](examples/design/sram_mesh_decode.yaml) | 1321.36 | 1321.36 | 2.92 | 177.3 | 3.628 partial | 0 | Pipeline |
| [Stitched SRAM wafer](examples/design/wafer_decode.yaml) | 37.16 | 37.16 | 9.754 | 6639 | 10.94 partial | 0 | Pipeline |
| [Hierarchical package and board links](examples/design/package_scaleup_decode.yaml) | 58.1483 | 58.1483 low / 57.4838 high | 229.4 | 4756 | 191.8 partial | 0 | Pipeline |
| [HBM with bank-local staging](examples/design/staged_hbm_decode.yaml) | 65.7948 | 65.7948 low / 65.6996 high | 30.45 | 4756 | 13.42 partial | 0 | Pipeline |
| [Single-pool decode](examples/serving/decode.yaml) | 23.6201 | 23.6201 low / 23.491 high | 259 | 1.301e+04 | 215 partial | 0 | Pipeline |
| [Prompt and generation pools](examples/serving/prefill_decode.yaml) | 30.5214 | 30.5214 low / 30.5203 high | 1392 | 3.751e+05 | 1.256e+04 partial | 0 | Pipeline |
| [HBM attention and SRAM feed-forward pools](examples/serving/attention_ffn.yaml) | 172.518 | 172.518 low / 172.478 high | 48.6 | 2401 | 58.31 partial | 0 | Pipeline |
| [Speculative serving](examples/serving/speculative.yaml) | 12.8863 | 12.8863 low / 12.8833 high | 62.3 | 4.481e+04 | 41.65 partial | 0 | Pipeline |
| [Opposite-edge HBM floorplan](examples/design/hbm_floorplan_decode.yaml) | 52.0621 | 52.0621 low / 51.553 high | 368.7 | 6915 | 387 partial | 0 | Pipeline |
| [Opposite-edge HBM with faster on-die bus](examples/design/hbm_floorplan_fast_bus_decode.yaml) | 52.0246 | 52.0246 low / 51.5163 high | 377.3 | 6915 | 397.3 partial | 0 | Pipeline |
| [Same-edge HBM floorplan](examples/design/hbm_poor_floorplan_decode.yaml) | 49.4743 | 49.4743 low / 49.0143 high | 370.6 | 6915 | 391.3 partial | 0 | Pipeline |
| [Same-edge HBM with faster on-die bus](examples/design/hbm_poor_floorplan_fast_bus_decode.yaml) | 49.5089 | 49.5089 low / 49.0483 high | 377.3 | 6915 | 397.3 partial | 0 | Pipeline |
| [Rank-resolved Mixtral experts](examples/serving/mixtral_experts.yaml) | 2.06978 | 2.06978 | n/a | 6.608e+04 partial | n/a | 0 partial | Pipeline |
| [128K context serving](examples/serving/long_context_128k.yaml) | 3.38259 | 3.38259 low / 3.38234 high | 53.07 | 2.115e+05 | 30.19 partial | 0 | Pipeline |
| [1M context serving](examples/serving/long_context_1m.yaml) | 0.133389 | 0.133389 low / 0.133388 high | 86.71 | 6.058e+06 | 37.85 partial | 0 | Pipeline |
| [Mixed prefill and decode](examples/serving/mixed_traffic.yaml) | 54.8768 | 54.8768 low / 54.7953 high | 84.59 | 1.424e+04 | 48.04 partial | 0 | Pipeline |
| [Request distribution serving](examples/serving/request_distribution.yaml) | 26.2504 | 26.2504 low / 26.2423 high | 98.21 | 1.69e+04 | 56.44 partial | 0 | Pipeline |
| [Two-stage layer pipeline](examples/design/layer_pipeline_decode.yaml) | 108.147 | 108.147 low / 108.068 high | 67.09 | 1.551e+04 | 51.8 partial | 0 | Pipeline |
| [LPDDR5 controller prefill](examples/design/lpddr_controller.yaml) | 1114.58 | 1114.58 low / 1114.57 high | 22.32 | 5521 | 12.77 partial | 0 | Pipeline |
| [Serial dense training](examples/design/transformer_training.yaml) | 410.967 | 410.967 | 2.132 | 1184 | 2.94 partial | 0 | Pipeline |
| [Inkling-2-Mini decode](examples/design/inkling_2_mini_decode.yaml) | 11.8979 | 11.8979 low / 11.8631 high | 253.7 | 3.469e+04 | 185.1 partial | 0 | Pipeline |
| [Inkling-2-Mini prefill](examples/design/inkling_2_mini_prefill.yaml) | 59.5977 | 59.5977 low / 59.597 high | 474.6 | 1.421e+07 | 494.3 partial | 0 | Pipeline |
| [Qwen3-8B decode](examples/design/qwen3_8b_decode.yaml) | 11.3159 | 11.3159 low / 11.2787 high | 318.1 | 2.7e+04 | 266.7 partial | 0 | Pipeline |
| [Qwen3-8B prefill](examples/design/qwen3_8b_prefill.yaml) | 134.58 | 134.58 low / 134.579 high | 310 | 5.815e+05 | 276.4 partial | 0 | Pipeline |
| [Qwen4-35B-A3B decode](examples/design/qwen4_35b_a3b_decode.yaml) | 17.6705 | 17.6705 low / 17.6388 high | 129.1 | 2.236e+04 | 63.79 partial | 0 | Pipeline |
| [Qwen4-35B-A3B prefill](examples/design/qwen4_35b_a3b_prefill.yaml) | 111.616 | 111.616 low / 111.615 high | 233.2 | 2.248e+05 | 215.4 partial | 0 | Pipeline |
| [HBM projection pin](examples/design/hbm_mapping_decode.yaml) | 26.2623 | 26.2623 low / 26.1118 high | 229.6 | 4743 partial | 191.8 partial | 0 | Pipeline |
| [Fixed-clock lateral HBM](examples/design/hbm_decode_marginal.yaml) | 57.9816 | 57.9816 low / 57.3209 high | 229.4 | 4756 | 191.8 partial | 0 | Pipeline |
| [Llama 3.2 3B on lateral HBM](examples/design/hbm_decode_llama3b.yaml) | 23.6201 | 23.6201 low / 23.491 high | 259 | 1.301e+04 | 215 partial | 0 | Pipeline |
| [Speculative fabric decode](examples/design/fabric_speculative_decode.yaml) | 35.719 | 35.719 low / 35.698 high | 37.2 | 9107 | 26.61 partial | 0 | Pipeline |
| [Intel Gaudi 3](examples/design/intel_gaudi3_decode.yaml) | 4594.32 | 4594.32 | 0.1686 partial | 37.59 partial | 0.03857 partial | 0 | Pipeline |
| [Tenstorrent Wormhole n150](examples/design/tenstorrent_wormhole_n150_decode.yaml) | 205.185 | 205.185 | 71.73 partial | n/a | 84.95 partial | 0 | Hand-off |

The serial dense training row reports an evaluator prediction for the supplied
configuration. GPU timing and registered scoring belong to a separate research
protocol outside the public design tool.

Kernel examples run one small op graph rather than a language model. They
report kernel calls per second, and the workload column names the graph and
its size. These rates are not comparable with the tokens/s above. The
transient HBM example reports its coupled operating point directly and
disables the estimate-range calculation.

| Example | Optimistic calls/s | Realistic calls/s | First access (µs) | Fill/drain (µs) | Hand-off (µs) | Dispatch (µs) | Largest known subtotal | Workload |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| [Causal attention from HBM](examples/design/causal_attention.yaml) | 65179.6 | 65179.6 low / 65022.2 high | 0.09773 | 1.406 | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Independent clock groups](examples/design/clock_domains.yaml) | 61211.1 | 61211.1 | 0.006411 | 1.728 | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Host-launched causal attention](examples/design/host_dispatch.yaml) | 65809 | 65809 low / 65809 high | 0.01035 | 1.406 | n/a | 0.07467 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [SRAM service switch](examples/design/marginal_switch.yaml) | 5086.26 | 5086.26 | n/a | n/a | n/a | 0 | n/a | streamed FP32 addition (1 op, 1 token per call) |
| [Rate-level A100 attention](examples/design/rate_a100_attention.yaml) | 257089 | 257089 low / 251104 high | 0.07799 | 0.01356 partial | n/a | 3.76 | Memory | causal attention (3 ops, 16 tokens per call) |
| [Rate-level H200 SXM attention](examples/design/rate_h200_attention.yaml) | 7.03824e+06 | 7.03824e+06 low / 4.34936e+06 high | 0.0775 | 0.01045 partial | n/a | 0 | Memory | causal attention (3 ops, 16 tokens per call) |
| [Rate-level SRAM attention](examples/design/rate_attention.yaml) | 5.61608e+06 | 5.61608e+06 | 0.01284 | n/a | 0.00856 partial | 0 | Memory | causal attention (3 ops, 16 tokens per call) |
| [Mixed rate-level compute and characterized SRAM](examples/design/rate_mixed_attention.yaml) | 28865 | 28865 | 0.002989 | 0.12 partial | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Leaf/spine collective](examples/design/leaf_spine_network.yaml) | 45932.9 | 45932.9 | 0.005149 | n/a | n/a | 0 | Memory | package collective transport (1 op, 1 token per call) |
| [Two-rank legacy collective](examples/design/network_pair_legacy.yaml) | 939850 | 939850 | 0.00638 | n/a | n/a | 0 | Memory | two-rank collective transport (1 op, 1 token per call) |
| [Two-rank named collective](examples/design/network_pair_named.yaml) | 420101 | 420101 | 0.00638 | n/a | n/a | 0 | Memory | two-rank collective transport (1 op, 1 token per call) |
| [On-die tagged SRAM cache](examples/design/on_die_tagged_cache.yaml) | 548083 | 548083 | 0.00394 | 1.406 | n/a | 0 | Pipeline | two-column-panel GEMM (1 op, 1 token per call) |
| [Three-level package collective](examples/design/package_network.yaml) | 73551.6 | 73551.6 | 0.005149 | n/a | n/a | 0 | Memory | package collective transport (1 op, 1 token per call) |
| [HBM refresh at junction temperature](examples/design/hbm_temperature_refresh.yaml) | 43924.8 | 43924.8 | 0.07487 | 1.406 | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Transient HBM](examples/design/hbm_transient.yaml) | Disabled | Disabled | n/a | n/a | n/a | n/a | n/a | causal attention (3 ops, 16 tokens per call) |
| [HBM pseudochannel striping](examples/design/hbm_striping.yaml) | 9.23748e+06 | 9.23748e+06 low / 6.15232e+06 high | 0.0906 | n/a | n/a | 0 | Memory | SRAM stripe order (1 op, 1 token per call) |
| [SRAM region striping](examples/design/sram_striping.yaml) | 6.8206e+06 | 6.8206e+06 low / 6.40497e+06 high | 0.06704 | n/a | n/a | 0 | Memory | SRAM stripe order (1 op, 1 token per call) |
| [Banked vector lanes and dividers](examples/design/vector_bank.yaml) | 23670.2 | 23670.2 low / 23670.2 high | 0.1027 | 0.7305 | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Cerebras WSE-3 attention](examples/design/rate_cerebras_wse3_attention.yaml) | 1.41638e+08 | 1.41638e+08 | 0.007059 | n/a | 0.004706 partial | 0 | Memory | causal attention (3 ops, 16 tokens per call) |
| [Groq TSP attention](examples/design/rate_groq_tsp_attention.yaml) | 871155 | 871155 | 0.01666 | 0.7532 partial | 0.01111 partial | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |

The power delivery example sizes the on-die supply grid and package pads
for a causal attention kernel. It reports the grid result at the mapped
operating point: the worst grid drop, the DC drop check against its limit,
the supply current per active chip, and the decoupling capacitance that holds
the first droop within its budget.

| Example | Worst grid drop (mV) | DC drop check (mV) | DC drop limit (mV) | Supply current per chip (A) | First droop budget (mV) | First droop decap (nF) | Workload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [SRAM power delivery](examples/design/power_delivery.yaml) | 4.709 | 4.709 | 27.5 | 30.82 | 50 | 10 | causal attention (3 ops, 16 tokens per call) |

Run the [HBM refresh](examples/design/hbm_temperature_refresh.yaml),
[transient HBM](examples/design/hbm_transient.yaml), and [SRAM power delivery](examples/design/power_delivery.yaml)
examples to inspect their thermal and electrical operating points.

Each example reports operating clocks and unresolved fields. Serving examples report TTFT where applicable.
Fixed-time terms and available ranges use the same evaluator for every
hardware declaration. The Mixtral timing subtotals cover the first local
rank envelope. Its end-to-end rate is withheld when power inputs are incomplete.

The same entry point is available as `noblewoods.design.evaluate_config("examples/design/hbm_decode_llama3b.yaml")`. Optional circuit reproduction requires ngspice; the design command uses the packaged model coefficients.

## Marginal value on HBM decode

The [fixed-clock HBM example](examples/design/hbm_decode_marginal.yaml) sets
`options: {exclude_terms: [thermal]}` to price resource changes while treating
thermal feasibility as unverified.

```sh
noblewoods design examples/design/hbm_decode_marginal.yaml --offline --marginal --json-out marginal.json
```

This example keeps the design's independent clock groups at their selected
rates. It decodes Llama 3.2 1B at batch 1 with a 4,096-token context and four
tensor-parallel ranks. The report ranks throughput gains for the selected
Gemmini meshes, FPnew bank and memory hierarchy, with their valid intervals
and binding changes under the captured plan. The HBM service row varies
device service with the pin rate, attachment and controller windows held
fixed. Compute rows use the selected matrix and vector configuration. The
standard HBM example evaluates the package thermal limit at the modeled operating point.

| Resource | Installed | Gain per unit (tokens/s) | % per +1% |
| --- | ---: | ---: | ---: |
| Matrix compute (`mxu`) | 5,221 GMAC/s (BF16) | 0.004544 | 0.4091 |
| Controller route (`logic_controller_to_bank`) | 163.8 GB/s | 0.02154 | 0.06084 |
| Matrix operand intake (`mxu`) | 489.5 GB/s | 0.003399 | 0.02869 |

`Schedule limits` attributes each kernel's duration to its largest timing
term. Marginal gains come from repricing the named resource across the whole
schedule, including kernels attributed to other terms.

The console ranks the rates by local percentage gain. The JSON includes both
directions, the limiting dependencies and the ordinary float probes around
reported switches. Use `options.marginal: {steps: true}` to compile and remap
physical purchase steps. [Marginal value method](docs/backends/MARGINAL_VALUE.md)
and [hand-checkable SRAM example](examples/design/README.md#a-hand-checkable-memory-service-switch).

## Changes in 0.2.2

- Thermal analysis is on by default (see Limitations for designs without HotSpot).
- Memory requests cross clock domains on the design's crossing FIFO, as the cited PULP `axi_cdc` carries its request channels, and request lanes are sized at the bridge service interval. This replaces the 0.2.1 four-phase handshake, which served about 1/12 of the sized rate.
- Two-pass clock-crossing sizing from mapped operand traffic.
- Examples whose HBM is clocked apart from the logic die no longer pin one shared clock, so their clock-domain crossings are charged.
- Temperature-dependent logic energy for units with a routed internal and load energy split.
- Tensor-core units with work groups charge one array fill and drain per tile wave. The default estimate is `m + n + k − 2` cycles for a systolic array. The A100 and H200 presets both model individual tensor cores.

## Limitations

- Results are model estimates for the described workload, routes and schedule. They are not measurements, and no example is a validated prediction of a specific product.
- Headline comparisons use 45 nm. Other process nodes are projections, labeled as such.
- Designs that use uncharacterized board or bridge endpoints, cache policies, carrier controllers or thermal paths rely on stated default budgets. The console and JSON list each assumption and the effect of changing it.
- Packaging and HBM4 configurations are exploratory. Their attachment geometry and inventory are trial values.
- Serving latency comes from the modeled schedule. Arrival and queueing delay appear only when a request mix and `schedule.simulation` are given.
- Some examples read model and tokenizer metadata from pinned Hugging Face revisions and need network access the first time. Use `--offline` after the metadata is cached.
- Thermal analysis is on by default in 0.2.2. A physical design that states no thermal model gets HotSpot temperatures when HotSpot is installed (`third_party/hotspot/install.sh`). Without HotSpot it runs the power-density screen and reports its thermal status as unchecked, with the reason "thermal unchecked: HotSpot not installed (run third_party/hotspot/install.sh)". A design that states `thermal.model: hotspot` still requires HotSpot. Designs whose joint heat is not yet solved publish rates under an assumed JESD51 package boundary, labelled as such. `NOBLEWOODS_DEFAULT_THERMAL_MODEL=none` makes thermal analysis opt-in again. A stated `thermal.max_w_per_mm2` runs the power-density check, and the record names any input that check is missing.
- On the HotSpot path, a design within 5 C of a junction limit is solved on up to two finer meshes. If successive meshes differ by more than 1 C, or the finer solves exceed the solver budget, the design is reported unqualified instead of feasible. The budget is charged in projected solver seconds, not elapsed time, so every host and load reaches the same verdict.
- Clock crossings are sized from the mapped operand traffic. A FIFO stream overlaps a consumer that pipelines on it and is charged in sequence otherwise, so a narrow crossing can lengthen the step.
- The README tables are regenerated for 0.2.2. Compare them with earlier tables with care: thermal analysis, clock-domain crossings and memory-request crossings changed in this release.
- The modeled chip clock tree has 62% less power and 17% less skew than routed CTS of the same die. Both gaps are outside the 15% that the tile trees meet. They are reported, not fitted.
- The [full-stack reference](examples/design/FULLSTACK_REFERENCE.md) requires HotSpot. It reports modeled energy per request and simulated goodput under an assumed package boundary. The simulation includes idle energy over the measurement window. The example uses a synthetic workload and has no row in the estimate table.
- The transient HBM example (`examples/design/hbm_transient.yaml`) is refused as infeasible: its copper link `logic_controller_to_bank` cannot hold the installed lane rate at the solved conductor temperature.
- Temperature-dependent logic energy applies on the HotSpot path to compute units whose routed blocks give an internal and load energy split: the internal part is scaled to the solved block temperature. The extracted INV_X1, INV_X4 and NAND2_X1 cells reproduce the reference library's falling energy within its stated bound, integrating to 90% of the output swing, a window inferred from the shipped tables (windows of 85-90% also stay within the bound). Units without that split keep their nominal energy, and the record says so.
- The Gemmini backend includes routed BF16 8×4 and 16×8 meshes and INT8 meshes up to 32×32. A hierarchical 64×64 BF16 mesh meets timing at a 3,600 ps constrained period at the typical corner with a BUF_X32 input driver. Post-layout simulated power is 15.5 W at that period in a full-occupancy window on captured operands. It is a circuit characterization test structure, wider than one reticle field, and is not offered as a preset.
- `examples/design/qwen3_8b_prefill.yaml` and `examples/design/hbm_mapping_decode.yaml` take several minutes each to evaluate (4.5 to 7.5 minutes in our runs).
- Optional circuit reproduction needs ngspice. Optional backends (HotSpot, FasterCap, Ramulator, AccelForge) need their own installations. The design command uses the packaged coefficients otherwise.

Noble Woods is released under the MIT License. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).
