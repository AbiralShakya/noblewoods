# Noble Woods

Noble Woods evaluates how memory, compute and interconnect constrain language-model inference and training. A YAML file describes both the system and the workload. The evaluator reports performance, energy, installed capacity, memory supply and logic intake, the binding limit on each path, and a capital-cost proxy where the model has enough information. The console and the JSON report carry the same results.

Install with Python 3.12 or newer and pip 25.3 or newer and run the checked-in HBM example from the repository root.

```bash
python -m pip install --build-constraint constraints-accelforge-build.txt .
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
noblewoods design examples/design/endpoint_range.yaml --json-out range.json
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
additions at the optimistic clocks.

Language-model examples report tokens/s. Prefill throughput counts prompt tokens.

| Example | Optimistic tokens/s | Realistic tokens/s | First access (µs) | Fill/drain (µs) | Hand-off (µs) | Dispatch (µs) | Largest known subtotal |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| [Lateral HBM3](examples/design/hbm_decode.yaml) | 553.553 | 553.553 low / 493.987 high | 252.8 partial | 134.1 partial | 135.8 partial | 0 | Memory |
| [Direct-bonded DRAM](examples/design/direct_dram_decode.yaml) | 340.524 | 340.524 | 112.3 partial | 134.1 partial | 47.2 partial | 0 | Pipeline |
| [Carrier HBM](examples/design/carrier_hbm_decode.yaml) | 212.895 | 212.895 low / 210.992 high | 37.42 partial | 134.1 partial | 17.36 partial | 0 | Pipeline |
| [Board LPDDR5 prefill](examples/design/lpddr_prefill.yaml) | 3244.22 | 3244.22 low / 3244.11 high | 20.36 partial | 704.6 partial | 6.334 partial | 0 | Pipeline |
| [SRAM mesh](examples/design/sram_mesh_decode.yaml) | 2371.82 | 2371.82 | 2.627 partial | 8.4 partial | 2.038 partial | 0 | Pipeline |
| [Stitched SRAM wafer](examples/design/wafer_decode.yaml) | 75.3969 | 75.3969 | 9.165 partial | 96.15 partial | 5.619 partial | 0 | Pipeline |
| [Hierarchical package and board links](examples/design/package_scaleup_decode.yaml) | 296.144 | 296.144 low / 279.304 high | 207 partial | 134.1 partial | 103.2 partial | 0 | Memory |
| [HBM with bank-local staging](examples/design/staged_hbm_decode.yaml) | 213.86 | 213.86 low / 211.913 high | 27.32 partial | 134.1 partial | 7.385 partial | 0 | Pipeline |
| [Single-lane 100 Gb/s board path](examples/design/endpoint_range.yaml) | 317.54 | 317.54 low / 313.5 high | 29.4 partial | 216.5 partial | 14.87 partial | 0 | Pipeline |
| [Single-pool decode](examples/serving/decode.yaml) | 130.802 | 130.802 low / 126.461 high | 228.9 partial | 563.1 partial | 103.2 partial | 0 | Pipeline |
| [Prompt and generation pools](examples/serving/prefill_decode.yaml) | 80.9702 | 80.9702 low / 80.9587 high | 1017 partial | 1.094e+04 partial | 1598 partial | 0 | Pipeline |
| [HBM attention and SRAM feed-forward pools](examples/serving/attention_ffn.yaml) | 1318.04 | 1318.04 low / 1312.3 high | 45.86 partial | 144.7 partial | 64.13 partial | 0 | Pipeline |
| [Speculative serving](examples/serving/speculative.yaml) | 76.4077 | 76.4077 low / 76.1581 high | 56.52 partial | 1073 partial | 25.86 partial | 0 | Pipeline |
| [Opposite-edge HBM floorplan](examples/design/hbm_floorplan_decode.yaml) | 285.924 | 285.924 low / 270.202 high | 252.2 partial | 149.6 partial | 147.9 partial | 0 | Memory |
| [Opposite-edge HBM with faster on-die bus](examples/design/hbm_floorplan_fast_bus_decode.yaml) | 286.915 | 286.915 low / 271.035 high | 260.5 partial | 149.6 partial | 150.7 partial | 0 | Memory |
| [Same-edge HBM floorplan](examples/design/hbm_poor_floorplan_decode.yaml) | 196.959 | 196.959 low / 190.143 high | 265 partial | 149.6 partial | 157.4 partial | 0 | Memory |
| [Same-edge HBM with faster on-die bus](examples/design/hbm_poor_floorplan_fast_bus_decode.yaml) | 218.34 | 218.34 low / 209.025 high | 260.5 partial | 149.6 partial | 150.7 partial | 0 | Memory |
| [Rank-resolved Mixtral experts](examples/serving/mixtral_experts.yaml) | 72.7862 | 72.7862 | n/a | 484.9 partial | n/a | 0 partial | Pipeline |
| [128K context serving](examples/serving/long_context_128k.yaml) | 45.1126 | 45.1126 low / 45.0155 high | 112.1 partial | 732.7 partial | 66.51 partial | 0 | Pipeline |
| [1M context serving](examples/serving/long_context_1m.yaml) | 1.2168 | 1.2168 low / 1.21665 high | 156.3 partial | 6.844e+05 partial | 75.84 partial | 0 | Pipeline |
| [Mixed prefill and decode](examples/serving/mixed_traffic.yaml) | 563.498 | 563.498 low / 547.449 high | 187.3 partial | 451.2 partial | 110.3 partial | 0 | Pipeline |
| [Request distribution serving](examples/serving/request_distribution.yaml) | 222.16 | 222.16 low / 221.139 high | 218.2 partial | 562.2 partial | 130.1 partial | 0 | Pipeline |
| [Two-stage layer pipeline](examples/design/layer_pipeline_decode.yaml) | 670.748 | 670.748 low / 663.937 high | 61.66 partial | 391.6 partial | 32.61 partial | 0 | Pipeline |
| [LPDDR5 controller prefill](examples/design/lpddr_controller.yaml) | 3244.22 | 3244.22 low / 3244.11 high | 20.36 partial | 704.6 partial | 6.334 partial | 0 | Pipeline |
| [Serial dense training](examples/design/transformer_training.yaml) | 5426.03 | 5426.03 | 1.979 | 53.31 partial | 0.1844 partial | 0 | Pipeline |
| [Inkling-2-Mini decode](examples/design/inkling_2_mini_decode.yaml) | 157.445 | 157.445 low / 152.162 high | 225.2 partial | 703.7 partial | 78.24 partial | 0 | Pipeline |
| [Inkling-2-Mini prefill](examples/design/inkling_2_mini_prefill.yaml) | 615.927 | 615.927 low / 615.891 high | 327.2 partial | 7625 partial | 92.13 partial | 0 | Pipeline |
| [Qwen3-8B decode](examples/design/qwen3_8b_decode.yaml) | 156.004 | 156.004 low / 147.973 high | 344.7 partial | 815.1 partial | 160.6 partial | 0 | Pipeline |
| [Qwen3-8B prefill](examples/design/qwen3_8b_prefill.yaml) | 984.438 | 984.438 low / 984.369 high | 334.5 partial | 7.469e+04 partial | 160.7 partial | 0 | Pipeline |
| [Qwen4-35B-A3B decode](examples/design/qwen4_35b_a3b_decode.yaml) | 197.991 | 197.991 low / 190.121 high | 215.9 partial | 788 partial | 108.4 partial | 0 | Pipeline |
| [Qwen4-35B-A3B prefill](examples/design/qwen4_35b_a3b_prefill.yaml) | 762.521 | 762.521 low / 762.472 high | 314 partial | 1.437e+04 partial | 133.7 partial | 0 | Pipeline |
| [HBM projection pin](examples/design/hbm_mapping_decode.yaml) | 202.042 | 202.042 low / 194.112 high | 207.3 partial | 132.8 partial | 103.2 partial | 0 | Memory |

Kernel examples run one small op graph rather than a language model. They
report kernel calls per second, and the workload column names the graph and
its size. These rates are not comparable with the tokens/s above. The
transient HBM example reports its coupled operating point directly and
disables the estimate-range calculation.

| Example | Optimistic calls/s | Realistic calls/s | First access (µs) | Fill/drain (µs) | Hand-off (µs) | Dispatch (µs) | Largest known subtotal | Workload |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| [Causal attention from HBM](examples/design/causal_attention.yaml) | 283157 | 283157 low / 280210 high | 0.09091 partial | 0.6462 partial | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Independent clock groups](examples/design/clock_domains.yaml) | 197096 | 197096 | 0.006411 | 1.008 partial | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Host-launched causal attention](examples/design/host_dispatch.yaml) | 295034 | 295034 low / 295034 high | 0.01035 | 0.6462 partial | n/a | 0.09209 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [SRAM service switch](examples/design/marginal_switch.yaml) | 81380.2 | 81380.2 | n/a | n/a | n/a | 0 | n/a | streamed BF16 addition (1 op, 1 token per call) |
| [Rate-level A100 attention](examples/design/rate_a100_attention.yaml) | 257111 | 257111 low / 251123 high | 0.07799 | n/a | n/a | 3.76 | Memory | causal attention (3 ops, 16 tokens per call) |
| [Rate-level H200 SXM attention](examples/design/rate_h200_attention.yaml) | 7.03824e+06 | 7.03824e+06 low / 4.35459e+06 high | 0.0775 | n/a | n/a | 0 | Memory | causal attention (3 ops, 16 tokens per call) |
| [Rate-level SRAM attention](examples/design/rate_attention.yaml) | 5.8309e+06 | 5.8309e+06 | 0 partial | n/a | 0 partial | 0 | Memory | causal attention (3 ops, 16 tokens per call) |
| [Mixed rate-level compute and characterized SRAM](examples/design/rate_mixed_attention.yaml) | 28865 | 28865 | 0.002989 | 0.12 partial | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Leaf/spine collective](examples/design/leaf_spine_network.yaml) | 45937.1 | 45937.1 | 0.002056 partial | n/a | n/a | 0 | Memory | package collective transport (1 op, 1 token per call) |
| [Two-rank legacy collective](examples/design/network_pair_legacy.yaml) | 939850 | 939850 | 0 partial | n/a | n/a | 0 | Memory | two-rank collective transport (1 op, 1 token per call) |
| [Two-rank named collective](examples/design/network_pair_named.yaml) | 420875 | 420875 | 0 partial | n/a | n/a | 0 | Memory | two-rank collective transport (1 op, 1 token per call) |
| [On-die tagged SRAM cache](examples/design/on_die_tagged_cache.yaml) | 756962 | 756962 | 0.00394 | 0.6462 | n/a | 0 | Pipeline | two-column-panel GEMM (1 op, 1 token per call) |
| [Three-level package collective](examples/design/package_network.yaml) | 73562.5 | 73562.5 | 0.002056 partial | n/a | n/a | 0 | Memory | package collective transport (1 op, 1 token per call) |
| [HBM refresh at junction temperature](examples/design/hbm_temperature_refresh.yaml) | 105684 | 105684 | 0.06805 partial | 0.6462 partial | n/a | 0 | Pipeline | causal attention (3 ops, 16 tokens per call) |
| [Transient HBM](examples/design/hbm_transient.yaml) | Disabled | Disabled | n/a | n/a | n/a | n/a | n/a | causal attention (3 ops, 16 tokens per call) |
| [HBM pseudochannel striping](examples/design/hbm_striping.yaml) | 1.01449e+07 | 1.01449e+07 low / 6.42199e+06 high | 0.08377 partial | n/a | n/a | 0 | Memory | SRAM stripe order (1 op, 1 token per call) |
| [SRAM region striping](examples/design/sram_striping.yaml) | 7.15835e+06 | 7.15835e+06 low / 6.76512e+06 high | 0.06561 partial | n/a | n/a | 0 | Memory | SRAM stripe order (1 op, 1 token per call) |

The power delivery example sizes the on-die supply grid and package pads
for a causal attention kernel. It reports the grid result at the mapped
operating point: the worst grid drop, the DC drop check against its limit,
the supply current per active chip, and the decoupling capacitance that holds
the first droop within its budget.

| Example | Worst grid drop (mV) | DC drop check (mV) | DC drop limit (mV) | Supply current per chip (A) | First droop budget (mV) | First droop decap (nF) | Workload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [SRAM power delivery](examples/design/power_delivery.yaml) | 1.13 | 1.13 | 27.5 | 4.92 | 50 | 10 | causal attention (3 ops, 16 tokens per call) |

Run the [HBM refresh](examples/design/hbm_temperature_refresh.yaml),
[transient HBM](examples/design/hbm_transient.yaml), and [SRAM power delivery](examples/design/power_delivery.yaml)
examples to inspect their thermal and electrical operating points.

Each example reports operating clocks and unresolved fields. Serving examples report TTFT where applicable.
Fixed-time terms and available ranges use the same evaluator for every
hardware declaration. The Mixtral timing subtotals cover the first local
rank envelope. Its throughput covers the complete routed call.

The same entry point is available as `noblewoods.design.evaluate_config("decode.yaml")`. Optional circuit reproduction requires ngspice; the design command uses the packaged model coefficients.

## Limitations

- Results are model estimates for the described workload, routes and schedule. They are not measurements, and no example is a validated prediction of a specific product.
- Headline comparisons use 45 nm. Other process nodes are projections, labeled as such.
- Designs that use uncharacterized board or bridge endpoints, cache policies, carrier controllers or thermal paths rely on stated default budgets. The console and JSON list each assumption and the effect of changing it.
- Packaging and HBM4 configurations are exploratory. Their attachment geometry and inventory are trial values.
- Serving latency comes from the modeled schedule. Arrival and queueing delay appear only when a request mix and `schedule.simulation` are given.
- Some examples read model and tokenizer metadata from pinned Hugging Face revisions and need network access the first time. Use `--offline` after the metadata is cached.
- Thermal analysis is opt-in in version 0.2.1. A design gets HotSpot temperatures only when it states `thermal.model: hotspot` and HotSpot is installed. Otherwise no junction limit is applied. A stated `thermal.max_w_per_mm2` runs the power-density check, and the record names any input that check is missing.
- On the HotSpot path, a design within 5 C of a junction limit is solved on up to two finer meshes. If successive meshes differ by more than 1 C, or the finer solves exceed the solver budget, the design is reported unqualified instead of feasible. The budget is charged in projected solver seconds, not elapsed time, so every host and load reaches the same verdict.
- FIFO intake for vector units is a labelled datapath upper bound, not the mapped traffic. The evaluator charges direct-path FIFO service in sequence with the kernel, so a narrow crossing lengthens the step.
- The README tables are regenerated for 0.2.1. Compare them with 0.2.0's table with care: several 0.2.0 rows had not been regenerated on the 0.2.0 model.
- On designs with independent memory clocks, memory requests cross on a four-phase handshake whose lanes are sized for one request per clock but serve one request per handshake round, about 1/12 of the sized rate. Read streams bound by this control crossing (shown in the memory tables) are understated.
- The modeled chip clock tree has 62% less power and 17% less skew than routed CTS of the same die. Both gaps are outside the 15% that the tile trees meet. They are reported, not fitted.
- The full-stack reference (`examples/design/fullstack_reference.yaml`) is reported as unverified and publishes no energy. It has no row in the estimate table.
- The transient HBM example (`examples/design/hbm_transient.yaml`) is refused as infeasible: its copper link `logic_controller_to_bank` cannot hold the installed lane rate at the solved conductor temperature.
- Temperature-dependent logic energy is off. Cell energy characterization does not yet reproduce the reference library.
- The Gemmini mesh matrix backend is not in 0.2.1. Its BF16 meshes are not certified.
- `examples/design/qwen3_8b_prefill.yaml` and `examples/design/hbm_mapping_decode.yaml` take several minutes each to evaluate (4.5 to 7.5 minutes in our runs).
- Optional circuit reproduction needs ngspice. Optional backends (HotSpot, FasterCap, Ramulator, AccelForge) need their own installations. The design command uses the packaged coefficients otherwise.

## Coming in a follow-up release

These items are not in 0.2.1. They are planned for a follow-up release.

- Thermal analysis on by default. Designs whose joint heat is not yet solved will publish rates under an assumed JESD51 package boundary instead of being withheld.
- The Gemmini mesh matrix backend.
- Two-pass clock-crossing sizing from mapped operand traffic.
- The falling-energy window and a temperature sweep of logic energy.
- Examples whose HBM is clocked apart from the logic die will no longer pin one shared clock, so their clock-domain crossings are charged.
- The GPU work-group tile edge in the training and GPU path.

Noble Woods is released under the MIT License. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).
