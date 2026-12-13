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

**Clock domains and dispatch.** Independent clock groups run at their qualified ceilings. Host-launched work charges the declared launch path.

```bash
noblewoods design examples/design/clock_domains.yaml
noblewoods design examples/design/host_dispatch.yaml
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

**Serving.** Serving graphs place prompt and generation stages, attention and feed-forward stages, or speculative stages on separately provisioned pools. Request mixes, latency targets and long contexts are supported.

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

**Estimate ranges.** Each design reports an optimistic estimate and realistic low and high cases that add first access, fill and drain, hand-off and dispatch time. See [estimate ranges](docs/backends/ESTIMATE_RANGES.md).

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
additions at the optimistic clocks. Prefill throughput counts prompt tokens.

| Example | Optimistic tokens/s | Realistic tokens/s | First access (µs) | Fill/drain (µs) | Hand-off (µs) | Dispatch (µs) | Largest known subtotal |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| [Lateral HBM3](examples/design/hbm_decode.yaml) | 553.553 | 553.553 low / 493.987 high | 252.8 partial | 134.1 partial | 135.8 partial | 0 | Memory |
| [Direct-bonded DRAM](examples/design/direct_dram_decode.yaml) | 43.1198 | 43.1198 | 112.3 partial | 134.1 partial | 47.2 partial | 0 | Pipeline |
| [Carrier HBM](examples/design/carrier_hbm_decode.yaml) | 31.2964 | 31.2964 low / 31.2589 high | 35.98 partial | 134.1 partial | 17.36 partial | 0 | Pipeline |
| [Board LPDDR5 prefill](examples/design/lpddr_prefill.yaml) | 656.12 | 656.12 low / 656.116 high | 20.58 partial | 673.6 partial | 6.587 partial | 0 | Pipeline |
| [SRAM mesh](examples/design/sram_mesh_decode.yaml) | 1048.33 | 1048.33 | 2.332 partial | 8.4 partial | 1.842 partial | 0 | Pipeline |
| [Stitched SRAM wafer](examples/design/wafer_decode.yaml) | 31.3615 | 31.3615 | 9.165 partial | 76.46 partial | 5.619 partial | 0 | Pipeline |
| [Hierarchical package and board links](examples/design/package_scaleup_decode.yaml) | 36.8774 | 36.8774 low / 36.5882 high | 207 partial | 134.1 partial | 103.2 partial | 0 | Memory |
| [HBM with bank-local staging](examples/design/staged_hbm_decode.yaml) | 32.0175 | 32.0175 low / 31.9735 high | 27.32 partial | 134.1 partial | 7.385 partial | 0 | Pipeline |
| [Single-lane 100 Gb/s board path](examples/design/endpoint_range.yaml) | 29.4422 | 29.4422 low / 29.4071 high | 29.4 partial | 195.8 partial | 14.87 partial | 0 | Pipeline |
| [Causal attention from HBM](examples/design/causal_attention.yaml) | 1.95454e+06 | 1.95454e+06 low / 1.94571e+06 high | 0.09091 partial | 0.6462 partial | n/a | 0 | Pipeline |
| [Independent clock groups](examples/design/clock_domains.yaml) | 375910 | 375910 | 0.006411 | 1.008 partial | n/a | 0 | Pipeline |
| [Host-launched causal attention](examples/design/host_dispatch.yaml) | 1.99937e+06 | 1.99937e+06 low / 1.99937e+06 high | 0.01035 | 0.6462 partial | n/a | 0.09209 | Pipeline |
| [Single-pool decode](examples/serving/decode.yaml) | 17.0576 | 17.0576 low / 16.9784 high | 228.9 partial | 563.1 partial | 103.2 partial | 0 | Pipeline |
| [Prompt and generation pools](examples/serving/prefill_decode.yaml) | 22.0946 | 22.0946 low / 22.094 high | 1017 partial | 9693 partial | 1.978e+04 partial | 0 | Hand-off |
| [HBM attention and SRAM feed-forward pools](examples/serving/attention_ffn.yaml) | 183.346 | 183.346 low / 183.223 high | 45.79 partial | 144.7 partial | 79.52 partial | 0 | Pipeline |
| [Speculative serving](examples/serving/speculative.yaml) | 8.98293 | 8.98293 low / 8.97947 high | 56.52 partial | 659.3 partial | 25.86 partial | 0 | Pipeline |
| [Opposite-edge HBM floorplan](examples/design/hbm_floorplan_decode.yaml) | 39.0137 | 39.0137 low / 38.71 high | 252.2 partial | 149.6 partial | 147.9 partial | 0 | Memory |
| [Opposite-edge HBM with faster on-die bus](examples/design/hbm_floorplan_fast_bus_decode.yaml) | 41.3477 | 41.3477 low / 41.0063 high | 260.5 partial | 149.6 partial | 150.7 partial | 0 | Memory |
| [Same-edge HBM floorplan](examples/design/hbm_poor_floorplan_decode.yaml) | 36.1202 | 36.1202 low / 35.8843 high | 265 partial | 149.6 partial | 157.4 partial | 0 | Memory |
| [Same-edge HBM with faster on-die bus](examples/design/hbm_poor_floorplan_fast_bus_decode.yaml) | 40.2707 | 40.2707 low / 39.9472 high | 260.5 partial | 149.6 partial | 150.7 partial | 0 | Memory |
| [Rank-resolved Mixtral experts](examples/serving/mixtral_experts.yaml) | 72.7862 | 72.7862 | n/a | 484.9 partial | n/a | 0 partial | Pipeline |
| [SRAM service switch](examples/design/marginal_switch.yaml) | 81380.2 | 81380.2 | n/a | n/a | n/a | 0 | Dispatch |
| [Rate-level A100 attention](examples/design/rate_a100_attention.yaml) | 4.11377e+06 | 4.11377e+06 low / 4.01797e+06 high | 0.07799 | n/a | n/a | 3.76 | Dispatch |
| [Rate-level H200 SXM attention](examples/design/rate_h200_attention.yaml) | 1.12612e+08 | 1.12612e+08 low / 6.96735e+07 high | 0.0775 | n/a | n/a | 0 | Memory |
| [Rate-level SRAM attention](examples/design/rate_attention.yaml) | 9.32945e+07 | 9.32945e+07 | 0 partial | n/a | 0 partial | 0 | Memory |
| [Mixed rate-level compute and characterized SRAM](examples/design/rate_mixed_attention.yaml) | 461840 | 461840 | 0.002989 | 0.12 partial | n/a | 0 | Pipeline |
| [128K context serving](examples/serving/long_context_128k.yaml) | 45.1126 | 45.1126 low / 45.0155 high | 112.1 partial | 732.7 partial | 66.51 partial | 0 | Pipeline |
| [1M context serving](examples/serving/long_context_1m.yaml) | 1.2168 | 1.2168 low / 1.21665 high | 156.3 partial | 6.844e+05 partial | 75.84 partial | 0 | Pipeline |
| [Mixed prefill and decode](examples/serving/mixed_traffic.yaml) | 563.498 | 563.498 low / 547.449 high | 187.3 partial | 451.2 partial | 110.3 partial | 0 | Pipeline |
| [Request distribution serving](examples/serving/request_distribution.yaml) | 222.16 | 222.16 low / 221.139 high | 218.2 partial | 562.2 partial | 130.1 partial | 0 | Pipeline |
| [Two-stage layer pipeline](examples/design/layer_pipeline_decode.yaml) | 59.1842 | 59.1842 low / 59.1307 high | 61.66 partial | 391.6 partial | 32.61 partial | 0 | Pipeline |
| [Leaf/spine collective](examples/design/leaf_spine_network.yaml) | 45275.6 | 45275.6 | 0.002056 partial | n/a | n/a | 0 | Memory |
| [LPDDR5 controller prefill](examples/design/lpddr_controller.yaml) | 656.12 | 656.12 low / 656.116 high | 20.58 partial | 673.6 partial | 6.587 partial | 0 | Pipeline |
| [Two-rank legacy collective](examples/design/network_pair_legacy.yaml) | 939850 | 939850 | 0 partial | n/a | n/a | 0 | Memory |
| [Two-rank named collective](examples/design/network_pair_named.yaml) | 420875 | 420875 | 0 partial | n/a | n/a | 0 | Memory |
| [On-die tagged SRAM cache](examples/design/on_die_tagged_cache.yaml) | 628103 | 628103 | 0.00394 | 0.6462 | n/a | 0 | Pipeline |
| [Three-level package collective](examples/design/package_network.yaml) | 71880.6 | 71880.6 | 0.002056 partial | n/a | n/a | 0 | Memory |
| [Serial dense training](examples/design/transformer_training.yaml) | 959.847 | 959.847 | 1.599 | 52.02 partial | 0.1698 partial | 0 | Pipeline |
| [Inkling-2-Mini decode](examples/design/inkling_2_mini_decode.yaml) | 157.445 | 157.445 low / 152.162 high | 225.2 partial | 703.7 partial | 78.24 partial | 0 | Pipeline |
| [Inkling-2-Mini prefill](examples/design/inkling_2_mini_prefill.yaml) | 615.927 | 615.927 low / 615.891 high | 327.2 partial | 7625 partial | 92.13 partial | 0 | Pipeline |
| [Qwen3-8B decode](examples/design/qwen3_8b_decode.yaml) | 156.004 | 156.004 low / 147.973 high | 344.7 partial | 815.1 partial | 160.6 partial | 0 | Pipeline |
| [Qwen3-8B prefill](examples/design/qwen3_8b_prefill.yaml) | 984.438 | 984.438 low / 984.369 high | 334.5 partial | 7.469e+04 partial | 160.7 partial | 0 | Pipeline |
| [Qwen4-35B-A3B decode](examples/design/qwen4_35b_a3b_decode.yaml) | 197.991 | 197.991 low / 190.121 high | 215.9 partial | 788 partial | 108.4 partial | 0 | Pipeline |
| [Qwen4-35B-A3B prefill](examples/design/qwen4_35b_a3b_prefill.yaml) | 762.521 | 762.521 low / 762.472 high | 314 partial | 1.437e+04 partial | 133.7 partial | 0 | Pipeline |

The mapping and striping examples report the same timing cases for their selected physical paths.

| Example | Optimistic tokens/s | Realistic tokens/s |
| --- | ---: | ---: |
| [HBM projection pin](examples/design/hbm_mapping_decode.yaml) | 32.5378 | 32.5378 low / 32.3111 high |
| [HBM pseudochannel striping](examples/design/hbm_striping.yaml) | 5.98975e+06 | 5.98975e+06 low / 4.4624e+06 high |
| [SRAM region striping](examples/design/sram_striping.yaml) | 5.03342e+06 | 5.03342e+06 low / 4.62542e+06 high |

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
- Version 0.2.0 does not include several models that are still being validated: temperature-adjusted static power with HotSpot as the default thermal model, FIFO stream-rate wire holding, whole-chip OpenROAD assembly, chip-level clock trees, per-stream link coupling, the full-stack reference example and GPU training validation. They are planned for a later version.
- Optional circuit reproduction needs ngspice. Optional backends (HotSpot, FasterCap, Ramulator, AccelForge) need their own installations. The design command uses the packaged coefficients otherwise.

Noble Woods is released under the MIT License. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).
