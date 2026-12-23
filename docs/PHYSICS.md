# Physics reference: what each number in a run stands on

Use this page to decide how far to trust a reported number. For each boundary and term it gives the model and its
equation, the source and class of its constants, how it was checked and the error, the chip-spec knobs that move it,
and its known limits.

**Source classes**

- **Characterized**: our own OpenROAD, OpenRAM, ngspice, FasterCap, HotSpot or gate-level runs on NanGate45/FreePDK45
  or ASAP7.
- **Published**: a paper, datasheet or standard, quoted in the named file.
- **Derived**: arithmetic on the above.
- **Assumption**: labelled, with a range where one exists.

The per-constant ledger, with hand checks and gaps, is `design_constants` in
[data/techpacks/freepdk45.yaml](../data/techpacks/freepdk45.yaml).

**†** marks a result from a recorded study whose raw data is not in this repository. Treat it as a report, not as
evidence you can re-check here. System-level results are for Qwen4-35B-A3B decode at 4,096 context, held at 25 °C, with
AccelForge at engine behaviour version 6, on the `nw45_final_general` chip unless stated.

**How a step is assembled.** Each operation's time is the maximum over its terms (array, vector unit, each memory level
and link it touches). The step is the sum over operations. Energy is per-operation dynamic energy plus background power
times step time:

```
t_op = max_b t_b        t_b = bytes_b / BW_b
E_token = (sum_ops sum_b bytes_b e_b + sum_u ops_u e_u + P_static t_step) / tokens
```

On `nw45_vlsr` with Qwen4-35B-A3B at batch 1, clocks, leakage and HBM standby are about half of a token's energy.

## 1. Compute

| term | model and equation | numbers from | check and error | knobs | limits |
|---|---|---|---|---|---|
| Matrix arrays (`compute:mxu`) | Gemmini weight-stationary systolic mesh, 64×64 int8 (bf16 64×32). Per tile with pipelined folds `max(M, L)` cycles, `L = 64 / rows_per_cycle`; fill and drain `F = (R-1)+(C-1) = 126` once per run of folds. Energy = MACs × pJ/MAC + stationary writes × pJ/write + idle clock per cycle. | Routed 8×8 blocks with zero-delay switching activity on recorded operands, so glitch power is left out: int8 1.150, bf16 7.994 pJ/MAC ([characterized](../data/openroad/nangate45_gemmini_blocks.json)). Timing defaults from the Gemmini RTL ([vlsr/logic.py](../vlsr/logic.py)). 16-row broadcast load: hand-designed circuit ([record](../vlsr/chipspec/data/ch4_hand_022.json)). | Cycle counts against hand derivations (`tests/test_gemmini_defaults.py`). No silicon. | `compute.arrays`: `count`, `weight_load.rows_per_cycle`, `fold`, `accumulator` | The ungated idle clock, 10,895 pJ per array per cycle, is labelled known-unrealistic; `power.clock_gating` removes most of it. |
| Vector lanes (`compute:vpu`) | FPnew lanes: results/cycle and pJ/op per instruction class; an operation's time is the maximum over its classes of count / (rate × clock). | Routed FPnew bank: fma 24.8, add 22.1, mul 22.9 pJ/op ([characterized](../data/openroad/nangate45_fpnew_characterization.json)). | Published 45 nm cross-checks in [VECTOR.md](backends/VECTOR.md). | `compute.vector`: `lanes`, `banks_per_array` | One 4-lane bank replicated per array; no SIMD beyond the bank. |
| Divide, square root | FPnew iterative unit, 2 per 4-lane bank, 12-cycle issue: 5.33 results/cycle for the chip's 64 units. | div 114.7, sqrt 126.8 pJ/op (same file). | Issue interval measured in gate-level simulation. | `banks_per_array`; `special_units.sfu` takes over reciprocals | Often the binding unit on models heavy in reciprocals and norms. |
| Exp unit | One pipelined exp per lane: 1 issue/cycle, fixed latency. | [Gate-level netlist record](../vlsr/chipspec/data/ch4_exp_unit.json) (characterized). | Bit-exact cases in the same file. | `compute.special_units.exp_unit: measured` | Replacing it with the SFU's exp2 costs 2.0 to 2.7 % tok/s. |
| Special-function unit (SFU) | Table plus linear interpolation (Oberman and Siu, ARITH-17, 2005): reciprocal, reciprocal square root, log2, exp2. 11 stages, one result per cycle. | Routed on NanGate45: 8,517 µm², 9 to 12 pJ/op ([sign-off and numerics](../physical/openroad/sfu/README.md), characterized). | Closes at three corners (slow setup +2 ps); 454,364 vectors bit-exact in SDF-annotated simulation. A linear log2 alone flips 3,256 of 4,500 Gumbel draws at a 248k vocabulary; with a series near 1, none. | `compute.special_units.sfu: measured`; `choices.sampling` | Not IEEE-exact; no other functions. |
| Contraction mapper | AccelForge (pinned) maps each GEMM onto the declared dataflow; the analytic mapper applies the hand rule above. | [accelforge.py](../vlsr/mappers/accelforge.py), [builtin.py](../vlsr/mappers/builtin.py) | The two agree within 1 % tok/s on Qwen4-35B-A3B (batch 1 and 16); on Qwen3-8B at batch 1 the analytic mapper is 25 % lower. | `options.mapper` | Compare results only between runs that used the same mapper. |

## 2. On-die memory and wires

| term | model and equation | numbers from | check and error | knobs | limits |
|---|---|---|---|---|---|
| SRAM (local, shared) | OpenRAM macros: energy per bit accessed, leakage per bit against temperature, area per MiB; time = bytes / port bandwidth. | OpenRAM FreePDK45: local 0.220 / 0.243, shared 0.406 / 0.428 pJ/bit read / write (characterized). | Energy from ngspice where OpenRAM's SPICE finished, otherwise the analytical value scaled by a fitted ratio, worst leave-one-out error 44 % read and 83 % write ([OPENRAM.md](backends/OPENRAM.md)). | `overrides: hardware.tiers.<tier>.size`; `memory.placement` | SRAM leakage is labelled known-unrealistic (VTL cells). There is no ASAP7 SRAM energy table; 7 nm scales the 45 nm values. |
| Controller-to-bank bus (`link:logic_controller_to_bank`) | Repeated full-swing wire: `E = (a/2) V² [c L + (1+γ) C0 (n k + 1) + C_D]`; lanes limited by tracks; clocked with the arrays. | ngspice on FreePDK45 with NanGate45 repeaters: 0.440 pJ/bit at 7.25 mm (characterized); 51,232 M8 lanes, 2.04 TB/s. | Hand energy 9.2 % below ngspice (short-circuit current). Delay-optimal M8: hand 25.9 ps/mm, searched 28.6 ps/mm ([INTERCONNECT.md](INTERCONNECT.md)). | `floorplan`: `controller_length_mm`, `bus_clock_ratio`; `memory.hbm.bank_mapping` | The core-rate clock is a modelling choice, not a wire limit: the same wire runs at twice the core clock for 4 % more energy per bit ([data](../data/derivations/bus_clock_options.json)). |
| On-die network | Energy per flit per hop, wire plus router; `E_mesh / E_bus = 1 + (E_hop / e_wire) / s`. | Our routed router: 235 fJ/bit/hop † (characterized). | Against Piton silicon (IBM 32 nm, HPCA 2018): fixed energy per flit matches; energy per toggled bit is **18 to 58 % low** †. | fabric designs | The router lacks roughly 100 fJ per toggled bit †. |
| Wire R and C | Per mm by layer, from LEF and field solves. | 45 nm M8: 188 Ω/mm, 157 fF/mm ([FasterCap](../data/fastercap/beol_nangate45.json)). 7 nm: ASAP7 M6 to M8 ([PROCESS_NODES.md](PROCESS_NODES.md)). | 45 → 7 nm scaling within ±7 % for a 14.5 mm bus and a hybrid bond. | `process.node` | Wires between the 4×4 meshes of the 7 nm tiling are not priced. |

## 3. HBM

| term | model and equation | numbers from | check and error | knobs | limits |
|---|---|---|---|---|---|
| Device energy (`memory:hbm`) | DRAMPower-style core and I/O terms from IDD/IPP currents per command (activate, read, write, precharge), per access mix ([DRAM_ENERGY.md](DRAM_ENERGY.md)). | HBM3 estimated currents scaled to HBM4's 32 channels (assumption), implying 2.1 to 4.3 pJ/bit. Interface 2,048 DQ × 8 Gb/s, JESD270-4 (published). | None against HBM4 silicon; vendors publish no currents. | `memory.hbm.generation`, `stacks` | HBM4 energy is an estimate. |
| Service rate | Bank and column timing per pseudochannel (tCCD, tRRD, tFAW, refresh) and the controller burst port; delivered = min(pins, timed rate). | [vlsr/dram_timing.py](../vlsr/dram_timing.py), [dram_timing.yaml](../vlsr/presets/memory/dram_timing.yaml) (design budgets, assumption). | The default column cadence (tCCD_S 2.0 ns) holds the stream to 45 % of the pins †. | `memory.hbm.column_spacing: jedec_hbm3`, `controller_slice: 2x_burst` | The 2.0 ns budget is a design assumption, not a JEDEC number. |
| Controller (`memory_controller:hbm`) | Analytic controller: dynamic pJ/bit and standby W per channel; area per 64-bit channel. | Assumption: 3.28 W standby for two stacks. | None. | `controller_slice`; wide I/O changes the channel count | Controller area caps wide I/O. |
| Standby and refresh | IDD2N standby per pseudochannel and refresh charge per tREFI; the refresh interval shortens with temperature ([DRAM_TEMPERATURE.md](DRAM_TEMPERATURE.md)). | HBM3 currents scaled to HBM4: 21.6 W for two stacks (assumption). | None against HBM4. | `thermal`; `memory.hbm.wide_io` | How wide-I/O standby scales with pin count is an assumption, and it decides the wide-I/O result. |
| Power states | Power-down and self-refresh as ratios of standby, with entry and exit times, applied to idle stretches of the schedule. | Three labelled estimates ([power_modes.json](../vlsr/chipspec/data/power_modes.json)); no vendor publishes HBM3/4 state currents. | The choice of estimate moves the saving from 1 % to 23 % of J/token. | `power.dram_states` | Stacks and channels are one level; no per-channel states. |
| Weight prefetch | Prefetch into SRAM hides latency, never HBM energy; wasted bytes are (1-h)/h per useful byte at hit rate h. | [Derivation](predictions/weight_prefetch_speculation.md) | Hides 22.5 µs of a 125.6 ms step (same file). | `choices.weight_prefetch` | |

## 4. Package links and packaging

| term | model and equation | numbers from | check and error | knobs | limits |
|---|---|---|---|---|---|
| HBM attachment, 2.5D RDL | Full-swing lane: `E = (a/2) C_tot V² + driver`; lossy line with FasterCap RLGC and microbumps; ESD adds `(a/2) V² · 2 C_ESD` ([ESD.md](ESD.md)). | ngspice: 0.250 pJ/bit at 4 mm, 8 Gb/s (characterized). | Hand 0.189 pJ/bit for the wire and pads alone (24 % low), 0.234 with the driver. | `package.kind`, `package.technology` | Published PHY energies are 1.3× to 101× the bare lane: a PHY's clocking, serializers and receivers are not in it. |
| Microbump, hybrid bond | The same lane model with the contact's pad capacitance. | ngspice: microbump 2.57 to 3.01 fJ/bit (40 to 55 µm), hybrid bond 3.75 fJ/bit (9 µm, 5 V ESD) (characterized). | Hand 12 to 13 % low. | `package.kind: microbump_3d`, `hybrid_bond_3d` | |
| Packaging technologies | Presets from organic C4 to wafer-scale: geometry → lane energy, power-delivery share, temperature. | [Published quotes](../data/packaging/technologies.json); [our ngspice and HotSpot](../data/packaging/link_physics.json). | A hybrid-bonded stack runs 12.85 K cooler than a microbump stack at the same power. | `package.technology` | See [PACKAGING_TECHNOLOGIES.md](PACKAGING_TECHNOLOGIES.md) for which presets can carry HBM. |
| Stacked-DRAM bank route | Manhattan distance from each bank to the nearest footprint plus half a bank cell, priced by the bus model. | [vlsr/stacked_delivery.py](../vlsr/stacked_delivery.py) | Geometry against hand values (`tests/test_stacked_delivery.py`). | `memory.hbm.bank_mapping`; a stated `floorplan.controller_length_mm` overrides it | With two stacks, half the banks are not under memory, so the bank-local route can exceed the 2.5D one. |
| Wide I/O | Signals from the footprint: `floor64(sites × f × (1 - P/G share))`; delivered = min(pins, core). | [vlsr/wide_io.py](../vlsr/wide_io.py), sources in its docstring (JESD270-4; Lee et al., TACO 2015; Niu et al., ISSCC 2022). | Pin and power/ground counts against hand values (same test file). | `memory.hbm.wide_io` | Core bandwidth beyond HBM4's is an extrapolation; standby per lane is an assumption. |

## 5. Power delivery, clock, leakage and heat

| term | model and equation | numbers from | check and error | knobs | limits |
|---|---|---|---|---|---|
| Power delivery | Static IR drop of the on-die grid (metal1/4/7 stripes and vias) and the power/ground pad count for a drop budget; grid loss `I²R` charged per step. | OpenROAD-flow-scripts grid strategy, NanGate45 LEF sheet resistance ([POWER_DELIVERY.md](POWER_DELIVERY.md)); grid loss 8.2e-5 Ω (assumption). | Explicit-mesh ngspice checks in the same document. 25.4 mV collapse for a 9 µm bond against a 27.5 mV budget. | `package.technology` | Static only: no dynamic droop. |
| Clock and power gating | Idle clock charged every cycle, `E = E_idle [g (b + (1-b) r) + (1-g)]` with gating; power gating of idle stretches longer than the break-even; DVFS of array kernels with slack. | Routed blocks' idle capture; clock gate 5.3 fJ, power-gate header 8.51 nJ wake and 104-cycle break-even (ngspice). | J/token at batch 1 / 16: clock gating -23 / -29 %, with power gating -30 / -38 %. A model result, not a silicon check. | `power`: `clock_gating`, `power_gating`, `dvfs` | Power gating and DVFS are exclusive per run. |
| Leakage and temperature | Per-component laws evaluated at each block's solved or fixed temperature: logic up to ×1.43 at 50 °C and ×2.18 at 85 °C against 25 °C; SRAM relative to 50 °C. | [Logic](../data/openroad/logic_temperature_leakage.json), [SRAM](../data/openram/temperature_leakage.json) (characterized); [vlsr/thermal_leakage.py](../vlsr/thermal_leakage.py). | Fixed-point test against hand values (`tests/test_thermal_fixed_junction.py`). | `thermal` | Laws are sampled from 25 to 85 °C; a block outside that range refuses the point. |
| Thermal, full physics | HotSpot 7.0 (pinned commit plus patches, SuperLU) on a stack generated from the declared dies, memory placement and cooler, coupled with leakage, energy repricing and DRAM refresh until temperatures agree. | [HOTSPOT.md](backends/HOTSPOT.md); reference air cooler `air_hotspot_ref`. | 1D column against hand series resistance: at most 0.011 K. 3D spreading against an exact Fourier solution: 1.2 to 1.4 %, converging with resolution. | `thermal: {mode: solved}` (default), `package.kind` | The solve has a fixed work budget; a stack that exceeds it is reported as unqualified. |
| Thermal, fast mode | Every die held at `junction_c`; leakage, energy and refresh priced there. | `fixed_state` in [vlsr/backends/hotspot.py](../vlsr/backends/hotspot.py) | 0.3 % lower J/token than full physics at batch 1, same tok/s †. | `thermal: {mode: fixed, junction_c: 25}` | Cannot refuse a hot point. |

## 6. Beyond one chip

| term | model and equation | numbers from | check and error | knobs | limits |
|---|---|---|---|---|---|
| Chip to chip in a package | Package network levels (ring, UCIe-class lanes at a stated rate and reach); collectives as alpha-beta per level; tensor parallelism splits heads and experts and replicates the rest ([PACKAGE_NETWORKS.md](PACKAGE_NETWORKS.md)). | UCIe Hot Chips 2023 tutorial (published); lane physics derived ([chiplets_4x.yaml](../examples/design/packaging/chiplets_4x.yaml)). | None against hardware. | `package.kind: interposer_4chip`, `chiplets_4x` | Tensor parallelism only; the endpoint add rate is a trial allocation. |
| Scale-up (NVLink, NVSwitch) | Per level `t = a0 + a1 (g-1) + bytes / (η B)`; ring, tree or in-switch reduction. | NVLink terms fitted on nccl-tests with 2 and 4 A100s; NVSwitch from the Hot Chips 34 talk ([components.yaml](../data/rack/components.yaml)). | Held-out 3-GPU points: 10 % median, 44 % worst ([check](../data/rack/a100_nccl_check.json)). Layer all-reduces match the simulator's own TP=2 run within 1 % (`tests/test_rack.py`). | `vlsr rack --topology --strategy --algorithm --gpus` | NVSwitch power, the 72-GPU switch count and latency beyond 3 peers are assumptions or extrapolations ([rack_audit.md](rack_audit.md)). |
| Scale-out, copper | Channel insertion loss, pulse response and IEEE COM; energy `E = a + b L` in pJ/bit against dB. | [25 published links](../data/serdes/sourced_links.json), 13 with a stated loss used in the fit: 0.644 + 0.055 pJ/bit/dB ([fit](../data/serdes/loss_energy_fit.json)). | Held-out 29 % median, 48 % worst (6 links). Passive copper at 200 Gb/s per lane reaches 1.48 m with 4+4 dB hosts, 0.98 m with 6+6, 0.47 m with 8+8 ([reach](../data/serdes/reach_crossover.json)). | rack topology | The bottom-up layered SerDes model failed its held-out check (53 % median) and is kept only as a decomposition ([record](../data/serdes/layered_prediction.json)). |
| Scale-out, optics | Device link budget: laser, modulator and heater, couplers, photodiode and TIA, two host-to-engine electrical hops. | Published devices and engines: 5.4 to 5.9 pJ/bit per co-packaged link ([budget](../data/serdes/reach_crossover.json)). | Sourced parts explain only 20 to 28 % of three published engines or modules ([validation](../data/serdes/optical_validation.json)). | rack topology | Optics starts where copper's reach ends (2.1 against 5.7 pJ/bit there), not where the energies cross. |
| Switches | Power for the whole switch or per used port; latency per hop. | [components.yaml](../data/rack/components.yaml) (each constant sourced or labelled). | None. | `vlsr rack` options | Installed lanes burn idle power for the whole step; switch power dominates J/token at rack scale. |

## 7. Process nodes, yield and cost

| term | model and equation | numbers from | check and error | knobs | limits |
|---|---|---|---|---|---|
| Node scaling | 45 nm characterized; 7 nm anchored on routed ASAP7 blocks and the ASAP7 circuit port, with scaling rules elsewhere; 5 and 3 nm by rules alone. Each run lists every value's basis under `process`. | Foundry IEDM papers and IRDS ([PROCESS_NODES.md](PROCESS_NODES.md)). | Rules against ASAP7 at 7 nm: wires and bonds ±7 %; energy per operation 10 to 38 % low; idle clock 46 to 48 % low; logic area 44 to 45 % low; leakage 6 to 10× low. | `process.node`, `clock.basis` | 5 and 3 nm are predictive, with no foundry data. The 7 nm 64×64 array is a 16×16 tiling of the routed 4×4 mesh. |
| Yield and cost | Negative-binomial yield; $/good die = wafer price / (gross dies × yield); package = (dies + test + HBM + interposer + assembly) / assembly yield. | Every input a low / central / high range with its source ([DOLLAR_MODEL.md](DOLLAR_MODEL.md)). | Against [hand calculations](DOLLAR_MODEL_hand.md), not prices paid. | `process.node`; die area through the chip | Published estimates, not contract prices. |

## 8. GPU presets

| term | model | numbers from | check and error | limits |
|---|---|---|---|---|
| A100 step | Preset with sourced rates; launch cost and GEMM efficiency fitted on half of LLMCompass's A100 measurements; a per-kernel ramp for CUDA graphs. | [a100_class.yaml](../examples/chips/a100_class.yaml), [a100_vllm_graph.yaml](../examples/chips/a100_vllm_graph.yaml) | Qwen3.5-2B decode under vLLM, predictions committed before the run: six held-out points, 2.5 % median, 7.2 % worst. The earlier set, predicted before its profiles were used for calibration: 12.9 % median, 43.5 % worst ([data](../data/validation/a100_vllm_graph.json)). | One model on one GPU. Matrix timing is covered in [A100_MATCH.md](backends/A100_MATCH.md). |
| A100 energy | Idle 78.6 W and HBM 3.59 pJ/bit published (HBM2 values applied to HBM2e); one on-die constant fitted. | [System file](../examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml), each value with its source | Held-out 3.9 % median, 7.6 % worst with the measured step time †. | The fitted constant absorbs all on-die movement; it cannot be split between L2, shared memory and SMs. |
| B300 | B200 preset with B300 corrections and per-kernel terms measured on one B300. | [b300_class.yaml](../examples/chips/b300_class.yaml) and its base's `source:` fields | 34 graph-timed kernels: 1.33× geometric-mean error, 1.17× median ([reproduction](../repro/README.md)). | The chip spec carries no energy model. |

## What is validated and what is not

**Checked against measurement:** A100 decode step time and energy, A100 collectives up to four GPUs, B300 kernel times,
and on-die network energy against Piton silicon, with the gap stated.

**Checked against simulation or standards tools:** 45 nm circuits against SPICE and layout, the SFU at three corners,
copper reach against the official IEEE COM code.

**Not validated:** every accelerator system number (no silicon exists), 5 and 3 nm (published anchors only), racks
beyond a four-GPU board, optics beyond published papers, and the bottom-up SerDes model, which failed its check.
