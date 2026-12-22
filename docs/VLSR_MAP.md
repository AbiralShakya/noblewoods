# VLSR layer map: from the wire to the rack

What a model's token costs, in seconds and in joules, at every layer it touches. Each section gives the question, the
equations to derive it by hand, the engine module that computes it, and what the model finds. Sources, errors and limits
for each term are in [PHYSICS.md](PHYSICS.md).

**Thesis.** A token's cost is set by one boundary at a time, and the binding boundary moves as you scale: vector units
and always-on clocks in a small 45 nm design, then on-die bandwidth and the HBM stack as compute is added, then switches
and the network across chips. Time, money and area spent on a boundary that is not binding buy almost nothing.

**Conditions.** Unless stated, results are Qwen4-35B-A3B decode at 4,096 context, every die held at 25 °C, AccelForge
mapper, engine behaviour version 6, on specs from the [chip catalog](../examples/chips/README.md). They are model
outputs; no accelerator here has been built. To reproduce a point:

```bash
vlsr run examples/chips/qwen4_35b_a3b_config.json CHIP.yaml --batch 1,16 --context 4096 --exact
```

Specs without a `thermal:` line need `thermal: {mode: fixed, junction_c: 25}` added to match these numbers. **†** marks
a recorded study whose raw data is not in this repository.

| chip | what it is | batch 1 tok/s | batch 1 J/token | batch 16 tok/s | batch 16 J/token |
|---|---|---:|---:|---:|---:|
| `nw45_final_general` | 45 nm, 8 arrays, 128 vector lanes, 2 HBM4 stacks | 142.9 | 0.546 | 206.6 | 0.345 |
| `nw45_sfu` | plus the special-function unit | 157.6 | 0.507 | 237.4 | 0.308 |
| `nw45_balanced` | four vector banks per array, SFU with exp | 229.2 | 0.399 | 472.8 | 0.187 |
| `nw45_vlsr` | eight vector banks per array, 2× bus clock, faster HBM timing, clock and power gating | 331.6 | 0.260 | 624.0 | 0.123 |
| `nw7` | `nw45_sfu` at 7 nm (predictive) | 157.7 | 0.277 | 237.4 | 0.155 |
| `nw7_filled` | 7 nm, die filled with 24 arrays (predictive) | 228.6 | 0.273 | 540.7 | 0.110 |
| `nw7_vlsr` | `nw45_vlsr` at 7 nm (predictive) | 363.3 | 0.167 | 655.8 | 0.074 |

---

## 0. The roofline, extended

- **Question:** for one step, what are the time floor and the energy floor at every boundary, and how far is the real
  step from each?
- **Equations:** `t_floor,b = bytes_b / BW_b`; `E_floor,b = bytes_b × e_b`; compute floors `FLOPs_u / peak_u` and
  `ops_u × e_op,u`; `E_token = E_dynamic + P_background × t_step`.
- **Engine:** `vlsr roofline`, `vlsr.roofline.roofline_report` ([schema](roofline_schema.md),
  [worked reports](examples/roofline_vlsr/README.md)).
- **Findings**
  - `nw45_final_general` at batch 1 is bound by the vector unit: a 3.66 ms floor inside a 7.00 ms step. Clock and static
    power are 76 % of the energy.
  - On `nw45_vlsr` at batch 16 the largest floor is local SRAM, while HBM is the slowest term in the operations that
    take the most time. The report prints both.
  - On the A100 preset in eager mode, batch-1 Qwen3-8B decode is bound by the fixed cost of launching kernels, not by HBM.

## 1. A bit on a die

- **Equations:** Elmore delay with 0.38 rcl²; `E = (a/2) V² [cL + (1+γ) C0 (nk+1) + C_D]`; the low-swing break-even
  length; mesh against bus `1 + (E_hop / e_wire) / s`; Pelgrom offset and yield sizing.
- **Engine:** `process_wires.py`, `link_characterization.py`, `floorplan_network.py`, `power_delivery.py`.
- **Findings**
  - A 45 nm full-swing controller-to-bank bus costs 0.440 pJ/bit over 7.25 mm. Low-swing signalling overtakes a repeated
    wire at about 1 mm ([INTERCONNECT.md](INTERCONNECT.md)).
  - From 45 to 7 nm, wire and bond energy scaling holds to ±7 % against ASAP7 circuits.
  - Against Piton's measured silicon, on-die network energy is 18 to 58 % low; the router is the likely gap †.

## 2. Arithmetic and its units

- **Equations:** weight-stationary tile time = fill + load + compute + drain; array intake of 64 B per cycle per array;
  iterative divider against a pipelined special-function unit.
- **Engine:** `logic.py` (Gemmini defaults), `vector.py`, `vector_recipes.py`.
- **Findings**
  - The special-function unit adds 10 % tok/s at batch 1 and 15 % at batch 16, for 8,517 µm² per vector bank. With
    Gumbel-max sampling it adds 15 % and 22 %.
  - Doubling the vector banks per array adds 31 % and 56 %; four banks add 55 % and 116 %. This chip is short of vector
    throughput, not of matrix arrays.
  - A linear-interpolated log2 alone flips 72 % of Gumbel draws at a 248k vocabulary; a series near 1 removes every flip ([SFU record](../physical/openroad/sfu/README.md)).

## 3. Memory hierarchy

- **Equations:** bytes per step from the model config; HBM busy fraction; prefetch hides latency but never HBM energy;
  wasted bytes `(1-h)/h` at hit rate h.
- **Engine:** `fabric_dram_timing.py`, `memory_power_states.py`, `weight_prefetch.py`, `placement.py`.
- **Findings**
  - On `nw45_balanced` at batch 1, clocking the controller-to-bank bus at twice the core rate adds 4 % tok/s; tighter
    HBM column spacing brings the total to 6 %, and a two-burst controller to 11 %. At batch 16 none of them changes
    throughput.
  - Prefetch hides 22.5 µs of a 125.6 ms step on a 45 nm design
    ([derivation](predictions/weight_prefetch_speculation.md)).

## 4. A bit crossing a boundary

- **Equations:** `E = (a/2) V² (C_pad + 2 C_ESD)`; signals per power/ground pair; termination break-even; channel
  insertion loss, pulse response and COM; ADC ENOB from required SNR; optical link budget.
- **Engine:** `serdes_links.py` (sourced fit), `serdes_channels.py`, `optical_link.py`, `package_technology.py`,
  `link_characterization.py`.
- **Findings**
  - Published SerDes energy fits 0.644 + 0.055 pJ/bit per dB of channel loss, with 29 % median held-out error
    ([fit](../data/serdes/loss_energy_fit.json)).
  - At 200 Gb/s per lane, COM falls 0.43 dB per dB of loss and crosses the 3 dB limit at 26.5 dB. Passive copper then
    reaches 1.48 m with 4 dB hosts and 0.47 m with 8 dB hosts ([reach](../data/serdes/reach_crossover.json)).
  - Co-packaged optics costs 5.4 to 5.9 pJ/bit, against 2.1 for copper at the end of its reach. Optics starts where
    copper stops reaching, not where the energies cross.
  - Published PHY energy is 1.3× to 101× the bare lane, with the largest ratios for 3D contacts
    ([packaging](PACKAGING_TECHNOLOGIES.md)).

## 5. Packaging, power and heat

- **Equations:** refresh interval against temperature; `T_j = T_amb + R_th P`; bump density and controller area cap
  wide I/O; stacking memory pays only if the traffic it saves outweighs its leakage over the step.
- **Engine:** HotSpot coupled solve or fixed-junction mode; `stacked_delivery.py`, `wide_io.py`, `package_technology.py`,
  `array_clock_gating.py`, `array_power_modes.py`.

| change to `nw45_final_general` | tok/s, batch 1 / 16 | J/token, batch 1 / 16 |
|---|---|---|
| HBM stacked on logic (`microbump_3d`) | unchanged | -1 % / -1 % |
| added hybrid-bonded SRAM die (`hybrid_bond_3d`) | unchanged | +9 % / +10 % |
| four chips, tensor parallel (`interposer_4chip`) | 2.0× / 2.3× | 1.8× / 1.7× |
| array clock gating | unchanged | -23 % / -29 % |
| array clock and power gating | unchanged | -30 % / -38 % |
| DRAM power states, by estimate used | unchanged | -1 to -17 % / -1 to -23 % |

- **Findings**
  - Gating the idle clock is the largest energy lever on this chip, and it costs no throughput.
  - Four chips give about twice the throughput, not four times, because tensor parallelism replicates the norms, router
    and shared-expert work.
  - The DRAM power-state saving rests on state currents that no HBM3/4 vendor publishes; the range is the spread
    between three labelled estimates.
  - These rows hold temperature fixed. Stacked and wide-I/O packages run hotter and need the full-physics solve before
    they are quoted.

## 6. Process nodes and manufacturing

- **Equations:** `C V²` with pitch; wire R and C per mm by layer; negative-binomial yield; $ per good die.
- **Engine:** `node_scaling.py`, `process_nodes.py`, `dollar_model.py`.
- **Findings** (7, 5 and 3 nm are predictive)
  - Moving the same architecture from 45 to 7 nm (`nw45_sfu` to `nw7`) cuts J/token by 45 % at batch 1 and 50 % at batch
    16, with no change in throughput at the same clock.
  - Two HBM4 stacks set a minimum die edge, so the die stays at 201.6 mm² and the gain comes from filling it. At
    batch 16 the filled dies reach 541 tok/s (7 nm, 24 arrays), 733 (5 nm, 56 arrays) and 789 (3 nm, 72 arrays).
  - At batch 1 the filled dies are within 11 % of each other (206 to 229 tok/s): a newer node buys nothing there.
  - Running the filled 7 nm die at its routed ASAP7 sign-off clock instead of the 45 nm clock adds 8 % at both batches.

## 7. Rack scale

- **Equations:** bytes per token per level for tensor, expert, pipeline and data parallelism; alpha-beta collectives per
  level; ring, tree and in-switch reduction; switch power; copper reach against optics.
- **Engine:** `rack.py` (`vlsr rack`), constants in [components.yaml](../data/rack/components.yaml).

`nw45_final_fast` at batch 16 on the `dgx_h100_nvswitch` topology:

| strategy | reduction | chips | scaling efficiency | J/token |
|---|---|---:|---:|---:|
| none | | 1 | 100 % | 0.345 |
| tensor parallel | ring | 8 | 69 % | 1.82 |
| tensor parallel | in-switch | 8 | 90 % | 1.41 |
| tensor parallel | ring | 16 | 36 % | 4.49 |
| tensor parallel | in-switch | 16 | 63 % | 2.56 |
| expert parallel | ring | 8 | 95 % | 1.34 |
| expert parallel | ring | 72 | 71 % | 2.38 |

- **Findings**
  - With chips this small, switches and links set J/token, not the chip: about a fourfold increase or
    more at 8 chips.
  - In-switch reduction (`--algorithm switch`) matters more as the group grows: 1.3× the ring's throughput at 8 chips and
    1.8× at 16, the most this 16-head model splits over.
  - Expert parallelism scales better because each chip keeps a full batch. Its batch is per chip; the tensor-parallel
    batch is shared by the group.
  - Efficiency is network-only: the one-chip step is assumed to split ideally. Anything beyond a four-GPU board is an
    extrapolation.

## 8. What is validated

- **Against measurement:** A100 decode time and energy, A100 collectives, B300 kernel times, and on-die network energy
  (Piton), with the gap stated.
- **Against simulation or standards tools:** 45 nm circuits, the special-function unit, and copper reach.
- **Not validated:** any accelerator system number, 5 and 3 nm, racks beyond a four-GPU board, and optics beyond published
  papers.

Errors and evidence for each are in [PHYSICS.md](PHYSICS.md#what-is-validated-and-what-is-not).
