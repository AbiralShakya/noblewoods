# Very Large Scale Rooflines: map (not the book)

> The numbers in this document were recorded on Dec 20-21, 2026 with AccelForge at engine behaviour version 3. They
> are a record, not a check of the installed version: see [results/README.md](results/README.md).

What the book teaches: derive by hand what a model's token costs, in time and in energy, on a specific piece of
silicon, from the wire to the rack; then check it against VLSR, SPICE/layout, and measurement, and explain the
gap. The Scaling Book's roofline, one layer down and one layer up, in two currencies (seconds and joules).

Every section is tied to the engine code that computes it and to the evidence behind it, with each prediction file in
docs/predictions/ committed before its run. Status as of Dec 20, 3:45 PM (engine frozen at behaviour version 3), on the integration branch: **done**,
**running**, or **open**. Evidence classes: measured, model validated (held-out error), model,
assumption.

**Thesis.** A token's cost is set by one boundary at a time, and the binding boundary moves outward as you scale:
the chip's own clock and leakage at 45 nm; the HBM stack at 7 nm; the controller-to-bank bus and the interface's
standby inside the package; replicated work and the switches across chips; copper reach, not energy, deciding where
optics starts. Money and area spent on a boundary that is not binding buy almost nothing. Data:
docs/results/boundary_migration.md (frozen engine, fixed 25 C, both chips like-for-like). On nw45_final time binds on
the vector units in every single-chip cell (iso-clock, vector-starved; it moves to scale-up only at TP 72) while energy
migrates (static -> HBM -> scale-up switches). On the balanced chips time migrates too: controller-to-bank bus at batch
1, vector units at batch 16-64, HBM devices on the filled 7 nm die (24 arrays, 863 tok/s vs 485 on nw45_final), scale-up
at TP 72 and EP 72. Inside one chip the memory ladder shows the same: bus -> HBM -> array weight intake -> compute
(docs/results/hbm_ladder.md, +16.9% tok/s at batch 1 across the ladder).

**Mapper.** Every accelerator number here is from AccelForge (each result records its mapper; without AccelForge
`vlsr` falls back to the analytic mapper). Two AccelForge bugs were found by hand counts and fixed: drain per column fold (ecb93f5) and serial
service of joined kernels (fb3bfea; Qwen3-8B decode 65 -> 29 ms). Two lowering bugs fixed by default: re-splitting bf16
index keys as if fp32 (+22-32% at 32k on nw45) and a separate GDN q/k l2norm pass. Every cache key carries the engine
behaviour version and lowering choices. GPU presets use the calibrated cuBLAS mapper and do not move.

---

## 0. The roofline, extended

- **Question:** for one step, the time floor and the energy floor at every boundary data crosses, and the gap from
  the real step to each.
- **Hand equations:** t_floor,b = bytes_b / BW_b; E_floor,b = bytes_b x e_b; compute floors FLOPs_u / peak_u and
  ops_u x e_op,u; background P_static x t_step; E_token = E_dynamic + P_background x t_step.
- **Engine:** `vlsr roofline` / `vlsr.roofline.roofline_report`.
- **Evidence and results (done):**
  - A100-SXM4-80GB, Qwen3.5-2B, vLLM with CUDA graphs: held-out decode registered at 2.5% median, 7.2% worst; after
    the sampler fix and the calibrated framework-kernel term (79 kernels x 3.5 us, from calibration profiles only)
    7.1% / 10.9% post-hoc, every point slightly fast with a gap that grows with batch (open).
  - A100 energy: idle 78.6 W and HBM 3.59 pJ/bit published, one on-die constant fitted on calibration points;
    held-out 3.9% median / 7.6% worst with the measured step (engine-independent); with the engine's own step 2.9% / 6.5% post-hoc on the current engine (5.0% / 10.2% before the attention and GEMM terms, 6.3% / 12.2% before the framework term). Run: held-out run 20147644 (8 points x 3 repeats); fit on Run 3 (run 20138298) only.
  - nw45 x Qwen4, batch 16: binding floor is the vector unit. The on-die controller-to-bank bus floor (2.04 TB/s) is a
    model choice (bus clocked at the core clock); HBM's achieved service rate is 1.84 TB/s (45% of pins) because of a
    generic column-spacing budget and a characterized LiteDRAM controller slice at one burst per cycle. Fixing bus clock,
    JEDEC spacing and a 2x controller reaches 90% of pins (docs/results/bus_clock*, hbm_service_rate.md, hbm_ladder.md).
  - A100: the batch-128 gap was FlashAttention-2's last wave (one block per SM for head 256), and the flat remainder
    the decode GEMMs' achieved rate (weights at 0.825 of the copy rate, 0.296 of the tensor time exposed, fitted on
    Run 3's calibration profiles only): held-out decode 4.1% median / 4.3% worst out of sample (post-hoc; the
    attention constant came from the 8k b128 held-out profile); registered held-out stays 2.5% / 7.2%
    (docs/predictions/a100_gemm_stream.md).
- **Lessons the section teaches:** batch-1 decode is fixed-cost bound on a GPU (~3 us per kernel inside CUDA graphs);
  long-context attention runs near HBM roofline (FlashAttention-2 split-KV at 81% at 32k); a benchmark that subtracts
  two runs can invent a model error (the first A100 "32k miss").

## 1. A bit on a die

- **Hand equations:** Elmore with 0.38 rcl^2; (a/2) V^2 [cL + (1+g) C0 (nk+1) + C_D]; low-swing break-even C*;
  mesh E/E_bus = 1 + (E_hop/e_wire)/s; Pelgrom offset and yield sizing.
- **Engine:** process_wires.py, link_characterization.py, floorplan_network.py, power_delivery.py.
- **Evidence (done):** 45 nm sign-off (bus 844/838 fJ, low swing 428 fJ, router 235 fJ/bit/hop, IR 12.7 mV); 7 nm
  ASAP7 (bus 408 fJ, low swing 235 fJ); 45 -> 7 nm wire scaling checked within +-7% (process-nodes check).
- **Measured silicon (done):** Piton (IBM 32 nm, HPCA 2018), energy per flit per hop. Fixed per-flit energy matches;
  per toggled bit, OpenPiton's own router through our flow carries 22-37% and our wire model 38-53% of Piton's
  239-276 fJ; 10-47% unexplained. Our model is 18-58% low overall; router needs a ~100 fJ/toggled-bit term; link band
  x1.1-1.9. docs/results/noc_silicon_anchor.md.
- **Delay-annotated gate-level power (audited):** our router's Dec 17 runs had not loaded routed delays; rerun with
  the fixed recipe (integer-ps SDF, ps testbench, -gspecify -ginterconnect): 235.7 -> 235.4 fJ/bit/hop, 136 -> 137 fJ
  gated. Glitch share 20-23% (ours), 13-14% (OpenPiton). docs/results/gls_delay_audit.md.

## 2. Arithmetic and its units

- **Hand equations:** weight-stationary tile fill + load + compute + drain (191 -> 64 cycles with Gemmini's
  double-buffered weights); array intake 64 B/cycle/array; iterative divider vs pipelined special-function unit.
- **Engine:** logic.py (Gemmini RTL defaults with file/line), FPnew characterization, exp unit, special-function unit.
- **Evidence (done):**
  - Special-function unit (reciprocal, reciprocal square root): table + linear interpolation (Oberman & Siu,
    ARITH-17 2005), signed off at slow/typ/fast on NanGate45 metal2-7 (slow setup +8 ps), full-SDF gate-level
    simulation bit-exact on 401,584 vectors, 6,000 um^2, 6 pJ/op vs 115 pJ per FPnew divide; Qwen4 +8.8% / +13.6%
    tok/s at batch 1 / 16.
  - Four-function SFU (+ log2, exp2; Oberman & Siu Sec. 2.2-2.3): 11 stages, slow corner +2 ps, bit-exact gate-level
    simulation on 454,364 vectors at three corners, 8,517 um^2, 9-12 pJ/op. A linear log2 alone flips 3,256 of 4,500
    Gumbel draws at a 248k vocabulary; with a 4-term series near 1, zero. Qwen4 with random sampling +14.7% / +20.9%;
    replacing the exp unit with the SFU's exp2 saves 3.11 mm^2 for 2.0-2.6% tok/s.
  - FPnew-bank sweep: two banks per array +25% / +55% for ~8 mm^2 (SFU: ~10-15x more gain per mm^2).
- **Lesson kept in:** a model-specific block buys one model's speed; the Qwen4-only GDN tile was removed (it failed
  its own sign-off).

## 3. Memory hierarchy

- **Hand equations:** bytes per step from the config; HBM busy fraction; prefetch hides latency, never HBM energy;
  wasted bytes (1-h)/h; fused recurrent-state update needs one head tile in local SRAM.
- **Engine:** fabric_dram_timing.py, memory_power_states.py, weight_prefetch.py, placement, fused recurrent update
  (accelerators, with the SRAM-capacity check), fused kernel on GPU presets.
- **Evidence (done):** nw45 x Qwen4 state traffic 8.05 -> 2.0 GB/step with fusion; A100 fused kernel 77 us/layer vs
  79 measured; 88% of a 7 nm batch-1 token's energy is the HBM stack.

## 4. A bit crossing a boundary

- **Hand equations:** E = (a/2) V^2 (C_pad + 2 C_ESD); signals per power/ground pair; termination break-even;
  channel insertion loss, pulse response, COM; ADC ENOB from required SNR; optical link budget.
- **Engine:** serdes_links.py (sourced fit, primary), layered SerDes decomposition (labelled; held-out check failed),
  package technology presets, link_characterization.py.
- **Evidence:**
  - Done: 25 published links with DOIs (Crossref-checked); fit 0.644 + 0.055 pJ/bit/dB, held-out 29% median; signed-off
    45 nm boundary rows; 20 IEEE 802.3ck/dj channels (loss within 0.3 dB of published); official COM running in Octave
    via three compatibility shims (no COM source change); co-packaged optics 4.2-4.7 pJ/bit from papers.
  - Done: seven packaging technologies (organic C4, silicon interposer, RDL interposer, bridge, microbump F2F, hybrid
    bond, wafer-scale) from 121 quotes; our lane energy vs published PHY energy (1.3-101x, the PHY overhead); hybrid
    bond vs microbump 3D stack 12.85 K cooler.
  - Done: 200 Gb/s per lane, official COM on 7 IEEE 802.3dj channels: COM falls 0.43 dB per dB of loss, crosses 3 dB at
    26.5 dB; passive copper reaches 1.48 m (4+4 dB hosts), 0.98 m (6+6), 0.47 m (8+8).
  - Done: optics from the devices up, 5.4-5.9 pJ/bit per co-packaged link (laser 0.12, ring heater 0.09, two
    host-to-engine links 2.2, measured engines 3.1-3.5); sourced parts explain only a quarter to a third of a real
    engine or module. Optics starts where copper's reach ends (2.1 vs 5.7 pJ/bit there), not where energies cross.

## 5. Packaging and heat

- **Hand equations:** stacking pays iff k min(B S, C) De > P_leak t_step; refresh doubling above 85 C; T_j = T_amb +
  R_th P; bump density and controller area cap wide I/O.
- **Engine:** HotSpot 7.0 coupled solve; fixed-junction mode; stacked-DRAM bank routes; wide I/O; package presets.
- **Evidence (done, docs/results/package_ladder.md, 44 points + 7 sensitivity runs):** 5 packages x 2 chips x batch
  1/16 x fixed-25 C / HotSpot-solved, each against a prediction written first.
- **Results:**
  - 2.5D interposer: about 80% of every joule is clock plus static power; the hottest junction is the HBM base die
    (48-52 C), not the logic die (~40 C).
  - Hybrid-bonded 64 MiB SRAM die: +1.5-3.6% tok/s at batch 1 but +6-7% J/token (its 5.9 W leakage costs more than
    the HBM traffic it saves); batch 16 does not fit (1 GiB of recurrent state).
  - HBM on logic: within 0.1% at 25 C (the microbump saves what the longer bank-local route costs); +15.8 C solved.
  - Wide I/O at the die-area limit (16.4 TB/s): HBM standby 21.6 -> 112-117 W hits the 160 W package budget, the
    clock halves, J/token x4-5; solved, the logic die passes 125 C.
  - Four chips, tensor parallel: 1.9-2.2x, not 4x, at ~1.9x J/token; replicated hyper-connection mixes, norms,
    router and shared expert take ~2.0 of 4.75 ms on every chip; collectives 6 us.
  - FPnew banks 1 -> 2 -> 4: batch 16 186 -> 287 -> 394 tok/s, then HBM delivery binds.
  - Thermal on vs off: 0.2-1.2% in J/token at the solved temperatures.
- **Circuit fixes (done, docs on branch sfu):** about 80% of a 45 nm token's joules are idle clock and static.
  Array clock gating (0.2 mm^2) -24% / -30% J/token (batch 1 / 16); + array power gating (0.013 mm^2, 310 ns wake,
  393 ns break-even, 99.6% of idle time gateable) -31% / -39%; lowest signed-off voltage after gating -2 to -5%; tok/s
  unchanged. Then HBM standby, refresh and controller (~25 W) bind; DRAM power-down and self-refresh cut 1% to 38%
  more, depending on HBM3/4 state currents no vendor publishes (three labelled estimates).
- **Open:** silicon interposer at published 0.5 um lines misses the 4 mm HBM route at 8 Gb/s (needs a sourced wider
  line); organic C4 misses the 45 nm static IR budget (34.4 vs 27.5 mV); wide-I/O per-lane standby is an assumption;
  nw45 stacked-HBM solve exceeds HotSpot's work budget; batch-1 drop between core-v1 commits being bisected.

## 6. Process nodes and manufacturing

- **Hand equations:** C V^2 with pitch; wire R, C per mm by layer; negative-binomial yield; $/good die.
- **Engine:** node_scaling.py, process_nodes.py, dollar_model.py (per-node defect density, stitching).
- **Evidence (done):** table from TSMC IEDM papers, IRDS 2020-2022, ASML (every gap "not published"); 7 nm check vs
  ASAP7 blocks (wires +-7%, logic energy 10-38% low, leakage 6-10x low, used as bands).
- **Results:** 45 -> 7 nm halves J/token; 7 -> 3 nm buys little when two HBM4 stacks pin the die at 201.6 mm^2. Filling
  the die at 7 nm: with the routed ASAP7 area ratio only 24 arrays fit (32 need 208.6 vs 201.6 mm^2); nw7_filled gives
  219 / 516 tok/s (batch 1 / 16) at the 45 nm clock and 237 / 561 at the ASAP7 sign-off clock (0.363 GHz, set by the bf16
  mesh; the FPnew lane closes at 0.876x of its 45 nm period). docs/results/nw7_runs.md (earlier 32-array numbers withdrawn).
  Filled to the largest whole-bank array count on the 201.6 mm^2 die (docs/results/book_data_gaps.md, frozen engine,
  fixed 25 C): 7 nm 24 arrays 485 tok/s (batch 16), $38/good die; 5 nm 64 arrays 783 tok/s, $71; 3 nm 88 arrays
  819 tok/s, $84. 5 and 3 nm buy +62-69% at batch 16 (HBM then binds) and nothing at batch 1 (208-216 tok/s, the
  controller-to-bank bus binds); 3 nm over 5 nm is within 5% while the die costs 18% more. (The earlier "+9-35%" rested
  on the withdrawn 32-array die.)

## 7. Rack scale

- **Hand equations:** bytes per token per level for TP/EP/PP/DP; alpha-beta per level; ring, tree, in-switch
  reduction; switch power (whole vs per-port); copper reach vs optics.
- **Engine:** vlsr/rack.py (`vlsr rack`), data/rack/components.yaml (every constant sourced or labelled).
- **Evidence (done):** A100 nccl-tests fit (2/4 GPUs) and 3-GPU held-out (~10% median); rack model vs the simulator's own
  TP=2 run: layer all-reduces within 0.1%. NVSwitch power, 72-GPU switch count and latency beyond 3 peers are labelled
  assumptions or extrapolations.
- **Results:** Qwen4 decode on nw45, TP=8: 71% ring, 91% in-switch reduction; EP 96% at 8, 72% at 72. A100 Qwen4 TP=2
  90%, TP=8 ring 39% / in-switch 72%. At rack scale the network, not the chip, sets J/token (one switch ~4x a 72 W
  chip at N=2; whole-switch vs per-port shown). With COM reach and device-up optics: rows up to 8 GPUs and NVL72
  unchanged; above 8 GPUs on NVSwitch systems the GPU-to-leaf hop turns optical (scale-out link energy x1.95), J/token
  +0.08 to +0.37%, still set by switch static power. Rack tables being regenerated under AccelForge.

## 8. What is validated and what is not

- Validated: A100 decode and prefill (held-out), A100 energy (held-out), A100 collectives (3-GPU held-out), circuits
  against SPICE and layout at 45 nm, the SFU at three corners, on-die network energy against Piton's measured silicon
  (with the gap stated), copper reach against official COM.
- Not validated: any accelerator system number (no silicon); 5/3 nm (published anchors); rack beyond our 4-GPU board;
  optics beyond published papers; bottom-up SerDes (failed its held-out check).

## Other results from Dec 20 (where each lives)

- Architecture as a choice of boundary: docs/results/architecture_boundaries.md (nw45) and _balanced.md, regenerated on
  the frozen engine. With the indexer lowering fixed, the conclusion reversed: replacing Qwen4's Gated DeltaNet layers
  with its (indexer-sparse) attention is +7-15% tok/s on vector-starved nw45 (the GDN state update is vector work; the
  sparse attention reads a fixed 2,048 selected positions on the arrays) and -2 to -11% on the balanced chip; all-GDN is
  -2 to -4% on nw45. The old "-39% at 32k" came from the fp32-split bug making the base model's time grow with context.
  Hyper-connections replicate under TP.
- Circuit fixes: clock and power gating -31% / -39% J/token; HBM power-down 1-38% (unpublished state currents).
- VLSI numbers, repeater sweep (hand optimum within 7% of ngspice), memory numbers, routed weight broadcast (energy 40-45%
  below hand, area +49-70%), schema label audit (with a published status), Piton router/link split, delay-file audit.
- Packaging gaps closed: 3 um interposer line closes the 4 mm HBM route; thick top metal for organic C4; LPDDR5 per-pin
  standby for wide I/O.
- 7 nm end to end: nw7, nw7_filled (24 arrays), nw7_balanced with clock basis iso_45 or asap7_signoff.
- B300 held-out predictions registered (validation/b300_prod), to run after Dec 20.
- Usability: vlsr doctor, docs/QUICKSTART.md, docs/PHYSICS.md, examples/chips/README.md,
  repro/regenerate.py.

## Appendix: running each experiment

- `vlsr run MODEL.json CHIP.yaml` (first answer); `vlsr roofline MODEL CHIP [--chips N --topology --strategy --algorithm]` (register to rack, one table with evidence); `vlsr rack ...`; `vlsr doctor`
- Workbench: `vlsr ui` ([UI_AND_MCP.md](UI_AND_MCP.md))
- Chip specs: `process: {node: 45|7|5|3}`, `package: {technology: ...}`, `thermal: {mode: fixed|solved}`,
  `compute.special_units: {sfu: measured}`, `blocks:` (bring your own block)
