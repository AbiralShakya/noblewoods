# noblewoods v0.2: 11 days, 3 h/day each, due Sat Dec 19

**The split:**
- **Humans** do what a student without agents would do for an ECE 462 project: layout, extraction,
  post-layout simulation, sizing and design decisions, interpreting results, and writing the report.
- **Agents** build the modeling tool around that silicon work and do the scripting the silicon work
  needs: netlist and testbench generation, SKILL generators, result parsing, sweeps, plots.

The tool is the scope multiplier. The measured silicon is what makes it credible.

**Roles:**
- **A (silicon):** Cadence layout/PEX/Spectre. A replaces the repo's guessed constants with measured
  ones.
- **B (system/tool):** owns the tool's architecture and the system-level experiments, and drives the
  agents through the refactor from `PLAN_TWO_WEEKS.md` (T1-T12).

The audit and target architecture are in `docs/PLAN_TWO_WEEKS.md`.

## Ground rules

- **Each session:** ~2 h on your own work while your agent runs in parallel; ~30 min reviewing the
  other person's merged work; 5 min adding 2-3 lines to `notes/report_material.md` (what was done,
  key number, figure path). That file becomes the report outline, which keeps you close enough to the
  work to write it.
- **Agent invariants** (in `CLAUDE.md`):
  - `main` stays green.
  - Refactors keep `tests/golden/` bit-identical.
  - Number-changing PRs are labeled `model-change` and get a `CHANGELOG.md` entry.
  - New constants only go in the tech file, with a source.
  - Agents never loosen tests.
- **PDK confidentiality:** course/foundry PDK files (models, DRC decks, layer maps) are usually under
  NDA. Check the course policy before an agent reads them. Safe default: agents write generic scripts
  and parsers, and only see your **extracted numbers**, never the PDK files.
- **Running agents on the Cadence server:** if department policy allows, run Claude Code on the
  server so it can drive `spectre`/`ocean` batch runs and parse the outputs directly. Layout GUI work
  stays yours either way.
- **Missed day:** don't shift the schedule. Do that day's **Core** next session and drop the next
  item on the cut list.
- **One person out:** the other stays on their own track.
- **Buffer days:** D6 and D11.

**Cut list (drop in order):**
1. StrongARM layout
2. Della real-weight run
3. PVT corner sweep
4. the `calibrate` command (update the YAML by hand instead)
5. Qwen4 from config (keep Inkling)
6. TSPC layout (keep the inverter driver)

**Never cut:**
- golden tests
- capacity check
- bandwidth = min over limits
- **measured metal RC, bond-pad C, and SRAM read energy**
- `what_changed.md`

**If Cadence/PDK access isn't working by the end of D1:** switch A to the open SKY130 flow (Magic
layout, Netgen LVS, Magic extraction, ngspice). Agents can script all of it end to end. You also get a
second tech node in the tool, which is itself a demo of the tool.

---

## D1, Wed Dec 9: get the silicon flow running / lock the tool architecture

**A, you:**
1. Log into the Cadence server and set up a library on the course 45 nm PDK.
2. Run `cadence_decks/wire_2d_m6_2000um.scs` and `bond_3d_4um.scs` in Spectre with the real PDK
   models (replace the `TODO(Cadence)` include).
3. Get FO4 for a PDK inverter.

**A, agent:**
> Write `cadence/` tooling: (1) a generator that emits Spectre testbenches from our circuit descriptions, with PDK device/model names as parameters in a local untracked config (no PDK content in the repo); (2) a batch runner (spectre CLI or OCEAN) that writes measurements to CSV; (3) `scripts/compare_spice.py`, which tabulates ngspice vs Spectre for FO4, 2D wire delay/energy, and 3D bond delay/energy.

**B, you:** decide the tool architecture: the interfaces for TechNode, Interconnect, MemoryLevel/Hierarchy, the workload IR with residency fields, and Report. Write `docs/ARCHITECTURE.md` and the ADRs. **This is the most important design work of the project.**

**B, agent:**
> Add GitHub Actions CI (ngspice + pinned requirements) and `CLAUDE.md` with our invariants. Write golden characterization tests that snapshot `build_tile` and `evaluate_model_on_tile` outputs over a config grid (3 topologies × 3 SRAM sizes × 2 VDDs; 3 models × 3 topologies × 3 tiers × B {1, 8, 64}), plus a gated `scripts/update_goldens.py`.

**Output:** the first ngspice-vs-Spectre FO4 number; `ARCHITECTURE.md`; CI green.

---

## D2, Thu Dec 10: measured metal stack / namespace + tech file

**A, you:**
1. Build wire test structures on M4, M6 and M8: a victim plus 2 neighbors, 2 lengths.
2. DRC clean, then run PEX.
3. Decide minimum vs. global-route width/spacing per layer.
4. Sanity-check the extracted r, c_gnd and c_coup against the guessed table in `tech_45nm.py`.

**A, agent:**
> Write a SKILL script that generates parallel-wire test structures (layer, width, spacing, length, neighbor count as parameters) in a given cellview. Write a parser that turns the PEX netlist/DSPF into r, c_gnd and c_coup per µm per layer, and emits YAML entries with `kind: measured`, `source: PEX <date>`.

**B, agent:**
> Move `arch/silicon/workloads/baselines` into `noblewoods.{hw,circuits,workload,baselines}` with shims. Implement the `TechNode` YAML loader per `docs/adr/`: every constant gets value, unit, kind, source and range. Move every `Tech45nm` field and inline physical literal (`26.0*fo4`, `1150` µm²/MAC, `0.032`, `0.35`, …) into `tech/45nm.yaml`. Goldens bit-identical.

**B, you:**
1. Set the ranges and provenance for the constants A isn't measuring: MAC energy, DRAM/HBM pJ/bit,
   the hybrid-bond Cu-Cu contact itself.
2. Review the agent's move.

**Output:** a measured metal RC table; a provenance-tagged tech file.

---

## D3, Fri Dec 11: bond-pad array PEX / IR without name parsing

**A, you:**
1. Design a top-metal pad-array proxy for hybrid bonds: 5×5 pads at p = 2, 4 and 10 µm, pad ≈ p/2,
   over a lower-metal ground plane.
2. DRC, then PEX.
3. The PDK has no Cu-Cu bond layer. Decide what you measure (pad self-C, axial and diagonal coupling,
   stub) and what stays from literature (the bond contact itself). This is the validation method the
   repo's report already proposes.

**A, agent:**
> SKILL generator for pad arrays (pitch, pad size, N×N, layers). Parse PEX into C_self, C_axial and C_diag vs. pitch, and fit to the form of `hybrid_bond_parasitics()`. Plot measured vs. current literature values.

**B, agent:**
> Add the IR fields from `docs/adr/0002` (footprint_bytes, reuse_count, residency_class, loop_group) to all builders and importers. Remove every `op.name`-based branch from the evaluator. Goldens bit-identical.

**B, you:** design the memory hierarchy and the residency planner (greedy by reuse per byte vs.
something better). Write down the capacity semantics and how Inkling's looped core and Qwen4's
DeltaNet state should be placed.

**Output:** measured bond-pad parasitics vs. pitch; a name-free evaluator.

---

## D4, Sat Dec 12: TX/RX driver layout / the honest hardware model

**A, you:**
1. Lay out the 3D link driver (1x→3x inverter TX) and the RX inverter. DRC/LVS clean, then PEX.
2. Measure the cell area. This gives the **real p\*** for full-swing I/O, replacing the 1.5 µm
   estimate.
3. Run a post-layout sim of TX → extracted pad (from D3) → RX at 1.8 GHz with PRBS data: delay and
   energy per bit.

**A, agent:**
> Post-layout testbench generator: PRBS source, TX/RX extracted views, the pad model from D3's YAML. Measure delay, energy/bit (integrated supply current) and max data rate; write the results to CSV and YAML (`kind: measured`).

**B, agent:**
> (1) An `Interconnect` protocol with Wire2D/Interposer25D/HybridBond3D, where tile bandwidth = min over {lanes, SRAM bank ports, MAC consumption}, exposed as `binding_limit`. (2) `MemoryLevel` + `Hierarchy` + the residency planner from my design note, raising `CapacityError` when a model doesn't fit; `none_on_die` survives only as `assume_infinite_sram=True` with a warning. Model change: regenerate goldens and add CHANGELOG entries.

**B, you:** write the CHANGELOG "why" lines. Run `scripts/audit_memory_tier_sensitivity.py` before and
after, and record what moved.

**Output:** a real I/O cell area and post-layout link energy; a tool that refuses impossible inputs.

---

## D5, Sun Dec 13: MILESTONE 1: measured data flows into the tool

**A, you:**
1. Lay out a TSPC flip-flop as the 3D capture cell (DRC/LVS/PEX).
2. Post-layout capture energy at 1.8 GHz.

This tests the repo's claim that capture energy dominates the 3D link, now with real layout.

**A, agent:**
> Reuse the D4 testbench for the capture cell. Add sequential-capture energy and the cell area to the YAML.

**B, you:**
1. Load everything A has measured into the tech file (metal RC, pad C, driver area/energy).
2. Rerun the core experiments.
3. Write `notes/what_changed.md`: old claim → new number → cause.

This is the backbone of the report's results section.

**B, agent:**
> Port fig1 (SPICE/Spectre vs. analytical), fig3 (dual roofline), fig7 (iso regimes) and fig8 (Inkling loop cliff) into `examples/` on the public API, reading the measured tech file.

**Both, 20 minutes together:** does the 2D-vs-3D story still hold with measured numbers? What does
the remaining work need to answer?

---

## D6, Mon Dec 14: BUFFER

**Core:** finish anything from D1-D5.

**Stretch:**
- **A:** start the SRAM column (D7).
- **B, agent:**
  > Fix the physics bugs: SRAM energy must not scale with data activity; AdamW traffic should be ≈ 28-32 B/param; remove the Inkling cache-hit step; label sparse-active Muon; real-weight loader must tag synthetic fallback. Model change.

---

## D7, Tue Dec 15: SRAM read energy / models from configs

**A, you:** characterize SRAM read energy. **This is the constant the 3D conclusion depends on most.**
1. A 6T cell at PDK sizing, a bitline column with N = 64/128/256 cells, precharge, column mux, and a
   sense amp (reuse the StrongARM).
2. Choose the sizing and the bitline swing; debug the read until it's correct.
3. Get read energy per bit vs. N and the bank organization.
4. Compare with Horowitz/CACTI and with the repo's 0.065 pJ/bit.

**A, agent:**
> Generate parameterized SRAM column netlists (N, cell sizing, swing, mux ratio) and the sweep. Extract read energy per bit and read delay. Fit E_read(bank_kB, organization) and write it to the YAML as a function, not a scalar, plus a port-width parameter for the bandwidth limit.

**B, you:**
1. Get the official `config.json` for Inkling 2 Mini and Qwen4-35B-A3B.
2. Decide how to resolve where the hand-coded specs disagree with them (layers, active parameters,
   Engram size).
3. Decide which blocks the builder needs.

**B, agent:**
> `from_hf_config()` from composable blocks (gqa, sliding_window, moe + shared, deltanet, sparse_attention(indexer budget), loop_schedule), emitting the IR with residency fields. Parameter counts must match the model cards within 2%. Report where it disagrees with the old builders.

**Output:** a measured SRAM energy model; models loaded from configs.

---

## D8, Wed Dec 16: calibration and corners / the tool's interface

**A, you:**
1. Decide which analytical terms get fitted from post-layout data and what tolerance is acceptable.
2. Run the D4/D5 link in Spectre across the PDK's real corners (SS/TT/FF × temperature × VDD
   0.65-1.0). Interpret the results: which signaling fails, and where?

**A, agent:**
> Add `noblewoods calibrate`: ingest the Spectre/PEX CSVs, fit the chosen coefficients, and write `tech/45nm.calibrated.yaml` (kind: fitted, residuals). Tests: analytical vs. post-layout within the tolerance in `notes/calibration_plan.md`. Corner sweep scripts and plots.

**B, you:**
1. Design the experiments that become the report's system results: the 2D vs. 3D regime map (axes,
   hierarchies, batch/context grid), Inkling loop count 1-5 vs. SRAM size, and Qwen4 state/KV
   residency.
2. Specify what `explain` must show.

**B, agent:**
> CLI `evaluate | sweep | explain`. `explain` shows the binding limit, the energy by level/link/category, and the constants with kind=estimated it depends on. Versioned JSON output schema. A one-at-a-time sensitivity (tornado) over tech-file ranges.

---

## D9, Thu Dec 17: MILESTONE 2: freeze the results

**A, you:**
1. If ahead, lay out the StrongARM RX (cut-list #1) for the 2D long-wire case.
2. Otherwise, finalize and build the silicon results table: estimated vs. measured for metal RC, pad
   C, p\*, link energy, capture energy, SRAM energy.

**A, agent:**
> Generate the silicon tables and figures from the CSV/YAML.

**B, you:**
1. Run the final experiments and judge whether the results make sense.
2. Validation: define an H100-like system in YAML and compare predicted decode tok/s against a
   published measurement.
3. Optional (cut-list #2): submit the Della real-weight C_T job for Qwen4.

**B, agent:**
> Run the experiment grid from `notes/experiments.md`. Produce the regime-map and Inkling figures with tornado bands, plus a `validation/report.md`.

**End of day:** numbers frozen.

---

## D10, Fri Dec 18: report and release candidate

**Both, you:** write the report.
- **A:** circuits, layout, extraction and post-layout methodology and results.
- **B:** tool architecture, the modeling corrections (`what_changed.md`), system results.
- **Both:** the conclusions, and what the measured data changed.

**Agent:**
> Build the LaTeX from our outline in `notes/report_material.md`: figures and tables generated from the results files, captions drafted for us to rewrite, and the bibliography. Separately: move unported research code to `noblewoods/contrib/` (experimental), rename the two professor-named POV docs, and rewrite the README around install → evaluate → explain → extend.

---

## D11, Sat Dec 19: BUFFER, then submit

1. Finish the report.
2. Fresh-clone install test.
3. Tag `v0.2`.
4. Rehearse the demo: one layout, measured vs. estimated, a live `explain`, the regime map.
5. Submit.

---

## What exists on Dec 19

**Measured, from your own layout and simulation:**
- metal RC
- hybrid-bond pad parasitics vs. pitch
- I/O cell area and real p\*
- post-layout link energy and delay
- capture-cell energy
- SRAM read energy vs. bank size
- corner behavior

**The tool:**
- a provenance-tagged tech file driven by those measurements
- models built from configs
- refuses impossible inputs and explains its results
- CI green

**The report:** written by you from `report_material.md` and `what_changed.md`.
