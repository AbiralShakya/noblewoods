# noblewoods: schedule against Design Doc & Scope v1 (Dec 8), due Sat Dec 19, 3 h/day each

**Already done:**
- **On `main` (9480c12):** SRAM port cap enforced, spill and synthetic-data warnings, docs renamed.
- **On `claude/admiring-hopper-o82f4s`, not merged yet:** gaps A–G, i.e.
  - NVFP4 two-level scaling and measured bit statistics in the roofline
  - Qwen4 builder fixes
  - custom-graph fixes
  - FX fixes
  - the HF config front end

**The split:**
- **Humans:** circuit and layout engineering, design decisions, interpretation, the report.
- **Agents:** setup, scripts, runs, parsing, refactors, CI, figures.

**Roles:**
- **A (silicon):** Cadence layout and extraction.
- **B (system):** tiling, calibration, experiment design, bit-to-pad assignment.

## Two corrections to the scope doc before anything else

1. **The balance-point argument is backwards.** At batch 8, Qwen4 does 7.8 ops/byte, which is *above*
   the on-chip balance point (472 TOPS / 118 TB/s = 4). That means the on-chip link is **not** what
   limits speed. The limit is DRAM: the balance point is 39 for 3D-stacked DRAM and 197 for HBM.
   Rewrite that sentence against the DRAM balance point.
2. **The 3D speed result assumes 100% MAC use, but the doc itself says it's ~3% at batch 8.** At
   8/256 utilization, the math alone takes 41 GFLOP / (472 TOPS × 8/256) = **2.78 ms**. That is slower
   than the 3D step time in the table (0.40 ms) and about equal to 2D-slab (2.66 ms). So:
   - At batch 8, all three packages become **compute-utilization-bound at about the same speed**.
   - Tokens/J barely moves (energy doesn't depend on utilization, apart from leakage).
   - Tokens/s and "limited by" do change.

   Step 5 (the tiling/utilization model) therefore has to come **before** the headline comparison,
   not after it.

Also, "300x cheaper than a millimetre-scale wire" should say "than the 9.7 mm 2D route": 1,234 / 3.9 ≈
316x. Per millimetre it's ≈ 32x.

## Recommended answers to the open questions

| Question | Recommendation |
|---|---|
| SRAM boundary | Stop at the array edge for compute (no in-memory compute). But **characterize SRAM read energy with a bitline-column sim** (precharge + column + StrongARM sense amp, which reuses your receiver). After 3D it's 24x the bond energy, so it decides the headline, and 0.065 pJ/bit sits at the low end of what Horowitz supports. Move "bitline and sense amp" from out of scope to in scope, column level only. |
| 45 nm claims | Claim ratios and crossovers. These hold up across nodes: the 2D-wire vs. bond energy ratio (wire cap/µm barely scales; bond pitch shrinks), the low-swing crossover length, and the memory-bound decode regime. These don't: absolute Tok/J, and the MAC share of energy (logic scales faster than wires, which strengthens the thesis at advanced nodes). |
| Headline comparison | **Equal silicon** leads, because it's cost-fair. Report equal footprint second, labeled "3D gets ~2x silicon". |
| Variation | Corners are enough. If there's time, do one Monte Carlo on StrongARM offset only, since offset is the low-swing failure mechanism. |
| Calibration chip | TPU v1 (ISCA 2017) anchors size, clock, power and throughput. Add **Eyeriss** (ISSCC/JSSC 2016-17, 65 nm) to anchor **energy ratios** across the memory hierarchy (RF : array : buffer : DRAM ≈ 1 : 2 : 6 : 200 relative to a MAC). TPU v1 publishes no per-level energy breakdown. |

## Rules

- **Merging:** refactors that keep `tests/golden/` bit-identical auto-merge on green CI. PRs that
  move numbers are labeled `model-change` and need human review; the agent drafts the CHANGELOG.
- **PDK confidentiality:** agents only see extracted numbers unless course policy allows more.
- **Buffer days:** D6 and D11.
- **Missed day:** do its Core next session and drop the next item on the cut list.

**Cut list (drop in order):**
1. StrongARM layout
2. Monte Carlo
3. Eyeriss anchor
4. Step 2 corner fits
5. TSPC layout

**Never cut:**
- the utilization/tiling model
- separating DRAM type from packaging
- I/O cell + pad-array extraction
- the equal-silicon headline

---

## D1, Wed Dec 9: Step 1 lands, and the decisions get made

**Both (45 min):** settle the open questions (table above) and the two corrections. Update the scope
doc.

**A:** finalize the Cadence measurement plan:
- pad geometry vs. pitch (2–10 µm)
- landing metal, ground reference, stub routing
- which cells get custom layout: TX/RX driver and TSPC capture are core; StrongARM is a stretch

**B:** design the per-operator tiling model (Step 5). For each operator and memory level:
- tile shape
- re-read factor
- MAC utilization from the array mapping (weight-stationary: ≈ min(1, B/256) for GEMV-like decode)
- the resulting bit order on the wires (feeds α and M)

**Agent:**
> Merge `claude/admiring-hopper-o82f4s` into main (gaps A–G), resolving conflicts with 9480c12. Add golden tests snapshotting `build_tile` and `evaluate_model_on_tile` over a config grid. Then decouple the DRAM type from the package: every package takes the same `memory_tier` argument and the evaluator never infers it from topology.

## D2, Thu Dec 10: Step 3 begins (pad array) / Step 5 implemented

**A:** design and review the pad-array layout. The agent generates it; you own the geometry choices
and judge whether the extraction is physical (are pad-to-pad couplings symmetric, and does pad
self-capacitance scale with area?).

**A's agent:**
> SKILL generator for 3×3 → 8×8 top-metal pad arrays per A's spec at p = 2, 4, 6, 10 µm. Run DRC + Quantus, parse the full C_T matrix, fit C_self, C_side and C_diag vs. pitch, and write them to the tech constants as measured. Plot extracted vs. the current fitted formulas.

**B's agent:**
> Implement B's tiling model: per-operator utilization, re-read factor, and bytes per memory level, plus the bit order on the wires. Model change: regenerate the goldens, draft the CHANGELOG, and rerun the Qwen4 batch-8 table.

**B:** check the new table. Does "limited by" flip to compute utilization at B = 8? At what batch does
each package become memory-bound again?

## D3, Fri Dec 11: I/O cell layout (A) / Step 6 experiment matrix (B)

**A:** **custom layout** of the bond-pitch-limited TX driver + RX: the smallest DRC-clean cell that
fits under one bond. This is the real p\*.

**A's agent:**
> LVS + Quantus on A's cell; a post-layout testbench (PRBS at 1.8 GHz through the extracted pad C_T); delay, energy/bit, max rate to CSV and the tech constants.

**B:** design the clean experiment matrix (Step 6):
- **held fixed:** total memory, DRAM type, thermal limit, model/batch/context
- **varied:** package only, under equal silicon (lead) and equal footprint
- **DRAM-type sweep** as a separate experiment
- **batch sweep** to show where utilization stops binding

**B's agent:**
> Implement the experiment matrix as a reproducible sweep with versioned JSON output.

## D4, Sat Dec 12: capture FF layout (A) / Step 4 calibration (B)

**A:** **custom layout** of the TSPC capture flip-flop. Interpret the result: does capture energy
still dominate the 3D link post-layout? Does the cell area raise p\* above the driver's?

**A's agent:**
> Post-layout capture characterization; update p\* with the binding cell.

**B:** decide which published TPU v1 numbers (die area, clock, TOPS, power, buffer size, DDR3
bandwidth) and which Eyeriss energy ratios the tile is calibrated to, and what "calibrated" means
(which constants may move, and the tolerance).

**B's agent:**
> Calibrate per B's spec: scale the constants allowed to move, report the residuals, and add a regression test that the tile reproduces the anchors within tolerance.

## D5, Sun Dec 13: MILESTONE 1 (measured silicon + honest tiling feed the headline)

**Agent:**
> Load all extracted values, rerun the Step 6 matrix, write `notes/what_changed.md` (old → new → cause), and regenerate the headline figures.

**Both (30 min):**
- With extracted C_T, real p\*, utilization and equal silicon, what is the 3D vs. 2D gain in Tok/J
  and Tok/s, and what limits each package?
- Decide what the remaining days must show.

**A:** design the SRAM column experiment (if adopted on D1):
- 6T sizing
- 64/128/256 cells per bitline
- precharge
- target bitline swing
- column mux
- StrongARM sense amp

## D6, Mon Dec 14: BUFFER

**Core:** catch-up.

**Stretch A, agent:**
> Generate and sweep the SRAM column netlists per A's spec; fit E_read(bank size), plus the port width.

**Stretch A, you:** debug the read, and judge the result against Horowitz and 0.065 pJ/bit.

## D7, Tue Dec 15: Step 7, bit-to-pad assignment

**B (with A's extracted C_T):** formulate the assignment problem: minimize
E = Vnewᵀ C_T (Vnew − Vold) VDD² over permutations of logical bits onto pads, given the measured bit
correlations per traffic category. It's a quadratic assignment problem. Choose the method (greedy
from the correlation structure, then local search or simulated annealing). Decide whether shield
pads are allowed and what area each costs.

**B's agent:**
> Implement the solver per B's formulation. Compare it against raw packing, MSB-grouped packing and Bus-Invert on real Qwen3/Qwen4 weight slices across early/mid/late layers. Report energy/bit and wire overhead.

**A:** check the SRAM column results (if run), and decide the bank organization the tile assumes.

## D8, Wed Dec 16: Step 2, fits and corners

**A:** decide the fit form and tolerances for the analytical-vs-post-layout fit; interpret the
SS/TT/FF corner results (which signaling fails, and where).

**A's agent:**
> Fit the analytical constants to SPICE/post-layout sweeps at all three corners, giving error bars on every per-bit energy and delay. Corner sweeps of the post-layout link.

**B:** decide which figures carry the report and which claims the error bars allow.

**B's agent:**
> Sensitivity (tornado) over the remaining fixed stand-ins (MAC energy, DRAM energy, SRAM read if not measured, the routing-overlap 15%).

## D9, Thu Dec 17: MILESTONE 2 (results frozen)

**A:** judge the silicon results: which assumptions in the scope doc's "Where it comes from today"
table were wrong, and by how much?

**B:** judge the system results: headline, crossovers, and the Step 7 saving beyond Bus-Invert.

**Agent:**
> Final runs, figures and tables with error bars; `validation/report.md` (TPU v1/Eyeriss residuals).

## D10, Fri Dec 18: report

**A:** write the circuits, layout and extraction sections. **B:** write the modeling, tiling,
calibration, experiments and Step 7 sections. **Both:** write the conclusions.

**Agent:**
> Assemble the LaTeX from our sections plus the generated figures, tables and bibliography. Update the scope doc to v2 with the final status.

## D11, Sat Dec 19: BUFFER, then submit
