# noblewoods: schedule, Dec 9–19 (3 h/day each)

This plan maps the handoff task list (T1–T10, `HANDOFF_FOR_PARTNER.md`) and the scope doc's Plan
steps 1–7 onto 11 days.

**The split:**
- **People:** circuit and layout engineering, design decisions, judging results, the report.
- **Coding agents:** setup, scripts, simulation runs, parsing outputs, refactors, tests, figures.

**Roles:**
- **A (silicon):** Cadence layout and extraction (extraction = Quantus pulling real resistances and
  capacitances out of a drawn layout).
- **B (system):** the kernel/tiling model, chip calibration, the experiment design, assigning bits to
  pads.

---

## First: three corrections to the scope doc and the handoff

1. **The "ridge point" sentence is backwards.** The ridge point (peak compute ÷ bandwidth, in FLOPs
   per byte) is where a chip switches from being limited by data movement to being limited by math.
   - Qwen4 at batch 8 does **7.8 FLOPs per byte**. That is *above* the 3D on-chip ridge
     (472 TOPS ÷ 118 TB/s = **4**), so the 3D on-chip link is **not** what limits speed.
   - What limits it is the DRAM link: the ridge is **39** for 3D-stacked DRAM (12 TB/s) and **197**
     for HBM (2.4 TB/s).
   - For 2D slab the on-chip ridge is 472 ÷ 1.97 = **240**, so 2D really is wire-limited.

   Rewrite: "decode is memory-bound for 2D wires and for DRAM; on 3D the on-chip link is no longer
   the limit."
2. **At batch 8 the 3D speed result would not survive the doc's own 3% utilization.** A 256×256
   weight-stationary array (each MAC holds one weight; tokens stream through) uses about B/256 of its
   columns in decode.
   - At B = 8 the math alone takes 2 × 20.5 G MACs ÷ (472 TOPS × 8/256) = **2.78 ms per step**.
   - The table reports 0.40 ms for 3D (DRAM-limited) and 2.66 ms for 2D slab.
   - So at batch 8, **all packages end up limited by array utilization at about the same speed.**
   - Energy (tokens per joule) barely changes, because unused MACs burn no switching energy.
     Tokens/s and "limited by" do change.
   - The handoff's "decode is memory-bound anyway" is not true for 3D. **The tiling model (T8) has to
     land before the headline comparison (T7).**
3. **"300× cheaper than a millimetre-scale wire":** say "than the 9.7 mm 2D route" (1,234 ÷ 3.9 ≈
   316×). Per millimetre the ratio is about 32×.

## Recommended answers to the open questions (scope doc page 18; handoff section 13)

| Question | Recommendation |
|---|---|
| SRAM boundary | No in-memory compute; keep the compute boundary at the array edge. But **simulate one SRAM bitline column**: precharge, the 6-transistor cells, column mux, and your StrongARM as the sense amplifier. After 3D, the SRAM read plus routing inside the SRAM is ~24× the bond, so its energy decides the headline, and 0.065 pJ/bit is at the low end of published values. Bring "bitline and sense amp" into scope at column level only. |
| What to claim from 45 nm | Ratios and crossovers. These hold up across process nodes: the 2D-wire vs. bond energy ratio (wire capacitance per µm barely scales while bond pitch shrinks), the low-swing crossover length, and decode being memory-bound. These don't: absolute tokens/J, and the MAC share of energy (logic shrinks faster than wires, which strengthens the thesis at newer nodes). |
| Headline comparison | **Equal silicon area** first, because it's fair on cost. Equal footprint second, labeled "3D gets about 2× the silicon". |
| Variation | Corners are enough. One Monte Carlo run on StrongARM input offset only if there's time, since offset is how low-swing receivers fail. |
| Calibration chip | TPU v1 (Google, ISCA 2017) for size, clock, power and throughput. Add **Eyeriss** (MIT, 65 nm, ISSCC/JSSC 2016–17) for **energy ratios** between memory levels: register file : array network : on-chip buffer : DRAM ≈ 1 : 2 : 6 : 200 per access, relative to one MAC. TPU v1 publishes no per-level energy split. |
| TPU v6 / GPUs (T9) | Future work. It's gated behind T2, T6 and T7 anyway, and none of those finish before Dec 17. |

## Rules

- **Commits:**
  - Authored as yourselves, no AI co-author trailers (handoff section 0).
  - Agents work on branches off `claude/admiring-hopper-o82f4s`.
- **Merging:**
  - Changes that keep the snapshot tests identical merge on green CI.
  - Changes that move numbers need a person's review; the agent drafts the "what changed and why"
    note.
- **PDK confidentiality:** agents see extracted numbers only, never PDK files (handoff T5).
- **Plain English:** every term gets one sentence of explanation at first use (handoff section 0).
- **Days off:**
  - Buffer days: D6 and D11.
  - Missed day: do its core work next session, then drop the next item on the cut list.

**Cut list (drop in order):**
1. StrongARM layout
2. Monte Carlo
3. Eyeriss anchor
4. T4 whole-model streaming check
5. T2 corner fits
6. flip-flop layout

**Never cut:**
- T8 tiling/utilization
- T7 clean matrix
- T5 I/O cell and pad-array extraction
- the equal-silicon headline

---

## D1, Wed Dec 9: T1 lands; decisions made

**Both (45 min):**
1. Settle the open questions and the three corrections.
2. Update the scope doc.
3. Send Prof. Verma the questions you still disagree on.

**A:** finalize the layout plan:
- pad size vs. pitch (2–10 µm)
- which metal the pads land on, where the ground reference is, how the stub wire is routed
- which cells you draw: driver + receiver and the flip-flop are core; StrongARM is a stretch

**B:** design the tiling model (T8). For each operator:
- the tile shape on the array
- how often weights are re-read
- MAC utilization (≈ min(1, B/256) for decode on a weight-stationary array)
- the order bits cross the wires (this feeds α, the switching rate, and M, the neighbour-interference
  factor)

**Agent:**
> Land fixes A–F (T1) and merge the latest `main` (9480c12) into the branch. Add snapshot tests of `build_tile` and `evaluate_model_on_tile` over a fixed grid of configs. Make the DRAM type an input independent of packaging (part of T7). Rerun `reproduce_all.py` and write `results/CHANGES.md`.

## D2, Thu Dec 10: T5 pad array / T8 implemented

**A:** own the pad-array geometry and judge whether the extraction is physical: are side couplings
symmetric, and does pad self-capacitance grow with pad area?

**A's agent:**
> SKILL script (Cadence's layout scripting language) that draws 3×3 to 8×8 top-metal pad grids at 2, 4, 6 and 10 µm pitch per A's spec. Run design-rule checks and Quantus extraction, build the capacitance matrix C_T, fit C_self, C_side and C_diag vs. pitch, store the summaries, and plot extracted vs. today's fitted formulas.

**B's agent:**
> Implement B's tiling model (T8), sensitivity knobs first: utilization, re-read, overlap. Rerun the Qwen4 batch-8 table.

**B:** read the new table. Does "limited by" become array utilization at B = 8? At what batch does
each package become limited by data movement again?

## D3, Fri Dec 11: T5 I/O cell / T7 experiment matrix

**A:** **draw the bond-pitch-limited driver + receiver**: the smallest cell that passes design rules
and fits under one bond. Its area gives the real pitch floor p\*.

**A's agent:**
> LVS (layout matches schematic) and Quantus on A's cell. Post-layout simulation at 1.8 GHz with random data through the extracted pad matrix: delay, energy per bit, maximum data rate. Store the summaries.

**B:** design the clean experiment matrix (T7):
- **held fixed:** model, batch, context, total memory, DRAM type, cooling limit
- **varied:** packaging only, under equal silicon (headline) and equal footprint
- **separately:** a DRAM-type sweep, and a batch sweep showing where utilization stops being the limit

**B's agent:**
> Implement the matrix as one reproducible sweep with versioned JSON output.

## D4, Sat Dec 12: T5 flip-flop / T6 calibration

**A:** **draw the TSPC flip-flop** (true single-phase clock: one clock wire, fewer transistors than a
transmission-gate flip-flop) that captures data at the 3D boundary. Then judge: post-layout, does
capture still dominate 3D link energy (68% in schematic)? Does this cell, not the driver, set p\*?

**A's agent:**
> Post-layout flip-flop characterization; update p\* with whichever cell is larger.

**B:** decide which TPU v1 numbers anchor the tile (die area, clock, TOPS, power, buffer size, DDR3
bandwidth) and which Eyeriss ratios. Decide which constants may move to match, and the tolerance.

**B's agent:**
> Calibrate per B's spec (T6). Report % error per anchor, and add a test that keeps the tile within tolerance.

## D5, Sun Dec 13: MILESTONE 1 (layout and tiling feed the headline)

**Agent:**
> Load all extracted values, run the T7 matrix, write `notes/what_changed.md` (old number → new number → cause), regenerate the headline figures. Make real-weight bit statistics the default when the checkpoint is cached, and print the source (T3).

**Both (30 min):** with extracted capacitances, real p\*, utilization and equal silicon, what is the
3D vs. 2D gain in tokens/J and tokens/s, and what limits each package? Decide what D7–D9 must show.

**A:** design the SRAM column experiment (if adopted on D1):
- cell sizing
- 64/128/256 cells per bitline
- precharge
- target bitline swing
- column mux
- the StrongARM sense amp

## D6, Mon Dec 14: BUFFER

**Core:** catch up.

**Stretch:**
- **B:** design the T4 sampling plan: which layers, projections and experts, and how to capture KV
  cache and activation traffic from a small model.
  - **B's agent:**
    > Run the T4 sampling plan and produce convergence and layer-spread plots.
- **A's agent:**
  > Generate and sweep the SRAM column netlists per A's spec.
  - **A:** debug the read and judge the result against Horowitz and 0.065 pJ/bit.

## D7, Tue Dec 15: T5 bit-to-pad assignment

**B (with A's extracted C_T):** formulate the assignment: choose which logical bit goes on which pad to
minimize E = Vnewᵀ · C_T · (Vnew − Vold) · V_DD² over real weight streams. Bits that switch together
should be neighbours; bits that switch opposite should be apart. Choose the method (greedy from bit
correlations, then local search) and whether shield pads are allowed, at what area cost.

**B's agent:**
> Implement it. Compare against raw packing, MSB-grouped packing and Bus-Invert on real Qwen3/Qwen4 slices from early, middle and late layers. Report energy per bit and extra wires.

**A:** judge the SRAM column results (if run) and decide the bank organization the tile assumes.

## D8, Wed Dec 16: T2 fits and corners

**A:** choose the fit form and the tolerance (handoff target ±5% on held-out points). Judge the
fast/typical/slow corner results: which signaling fails, and where?

**A's agent:**
> T2: sweep and least-squares fit at all three corners, including post-layout data, with error bars in JSON. The roofline reads the fitted constants.

**B:** decide which figures carry the report and which claims the error bars allow.

**B's agent:**
> One-at-a-time sensitivity over the constants that are still fixed (MAC energy, DRAM energy, SRAM read if not simulated, the 15% routing overlap).

## D9, Thu Dec 17: MILESTONE 2 (results frozen)

**A:** judge which entries in the "Where it comes from today" table were wrong, and by how much.

**B:** judge the headline, the crossovers, and the bit-to-pad saving beyond Bus-Invert.

**Agent:**
> Final runs; figures and tables with error bars; calibration residuals.

## D10, Fri Dec 18: T10 report

**A:** write the circuits, layout and extraction sections. **B:** write the modeling, tiling,
calibration, experiments and bit-to-pad sections. **Both:** write the conclusions.

**Agent:**
> Assemble the LaTeX with generated figures and tables. Update the scope doc to v2.

## D11, Sat Dec 19: BUFFER, then submit
