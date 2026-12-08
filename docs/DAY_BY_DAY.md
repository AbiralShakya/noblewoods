# noblewoods v0.2: 11 days, 3 h/day each, due Sat Dec 19

**The split.** Humans do only design, circuit engineering, judgment and the report. Everything
mechanical goes to agents: setup, file moves, running sims, parsing, loading data, regenerating
figures, CI, packaging, changelog drafts.

**Roles:**
- **A (silicon):** custom layout and circuit design on the course 45 nm PDK, plus interpreting the
  measurements.
- **B (system):** the tool's architecture, the modeling methods, and the system experiments.

The audit and target architecture are in `docs/PLAN_TWO_WEEKS.md`.

## How agents run

- Each person keeps an agent running for their whole session.
- If department policy allows, A's agent runs on the Cadence server and handles everything except
  GUI layout:
  - library setup and `cds.lib`
  - SKILL generation of regular structures
  - DRC/LVS/PEX batch runs
  - Spectre/OCEAN runs
  - parsing and writing the tech file
- **PDK confidentiality:** check whether course policy lets an agent read PDK files. If not, the
  agent writes generic scripts and only ever sees extracted numbers.
- **Merging:**
  - Refactor PRs that keep `tests/golden/` bit-identical auto-merge on green CI.
  - Only `model-change` PRs (numbers moved) get human review. The agent drafts the CHANGELOG "why";
    you accept it or correct it.
- **Report notes:** the agent appends each result (number, figure, one-line meaning) to
  `notes/report_material.md` automatically.

**Setbacks:**
- **Buffer days:** D6 and D11.
- **Missed day:** do its Core next session and drop the next item on the cut list.

**Cut list (drop in order):**
1. StrongARM layout
2. Della real-weight run
3. PVT corners
4. the `calibrate` fitting
5. Qwen4 from config
6. the TSPC layout

**Never cut:**
- measured metal RC, pad capacitance and SRAM read energy
- the capacity check
- bandwidth = min over limits

**Fallback:** if the Cadence/PDK flow isn't working by the end of D1, the agent switches A to SKY130
(Magic, Netgen, ngspice, fully scriptable).

---

## D1, Wed Dec 9

**A:** decide the silicon measurement plan:
- what gets measured vs. what stays from literature (the Cu-Cu bond contact has no PDK layer)
- which wire layers and widths are representative of 2D global routing
- the pad geometries
- which I/O and capture cells are worth custom layout

**A's agent:**
> Set up the Cadence workspace on the course PDK. Port `cadence_decks/` to the PDK models, run them in Spectre, and produce an ngspice-vs-Spectre comparison table (FO4, 2D wire, 3D bond).

**B:** design the tool's architecture:
- interfaces: TechNode, Interconnect, MemoryLevel/Hierarchy, workload IR with residency fields,
  Report with binding limit and provenance
- the residency/capacity semantics

Write it as `docs/ARCHITECTURE.md` + ADRs.

**B's agent:**
> CI, `CLAUDE.md`, golden tests, then the `noblewoods.*` package restructure and the provenance-tagged tech file per the ADRs.

---

## D2, Thu Dec 10

**A:** design the hybrid-bond pad-array proxy:
- pad size vs. pitch, landing metal, ground reference, stub routing
- how to separate pad self-capacitance from neighbor coupling in the extraction

**A's agent:**
> SKILL-generate the wire test structures (M4/M6/M8) and the pad arrays (p = 2, 4, 10 µm) per my spec. Run DRC + PEX, fit r, c_gnd, c_coup and C_self/C_axial/C_diag, write them to the tech file as measured, and plot measured vs. the old guessed values.

**B:** design the residency planner algorithm (what lives on-die vs. spills, and how looped weights,
KV cache and recurrent state are prioritized) and the bandwidth-limit model (bond lanes vs. SRAM ports
vs. MAC consumption).

**B's agent:**
> Add the IR fields, remove all name-based logic from the evaluator, and implement the Interconnect protocol with bandwidth = min over limits.

---

## D3, Fri Dec 11

**A:** **custom layout** of the 3D link TX driver + RX (pitch-limited: the goal is the smallest
DRC-clean cell that fits under a bond). This cell area is the real minimum bond pitch (p\*) for
full-swing I/O.

**A's agent:**
> DRC/LVS/PEX of A's cells; a post-layout testbench (PRBS at 1.8 GHz through the extracted pad array) measuring delay, energy/bit and max rate. Write the results to the tech file.

**B:** review the D2 measurements as they land. Decide what the tool should do with measured vs.
literature vs. estimated values (uncertainty ranges, what `explain` flags).

**B's agent:**
> Memory hierarchy + residency planner + `CapacityError`. Retire the `none_on_die` default. Model change: regenerate goldens and draft the CHANGELOG.

---

## D4, Sat Dec 12

**A:** **custom layout** of the TSPC capture flip-flop for the 3D boundary, then interpret the results:
does capture energy dominate the link post-layout, as the repo claims from schematic sims?

**A's agent:**
> Post-layout capture-energy characterization, with results into the tech file.

**B:** first look at the system results with the measured hardware. What changed from the old claims,
and why? Decide whether any modeling assumption needs redesign.

**B's agent:**
> Load all measured data, rerun the audit and the core figures (dual roofline, iso regimes, Inkling loop cliff, SPICE/Spectre vs. analytical), and write `notes/what_changed.md` (old → new → cause) for us to review.

---

## D5, Sun Dec 13: MILESTONE 1 (measured silicon drives the tool)

**A:** design the SRAM read-energy experiment, the most influential constant in the whole model:
- 6T sizing from the PDK
- bitline length (64/128/256 cells per bitline)
- precharge scheme
- bitline swing target
- column mux
- the sense amp (reuse the StrongARM)

Choose it, then debug the read when it fails.

**A's agent:**
> Generate parameterized SRAM column netlists from my spec, sweep them, extract read energy/bit and delay, fit E_read(bank size, organization) as a function in the tech file, and derive the port width for the bandwidth limit.

**Both (30 min):** does the 2D-vs-3D story hold with measured numbers? Decide what the final
experiments must show.

**B's agent:** physics fixes from the audit:
> SRAM energy without activity scaling, AdamW traffic, Inkling cache-hit step, sparse Muon label, real-weight fallback labeling.

---

## D6, Mon Dec 14: BUFFER

**Core:** catch-up.

**Stretch A:** finish the SRAM characterization.

**Stretch B:**
- **B's agent:**
  > Fetch the official `config.json` files and diff them against the hand-coded Inkling/Qwen4 specs.
- **B:** decide how to resolve each disagreement.

---

## D7, Tue Dec 15

**A:** interpret the SRAM results against Horowitz, CACTI and the repo's 0.065 pJ/bit. Decide the
bank organization the tile model should assume.

**A's agent:**
> Corner sweep (SS/TT/FF × temperature × VDD 0.65-1.0) of the post-layout link and the capture cell. Report which signaling fails and where.

**B:** design the model-builder abstraction (blocks: GQA, sliding window, MoE + shared expert,
DeltaNet, sparse attention, loop schedule) and how configs map onto it.

**B's agent:**
> Implement `from_hf_config()` from those blocks, with parameter-count tests against the model cards.

---

## D8, Wed Dec 16

**A:** decide what is calibrated against post-layout data, and the acceptable tolerances. If ahead,
**custom layout** of the StrongARM receiver for the 2D long-wire case (cut-list #1).

**A's agent:**
> `noblewoods calibrate`: fit the analytical model to the Spectre/PEX data, write the calibrated tech file, add tolerance tests.

**B:** design the final experiments that are the report's system results:
- a 2D vs. 3D regime map across memory hierarchies
- Inkling loop count 1-5 vs. SRAM size
- Qwen4 state/KV residency
- a GPU-like validation point

**B's agent:**
> CLI `evaluate | sweep | explain`, a tornado sensitivity over tech-file ranges, the versioned JSON schema.

---

## D9, Thu Dec 17: MILESTONE 2 (results frozen)

**A:** judge the silicon results. Which repo claims survived measurement and which didn't?

**A's agent:**
> Build the silicon results tables (estimated vs. measured for every constant) and figures.

**B:** judge the system results and the validation gap.

**B's agent:**
> Run the experiment grid, produce the figures with sensitivity bands and `validation/report.md`. Optionally submit the Della Qwen4 C_T job.

---

## D10, Fri Dec 18: report

**A:** write the circuits/layout/measurement sections.
**B:** write the tool and system-results sections.
**Both:** write the conclusions.

**Agents:**
> LaTeX assembly from `report_material.md`, generated figures/tables, bibliography. Move unported code to `contrib/`, rename the professor-named POV docs, rewrite the README, fresh-clone install test.

---

## D11, Sat Dec 19: BUFFER, then submit

Finish the report and rehearse the demo. The agent tags v0.2.
