# noblewoods v0.2: 11 days, 3 h/day each, due Sat Dec 19

The audit (T1-T12) and the target architecture are in `docs/PLAN_TWO_WEEKS.md`. This file is the
schedule.

**Roles:**
- **A (hardware):** the tech file, interconnects, memory cost, calibration.
- **B (system):** the IR, the residency planner, model builders, the CLI.

Each reviews the other's PRs.

## Rules

**Each 3-hour day:**

| Block | What happens |
|---|---|
| 0:00-0:10 | Stand-up |
| 0:10-0:55 | **Hands-only:** derive, read, write the spec and the acceptance test. No agent writes code. |
| 0:55-2:30 | **Agent driving:** one branch, the prompt below. Plan mode for multi-file changes. Read diffs as they land. |
| 2:30-3:00 | **Swap review:** `/code-review` plus your own read of the other student's PR. Merge only if CI is green and you can explain the change. Then one line in `notes/learning_log.md`. |

**Invariants:**
- `main` stays green and usable after every merge.
- Refactors keep `tests/golden/` bit-identical.
- A PR that changes numbers is labeled `model-change`, with a `CHANGELOG.md` line whose "why" is
  written by the *other* human.
- Agents never add constants outside the tech file and never loosen tests.

**Setbacks:**
- **Missed day:** don't shift the schedule. Next day, do that day's **Core**, then drop the top item
  of the cut list below.
- **One person out:** the other stays on their own track and clears the review backlog. Nobody takes
  over the other's branch.
- **Buffer days:** D6 (Mon 14) and D11 (Sat 19). If you're on track, use them for **Stretch** items.
- **Agent stuck for more than 30 min:** stop it, shrink the task, restart with a narrower prompt.

**Cut list (drop in this order):**
1. Monte Carlo UQ
2. `calibrate` fitting
3. Qwen4 from config (keep Inkling)
4. the extending guide
5. the second demo

**Never cut:**
- golden tests
- the capacity check
- bandwidth = min over limits
- tech-file provenance
- `what_changed.md`

## Starting knowledge → code (use it in the hands-only blocks)

| Class | Code | Check by hand |
|---|---|---|
| L3: tp = 0.69·R·C | `r_inv_1x_ohm`, `c_in_1x_ff` | FO4 = 0.69·4230·(0.89 + 3.56) fF = **12.99 ps** (13.01 measured) |
| L7: α = p0·p1 | `alpha_01 = 0.25` | random bits: ½·½ |
| L3: Miller 2·CGD | `coupling_miller` | 1.92x delay swing between same-direction and opposite-direction neighbors |
| L5 + L12: Elmore, repeaters | `eval_2d_wire_analytical` | M6 l_opt **342 µm**, k_opt **38** |
| L4: CV², short-circuit ≤ 10% | the `1.12` factor | 2 mm M6 wire-only energy = 0.25·0.198·2000 fF·1 V² = **0.099 pJ** vs. 0.242 pJ in total: where does the rest go? |
| L7: EDP, VDD,opt = 1.5·VT | `optimize_vdd_link` | 0.48 V vs. the tool's 0.55-0.65 V: why? |

**New material you'll need:**
- SRAM read path (L6 precharge + L12 low swing)
- HBM/DRAM energy
- rooflines (*How to Scale Your Model*)
- Accelergy/Timeloop structure

---

## Day 1, Wed Dec 9: CI + goldens

**A, hands:** run `gen_fo4_calibration_cir` in ngspice yourself; do the FO4 and α checks.

**A, agent:**
> Add `.github/workflows/ci.yml` (Ubuntu, Python 3.11 + 3.13, `apt-get install -y ngspice`, a pinned `requirements.txt`, unittest). Fix the README (21 tests; ngspice 42 works). Add a `CLAUDE.md` with the invariants from `docs/DAY_BY_DAY.md`. No source changes. Done = CI green.

**B, hands:** compute Dense-3B bytes and FLOPs per token by hand. Key: 1.93 GB of weights (it's
really 1.93B parameters, so file a rename issue), 235 MB of KV at S = 4K, AI ≈ 2.3 (18.9 at B = 64).

**B, agent:**
> Write `tests/test_golden.py`: snapshot all numeric fields of `build_tile` (3 topologies × sram {2, 16, 64} × vdd_link {0.55, 1.0}) and of `evaluate_model_on_tile` (3 models × 3 topologies × tiers {none_on_die, hbm_25d_interposer, dram_3d_stacked} × B {1, 8, 64}) to `tests/golden/*.json`, rel tol 1e-9. Add `scripts/update_goldens.py`, gated behind a `--i-know-this-changes-the-model` flag. Prove a perturbed constant fails the test. Touch only tests/ and scripts/.

---

## Day 2, Thu Dec 10: namespace move (A) / IR design (B)

**A, hands:**
1. Read Horowitz 2014 (the 45 nm MAC and SRAM numbers).
2. Write the tech schema `{value, unit, kind: measured|literature|estimated|fitted, source, range}`
   and fill ranges for the ~15 key constants in `notes/tech_ranges.md`.
3. Mark p\* as `estimated`: its parameters are tuned to the assumed answer.

**A, agent:**
> Move `arch/`, `silicon/`, `workloads/` and `baselines/` to `noblewoods.hw`, `noblewoods.circuits`, `noblewoods.workload` and `noblewoods.baselines`. Leave re-export shims with a DeprecationWarning at the old paths. pyproject installs only `noblewoods*`. Goldens bit-identical. Done = a clean-venv `pip install -e .` plus the full suite passes.

**B, hands:**
1. Read `_evaluate_model_core` until you can trace one op (Dense L0 FFN, B = 1, 3D) by hand.
2. Write `notes/ir_design.md` with the fields `footprint_bytes`, `reuse_count`,
   `residency_class` ∈ {weights, weights_looped, kv_cache, recurrent_state, lookup_table, optimizer_state, activations}
   and `loop_group`.
3. Write `tests/test_ir_no_names.py`.

**B, agent (read-only until A's PR merges):**
> List every place in `workloads/roofline_bridge.py` that depends on operator names or on model-specific structure, with line numbers, in `notes/name_coupling.md`. Don't edit code.

---

## Day 3, Fri Dec 11: tech file (A) / clean IR (B)

**A, hands:** spot-check 10 inline literals in `circuits/` and `hw/` (e.g. `26.0*fo4`, `1150` µm²/MAC,
`0.032` pJ, `0.35`): what is each, and where did it come from?

**A, agent:**
> Implement `noblewoods/tech/loader.py` (a `TechNode` loaded from `tech/45nm.yaml`, per `notes/tech_ranges.md`). Move every `Tech45nm` field and every inline physical literal in `hw/` and `circuits/` into the YAML. Keep `Tech45nm()` as a wrapper. Goldens bit-identical. Done = grep finds none of the moved literals in the code.

**B, hands:** predict which goldens could break if residency logic stops using names. Answer: none,
if you did it right.

**B, agent:**
> Add the IR fields from `notes/ir_design.md` to `OperatorWorkload`. Set them in all builders and importers. Replace every name-based branch listed in `notes/name_coupling.md` with field-based logic. Goldens bit-identical; `tests/test_ir_no_names.py` passes.

---

## Day 4, Sat Dec 12: first model changes. Write predictions first.

**A, hands:**
1. Derive Bakoglu l_opt and k_opt yourself.
2. Explain the gap between 0.099 pJ (wire only) and 0.242 pJ (total).
3. SRAM read path: pick a port width for a 64 KB bank and justify it.
4. Predict: with port limits on, how much does 3D bandwidth drop from 306.7 TB/s (≈ 5,325 bits/cycle
   per bank)?

**A, agent:**
> Add an `Interconnect` protocol (`limits()`, `energy_per_bit()`, `area_per_lane()`, `delay()`) and port the 2D, 2.5D and 3D eval functions behind it. Tile bandwidth = min over {lanes, SRAM ports (banks × port_bits × f, port_bits from YAML), MAC consumption}; expose `binding_limit`. Model change: regenerate goldens, CHANGELOG with the why left TODO. Done = a test where each limit binds in at least one config.

**B, hands:**
1. Design the residency planner on paper: greedy by reuse per byte, with a capacity check.
2. Work Qwen4, B = 1, 16 MB by hand: does one DeltaNet layer's state (1 MB) fit? All 30 MB? The
   1.47 GB of weights per token?
3. Write `tests/test_residency.py` first:
   - capacity never exceeded
   - everything placed somewhere
   - more SRAM never costs more energy
   - too-large models raise `CapacityError`

**B, agent:**
> Add `MemoryLevel` and `Hierarchy` (`hw/memory.py`) and a planner (`mapping/residency.py`) that passes my tests. Remove the `none_on_die` default; keep it only behind `assume_infinite_sram=True`, with a warning. Model change: goldens, CHANGELOG with the why left TODO.

**Swap review:** each of you writes the CHANGELOG "why" for the *other's* change.

---

## Day 5, Sun Dec 13: integration. MILESTONE 1: the honest core is shipped

**Both, hands (0:10-1:10, longer than usual):**
1. Write predictions.
2. Rerun the audit (`scripts/audit_memory_tier_sensitivity.py`) and the ported figures.
3. **Write `notes/what_changed.md` yourselves:** old claim → new number → cause → do you believe it.

**A, agent:**
> Port fig1 (SPICE vs analytical) and fig6 (StrongARM crossover) into `examples/` using only the public API. No physics changes.

**B, agent:**
> Port fig3 (dual roofline) and fig8 (Inkling loop cliff) into `examples/` using the new hierarchy (HBM as the external level).

---

## Day 6, Mon Dec 14: BUFFER

**Core:** catch up on anything unfinished from D1-D5.

**Stretch (if on track):**

- **A, agent:**
  > SRAM read energy = f(bank size) from YAML, not scaled by data activity. Model change.
- **B, agent:**
  > (1) Remove the Inkling attn_proj step at cache_hit = 0.5 so it's continuous. (2) AdamW traffic: fp32 master + m + v read/write + grad + bf16 copy (≈ 28-32 B/param), with the breakdown in the docstring. (3) Label 'sparse-active Muon' as needing lazy momentum. (4) The real-weight loader tags `synthetic_fallback` and warns. Model change.

---

## Day 7, Tue Dec 15: models from configs (B) / calibration (A)

**B, hands:**
1. Fetch **only** `config.json` for Inkling 2 Mini and Qwen4-35B-A3B into `configs/`. If the sandbox
   blocks Hugging Face, fetch them on your laptop.
2. Count one layer's parameters by hand. Check against the model card (Inkling: 26.4B total / 3.4B
   active / 5.4B effective).

**B, agent:**
> `from_hf_config(path)` built from blocks (gqa, sliding_window, moe + shared, deltanet, sparse_attention(indexer budget), loop_schedule), emitting the IR with residency fields. Tests: parameter counts within 2% of `tests/model_cards.json`. Print where it disagrees with the hand-written builders; don't silently choose.

**A, hands:**
1. Run one 2D M6 2 mm deck. Compute E = |Q|·VDD from the measured supply charge yourself.
2. Choose which literals to fit from SPICE: the SA floor `0.032`, the short-circuit `1.12`.

**A, agent** (cut-list #2: if behind, do only the tolerance test):
> `noblewoods calibrate`: run the existing ngspice sweeps, fit the coefficients in `notes/calibration_plan.md` by least squares, write `tech/45nm.calibrated.yaml` (`kind: fitted`, residuals, ngspice version). Test analytical vs SPICE within 8% delay / 15% energy; skip if ngspice is missing.

---

## Day 8, Wed Dec 16: the user-facing surface

**A, hands:** choose ranges and distributions for UQ. Derive by hand how the 3D/2D ratio changes with
E_sram. Predict the #1 constant in the tornado.

**A, agent:**
> `noblewoods/uq/tornado.py`: one-at-a-time sensitivity over TechNode ranges for any `f(tech) -> dict`, ranked, seeded, parallel. (Monte Carlo only if time; it's cut-list #1.)

**B, hands:** write down what `explain` must print for one run (binding limit, energy by
level/link/category, the `estimated` constants it depends on). Mock the output by hand first.

**B, agent:**
> CLI: `noblewoods evaluate | sweep | explain` (and `calibrate` if A's work landed). JSON output with `schema_version: 2` plus a JSON-Schema file and a test. `explain` output matches my mock in `notes/explain_mock.txt`.

---

## Day 9, Thu Dec 17: extensibility test. MILESTONE 2

**Both, hands (0:10-1:40, no agent at all):**
- **A:** add one interconnect (e.g. a UCIe-style 2.5D link) through the public API.
- **B:** add one model from a raw config (e.g. OLMoE or gpt-oss-20b).
- Both: log every friction point as an issue. Target ≤ 50 lines, with no edits to core files.

**Agents (1:40-2:30):**
> Fix friction issues #… without breaking goldens.

**If time:**
> Draft `docs/extending.md` from our two real extensions.

Then edit the draft yourselves.

---

## Day 10, Fri Dec 18: release candidate

**A, agent:**
> Move unported research code into `noblewoods/contrib/` with a README saying it's experimental and not validated: the receiver zoo beyond StrongARM, Domino, PVT, the seq FF zoo, training/Muon, collectives, Della, `run_day*.py`. Rename the two professor-named POV docs to audience-based names and fix the links. Rewrite the README around install → evaluate → explain → extend.

**B, agent:**
> Two example notebooks/scripts run in CI: (1) a 2D vs 3D regime map across hierarchies, with tornado bands; (2) Inkling 2 Mini residency vs SRAM size and loop count 1-5.

**Both, hands:**
1. Fresh-clone install on a laptop that has never run the repo. Time it and fix each hiccup.
2. Write the user guide by hand (agents may only fix grammar).

---

## Day 11, Sat Dec 19: BUFFER + submit

**Core:**
1. Finish anything left. CI green.
2. Tag `v0.2`.
3. Rehearse a 10-minute demo:
   - the architecture
   - a live `explain`
   - the regime map
   - `what_changed.md`
   - the extensibility test
4. Submit.

**Stretch (only if everything else is done):** Monte Carlo UQ, or a Spectre run of
`cadence_decks/` if you have Cadence access.

---

## Done = by Dec 19

- `pip install` works.
- The tool refuses impossible inputs (capacity, ports).
- `explain` shows the binding limit, the breakdown, and provenance.
- Every constant has a source and a range.
- Models load from `config.json`.
- 2 demos, CI green.
- `what_changed.md` and the extending guide exist.

Each of you can redo your track's hand checks and add a component in under an hour without an agent.
