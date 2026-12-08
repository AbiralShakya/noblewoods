# noblewoods: Audit, Re-Scope, and a Two-Week Plan for Two Students Working With Agents

*Written 2026-12-08 after a full read of the repo at `1b8c735`. Every number below can be re-run with
`python3 scripts/audit_memory_tier_sensitivity.py` and `python3 -m unittest discover -s tests`.*

---

## 1. What the repo is

A Python model that links 45 nm circuit physics to LLM decode and training efficiency:

```
silicon/   ngspice netlists + closed-form Elmore/Bakoglu models for wires, hybrid bonds, interposers, receivers
arch/      one compute tile: 256x256 MAC array + banked SRAM, laid out as 2D / 2.5D / 3D
workloads/ per-operator FLOPs and bytes for Dense-3B, Inkling 2 Mini and Qwen4-35B-A3B; evaluator; C_T bit statistics
scripts/   run_day1..5 generate 18 figures and 5 JSON files; Della Slurm job
docs/, report/, chapters/   about 1,000 lines of prose plus two LaTeX PDFs
```

About 6,800 lines of Python and 3,000 of prose and LaTeX, written in a 5-day sprint. With ngspice
installed (Ubuntu's ngspice 42 works) all 21 tests pass in about 11 seconds.

The core idea holds up and is worth keeping: link bandwidth and energy per bit come from layout
(capacity, pitch, supply voltage), not from fixed constants. That splits the single roofline ridge
into a time ridge and an energy ridge. The SPICE vs. analytical match on the wires is good (3-6%
delay error, about 15% energy error, with the cause explained).

## 2. What has to be corrected (ranked by how much it changes the conclusions)

### Critical: these change the headline results

1. **Every headline Tokens/J figure assumes the whole model streams out of a 16 MB on-die SRAM.**
   The default `memory_tier="none_on_die"` charges every weight byte at on-die SRAM energy. Qwen4
   moves about 1.47 GB per decode token and holds about 19 GB of NVFP4 weights in total. The docs
   call this "per-tile normalization", but it removes the dominant cost.
   With weights placed honestly in memory that can actually hold them, the 3D advantage shrinks a lot:

   | Qwen4-like, B=8, S=4K | 3D/2D Tok/J |
   |---|---|
   | all on-die (repo default) | **10.0x** |
   | 3D-stacked DRAM tier | 2.1x |
   | HBM over a 2.5D interposer | 1.3x |
   | off-package LPDDR | 1.1x |

   The headline claims ("5.3-5.6x", "34.7x compound", "783 / 950 Tok/J") are therefore not supported
   as stated. The real lever for large models is the memory tier. 3D SRAM-on-logic only pays off when
   the hot working set fits on-die.
2. **3D bandwidth is not limited by the SRAM ports.** The 306.7 TB/s figure needs each 64 KB
   sub-bank to supply about 5,300 bits per cycle, which a single-ported bank cannot do. A switch for
   this, `cap_sram_ports`, already exists but is off; turning it on gives 118 TB/s. Bandwidth should be
   `min(bond lanes, SRAM port width x banks, what the MAC array can consume)`.
3. **The SRAM energy anchor (0.065 pJ/bit) looks low.** This constant sets the floor that limits 3D
   gains. Horowitz's ISSCC 2014 table lists about 10 pJ per 64-bit read from an 8 KB SRAM (about
   0.16 pJ/bit), rising with array size. Check this against the paper. At 0.25 pJ/bit the on-die 3D
   gain halves (10.0x to 4.9x). SRAM read energy is also multiplied by data toggle activity
   (`alpha_scale`), which is wrong for precharged bitlines. Make it depend on bank size and drop the
   activity scaling.
4. **The 2D baseline is a strawman, and "iso-die" does not hold silicon area equal.**
   - The 2D bus uses one M8 layer and 35% of two die edges, and every bit travels about 9.7 mm. Real
     2D accelerators spread SRAM banks next to the compute; the checkerboard variant is closer to that.
   - The iso-die 3D option gets about 0.98·A of logic plus a stacked SRAM die, so roughly twice the
     silicon of the 2D option. Add iso-silicon and iso-cost comparisons.
5. **External memory capacity is never checked.** The 3D-DRAM tier is 8 GB, but the Qwen4 model is
   about 19 GB.

### Correctness and honesty fixes

6. **The "bottom-up p\*" is circular.** In `estimate_45nm_io_layout_area`, `poly_cols`, `m1_tracks`
   and `routing_margin` are chosen so the result matches the hand-entered defaults. The transistor
   lists are computed but never enter the area. The notes say "Virtuoso ..." but no layout exists.
   Label these values as estimates until a real layout replaces them.
7. **The model specs are hardcoded from secondary reports.** Both models are real: Inkling 2 Mini was
   released 2026-11-20 and Qwen4-35B-A3B on 2026-12-04. Press coverage disagrees on Qwen4's active
   parameter count (3B vs. 3.8B), its layer count (40 vs. 48), and the Engram table size (the
   Qwen3.8-Flash-Next preview reportedly about 51B, the repo 20.5B). Load the specs from the official
   `config.json` and test them against the model cards.
8. **Small bugs in the model code:**
   - In `build_inkling_2_mini`, `attn_proj` jumps from fetching `(1-hit)` of the bytes to 0 bytes at
     `cache_hit >= 0.5`.
   - The Qwen4 parameter count uses 29e6 for every layer, even though the QSA projections are a
     different size.
   - In `analytical.py` there is a leftover `# wait:` comment.
9. **Training traffic:**
   - AdamW is charged 16 B/param, but reading and writing an fp32 master copy, m and v, plus the grad
     and a bf16 copy, is about 28-32 B/param.
   - "Sparse-active Muon" is not standard Muon. Momentum on experts that were not touched still decays
     and still applies, so skipping them only works with lazy momentum. That is an algorithm change and
     needs to be labeled as one.
10. **Real-weight C_T results quietly fall back to synthetic data.** The committed JSON uses Qwen3-0.6B
    layer 0. Without that model in the local HF cache, the same code silently switches to a synthetic
    surrogate, and the tests still pass. It should fail loudly or label its output, and sample more
    than layer 0.
11. **Reproducibility:**
    - The README says ngspice 47 and 19 tests. There are actually 21 tests, and ngspice 42 works.
    - There is no pinned environment and no CI.
    - `reproduce_all.py` overwrites the committed results.
    - The docs hand-type numbers to 3-4 significant figures, and those will drift from the code.
12. **Two docs are titled after real professors** (`ML_SYS_POV_TRI_DAO.md`,
    `VLSI_POV_NAVEEN_VERMA.md`). Rename them by audience ("ML systems view", "VLSI view") so no views
    are attributed to real people.

## 3. Scope adjustment

As it stands, the repo makes more claims than two students can defend: 18 figures, PVT corners, a
receiver zoo, Domino, training with Muon, collectives, a Pareto CLI, FX/CUDA-graph adapters, Slurm
jobs, and two reports. **Narrow it to one question that can be answered honestly:**

> *For LLM decode on a 45 nm compute tile, when does 3D hybrid-bonded SRAM-on-logic beat a
> well-designed 2D tile in tokens per joule? Answer this with off-chip weight traffic, SRAM port
> limits, and SRAM energy all modeled honestly, and with error bars.*

The expected answer is a regime map. 3D wins big when the hot working set fits on-die: small or edge
models, KV/recurrent state, Inkling's looped core (with the variable 1-5 loop count, a natural case
study), prefill, and large batches. For big-MoE decode, the memory tier dominates and 3D-stacked DRAM
is the lever that matters. This is a smaller claim, but it is correct, and the regime boundary is new.

| Keep (core) | Keep as one case study | Park (mark "exploratory, not validated") |
|---|---|---|
| `silicon/` wire, bond and interposer models plus their SPICE checks | StrongARM low-swing crossover | Hiraki95, Zhang98, Domino, PVT, sequential FF zoo |
| `arch/tile.py` (after the fixes above) | C_T bit statistics on real weights | training, Muon, collectives |
| `workloads/models.py` + evaluator | | Pareto CLI, FX/CUDA-graph adapters, Della Slurm |
| | | the two LaTeX reports (rewrite at the end) |

## 4. How to work with agents (rules for both students)

1. **Add a `CLAUDE.md` on day 1** with these rules:
   - Every physical constant carries a citation and a confidence level.
   - No number in a doc is typed by hand; it is generated from `results/*.json`.
   - Run the tests before every commit.
   - Keep PRs under about 300 lines.
2. **A student writes the spec and the agent implements it.** Each task starts as a short issue the
   student writes: what is wrong, what the fix is, and how a test proves it. The agent works on a
   branch. **The other student** reviews the diff (`/code-review` plus reading it themselves) before
   merging.
3. **Predict, then run.** Before regenerating a figure, write the expected result in
   `notes/predictions.md`. Every surprise becomes a learning item or a bug.
4. **Use agents for:**
   - explaining unfamiliar code
   - writing test scaffolding
   - refactors
   - plotting boilerplate
   - finding papers (but read the paper yourself before citing it)
5. **Don't use agents for:**
   - choosing a constant without a source you have read
   - writing conclusions
   - "making the tests pass" by changing the test
6. **Derive by hand once.** Each student derives one key equation on paper and checks it against the
   code. That is how you learn whether to trust the code.

## 5. Two-week plan

**Roles.** **A = VLSI/circuits** (silicon/, tile physical parameters).
**B = ML systems/architecture** (workloads/, evaluator, memory hierarchy). Both review each other's PRs.

### Week 1: understand it, then make the foundations honest

| Day | Student A (VLSI) | Student B (ML systems) | Exit check |
|---|---|---|---|
| 1 | Set up the environment (ngspice, pinned `requirements.txt`, a GitHub Actions CI job that installs ngspice). Have the agent explain `analytical.py`, then write a one-page explanation **without** the agent. | Run `reproduce_all.py` and `audit_memory_tier_sensitivity.py`. Have the agent explain the evaluator, then write a one-page explanation without it. | CI green; two one-page explanations |
| 2 | By hand: Bakoglu repeaters plus CV² for a 2 mm M6 wire. Compare with SPICE (127 ps, 0.28 pJ/b). | By hand: bytes and FLOPs per token for Dense-3B at B=1, S=4K. Compare with `build_dense_baseline`. | Hand numbers within 10% of the code, or a bug found |
| 3 | Start `docs/CONSTANTS.md` (value, source, confidence) for the SRAM, MAC, metal RC, bond and p\* constants. Read Horowitz 2014 and one hybrid-bond paper. | Same table for the external memory tiers. Fetch the official Inkling 2 Mini and Qwen4 `config.json`; load the specs from them instead of hardcoding. Add golden tests against the model-card parameter counts. | Every constant has a source or a "guess" label |
| 4 | Bound 3D bandwidth by the SRAM ports by default. Make SRAM energy depend on bank size, with no activity scaling. Relabel p\* as an estimate (fix #6). | Make the memory hierarchy honest: a capacity check, a residency planner (what lives on-die: KV/state, the looped core, hot experts), and a default tier other than `none_on_die`. Fix bugs #8. | New tests: energy terms add up; monotonic in SRAM size |
| 5 | **Joint: regenerate the 4-5 core figures**, write `notes/what_changed.md` (old claim → new number → why), and review with the advisor. | | Advisor agrees on the narrowed question |

### Week 2: answer the narrowed question

| Day | Student A | Student B | Exit check |
|---|---|---|---|
| 6 | Fair 2D baseline: several metal layers, distributed banks (checkerboard as the default), pipelined global wires. | Add iso-silicon and iso-cost comparisons (3D counts as two dies, plus bonding cost as a parameter). | 2D baseline signed off by both students |
| 7 | Sensitivity tornado over SRAM pJ/b, bond C, p\*, DRAM pJ/b and MAC pJ. | Same tornado on the workload side: batch, context length, expert skew, loop count, precision. | List of conclusions that survive the whole band |
| 8 | Case study: when does the StrongARM low-swing link win (2D length vs. 3D)? Keep this one; park the rest of the receiver zoo. | Case studies: (i) Inkling looped-core residency vs. SRAM size and loop count (1-5); (ii) Qwen4 DeltaNet state plus QSA KV on-die vs. off-die; (iii) a small edge model that fits entirely on-die. | The regime-map figure |
| 9 | Validation: refresh SPICE vs. analytical on ngspice 42. Run the `cadence_decks/` in Spectre if course PDK access exists. | Sanity-check against one published system (e.g., 3D V-Cache bandwidth/energy, or a published SRAM-heavy accelerator): is the model within 2x? | Validation table in the repo |
| 10 | **Joint write-up**: generate the doc tables from JSON, write an 8-10 page report and a 10-slide deck. Move parked work into an "exploratory" section. Rename the POV docs. | | Tag `v0.2-honest`; CI green |

### Deliverables at day 10

- one stated question and its answer as a **regime map with error bars**
- about 6 figures, all generated by code
- `CONSTANTS.md` with a source for every number
- CI green, fresh-clone reproducible
- `what_changed.md` documenting the corrections (this is the most valuable learning artifact)
- a short report written by the students, with the agent used only for editing

### Stretch goals, only if ahead

- a CACTI run for 45 nm SRAM banks to replace the hand-set energy anchor
- a real Virtuoso layout of one I/O cell to replace one estimated p\*
- lifting the 3D-DRAM tier from literature values to a simple bank model
