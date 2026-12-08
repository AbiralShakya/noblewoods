# noblewoods v0.2: A Two-Week Plan for Two Students Building the Modeling Tool With Agents

*Framing: the modeling software is the product. Figures and Tokens/J numbers are demos of what the
tool can do. This plan is graded on what makes a modeling tool good: other people can **trust** it,
**extend** it, and **use** it.*

*Based on a full read of the repo at `1b8c735`. Evidence can be re-run with
`python3 scripts/audit_memory_tier_sensitivity.py` and `python3 -m unittest discover -s tests`.*

---

## 1. What the tool does today

```
silicon/    circuit layer: ngspice netlist generators + closed-form link models (2D wire, 2.5D interposer, 3D bond, receivers)
arch/       hardware layer: one tile (MAC array + banked SRAM) under 2D / 2.5D / 3D, plus external memory tiers
workloads/  workload layer: per-operator IR (MACs, weight/state/activation bytes, precision),
            hand-coded builders for 3 models, CUDA-graph JSON and torch.fx importers, evaluator, Pareto solver
noblewoods/ thin package entry + a CLI with one command (`pareto`)
scripts/    run_day1..5: research scripts that produced 18 figures
```

**Strengths to keep:**
- The idea of a layered model: circuit, then link, then tile, then operator, then model.
- SPICE as the ground truth behind the closed-form models (wire delay within 3-6%).
- A small, sensible workload IR (`OperatorWorkload`).
- 21 passing tests.

## 2. Where it falls short as a tool

The earlier audit found defects in the results: the "all weights on-die" default, unbounded 3D
bandwidth, a low SRAM energy anchor, and a weak 2D baseline. **Seen as a tool, each one is a missing
safeguard or a missing abstraction, not just a wrong number.** A good tool makes these mistakes hard
to make.

| # | Problem | Evidence | What the tool should do instead |
|---|---|---|---|
| T1 | **It silently returns impossible results.** The default `memory_tier="none_on_die"` streams 1.47 GB per token out of a 16 MB SRAM with no warning. Changing this one input moves the 3D/2D result from 10x to 1.1-2x. | `audit_memory_tier_sensitivity.py` | A capacity check is built in: whatever doesn't fit spills to the next level, or the tool raises an error. |
| T2 | **Bandwidth comes from one limit, not the tightest.** 3D bandwidth counts only bonds (306.7 TB/s, i.e. 5,325 bits/cycle out of each 64 KB bank). The SRAM-port cap exists but is off. | `arch/tile.py` `cap_sram_ports=False` | Bandwidth = the minimum over all limits, and the report says **which limit binds**. |
| T3 | **The technology is hardcoded to 45 nm.** `Tech45nm` plus magic numbers scattered through the code (`26.0 * fo4_ps`, `1150.0` µm²/MAC, `0.032` pJ sense-amp floor, `0.35` edge fraction). Changing node or assumptions means editing code. | `arch/tile.py:175,178,400`, `silicon/analytical.py:172,290,308` | A tech file (YAML) holding every constant, with **source, confidence and range** for each. |
| T4 | **No provenance.** Constants look measured but some are fitted to themselves. The "bottom-up p\*" layout estimate is tuned to reproduce the assumed value, and its notes mention Virtuoso layouts that don't exist. | `silicon/tech_45nm.py` `_build_io_cell_catalog` | Each value is tagged `measured / literature / estimated / fitted`, and the reports show those tags. |
| T5 | **Calibration is copied by hand.** SPICE results are pasted into code as literals (`0.032`). | `silicon/analytical.py` | A `calibrate` command runs ngspice sweeps, fits coefficients and writes them into the tech file; tests check the tolerance. |
| T6 | **The evaluator depends on model-specific operator names.** | `roofline_bridge.py:259,276,283,341` (`"deltanet_state" in op.name`, `op.name.split("_p")`) | The IR carries explicit fields: footprint, reuse count, residency class. The evaluator never parses names. |
| T7 | **Adding a model means writing Python by hand.** The 3 builders are hand-coded. The Qwen4 specs come from press reports that disagree with each other (active parameters 3B vs. 3.8B, 40 vs. 48 layers, Engram size). | `workloads/models.py` | Builders driven by HF `config.json`, assembled from reusable blocks (GQA, sliding window, MoE, linear attention/DeltaNet, looping), with golden tests against model-card parameter counts. |
| T8 | **Adding an interconnect or memory means editing if/elif chains.** Topologies are string literals; there are 15 `if topology == / signaling ==` branches. | `arch/tile.py`, `silicon/analytical.py` | `Interconnect` and `MemoryLevel` interfaces. Adding a new one is a new class, with no changes to core code. |
| T9 | **No uncertainty in the outputs.** Every output is a single number with 4 significant figures. | docs, JSON | Constants carry ranges; Monte Carlo or interval sweeps give P10/P50/P90 plus a ranking of which constant matters most. |
| T10 | **Packaging problems.** It installs top-level packages named `arch`, `silicon` and `workloads`, which can clash with other packages. `baselines` isn't packaged. There is no CI, no pinned environment, and the README is stale. | `pyproject.toml`, `pip install -e .` | One `noblewoods.*` namespace, CI that installs ngspice, pinned dependencies. |
| T11 | **The interface is research scripts, not a usable API.** The CLI has only `pareto`. Figures come from `run_dayN.py`. Results have no schema. | `noblewoods/cli.py`, `scripts/` | CLI commands `evaluate`, `sweep`, `explain`, `calibrate`. A versioned JSON results schema. Example notebooks as the demos. |
| T12 | **The physics inside the cost models has bugs.** SRAM energy is scaled by data toggle rate. AdamW is charged 16 B/param instead of about 28-32. Inkling's attention fetch has a step at `cache_hit=0.5`. The real-weight analysis silently falls back to synthetic data. | see the earlier audit | Fix each with a test. Fallbacks are labeled in the output or raise an error. |

Rename the two docs titled after real professors (`*_POV_TRI_DAO.md`, `*_POV_NAVEEN_VERMA.md`)
by audience: "ML systems view" and "VLSI view".

## 3. Target architecture for v0.2

Borrow structure from established modeling tools rather than inventing it. Study these on day 1:
- **Accelergy:** plug-in energy estimators, with provenance.
- **Timeloop:** separates the architecture, the workload and the mapping.
- **CACTI:** SRAM/DRAM energy as a function of bank size.
- **GenZ / LLMCompass / LLM-Viewer:** LLM-level rooflines.

noblewoods' place among them is that its link and memory costs come from layout and SPICE, and those
tools treat them as fixed constants.

```
noblewoods/
  tech/        TechNode loaded from YAML (every constant carries source, confidence, range); calibrate.py (ngspice -> fitted coefficients)
  circuits/    the current silicon/ code: netlist generators + closed-form link models, read from TechNode
  hw/          Interconnect protocol (Wire2D, Interposer25D, HybridBond3D, ...) -> bandwidth limits, energy per bit, area
               MemoryLevel (SRAM bank model, DRAM tiers) -> capacity, port bandwidth, energy per bit(size)
               Hierarchy = ordered levels + the links between them;  Tile = compute + hierarchy
  workload/    IR: Operator(macs, bytes by kind, footprint, reuse, precision, residency_class)
               builders: from_hf_config(), from_cuda_graph_json(), from_torch_fx(); blocks: gqa, swa, moe, linear_attn, loop
  mapping/     residency planner: puts operators' data into hierarchy levels (greedy by reuse per byte), checks capacity
  eval/        cost model -> Report(time, energy, breakdown by level/link/op, binding constraint, provenance flags)
  uq/          sampling over constant ranges -> distributions + sensitivity ranking
  cli.py       evaluate | sweep | explain | calibrate
examples/      notebooks = the demos (2D vs 3D regime map, Inkling loop residency, StrongARM crossover)
validation/    reproduce external reference points
```

**Design rules:**
- Core code contains no magic numbers.
- The evaluator never looks at operator names.
- Every result can explain itself: the binding constraint, the energy breakdown, and any constants
  marked `estimated`.

## 4. How to work with agents (this is the engineering lesson)

1. **Write characterization tests before refactoring.** On day 1, snapshot the current outputs
   (`results/*.json`, plus key `build_tile`/`evaluate` values) as golden tests. Agent refactors must
   leave them **bit-identical**. Any PR that changes a number is labeled `model-change` and adds a
   `CHANGELOG.md` entry saying what changed and why. This is what makes large agent-driven refactors
   safe.
2. **Students design the interfaces; agents fill them in.** Students write the Protocol/dataclass
   signatures, docstrings and acceptance tests. The agent implements them and ports the old code. The
   other student reviews (`/code-review` plus reading the diff) before merging.
3. **Record the big decisions.** Write a one-page ADR (architecture decision record) for each major
   decision: tech file format, IR fields, planner algorithm, UQ method. Agents can draft options, but
   students choose and defend.
4. **Test extensibility for real.** Each student adds one new component **without an agent**, through
   the public API only (A: a new interconnect such as UCIe-style 2.5D; B: a new model straight from an
   HF config). Every friction point becomes an issue. If it takes more than about 50 lines, the
   abstraction is wrong.
5. **Predict, then run.** Write the expected output before running a demo. Surprises get logged.
6. **What agents are for:**
   - mechanical refactors under the golden tests
   - porting code
   - test scaffolding
   - CLI and plotting boilerplate
   - drafting docs
   - finding papers (but read them yourself before citing)
7. **What agents are not for:**
   - choosing constants
   - loosening a test to make it pass
   - deciding interfaces without an ADR

Add a `CLAUDE.md` with these rules on day 1 so every agent session follows them.

## 5. Two-week plan

**Roles.** **A = hardware side** (tech file, calibration, interconnect and memory cost models).
**B = workload/system side** (IR, model builders, mapping, evaluator, CLI). Each reviews the other's PRs.

### Week 1: freeze the current behavior, design the architecture, port the code behind the new interfaces

| Day | Student A | Student B | Exit check |
|---|---|---|---|
| 1 | Set up the environment and a CI job that installs ngspice. Read Accelergy + CACTI docs; write a one-page "what abstractions they use" note. | Write the golden characterization tests. Read Timeloop + GenZ/LLMCompass; write the same kind of note. | CI green; goldens in place |
| 2 | **Joint design review:** write `ARCHITECTURE.md` (section 3) and ADRs for the tech file format and the IR fields. Present them to the advisor or a peer. | | Interfaces agreed and written down |
| 3 | Move into the `noblewoods.*` namespace (agent, mechanical, goldens must stay identical). Move every constant into `tech/45nm.yaml` with source, confidence and range. Tag p\* honestly as `estimated` (T3, T4, T10). | Clean up the IR: add explicit footprint, reuse and residency fields, and remove all name parsing from the evaluator (T6). Goldens must stay identical. | Goldens still identical |
| 4 | `Interconnect` protocol; port Wire2D, Interposer25D and HybridBond3D behind it. Bandwidth = min over limits, with the binding one reported (T2, T8). | `MemoryLevel` + `Hierarchy`; residency planner with a capacity check, replacing `none_on_die` (T1). | New unit tests for the planner and the limits |
| 5 | **Joint integration:** run the goldens and label every changed number as a `model-change` with a CHANGELOG entry. Midpoint demo: the same 3 models through the new API. | | Old scripts run on the new API (or are retired) |

### Week 2: make it trustworthy, extensible and usable

| Day | Student A | Student B | Exit check |
|---|---|---|---|
| 6 | `noblewoods calibrate`: ngspice sweeps, fitted coefficients written to the tech file, tolerance tests (T5). SRAM energy as a function of bank size, with no toggle scaling (T12). | `from_hf_config()` built from blocks. Build Inkling 2 Mini, Qwen4-35B-A3B, Qwen3 and OLMoE from their official configs, with golden parameter-count tests (T7). | 4+ models built from configs; calibration reproducible |
| 7 | **Joint:** add the `uq/` module: sample constants over their ranges, report P10/P50/P90 and a sensitivity ranking (T9). | | Every report can show error bars |
| 8 | **Extensibility test, no agent:** add one new interconnect via the public API and log the friction. | **Extensibility test, no agent:** add one model from a raw config and log the friction. | Friction issues filed and the worst ones fixed |
| 9 | `validation/`: reproduce published reference points (the Horowitz table, a literature HBM/3D-DRAM pJ/bit, the SPICE-vs-analytical table). | `validation/`: decode tok/s for a known model on a GPU-like hierarchy defined only in YAML, within a stated tolerance. This shows the tool is not tied to 45 nm tiles. | Validation report generated by CI |
| 10 | **Joint release:** CLI (`evaluate`, `sweep`, `explain`, `calibrate`), JSON results schema, 3 example notebooks as the demos, a user guide plus an "add a component in 50 lines" guide. Move unported research code (receiver zoo, Domino, PVT, training/Muon, collectives, Slurm) to `noblewoods/contrib/` marked experimental. Tag v0.2. | | Fresh clone, `pip install`, run the examples: works |

### Done at day 10

- An installable `noblewoods` package that rejects impossible inputs (capacity, ports), explains every
  result (binding constraint, energy breakdown, provenance flags), and reports uncertainty.
- Technology, models and hierarchy all defined as data: one 45 nm tech file and one GPU-like
  hierarchy as proof that it generalizes.
- Calibration you can reproduce from SPICE, plus a validation suite in CI.
- Three demos with corrected numbers. The 2D-vs-3D regime map shows the tool's value most clearly,
  because it reproduces the earlier audit finding: 3D SRAM-on-logic only pays off when the hot working
  set fits on-die.
- An extension guide that has actually been tested by both students.

### Stretch goals (only if ahead)

- CACTI as an Accelergy-style estimator plug-in for SRAM banks
- a Virtuoso layout of one I/O cell, moving its p\* from `estimated` to `measured`
- porting training and collectives from `contrib/` onto the new IR
