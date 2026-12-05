# Interconnect-Bounded AI Systems (`noblewoods`)

> **Circuit-calibrated 2D, 2.5D, and 3D hybrid-bonding frontiers for inference and training — bridging 45 nm BSIM4 SPICE + layout physics + Lecture 13 $C_T$ coupling + stacked DRAM/collectives to Dual Time/Energy Rooflines.**

Analytical LLM roofline frameworks (*How to Scale Your Model*, `GenZ`, `LLM-Viewer`) treat hardware bandwidth $W$ and compute $C_{\text{peak}}$ as fixed scalar constants and omit interconnect energy. Physical packaging and chiplet interconnect estimators (`IntSim`, `CACTI-3DD`, `Omelet`, `HISIM`, `LaMoSys3.5D`) characterize static wire/link tables without modeling live transceiver crossover inversions, layout pitch walls ($p^*$), SRAM-over-logic overhang cliffs, or modern LLM/training operators—looped-layer reuse (**Inkling 2 Mini**), fixed recurrent state (**Qwen4-35B-A3B** `3:1` Gated DeltaNet + `8/256` MoE + `20.5B` Engram), `NVFP4`/`MXFP8` bit-plane $C_T$ switching, and **AdamW vs. Muon** optimizer memory pressure.

**`noblewoods`** bridges the full stack: deriving $W_{\text{link}}(M, p, V_{\text{DD}})$, $E_{\text{bit}}(M, p, V_{\text{DD}}, \alpha)$, receiver-crossover $L_{\text{RX}}^*$, coupled Dual Rooflines ($B_{\text{crit}}^{\text{time}}$ vs. $B_{\text{crit}}^{\text{energy}}$), and 64-tile collective + external memory spill behavior directly from 45 nm `ngspice 47` BSIM4 simulations, with matching Cadence Spectre calibration decks (`cadence_decks/`).

---

## Repository Architecture

```text
chapters/
  OUTLINE.md                 # 3-chapter monograph blueprint (silicon -> iso-roofline -> frontier inference & training)
docs/
  ML_SYS_POV_TRI_DAO.md      # ML Systems & Architecture POV
  VLSI_POV_NAVEEN_VERMA.md   # VLSI Circuits & Physical Design POV
  00..03_*.md                # Foundational spec, silicon circuits, iso-roofline & model deep dives
baselines/
  open_source_grounding.py   # Horowitz 2014->2026 table, GenZ fixed-BW baseline, Omelet/HISIM/LaMoSys3.5D/Loop-PP matrix & blindspots
silicon/
  tech_45nm.py               # Calibrated 45nm BSIM4 constants, M4/M6/M8 RC stack, hybrid-bond & microbump sensitivity bands
  analytical.py              # Elmore, Bakoglu repeaters (l_opt, k_opt), receiver zoo (CMOS, StrongARM, Hiraki95, Zhang98) & L_RX*
  spice_gen.py               # Dual backend: ngspice (FO4, 2D bus, 2.5D, 3D 3x3 grid, StrongARM, Hiraki95, Zhang98, Domino) + Spectre .scs
  spice_runner.py            # Automated ngspice 47 transient runner & .meas parser
arch/
  tile.py                    # 45nm 256x256 systolic MAC + banked SRAM + ExternalMemoryTier (3D-DRAM, 2.5D HBM, LPDDR) & 2D/2.5D/3D floorplans
workloads/
  weight_stats.py            # Formal Lecture 13 1D/2D C_T matrices (V-S-G-S-V-S & checkerboard) + block-NVFP4/MXFP8/INT8/BF16 + Bus-Invert
  models.py                  # Inference + training (AdamW vs Muon) operator graphs for Dense-3B, Inkling-2-Mini, Qwen4-35B-A3B
  roofline_bridge.py         # Dual-roofline solver, external memory spill, & 64-tile collectives (TP All-Reduce, EP All-to-All, Loop-PP)
scripts/
  run_day1.py                # 45nm calibration, Spectre export, dual-roofline basics (fig1..fig5, day1_summary.json)
  run_day2_research.py       # SPICE StrongARM crossover + offset, iso-scaling, loop cliff, Horowitz/GenZ (fig6..fig8, day2_research.json)
  run_day3_codesign.py       # 2.5D interposer SPICE, 2D Slab/Ring/Checkerboard, iso-100mm2 maps (fig9..fig10, day3_codesign.json)
  run_day4_frontier.py       # Receiver zoo L_RX*, Domino SPICE proof, 2D C_T matrix, 3D-DRAM spill, collectives & Muon (fig11..fig14, day4_frontier.json)
  reproduce_all.py           # One-command full regeneration of Day 1-4 results + Spectre decks + test suite
tests/
  test_silicon_and_models.py # Core SPICE vs analytical, StrongARM crossover, coupling, pitch wall, ridge tests
  test_codesign_and_25d.py   # 2.5D ngspice match, layout hierarchy, iso-100mm2 3D > 2.5D > 2D checks
  test_frontier_circuits_and_ml.py # Hiraki95/Zhang98/Domino SPICE, C_T matrix algebra, Omelet blindspots, 3D-DRAM, Loop-PP, Muon checks
```

---

## Quickstart (100% Reproducible Locally)

**Prerequisites:** Python `>=3.10` (`numpy`, `matplotlib`) and `ngspice` (`brew install ngspice` on macOS).

```bash
python3 scripts/reproduce_all.py
# Or run individual stages:
python3 scripts/run_day1.py
python3 scripts/run_day2_research.py
python3 scripts/run_day3_codesign.py
python3 scripts/run_day4_frontier.py
python3 -m unittest discover -s tests -v
```

This runs live `ngspice 47` 45 nm BSIM4 transient simulations (`14` figures `results/fig1..fig14.png`, `4` JSON summaries `results/day1..day4`, matching Cadence Spectre decks in `cadence_decks/`), and verifies all **15** unit and SPICE integration tests.

---

## Two-Tier Validation (Open `ngspice` + Private Cadence PEX)

Because university/foundry 45 nm PDKs cannot be redistributed publicly, the repository ships an open 45 nm BSIM4 (`ngspice`) model calibrated to `FO4 = 13.01 ps`, alongside ready-to-run Spectre `.scs` decks in `cadence_decks/` (`2D`, `2.5D`, `3D`, `StrongARM SA`, `Hiraki95 CS`, and `Domino coupling`) for Cadence Spectre + Virtuoso DRC/LVS/PEX layout signoff (measuring physical transceiver cell area $A_{\text{I/O}} \implies p^*$).
