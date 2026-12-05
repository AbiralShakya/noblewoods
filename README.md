# Interconnect-Bounded LLM Inference (`noblewoods`)

> **Circuit-calibrated 2D, 2.5D, and 3D hybrid-bonding interconnect frontiers for sparse and recurrent LLM architectures — bridging 45 nm BSIM4 SPICE + layout physics to dual time/energy rooflines.**

Analytical LLM roofline frameworks (*How to Scale Your Model*, `GenZ`, `LLM-Viewer`) treat hardware bandwidth $W$ and compute $C_{\text{peak}}$ as fixed scalar constants and omit interconnect energy. Physical packaging and interconnect estimators (`IntSim`, `CACTI-3DD`, `Omelet`) characterize static wire/link energies without modeling how modern decode operators—looped-layer weight reuse (**Inkling 2 Mini**), fixed recurrent states (**Qwen4-35B-A3B** Gated DeltaNet), fine-grained `8/256` MoE batch occupancy, and `NVFP4`/`MXFP8` bit-plane statistics—drive traffic.

**`noblewoods`** bridges both layers: deriving $W_{\text{link}}(M, p, V_{\text{DD}})$, $E_{\text{bit}}(M, p, V_{\text{DD}}, \alpha)$, and coupled dual rooflines ($B_{\text{crit}}^{\text{time}}$ vs. $B_{\text{crit}}^{\text{energy}}$) directly from 45 nm `ngspice` BSIM4 simulations and layout constraints, with matching Cadence Spectre calibration decks.

---

## Architecture of the Stack

```text
docs/
  ML_SYS_POV_TRI_DAO.md        # ML Systems & Architecture POV (operators, dual roofline, Inkling 2 Mini, Qwen4-35B-A3B, edge & gaps)
  VLSI_POV_NAVEEN_VERMA.md     # VLSI Circuits & Physical Design POV (45nm BSIM4, StrongARM, p*, 2.5D/3D validation & Cadence plan)
  00_FOUNDATION_HOW_TO_WIRE_YOUR_MODEL.md         # Foundational thesis, hypotheses, critical review, open-source grounding
  01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md      # Part I: 45nm BSIM4 SPICE, repeaters, StrongARM SA, p*, 2D crosstalk
  02_ARCHITECTURE_ISO_CONSTRAINTS_AND_DUAL_ROOFLINE.md # Part II: iso-capacity/footprint/BW, SRAM overhang cliff, B_crit^time vs energy
  03_WIRING_INKLING2MINI_AND_QWEN4_35B.md         # Part III: Inkling 2 Mini looped MoE vs Qwen4-35B-A3B DeltaNet+QSA+MoE
baselines/
  open_source_grounding.py # Horowitz 2014 45nm extension table + fixed-bandwidth GenZ-style roofline baseline
silicon/
  tech_45nm.py       # Calibrated 45nm BSIM4 constants, M4/M6/M8 RC stack, literature hybrid-bond sensitivity bands
  analytical.py      # Closed-form Elmore, Bakoglu optimal repeaters (l_opt, k_opt), logical effort, Vdd E-D scaling
  spice_gen.py       # Dual-backend netlist emitter: ngspice (FO4, 2D bus, 3D 3x3 grid, PMOS StrongARM SA) + Spectre .scs
  spice_runner.py    # Automated transient runner & waveform parser (delay, 0->1->0 cycle & random-bit energy)
arch/
  tile.py            # 45nm 256x256 MAC + banked SRAM tile under iso-capacity, iso-footprint, and Vdd scaling
workloads/
  weight_stats.py    # Bit-switching alpha_01 & 1D vs 2D 3x3 neighbor coupling for NVFP4, MXFP8, INT8, BF16 (+ bus-invert)
  models.py          # Exact operator graphs for Dense-3B, Inkling-2-Mini (looped 3x MoE), and Qwen4-35B-A3B (DeltaNet+QSA+MoE)
  roofline_bridge.py # Dual-roofline solver (B_crit^time vs B_crit^energy), optimal Vdd_link*(B), and energy breakdown
scripts/
  run_day1.py          # End-to-end ngspice sweeps, Spectre export, model evaluation, and fig1..fig5
  run_day2_research.py # SPICE StrongARM crossover + offset sweep, iso-scaling, loop cliff, Qwen4 ablations (fig6..fig8)
  run_day3_codesign.py # 2.5D interposer ngspice verification, 2D layout patterns, iso-100mm2 co-design (fig9..fig10)
tests/
  test_silicon_and_models.py # 7 unittest checks: SPICE vs analytical, StrongARM crossover, coupling, pitch wall
  test_codesign_and_25d.py   # 3 unittest checks: 2.5D ngspice match, layout hierarchy, iso-die 3D>2.5D>2D
```

---

## Quickstart (100% Reproducible Locally)

**Prerequisites:** Python `>=3.10` (`numpy`, `matplotlib`) and `ngspice` (`brew install ngspice` on macOS).

```bash
python3 scripts/run_day1.py
python3 scripts/run_day2_research.py
python3 scripts/run_day3_codesign.py
python3 -m unittest discover -s tests -v
```

This runs live `ngspice` 45nm BSIM4 transient simulations (including transistor-level PMOS-input StrongARM sense-amp sweeps), exports matching Cadence Spectre `.scs` decks into `cadence_decks/`, evaluates **Dense-3B**, **Inkling 2 Mini**, and **Qwen4-35B-A3B**, and saves `results/day1_summary.json`, `results/day2_research.json`, and `results/fig1..fig8.png`.

---

## Two-Tier Validation (Open `ngspice` + Private Cadence PEX)

Because university/foundry 45nm PDKs cannot be redistributed publicly, the repository ships an open 45nm BSIM4 (`ngspice`) model calibrated to the same FO4/RC physics, alongside `.scs` exports in `cadence_decks/` for Cadence Spectre + Virtuoso DRC/LVS/PEX signoff.
