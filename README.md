# Circuit-to-Workload: 45 nm Interconnect, Packaging & Data-Movement Modeling for LLM Inference and Training (`noblewoods`)

> **Princeton ECE 462 (VLSI Design) Final Project** — Grounded in `ngspice` BSIM4 SPICE, Cadence Spectre/Virtuoso `.scs` decks, Lecture 13 $C_T$ bit-coupling matrices, and thermally constrained Dual Time/Energy Rooflines.

---

## What `noblewoods` Actually Is

ML roofline tools (`GenZ`, `LLM-Viewer`, *How to Scale Your Model*) assume memory bandwidth is a fixed constant and wires cost `0 J`, while VLSI wire tools typically test dummy random `0/1` traffic. **`noblewoods`** connects both in one calibrated 45 nm CMOS stack:

1. **45 nm Circuit & Layout Physics (`silicon/` + `cadence_decks/`):** Simulates 2D repeated buses (`M4/M6/M8`), 2.5D passive silicon interposers (`35 µm` microbumps + RDL), and 3D Cu–Cu hybrid bonds (`1.5–40 µm`) across 4 receiver topologies (`CMOS`, `StrongARM SA`, `Hiraki95 CS`, `Zhang98 PD`), Domino coupling droop, 3 PVT corners (`FF_0C`, `TT_27C`, `SS_85C`), `1.8 GHz` sequential capture (`tg_ff`, `tspc_ff`, `pulsed_latch`, `saff_rx`), and bottom-up `CPP/M1` cell pitch floors ($p^* = \sqrt{A_{\text{I/O}}}$).
2. **Real Quantized Weight Bit-Physics (`workloads/weight_stats.py`):** Evaluates Lecture 13's exact matrix $E_{\text{Tran}} = (V^{\text{new}})^T C_T (V^{\text{new}} - V^{\text{old}}) V_{\text{DD}}^2$ on real HuggingFace `safetensors` (`Qwen3-0.6B`, `SmolLM2-135M`, plus Della `Qwen4-35B-A3B` CPU job scripts) across `BF16`, `INT8`, `MXFP8`, `NVFP4`, `Bus-Invert`, and `V-S-G-S-V-S` shielding.
3. **Architecture, Memory Spill & Workloads (`arch/`, `workloads/`, `noblewoods/`):** Connects wire/pad physics to a `256x256` systolic MAC + banked 6T SRAM tile (with `cap_sram_ports=True` by default, `1.15x` 3D overhang tax, and `3D-DRAM`/`2.5D-HBM`/`LPDDR` external memory spill) under steady-state thermal limits (`0.85` vs. `1.50 W/mm^2`) for **Dense-3B-GQA**, **Inkling 2 Mini** (looped MoE + `Loop-PP`), **Qwen4-35B-A3B**, and custom CUDA-graph / Torch-FX JSON graphs (`from_cuda_graph_json`, `from_torch_fx`).

---

## Repository Structure

```text
noblewoods/          # CLI entrypoint (`noblewoods pareto`) & top-level Python API
silicon/             # 45nm tech constants, analytical Elmore/Bakoglu/RX/FF equations, ngspice & Spectre generators
arch/                # 256x256 MAC + SRAM tile floorplans (2D Slab/Ring/Checkerboard, 2.5D, 3D), overhang & spill tiers
workloads/           # Operator graphs, custom CUDA/FX adapters, Lecture 13 C_T weight stats, Dual-Roofline & Pareto solver
cadence_decks/       # 13 Spectre .scs decks ready for Princeton 45nm course-PDK parity & Virtuoso PEX substitution
scripts/             # Day 1-5 reproduction scripts (`reproduce_all.py`) & Della zero-GPU Qwen4 CPU Slurm scripts
report/              # LaTeX sources + compiled PDFs (`noblewoods_vlsi_report.pdf`, `noblewoods_monograph.pdf`)
docs/                # Technical background notes (`ML_SYSTEMS_GUIDE.md`, `VLSI_CIRCUITS_GUIDE.md`, `00..03_*.md`)
baselines/           # Classic Horowitz 2014->2026 table & fixed-bandwidth prior-art comparisons
tests/               # 21 unit + live ngspice integration tests
```

---

## Quickstart

**Prerequisites:** Python `>=3.10` (`numpy`, `matplotlib`) and `ngspice` (`ngspice 42+` on Linux or `ngspice 47` via Homebrew on macOS).

```bash
# 1. Install editable CLI & run full test suite (21 unit + live ngspice tests)
python3 -m pip install -e . --no-build-isolation --no-deps --break-system-packages
python3 -m unittest discover -s tests -v

# 2. Run constrained packaging/thermal/SLA Pareto sweep on built-in or custom CUDA-graph JSON
noblewoods pareto --model qwen4_35b_a3b --memory-tier dram_3d_stacked --thermal-cap 0.85 --tpot-ms 15

# 3. Regenerate all figures (fig1..fig18), JSONs (day1..day5), and Spectre decks
python3 scripts/reproduce_all.py
```

---

## Explicit Modeling Guardrails & Known Caveats

1. **All-on-Die vs. External Memory Spill:** Multi-GB LLMs (`Qwen4`, `Inkling`) do not fit in `16 MB` on-die SRAM. `evaluate_model_on_tile` emits a `RuntimeWarning` if `external_memory="none_on_die"` is passed for a model exceeding on-die SRAM; realistic chip comparisons must pass an external tier (`dram_3d_stacked`, `hbm_25d_interposer`, or `off_chip_lpddr_dram`), where 3D gains shift from `~10x` all-on-die down to `~1.3x–2.1x` depending on memory tier.
2. **SRAM Port & Energy Anchor:** `cap_sram_ports=True` is enabled by default in `build_tile` (capping 3D array ports to realistic subbank I/O limits rather than unbounded `306.7 TB/s`). The internal 6T SRAM array read cost (`e_sram_bit_pj_nom = 0.065 pJ/b`) is an anchor constant from Horowitz/CACTI (sweepable up to `0.16–0.25 pJ/b` for sensitivity), leaving internal SRAM bitcell/sense-amp layout cleanly out of scope.
3. **Iso-Footprint vs. Iso-Silicon-Area:** `build_iso_die_tile(..., iso_scope="footprint")` stacks `~0.98 A` logic under `(1 - phi) A` SRAM in 3D (`~1.98 - phi` total silicon); pass `iso_scope="silicon_area"` for strict equal-wafer-area comparison.
4. **Open PTM vs. Foundry PDK:** Automated `ngspice` tests run against an open 45 nm BSIM4 PTM-style model; **Cadence Spectre 45 nm PDK sweeps and Virtuoso DRC/LVS/Quantus PEX extraction** are manually executed using `cadence_decks/*.scs` to replace open-model/cell-area estimates with foundry measurements.
